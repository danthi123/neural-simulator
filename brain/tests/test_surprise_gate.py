# Capability: Sleep consolidation
# Record: brain/research/2026-11-29-recall-per-drift-candidates.md (Result 3: standing deltas 88% shared)
# Expected-fail: none (plumbing on a tiny random cortex; no model weights)
"""Surprise-gated hippocampal write (Hippocampus.store(surprise_gate=...), standing --ss-gate, recall_drift
--sur-power): off = the plain store byte for byte; uniform weights reproduce the plain delta; the gated write keeps the
plain norm and differs in direction; zero backward passes; bad settings refused; every spec variant renders."""
import importlib.util
import json
import shlex
from pathlib import Path

import pytest
import torch

from brain import hippocampus as H
from brain.experiments import recall_drift as R
from brain.experiments import standing_state as S
from brain.experiments import three_factor_sleep as T
from brain.tests.test_standing_state import _HCortex
from brain.tests.test_three_factor_sleep import EPS, _kw, _pc, _run_args, _st
from tools.engine import core
from tools.engine.bundle import bundle

REPO = Path(__file__).resolve().parents[2]
TXT = "User: My cat is Pixel.\n\n"


class _GCortex(_HCortex):
    def forward(self, tokens, state):
        with torch.no_grad():
            lg, st = self._rd(list(tokens), state)
        return lg[-1], st


def _norm(d):
    return float(torch.sqrt(sum((x.float() ** 2).sum() for x in d if x is not None)))


def test_off_store_is_byte_identical():
    c, base = _GCortex(), _st(_pc())
    a, b = H.Hippocampus(), H.Hippocampus()
    ea = a.store(c, base, "My cat is Pixel.")
    eb = b.store(c, base, "My cat is Pixel.", surprise_gate=None)
    _, st = c.read(TXT, base)
    d = c.matrix_delta(st, base)
    for x, y, z in zip(ea.delta, eb.delta, d):
        assert (x is None and y is None and z is None) or (torch.equal(x, y) and torch.equal(x, z.half().cpu()))
    assert torch.equal(ea.key, eb.key) and a.last_gate is None and b.last_gate is None


def test_uniform_weights_give_the_plain_delta_and_gates_keep_the_norm():
    c, base = _GCortex(), _st(_pc())
    _, st = c.read(TXT, base)
    plain = c.matrix_delta(st, base)
    u, rec = H.surprise_gated_delta(c, base, TXT, "pow", 0.0)
    assert rec["weight_max"] == pytest.approx(1.0)
    for x, y in zip(u, plain):
        assert (x is None) == (y is None) and (x is None or torch.allclose(x, y.float(), atol=1e-5))
    for mode, x in (("pow", 1.0), ("pow", 2.0), ("top", 0.1), ("top", 0.25)):
        g, rec = H.surprise_gated_delta(c, base, TXT, mode, x)
        assert _norm(g) == pytest.approx(_norm(plain), rel=1e-4) and rec["tokens"] == len(c.pipe.encode(TXT))
        cos = sum(float((a * b.float()).sum()) for a, b in zip(g, plain) if a is not None) / _norm(g) / _norm(plain)
        assert cos < 0.9999, (mode, x)                    # the gate changes what is written
    for bad in (("max", 1.0), ("pow", -1.0), ("top", 0.0), ("top", 1.5), ("pow", float("nan"))):
        with pytest.raises(SystemExit):
            H.surprise_gated_delta(c, base, TXT, *bad)


def test_gated_standing_state_records_and_is_forward_only():
    c, base = _GCortex(), _st(_pc())
    i0, i1 = {}, {}
    s0 = S.standing_state(c, base, EPS, gain=0.5, info=i0)
    s1 = S.standing_state(c, base, EPS, gain=0.5, info=i1, gate=("top", 0.25))
    assert "gate" not in i0 and i1["gate"] == ["top", 0.25] and i1["backwards"] == 0
    assert i1["gate_token_forwards"] > len(EPS) and i1["gate_top_tokens"]
    assert any(not torch.equal(x, y) for x, y in zip(s0, s1))
    with pytest.raises(SystemExit):
        S.check(1.0, "mean", "all", ("bad", 1.0))


def test_cli_switches_units_and_refusals(tmp_path, monkeypatch):
    monkeypatch.setenv("COMMIT", "abc")
    a = _run_args(tmp_path, arm_list=["standing"])
    assert T.ss_gate_of(a) is None
    for k, v in (("ss_gate", "none"), ("ss_gate_x", 1.0), ("sur_power", 0.0)):
        setattr(a, k, v)
    assert T.explore_switches(a) == {}                   # CLI defaults: nothing on
    a = _run_args(tmp_path, seed=7, arm_list=["standing"], out_dir=str(tmp_path / "g"), tag="g", dev_only=True,
                  ss_gain=0.5, ss_gate="pow", ss_gate_x=2.0)
    T.run_units(a, _GCortex(), _st(_pc()), **_kw())
    u = json.load(open(T.unit_path(a.out_dir, "g", 7, "standing")))
    assert u["engagement"]["standing"]["gate"] == ["pow", 2.0] and u["engagement"]["backwards"] == 0
    assert u["result"]["adapter_norm"] == 0.0
    spec = importlib.util.spec_from_file_location("xg", REPO / "tools/engine/specs/explore_surprise_gate.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    row = m.summarize(bundle(str(tmp_path / "g"), "*.json"), {})
    assert row["gate"] == ["pow", 2.0] and row["common_share"] is not None and row["backwards"] == 0
    for kw, msg in ((dict(arm_list=["standing"], ss_gate_x=2.0), "ss-gate-x"),
                    (dict(arm_list=["no_sleep"], ss_gate="pow"), "ss_gate"),
                    (dict(arm_list=["no_sleep"], sur_power=1.0), "sur_power"),
                    (dict(arm_list=["gradient_rank"], sur_power=1.0, adv_power=1.0), "sur_power")):
        b = _run_args(tmp_path, seed=7, out_dir=str(tmp_path / "r"), tag="r", **kw)
        with pytest.raises(SystemExit, match=msg):
            T.run_units(b, _GCortex(), _st(_pc()), **_kw())


def test_sur_power_weights_replay_by_cold_surprise(tmp_path, monkeypatch):
    monkeypatch.setenv("COMMIT", "abc")
    seen = []
    orig = R.gain_weights
    monkeypatch.setattr(R, "gain_weights", lambda g, p: (seen.append((g.clone(), p)), orig(g, p))[1])
    a = _run_args(tmp_path, seed=7, arm_list=["gradient_rank"], out_dir=str(tmp_path / "s"), tag="s", dev_only=True,
                  sur_power=1.0)
    T.run_units(a, _GCortex(), _st(_pc()), **_kw())
    u = json.load(open(T.unit_path(a.out_dir, "s", 7, "gradient_rank")))
    assert u["explore"]["sur_power"] == 1.0 and u["engagement"]["recall_drift"]["switches"] == {"sur_power": 1.0}
    assert len(seen) == len(EPS) and all(p == 1.0 and bool((g > 0).all()) for g, p in seen)


def test_real_spec_renders_every_variant(monkeypatch):
    s = core.Spec.find("explore_surprise_gate_01b", REPO)
    assert s.explore and s.seeds == [7, 8] and len(s.grid) <= 12 and s.smoke["params"]
    got = {}
    monkeypatch.setattr(T, "cmd_run", lambda a: got.__setitem__("a", a))
    gated = 0
    for name, seed, params in s.explore_items() + [("smoke", 7, s.smoke["params"])]:
        cmd = s.render(seed, params, "/o.json", job=name)
        T.main(shlex.split(cmd.split(" -m brain.experiments.three_factor_sleep ", 1)[1].split(" > ", 1)[0]))
        a = got.pop("a")
        a.arm_list = a.arms.split(",")
        T.explore_switches(a)
        gated += T.ss_gate_of(a) is not None
    assert gated == 2 * 7 + 1
