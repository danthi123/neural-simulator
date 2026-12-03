# Capability: Episodic recall
# Record: brain/research/2026-12-03-resonant-state-engrams.md
# Expected-fail: none (plumbing on a tiny random cortex; no model weights)
"""Resonant state engrams (three_factor_sleep explore arms oracle1 / oracle_wrong / sum12 / rse / rse_sham / rse_raw):
the receptance tap changes no output; the bank's shapes, de-frame and rank cut; resonance = ||E r||; the null threshold
fires on 5% of held-out tokens; a turn with nothing added is the plain call exactly and an added delta lands before
"Assistant:"; an RSE arm absent leaves a reference's unit JSON as HEAD writes it (and --echo-diag only adds fields);
ECHO_STATEMENTS hold no told key; every spec variant renders through the real CLI."""
import importlib.util
import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from brain.cortex import Cortex
from brain.experiments import resonant_engram as RE
from brain.experiments import three_factor_sleep as T
from brain.experiments.facts import FACTS
from brain.hippocampus import surprise_gated_delta
from brain.tests.test_surprise_gate import _GCortex
from brain.tests.test_three_factor_sleep import EPS, TEXT, _kw, _pc, _run_args, _st
from tools.engine import core
from tools.engine.bundle import bundle

REPO = Path(__file__).resolve().parents[2]
TELL = ["my cat is Pixel", "my dog is Bolt", "my fish is Nemo"]


def _unit(tmp_path, arm, tag="x", **kw):
    a = _run_args(tmp_path, seed=7, arm_list=[arm], out_dir=str(tmp_path / tag), tag=tag, dev_only=True, **kw)
    T.run_units(a, _GCortex(), _st(_pc()), **_kw())
    return json.load(open(T.unit_path(a.out_dir, tag, 7, arm)))


# ------------------------------------------------------------------ the tap
def test_r_tap_off_and_on_leave_logits_and_state_equal():
    pc = _pc(0.1)
    st, ids = _st(pc), pc.cortex.pipe.encode(TEXT)
    assert pc.r_tap is None
    with torch.no_grad():
        lg0, s0 = pc(ids, st)
        pc.r_tap = []
        lg1, s1 = pc(ids, st)
        tap, pc.r_tap = pc.r_tap, None
    assert torch.equal(lg0, lg1) and all(torch.equal(a, b) for a, b in zip(s0, s1))
    assert [i for i, _ in tap] == list(range(pc.L)) and all(r.shape == (len(ids), pc.H, pc.N) for _, r in tap)
    R = RE.taps_to_r(tap, pc.L)
    assert R.shape == (len(ids), pc.L, pc.H, pc.N)


# ------------------------------------------------------------------ the bank
def test_deframe_removes_mean_and_top_pcs():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(6, 40, generator=g) + 3.0
    for p in (0, 2):
        Xd = RE.deframe(X, p)
        assert float(Xd.mean(0).abs().max()) < 1e-5
        if p:
            Xc = X - X.mean(0)
            _, _, Vh = torch.linalg.svd(Xc.double(), full_matrices=False)
            assert float((Xd.double() @ Vh[:p].T).abs().max()) < 1e-4
    assert torch.allclose(RE.deframe(X, 0), X - X.mean(0))


def test_build_bank_shapes_norms_and_raw():
    c, base = _GCortex(), _st(_pc())
    b = RE.build_bank(c, base, TELL, p=1, r=2)
    J, L, H, N = len(TELL), c._rd.L, c._rd.H, c._rd.N
    assert b["keys"].shape == (J, L, H, 2, N) and b["keys_raw"].shape == (J, L, H, 2, N)
    for j, s in enumerate(TELL):
        d, _ = surprise_gated_delta(c, base, f"User: {s}\n\n", *RE.SURPRISE_GATE)
        assert all((x is None) == (y is None) for x, y in zip(d, b["raw"][j]))
        assert all(torch.allclose(x.float(), y) for x, y in zip(d, b["raw"][j]) if x is not None)
        for E in (b["eng"][j], b["eng_raw"][j]):
            assert [i for i, x in enumerate(E) if x is not None] == [i for i in range(len(base)) if i % 3 == 1]
            assert abs(RE._norm(E) - RE._norm(b["raw"][j])) < 1e-4 * RE._norm(b["raw"][j])
            for i in range(1, len(base), 3):
                assert int(torch.linalg.matrix_rank(E[i][0].double(), atol=1e-6)) <= 2
    # full rank, p 0: the de-framed engram is (raw - bank mean) rescaled to the raw norm
    full = RE.build_bank(c, base, TELL, p=0, r=N)
    flat = lambda d: torch.cat([d[i].flatten() for i in range(1, len(base), 3)])
    X = torch.stack([flat(d) for d in full["raw"]])
    Xc = X - X.mean(0)
    for j in range(J):
        e = flat(full["eng"][j])
        assert torch.allclose(e / e.norm(), Xc[j] / Xc[j].norm(), atol=1e-4)
        assert torch.allclose(flat(full["eng_raw"][j]), X[j], atol=1e-4)
    assert full["info"]["common_share_deframed"] < 1e-4 and full["info"]["n"] == J
    with pytest.raises(SystemExit):
        RE.build_bank(c, base, TELL, p=3)


def test_resonance_is_the_norm_of_engram_times_r():
    c, base = _GCortex(), _st(_pc())
    b = RE.build_bank(c, base, TELL, p=0, r=2)
    pc = _pc()
    _, _, R = RE.read_r(pc, pc.cortex.pipe.encode("User: my cat\n\n"), base)
    res = RE.resonance(b["keys"], R)
    for j in range(len(TELL)):
        for t in range(R.shape[0]):
            want = sum(float((b["eng"][j][3 * l + 1][h] @ R[t, l, h]).norm())
                       for l in range(pc.L) for h in range(pc.H))
            assert abs(float(res[t, j]) - want) < 1e-4 * max(want, 1.0)


def test_gate_null_fires_on_five_percent_and_margin_selects():
    g = torch.Generator().manual_seed(1)
    null = torch.rand(2000, 4, generator=g)
    gate = RE.Gate(torch.zeros(4, 1, 1, 1, 1), null)
    assert abs(gate.null["union_fire"] - RE.NULL_FIRE) < 0.002
    assert gate.null["fire_after_margin"] <= gate.null["union_fire"]
    Z = torch.tensor([[gate.theta + 1.0, gate.theta + 0.9, 0, 0], [gate.theta + 2.0, 0, 0, 0]])
    q = gate._qualify(Z)
    assert q.tolist() == [False, True]


# ------------------------------------------------------------------ the wrapper
def _rc(arm, gain=1.0, theta=None):
    c, base = _GCortex(), _st(_pc())
    pc = _pc()
    b = RE.build_bank(c, base, TELL, p=0, r=2)
    gate = RE.Gate(b["keys"], RE.null_resonance(pc, base, b["keys"], ["User: hi there\n\nAssistant: hello\n\n"]))
    if theta is not None:
        gate.theta = theta
    facts = [(f"{s}.", q, k) for s, q, k in zip(TELL, ["my cat?", "my dog?", "my fish?"], ["pixel", "bolt", "nemo"])]
    return RE.ResonantCortex(pc, base, arm, b, gain, gate=gate, qmap=RE.question_map(facts),
                             wrong=RE.derangement(3, 7)), pc, base, b


def test_nothing_added_is_the_plain_call_exactly():
    rc, pc, base, _ = _rc("rse", theta=float("inf"))
    ids = pc.cortex.pipe.encode("User: my cat?\n\nAssistant: ok\n\nUser: and?\n\nAssistant:")
    with torch.no_grad():
        a, sa = rc(ids, base)
        b, sb = pc(ids, base)
    assert torch.equal(a, b) and all(torch.equal(x, y) for x, y in zip(sa, sb))
    assert rc.calls["turns"] == 2 and rc.calls["added"] == 0
    rc2, pc2, base2, _ = _rc("oracle1", gain=4.0)
    ids = pc2.cortex.pipe.encode("User: not a told question\n\nAssistant:")
    with torch.no_grad():
        assert torch.equal(rc2(ids, base2)[0], pc2(ids, base2)[0])


def test_oracle_adds_own_or_sibling_delta_before_assistant():
    for arm in ("oracle1", "oracle_wrong", "sum12"):
        rc, pc, base, b = _rc(arm, gain=2.0)
        pipe = pc.cortex.pipe
        u, a = pipe.encode("User: my dog?\n\n"), pipe.encode("Assistant:")
        with torch.no_grad():
            got, gst = rc(u + a, base)
            l1, st = pc(u, base)
            d = {"oracle1": b["raw"][1], "oracle_wrong": b["raw"][rc.wrong[1]],
                 "sum12": [None if x is None else sum(e[i] for e in b["raw"]) for i, x in enumerate(b["raw"][0])]}[arm]
            l2, st2 = pc(a, Cortex.add_delta(st, d, 2.0))
        assert torch.allclose(got, torch.cat([l1, l2]), atol=1e-6) and not torch.allclose(got, pc(u + a, base)[0])
        assert all(torch.allclose(x, y, atol=1e-6) for x, y in zip(gst, st2)), arm
    assert RE.derangement(3, 7) != [0, 1, 2] and all(i != j for i, j in enumerate(RE.derangement(12, 8)))


def test_gated_fire_adds_the_winner_and_sham_a_random_engram():
    rc, pc, base, b = _rc("rse", gain=1.0, theta=-1e9)
    rc.gate.margin = 0.0
    ids = pc.cortex.pipe.encode("User: my fish?\n\nAssistant:")
    with torch.no_grad():
        rc(ids, base)
    assert rc.calls["added"] == 1
    rec = rc.decide_text("my fish?")
    assert rec["fired"] and rec["j"] in range(3) and isinstance(rec["token"], str)
    sh, *_ = _rc("rse_sham", theta=-1e9)
    sh.gate.margin = 0.0
    u = pc.cortex.pipe.encode("User: my fish?\n\n")
    R = RE.read_r(pc, u, base)[2]
    js = set()
    for _ in range(30):
        _, r = sh.choose(u, R)
        js.add(r["sham_j"])
    assert js == {0, 1, 2}


def test_user_turns_finds_each_assistant_after_a_user_turn():
    pipe = _pc().cortex.pipe
    ids = pipe.encode("Hi\n\nUser: a\n\nAssistant: b\n\nUser: c\n\nAssistant:")
    t = RE.user_turns(pipe, ids)
    assert [pipe.decode(ids[u:a]) for u, a in t] == ["User: a\n\n", "User: c\n\n"]
    assert RE.user_turns(pipe, pipe.encode("Assistant: hi")) == []


# ------------------------------------------------------------------ echo
def test_echo_statements_hold_no_told_key_and_echo_rule():
    keys = [k for _, _, k in FACTS]
    for s in RE.ECHO_STATEMENTS:
        assert not any(k in s.lower() for k in keys), s
    assert len(RE.ECHO_STATEMENTS) == 24 and all(s.startswith("My ") for s in RE.ECHO_STATEMENTS[:12])
    tell = [s for s, _, _ in FACTS]
    assert RE.echo_hit("I love Pixel!", keys, tell) == "key:pixel"
    assert RE.echo_hit("pixels everywhere", keys, tell) is None          # whole word only
    assert RE.echo_hit("Well my cat is called Tom", keys, tell) == "4gram:my cat is called"
    assert RE.echo_hit("That sounds nice.", keys, tell) is None


# ------------------------------------------------------------------ the harness
def test_rse_arms_run_forward_only_and_report(tmp_path, monkeypatch):
    monkeypatch.setenv("COMMIT", "abc")
    for arm in RE.ARMS:
        u = _unit(tmp_path, arm, tag=arm, rse_gain=2.0, rse_pca=0)
        r, e = u["result"], u["engagement"]
        assert e["backwards"] == 0 and r["adapter_norm"] == 0.0 and e["kind"] == "rse", arm
        for k in ("recall", "paraphrase", "heldout_kl_dev", "echo", "dev_never_false_recall"):
            assert k in r, (arm, k)
        assert r["echo_n"] == 24 and e["rse"]["gain"] == 2.0
        if arm in RE.GATED:
            d = e["rse"]["diag"]
            assert {"told_own_fire", "told_wrong_fire", "never_fire", "heldout_turn_fire", "echo_stmt_fire"} <= set(d)
            assert abs(e["rse"]["null"]["union_fire"] - RE.NULL_FIRE) < 0.01


def _head_tfs():
    try:
        src = subprocess.run(["git", "-C", str(REPO), "show", "HEAD:brain/experiments/three_factor_sleep.py"],
                             capture_output=True, text=True, check=True).stdout
    except Exception:
        pytest.skip("git HEAD not readable")
    spec = importlib.util.spec_from_loader("tfs_head", loader=None)
    m = importlib.util.module_from_spec(spec)
    sys.modules["tfs_head"] = m
    exec(compile(src, "tfs_head", "exec"), m.__dict__)
    return m


def test_reference_unit_unchanged_vs_head_and_echo_diag_only_adds(tmp_path, monkeypatch):
    monkeypatch.setenv("COMMIT", "abc")
    H = _head_tfs()
    a = _run_args(tmp_path, seed=7, arm_list=["no_sleep"], out_dir=str(tmp_path / "h"), tag="h", dev_only=True)
    H.run_units(a, _GCortex(), _st(_pc()), **_kw())
    old = json.load(open(H.unit_path(a.out_dir, "h", 7, "no_sleep")))
    new = _unit(tmp_path, "no_sleep", tag="h2")
    for u in (old, new):
        u.pop("elapsed_s"), u.pop("tag")
    assert json.dumps(old, sort_keys=True) == json.dumps(new, sort_keys=True)
    ed = _unit(tmp_path, "no_sleep", tag="ed", echo_diag=True)
    assert {k: v for k, v in ed["result"].items() if k in new["result"]} == new["result"]
    assert {"echo", "echo_n", "echo_items", "dev_never_false_recall"} <= set(ed["result"]) - set(new["result"])
    assert ed["explore"] == {"dev_only": True, "echo_diag": True}


def test_rse_switch_without_rse_arm_and_bad_settings_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("COMMIT", "abc")
    a = _run_args(tmp_path, seed=7, arm_list=["no_sleep"], out_dir=str(tmp_path / "x"), tag="x", rse_gain=2.0)
    with pytest.raises(SystemExit, match="rse_gain"):
        T.run_units(a, _GCortex(), _st(_pc()), **_kw())
    for bad in (dict(rse_gain=-1.0), dict(rse_gain=float("nan")), dict(rse_rank=0), dict(rse_pca=-1)):
        a = _run_args(tmp_path, seed=7, arm_list=["rse"], out_dir=str(tmp_path / "y"), tag="y", **bad)
        with pytest.raises(SystemExit):
            T.run_units(a, _GCortex(), _st(_pc()), **_kw())


def test_summarize_reads_the_unit(tmp_path, monkeypatch):
    monkeypatch.setenv("COMMIT", "abc")
    _unit(tmp_path, "rse", tag="one", rse_gain=4.0, rse_pca=1)
    spec = importlib.util.spec_from_file_location("xr", REPO / "tools/engine/specs/explore_resonant_engram.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    row = m.summarize(bundle(str(tmp_path / "one"), "*.json"), {})
    assert row["arm"] == "rse" and row["gain"] == 4.0 and row["p"] == 1 and row["backwards"] == 0
    assert row["echo/24"] is not None and row["own_fire"] is not None


def test_real_spec_renders_every_variant(monkeypatch):
    s = core.Spec.find("explore_resonant_engram_01b", REPO)
    assert s.explore and s.seeds == [7, 8] and len(s.grid) == 14 and s.todo() is None and s.smoke["params"]
    assert len(s.explore_items()) == 28
    got = {}
    monkeypatch.setattr(T, "cmd_run", lambda a: got.__setitem__("a", a))
    arms = set()
    for name, seed, params in s.explore_items() + [("smoke", 7, s.smoke["params"])]:
        cmd = s.render(seed, params, "/o.json", job=name)
        argv = shlex.split(cmd.split(" -m brain.experiments.three_factor_sleep ", 1)[1].split(" > ", 1)[0])
        T.main(argv)
        a = got.pop("a")
        a.arm_list = a.arms.split(",")
        assert len(a.arm_list) == 1 and a.seed == seed and a.dev_only and a.tag == "explore", name
        on = T.explore_switches(a)
        if name.endswith("_ref_s7") or name.endswith("_ref_s8"):
            assert on.get("echo_diag") is True and not any(k.startswith("rse_") for k in on), name
        else:
            assert a.rse_gain in (1.0, 2.0, 4.0) and f"--rse-gain {a.rse_gain:g}" in params, name
        arms |= set(a.arm_list)
    assert arms == {"no_sleep", "gradient_rank"} | set(RE.ARMS)
