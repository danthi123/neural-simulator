# Capability: Sleep consolidation
# Record: brain/experiments/results/2026-11-28-translation-s1a-read.md (DELTA / DELTA-NOTEXT)
# Expected-fail: none (plumbing on a tiny random cortex; no model weights)
"""Standing state (three_factor_sleep explore arm "standing"): off = the registered harness (no default arm, switch or
unit byte changes; g 0 reproduces no_sleep exactly); the standing state is base + g x combine(Hippocampus.reinstate
deltas) on the chosen layers; the arm makes zero backward passes and changes no weight; the standing delta reaches every
conversation start, the KL prompts included (the KL reference is the plain start: no free drift); bad settings are
refused; the explore_standing_state_01b spec renders every variant through the real CLI and summarize reads the unit."""
import importlib.util
import json
import shlex
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from brain.cortex import Cortex
from brain.experiments import standing_state as S
from brain.experiments import three_factor_sleep as T
from brain.hippocampus import Hippocampus
from brain.plastic_cortex import PlasticCortex
from brain.tests.test_source_tag import _Cortex
from brain.tests.test_three_factor_sleep import EPS, _kw, _pc, _run_args, _st
from tools.engine import core
from tools.engine.bundle import bundle

REPO = Path(__file__).resolve().parents[2]


class _HCortex(_Cortex):
    """The stub cortex with the raw Cortex's read / delta API (read = the pretrained forward, never mutates state)."""
    matrix_delta = Cortex.matrix_delta
    key_of = staticmethod(Cortex.key_of)
    add_delta = staticmethod(Cortex.add_delta)

    def __init__(self):
        super().__init__()
        g = torch.get_rng_state()
        self._rd = PlasticCortex(self, rank=2)
        torch.set_rng_state(g)
        self._rd.enabled = False

    def read(self, text, state=None):
        with torch.no_grad():
            lg, st = self._rd(self.pipe.encode(text), state)
        return lg[-1], st


def _unit(tmp_path, arm, tag="x", **kw):
    a = _run_args(tmp_path, seed=7, arm_list=[arm], out_dir=str(tmp_path / tag), tag=tag, dev_only=True, **kw)
    T.run_units(a, _HCortex(), _st(_pc()), **_kw())
    return json.load(open(T.unit_path(a.out_dir, tag, 7, arm)))


# ------------------------------------------------------------------ off = identical
def test_off_default_arms_switches_and_units_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv("COMMIT", "abc")
    assert "standing" not in T.ARMS and T.EXPLORE_ARMS == ("standing",)
    assert T.ARMS == ("no_sleep", "gradient", "three_factor", "tf_shuffled", "tf_wrong_sign", "gradient_rank")
    a = _run_args(tmp_path, arm_list=list(T.ARMS))
    assert T.explore_switches(a) == {}                    # no ss_* attribute at all: defaults, nothing on
    for k, v in (("ss_gain", 1.0), ("ss_combine", "mean"), ("ss_layers", "all")):
        setattr(a, k, v)
    assert T.explore_switches(a) == {}                    # the CLI defaults: nothing on
    ns = _unit(tmp_path, "no_sleep", tag="ns")
    assert "explore" in ns and ns["explore"] == {"dev_only": True} and "standing" not in ns["engagement"]
    pc = PlasticCortex(_HCortex(), rank=2)              # the plain read-out on a fresh cortex: the same numbers
    from brain.experiments.sleep_probe import evaluate
    r = evaluate(pc, _st(_pc()), ["pixel", "bolt"])
    assert {k: ns["result"][k] for k in r} == json.loads(json.dumps(r))


def test_gain_zero_standing_reproduces_no_sleep_exactly(tmp_path, monkeypatch):
    monkeypatch.setenv("COMMIT", "abc")
    ns = _unit(tmp_path, "no_sleep", tag="ns")
    z = _unit(tmp_path, "standing", tag="z", ss_gain=0.0)
    assert z["result"] == ns["result"]
    assert z["result"]["generic_kl"] == 0.0 and z["result"]["heldout_kl_dev"] == 0.0
    assert z["engagement"]["standing"]["standing_norm"] == 0.0


# ------------------------------------------------------------------ the standing state
def test_standing_state_is_base_plus_gain_times_combined_reinstatement():
    c, base = _HCortex(), _st(_pc())
    hc = Hippocampus()
    for t, s in EPS:
        hc.store(c, base, S.telling_of(t), speaker="User", salience=s)
    ds = [[x - b for x, b in zip(hc.reinstate(c, base, e), base)] for e in hc.episodes]
    mean = [sum(d[i] for d in ds) / len(ds) for i in range(len(base))]
    info = {}
    st = S.standing_state(c, base, EPS, gain=0.5, combine="mean", layers="all", info=info)
    for i, (x, b) in enumerate(zip(st, base)):
        assert torch.allclose(x, b + 0.5 * mean[i] if i % 3 == 1 else b, atol=1e-6), i
    assert any(float((x - b).abs().max()) > 0 for x, b in zip(st, base))
    sm = S.standing_state(c, base, EPS, gain=0.5, combine="sum")
    assert all(torch.allclose(y - b, len(EPS) * (x - b), atol=1e-6) for x, y, b in zip(st, sm, base))
    lo = S.standing_state(c, base, EPS, gain=0.5, layers="lo")
    hi = S.standing_state(c, base, EPS, gain=0.5, layers="hi")
    L = len(base) // 3
    for i in range(len(base)):
        low = i // 3 < L // 2
        assert torch.equal(lo[i], st[i] if low else base[i]) and torch.equal(hi[i], base[i] if low else st[i]), i
    assert info["n_episodes"] == len(EPS) and info["hc_gain"] == Hippocampus.GAIN and info["backwards"] == 0
    assert info["hippocampus_at_test"] is False and S.telling_of("User: My cat is Pixel.\n\nAssistant: Ok.\n\n") == \
        "My cat is Pixel."


def test_no_backward_counts_and_refuses():
    cnt = {}
    w = torch.ones(2, requires_grad=True)
    with pytest.raises(RuntimeError, match="forward-only"):
        with S.no_backward(cnt):
            with torch.enable_grad():
                (w * 2).sum().backward()
    assert cnt["backwards"] == 1 and w.grad is None
    (w * 2).sum().backward()                             # restored outside the block
    assert w.grad is not None


def test_arm_makes_zero_backward_passes_and_changes_no_weight(tmp_path, monkeypatch):
    monkeypatch.setenv("COMMIT", "abc")
    seen = {"n": 0}
    orig = torch.Tensor.backward

    def spy(*a, **k):
        seen["n"] += 1
        return orig(*a, **k)

    monkeypatch.setattr(torch.Tensor, "backward", spy)
    u = _unit(tmp_path, "standing", ss_gain=1.0)
    assert seen["n"] == 0 and u["engagement"]["backwards"] == 0 and u["engagement"]["steps_run"] == 0
    assert u["result"]["adapter_norm"] == 0.0 and u["engagement"]["forwards"] == len(EPS)
    g = _unit(tmp_path, "gradient", tag="g")                 # the spy does see a night's backward passes
    assert seen["n"] > 0 and g["engagement"]["backwards"] > 0


# ------------------------------------------------------------------ no free drift
def test_standing_delta_reaches_questions_and_kl_prompts(tmp_path, monkeypatch):
    monkeypatch.setenv("COMMIT", "abc")
    u = _unit(tmp_path, "standing", ss_gain=1.0)
    r, calls = u["result"], u["engagement"]["standing"]["calls"]
    assert r["generic_kl"] > 0 and r["heldout_kl_dev"] > 0       # the KL prompts run from the standing state
    from brain.experiments.local_rule_v2 import split_prompts
    from brain.experiments.mix_night_screen import PROMPTS
    dev_p, _ = split_prompts(PROMPTS, T.PROMPTS_SHA256)
    facts = _kw()["facts"]
    # every conversation start: questions (12 recall + 12 paraphrase + never-told in evaluate) + graded + KL "on" passes
    from brain.experiments.facts import FACTS, PARA
    from brain.experiments.sleep_probe import GENERIC, NEVER_TOLD
    assert r["false_recall"] == 0              # so each never-told question is asked once per key (evaluate's any())
    n_ask = len(FACTS) + len(PARA[:len(FACTS)]) + len(NEVER_TOLD) * len(_kw()["keys_all"])
    assert calls["standing"] == n_ask + len(GENERIC) + len(facts) + len(dev_p)
    assert calls["plain"] == len(GENERIC) + len(dev_p)               # only the KL reference runs from the plain start
    # the generic KL is exactly KL(pretrained @ standing || pretrained @ plain start)
    c, base = _HCortex(), _st(_pc())
    st = S.standing_state(c, base, EPS, gain=1.0)
    pc = PlasticCortex(c, rank=2)
    pc.enabled = False
    with torch.no_grad():
        kl = sum(float(F.kl_div(F.log_softmax(pc(ids, st)[0], -1), F.log_softmax(pc(ids, base)[0], -1),
                                log_target=True, reduction="batchmean"))
                 for ids in (c.pipe.encode(g) for g in GENERIC)) / len(GENERIC)
    assert abs(kl - r["generic_kl"]) < 1e-6


# ------------------------------------------------------------------ refusals, spec, summarize
def test_bad_settings_are_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("COMMIT", "abc")
    for bad in ((-1.0, "mean", "all"), (float("nan"), "mean", "all"), (1.0, "max", "all"), (1.0, "mean", "mid")):
        with pytest.raises(SystemExit):
            S.check(*bad)
    a = _run_args(tmp_path, seed=7, arm_list=["no_sleep"], out_dir=str(tmp_path / "x"), tag="x", ss_gain=2.0)
    with pytest.raises(SystemExit, match="ss_gain"):
        T.run_units(a, _HCortex(), _st(_pc()), **_kw())
    a = _run_args(tmp_path, seed=7, arm_list=["standing"], out_dir=str(tmp_path / "y"), tag="y", ss_gain=-1.0)
    with pytest.raises(SystemExit, match="gain"):
        T.run_units(a, _HCortex(), _st(_pc()), **_kw())


def test_summarize_reads_the_unit(tmp_path, monkeypatch):
    monkeypatch.setenv("COMMIT", "abc")
    u = _unit(tmp_path, "standing", tag="one", ss_gain=0.5, ss_combine="sum")
    assert u["explore"] == {"dev_only": True, "ss_gain": 0.5, "ss_combine": "sum"}
    spec = importlib.util.spec_from_file_location("xs", REPO / "tools/engine/specs/explore_standing_state.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    row = m.summarize(bundle(str(tmp_path / "one"), "*.json"), {})
    assert row["arm"] == "standing" and row["ss_gain"] == 0.5 and row["ss_combine"] == "sum" and row["backwards"] == 0
    assert row["recall_per_heldout_kl"] == round(row["recall/12"] / row["heldout_kl_dev"], 2)
    with pytest.raises(ValueError):
        m.summarize({"units": {}}, {})


def test_real_spec_renders_every_variant(monkeypatch):
    s = core.Spec.find("explore_standing_state_01b", REPO)
    assert s.explore and s.seeds == [7, 8] and len(s.grid) <= 12 and s.todo() is None and s.smoke["params"]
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
        assert all(x in T.ARMS + T.EXPLORE_ARMS for x in a.arm_list) and "0.1b" in a.model, name
        on = T.explore_switches(a)
        assert ("ss_gain" in on) == ("--ss-gain" in params and a.ss_gain != 1.0), name
        arms |= set(a.arm_list)
    assert arms == {"no_sleep", "gradient_rank", "standing"}
