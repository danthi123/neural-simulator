# Capability: Sleep consolidation
# Record: brain/research/2026-11-28-explore-store-form.md
# Expected-fail: none (plumbing on a tiny random cortex; no model weights)
"""The EXPLORE switches of three_factor_sleep run (--grad-freeze, --rank-learn-b, --rank-b-init, --dev-only): OFF they
leave every unit identical to the registered run (byte for byte bar the wall clock); ON each reaches its code path
(the frozen factor does not move, the learned one does, the fan B is the same draw rescaled); a switch whose arm is
not run is refused; the explore spec's summarize reads a real unit through the real bundler."""
import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch

from brain.experiments import three_factor_sleep as T
from brain.tests.test_source_tag import _Cortex
from brain.tests.test_three_factor_sleep import _kw, _pc, _run_args, _st
from tools.engine.bundle import bundle

REPO = Path(__file__).resolve().parents[2]
ARMS2 = ["gradient", "gradient_rank"]


def _units(tmp_path, sub, **kw):
    a = _run_args(tmp_path, seed=7, arm_list=list(kw.pop("arms", ARMS2)), out_dir=str(tmp_path / sub), tag="x", **kw)
    T.run_units(a, _Cortex(), _st(_pc()), **_kw())
    return {arm: json.load(open(T.unit_path(a.out_dir, "x", 7, arm))) for arm in a.arm_list}


def _strip(u):
    return {k: v for k, v in u.items() if k != "elapsed_s"}


def test_switches_off_leave_units_identical(tmp_path, monkeypatch):
    monkeypatch.setenv("COMMIT", "abc")
    old = _units(tmp_path, "old")                                            # args without the new attributes at all
    new = _units(tmp_path, "new", **dict(T.EXPLORE_DEFAULTS))               # the CLI defaults, explicitly
    for arm in ARMS2:
        assert json.dumps(_strip(old[arm]), sort_keys=True) == json.dumps(_strip(new[arm]), sort_keys=True), arm
        assert "explore" not in new[arm]


def test_grad_freeze_a_learns_b_only(tmp_path, monkeypatch):
    monkeypatch.setenv("COMMIT", "abc")
    ref = _units(tmp_path, "ref", arms=["no_sleep", "gradient"])
    fz = _units(tmp_path, "fz", arms=["gradient"], grad_freeze="A")["gradient"]
    a0 = ref["no_sleep"]["result"]["factor_norms"][0]                       # A's random init, untouched by no_sleep
    assert fz["result"]["factor_norms"][0] == a0 and fz["result"]["factor_norms"][1] > 0
    assert ref["gradient"]["result"]["factor_norms"][0] != a0                # the registered arm moves A
    assert fz["explore"] == {"grad_freeze": "A"} and fz["engagement"]["loss_end"] < fz["engagement"]["loss_start"]


def test_rank_learn_b_and_fan_reach_the_rank_arm(tmp_path, monkeypatch):
    monkeypatch.setenv("COMMIT", "abc")
    ref = _units(tmp_path, "ref", arms=["gradient_rank"])["gradient_rank"]
    lb = _units(tmp_path, "lb", arms=["gradient_rank"], rank_learn_b=True)["gradient_rank"]
    fan = _units(tmp_path, "fan", arms=["gradient_rank"], rank_b_init="fan")["gradient_rank"]
    assert lb["result"]["factor_norms"][1] != ref["result"]["factor_norms"][1]   # B moved
    assert "B learned" in lb["engagement"]["parameterisation"] and lb["explore"] == {"rank_learn_b": True}
    assert fan["result"]["factor_norms"][1] < ref["result"]["factor_norms"][1]   # B smaller, still fixed
    assert "N(0,1/n_out)" in fan["engagement"]["parameterisation"]


def test_fan_is_the_same_draw_rescaled_and_frozen():
    p, q = _pc(), _pc()
    T.reparam_rank(p, 3)
    T.gradient_rank_sleep(q, None, [], [], sleep=lambda *a, **k: [], steps=0, lr=0.0, kl_weight=1.0, seed=3,
                          b_init="fan")
    for s in p.B_k:
        for Bp, Bq in ((p.B_k[s], q.B_k[s]), (p.B_v[s], q.B_v[s])):
            assert torch.allclose(Bq, Bp * math.sqrt(Bp.shape[0] / Bp.shape[1])) and not Bq.requires_grad
    with pytest.raises(ValueError):
        T.gradient_rank_sleep(_pc(), None, [], [], sleep=lambda *a, **k: [], steps=0, lr=0.0, kl_weight=1.0, seed=3,
                              b_init="bad")


def test_switch_without_its_arm_is_refused_and_dev_only_drops_the_verdict_half(tmp_path, monkeypatch):
    monkeypatch.setenv("COMMIT", "abc")
    with pytest.raises(SystemExit, match="grad_freeze"):
        _units(tmp_path, "a", arms=["gradient_rank"], grad_freeze="A")
    with pytest.raises(SystemExit, match="rank_learn_b"):
        _units(tmp_path, "b", arms=["gradient"], rank_learn_b=True)
    a = _run_args(tmp_path, seed=42, arm_list=["no_sleep"], out_dir=str(tmp_path / "d"), tag="x", dev_only=True)
    T.run_units(a, _Cortex(), _st(_pc()), **_kw())
    r = json.load(open(T.unit_path(a.out_dir, "x", 42, "no_sleep")))
    assert r["result"]["heldout_kl"] is None and math.isfinite(r["result"]["heldout_kl_dev"]) and r["explore"] == {"dev_only": True}


def test_explore_summarize_reads_a_bundled_unit(tmp_path, monkeypatch):
    monkeypatch.setenv("COMMIT", "abc")
    _units(tmp_path, "one", arms=["gradient_rank"], rank_learn_b=True, dev_only=True)
    spec = importlib.util.spec_from_file_location("xs", REPO / "tools/engine/specs/explore_store_form.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    row = m.summarize(bundle(str(tmp_path / "one"), "*.json"), {})
    assert row["arm"] == "gradient_rank" and row["recall/12"] in range(0, 3) and row["seconds"] >= 0
    assert all(isinstance(row[k], float) for k in ("generic_kl", "heldout_kl_dev", "replay_end", "adapter_norm", "norm_B"))
    assert row["replay_end"] < row["replay_start"]
    with pytest.raises(ValueError):
        m.summarize({"units": {}}, {})
