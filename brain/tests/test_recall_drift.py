# Capability: Sleep consolidation
# Record: brain/research/2026-11-29-recall-per-drift-candidates.md
# Expected-fail: none (plumbing on a tiny random cortex; no model weights)
"""recall_drift switches: at neutral values the night is brain.sleep.sleep exactly (losses and adapters); each switch
reaches its code path (advantage weights mean 1 and change the night; cycles rescore and stop; dreams are seeded,
re-dreamt on schedule and join the keep set); bad combinations are refused; the harness carries the record into the
unit and the explore spec's summarize reads it through the real bundler."""
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from brain.experiments import recall_drift as R
from brain.experiments import three_factor_sleep as T
from brain.sleep import sleep
from brain.tests.test_source_tag import _Cortex
from brain.tests.test_three_factor_sleep import EPS, GEN, _kw, _pc, _run_args, _st
from tools.engine.bundle import bundle

REPO = Path(__file__).resolve().parents[2]


def _adapters(pc):
    return [p.detach().clone() for p in pc.parameters()]


def _night(fn, steps=6, rank=False, **kw):
    pc = _pc()
    if rank:
        T.reparam_rank(pc, 3)
    st = _st(pc)
    info = {}
    extra = {"info": info} if fn is R.night else {}
    losses = fn(pc, st, EPS, GEN, steps=steps, lr=1e-2, kl_weight=1.0, seed=5, **extra, **kw)
    return losses, _adapters(pc), info, pc


@pytest.mark.parametrize("rank", [False, True])
def test_neutral_night_is_brain_sleep_exactly(rank):
    l0, a0, _, _ = _night(sleep, rank=rank)
    l1, a1, info, _ = _night(R.night, rank=rank)
    assert l0 == l1 and all(torch.equal(x, y) for x, y in zip(a0, a1))
    assert info["switches"] == {} and info["steps_run"] == 6


def test_gain_is_nonnegative_and_weights_mean_one():
    pc = _pc(0.1)
    ids = pc.cortex.pipe.encode(EPS[0][0])
    cold, rein, g = R.token_gain(pc, _st(pc), ids)
    assert pc.enabled and len(g) == len(ids) - 1 and float(g.min()) >= 0
    assert torch.allclose(g, (rein - cold).clamp(min=0))
    w = R.gain_weights(g, 2.0)
    assert abs(float(w.mean()) - 1) < 1e-5
    assert torch.equal(R.gain_weights(torch.zeros(4), 1.0), torch.ones(4))


def test_advantage_changes_the_night():
    l0, a0, _, _ = _night(R.night)
    l1, a1, info, _ = _night(R.night, adv_power=2.0)
    assert l0 != l1 and not all(torch.equal(x, y) for x, y in zip(a0, a1))
    assert info["switches"] == {"adv_power": 2.0} and 0 < info["gain_top_share"] <= 1


def test_cycles_rescore_and_stop():
    _, _, info, _ = _night(R.night, steps=8, cycles=4)
    assert len(info["priority_ce"]) == 4 and len(info["priority_ce"][0]) == len(EPS) and info["steps_run"] == 8
    _, a, info, pc0 = _night(R.night, steps=8, cycles=2, stop_ce=1e9)   # every episode "held" -> no step
    assert info["stopped_at"] == 0 and info["steps_run"] == 0
    assert all(torch.equal(x, y) for x, y in zip(a, _adapters(_pc())))


def test_dreams_are_seeded_redreamt_and_kept():
    _, a1, i1, _ = _night(R.night, steps=7, dream_n=3, dream_len=5, dream_every=3)
    _, a2, i2, _ = _night(R.night, steps=7, dream_n=3, dream_len=5, dream_every=3)
    assert i1["n_dreams"] == 3 and i1["dream_regens"] == 2 and len(i1["dream_samples"]) == 3
    assert i1["dream_samples"] == i2["dream_samples"] and all(torch.equal(x, y) for x, y in zip(a1, a2))
    l0, _, _, _ = _night(R.night, steps=7)
    l1, _, _, _ = _night(R.night, steps=7, dream_n=3, dream_len=5)
    assert l0 != l1                                     # the keep draw now covers the dreams


def test_bad_combinations_are_refused(tmp_path, monkeypatch):
    for bad in ({"stop_ce": 0.5}, {"dream_every": 10}, {"dream_len": 8}, {"cycles": 0}, {"adv_power": -1}):
        with pytest.raises(SystemExit):
            R.check(bad)
    monkeypatch.setenv("COMMIT", "abc")
    a = _run_args(tmp_path, seed=7, arm_list=["no_sleep"], out_dir=str(tmp_path / "x"), tag="x", adv_power=1.0)
    with pytest.raises(SystemExit, match="adv_power"):
        T.run_units(a, _Cortex(), _st(_pc()), **_kw())


def test_harness_unit_carries_the_record_and_summarize_reads_it(tmp_path, monkeypatch):
    monkeypatch.setenv("COMMIT", "abc")
    out = tmp_path / "one"
    a = _run_args(tmp_path, seed=7, arm_list=["gradient_rank"], out_dir=str(out), tag="x", dev_only=True,
                  adv_power=1.0, cycles=2, dream_n=2, dream_len=4)
    T.run_units(a, _Cortex(), _st(_pc()), **_kw())
    u = json.load(open(T.unit_path(a.out_dir, "x", 7, "gradient_rank")))
    assert u["explore"] == {"dev_only": True, "adv_power": 1.0, "cycles": 2, "dream_n": 2, "dream_len": 4}
    rd = u["engagement"]["recall_drift"]
    assert rd["switches"] == {"adv_power": 1.0, "cycles": 2, "dream_n": 2, "dream_len": 4} and rd["n_dreams"] == 2
    spec = importlib.util.spec_from_file_location("xr", REPO / "tools/engine/specs/explore_recall_drift.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    row = m.summarize(bundle(str(out), "*.json"), {})
    assert row["arm"] == "gradient_rank" and row["n_dreams"] == 2 and row["steps_run"] == 2
    assert row["recall_per_heldout_kl"] == round(row["recall/12"] / row["heldout_kl_dev"], 2)
    with pytest.raises(ValueError):
        m.summarize({"units": {}}, {})
