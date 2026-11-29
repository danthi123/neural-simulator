# Capability: Sleep consolidation
# Record: brain/research/2026-11-29-recall-per-drift-candidates.md (candidate 4)
# Expected-fail: none (plumbing on a tiny random cortex; no model weights)
"""Engram allocation (recall_drift alloc_k / alloc_lock): off is brain.sleep.sleep exactly; k = rank (every unit) is the
neutral night up to float rounding; each episode writes only into the units it was allocated (untouched units stay
at their start exactly); the lock damps and steers allocation as specified; bad settings are refused; the harness
carries the record into the unit; the explore_where_written_01b spec renders every variant through the real CLI with
the right model, and its summarize reads the record through the real bundler."""
import importlib.util
import json
import shlex
from pathlib import Path

import pytest
import torch

from brain.experiments import recall_drift as R
from brain.experiments import three_factor_sleep as T
from brain.plastic_cortex import PlasticCortex
from brain.sleep import sleep
from brain.tests.test_source_tag import _Cortex
from brain.tests.test_three_factor_sleep import EPS, GEN, _kw, _run_args, _st
from tools.engine import core
from tools.engine.bundle import bundle

REPO = Path(__file__).resolve().parents[2]
RANK = 4


def _pc4():
    torch.manual_seed(1)
    return PlasticCortex(_Cortex(), rank=RANK)


def _night(fn, steps=6, rank=True, eps=EPS, **kw):
    pc = _pc4()
    if rank:
        T.reparam_rank(pc, 3)
    start = [p.detach().clone() for p in pc.parameters()]
    info = {}
    extra = {"info": info} if fn is R.night else {}
    losses = fn(pc, _st(pc), eps, GEN, steps=steps, lr=1e-2, kl_weight=1.0, seed=5, **extra, **kw)
    return losses, pc, start, info


@pytest.mark.parametrize("rank", [False, True])
def test_off_is_brain_sleep_and_all_units_is_neutral(rank):
    l0, p0, _, _ = _night(sleep, rank=rank)
    l1, p1, _, i1 = _night(R.night, rank=rank)
    assert l0 == l1 and all(torch.equal(x, y) for x, y in zip(p0.parameters(), p1.parameters()))
    assert "alloc" not in i1 and i1["switches"] == {}
    l2, p2, _, i2 = _night(R.night, rank=rank, alloc_k=RANK)            # every unit allocated: the same night
    assert all(abs(a - b) < 1e-4 for x, y in zip(l0, l2) for a, b in zip(x, y))
    assert all(torch.allclose(x, y, atol=1e-6) for x, y in zip(p0.parameters(), p2.parameters()))
    assert i2["alloc"]["episodes"] == len(EPS) and i2["switches"] == {"alloc_k": RANK}


def test_allocate_picks_most_excitable_and_lock_damps_held_units():
    e = {"g": torch.tensor([3.0, 2.0, 1.0, 0.0], dtype=torch.float64)}
    own = {"g": [None, 0, None, None]}
    sc = R.allocate(e, own, 1, 2, 1.0)
    assert sc["g"].tolist() == [1, 1, 0, 0] and own["g"] == [1, 0, None, None]
    own = {"g": [None, 0, None, None]}
    sc = R.allocate(e, own, 1, 2, 0.1)                                   # unit 1 held by episode 0: 0.2 < 1
    assert sc["g"].tolist() == [1, 0, 1, 0] and own["g"] == [1, 0, 1, None]
    own = {"g": [None, 0, 0, 0]}
    sc = R.allocate(e, own, 1, 2, 0.1)                                   # chosen though held: written at 0.1 x lr
    assert torch.allclose(sc["g"], torch.tensor([1, 0.1, 0, 0], dtype=torch.float64))


@pytest.mark.parametrize("rank", [False, True])
def test_one_episode_writes_only_its_k_units(rank):
    _, pc, start, info = _night(R.night, rank=rank, eps=EPS[:1], alloc_k=1)
    moved = 0
    for name, r, pl in R.unit_groups(pc):
        changed = set()
        for p, ax in pl:
            p0 = start[[id(q) for q in pc.parameters()].index(id(p))]
            d = (p.detach() - p0).abs().sum(1 - ax)
            changed |= set(torch.nonzero(d).flatten().tolist())
        assert len(changed) <= 1, name
        moved += len(changed)
    assert moved > 0 and info["alloc"]["episodes"] == 1 and info["alloc"]["overlap"] is None


def test_unowned_units_stay_exact_and_record_is_sane():
    _, pc, start, info = _night(R.night, steps=8, alloc_k=1, alloc_lock=0.1)
    ids = [id(q) for q in pc.parameters()]
    for name, r, pl in R.unit_groups(pc):
        A, ax = pl[0]
        d = (A.detach() - start[ids.index(id(A))]).abs().sum(0)
        assert 0 < int((d > 0).sum()) <= len(EPS), name               # k = 1 per episode: at most 2 units moved
    al = info["alloc"]
    assert al["episodes"] == len(EPS) and 0 < al["units_owned_share"] <= 1 and 0 <= al["overlap"] <= 1
    _, _, _, i2 = _night(R.night, steps=8, alloc_k=1, alloc_lock=0.1)
    assert i2["alloc"] == al                                             # deterministic


def test_bad_alloc_settings_are_refused(tmp_path, monkeypatch):
    for bad in ({"alloc_lock": 0.5}, {"alloc_k": -1}, {"alloc_k": 2, "alloc_lock": 0.0},
                {"alloc_k": 2, "alloc_lock": 1.5}, {"alloc_k": 1.5}):
        with pytest.raises(SystemExit):
            R.check(bad)
    with pytest.raises(SystemExit, match="rank"):
        _night(R.night, alloc_k=RANK + 1)
    monkeypatch.setenv("COMMIT", "abc")
    a = _run_args(tmp_path, seed=7, arm_list=["no_sleep"], out_dir=str(tmp_path / "x"), tag="x", alloc_k=2)
    with pytest.raises(SystemExit, match="alloc_k"):
        T.run_units(a, _Cortex(), _st(_pc4()), **_kw())


def test_harness_unit_carries_alloc_and_summarize_reads_it(tmp_path, monkeypatch):
    monkeypatch.setenv("COMMIT", "abc")
    out = tmp_path / "one"
    a = _run_args(tmp_path, seed=7, arm_list=["gradient_rank"], out_dir=str(out), tag="x", dev_only=True,
                  alloc_k=1, alloc_lock=0.1, steps=8)
    T.run_units(a, _Cortex(), _st(_pc4()), **_kw())
    u = json.load(open(T.unit_path(a.out_dir, "x", 7, "gradient_rank")))
    assert u["explore"] == {"dev_only": True, "alloc_k": 1, "alloc_lock": 0.1}
    assert u["engagement"]["recall_drift"]["alloc"]["episodes"] == len(EPS)        # 8 steps: both episodes drawn
    spec = importlib.util.spec_from_file_location("xw", REPO / "tools/engine/specs/explore_where_written.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    row = m.summarize(bundle(str(out), "*.json"), {})
    assert row["arm"] == "gradient_rank" and row["alloc_overlap"] is not None and 0 < row["alloc_owned"] <= 1
    assert row["recall_per_heldout_kl"] == round(row["recall/12"] / row["heldout_kl_dev"], 2)


def test_real_spec_renders_every_variant_with_its_model(monkeypatch):
    s = core.Spec.find("explore_where_written_01b", REPO)
    assert s.explore and s.seeds == [7, 8] and len(s.grid) <= 16 and s.todo() is None and s.smoke["params"]
    got = {}
    monkeypatch.setattr(T, "cmd_run", lambda a: got.__setitem__("a", a))
    for name, seed, params in s.explore_items() + [("smoke", 7, s.smoke["params"])]:
        cmd = s.render(seed, params, "/o.json", job=name)
        argv = shlex.split(cmd.split(" -m brain.experiments.three_factor_sleep ", 1)[1].split(" > ", 1)[0])
        T.main(argv)
        a = got.pop("a")
        a.arm_list = a.arms.split(",")
        assert len(a.arm_list) == 1 and a.seed == seed and a.dev_only and a.tag == "explore", name
        on = T.explore_switches(a)
        assert ("alloc_k" in on) == ("--alloc-k" in params) and ("alloc_lock" in on) == ("--alloc-lock" in params)
        want = "0.4b" if name.startswith(("q_", "smoke")) else "0.1b"
        assert want in a.model and "{" not in a.model, (name, a.model)
