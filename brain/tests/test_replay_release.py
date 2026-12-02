# Capability: Lifelong learning
# Record: brain/experiments/results/2026-11-28-test2-read/VERDICT.md (B drifts every night: LG-FIX 0/6, n15 KL 12-17x n1)
# Expected-fail: none (mechanics only: selection, step scaling, RNG, off = unchanged; effects are measured on lives)
"""Brain(replay_release=...) on the stub cortex with the fake deterministic adapter forward of test_replay_priority."""
import pytest

import brain.brain as bb
from brain.brain import Brain
from brain.tests.test_replay_priority import _brain, night  # noqa: F401  (fixture)


def _run(home, monkeypatch=None, rho=None, **kw):
    if rho is not None:
        monkeypatch.setattr(bb, "RELEASE_RHO", rho)
    b = _brain(home, **kw)
    b.sleep()
    return b


def test_off_is_unchanged(tmp_path, night):
    a = _run(str(tmp_path / "a"))
    b = _run(str(tmp_path / "b"), replay_release=None)
    assert night[0]["eps"] == night[1]["eps"] and night[0]["seed"] == night[1]["seed"]
    assert a.last_release_record is None and b.last_release_record is None


def test_all_labile_keeps_every_episode_and_full_steps(tmp_path, night, monkeypatch):
    off = _run(str(tmp_path / "off"))
    on = _run(str(tmp_path / "on"), monkeypatch, rho=0.0, replay_release="labile")
    r = on.last_release_record
    assert r["n_labile"] == r["n_kept"] == r["n_episodes"] > 0
    assert r["steps"] == r["steps_full"] == off.sleep_cfg["steps"]
    assert night[0]["eps"] == night[1]["eps"] and night[0]["seed"] == night[1]["seed"]   # same replay, same draws


def test_nothing_labile_replays_nothing(tmp_path, night, monkeypatch):
    on = _run(str(tmp_path / "on"), monkeypatch, rho=1e9, replay_release="labile")
    r = on.last_release_record
    assert r["n_labile"] == r["n_kept"] == 0 and r["steps"] == 0
    assert night[0]["eps"] == []
    assert on.meta["sleeps"] == 1   # the night still counts


def test_partial_release_scales_steps_and_random_matches_the_count(tmp_path, night, monkeypatch):
    probe = _run(str(tmp_path / "p"), monkeypatch, rho=0.0, replay_release="labile")
    ratios = sorted(x["nll_on"] / x["nll_off"] for x in probe.last_release_record["rows"])
    assert len(set(ratios)) > 1, "the fake forward must give different ratios"
    rho = (ratios[0] + ratios[-1]) / 2
    lab = _run(str(tmp_path / "l"), monkeypatch, rho=rho, replay_release="labile")
    rnd = _run(str(tmp_path / "r"), monkeypatch, rho=rho, replay_release="random")
    rl, rr = lab.last_release_record, rnd.last_release_record
    assert 0 < rl["n_kept"] < rl["n_episodes"]
    assert all(x["kept"] == x["labile"] for x in rl["rows"])
    assert rl["steps"] == int(rl["steps_full"] * rl["n_kept"] / rl["n_episodes"] + 0.5)
    assert rr["n_kept"] == rr["n_labile"] == rl["n_labile"] and rr["steps"] == rl["steps"]
    assert len(night[-1]["eps"]) == len(night[-2]["eps"]) == rl["n_kept"]
    rnd2 = _run(str(tmp_path / "r2"), monkeypatch, rho=rho, replay_release="random")
    assert [x["kept"] for x in rnd2.last_release_record["rows"]] == [x["kept"] for x in rr["rows"]]   # seeded


def test_bad_values_raise(tmp_path):
    with pytest.raises(ValueError):
        _brain(str(tmp_path / "a"), replay_release="all")
    with pytest.raises(ValueError):
        _brain(str(tmp_path / "b"), replay_release="labile", replay_priority="loss")
