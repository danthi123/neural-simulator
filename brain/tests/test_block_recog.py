"""Recognition-gated reinstatement (Brain(block_recog="onset"), default OFF; brain/SCAFFOLDS.md). CPU, 0.1B cortex."""
import os

import pytest
import torch

import brain.brain as BRAIN
from brain import clock

T0 = 1_800_000_000.0
TELL = ["My cat is called Pixel.", "I drive a red Volvo.", "My sister's name is Marguerite."]


@pytest.fixture(scope="module")
def cortex01():
    from brain.cortex import Cortex, resolve_model
    try:
        path = resolve_model("0.1b")
    except Exception:
        pytest.skip("no 0.1B cortex")
    if not os.path.exists(path):
        pytest.skip("no 0.1B cortex")
    return Cortex(model_path=path, device="cpu")


def _ticks():
    t = iter(range(10 ** 7))
    clock.set(lambda: T0 + next(t) * 1e-3)


def _brain(home, cortex, steps=3, **kw):
    from brain.brain import Brain
    return Brain(home, cortex=cortex, sleep_on_restart=False, sleep_steps=steps, sleep_seed=7, inquiry=None, **kw)


def test_switch_values_and_needs_blocks(tmp_path, cortex01):
    assert BRAIN.BLOCK_RECOG_MODES == (None, "onset") and (BRAIN.RECOG_THETA, BRAIN.RECOG_KAPPA) == (1.0, 1.0)
    with pytest.raises(ValueError):
        _brain(str(tmp_path / "a"), cortex01, synapse_blocks="night", block_recog="wake")
    with pytest.raises(ValueError):
        _brain(str(tmp_path / "b"), cortex01, block_recog="onset")
    b = _brain(str(tmp_path / "c"), cortex01, synapse_blocks="night")
    assert b.block_recog is None and b.last_block_recog_record is None
    b.release()


def _released_life(tmp_path, cortex01, steps=40):
    """Night 1 stores TELL in block 1; block 1 is then released at gain 0; day 2 re-tells TELL[0] and tells a new fact."""
    _ticks()
    home = str(tmp_path / "h")
    b = _brain(home, cortex01, steps=steps, synapse_blocks="night", block_recog="onset")
    for t in TELL:
        b.hear(t)
    b.sleep()
    rec1 = b.last_block_recog_record
    p = b.cortex.plastic
    p.hold_block(0)
    p.release_block(0)
    b._adapters_dirty = True
    b.cortex.refresh()
    b.hear(TELL[0])
    b.hear("My bicycle is painted bright green.")
    return b, p, rec1


def test_recognition_scores_and_gain_rule(tmp_path, cortex01, monkeypatch):
    b, p, rec1 = _released_life(tmp_path, cortex01)
    assert rec1["blocks"] == []   # night 1: no block existed at onset
    eps = b._night_episodes()
    texts = [f"{e.text}\n\n" for e in eps]
    told = texts.index(f"User: {TELL[0]}\n\n")
    new = [i for i, t in enumerate(texts) if "bicycle" in t][0]
    rng = torch.get_rng_state()
    monkeypatch.setattr(BRAIN, "RECOG_THETA", 1e6)   # never reached: gains stay 0, scores still recorded
    r = b._recognise_blocks(p, eps)
    assert torch.equal(rng, torch.get_rng_state())   # no RNG drawn
    blk = r["blocks"][0]
    assert blk["label"] == "night1" and not blk["skipped"] and blk["target"] == 0.0
    assert all(bool((g == 0).all()) for g in p.blocks[0].gains())
    assert blk["scores"][told] > blk["scores"][new]   # the block recognises what it stored more than a new fact
    assert blk["r_max"] == max(blk["scores"])
    monkeypatch.setattr(BRAIN, "RECOG_THETA", blk["r_max"] - 0.5)   # target 0.5
    r = b._recognise_blocks(p, eps)
    assert abs(r["blocks"][0]["target"] - 0.5) < 1e-3   # r_max is recorded rounded to 4 places
    assert all(torch.allclose(g, torch.full_like(g, 0.5), atol=1e-3) for g in p.blocks[0].gains())
    monkeypatch.setattr(BRAIN, "RECOG_THETA", -1e6)   # gains never go down: max(g, target)
    r = b._recognise_blocks(p, eps)
    assert all(bool((g == 1).all()) for g in p.blocks[0].gains())
    assert p.blocks[0].trainable   # still released (the night's own loss trains it afterwards)
    b.release()
    clock.set(None)


def test_held_and_full_blocks_are_skipped(tmp_path, cortex01, monkeypatch):
    b, p, _ = _released_life(tmp_path, cortex01, steps=3)
    p.hold_block(0)
    monkeypatch.setattr(BRAIN, "RECOG_THETA", -1e6)
    r = b._recognise_blocks(p, b._night_episodes())
    assert r["blocks"][0]["skipped"] and r["blocks"][0]["held"]
    assert all(bool((g == 0).all()) for g in p.blocks[0].gains())   # the hold (the runner's lesion) is never overridden
    p.release_block(0)
    with torch.no_grad():
        for g in p.blocks[0].gains():
            g.fill_(1.0)
    r = b._recognise_blocks(p, b._night_episodes())
    assert r["blocks"][0]["skipped"] and not r["blocks"][0]["held"]
    b.release()
    clock.set(None)


def test_sleep_runs_recognition_before_replay(tmp_path, cortex01, monkeypatch):
    b, p, _ = _released_life(tmp_path, cortex01, steps=3)
    monkeypatch.setattr(BRAIN, "RECOG_THETA", -1e6)
    seen = {}
    real = BRAIN.replay_into_cortex

    def spy(plastic, *a, **kw):
        seen["g"] = [g.detach().clone() for g in plastic.blocks[0].gains()]
        return real(plastic, *a, **kw)
    monkeypatch.setattr(BRAIN, "replay_into_cortex", spy)
    b.sleep()
    assert all(bool((g == 1).all()) for g in seen["g"])   # raised before the first replay step
    assert b.last_block_recog_record["blocks"][0]["target"] == 1.0
    b.release()
    clock.set(None)
