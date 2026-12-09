# Capability: Lifelong learning
# Record: brain/research/2026-12-09-silent-replay-step0-prereg.md
# Expected-fail: none (mechanics only: OFF byte-identity, a silent episode is never replayed, persistence)
"""Episode.silent (declared scaffold, default False): the night's replay skips a silent episode; nothing else changes.

OFF = no silent episode: a night and episodes.json are byte-identical to the Brain before the field existed (REF, the
commit the field was added on), on the real 0.1B cortex on the CPU. The selection and persistence tests run on the stub.
"""
import importlib.util
import json
import os
import subprocess
import sys

import pytest
import torch

from brain import clock
from brain.brain import Brain
from brain.hippocampus import Episode
from brain.tests.test_brain_key_switch import KW, ROOT, StubCortex
from brain.tests.test_replay_priority import night  # noqa: F401  (fixture: fake replay, records each night's episodes)

REF = "8c4ad39b3"   # the last commit without Episode.silent (pinned, so the OFF test stays a comparison with the old code)
T0 = 1_800_000_000.0
TELL = ["My cat is called Pixel.", "I drive a red Volvo.", "My sister's name is Marguerite."]


def _ref_module(rel: str, name: str):
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{REF}:{rel}"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip(f"{REF} not available")
    path = os.path.join(ROOT, "brain", f"_ref_{name}_silent_test.py")
    with open(path, "w") as fh:
        fh.write(src)
    try:
        spec = importlib.util.spec_from_file_location(f"brain._ref_{name}_silent_test", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    finally:
        os.remove(path)
    return mod


def _ticks():
    t = iter(range(10 ** 7))
    clock.set(lambda: T0 + next(t) * 1e-3)


# ---------------------------------------------------------------- OFF: byte-identical on the real 0.1B cortex (CPU)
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


def _live_and_sleep(mod, home, cortex):
    _ticks()
    torch.manual_seed(0)
    import random

    import numpy as np
    random.seed(0)
    np.random.seed(0)
    b = mod.Brain(home, cortex=cortex, sleep_on_restart=False, sleep_steps=6, sleep_seed=7, inquiry=None)
    for t in TELL:
        b.hear(t)
    b.save()
    losses = b.sleep()
    b.save()
    ad = {k: v.detach().clone() for k, v in b.cortex.plastic.state_dict().items()}
    b.release()
    clock.set(None)
    return losses, ad, open(os.path.join(home, "episodes.json"), "rb").read()


def test_off_night_and_index_are_byte_identical_to_ref(tmp_path, cortex01):
    ref = _ref_module("brain/brain.py", "brain")
    l_ref, a_ref, j_ref = _live_and_sleep(ref, str(tmp_path / "ref"), cortex01)
    l_new, a_new, j_new = _live_and_sleep(sys.modules["brain.brain"], str(tmp_path / "new"), cortex01)
    assert l_ref == l_new                                    # the same night, step for step
    assert a_ref.keys() == a_new.keys() and all(torch.equal(a_ref[k], a_new[k]) for k in a_ref)
    assert j_ref == j_new                                    # episodes.json byte for byte
    assert b'"silent"' not in j_new


# ---------------------------------------------------------------- selection and persistence (stub cortex)
def _stub_brain(home, **kw):
    b = Brain(home, cortex=StubCortex(), **KW, **kw)
    for t in TELL:
        b.hear(t)
    return b


def _texts(eps):
    return [t for t, _ in eps]


def test_silent_episode_is_never_replayed(tmp_path, night):
    b = _stub_brain(str(tmp_path / "h"))
    told = [e for e in b.hippocampus.episodes if e.text == f"User: {TELL[1]}"]
    assert len(told) == 1
    told[0].silent = True
    for _ in range(3):   # night after night; new tellings in between are replayed
        b.hear("I play the cello on Sundays.")
        b.sleep()
    for n in night:
        assert f"User: {TELL[1]}\n\n" not in _texts(n["eps"])
        assert f"User: {TELL[0]}\n\n" in _texts(n["eps"]) and f"User: {TELL[2]}\n\n" in _texts(n["eps"])
    assert told[0] not in b._night_episodes() and told[0] in b.hippocampus.episodes   # kept, not deleted
    assert b.hippocampus.best(b.cortex, b.base, TELL[1])[0] is not None               # recall still sees the store


def test_off_replays_every_episode(tmp_path, night):
    b = _stub_brain(str(tmp_path / "h"))
    b.sleep()
    assert _texts(night[0]["eps"]) == [f"{e.text}\n\n" for e in b.hippocampus.episodes]
    assert b._night_episodes() == list(b.hippocampus.episodes)


def test_all_silent_night_replays_nothing_and_counts(tmp_path, night):
    b = _stub_brain(str(tmp_path / "h"))
    for e in b.hippocampus.episodes:
        e.silent = True
    b.sleep()
    assert night[0]["eps"] == [] and b.meta["sleeps"] == 1


def test_save_load_round_trip(tmp_path):
    _ticks()
    home = str(tmp_path / "h")
    b = _stub_brain(home)
    b.save()
    off = open(os.path.join(home, "episodes.json"), "rb").read()
    assert b'"silent"' not in off                               # OFF: the field is never written
    target = next(e for e in b.hippocampus.episodes if e.text == f"User: {TELL[0]}")
    target.silent = True
    b.save()
    rows = json.load(open(os.path.join(home, "episodes.json")))
    assert [r.get("silent") for r in rows] == [True if r["text"] == f"User: {TELL[0]}" else None for r in rows]
    on = open(os.path.join(home, "episodes.json"), "rb").read()
    b.release()
    b2 = Brain(home, cortex=StubCortex(), **KW)
    assert [e.silent for e in b2.hippocampus.episodes] == [e.text == f"User: {TELL[0]}" for e in b2.hippocampus.episodes]
    b2.save()
    assert open(os.path.join(home, "episodes.json"), "rb").read() == on   # load + save is a fixed point
    for e in b2.hippocampus.episodes:
        e.silent = False
    b2.save()
    assert open(os.path.join(home, "episodes.json"), "rb").read() == off  # un-silenced = the OFF bytes again
    b2.release()
    clock.set(None)


def test_default_is_false():
    assert Episode(text="x", delta=[], key=None).silent is False
