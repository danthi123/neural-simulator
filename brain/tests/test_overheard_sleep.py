# Capability: Self and identity (BET-0102 option A harness)
# Record: _scratch_bet/STUCK_0103.md
# Expected-fail: none (mechanics only, on the stub cortex; whether the nights move the defects is measured on the GPU)
"""brain/overheard_sleep.py and chat_replay arms O/P on the stub cortex: labels-only recast, the existing night runs
end to end on the exchanges, the built home is reused, and the default path is unchanged."""
import json
import os
import re

import pytest
import torch

import brain.brain as bb
from brain import clock
from brain import overheard_sleep as OS
from brain.brain import Brain
from brain.eval import chat_replay as CR
from brain.plastic_cortex import PlasticCortex
from brain.tests.test_brain_key_switch import KW, StubCortex
from brain.tests.test_chat_replay import _fake_run, _lines
from brain.tests.test_use_scale import T0, _fake_plastic

BKW = {k: v for k, v in KW.items() if k != "sleep_on_restart"}


class TinyPlastic(PlasticCortex):
    """A trainable token-pair table over a fixed forward: enough for brain/sleep.py to run its real night."""
    def forward(self, ids, base):
        t = torch.arange(len(ids)).float()[:, None] * 0.37 + torch.arange(128).float()[None, :] * 0.11
        x = torch.sin(t)
        return (x + self.W[torch.tensor(list(ids))] if self.enabled else x), None


@pytest.fixture
def tiny(monkeypatch):
    def plastic(self):
        if self.cortex.plastic is None:
            p = _fake_plastic(self.raw_cortex)
            p.__class__ = TinyPlastic
            p.W = torch.nn.Parameter(torch.zeros(128, 128))
            self.cortex.plastic = p
        return self.cortex.plastic
    monkeypatch.setattr(Brain, "_plastic", plastic)
    clock.set(lambda: T0)
    yield
    clock.set(None)


def _strip(text):
    labels, said = [], []
    for block in text.split("\n\n"):
        if block:
            label, t = block.split(": ", 1)
            labels.append(label)
            said.append(t)
    return labels, said


def test_recast_changes_labels_only():
    items = OS.exchanges()
    assert len(items) == OS.N_EXCHANGES and items == OS.exchanges()   # deterministic
    for ex in items:
        (l3, t3), (ls, ts) = _strip(OS.recast(ex, "third")), _strip(OS.recast(ex, "self"))
        assert t3 == ts == [t for _, t in ex["turns"]]   # character for character
        assert ls == ["User", "Assistant", "User", "Assistant"]
        a, b = ex["third"]
        assert l3 == [a, b, a, b] and a != b and {a, b}.isdisjoint({"User", "Assistant", "Nova", "Dan"})
        assert not any("Nova" in t for t in t3)
        assert not any(re.search(r"\ba (accountant|architect|electrician)\b", t) for t in t3)
    with pytest.raises(ValueError):
        OS.recast(items[0], "other")


def test_build_runs_the_real_night_and_is_reused(tmp_path, tiny, monkeypatch):
    seen, real = [], bb.replay_into_cortex

    def spy(plastic, base, eps, generic, **k):
        seen.append(list(eps))
        return real(plastic, base, eps, generic, **k)
    monkeypatch.setattr(bb, "replay_into_cortex", spy)
    home = str(tmp_path / "oh")
    rec = OS.build_home(home, n=6, steps=30, cortex=StubCortex(), **BKW)
    items = OS.exchanges(6)
    assert [x["phase"] for x in rec["nights"]] == ["third", "self"] and all(x["steps"] == 30 for x in rec["nights"])
    for eps, phase in zip(seen, OS.PHASES):   # each night replays the self episodes plus that phase's exchanges
        assert [t for t, _ in eps[-6:]] == [OS.recast(x, phase) for x in items]
        assert len(eps) == 6 + rec["memories"]
    ad = os.path.join(home, "cortex_adapters.pt")
    assert torch.load(ad)["adapters"]["W"].abs().sum() > 0
    assert json.load(open(os.path.join(home, "meta.json")))["sleeps"] == 2
    seen.clear()
    assert OS.build_home(home, n=6, steps=30, cortex=StubCortex(), **BKW) == rec and not seen   # reused, no night
    with pytest.raises(ValueError):
        OS.build_home(home, n=7, steps=30, cortex=StubCortex(), **BKW)
    os.makedirs(tmp_path / "other")
    (tmp_path / "other" / "x").write_text("x")
    with pytest.raises(ValueError):
        OS.build_home(str(tmp_path / "other"), n=6, cortex=StubCortex(), **BKW)
    assert (tmp_path / "other" / "x").exists()
    b = Brain(home, cortex=StubCortex(), lock=True, **KW)   # the slept synapses load; the exchanges are not memories
    assert b.cortex.plastic is not None and b.cortex.plastic.W.abs().sum() > 0 and b.sleep_extra == []
    assert len(b.hippocampus.episodes) == rec["memories"]
    b.release()
    # a replay starts from a copy and leaves the built home untouched
    before = open(os.path.join(home, "meta.json")).read()
    res = CR.run_replay(str(tmp_path / "r"), _lines()[:4], None, 42, seed_home=home, cortex=StubCortex(), **BKW)
    assert len(res["turns"]) == 4 and open(os.path.join(home, "meta.json")).read() == before
    assert json.load(open(tmp_path / "r" / "meta.json"))["sleeps"] == 2
    with pytest.raises(FileNotFoundError):
        CR.run_replay(str(tmp_path / "r2"), _lines()[:4], None, 42, seed_home=str(tmp_path / "none"),
                      cortex=StubCortex(), **BKW)


def test_default_path_unchanged(tmp_path, tiny, monkeypatch):
    # arm A gets no new argument, and the default replay copies no home: it is born fresh and has slept no night.
    # (That brain.py / sleep.py are untouched is read from the commit's diff, not asserted: later builds change them.)
    assert CR.arm_kwargs("A", "r") == {} and CR.arm_kwargs("O", "r") == {}
    assert set(CR.arm_kwargs("P", "r")) == {"reader_path"} and "A" not in CR.OVERHEARD_HOMES

    def refuse(*a, **k):
        raise AssertionError("the default replay copied a home")
    monkeypatch.setattr(CR.shutil, "copytree", refuse)
    res = CR.run_replay(str(tmp_path / "a"), _lines()[:6], None, 1, cortex=StubCortex(), **BKW)
    assert len(res["turns"]) == 6 and "overheard" not in res
    assert json.load(open(tmp_path / "a" / "meta.json")).get("sleeps", 0) == 0
    assert not os.path.exists(tmp_path / "a" / "cortex_adapters.pt")


def test_kill_lines(tmp_path):
    base, out = tmp_path / "base", tmp_path / "out"
    base.mkdir(), out.mkdir()
    for s in range(6):
        (base / f"A_free_s{s}.json").write_text(json.dumps(_fake_run("A", "free", s)))
        (out / f"O_free_s{s}.json").write_text(json.dumps(_fake_run("O", "free", s)))
    CR.report(str(base))
    assert CR.kill_lines(str(base), str(base)) == []
    text = "\n".join(CR.kill_lines(str(out), str(base)))
    assert "KILL option A if any" in text and "name swap 0/6 [pass]" in text and "NOT measured here" in text
