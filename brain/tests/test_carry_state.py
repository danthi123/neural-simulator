# Capability: Lifelong learning / uncued use (the working context persists across sessions and nights)
# Record: _scratch_cs/BARS.md; brain/research/2026-12-25-teaching-uncued-use-design.md sections 9-12
# Expected-fail: none (mechanics on the real 0.1B cortex, CPU)
"""Brain(carry_state=False) (switch, default OFF): the working state and recent replies are saved with the home and loaded at the
next open; probes start from a clone of the carried state and commit nothing.

(a) OFF (unset and False) is byte-identical to REF (the last commit without the switch): replies over two sessions with a night,
    the state, the night's adapters, meta.json keys, the home's file list (no carried_state.pt), info keys (no carry_state);
(b) ON round-trips the exact state tensors (dtype and values) and the recent replies; the reopened session speaks from them and
    records source carried with the token count; a home without the file starts from birth;
(c) probes (life_weekly.probe_arm, _fresh) start every question from the loaded state, leave the trunk's carried file and the probe
    Brain's loaded copy unchanged, and record the engagement per row; carry_state False on the same trunk = the birth state;
(d) life_long --carry-state: OFF JSON unchanged; ON adds carry_state to brain_kw and the res key, and intact-birth probes the intact
    arm with carry_state False.
Run: CPUSIM_REMOTE=0 bash tools/cpusim.sh 4 -- python -m pytest brain/tests/test_carry_state.py --basetemp=_scratch/cs_pytest  (also BRAIN_HOIST_TMIX=0)
"""
import hashlib
import importlib.util
import json
import os
import random
import subprocess
import sys
import tempfile

import numpy as np
import pytest
import torch

from brain import clock
from brain.brain import Brain, CARRY_FILE

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REF = "3904c9c6d"   # the last commit without Brain(carry_state) (pinned; its brain.py = 590130790's)
T0 = 1_800_000_000.0
TELL = ["My cat is called Pixel.", "I drive a red Volvo.", "My sister Marguerite lives in Bergen."]
CONV = ["Hi again! Do you remember my name?", "What is my cat called?", "Any idea for my weekend?"]
KW = dict(sleep_on_restart=False, sleep_steps=3, sleep_seed=7, inquiry=None)


@pytest.fixture(scope="module")
def cx():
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


def _seed():
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)


def _talk(b, turns):
    _seed()
    out = []
    for t in turns:
        r, info = b.hear(t)
        out.append((r, sorted(info)))
    return out


def _adapters(b):
    p = b.cortex.plastic
    return {} if p is None else {k: v.detach().clone() for k, v in p.state_dict().items()}


def _ref_module(rel: str, name: str, ref: str = REF):
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{ref}:{rel}"], capture_output=True, text=True, check=True).stdout
    except Exception:
        pytest.skip(f"{ref} not available")
    os.makedirs(os.path.join(ROOT, "_scratch"), exist_ok=True)   # on disk, git-ignored (never /tmp: RAM)
    with tempfile.TemporaryDirectory(prefix="ref_cs_", dir=os.path.join(ROOT, "_scratch")) as tmp:
        path = os.path.join(tmp, f"_ref_{name}_cs_test.py")
        with open(path, "w") as fh:
            fh.write(src)
        spec = importlib.util.spec_from_file_location(f"brain._ref_{name}_cs_test", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    return mod


def _two_sessions(cls, home, cx, kw):
    """Session 1 (tellings + talk), save, a night (reopen with sleep_on_restart), session 2 talk. -> record."""
    _ticks()
    try:
        b = cls(home, cortex=cx, **KW, **kw)
        rec = {"s1": _talk(b, TELL + CONV)}
        b.save()
        b.release()
        b = cls(home, cortex=cx, **{**KW, "sleep_on_restart": True}, **kw)   # restart = the night
        rec["state0"] = [x.clone() for x in b.state]
        rec["s2"] = _talk(b, CONV)
        rec["state"] = [x.clone() for x in b.state]
        rec["adapters"] = _adapters(b)
        b.save()
        rec["meta"] = sorted(json.load(open(os.path.join(home, "meta.json"))))
        rec["files"] = sorted(os.listdir(home))
        b.release()
        return rec
    finally:
        clock.set(None)


# ---------------------------------------------------------------- (a) OFF = REF, byte for byte
def test_off_is_byte_identical_to_ref(cx, tmp_path):
    ref_b = _ref_module("brain/brain.py", "brain")
    out = {tag: _two_sessions(cls, str(tmp_path / tag), cx, kw)
           for tag, cls, kw in (("ref", ref_b.Brain, {}), ("unset", Brain, {}), ("off", Brain, {"carry_state": False}))}
    r = out["ref"]
    for tag in ("unset", "off"):
        o = out[tag]
        assert o["s1"] == r["s1"] and o["s2"] == r["s2"]
        assert all(torch.equal(a, c) for a, c in zip(o["state0"], r["state0"]))
        assert all(torch.equal(a, c) for a, c in zip(o["state"], r["state"]))
        assert o["adapters"].keys() == r["adapters"].keys() and all(torch.equal(o["adapters"][k], r["adapters"][k]) for k in r["adapters"])
        assert o["meta"] == r["meta"] and o["files"] == r["files"] and CARRY_FILE not in o["files"]
        assert all("carry_state" not in keys for _, keys in o["s1"] + o["s2"])
    # session 2 starts from birth with the switch off
    b = Brain(str(tmp_path / "off"), cortex=cx, **KW)
    try:
        assert all(torch.equal(x, y) for x, y in zip(b.state, b.base))
    finally:
        b.release()


# ---------------------------------------------------------------- (b) ON round-trips the exact state
def test_on_round_trips_exact_state_and_continues(cx, tmp_path):
    home = str(tmp_path / "on")
    _ticks()
    try:
        b = Brain(home, cortex=cx, carry_state=True, **KW)
        assert b.carry_record() == {"source": "birth", "tokens": 0, "tokens_since_load": 0, "nights": 0}
        res = _talk(b, TELL + CONV)
        assert all("carry_state" in keys for _, keys in res)
        saved = [x.clone() for x in b.state]
        recent = list(b._recent_replies)
        tokens = b._carry_tokens
        assert tokens > 0 and not all(torch.equal(x, y) for x, y in zip(saved, b.base))
        b.save()
        b.release()
        blob = torch.load(os.path.join(home, CARRY_FILE), map_location="cpu", weights_only=True)
        assert len(blob["state"]) == len(saved) and blob["recent"] == recent and blob["tokens"] == tokens
        assert all(x.dtype == y.dtype and torch.equal(x, y) for x, y in zip(blob["state"], saved))
        # reopen with a night: the state is the saved one exactly (the night changes synapses, not the working state)
        b2 = Brain(home, cortex=cx, carry_state=True, **{**KW, "sleep_on_restart": True})
        assert b2.meta["sleeps"] == 1
        assert all(x.dtype == y.dtype and x.device == y.device and torch.equal(x, y) for x, y in zip(b2.state, saved))
        assert b2._recent_replies == recent
        _seed()
        _, info = b2.hear(CONV[1])
        assert info["carry_state"] == {"source": "carried", "tokens": tokens, "tokens_since_load": 0, "nights": 1}
        assert b2._carry_since > 0 and b2._carry_tokens == tokens + b2._carry_since
        b2.save()
        b2.release()
        # the same home opened with the switch off ignores the file: the birth state
        b3 = Brain(home, cortex=cx, **KW)
        assert all(torch.equal(x, y) for x, y in zip(b3.state, b3.base)) and b3._recent_replies == []
        b3.release()
        # a home lived without the switch, then opened with it: no file, the birth state
        h2 = str(tmp_path / "plain")
        b4 = Brain(h2, cortex=cx, **KW)
        b4.hear(TELL[0])
        b4.save()
        b4.release()
        b5 = Brain(h2, cortex=cx, carry_state=True, **KW)
        assert b5.carry_record()["source"] == "birth" and all(torch.equal(x, y) for x, y in zip(b5.state, b5.base))
        b5.release()
    finally:
        clock.set(None)


def test_carried_state_changes_the_reply_read(cx, tmp_path):
    """The carried state is what session 2 reads from: the next-token logits after a turn differ from the birth state's."""
    home = str(tmp_path / "h")
    _ticks()
    try:
        b = Brain(home, cortex=cx, carry_state=True, **KW)
        _talk(b, TELL)
        b.save()
        b.release()
        b2 = Brain(home, cortex=cx, carry_state=True, **KW)
        lc, _ = b2.cortex.read("User: What is my cat called?\n\nAssistant:", b2.state)
        lb, _ = b2.cortex.read("User: What is my cat called?\n\nAssistant:", b2.base)
        assert not torch.allclose(lc.float(), lb.float())
        b2.release()
    finally:
        clock.set(None)


# ---------------------------------------------------------------- (c) probes do not mutate the carried state
def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def test_probes_start_from_the_carried_clone_and_commit_nothing(cx, tmp_path):
    from brain.eval import life, life_weekly as LW
    trunk, work = str(tmp_path / "trunk"), str(tmp_path / "work")
    _ticks()
    try:
        b = Brain(trunk, cortex=cx, carry_state=True, **KW)
        _talk(b, TELL)
        b.sleep()
        b.save()
        tok = b._carry_tokens
        saved = [x.clone() for x in b.state]
        b.release()
        sha0 = _sha(os.path.join(trunk, CARRY_FILE))
        qs = [{"qid": f"q{i}", "kind": "uu", "wall": None, "text": t, "item": None, "meta": {}} for i, t in enumerate(CONV)]
        ctx = {"cat": {}}

        class Sim:
            def to(self, t):
                pass
        kw = {"sleep_seed": 7, "inquiry": None, "sleep_steps": 3}
        v = LW.probe_arm(trunk, cx, "intact", qs, ctx, Sim(), 7, {**kw, "carry_state": True}, work)
        vb = LW.probe_arm(trunk, cx, "intact", qs, ctx, Sim(), 7, {**kw, "carry_state": False}, work)
        assert _sha(os.path.join(trunk, CARRY_FILE)) == sha0
        assert all(r["carry_state"] == {"source": "carried", "tokens": tok, "tokens_since_load": 0, "nights": 1} for r in v["rows"])
        assert all("carry_state" not in r for r in vb["rows"])
        # direct: in a probe Brain, every question starts from the loaded state exactly
        pb = Brain(trunk, cortex=cx, lock=True, carry_state=True, **{**KW, **life.arm_kw("intact", kw)})
        try:
            assert all(torch.equal(x, y) for x, y in zip(pb.state, saved))
            for q in CONV:
                LW._fresh(pb)
                snap = LW._snapshot(pb)
                pb.hear(q)
                LW._restore(pb, snap)
                assert not all(torch.equal(x, y) for x, y in zip(pb.state, saved))   # the turn did advance the state ...
                LW._fresh(pb)
                assert all(torch.equal(x, y) for x, y in zip(pb.state, saved))       # ... and the next question starts over
                assert all(torch.equal(x, y) for x, y in zip(pb._carry0[0], saved))  # the loaded copy is untouched
                assert pb._carry_tokens == tok and pb._carry_since == 0
        finally:
            pb.release()
        assert _sha(os.path.join(trunk, CARRY_FILE)) == sha0
    finally:
        clock.set(None)


# ---------------------------------------------------------------- (d) life_long --carry-state
def test_life_long_flag_off_inert_on_adds_its_keys(tmp_path, monkeypatch):
    from brain.eval import life, life_weekly as LW, life_long as LL
    from brain.tests.test_life_long import tiny
    calls = []

    def fake_live(trunk, cortex, day, ledger, sim, seed, brain_kw, sleeps, *a, **k):
        calls.append(("live", dict(brain_kw)))
        rows = [{"day": day["day"], "kind": t["kind"], "you": t["text"], "brain": "ok", "recalled": None, "item": t["item"]}
                for t in day["turns"]]
        return rows, {"night": day["day"], "live_seconds": 0.0, "seconds": 0.0, "slept": True}

    def fake_probe(trunk, cortex, arm, qs, ctx, sim, seed, brain_kw, work):
        calls.append((arm, dict(brain_kw)))
        rows = []
        for pos, q in enumerate(qs):
            r = LW.score_row(q, "ok", None, ctx)
            r["pos"] = pos
            rows.append(r)
        return {"arm": arm, "rows": rows, "summary": LW.summarize(rows), "seconds": 0.0, "dropped_probe_episodes": 0,
                "dropped_probe_qids": [], "use_touched_questions": 0}
    monkeypatch.setattr(life, "live_day", fake_live)
    monkeypatch.setattr(LW, "probe_arm", fake_probe)
    monkeypatch.setattr(LW, "free_gpu", lambda: None)

    def go(tag, arms, **kw):
        calls.clear()
        r = LL.run(object(), tiny(), 7, str(tmp_path / tag / "h"), str(tmp_path / tag / "o"), arms=arms, log=lambda *_: None, **kw)
        r = json.loads(json.dumps(r, default=str))
        for k in ("timing", "provenance", "host"):
            r.pop(k, None)
        return r, list(calls)
    base, c0 = go("a", ("intact", "both-off"))
    off, c1 = go("b", ("intact", "both-off"), carry=False)
    assert json.dumps(base, sort_keys=True) == json.dumps(off, sort_keys=True) and "carry_state" not in off
    assert all("carry_state" not in kw for _, kw in c0)
    with pytest.raises(ValueError, match="intact-birth"):
        go("c", ("intact", "intact-birth"))
    on, c2 = go("d", ("intact", "intact-birth", "both-off"), carry=True)
    assert on["carry_state"] == {"on": True, "birth_arms": ["intact-birth"]} and on["brain_kw"]["carry_state"] is True
    assert all(kw.get("carry_state") is True for a, kw in c2 if a == "live")
    probes = [(a, kw["carry_state"]) for a, kw in c2 if a != "live"]
    assert ("intact", True) in probes and ("intact", False) in probes and ("both-off", True) in probes
    assert set(on["cp"][next(iter(on["cp"]))]["arms"]) == {"intact", "intact-birth", "both-off"}
    ap = LL.build_parser()
    assert ap.parse_args(["--life", "x", "--seed", "1", "--out", "o"]).carry_state is False
