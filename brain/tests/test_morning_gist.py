# Capability: Lifelong learning / uncued use (a bounded, self-written context rebuilt each night, always present)
# Record: _scratch_mg/BARS.md; brain/research/2026-12-25-teaching-uncued-use-design.md (Morning gist, 12-26)
# Expected-fail: none (mechanics on the real 0.1B cortex, CPU)
"""Brain(morning_gist=False) (switch, default OFF): at the end of every night the consolidated cortex writes a bounded gist from its
stored episodes; at open the session (and every probe question) starts from the birth state with that gist read in.

(a) OFF (unset and False) is byte-identical to REF (the last commit without the switch): replies over two sessions with a night, the
    state, the night's adapters, meta.json keys, the home's file list (no morning_gist.json), info keys (no morning_gist);
(b) ON: the night writes the gist (<= cap tokens, read tokens <= read_cap, rebuilt every night), without drawing on any RNG; the reopened
    session starts from exactly raw_cortex.read(GIST_READ, base), records source gist; a fresh home and a gist-less home start from
    birth; the same home opened with the switch off is the birth state; carry_state + morning_gist is refused;
(c) probes (life_weekly.probe_arm, _fresh) start every question from the morning state, leave the gist file unchanged and record the
    engagement per row; morning_gist False on the same trunk = the birth state (the intact-nogist lesion);
(d) life_long --morning-gist: OFF JSON unchanged; ON adds morning_gist to brain_kw and the res key, intact-nogist probes the intact arm
    with morning_gist False; refused together with --carry-state.
Run: CPUSIM_REMOTE=0 bash tools/cpusim.sh 4 -- python -m pytest brain/tests/test_morning_gist.py --basetemp=_scratch/mg_pytest  (also BRAIN_HOIST_TMIX=0)
"""
import hashlib
import json
import os

import pytest
import torch

from brain import clock
from brain.brain import Brain, GIST_FILE, GIST_READ, CARRY_FILE
from brain.tests.test_carry_state import KW, TELL, CONV, _ticks, _seed, _talk, _ref_module, _two_sessions, cx  # noqa: F401

REF = "0c988c147"   # the last commit without Brain(morning_gist) (pinned)


# ---------------------------------------------------------------- (a) OFF = REF, byte for byte
def test_off_is_byte_identical_to_ref(cx, tmp_path):
    ref_b = _ref_module("brain/brain.py", "brain_mg", ref=REF)
    out = {tag: _two_sessions(cls, str(tmp_path / tag), cx, kw)
           for tag, cls, kw in (("ref", ref_b.Brain, {}), ("unset", Brain, {}), ("off", Brain, {"morning_gist": False}))}
    r = out["ref"]
    for tag in ("unset", "off"):
        o = out[tag]
        assert o["s1"] == r["s1"] and o["s2"] == r["s2"]
        assert all(torch.equal(a, c) for a, c in zip(o["state0"], r["state0"]))
        assert all(torch.equal(a, c) for a, c in zip(o["state"], r["state"]))
        assert o["adapters"].keys() == r["adapters"].keys() and all(torch.equal(o["adapters"][k], r["adapters"][k]) for k in r["adapters"])
        assert o["meta"] == r["meta"] and o["files"] == r["files"] and GIST_FILE not in o["files"]
        assert all("morning_gist" not in keys for _, keys in o["s1"] + o["s2"])


# ---------------------------------------------------------------- (b) ON: the night writes, the morning reads
def test_on_writes_gist_at_night_and_session_starts_from_it(cx, tmp_path):
    home = str(tmp_path / "on")
    _ticks()
    try:
        b = Brain(home, cortex=cx, morning_gist=True, **KW)
        assert b.gist_record() == {"source": "birth", "night": None, "tokens": 0, "sha": None}
        assert all(torch.equal(x, y) for x, y in zip(b.state, b.base))
        res = _talk(b, TELL)
        assert all("morning_gist" in keys for _, keys in res)
        b.save()
        b.release()
        assert not os.path.exists(os.path.join(home, GIST_FILE))   # no night yet
        _seed()
        b2 = Brain(home, cortex=cx, morning_gist={"cap": 40, "read_cap": 2000}, **{**KW, "sleep_on_restart": True})   # night 1
        g = json.load(open(os.path.join(home, GIST_FILE)))
        assert g["night"] == 1 and 0 < g["tokens"] <= 40 and g["read_tokens"] <= 2000 and g["episodes_read"] == g["episodes_total"] >= 1
        assert g["sha"] == hashlib.sha256(g["text"].encode()).hexdigest()[:12]
        assert b2.gist_record() == {"source": "gist", "night": 1, "tokens": g["tokens"], "sha": g["sha"]}
        _, want = b2.raw_cortex.read(GIST_READ.format(name="Nova", friend="Dan", gist=g["text"]), b2.base)
        assert all(torch.equal(x, y) for x, y in zip(b2.state, want))
        assert not all(torch.equal(x, y) for x, y in zip(b2.state, b2.base))
        # the gist write draws on no RNG: a rebuild now leaves the torch RNG where it was
        r1 = torch.get_rng_state()
        again = b2._gist_build(clock.now())
        assert torch.equal(r1, torch.get_rng_state()) and again["text"] == g["text"]
        _, info = b2.hear(CONV[1])
        assert info["morning_gist"]["source"] == "gist"
        b2.hear("My brother Tobias repairs bicycles in Leiden.")
        b2.sleep()                                          # night 2: rebuilt from scratch, its own record
        g2 = json.load(open(os.path.join(home, GIST_FILE)))
        assert g2["night"] == 2 and g2["episodes_total"] >= g["episodes_total"]
        b2.save()
        b2.release()
        # the same home opened with the switch off ignores the file: the birth state, no info key
        b3 = Brain(home, cortex=cx, **KW)
        assert all(torch.equal(x, y) for x, y in zip(b3.state, b3.base))
        _, info3 = b3.hear(CONV[0])
        assert "morning_gist" not in info3 and CARRY_FILE not in os.listdir(home)
        b3.release()
        with pytest.raises(ValueError, match="excludes carry_state"):
            Brain(str(tmp_path / "x"), cortex=cx, morning_gist=True, carry_state=True, **KW)
        with pytest.raises(ValueError, match="unknown keys"):
            Brain(str(tmp_path / "y"), cortex=cx, morning_gist={"size": 3}, **KW)
    finally:
        clock.set(None)


def test_gist_changes_the_reply_read(cx, tmp_path):
    """The morning state is what the session reads from: next-token logits after a turn differ from the birth state's."""
    home = str(tmp_path / "h")
    _ticks()
    try:
        b = Brain(home, cortex=cx, morning_gist=True, **KW)
        _talk(b, TELL)
        b.save()
        b.release()
        b2 = Brain(home, cortex=cx, morning_gist=True, **{**KW, "sleep_on_restart": True})
        lc, _ = b2.cortex.read("User: Any idea for my weekend?\n\nAssistant:", b2.state)
        lb, _ = b2.cortex.read("User: Any idea for my weekend?\n\nAssistant:", b2.base)
        assert not torch.allclose(lc.float(), lb.float())
        b2.release()
    finally:
        clock.set(None)


# ---------------------------------------------------------------- (c) probes start from the morning state, commit nothing
def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def test_probes_start_from_the_morning_state_and_commit_nothing(cx, tmp_path):
    from brain.eval import life, life_weekly as LW
    trunk, work = str(tmp_path / "trunk"), str(tmp_path / "work")
    _ticks()
    try:
        b = Brain(trunk, cortex=cx, morning_gist=True, **KW)
        _talk(b, TELL)
        b.sleep()
        b.save()
        b.release()
        gp = os.path.join(trunk, GIST_FILE)
        sha0, g = _sha(gp), json.load(open(gp))
        qs = [{"qid": f"q{i}", "kind": "uu", "wall": None, "text": t, "item": None, "meta": {}} for i, t in enumerate(CONV)]

        class Sim:
            def to(self, t):
                pass
        kw = {"sleep_seed": 7, "inquiry": None, "sleep_steps": 3}
        v = LW.probe_arm(trunk, cx, "intact", qs, {"cat": {}}, Sim(), 7, {**kw, "morning_gist": True}, work)
        vb = LW.probe_arm(trunk, cx, "intact", qs, {"cat": {}}, Sim(), 7, {**kw, "morning_gist": False}, work)
        assert _sha(gp) == sha0
        assert all(r["morning_gist"] == {"source": "gist", "night": 1, "tokens": g["tokens"], "sha": g["sha"]} for r in v["rows"])
        assert all("morning_gist" not in r for r in vb["rows"])
        pb = Brain(trunk, cortex=cx, lock=True, morning_gist=True, **{**KW, **life.arm_kw("intact", kw)})
        try:
            m0 = [x.clone() for x in pb.state]
            assert not all(torch.equal(x, y) for x, y in zip(m0, pb.base))
            for q in CONV:
                LW._fresh(pb)
                snap = LW._snapshot(pb)
                pb.hear(q)
                LW._restore(pb, snap)
                assert not all(torch.equal(x, y) for x, y in zip(pb.state, m0))
                LW._fresh(pb)
                assert all(torch.equal(x, y) for x, y in zip(pb.state, m0)) and pb._recent_replies == []
        finally:
            pb.release()
        nb = Brain(trunk, cortex=cx, lock=True, morning_gist=False, **{**KW, **life.arm_kw("intact", kw)})
        try:
            assert all(torch.equal(x, y) for x, y in zip(nb.state, nb.base))
        finally:
            nb.release()
        assert _sha(gp) == sha0
    finally:
        clock.set(None)


# ---------------------------------------------------------------- (d) life_long --morning-gist
def test_life_long_flag_off_inert_on_adds_its_keys(tmp_path, monkeypatch):
    from brain.eval import life, life_weekly as LW, life_long as LL
    from brain.tests.test_life_long import tiny
    calls = []

    def fake_live(trunk, cortex, day, ledger, sim, seed, brain_kw, sleeps, *a, **k):
        calls.append(("live", dict(brain_kw)))
        if brain_kw.get("morning_gist"):
            os.makedirs(trunk, exist_ok=True)
            json.dump({"text": f"gist {day['day']}", "night": day["day"]}, open(os.path.join(trunk, GIST_FILE), "w"))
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
    off, c1 = go("b", ("intact", "both-off"), gist=False)
    assert json.dumps(base, sort_keys=True) == json.dumps(off, sort_keys=True) and "morning_gist" not in off
    assert all("morning_gist" not in kw for _, kw in c0) and all("morning_gist" not in n for n in off["nights"])
    with pytest.raises(ValueError, match="intact-nogist"):
        go("c", ("intact", "intact-nogist"))
    with pytest.raises(ValueError, match="excludes --carry-state"):
        go("e", ("intact",), gist=True, carry=True)
    on, c2 = go("d", ("intact", "intact-nogist", "both-off"), gist=True)
    assert on["morning_gist"] == {"on": True, "nogist_arms": ["intact-nogist"]} and on["brain_kw"]["morning_gist"] is True
    assert all(kw.get("morning_gist") is True for a, kw in c2 if a == "live")
    probes = [(a, kw["morning_gist"]) for a, kw in c2 if a != "live"]
    assert ("intact", True) in probes and ("intact", False) in probes and ("both-off", True) in probes
    assert [n["morning_gist"]["night"] for n in on["nights"]] == [n["night"] for n in on["nights"]]
    assert set(on["cp"][next(iter(on["cp"]))]["arms"]) == {"intact", "intact-nogist", "both-off"}
    ap = LL.build_parser()
    assert ap.parse_args(["--life", "x", "--seed", "1", "--out", "o"]).morning_gist is False


def test_gist_record_before_load_is_birth():
    """Regression (08edb9e67): at 1.5B the birth inquiry lesson hears before _gist_load; the record must read birth, not crash."""
    b = Brain.__new__(Brain)
    b.morning_gist = dict(cap=120, read_cap=2000)
    assert b.gist_record() == {"source": "birth", "night": None, "tokens": 0, "sha": None}
