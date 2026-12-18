# Capability: Episodic recall
# Record: brain/research/2026-12-17-next-step-decision.md (last section: HWQ EXPLORE PASS; the deployable switch)
# Expected-fail: none (mechanics only: OFF byte-identity vs HEAD, online statistics == batch, dump parity, persistence,
# abstention modes, life_weekly kwargs flow)
"""Brain(recall_choice=None | 'hwq' | 'hwq_abs') (brain/recall_choice.py) on the stub cortex + a tiny RWKV-7-shaped
PlasticCortex (CPU, no model weights), plus the saved rbench dumps (CPU, skipped when absent).

OFF: the Brain of REF (HEAD before the switch, from git) and today's with the switch absent or None give the same
replies, info, episodes, conversation state, RNG draws and byte-identical saved homes, through a night. life_weekly of
REF and today's give the same lived rows and probe rows.
ON: the online statistics after a scripted life (two days, a night, a reopen) equal a batch computation over the same
turns read the way rbench / lw_probe read a lived stream, and the live choice equals lw_probe's HwqIndex (past history)
fed that stream; on the saved dumps, the online update replayed over the dump's lived rows chooses what lw_probe's
hwq_decide (history 'past') chooses on every bench question; persistence round trip; the two abstention modes; the
use update; life_weekly --brain-kw '{"recall_choice": "hwq"}' reaches the Brain, records per-turn engagement, does not
leak probe questions into the history, and its probe choices equal lw_probe's hwq arm on the same trunk.
"""
import importlib.util
import os
import subprocess
import sys

import pytest
import torch

import brain.brain as bb
import brain.eval.life as life
import brain.eval.life_weekly as LW
import brain.experiments.lw_probe as P
import brain.experiments.rbench as RB
import brain.recall_choice as RC
from brain import clock
from brain.brain import Brain
from brain.hippocampus import Hippocampus
from brain.tests.test_aew_s0 import _stub_plastic_of
from brain.tests.test_brain_key_switch import KW, ROOT, StubCortex
from brain.tests.test_inner_recollection import SampleStub

REF = "70d220c3e"   # HEAD before the switch (pinned: the OFF tests stay a comparison with the old code)
T0 = 1_800_000_000.0
LAYER0 = RC.LAYER   # the deployed layer (read before the fixture patches it)
LAYER = 1           # the stub has 2 layers (the deployed read is layer 8)
LO_Z0 = -1e9        # below any z: rule D always chooses (the recency near-set decides)
BKW = {k: v for k, v in KW.items() if k != "sleep_on_restart"}
DAY1 = ["My cat is called Pixel.", "I drive a red Volvo.", "What is my cat called?", "My sister's name is Marguerite.",
        "What car do I drive?", "Tell me something you find interesting.", "Who is my sister?"]
DAY2 = ["Now I drive a green Fiat.", "What car do I drive?", "I live in Norwich.", "What is my cat called?",
        "Where do I live?"]
CUES = ["What is my cat called?", "Which car do I own?", "Where do I live?", "Who is my sister?", "What is my horse called?"]
DUMPS = os.path.join(RB.REPO, "brain/experiments/results/rbench")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    life.use_split("dev")
    monkeypatch.setattr(RC, "LAYER", LAYER)
    yield
    life.use_split("dev")
    clock.set(None)


def _ticks():
    t = iter(range(10 ** 7))
    clock.set(lambda: T0 + next(t) * 1e-3)


def _ref_module(rel: str, name: str):
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{REF}:{rel}"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip(f"{REF} not available")
    path = os.path.join(ROOT, os.path.dirname(rel), f"_ref_{name}_rc_test.py")
    with open(path, "w") as fh:
        fh.write(src)
    try:
        spec = importlib.util.spec_from_file_location(f"brain._ref_{name}_rc_test", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    finally:
        os.remove(path)
    return mod


def _tree(home):
    out = {}
    for root, _, files in os.walk(home):
        for f in files:
            if f.endswith(".lock"):
                continue
            p = os.path.join(root, f)
            out[os.path.relpath(p, home)] = open(p, "rb").read()
    return out


def _fake_night(monkeypatch, mod=bb):
    monkeypatch.setattr(mod, "replay_into_cortex", lambda *a, **k: [(1.0, 0.0)] * k["steps"])
    monkeypatch.setattr(mod.Brain, "_plastic", _stub_plastic_of)


# ---------------------------------------------------------------- validation and the default
def test_validation_and_default_off(tmp_path):
    with pytest.raises(ValueError, match="recall_choice"):
        Brain(str(tmp_path / "a"), cortex=StubCortex(), **KW, recall_choice="tix")
    b = Brain(str(tmp_path / "b"), cortex=StubCortex(), **KW)
    try:
        assert b.recall_choice is None and b._rc is None and b.hippocampus.choice is None
        assert Hippocampus.choice is None
        assert not os.path.exists(os.path.join(b.home, RC.STATS_FILE))
    finally:
        b.release()


def test_cell_pinned_to_lw_probe():
    """The deployed constants are lw_probe's (which a test pins to rbench's selection)."""
    rc = RC
    assert LAYER0 == P.HWQ_CELL["l"] == 8 and (rc.Z0, rc.KAP) == (P.HWQ_Z0, P.HWQ_KAP) and rc.POOL == P.HWQ_CELL["pool"]
    assert P.HWQ_CELL["cent"] == "hf" and P.HWQ_CELL["wh"] == "none" and P.HWQ_HISTORY == "past"
    assert RB.rule_D is rc.rule_D and RB.pool_scores is rc.pool_scores and RB.ResTap is rc.ResTap


# ---------------------------------------------------------------- OFF: byte-identical to REF (HEAD before the switch)
def _live(mod, home, monkeypatch, **kw):
    _fake_night(monkeypatch, mod)
    _ticks()
    torch.manual_seed(0)
    b = mod.Brain(home, cortex=SampleStub(), **KW, reply_monitor=1, **kw)
    out = [b.hear(t) for t in DAY1]
    b.save()
    b.sleep()
    b.save()
    out += [b.hear(t) for t in DAY2]
    b.save()
    eps = [(e.text, e.strength, e.uses, e.permanent, e.source, e.silent, e.created, e.last_used)
           for e in b.hippocampus.episodes]
    st = [x.clone() for x in b.state]
    rng = torch.get_rng_state()
    b.release()
    clock.set(None)
    return out, eps, _tree(home), st, rng


@pytest.mark.parametrize("kw", [{}, {"recall_choice": None}])
def test_off_is_byte_identical_to_head(tmp_path, monkeypatch, kw):
    ref = _ref_module("brain/brain.py", "brain")
    r_ref = _live(ref, str(tmp_path / "ref"), monkeypatch)
    r_new = _live(bb, str(tmp_path / "new"), monkeypatch, **kw)
    assert r_ref[0] == r_new[0]                                    # replies and info, turn for turn
    assert all("recall_choice" not in info for _, info in r_new[0])
    assert r_ref[1] == r_new[1]                                    # the episode list, field for field
    assert r_ref[2] == r_new[2]                                    # every file of the saved home, byte for byte
    assert RC.STATS_FILE not in r_new[2] and bb.ADAPTERS in r_new[2]
    assert all(torch.equal(a, b) for a, b in zip(r_ref[3], r_new[3]))   # the carried conversation state
    assert torch.equal(r_ref[4], r_new[4])                         # the same RNG draws


def test_off_absent_equals_none(tmp_path, monkeypatch):
    a = _live(bb, str(tmp_path / "a"), monkeypatch)
    n = _live(bb, str(tmp_path / "n"), monkeypatch, recall_choice=None)
    assert a[0] == n[0] and a[1] == n[1] and a[2] == n[2] and torch.equal(a[4], n[4])
    assert all(torch.equal(x, y) for x, y in zip(a[3], n[3]))


def test_life_weekly_off_matches_head(tmp_path, monkeypatch):
    _fake_night(monkeypatch)
    import brain.eval as BE
    saved = sys.modules.get("brain.eval.life")
    ref_life = _ref_module("brain/eval/life.py", "life")
    sys.modules["brain.eval.life"] = ref_life
    BE.life = ref_life
    try:
        ref_lw = _ref_module("brain/eval/life_weekly.py", "life_weekly")
    finally:
        sys.modules["brain.eval.life"] = saved
        BE.life = saved
    monkeypatch.setattr(ref_life, "provenance", lambda c, d: {"code_commit": None})
    monkeypatch.setattr(life, "provenance", lambda c, d: {"code_commit": None})
    out = {}
    for tag, mod in (("ref", ref_lw), ("new", LW)):
        torch.manual_seed(0)
        out[tag] = mod.run(SampleStub(), 43, "dev", str(tmp_path / tag), str(tmp_path / f"o_{tag}"), ("intact",), BKW,
                           log=lambda *_: None)
    strip = lambda rows: [{k: v for k, v in x.items() if k != "seconds"} for x in rows]   # noqa: E731
    assert [strip(d["rows"]) for d in out["ref"]["lived"]] == [strip(d["rows"]) for d in out["new"]["lived"]]
    assert out["ref"]["arms"]["intact"]["rows"] == out["new"]["arms"]["intact"]["rows"]
    assert "recall_choice" not in out["new"]["arms"]["intact"]
    assert not any("recall_choice" in x for d in out["new"]["lived"] for x in d["rows"])


# ---------------------------------------------------------------- ON: online statistics == batch
def _live_on(home, monkeypatch, mode="hwq", reopen=True):
    """Day 1, save + night, (reopen), day 2. -> (lived [(day, heard, said)], infos, brain (open))."""
    _fake_night(monkeypatch)
    _ticks()
    torch.manual_seed(0)
    b = Brain(home, cortex=StubCortex(), **KW, recall_choice=mode)
    lived, infos = [], []
    for t in DAY1:
        r, i = b.hear(t)
        lived.append((1, t, r))
        infos.append(i)
    b.save()
    b.sleep()
    b.save()
    if reopen:
        b.release()
        b = Brain(home, cortex=StubCortex(), **KW, recall_choice=mode)
    for t in DAY2:
        r, i = b.hear(t)
        lived.append((2, t, r))
        infos.append(i)
    return lived, infos, b


def test_online_stats_equal_a_batch_computation(tmp_path, monkeypatch):
    lived, infos, b = _live_on(str(tmp_path / "h"), monkeypatch)
    try:
        st = b._rc.stats
        ids, lv = P.hwq_keys([], lived, [], b._asst, b.cortex.pipe.encode)   # lw_probe's (= rbench's) lived encoding
        for k, (_, you, said) in enumerate(lived):
            assert RC.lived_ids(b.cortex.pipe.encode, you, said, b._asst) == (ids[f"lv:{k}"], lv[k]["n_h"])
        rows = P.hwq_read(b.cortex.plastic, b.base, ids, LAYER)
        X = torch.cat([rows[f"lv:{k}"] for k in range(len(lived))])
        assert st.turns == len(lived) and st.mu_n == X.shape[0]
        assert torch.allclose(st.mu(), X.mean(0), atol=1e-6)            # rbench: _whiteners(lived_rows).mean(0)
        hist = {}
        for k, x in enumerate(lv):
            if x["question"]:
                h = hist.setdefault(x["you"].strip(), [torch.zeros(X.shape[1], dtype=torch.float64), 0, 0])
                h[0] += rows[f"lv:{k}"][:x["n_h"]].double().sum(0)
                h[1] += x["n_h"]
                h[2] += 1
        assert set(st.cue) == set(hist) and len(hist) == 4 and st.cue["What car do I drive?"][2] == 2
        for t, (s, n, c) in hist.items():
            assert st.cue[t][1:] == [n, c] and torch.allclose(st.cue[t][0], s, atol=1e-9)
        # engagement: a record on every question turn, None on the others
        for (_, you, _), info in zip(lived, infos):
            assert "recall_choice" in info
            assert (info["recall_choice"] is not None) == you.endswith("?"), you
        r = next(i["recall_choice"] for i in infos if i["recall_choice"])
        assert {"chosen", "z", "abstained", "took", "score", "near", "mu_rows"} <= set(r)
        # the live choice == lw_probe's HwqIndex (history 'past') over the same lived stream, cue by cue
        h = b.hippocampus
        h.FREEZE_USE = True
        idx = P.HwqIndex(lived, [{"text": c} for c in CUES], b._asst, LAYER, z0=LO_Z0)
        b._rc.z0 = LO_Z0
        got, want = [], []
        for c in CUES:
            j, info = b._rc.choose(h, b.base, c)
            jj, ii = idx.choose(h, b.cortex, b.base, c)
            got.append(j)
            want.append(jj)
            assert info["z"] == pytest.approx(ii["z"], rel=1e-4, abs=1e-4)
        assert got == want and all(j is not None for j in got) and len(set(got)) > 1
    finally:
        b.release()


# ---------------------------------------------------------------- parity on the saved dumps
@pytest.mark.parametrize("name", ["s42", "s102", "ss1_s42", "ss1_s102"])
def test_parity_on_saved_dumps(name):
    path = os.path.join(DUMPS, f"{name}.pt")
    if not os.path.exists(path):
        pytest.skip(f"the rbench {name} dump is not on disk")
    out = parity_on_dump(path)
    assert out["agree"] >= out["n"] - 1 and out["n"] == 23, out    # the task's bar: >= 22/23 per judge dump
    assert out["agree"] == out["n"], out                            # measured: exact on every judge dump


def parity_on_dump(path: str, history_centring: str = "use") -> dict:
    """Replay the dump's lived rows through RecallStats.add, then decide every bench question; compare with lw_probe's
    hwq_decide (history 'past', final-mu centring). history_centring 'use' = the deployed definition (raw sums,
    centred on mu_H at use); 'heard' = the alternative (each question's rows centred on mu_H at the time it was heard,
    mu_H before that turn), for the drift report."""
    d = RB.load_dump(path)
    tb = RB.TB(d)
    l = P.HWQ_CELL["l"]
    sp = P.hwq_space(tb, l, history="past")
    st = RC.RecallStats(l)
    per = {}
    for k, x in enumerate(d["lived"]):
        X = tb.rows("off", "res", l, f"lv:{k}")
        if x["question"]:   # 'heard' variant only: centred on mu_H before this turn (0 before the first)
            per.setdefault(x["you"].strip(), []).append((X[:x["n_h"]].double() - st.mu(X.shape[1]).double()).sum(0))
        st.add(X, x["n_h"], x["you"])
    if history_centring == "heard":   # stored raw-equivalent (+ n mu_end) so mQ, which subtracts mu_H at use, sees them
        mu_end = st.mu().double()
        for t, parts in per.items():
            st.cue[t][0] = sum(parts) + st.cue[t][1] * mu_end
    elif history_centring != "use":
        raise ValueError(history_centring)
    ep_rows = [tb.rows("off", "res", l, f"ep:{i}") for i in range(tb.E)]
    created = [e["created"] for e in tb.eps]
    agree, rows = 0, []
    for n, q in enumerate(tb.qtext):
        Xq = tb.rows("off", "res", l, f"q:{n}")
        j, info = RC.decide(st, ep_rows, created, tb.cand, Xq, q)
        jj, ii = P.hwq_decide(sp, tb, Xq, q)
        agree += j == jj
        rows.append({"q": q, "online": j, "lw_probe": jj, "z": info["z"], "z_ref": ii["z"]})
    return {"n": len(tb.qtext), "agree": agree, "rows": rows,
            "max_dz": max(abs(r["z"] - r["z_ref"]) for r in rows),
            "mu_n": st.mu_n, "lived_rows": tb.n_heard}


# ---------------------------------------------------------------- persistence
def test_persistence_round_trip(tmp_path, monkeypatch):
    home = str(tmp_path / "h")
    lived, _, b = _live_on(home, monkeypatch, reopen=False)
    s0 = b._rc.stats.copy()
    b.save()
    b.release()
    assert os.path.exists(os.path.join(home, RC.STATS_FILE))
    b = Brain(home, cortex=StubCortex(), **KW, recall_choice="hwq")
    try:
        s1 = b._rc.stats
        assert s1.mu_n == s0.mu_n and s1.turns == s0.turns == len(lived) and torch.equal(s1.mu_sum, s0.mu_sum)
        assert {k: v[1:] for k, v in s1.cue.items()} == {k: v[1:] for k, v in s0.cue.items()}
        assert all(torch.equal(s1.cue[k][0], s0.cue[k][0]) for k in s0.cue)
    finally:
        b.release()
    raw = open(os.path.join(home, RC.STATS_FILE), "rb").read()
    b = Brain(home, cortex=StubCortex(), **KW)                       # OFF: the file is never read nor written
    try:
        assert b._rc is None and b.hippocampus.choice is None
        b.hear("What is my cat called?")
        b.save()
    finally:
        b.release()
    assert open(os.path.join(home, RC.STATS_FILE), "rb").read() == raw
    b = Brain(str(tmp_path / "fresh"), cortex=StubCortex(), **KW, recall_choice="hwq_abs")   # a home without stats
    try:
        assert b._rc.stats.mu_n == 0 and b._rc.stats.cue == {} and b.hippocampus.choice is b._rc
    finally:
        b.release()
    with pytest.raises(ValueError, match="layer"):
        monkeypatch.setattr(RC, "LAYER", 0)
        Brain(home, cortex=StubCortex(), **KW, recall_choice="hwq")


def test_no_adapters_file_before_a_night(tmp_path, monkeypatch):
    """The read builds the plastic cortex on day 1; the home holds no adapters until a night (as the shipped save)."""
    _fake_night(monkeypatch)
    _ticks()
    home = str(tmp_path / "h")
    b = Brain(home, cortex=StubCortex(), **KW, recall_choice="hwq")
    try:
        b.hear("My cat is called Pixel.")
        b.hear("What is my cat called?")
        assert b.cortex.plastic is not None and not b.cortex.active
        b.save()
        assert not os.path.exists(os.path.join(home, bb.ADAPTERS))
        b.sleep()
        b.save()
        assert os.path.exists(os.path.join(home, bb.ADAPTERS))
    finally:
        b.release()


# ---------------------------------------------------------------- the choice inside recall; abstention modes
def test_abstention_modes_and_use_update(tmp_path, monkeypatch):
    lived, _, b = _live_on(str(tmp_path / "h"), monkeypatch)
    try:
        h = b.hippocampus
        t = max(e.created for e in h.episodes) + 3600.0
        clock.set(lambda: t)
        q = "Which car do I own?"
        h.FREEZE_USE = True
        h.choice = None
        want = h.recall(b.cortex, b.base, q)                         # the shipped recall (no use update: frozen)
        h.choice = b._rc
        assert not b._rc.active                                      # outside hear(): the shipped recall
        b._rc.z0, b._rc.last = LO_Z0, None
        assert h.recall(b.cortex, b.base, q) == want and b._rc.last is None
        b._rc.active = True                                          # as hear() sets it around its speaking turn
        b._rc.z0 = 1e9                                               # every cue abstains
        assert h.recall(b.cortex, b.base, q) == want
        assert b._rc.last["abstained"] and b._rc.last["took"] == "original" and b._rc.last["chosen"] is None
        b._rc.mode = "hwq_abs"
        ep, sim = h.recall(b.cortex, b.base, q)
        if want[0] is not None and want[0].permanent:                # the shipped winner is self-knowledge: kept
            assert (ep, sim) == want and b._rc.last["took"] == "self"
        else:
            assert ep is None and sim == b._rc.last["score"] and b._rc.last["took"] == "none"
        b._rc.z0 = LO_Z0                                              # every cue chooses
        ep, sim = h.recall(b.cortex, b.base, q)
        j = b._rc.last["chosen"]
        assert ep is h.episodes[j] and not ep.permanent and sim == b._rc.last["score"] and b._rc.last["took"] == "chosen"
        before = (ep.uses, ep.strength, ep.last_used)
        h.FREEZE_USE = False
        ep2, _ = h.recall(b.cortex, b.base, q)                        # the shipped use update on a fetch
        assert ep2 is ep and (ep.uses, ep.strength, ep.last_used) == (before[0] + 1, before[1] + h.USE_BOOST, t)
        h.FREEZE_USE = True
        n = len(lived)
        b._rc.last = None
        stmt = "I like rainy days."
        h.choice = None
        want_s = h.recall(b.cortex, b.base, stmt, question=False)
        h.choice = b._rc
        assert h.recall(b.cortex, b.base, stmt, question=False) == want_s
        assert b._rc.last is None                                     # a statement: the shipped path, no record
        everything = tuple(range(len(h.episodes)))
        assert h.recall(b.cortex, b.base, q, exclude=everything) == (None, 0.0)
        assert b._rc.last["why"] == "no candidate episode" and b._rc.last["took"] == "original"
        h.enabled = False
        b._rc.last = None
        assert h.recall(b.cortex, b.base, q) == (None, 0.0) and b._rc.last is None
        h.enabled = True
        assert b._rc.stats.turns == n                                  # recall never updates the statistics
    finally:
        b.release()


def test_hwq_abs_turn_speaks_without_a_recall(tmp_path, monkeypatch):
    lived, infos, b = _live_on(str(tmp_path / "h"), monkeypatch, mode="hwq_abs")
    try:
        b._rc.z0 = 1e9
        h = b.hippocampus
        q = next(t for t in DAY1 + DAY2 + CUES if t.endswith("?") and not _shipped_permanent(b, t))
        _, info = b.hear(q)
        assert info["recall_choice"]["took"] == "none" and info["recalled"] is None
        b._rc.z0 = LO_Z0
        _, info = b.hear("What car do I drive?")
        rc = info["recall_choice"]
        assert rc["took"] == "chosen" and info["recalled"] == b.hippocampus.episodes[rc["chosen"]].text
    finally:
        b.release()


# ---------------------------------------------------------------- life_weekly: the kwargs flow
def test_life_weekly_brain_kw_flows(tmp_path, monkeypatch):
    a = LW.parse_args(["--seed", "42", "--brain-kw", '{"recall_choice": "hwq"}'])
    assert a.brain_kw_dict == {"recall_choice": "hwq"}
    _fake_night(monkeypatch)
    monkeypatch.setattr(life, "provenance", lambda c, d: {"code_commit": None})
    monkeypatch.setattr(LW, "free_gpu", lambda: None)
    seen = []
    orig_init = Brain.__init__

    def spy(self, home, **kw):
        seen.append(kw.get("recall_choice"))
        orig_init(self, home, **kw)
    monkeypatch.setattr(Brain, "__init__", spy)
    homes, out = str(tmp_path / "h"), str(tmp_path / "o" / "lw")
    r = LW.run(StubCortex(), 42, "dev", homes, out, ("intact",), {**BKW, **a.brain_kw_dict}, log=lambda *_: None)
    monkeypatch.setattr(Brain, "__init__", orig_init)
    clock.set(None)
    assert seen and all(x == "hwq" for x in seen) and r["brain_kw"]["recall_choice"] == "hwq"
    lived = [x for d in r["lived"] for x in d["rows"]]
    assert all((x["recall_choice"] is not None) == x["you"].strip().endswith("?") for x in lived)
    trunk = os.path.join(homes, "trunk")
    st = RC.RecallStats.load(trunk, LAYER)
    assert st.turns == len(lived)
    arm = r["arms"]["intact"]
    rc = arm["recall_choice"]
    nq = sum(x["you"].strip().endswith("?") for x in arm["rows"])
    assert rc["logged_rows"] == nq and rc["R_rows"] == 15 and sum(rc["took"].values()) == nq
    for x in arm["rows"]:              # no probe question leaks into the next one's statistics
        if x.get("recall_choice"):
            assert x["recall_choice"]["mu_rows"] == st.mu_n
            assert x["recall_choice"]["history_rows"] == sum(v[1] for v in st.cue.values())
    # the deployed choice == lw_probe's hwq arm on the same trunk (lived stream from the transcript; past history)
    pr = P.run_arms(trunk, StubCortex(), 42, ["hwq"], BKW, work=str(tmp_path / "w"), log=lambda *_: None,
                    hwq_lived=out + ".json", hwq_layer=LAYER)
    clock.set(None)
    probe = {x["you"]: (x["hwq"] or {}).get("episode") for x in pr["arms"]["hwq"]["rows"] if x.get("hwq")}
    mine = {x["you"]: x["recall_choice"]["chosen"] for x in arm["rows"] if x.get("recall_choice")}
    assert probe and probe == mine
    assert sum(v is not None for v in mine.values()) >= 1 and sum(v is None for v in mine.values()) >= 1   # both paths
    assert pr["arms"]["hwq"]["hwq_provenance_missing"] == []


# ---------------------------------------------------------------- review fixes (12-17 night)
def test_choice_runs_only_inside_hear(tmp_path, monkeypatch):
    """hear() opens the chooser's window around its speaking turn only (closed again on an exception); a recall from
    any other caller (the night's dream-question recall) is the shipped one; every heard turn reports its cost."""
    lived, infos, b = _live_on(str(tmp_path / "h"), monkeypatch)
    try:
        assert not b._rc.active
        for (_, you, _), info in zip(lived, infos):
            ms = info["recall_choice_ms"]
            assert ms["observe"] > 0 and (ms["choose"] > 0) == (info["recall_choice"] is not None)
        assert b._rc.cost["observe_n"] == len(lived) - len(DAY1)     # reopened before day 2: a new chooser
        seen = []
        orig = b._rc.recall
        monkeypatch.setattr(b._rc, "recall", lambda *a, **k: (seen.append(b._rc.active), orig(*a, **k))[1])
        b.hear("Where do I live?")
        assert seen == [True] and not b._rc.active
        n = len(seen)
        b.hippocampus.FREEZE_USE = True
        b.hippocampus.recall(b.cortex, b.base, "Where do I live?")   # e.g. sleep's dream-question recall
        assert len(seen) == n

        def boom(*a, **k):
            raise RuntimeError("x")
        monkeypatch.setattr(b, "_speak_turn", boom)
        with pytest.raises(RuntimeError):
            b.hear("Where do I live?")
        assert not b._rc.active
    finally:
        b.release()


def _shipped_permanent(b, q):
    """Whether the shipped recall's winner for q is a permanent episode (no use trace: frozen)."""
    h = b.hippocampus
    ch, fz = h.choice, h.FREEZE_USE
    h.choice, h.FREEZE_USE = None, True
    try:
        ep, _ = h.recall(b.cortex, b.base, q)
    finally:
        h.choice, h.FREEZE_USE = ch, fz
    return ep is not None and ep.permanent


def test_hwq_abs_abstention_keeps_self_knowledge(tmp_path, monkeypatch):
    """hwq_abs: on a rule-D abstention the shipped recall runs; a PERMANENT winner (the self-knowledge, never an HWQ
    candidate) is kept, a lived winner is dropped with no use trace (None, best pooled score)."""
    lived, _, b = _live_on(str(tmp_path / "h"), monkeypatch, mode="hwq_abs")
    try:
        h = b.hippocampus
        b._rc.z0 = 1e9                                               # every cue abstains
        kinds = set()
        qs = ["What's your name?", "Who are you?"] + CUES + [t for t in DAY1 + DAY2 if t.endswith("?")]
        for q in qs:
            h.FREEZE_USE = True
            h.choice = None
            want = h.recall(b.cortex, b.base, q)
            h.choice = b._rc
            h.FREEZE_USE = False                                     # a dropped lived winner leaves no trace
            before = [(e.uses, e.strength, e.last_used) for e in h.episodes]
            b._rc.active = True
            got = h.recall(b.cortex, b.base, q)
            b._rc.active = False
            rc = b._rc.last
            assert rc["abstained"] and rc["chosen"] is None
            if want[0] is not None and want[0].permanent:
                assert got[0] is want[0] and got[1] == want[1] and rc["took"] == "self"
                assert h.episodes[rc["self_episode"]] is want[0] and want[0].uses == before[rc["self_episode"]][0] + 1
            else:
                assert got[0] is None and got[1] == rc["score"] and rc["took"] == "none"
                assert [(e.uses, e.strength, e.last_used) for e in h.episodes] == before
            kinds.add(rc["took"])
        assert kinds == {"self", "none"}                              # both branches exercised
        q = next(t for t in qs if _shipped_permanent(b, t))
        _, info = b.hear(q)                                           # through hear(): the same
        assert info["recall_choice"]["took"] == "self"
        assert info["recalled"] == h.episodes[info["recall_choice"]["self_episode"]].text
    finally:
        b.release()


def test_lived_home_without_stats_warns(tmp_path, monkeypatch):
    _fake_night(monkeypatch)
    _ticks()
    home = str(tmp_path / "h")
    b = Brain(home, cortex=StubCortex(), **KW)                       # lived with the switch off: no statistics file
    b.hear("My cat is called Pixel.")
    b.save()
    b.release()
    with pytest.warns(UserWarning, match="recall_stats"):
        b = Brain(home, cortex=StubCortex(), **KW, recall_choice="hwq")
    try:
        assert b._rc.stats_missing
        b._rc.z0 = LO_Z0
        _, info = b.hear("What is my cat called?")
        assert info["recall_choice"]["stats_missing"]
        b.save()
    finally:
        b.release()
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        b = Brain(home, cortex=StubCortex(), **KW, recall_choice="hwq")   # saved now: no warning
    b.release()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        b = Brain(str(tmp_path / "new"), cortex=StubCortex(), **KW, recall_choice="hwq")   # a new home: no warning
    assert not b._rc.stats_missing
    b.release()


def test_birth_lesson_is_rewound_from_the_statistics(tmp_path, monkeypatch):
    _fake_night(monkeypatch)                                           # the stub plastic for the reads
    _ticks()
    b = Brain(str(tmp_path / "h"), cortex=StubCortex(), **KW, recall_choice="hwq")
    try:
        b.hear("My cat is called Pixel.")
        s0 = b._rc.stats.copy()
        n_obs = b._rc.cost["observe_n"]
        b.inquiry = 0.5
        b._live_inquiry_at_birth()
        assert b._rc.cost["observe_n"] > n_obs                        # the lesson was heard (and read) ...
        s1 = b._rc.stats                                              # ... and rewound, like the turn count
        assert s1.turns == s0.turns and s1.mu_n == s0.mu_n and torch.equal(s1.mu_sum, s0.mu_sum)
        assert set(s1.cue) == set(s0.cue)
    finally:
        b.release()
