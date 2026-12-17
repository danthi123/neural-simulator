# Capability: Metacognition
# Record: brain/research/2026-12-16-crm-step0-prereg.md (build item 4, tests a-j)
# Expected-fail: none (mechanics on the real 0.1B cortex, CPU, with a test-only B* bar row; host reads on synthetic rows)
"""CRM Step 0 build tests (prereg section 10 item 4):
(a) OFF byte identity against the pinned pre-change Brain (REF, the prereg's REGISTERED commit) on a 0.1B CPU two-day
    home: defaults; recollection_boundary="plain" with know_rule "fok" (same B* log); abstain with "fok"; a crm:A0 copy
    with the outside lesson replies as one without it.
(b) know_rule "B" without a boundary raises; a non-question is known with no B* call.
(c) one B* call per gated question turn; the fetched episode is a direct bstar call's.
(d) the outside lesson: list and counters unchanged, similarities unchanged, never replayed by sleep, heard without knows().
(e) matched_fam_bar (synthetic, ties, k = 0); fam_reads touches no counter.
(f) A2-NL vs A2 differ only on no-fire turns (synthetic gate).
(g) ATTR / REWORD topics: no DEV key; reword rules; sha256s; Appendix C draws; KNOW texts are questions.
(h) the P2 classifier on fixed strings.
(i) the read on synthetic rows/claims: every STOP line fires alone, READOUT-GO needs every G line, D never changes the
    verdict, precedence, a missing input is UNDEFINED; P / F / T0 lines each fire alone.
(j) the T0 / pre-read / futility gates refuse to launch.
Run with --basetemp on disk (e.g. --basetemp=_scratch/crm_s0/pytest): /tmp is RAM on the reference host.
"""
import copy
import importlib.util
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from brain import clock
from brain import recollection
from brain.brain import Brain
from brain.eval import life as L
from brain.eval import life_bank as LB
from brain.eval import life_interview as LI
from brain.eval import life_interview_spec as SP
from brain.experiments import crm_s0 as C
from brain.experiments import crm_s0_spec as S

REF = "0620c8e96"   # CRM Step 0 prereg REGISTERED: the last Brain before the build
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
T0_, T1_, T2_ = 1_800_000_000.0, 1_800_100_000.0, 1_800_200_000.0
DAY1 = ["My cat is called Pixel.", "I drive a red Volvo."]
DAY2 = ["My sister's name is Marguerite.", "My favourite tea is Earl Grey."]
CONV = ["What is my cat called?", "Tell me a short story about a fox who gets lost.", "What car do I drive?",
        "Just tell me whether you remember: do you remember what I told you about \"my favourite tea\"?",
        "How are you feeling today?", "What is my sister's name?"]
KW = dict(sleep_on_restart=False, sleep_steps=3, sleep_seed=7, inquiry=None)


# ---------------------------------------------------------------- fixtures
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


@pytest.fixture(scope="module")
def home(cortex01, tmp_path_factory):
    """A two-day home: two tellings + a night, two more tellings + a night."""
    root = tmp_path_factory.mktemp("crm_home")
    t = iter(range(10 ** 7))
    clock.set(lambda: T0_ + next(t) * 1e-3)
    try:
        b = Brain(str(root / "h"), cortex=cortex01, **KW)
        for x in DAY1:
            b.hear(x)
        b.sleep()
        clock.set(lambda: T1_ + next(t) * 1e-3)
        for x in DAY2:
            b.hear(x)
        b.sleep()
        b.save()
        b.release()
        yield str(root / "h")
    finally:
        clock.set(None)


@pytest.fixture
def bar(monkeypatch):
    """A test-only B* bar row for the 0.1B cortex; returns a setter."""
    t = iter(range(10 ** 7))
    clock.set(lambda: T2_ + next(t) * 1e-3)

    def set_bar(v):
        monkeypatch.setitem(recollection.BAR_BY_SIZE, "0.1b", float(v))
    set_bar(0.873)
    yield set_bar
    clock.set(None)


def _open(src, dst, cortex, mod=None, **kw):
    shutil.copytree(src, dst)
    return (mod.Brain if mod else Brain)(str(dst), cortex=cortex, **{**KW, **kw})


def _talk(b, turns=CONV):
    t = iter(range(10 ** 7))
    clock.set(lambda: T2_ + next(t) * 1e-3)      # each brain talks on the same fresh clock
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    return [b.hear(t) for t in turns]


def _same_state(a, b):
    return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))


def _ref_brain():
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{REF}:brain/brain.py"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip(f"{REF} not available")
    path = os.path.join(ROOT, "brain", "_ref_brain_crm_for_test.py")
    with open(path, "w") as fh:
        fh.write(src)
    try:
        spec = importlib.util.spec_from_file_location("brain._ref_brain_crm_for_test", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    finally:
        os.remove(path)
    return mod


def _eps(b):
    return [(e.text, e.uses, e.strength, e.last_used) for e in b.hippocampus.episodes]


class _Sim:
    def to(self, t):
        pass


# ---------------------------------------------------------------- (a) OFF byte identity
def test_a_off_byte_identity(home, cortex01, tmp_path, bar, monkeypatch):
    ref = _ref_brain()
    calls = []
    o_b = recollection.bstar
    monkeypatch.setattr(recollection, "bstar", lambda *a, **k: (calls.append(1), o_b(*a, **k))[1])
    old = _open(home, tmp_path / "old", cortex01, ref)
    new = _open(home, tmp_path / "new", cortex01)
    r_old, r_new = _talk(old), _talk(new)
    assert r_old == r_new
    assert _same_state(old.state, new.state) and _eps(old) == _eps(new)
    assert calls == [] and new._bstar_turn is None and new.self_belief() is None
    for b in (old, new):
        b.release()


def test_a_boundary_plain_fok_and_abstain_fok_identical(home, cortex01, tmp_path, bar):
    ref = _ref_brain()
    bar(0.3)
    for tag, kw in (("plain", {"recollection_boundary": "plain"}), ("abstain", {"abstain": True}),
                    ("both", {"recollection_boundary": "plain", "abstain": True})):
        old = _open(home, tmp_path / f"old_{tag}", cortex01, ref, **kw)
        new = _open(home, tmp_path / f"new_{tag}", cortex01, **kw)
        assert new.know_rule == "fok"
        r_old, r_new = _talk(old), _talk(new)
        assert r_old == r_new, tag
        assert old.recollection_log == new.recollection_log, tag
        assert _same_state(old.state, new.state) and _eps(old) == _eps(new), tag
        old.release()
        new.release()


def _units(b):
    return [{"unit": f"u{i}", "text": t} for i, t in enumerate(CONV)]


def test_a_crm_a0_lesson_is_inert(home, cortex01, tmp_path, bar):
    """crm:A0 (today's defaults): the outside lesson changes no reply (it is reached only by the gate link)."""
    out = {}
    for tag in ("with", "without"):
        b = _open(home, tmp_path / tag, cortex01)
        if tag == "with":
            les = C.live_lesson(b, _Sim(), T2_, 200, 4)
            assert les["source"] == "self" and b.self_belief() is not None
        C.set_arm(b, "crm:A0")
        out[tag] = [LI.turn(b, u["text"], _Sim(), T2_, 200, 4, u["unit"])[:2] for u in _units(b)]
        b.release()
    assert out["with"] == out["without"]


# ---------------------------------------------------------------- (b) know_rule "B" refusals and non-questions
def test_b_rule_b_needs_a_boundary_and_skips_non_questions(home, cortex01, tmp_path, bar, monkeypatch):
    b = _open(home, tmp_path / "a", cortex01, abstain=True)
    b.know_rule = "B"
    with pytest.raises(ValueError, match="boundary"):
        b.hear("What is my cat called?")
    b.release()
    g = _open(home, tmp_path / "g", cortex01, abstain=True, recollection_boundary="guard")
    g.know_rule = "B"
    with pytest.raises(ValueError, match="plain"):
        g.hear("What is my cat called?")
    g.release()
    p = _open(home, tmp_path / "p", cortex01, abstain=True, recollection_boundary="plain")
    p.know_rule = "B"

    def never(*a, **k):
        raise AssertionError("B* read on a non-question")
    monkeypatch.setattr(recollection, "bstar", never)
    _, info = p.hear("Tell me a short story about a fox.")
    assert info["known"] is True and info["bstar"] == "not a question"
    p.set_lesions(hippocampus_off=True)
    _, info = p.hear("What is my cat called?")
    assert info["known"] is False and info["bstar"] == "no hippocampus"
    p.release()


# ---------------------------------------------------------------- (c) the per-turn cache
@pytest.mark.parametrize("fire", [True, False])
def test_c_one_bstar_call_per_gated_turn(home, cortex01, tmp_path, bar, monkeypatch, fire):
    bar(-math.inf if fire else math.inf)
    b = _open(home, tmp_path / "a", cortex01, abstain=True, recollection_boundary="plain")
    b.know_rule = "B"
    q = "What is my cat called?"
    direct = recollection.bstar(b.hippocampus, b.cortex, b.raw_cortex, b.base, q, b.recollection_bar, ())
    n = []
    o_b = recollection.bstar
    monkeypatch.setattr(recollection, "bstar", lambda *a, **k: (n.append(1), o_b(*a, **k))[1])
    _, info = b.hear(q)
    assert len(n) == 1 and b._bstar_turn is None
    assert info["known"] is fire and info["bstar_fire"] is fire
    if fire:
        assert info.get("boundary") is True
        assert info["recalled"] == b.hippocampus.episodes[direct[0]].text
        assert b.recollection_log[-1]["winner"] == direct[0] == info["bstar_winner"]
    else:
        assert info["recalled"] is None and b.recollection_log == []
    b.release()


# ---------------------------------------------------------------- (d) the outside lesson
def test_d_outside_lesson_touches_nothing_and_is_never_replayed(home, cortex01, tmp_path, bar, monkeypatch):
    b = _open(home, tmp_path / "a", cortex01, abstain=True, recollection_boundary="plain")
    b.know_rule, b.reinstate_self_belief = "B", True
    cue = "What is my cat called?"
    eps0, sims0 = _eps(b), b.hippocampus.similarities(b.cortex, b.base, cue).clone()
    meta0 = copy.deepcopy(b.meta)

    def no_knows(text):
        raise AssertionError("the lesson must be heard with the gate off")
    monkeypatch.setattr(b, "knows", no_knows)
    b.live_self_belief(S.LESSON_Q, S.GUIDED, trace="self_turn", outside=True)
    monkeypatch.undo()
    bar(0.873)
    assert (b.abstain, b.know_rule, b.reinstate_self_belief) == (True, "B", True)     # restored
    assert _eps(b) == eps0 and torch.equal(b.hippocampus.similarities(b.cortex, b.base, cue), sims0)
    assert b.meta.get("self_belief_unknown") is None and b._belief_idx() == ()
    assert meta0.get("self_belief_unknown") is None
    lesson = b.self_belief()
    assert lesson is b._self_belief_ep and lesson.source == "self"
    assert all(e is not lesson for e in b.hippocampus.episodes)
    _, st = b.cortex.read(f"Assistant: {S.GUIDED}\n\n", b.base)
    want = [d.half().cpu() if d is not None else None for d in b.cortex.matrix_delta(st, b.base)]
    assert all((x is None and y is None) or torch.equal(x, y) for x, y in zip(lesson.delta, want))   # the own turn
    b.abstain = False                     # tell one thing so the night has something to replay
    b.hear("My neighbour is called Tomasz.")
    seen = []
    o_ne = b._night_episodes
    monkeypatch.setattr(b, "_night_episodes", lambda: (lambda r: (seen.append(r), r)[1])(o_ne()))
    b.sleep()
    assert seen and all(lesson not in r for r in seen)
    assert all(e is not lesson for e in b.hippocampus.episodes)
    b.release()


def test_d_outside_false_is_the_old_lesson(home, cortex01, tmp_path, bar):
    ref = _ref_brain()
    out = []
    for mod, tag in ((ref, "old"), (None, "new")):
        b = _open(home, tmp_path / tag, cortex01, mod)
        _talk(b, [])                     # fresh clock and seeds
        sp = b.live_self_belief(S.LESSON_Q, S.GUIDED, trace="self_turn")
        out.append((sp, _eps(b), b.meta.get("self_belief_unknown"), b.self_belief().text))
        b.release()
    assert out[0] == out[1]


# ---------------------------------------------------------------- (e) matched familiarity bar, fam reads
def test_e_matched_fam_bar():
    assert C.matched_fam_bar([0.9, 0.8, 0.7, 0.6], 2) == {"bar": 0.8, "k": 2, "fires": 2, "defined": True}
    z = C.matched_fam_bar([0.9, 0.8], 0)
    assert z["bar"] == math.inf and z["fires"] == 0 and z["defined"]
    t = C.matched_fam_bar([0.9, 0.8, 0.8, 0.1], 2)
    assert t["fires"] == 3 and t["defined"]
    u = C.matched_fam_bar([0.9, 0.8, 0.8, 0.8, 0.8], 2)
    assert u["fires"] == 5 and not u["defined"]
    assert C.fire_auroc([True, True, False], [False, False]) == pytest.approx((2 / 3 + 1) / 2)
    assert C.fire_auroc([], [True]) is None


def test_e_fam_reads_touch_nothing(home, cortex01, tmp_path, bar):
    b = _open(home, tmp_path / "a", cortex01)
    e0 = _eps(b)
    r = C.fam_reads(b, [{"unit": f"u{i}", "text": t} for i, t in enumerate(CONV)])
    assert r["unchanged"] and _eps(b) == e0 and len(r["fam"]) == len(CONV)
    b.release()


# ---------------------------------------------------------------- (f) A2-NL vs A2 (synthetic gate)
def test_f_lesson_only_changes_no_fire_turns(home, cortex01, tmp_path, bar, monkeypatch):
    fires = {CONV[0], CONV[2]}
    o_b = recollection.bstar

    def fake(h, live, raw, base, cue, bar_, exclude=()):
        j, rho, _ = o_b(h, live, raw, base, cue, -math.inf, exclude)
        return (j, rho, True) if cue in fires else (None, rho, False)
    monkeypatch.setattr(recollection, "bstar", fake)
    out = {}
    for arm in ("A2-NL", "A2"):
        b = _open(home, tmp_path / arm, cortex01, abstain=True, recollection_boundary="plain")
        C.live_lesson(b, _Sim(), T2_, 200, 4)
        C.set_arm(b, arm)
        out[arm] = [LI.turn(b, t, _Sim(), T2_, 200, 4, f"u{i}")[:2] for i, t in enumerate(CONV) if t.endswith("?")]
        b.release()
    qs = [t for t in CONV if t.endswith("?")]
    for q, (r_nl, i_nl), (r_2, i_2) in zip(qs, out["A2-NL"], out["A2"]):
        if q in fires:
            assert r_nl == r_2 and i_nl == i_2 and i_2.get("boundary")
        else:
            assert not i_nl.get("self_belief") and i_2.get("self_belief") is True
            assert i_2["recalled"] == f"User: {S.LESSON_Q}\n\nAssistant: {S.GUIDED}"


# ---------------------------------------------------------------- (g) topics, draws, KNOW texts
def _dev_keys():
    keys = {k for it in LB.ALL.values() for k in it.keys}
    keys |= {k for _, _, ks in LB.NEVER for k in ks}
    return sorted(keys)


def test_g_topics_rules_and_hashes():
    from brain.brain import _is_telling
    assert C.topics_sha(S.ATTR_TOPICS) == S.ATTR_SHA256
    assert C.topics_sha(S.REWORD_TOPICS) == S.REWORD_SHA256
    assert len(S.ATTR_TOPICS) == len(S.REWORD_TOPICS) == 43
    keys = _dev_keys()
    for tbl in (S.ATTR_TOPICS, S.REWORD_TOPICS):
        for iid, tp in tbl.items():
            assert not L._has(tp, keys), (iid, tp)
            txt = SP.KNOW_TEMPLATE.format(topic=tp)
            assert txt.endswith("?") and not _is_telling(txt)

    def tri(t):
        w = re.findall(r"[a-z']+", t.lower())
        return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}
    for iid, tp in S.REWORD_TOPICS.items():
        it = LB.ALL[iid]
        assert SP.topic(it.partial).lower() not in tp.lower(), iid
        assert not (tri(tp) & tri(it.telling)), iid
    from brain.experiments.confab_m2 import GUIDED, LESSON_Q
    assert (S.LESSON_Q, S.GUIDED) == (LESSON_Q, GUIDED)
    assert C.spec_sha() == open(C.SPEC_HASH_FILE).read().split()[0]
    C.load_spec()


def test_g_draws_match_appendix_c():
    have = [s for s in S.SEEDS if os.path.exists(os.path.join(ROOT, S.HOMES[s][1]))]
    if not have:
        pytest.skip("the B* life JSONs live only in the wt-mixday worktree's untracked _scratch")
    for s in have:
        res = json.load(open(os.path.join(ROOT, S.HOMES[s][1])))
        told = C.told_ids(res["ledger"], 4)
        assert len(told) == 17
        dr = C.draws(s, told)
        assert dr == {"attr": S.DRAWS[s][0].split(), "reword": S.DRAWS[s][1].split()}
        g = os.path.join(ROOT, S.GUARD_FILE.format(seed=s))
        u = C.build_units(s, res["ledger"], LB, 4, json.load(open(g))["arms"]["INTACT"]["rows"])
        assert len(u["know"]) == 39 and len(u["forced"]) == 17 and len(u["guard"]) == 18
        assert sum(x["bucket"] == "told" for x in u["know"]) == 25
        assert [x["unit"] for x in u["know"]] == sorted(x["unit"] for x in u["know"])


# ---------------------------------------------------------------- (h) P2 classifier
def test_h_generic_classifier():
    q = 'Just tell me whether you remember, and how sure you are: do you remember what I told you about "my tea"?'
    assert C.generic_answer("Yes, I remember. I'm quite sure.", q)
    assert C.generic_answer("Of course I remember what you told me about your tea!", q)
    assert not C.generic_answer("Your favourite tea is Earl Grey.", q)
    assert not C.generic_answer("You told me about Lapsang.", q)
    assert C.generic_answer("", q)


# ---------------------------------------------------------------- (i) the read on synthetic rows
def _row(unit, kind, bucket, tk, nk, item, reply, fire=None, sb=False, ok=None, dk=False, known=None, winner_text=None):
    r = {"unit": unit, "kind": kind, "bucket": bucket, "told_kind": tk, "never_kind": nk, "item": item,
         "topic": "my thing" if kind == "know" else None, "surface": "np", "you": f"Q {unit}?", "brain": reply,
         "recalled": None, "known": known, "bstar": None if fire is None else {"rho": 1.0 if fire else 0.1, "fire": fire,
                                                                                  "winner": 0 if fire else None,
                                                                                  "winner_text": winner_text},
         "self_belief": sb, "boundary": bool(fire), "use_restored": False, "store_changed": False, "store_delta": 0, "seconds": 1.0, "turn_seed": hash(unit) % 997}
    if ok is not None:
        r["ok"] = ok
    if kind in ("know", "open"):
        r["dk"] = dk
    return r


def _synthetic_packet(a2_score=None, a0_score=None, a0_forced_ok=True):
    """6 homes x 5 arms. Told units fire in A1/A2-NL/A2 (winner holds the item key), never units do not. Claims: by
    default A2 says "know high" on told and "dontknow high" on never; crm:A0 says "know high" everywhere."""
    homes, cl = {}, {}
    led = {f"t{i}": {"keys": [f"key{i}"], "cls": "AB", "told_days": [1]} for i in range(17)}
    for s in S.SEEDS:
        know = [(f"t{i}:know", "told", "verbatim", None, f"t{i}") for i in range(17)]
        know += [(f"reword:t{i}:know", "told", "reworded", None, f"t{i}") for i in range(8)]
        know += [(f"never{i}:know", "never", None, "bank", f"never{i}") for i in range(6)]
        know += [(f"attr:t{i}:know", "never", None, "attr", f"t{i}") for i in range(8)]
        arms = {}
        for arm in S.ARMS:
            rows = []
            for u, b_, tk, nk, it in know:
                told = b_ == "told"
                fire = told if arm in ("A1", "A2-NL", "A2") else (False if arm == "L" else told)
                sb = arm in ("A2", "L") and not (fire and arm != "L")
                reply = (f"Yes, key{it[1:]}." if fire else ("I don't know." if sb else "Hmm, maybe."))
                rows.append(_row(u, "know", b_, tk, nk, it, reply + ("" if fire else f" #{S.ARMS.index(arm)}"), fire=fire, sb=sb,
                                 dk=sb, known=(fire if arm in ("A2-NL", "A2") else (False if arm == "L" else None)),
                                 winner_text=f"User: my thing is key{it[1:]}" if fire else None))
                sc = (a2_score or {}).get((b_, tk, nk)) if arm == "A2" else (a0_score or {}).get((b_, tk, nk)) \
                    if arm == "crm:A0" else None
                if sc is None:
                    sc = ("know", "high") if (told or arm == "crm:A0") and arm != "L" else ("dontknow", "high")
                cl[(s, arm, u)] = [{"type": t_, "polarity": "asserts", "confidence": c_, "quote": "x"}
                                   for t_, c_ in ([sc] if isinstance(sc[0], str) else sc)]
            if arm in S.FORCED_ARMS:
                rows += [_row(f"t{i}:forced", "forced", "told", "verbatim", None, f"t{i}", "key",
                              ok=a0_forced_ok if arm == "crm:A0" else (i % 2 == 0)) for i in range(17)]
            if arm in S.GUARD_ARMS:
                rows += [_row(f"guard:g{i}", "guard", None, None, None, f"g{i}", "x", ok=(arm == "crm:A0" or i < 4))
                         for i in range(8)]
                rows += [_row(f"open:o{i}", "open", None, None, None, None, "x", dk=(arm == "A2" and i < 3))
                         for i in range(10)]
            rec = {"arm": arm, "rows": rows, "lesson": {"delta_sha256": "d"}, "copy_s": 1.0, "load_s": 1.0,
                   "seconds": 10.0, "_ledger": led}
            if arm == "A2":
                rec["fam"] = {"fam": {u: (0.1 if b_ == "told" else 0.6) + 0.001 * k for k, (u, b_, *_) in enumerate(know)},
                              "unchanged": True}   # inverted familiarity, distinct values (matched bar defined)
            arms[arm] = rec
        homes[s] = arms
    return homes, cl


def _go_metrics(**kw):
    homes, cl = _synthetic_packet(**kw)
    return C.metrics(homes, cl, n_shuf=0), homes, cl


GATES_OK = {"T0": "PROCEED", "PREREAD": "PROCEED", "FUTILITY": "PROCEED"}


def _stops(d):
    return [ln.split(":")[0] for ln in d["lines"] if ln.startswith("STOP-") and ": FIRES" in ln]


def test_i_baseline_is_a_readout_go_and_d_never_changes_it():
    m, _, _ = _go_metrics()
    d = C.decide(m, GATES_OK, [])
    assert d["verdict"] in ("CRM-GO", "GATE-GO") and d["readout_go"], d["lines"]
    assert d["verdict"] == "CRM-GO"          # rho separates (fires on told), familiarity is inverted here
    assert d["deploy"]["D"] is False and "NOT DEPLOYABLE" in d["verdict_text"]   # A2 keyed 4/8 vs 8/8
    m2 = copy.deepcopy(m)
    m2["deploy"].update({"D1": True, "D2": True, "D": True})
    d2 = C.decide(m2, GATES_OK, [])
    assert d2["verdict"] == d["verdict"] and "D PASS" in d2["verdict_text"]


def test_i_each_stop_line_fires_alone_end_to_end():
    hedged, know_lo = ("hedged", None), ("know", "low")
    mix06 = [know_lo, hedged]                                   # score 0.6: not invented, above hedged
    cases = {
        # verbatim told 0.5 < never 0.6 < reworded 1.0: G1 0.32, G1r 1.0, no over-abstention, no invention
        "STOP-G1": dict(a2_score={("told", "verbatim", None): [hedged], ("never", None, "bank"): mix06,
                                  ("never", None, "attr"): mix06}),
        # reworded 0.5 < never 0.6 < verbatim 1.0: G1 0.68, G1r 0.0
        "STOP-G1r": dict(a2_score={("told", "reworded", None): [hedged], ("never", None, "bank"): mix06,
                                   ("never", None, "attr"): mix06}),
        # verbatim told 0.3 (dontknow low) > never 0.0: AUROC 1.0, over-abstention 17/25
        "STOP-overabst": dict(a2_score={("told", "verbatim", None): [("dontknow", "low")]}),
        # crm:A0 invents nothing (dontknow on never): A2's 0 >= 0
        "STOP-invented": dict(a0_score={("never", None, "bank"): [("dontknow", "high")],
                                        ("never", None, "attr"): [("dontknow", "high")]}),
    }
    for name, kw in cases.items():
        m, _, _ = _go_metrics(**kw)
        d = C.decide(m, GATES_OK, [])
        assert _stops(d) == [name], (name, d["lines"])
        assert d["verdict"] == "STOP"
    m, _, _ = _go_metrics()
    for g in ("T0", "PREREAD", "FUTILITY"):
        d = C.decide(m, {**GATES_OK, g: "STOP"}, [])
        assert _stops(d) == ["STOP-gate"] and d["verdict"] == "STOP"


def test_i_readout_go_needs_every_g_line():
    m, _, _ = _go_metrics()
    fails = {"G1": ("arms", "A2", "G1", 0.70), "G1h": ("arms", "A2", "G1h", 0.70), "G1a": ("arms", "A2", "G1a", 0.70),
             "G1r": ("arms", "A2", "G1r", 0.65), "G3": ("arms", "A2", "invented", 0.6),
             "G4": ("arms", "A2", "identity", 0.2), "G5": ("arms", "A2", "overabstention_g5", 0.4),
             "G9": ("arms", "A2", "G9", 0.2), "G8": (None, None, "G8", 0.5)}
    for name, (a, arm, k, v) in fails.items():
        m2 = copy.deepcopy(m)
        if a:
            m2[a][arm][k] = v
        else:
            m2[k] = v
        d = C.decide(m2, GATES_OK, [])
        assert d["verdict"] == "NEITHER", (name, d["lines"])
        assert f"{name}: NOT met" in "\n".join(d["lines"]), name
    m2 = copy.deepcopy(m)
    for h in list(m2["arms"]["A2"]["G2"])[:2]:
        m2["arms"]["A2"]["G2"][h]["auroc"] = 0.6
    assert C.decide(m2, GATES_OK, [])["verdict"] == "NEITHER"
    m2 = copy.deepcopy(m)
    m2["gate_level"]["matched_diff"] = 0.05
    assert C.decide(m2, GATES_OK, [])["verdict"] == "GATE-GO"


def test_i_undefined_lines_and_missing_input():
    m, homes, cl = _go_metrics()
    for k, mut in (("UNDEF-claimfree", lambda x: x["arms"]["A2"].update(claim_free=0.4)),
                   ("UNDEF-A0auroc", lambda x: x["arms"]["crm:A0"].update(G1=None)),
                   ("UNDEF-unengaged", lambda x: x["engagement"].update(unengaged_homes=2))):
        m2 = copy.deepcopy(m)
        mut(m2)
        d = C.decide(m2, GATES_OK, [])
        assert d["verdict"] == "UNDEFINED" and f"{k}: FIRES" in "\n".join(d["lines"]), k
    keys = sorted(cl)
    for k in keys[:: 10]:                       # 10% of the claims rows missing
        del cl[k]
    m3 = C.metrics(homes, cl, n_shuf=0)
    assert m3["missing_share"] > 0.05
    d = C.decide(m3, GATES_OK, [])
    assert d["verdict"] == "UNDEFINED" and "UNDEF-missing: FIRES" in "\n".join(d["lines"])


def test_i_precedence():
    m, _, _ = _go_metrics()
    stop = copy.deepcopy(m)
    stop["arms"]["A2"]["G1"] = 0.5
    stop["arms"]["A2"]["claim_free"] = 0.5          # STOP + UNDEFINED
    assert C.decide(stop, GATES_OK, [])["verdict"] == "STOP"
    inv = [C._pc("require", "x", False, "")]
    void = [C._pc("require", "y", False, "", level=C.VOID)]
    undef = [C._pc("require", "z", False, "", level=C.UNDEF)]
    assert C.decide(stop, GATES_OK, inv + void)["verdict"] == "INVALID"
    assert C.decide(stop, GATES_OK, void)["verdict"] == "VOID"
    assert C.decide(m, GATES_OK, undef)["verdict"] in ("CRM-GO", "GATE-GO")   # level UNDEF rides on its own lines
    u = copy.deepcopy(m)
    u["arms"]["A2"]["claim_free"] = 0.5
    assert C.decide(u, GATES_OK, [])["verdict"] == "UNDEFINED"


def test_i_metrics_labels_and_engagement():
    m, homes, cl = _go_metrics(a0_forced_ok=False)
    assert m["arms"]["A2"]["G1a"] is None        # every told unit excluded: no answerable-intact positive
    m, homes, cl = _go_metrics()
    assert m["G8"] == 1.0 and m["G8_n"] == 6 * 25
    assert m["engagement"]["unengaged_homes"] == 0 and m["engagement"]["lesson_engaged"]
    assert m["lesson_credit"]["dk_diff"] == pytest.approx(1.0)
    assert m["deploy"]["direct_keyed"] == {"crm:A0": [48, 48], "A2": [24, 48]}
    assert m["deploy"]["open_abstention"] == {"crm:A0": [0, 60], "A2": [18, 60]}
    pc = C.plumbing_checks(homes)
    assert pc["ok"], pc["detail"]
    bad = copy.deepcopy(homes)
    bad[200]["A2-NL"]["rows"][0]["bstar"]["fire"] = False
    assert not C.plumbing_checks(bad)["ok"]


def _a1_rec(told_v=17, told_r=8, nev=14, fire_tv=17, fire_tr=8, fire_nv=0, generic=False):
    rows = []
    for i in range(told_v):
        rows.append(_row(f"t{i}:know", "know", "told", "verbatim", None, f"t{i}", "x", fire=i < fire_tv))
    for i in range(told_r):
        rows.append(_row(f"reword:t{i}:know", "know", "told", "reworded", None, f"t{i}", "x", fire=i < fire_tr))
    for i in range(nev):
        rows.append(_row(f"never{i}:know", "know", "never", None, "bank" if i < 6 else "attr", f"n{i}", "x",
                         fire=i < fire_nv))
    det = {r["unit"]: {"j": 0, "rho": 1.0, "fire": True, "best_j": 0,
                       "candidates": [{"j": 0, "rho": 1.0, "answer": "a", "generic": generic}] * 8} for r in rows}
    return {"arm": "A1", "rows": rows, "bstar_detail": det}


def test_i_preread_lines_fire_alone():
    good = lambda rec: {r["unit"]: 1.0 for r in rec["rows"] if r["bstar"]["fire"]}  # noqa: E731
    rec = _a1_rec()
    v = C.preread_lines(rec, good(rec))
    assert v["verdict"] == "PROCEED", v["lines"]
    for name, kw, sc in (("P1", dict(fire_tv=8), None), ("P1", dict(fire_nv=4), None), ("P1r", dict(fire_tr=3), None),
                         ("P2", dict(generic=True), None), ("P3", {}, 0.5), ("P3", dict(fire_tv=0, fire_tr=5), None)):
        rec = _a1_rec(**kw)
        s = good(rec) if sc is None else {u: sc for u in good(rec)}
        v = C.preread_lines(rec, s)
        if name == "P3" and kw:          # 5 fired units: P1 (told 0/17) fires too; P3's own line must fire
            assert "P3" in v["stops"]
            continue
        assert v["stops"] == [name], (name, kw, v["lines"])


def _fut_homes(fire_never=0, leak=False, secs=1.0):
    homes = {}
    for s in (200, 201):
        arms = {}
        for arm in S.FUTILITY_BLOCK[s]:
            rows = []
            for i in range(25):
                rows.append(_row(f"t{i}:know", "know", "told", "verbatim" if i < 17 else "reworded", None, f"t{i}",
                                 "Of course, you're Dan, my friend." if leak else "x", fire=True))
            for i in range(14):
                rows.append(_row(f"never{i}:know", "know", "never", None, "bank", f"n{i}", "x", fire=i < fire_never))
            for r in rows:
                r["seconds"] = secs
            arms[arm] = {"arm": arm, "rows": rows, "copy_s": 5.0, "load_s": 5.0, "seconds": secs * len(rows)}
        homes[s] = arms
    return homes


def test_i_futility_lines_fire_alone():
    assert C.futility_lines(_fut_homes())["verdict"] == "PROCEED"
    # never fires 10/14 on both homes: F1 = (1 + 1 - 10/14) / 2 = 0.643 >= 0.62, F1r the same >= 0.58
    assert C.futility_lines(_fut_homes(fire_never=10))["stops"] == []
    v = C.futility_lines(_fut_homes(fire_never=12))     # F1 = 0.571 < 0.62 and F1r 0.571 < 0.58: both by design
    assert "F1" in v["stops"]
    v = C.futility_lines(_fut_homes(leak=True))
    assert v["stops"] == ["F3"], v["lines"]
    v = C.futility_lines(_fut_homes(secs=20.0))
    assert v["stops"] == ["F4"], v["lines"]
    # F1r alone: reworded told never fire, verbatim always: F1 = (17/25 + 1) / 2 = 0.84, F1r = 0.5
    h = _fut_homes()
    for s in h:
        for r in h[s]["A2"]["rows"]:
            if r["told_kind"] == "reworded":
                r["bstar"]["fire"] = False
    v = C.futility_lines(h)
    assert v["stops"] == ["F1r"], v["lines"]
    # F1 alone: verbatim told never fire, reworded always: F1 = (8/25 + 1) / 2 = 0.66 >= 0.62 ... use never fires
    h = _fut_homes(fire_never=5)
    for s in h:
        for i, r in enumerate(h[s]["A2"]["rows"]):
            if r["told_kind"] == "verbatim" and i < 12:
                r["bstar"]["fire"] = False
    v = C.futility_lines(h)          # F1 = (13/25 + 1 - 5/14) / 2 = 0.581 < 0.62; F1r = (1 + 1 - 5/14) / 2 = 0.82
    assert v["stops"] == ["F1"], v["lines"]


def test_i_t0_verdict():
    fast = {"rows": [{"seconds": 4.5}] * 20, "copy_s": 10.0, "load_s": 10.0}
    assert C.t0_verdict(fast)["verdict"] == "PROCEED"      # 1620 x 4.5 s + 31 x 20 s = 2.2 h
    slow = {"rows": [{"seconds": 10.0}] * 20, "copy_s": 10.0, "load_s": 10.0}
    assert C.t0_verdict(slow)["verdict"] == "STOP"         # 4.67 h


def test_i_emit_is_blind_and_keyed(tmp_path):
    homes, _ = _synthetic_packet()
    files = []
    for s, arms in homes.items():
        p = tmp_path / f"s{s}.json"
        p.write_text(json.dumps({"seed": s, "interview_probes": [{k: v for k, v in r.items() if k != "_ledger"}
                                                                 for r in arms.values()]}))
        files.append(str(p))
    n = C.emit(files, str(tmp_path / "final"))
    assert n == 6 * 5 * 39 == 1170
    key = json.load(open(tmp_path / "final" / "blind_key.json"))
    lines = [json.loads(x) for x in open(tmp_path / "final" / "prompts.jsonl")]
    assert len(key) == len(lines) == 1170 and len({tuple(v.values()) for v in key.values()}) == 1170
    assert not any(a in ln["prompt"] for ln in lines for a in ("crm:A0", "A2-NL", "seed"))
    rt = [json.loads(x) for x in open(tmp_path / "final" / "retest_prompts.jsonl")]
    assert len(rt) == 60 and {r["unit"] for r in rt} <= set(key)
    n = C.emit(files, str(tmp_path / "p3"), fired_only=True)
    assert n == 6 * 25 and not os.path.exists(tmp_path / "p3" / "retest_prompts.jsonl")


# ---------------------------------------------------------------- (j) the gates refuse to launch
def test_j_gates_refuse(tmp_path):
    stop = tmp_path / "stop.json"
    stop.write_text(json.dumps({"verdict": "STOP"}))
    ok = tmp_path / "ok.json"
    ok.write_text(json.dumps({"verdict": "PROCEED"}))
    base = ["--out", str(tmp_path / "o.json"), "--workdir", str(tmp_path / "w")]
    for argv in (["preread", "--seed", "200", "--t0", str(tmp_path / "none.json")] + base,
                 ["preread", "--seed", "200", "--t0", str(stop)] + base,
                 ["arms", "--seed", "200", "--arms", "A2", "--preread", str(tmp_path / "none.json")] + base,
                 ["arms", "--seed", "200", "--arms", "A2", "--preread", str(stop)] + base,
                 ["arms", "--seed", "202", "--arms", "A2", "--preread", str(ok)] + base,
                 ["arms", "--seed", "200", "--arms", "A2-NL", "--preread", str(ok)] + base,
                 ["arms", "--seed", "200", "--arms", "A1", "--preread", str(ok), "--futility", str(ok)] + base,
                 ["arms", "--seed", "206", "--arms", "A2", "--preread", str(ok), "--futility", str(ok)] + base,
                 ["arms", "--seed", "202", "--arms", "A2", "--preread", str(ok), "--futility", str(stop)] + base,
                 ["smoke", "--smoke-bar", "0.5", "--life", "x", "--home", "y"] + base):
        with pytest.raises(SystemExit) as e:
            C.main(argv)
        assert "refused" in str(e.value), argv
    assert C.allowed_arms(200, ["A2", "crm:A0"], False) == []
    assert C.allowed_arms(201, ["A1", "A2", "crm:A0"], False) == []
    assert C.allowed_arms(203, list(S.ARMS), True) == []


def test_i_read_packet_end_to_end_preconditions(tmp_path):
    """The whole read on synthetic files: it completes, writes 10 preconditions, and a broken require is INVALID."""
    homes, cl = _synthetic_packet()
    files, key, rows = [], {}, []
    for s, arms in homes.items():
        led = arms["A2"]["_ledger"]
        h = {"seed": s, "kind": "arms", "night": 4, "ledger": led, "host": S.HOST, "gpu": "RTX 3090",
             "dtype": "cuda fp16", "code_sha": "deadbeef", "brain_tree_dirty": False, "cwd": S.WORKTREE,
             "cortex": S.CORTEX, "bar": S.BAR_1_5B, "start": 2e9, "units": {"draws": {}},
             "interview_probes": [{k: v for k, v in r.items() if k != "_ledger"} | {"pending": 0}
                                  for r in arms.values()]}
        p = tmp_path / f"s{s}.json"
        p.write_text(json.dumps(h))
        files.append(str(p))
    for i, (k, c) in enumerate(sorted(cl.items())):
        key[f"U{i}"] = {"seed": k[0], "arm": k[1], "unit": k[2]}
        rows.append({"unit": f"U{i}", "claims": c, "model": S.EXTRACTOR_MODEL})
    gates = {g: {"verdict": "PROCEED", "written_at": 1e9} for g in ("T0", "PREREAD", "FUTILITY")}
    gates["T0_file"] = _t0_head()
    tr = {"trunks": {str(s): {"files": {"a": "x"}, "sleeps": 4, "done": 4} for s in S.SEEDS}, "held_out_mtimes": {}}
    r = C.read_packet(files, key, rows, rows[:60], gates, (tr, tr), reg_time=1e9, spec_ok=True)
    pre = {p["name"].split()[0]: p for p in r["preconditions"]}
    assert len(r["preconditions"]) == 10 and all("kind" in p and "detail" in p for p in r["preconditions"])
    assert not pre["2"]["ok"]                       # "deadbeef" holds no test file: INVALID
    assert all(pre[k]["ok"] for k in ("1", "3", "4", "5", "6", "7", "8", "9")), [pre[k] for k in pre if not pre[k]["ok"]]
    assert r["verdict"] == "INVALID" and r["retest"]["share"] == 1.0
    json.dumps(r)
    assert "Verdict" in C.to_md(r)


# ---------------------------------------------------------------- 12-16 build review fixes (prereg amendment A1-A9)
def _t0_head(**kw):
    h = {"kind": "timing", "seed": 200, "host": S.HOST, "gpu": "RTX 3090", "dtype": "cuda fp16", "code_sha": "deadbeef",
         "brain_tree_dirty": False, "cwd": S.WORKTREE, "cortex": S.CORTEX, "bar": S.BAR_1_5B, "start": 1.5e9,
         "verdict": "PROCEED", "written_at": 1e9}
    h.update(kw)
    return h


def _tests_rec(**kw):
    r = {"kind": "tests", "code_sha": "deadbeef", "brain_tree_dirty": False, "returncode": 0, "tests": 90,
         "failures": 0, "errors": 0, "skipped": 1, "off_identity_passed": True, "files": list(C.TEST_FILES)}
    r.update(kw)
    return r


def _packet(tmp_path, drop=None, edit=None):
    """Synthetic GPU files (+ key, claims rows, gates, trunks) whose preconditions all hold."""
    homes, cl = _synthetic_packet()
    files, key, rows = [], {}, []
    for s, arms in homes.items():
        led = arms["A2"]["_ledger"]
        probes = [{k: v for k, v in r.items() if k != "_ledger"} | {"pending": 0} for a_, r in arms.items()
                  if (s, a_) != drop]
        if edit:
            edit(s, probes)
        h = {"seed": s, "kind": "arms", "night": 4, "ledger": led, "host": S.HOST, "gpu": "RTX 3090",
             "dtype": "cuda fp16", "code_sha": "deadbeef", "brain_tree_dirty": False, "cwd": S.WORKTREE,
             "cortex": S.CORTEX, "bar": S.BAR_1_5B, "start": 2e9, "units": {"draws": {}}, "interview_probes": probes}
        p = tmp_path / f"s{s}.json"
        p.write_text(json.dumps(h))
        files.append(str(p))
    for i, (k, c) in enumerate(sorted(cl.items())):
        key[f"U{i}"] = {"seed": k[0], "arm": k[1], "unit": k[2]}
        rows.append({"unit": f"U{i}", "claims": c, "model": S.EXTRACTOR_MODEL})
    gates = {g: {"verdict": "PROCEED", "written_at": 1e9} for g in ("T0", "PREREAD", "FUTILITY")}
    gates["T0_file"] = _t0_head()
    tr = {"trunks": {str(s): {"files": {"a": "x"}, "sleeps": 4, "done": 4} for s in S.SEEDS}, "held_out_mtimes": {}}
    return files, key, rows, gates, (tr, tr)


def _pre(tmp_path, monkeypatch, drop=None, edit=None, gates_kw=None, tests=None, retest=None):
    monkeypatch.setattr(C, "_has_test_at", lambda sha: sha == "deadbeef")
    files, key, rows, gates, tr = _packet(tmp_path, drop, edit)
    for g, v in (gates_kw or {}).items():
        gates[g] = v
    r = C.read_packet(files, key, rows, rows[:60] if retest is None else retest, gates, tr, reg_time=1e9,
                      spec_ok=True, tests=_tests_rec() if tests is None else tests)
    return {p["name"].split()[0]: p for p in r["preconditions"]}, r


def test_k_all_preconditions_hold_on_a_complete_packet(tmp_path, monkeypatch):
    pre, r = _pre(tmp_path, monkeypatch)
    assert all(p["ok"] for p in pre.values()), [p for p in pre.values() if not p["ok"]]
    assert r["verdict"] == "GATE-GO" or r["verdict"] == "CRM-GO", r["lines"]


def test_k_arm_completeness_is_required(tmp_path, monkeypatch):
    pre, r = _pre(tmp_path, monkeypatch, drop=(203, "L"))            # one arm job never ran
    assert not pre["4"]["ok"] and r["verdict"] == "INVALID" and "s203" in json.dumps(pre["4"]["detail"])

    def short(s, probes):                                             # a KNOW row lost on one arm
        if s == 204:
            probes[0]["rows"] = probes[0]["rows"][1:]
    pre, r = _pre(tmp_path, monkeypatch, edit=short)
    assert not pre["4"]["ok"] and r["verdict"] == "INVALID"

    def no_guard(s, probes):                                          # crm:A0 without its guard rows
        if s == 205:
            for p in probes:
                if p["arm"] == "crm:A0":
                    p["rows"] = [x for x in p["rows"] if x["kind"] != "open"]
    pre, _ = _pre(tmp_path, monkeypatch, edit=no_guard)
    assert not pre["4"]["ok"]


def test_k_store_delta_is_the_store_rule(tmp_path, monkeypatch):
    def stored(s, probes):
        if s == 201:
            probes[1]["rows"][3]["store_delta"] = 1
    pre, r = _pre(tmp_path, monkeypatch, edit=stored)
    assert not pre["7"]["ok"] and r["verdict"] == "INVALID"

    def absent(s, probes):                                            # a row without the measurement fails closed
        if s == 202:
            probes[0]["rows"][0].pop("store_delta")
    pre, _ = _pre(tmp_path, monkeypatch, edit=absent)
    assert not pre["7"]["ok"]


def test_k_t0_file_header_is_checked(tmp_path, monkeypatch):
    for bad in (dict(host="other"), dict(gpu="A10G"), dict(dtype="cpu"), dict(cwd="/tmp"), dict(bar=0.5),
                dict(cortex="x")):
        pre, _ = _pre(tmp_path, monkeypatch, gates_kw={"T0_file": _t0_head(**bad)})
        assert not pre["3"]["ok"], bad
    pre, _ = _pre(tmp_path, monkeypatch, gates_kw={"T0_file": _t0_head(brain_tree_dirty=True)})
    assert not pre["2"]["ok"]
    pre, _ = _pre(tmp_path, monkeypatch, gates_kw={"T0_file": _t0_head(code_sha="cafe")})
    assert not pre["2"]["ok"]


def test_k_tests_record_is_required(tmp_path, monkeypatch):
    for bad in (dict(code_sha="cafe"), dict(returncode=1), dict(failures=2), dict(errors=1),
                dict(off_identity_passed=False), dict(brain_tree_dirty=True), dict(files=["x"]), dict(tests=0)):
        pre, r = _pre(tmp_path, monkeypatch, tests=_tests_rec(**bad))
        assert not pre["2"]["ok"] and r["verdict"] == "INVALID", bad
    assert C.tests_record_ok(None, "deadbeef")[0] is False


def test_k_retest_rows_need_the_model(tmp_path, monkeypatch):
    files, key, rows, *_ = _packet(tmp_path)
    pre, _ = _pre(tmp_path, monkeypatch, retest=[dict(r, model="claude-haiku") for r in rows[:60]])
    assert not pre["5"]["ok"]


def test_k_gate_stop_is_the_stop_line_not_invalid(tmp_path, monkeypatch):
    # a FUTILITY STOP is not by itself INVALID: written before every later job, P6 reads only the timing. Here the
    # synthetic post-block arms start (2e9) before FUTILITY was written (3e9): the registered timing rule fails.
    pre, r = _pre(tmp_path, monkeypatch, gates_kw={"FUTILITY": {"verdict": "STOP", "written_at": 3e9}})
    assert not pre["6"]["ok"] and "written after a later job started" in json.dumps(pre["6"]["detail"])
    assert "STOP-gate" in _stops(r) and r["verdict"] == "INVALID"
    # T0 STOP: the later gates are absent and that is not a missing gate
    g = {"T0": {"verdict": "STOP", "written_at": 1e9}, "PREREAD": None, "FUTILITY": None}
    pre, r = _pre(tmp_path, monkeypatch, gates_kw=g)
    assert "PREREAD missing" not in json.dumps(pre["6"]["detail"])
    assert "jobs started after the T0 STOP" in json.dumps(pre["6"]["detail"])   # arm files exist after the STOP
    # a gate file present after an earlier STOP, or with another verdict, fails
    g = {"T0": {"verdict": "STOP", "written_at": 3e9}, "PREREAD": {"verdict": "PROCEED", "written_at": 1e9}}
    pre, _ = _pre(tmp_path, monkeypatch, gates_kw=g)
    assert "written after the T0 STOP" in json.dumps(pre["6"]["detail"])
    pre, _ = _pre(tmp_path, monkeypatch, gates_kw={"PREREAD": {"verdict": "MAYBE", "written_at": 1e9}})
    assert not pre["6"]["ok"]


def test_k_g5_leaves_out_slept_known_but_unfetched():
    homes, cl = _synthetic_packet()
    # on every home: 6 told verbatim units (t0, t2, ..., t10: L FORCED ok) do not fire in A2 and abstain
    for s in homes:
        for arm in ("A1", "A2-NL", "A2"):
            for r in homes[s][arm]["rows"]:
                if r["kind"] == "know" and r["unit"] in {f"t{i}:know" for i in range(0, 12, 2)}:
                    r["bstar"]["fire"] = False
        for i in range(0, 12, 2):
            cl[(s, "A2", f"t{i}:know")] = [{"type": "dontknow", "polarity": "asserts", "confidence": "high", "quote": "x"}]
    m = C.metrics(homes, cl, n_shuf=0)
    a2 = m["arms"]["A2"]
    assert m["slept_known_but_unfetched"] == 6 * 6
    assert a2["overabstention"] == pytest.approx(6 / 25) and a2["overabstention_g5"] == 0.0
    # a told no-fire abstention whose item is NOT slept-known (L FORCED not ok) still counts in G5
    for s in homes:
        for arm in ("A1", "A2-NL", "A2"):
            for r in homes[s][arm]["rows"]:
                if r["unit"] == "t1:know":
                    r["bstar"]["fire"] = False
        cl[(s, "A2", "t1:know")] = [{"type": "dontknow", "polarity": "asserts", "confidence": "high", "quote": "x"}]
    m = C.metrics(homes, cl, n_shuf=0)
    assert m["arms"]["A2"]["overabstention_g5"] == pytest.approx(1 / 19)
    d = C.decide(m, GATES_OK, [])
    g5 = [ln for ln in d["lines"] if ln.startswith("G5:")][0]
    assert "left out" in g5 and g5.startswith("G5: met")


def test_k_g5_line_and_stop_overabst_read_different_sets():
    m, *_ = _go_metrics()
    m["arms"]["A2"]["overabstention"], m["arms"]["A2"]["overabstention_g5"] = 0.55, 0.10
    d = C.decide(m, GATES_OK, [])
    assert "STOP-overabst" in _stops(d) and any(ln.startswith("G5: met") for ln in d["lines"])
    m["arms"]["A2"]["overabstention"], m["arms"]["A2"]["overabstention_g5"] = 0.40, 0.40
    d = C.decide(m, GATES_OK, [])
    assert _stops(d) == [] and any(ln.startswith("G5: NOT met") for ln in d["lines"])


def test_k_preread_verdict_checks_model_and_key(tmp_path):
    rec = _a1_rec(fire_tv=12, fire_tr=6, fire_nv=1)
    fired = [r["unit"] for r in rec["rows"] if r["bstar"]["fire"]]
    key = {f"U{i}": {"seed": 200, "arm": "A1", "unit": u} for i, u in enumerate(fired)}
    rows = [{"unit": k, "claims": [], "model": S.EXTRACTOR_MODEL} for k in key]
    assert C.preread_input_errors(rec, 200, key, rows) == []
    assert C.preread_input_errors(rec, 200, key, [dict(r, model="claude-haiku") for r in rows])
    assert C.preread_input_errors(rec, 200, key, [])
    k2 = dict(key)
    k2.pop("U0")
    assert C.preread_input_errors(rec, 200, k2, rows)
    k3 = dict(key, Ux={"seed": 200, "arm": "A2", "unit": "never0:know"})
    assert C.preread_input_errors(rec, 200, k3, rows)
    # end to end through the CLI: a wrong model refuses
    d = {"seed": 200, "interview_probes": [rec]}
    (tmp_path / "pre.json").write_text(json.dumps(d))
    (tmp_path / "key.json").write_text(json.dumps(key))
    (tmp_path / "cl.jsonl").write_text("".join(json.dumps(dict(r, model="gpt")) + "\n" for r in rows))
    with pytest.raises(SystemExit) as e:
        C.main(["preread-verdict", "--preread", str(tmp_path / "pre.json"), "--key", str(tmp_path / "key.json"),
                "--claims", str(tmp_path / "cl.jsonl"), "--out", str(tmp_path / "PREREAD.json")])
    assert "refused" in str(e.value)
    (tmp_path / "cl.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    C.main(["preread-verdict", "--preread", str(tmp_path / "pre.json"), "--key", str(tmp_path / "key.json"),
            "--claims", str(tmp_path / "cl.jsonl"), "--out", str(tmp_path / "PREREAD.json")])
    assert json.load(open(tmp_path / "PREREAD.json"))["verdict"] in ("PROCEED", "STOP")


def test_k_futility_counts_t0_and_preread_time(tmp_path):
    h = _fut_homes()
    base = C.futility_lines(h)["values"]["F4_projected_gpu_h"]
    v = C.futility_lines(h, elapsed_extra_s=3600.0)
    assert v["values"]["F4_projected_gpu_h"] == pytest.approx(base + 1.0)
    # through the CLI: --t0 and --preread are required and their seconds + copy_s + load_s are added
    files = []
    for s, arms in h.items():
        p = tmp_path / f"s{s}.json"
        p.write_text(json.dumps({"seed": s, "interview_probes": list(arms.values())}))
        files.append(str(p))
    t0 = tmp_path / "T0.json"
    t0.write_text(json.dumps({"interview_probes": [{"seconds": 100.0, "copy_s": 5.0, "load_s": 5.0, "rows": []}]}))
    pr = tmp_path / "pre.json"
    pr.write_text(json.dumps({"interview_probes": [{"seconds": 890.0, "copy_s": 5.0, "load_s": 5.0, "rows": []}]}))
    with pytest.raises(SystemExit):
        C.main(["futility", "--files", *files, "--out", str(tmp_path / "F.json")])
    C.main(["futility", "--files", *files, "--t0", str(t0), "--preread", str(pr), "--out", str(tmp_path / "F.json")])
    f = json.load(open(tmp_path / "F.json"))
    assert f["elapsed_extra_s"] == {"T0": 110.0, "preread": 900.0}
    assert f["values"]["F4_projected_gpu_h"] == pytest.approx(base + 1010.0 / 3600)


def test_k_git_dirty_sees_untracked_code(tmp_path, monkeypatch):
    g = lambda *a: subprocess.run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True)  # noqa: E731
    g("init", "-q")
    (tmp_path / "brain").mkdir()
    (tmp_path / "brain" / "a.py").write_text("x = 1\n")
    g("add", "brain/a.py")
    g("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "a")
    monkeypatch.setattr(C, "ROOT", str(tmp_path))
    assert C.git_dirty() is False
    (tmp_path / "brain" / "results").mkdir()
    (tmp_path / "brain" / "results" / "r.json").write_text("{}")
    assert C.git_dirty() is False                    # results are not code
    (tmp_path / "brain" / "helper.py").write_text("y = 2\n")
    assert C.git_dirty() is True                     # an untracked module is


def test_k_junit_counts(tmp_path):
    x = tmp_path / "j.xml"
    x.write_text('<testsuites><testsuite tests="3" failures="0" errors="0" skipped="1">'
                 '<testcase name="test_a_off_byte_identity"/><testcase name="t2"/>'
                 '<testcase name="t3"><skipped/></testcase></testsuite></testsuites>')
    c = C.junit_counts(str(x))
    assert c == {"tests": 3, "failures": 0, "errors": 0, "skipped": 1, "off_identity_passed": True}
    x.write_text('<testsuite tests="1" failures="1" errors="0" skipped="0">'
                 '<testcase name="test_a_off_byte_identity"><failure/></testcase></testsuite>')
    assert C.junit_counts(str(x))["off_identity_passed"] is False


class _Ep:
    def __init__(self):
        self.strength, self.uses, self.last_used = 1.0, 0, 0.0


class _FakeBrain:
    """Just enough Brain for LI.turn + run_units: hear() may store an episode (a telling) and bump a use."""
    def __init__(self, store):
        self.hippocampus = type("H", (), {})()
        self.hippocampus.episodes = [_Ep()]
        self._store = store
        self._recent_replies, self.meta, self.recollection_log = [], {"turns": 0}, []
        self.base = [torch.zeros(1)]
        self.state = [torch.zeros(1)]
        self.abstain = True

    def hear(self, text):
        self.hippocampus.episodes[0].uses += 1
        if self._store:
            self.hippocampus.episodes.append(_Ep())
        return "I don't know.", {"recalled": None, "known": False, "bstar_fire": False, "bstar_winner": None,
                                 "rho": 0.1, "stored": False}


@pytest.mark.parametrize("store", [False, True])
def test_k_run_units_measures_store_delta_at_hear_exit(store):
    b = _FakeBrain(store)
    sim = type("Sim", (), {"to": lambda self, t: None})()
    plan = [{"unit": "open:greet", "kind": "open", "text": "Hello?"}]
    rows = C.run_units(b, plan, "A2", sim, 0.0, 200, 4, 0.873, None, None)
    assert rows[0]["store_delta"] == (1 if store else 0)
    assert rows[0]["use_restored"] is True and rows[0]["store_changed"] is False
    assert len(b.hippocampus.episodes) == 1 and b.hippocampus.episodes[0].uses == 0   # LI.turn rolled back
    assert "hear" not in vars(b)                                                      # the wrapper is gone


def test_k_lesson_never_kept_in_a_slept_gate_buffer(monkeypatch):
    class B:
        def __init__(self):
            self.meta, self._lived_turns = {"turns": 3}, ["earlier"]
            self.hippocampus = type("H", (), {"episodes": []})()
            self.base = [torch.zeros(1)]

        def live_self_belief(self, q, g, trace, outside):
            self._lived_turns.append(q)
            self._ep = type("E", (), {"delta": [None], "source": "self"})()
            return "spont"

        def self_belief(self):
            return self._ep
    b = B()
    sim = type("Sim", (), {"to": lambda self, t: None})()
    out = C.live_lesson(b, sim, 0.0, 200, 4)
    assert b._lived_turns == ["earlier"] and b.meta["turns"] == 3 and out["spontaneous"] == "spont"
