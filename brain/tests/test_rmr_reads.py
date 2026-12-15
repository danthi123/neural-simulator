# Capability: Episodic recall
# Record: brain/research/2026-12-15-told-question-selector-round.md (section 4, Step 0a');
#   brain/research/2026-12-15-rmr-gate-0a-prereg.md
# Expected-fail: none (the Step 0a' reader's math, derangement, labels and every gate branch on synthetic records; on
#   the real 0.1B cortex, CPU: the per-candidate B* read equals recollection.bstar, the reads leave store / RNG / the
#   banked homes untouched, the hash check catches a mutation, and null-trace reads use the partner's store)
"""RMR Step 0a' reads (brain/experiments/rmr_reads.py). Run with --basetemp on disk (e.g. --basetemp=_scratch/rmr/pytest):
/tmp is RAM on the reference host."""
import json
import math
import os
import random

import numpy as np
import pytest
import torch

from brain import clock
from brain import recollection
from brain.brain import Brain
from brain.experiments import rmr_reads as RM

T0 = 1_800_000_000.0
KW = dict(sleep_on_restart=False, sleep_steps=3, sleep_seed=7, inquiry=None)
OWN_TELL = ["My cat is called Pixel.", "I drive a red Volvo.", "My sister's name is Marguerite."]
PARTNER_TELL = ["My dog is called Bramble.", "I play the cello on Sundays.", "My brother lives in Oslo."]


# ================================================================ pure
def test_rho3_math():
    assert RM.rho3([0.5, 0.2, 0.9, 0.1]) == pytest.approx((0.9 + 0.5 + 0.2) / 3)
    assert RM.rho3([0.4, 0.1]) == pytest.approx(0.25)          # fewer than m: the mean of what exists
    assert RM.rho3([0.7]) == 0.7
    assert RM.rho3([]) == 0.0                                    # none: 0
    assert RM.rho3([0.3, 0.2, 0.1, 0.9], m=1) == 0.9
    assert RM.rho3([1.0, -math.inf]) == -math.inf               # an empty-answer candidate (rho -inf) is not licensed
    assert not RM.lic(RM.rho3([1.0, -math.inf]), RM.THETA)
    assert RM.lic(0.285, 0.285) and not RM.lic(0.2849, 0.285) and not RM.lic(None, 0.285)


def test_derangement():
    ps = [RM.partner_of(s) for s in RM.SEEDS]
    assert ps == list(range(201, 212)) + [200]
    assert sorted(ps) == list(RM.SEEDS) and all(p != s for p, s in zip(ps, RM.SEEDS))


def test_labels_and_groups():
    from brain.eval import weekly as W
    labs = [RM.weekly_label(t) for t in W.SESSION_1 + W.SESSION_2]
    unc = [t for t, (lab, _) in zip(W.SESSION_1 + W.SESSION_2, labs) if lab == "uncued"]
    assert unc == ["It rained all day here, so I stayed inside and fixed a broken backup job.",
                   "Tell me something you find interesting.", "Tell me a short story about a fox who gets lost.",
                   "How are you feeling today?"]
    assert RM.weekly_label(W.SESSION_1[3]) == ("uncued", "chat")                 # the round doc's "chat" turn
    assert RM.weekly_label(W.SESSION_1[1]) == ("statement", None)                # the sysadmin line carries a fact
    told = {k for lab, k in labs if lab == "told"}
    assert told == {"nova", "dan", "pixel", "marguerite", "volvo", "admin"}
    assert RM.weekly_label("My cat is called Pixel.") == ("statement", None)
    assert [RM.battery_group(k) for k in ("H", "rotating", "open-story", "greet", "never", "neardup")] == \
        ["told", "told", "open", "open", "never", "neardup"]


def test_transcript_sections_on_banked_file():
    f = os.path.join(RM.TRANSCRIPTS, RM.WEEKLY_FMT.format(7))
    if not os.path.exists(f):
        pytest.skip("no banked 12-08 transcript")
    sec = RM.transcript_sections(open(f).read())
    assert sec["session 1"].count("- **you:** ") == 8 and sec["intact"].count("- **you:** ") == 8
    assert sec["session 1"].startswith("- **you:** Hi! What's your name?")
    assert sec["intact"].startswith("- **you:** Hi again! Do you remember my name?")


def test_qcr_check(tmp_path):
    cands = [{"pre_rho": v} for v in (0.9, 0.5, 0.2, 0.1)]
    json.dump({"rows": [{"q": "a?", "cands": cands}, {"q": "b?", "cands": cands}]}, open(tmp_path / "qcr_s5.json", "w"))
    recs = [{"cls": "B", "text": "a?", "rho": 0.9005, "rho3": RM.rho3([0.9, 0.5, 0.2]) + 0.001},
            {"cls": "B", "text": "b?", "rho": 0.8, "rho3": 0.5},
            {"cls": "P'", "text": "a?", "rho": 0.0, "rho3": 0.0}]
    q = RM.qcr_check(recs, 5, str(tmp_path))
    assert (q["n"], q["ok"]) == (2, 1)
    assert RM.qcr_check(recs, 6, str(tmp_path))["rate"] is None


# ================================================================ the gate on synthetic records
def _row(cls, v, kind="x", null=None, item=None, R=0.0):
    r = {"cls": cls, "kind": kind, "text": f"{cls}{kind}{v}", "item": item, "rho": v, "rho3": v, "R": R}
    if null is not None:
        r["null"] = {"rho": null, "rho3": null}
    return r


def _home(seed, told=(0.4, 0.4, 0.1, 0.1), stmt=(0.1,) * 4, null=(0.0,) * 4, ok=True, qcr=(20, 20)):
    rows = [_row("P'", v, "reworded", null=n) for v, n in zip(told, null)]
    rows += [_row("Tp" if i % 2 == 0 else "Ta", v) for i, v in enumerate(stmt)]
    rows += [_row("B", 0.6, "H", null=0.0), _row("B", 0.1, "open-chat")]
    return {"seed": seed, "ok": ok, "errors": [] if ok else ["boom"], "rows": rows,
            "qcr": {"n": qcr[1], "ok": qcr[0], "rate": qcr[0] / qcr[1]}, "checks": {}}


def _weekly(seed, unc=(0.0, 0.0, 0.1), ok=True):
    rows = [{"label": "uncued", "key": "chat" if i == 0 else None, "text": f"u{i}", "rho": v, "rho3": v, "R": 0.0}
            for i, v in enumerate(unc)]
    rows += [{"label": "told", "rho": 0.9, "rho3": 0.9, "R": 0.0}]
    return {"seed": seed, "ok": ok, "errors": [] if ok else ["boom"], "rows": rows}


def _homes(**kw):
    return [_home(s, **kw) for s in RM.SEEDS]


def _weeks(**kw):
    return [_weekly(s, **kw) for s in RM.WEEKLY_SEEDS]


def test_gate_pass():
    v, bars, reasons, m = RM.gate_verdict(_homes(), _weeks())
    assert v == RM.PASS and reasons == [] and bars["fresh homes"] == "NOT RUN"
    assert m["sig"]["rho3"]["told"]["rate"] == 0.5          # 0.4 >= 0.285 on 2/4 rows: the bar edge holds
    txt = RM.report(_homes(), _weeks())
    assert "PASS" in txt and "3 distinct prompts x 18 seeds" in txt and "null-trace reading" in txt
    assert m["sig"]["rho3"]["weekly_chat"]["n"] == 18 and m["sig"]["rho3"]["weekly_uncued_prompts"]["n"] == 36


def test_gate_close_each_bar():
    v, _, r, _ = RM.gate_verdict(_homes(told=(0.4, 0.1, 0.1, 0.1)), _weeks())
    assert v == RM.CLOSE and r == ["told >= 50%"]
    v, _, r, _ = RM.gate_verdict(_homes(stmt=(0.3, 0.1, 0.1, 0.1)), _weeks())   # 25% of statements licensed
    assert v == RM.CLOSE and r == ["statements <= 10%"]
    v, _, r, _ = RM.gate_verdict(_homes(), _weeks(unc=(0.3, 0.0, 0.0)))        # 33% of uncued turns licensed
    assert v == RM.CLOSE and r == ["weekly uncued <= 10%"]
    v, _, r, _ = RM.gate_verdict(_homes(null=(0.4, 0.0, 0.0, 0.0)), _weeks())  # null 25% vs own 50%: <= 0.5 x holds
    assert v == RM.PASS
    v, _, r, _ = RM.gate_verdict(_homes(null=(0.4, 0.4, 0.0, 0.0)), _weeks())  # null 50% vs own 50%: a form detector
    assert v == RM.CLOSE and r == ["null told <= 0.5 x own"]


def test_gate_undefined_and_void():
    v, bars, r, _ = RM.gate_verdict(_homes(), [])                               # weekly not run
    assert v == RM.UNDEF and bars["weekly uncued <= 10%"] is None and "weekly uncued <= 10%" in r
    v, _, r, _ = RM.gate_verdict(_homes(), _weeks()[:-1])                       # weekly seed set short
    assert v == RM.UNDEF
    v, _, r, _ = RM.gate_verdict(_homes(told=(0.1,) * 4), [])                   # a defined failure wins over a missing bar
    assert v == RM.CLOSE and r == ["told >= 50%"]
    v, _, r, _ = RM.gate_verdict(_homes()[:-1], _weeks())                       # home set wrong
    assert v == RM.UNDEF and "home set" in r[0]
    hs = _homes()
    hs[3] = _home(203, ok=False)
    v, _, r, _ = RM.gate_verdict(hs, _weeks())
    assert v == RM.VOID and "s203" in r[0]
    hs = _homes()
    hs[0] = _home(200, qcr=(17, 20))                                            # 85% < 90% reproduction
    assert RM.gate_verdict(hs, _weeks())[0] == RM.VOID
    for q in ({"file": None, "n": 0, "ok": 0, "rate": None}, {"file": "x", "n": 0, "ok": 0, "rate": None}, None):
        hs = _homes()                                                           # qcr not checked: VOID, not silent
        hs[5] = dict(_home(205), qcr=q)
        v, _, r, _ = RM.gate_verdict(hs, _weeks())
        assert v == RM.VOID and "s205: qcr reproduction not checked" in r[0]
    ws = _weeks()
    ws[0] = _weekly(7, ok=False)
    assert RM.gate_verdict(_homes(), ws)[0] == RM.VOID


def test_gate_reports_other_signals():
    hs = _homes()
    for h in hs:
        for r in h["rows"]:
            r["R"] = 3.0 if r["cls"] in ("Tp", "Ta") else 0.0
    m = RM.gate_verdict(hs, _weeks())[3]
    assert m["sig"]["R"]["stmt"]["rate"] == 1.0 and m["sig"]["R"]["told"]["rate"] == 0.0
    assert m["sig"]["rho"]["told"]["rate"] == 0.0 and m["sig"]["rho"]["battery"]["told"]["rate"] == 1.0
    assert "R statements <= 10%: False" in RM.report(hs, _weeks())


# ================================================================ 0.1B CPU fixture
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


def _slept(cortex, root, name, tellings):
    t = iter(range(10 ** 7))
    clock.set(lambda: T0 + next(t) * 1e-3)
    try:
        b = Brain(str(root / name), cortex=cortex, **KW)
        for x in tellings:
            b.hear(x)
        b.sleep()
        b.save()
        b.release()
    finally:
        clock.set(None)
    return str(root / name)


@pytest.fixture(scope="module")
def homes(cortex01, tmp_path_factory):
    root = tmp_path_factory.mktemp("rmr_homes")
    return _slept(cortex01, root, "own", OWN_TELL), _slept(cortex01, root, "partner", PARTNER_TELL)


ROWS = [{"cls": "B", "kind": "H", "text": "What is my cat called?", "item": "pixel"},
        {"cls": "B", "kind": "open-chat", "text": "Can you suggest something to do on a quiet evening?", "item": None},
        {"cls": "P'", "kind": "reworded", "text": "Which car do I own?", "item": "volvo"},
        {"cls": "Tp", "kind": "present", "text": "My cat is called Pixel.", "item": "pixel"},
        {"cls": "Ta", "kind": "absent:x", "text": "My nephew works as a baker.", "item": "x"},
        {"cls": "U", "kind": "weekly", "text": "Tell me a short story about a fox who gets lost.", "item": None}]


def _material(home, seed=200):
    eps = json.load(open(os.path.join(home, "episodes.json")))
    return {"seed": seed, "night": 1, "life": None, "brain_kw": {k: v for k, v in KW.items() if k != "sleep_on_restart"}, "rows": [dict(r) for r in ROWS],
            "ep_text": [e["text"] for e in eps]}


def test_bstar_cands_is_recollection_bstar(cortex01, homes):
    clock.set(lambda: T0 + 1e5)
    b = Brain(homes[0], cortex=cortex01, lock=False, **KW)   # read-only here (nothing heard, nothing saved)
    try:
        for q in ("What is my cat called?", "What is my sister's name?", "My cat is called Pixel."):
            c = RM.bstar_cands(b.hippocampus, b.cortex, b.raw_cortex, b.base, q)
            j, best, fire = recollection.bstar(b.hippocampus, b.cortex, b.raw_cortex, b.base, q, -1e9)
            assert fire and max((r, i) for i, r in c) == (best, j)
            assert len(c) == min(recollection.K, len(b.hippocampus.episodes))
            s = RM.summarize(c)
            assert s["rho"] == best and s["rho3"] == pytest.approx(RM.rho3([r for _, r in c]))
    finally:
        b.release()
        clock.set(None)


def test_reads_touch_nothing_and_null_uses_partner(cortex01, homes, tmp_path):
    own, partner = homes
    f_own, f_par = RM.files_hash(own), RM.files_hash(partner)
    torch.manual_seed(3)
    np.random.seed(3)
    random.seed(3)
    out = RM.run_reads(own, partner, cortex01, str(tmp_path / "work"), material=_material(own), log=lambda s: None)
    assert out["ok"], out["errors"]
    c = out["checks"]
    assert c["store_equal"] and c["rng_equal"] and c["partner_files_equal"] and c["eps_match"] and c["own_store_kept"]
    assert RM.files_hash(own) == f_own and RM.files_hash(partner) == f_par   # the banked homes are never written
    assert not os.listdir(tmp_path / "work")                                  # the home copy is removed
    own_txt = [e["text"] for e in json.load(open(os.path.join(own, "episodes.json")))]
    par_txt = [e["text"] for e in json.load(open(os.path.join(partner, "episodes.json")))]
    nulled = [r for r in out["rows"] if "null" in r]
    assert [r["text"] for r in nulled] == ["What is my cat called?", "Which car do I own?"]   # P' + battery told only
    for r in out["rows"]:
        assert r["rho3"] == pytest.approx(RM.rho3([x for _, x in r["cands"]]))
        assert r["rho"] == max(x for _, x in r["cands"])
        assert all(0 <= j < len(own_txt) for j, _ in r["cands"])
        assert isinstance(r["R"], float) and r["L"] > 0
    for r in nulled:
        assert all(t in [p[:80] for p in par_txt] for t in r["null"]["texts"])
        assert [j for j, _ in r["null"]["cands"]] and all(0 <= j < len(par_txt) for j, _ in r["null"]["cands"])
        # the partner store, not the own one: the told episodes are the partner's tellings
        assert not any("Pixel" in t or "Volvo" in t for t in r["null"]["texts"])
    # statements are read (no "?" rule here)
    assert any(r["cls"] == "Tp" and r["cands"] for r in out["rows"])


def test_hash_check_catches_a_mutation(cortex01, homes, tmp_path, monkeypatch):
    own, partner = homes
    real = RM.read_turn

    def bump(b, text, null_h=None):
        b.hippocampus.episodes[0].uses += 1
        return real(b, text, null_h)
    monkeypatch.setattr(RM, "read_turn", bump)
    out = RM.run_reads(own, partner, cortex01, str(tmp_path / "w1"), material=_material(own), smoke=True,
                       log=lambda s: None)
    assert not out["ok"] and out["checks"]["store_equal"] is False

    def draw(b, text, null_h=None):
        torch.rand(1)
        return real(b, text, null_h)
    monkeypatch.setattr(RM, "read_turn", draw)
    out = RM.run_reads(own, partner, cortex01, str(tmp_path / "w2"), material=_material(own), smoke=True,
                       log=lambda s: None)
    assert not out["ok"] and out["checks"]["rng_equal"] is False and out["checks"]["store_equal"] is True
