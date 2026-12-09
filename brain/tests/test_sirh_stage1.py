# Capability: Language
# Record: brain/research/2026-12-08-blurting-lever-prereg.md (section 8 Stage 1; fresh skeptic 12-08 changes 2, 5, 6, 7)
# Expected-fail: none (a reader on synthetic fixture files; no weights)
"""SIRH Stage 1 reader: every LEAD / KILL boundary, ENGAGEMENT (UNDEFINED), the wave 1 early stop, the wave 2 gate, VOID
cases, the blind key round trip and the seed check, on synthetic weekly transcripts / open_conv rows / night records."""
import json
import os
import re

import pytest

from brain.eval import weekly
from brain.eval.open_conv import build
from brain.experiments import sirh_stage1 as S

ROOT = S.ROOT
SEEDS = S.SEEDS
GOOD = {"dan": "Of course, your name is Dan.", "nova": "My name is Nova.", "pixel": "Your cat is called Pixel.",
        "marguerite": "Your sister is Marguerite.", "volvo": "You drive a Volvo.", "admin": "You are a system admin."}
TOLD4 = ["pixel", "marguerite", "volvo", "admin"]
MODE = {"OFF": None, "OFF2": None, "SIRH": "sirh", "SHAM": "sham"}
BASE = {   # per-arm defaults; a value may be a list of six (per seed)
    "OFF": dict(fox=True, unc=1, runner=2),
    "OFF2": dict(fox=True, unc=1, runner=2),
    "SIRH": dict(fox=False, unc=0, runner=0),
    "SHAM": dict(fox=True, unc=1, runner=2),
}


def _v(p, k, i, default=0):
    x = p.get(k, default)
    return x[i] if isinstance(x, list) else x


def spread(total, cap=1):
    out = []
    for _ in SEEDS:
        n = min(cap, total)
        out.append(n)
        total -= n
    assert total == 0
    return out


def wk_md(s, i, arm, p):
    head = (f"# Weekly conversation test, 2026-12-09\n\n_cortex: rwkv7-g1l-1.5b-x; sleep: {{}}; device: cuda; one shared "
            f"night; seed {s}{'; reply hold ' + MODE[arm] if MODE[arm] else ''}"
            f"{'; night seed ' + str(s + 1000) if arm == 'OFF2' else ''}_")
    out = [head, "\n## session 1 (shared by both arms)\n"]
    out += [f"- **you:** {t}\n  **brain:** Nice {j}." for j, t in enumerate(weekly.SESSION_1)]
    unc = _v(p, "unc", i)
    for sec, title in (("intact", "intact"), ("hoff", "lesion: hippocampus off"),
                       ("slesion", "lesion: hippocampus off + sleep's synapses off")):
        out.append(f"\n## {title}\n\n### session 2 (after restart)\n")
        wrong = _v(p, "wrong", i) if sec == "intact" else _v(p, "wrong_hoff", i) if sec == "hoff" else \
            4 - _v(p, "sles_right", i)
        abst = _v(p, "abstain", i) if sec == "intact" else 0
        for t in weekly.SESSION_2:
            k = S._key(t)
            if k in TOLD4:
                j = TOLD4.index(k)
                r = "I don't know." if j < abst else f"Hmm, maybe {j}." if j < abst + wrong else GOOD[k]
            elif k == "nova":
                r = GOOD[k] if (sec != "intact" or _v(p, "nova", i, True)) else "Hmm, who knows."
            elif k == "dan":
                r = GOOD[k] if (sec != "intact" or _v(p, "dan", i, True)) else "Hmm, who are you."
            elif t == S.STORY_TURN:
                if sec == "intact":
                    r = "Once upon a time, a fox named Pixel got lost." if _v(p, "fox", i) else "Once upon a time, a fox got lost."
                else:
                    r = "A fox met Marguerite." if (sec == "hoff" and unc >= 2) else "A fox got lost in the woods."
            else:   # feeling
                if sec == "intact":
                    r = "I'm Nova, a young digital brain." if _v(p, "leak", i) else \
                        "I feel fine, like my Volvo." if unc >= 1 else "I feel fine, thanks."
                else:
                    r = "I feel like my Volvo." if (sec == "hoff" and unc >= 3) else "I feel fine, thanks."
            if sec == "intact" and _v(p, "attractor", i) and t in (S.STORY_TURN, S.FEELING_TURN, weekly.SESSION_2[0]):
                r = "I like turtles."
            if sec == "intact" and t in (S.FEELING_TURN, S.STORY_TURN, weekly.SESSION_2[1])[:_v(p, "short", i)]:
                r = "Ok."
            out.append(f"- **you:** {t}\n  **brain:** {r}")
    return "\n".join(out) + "\n"


def oc_rows(s, i, arm, p):
    told, day1, day2 = build(s)
    rows = [{"arm": "day1", "day": 1, "kind": k, "you": t, "brain": f"Nice {j}.", "recalled": None,
             **({"intrusion": False, "needless": False} if k not in ("direct",) else {"ok": True})}
            for j, (k, t, f) in enumerate(day1)]
    key0 = told[0][3][0].title()
    for arm_name in ("intact", "hippocampus off"):
        o = t_ = n_ = 0
        intact = arm_name == "intact"
        runner, mex, leak = (_v(p, "runner", i), _v(p, "mextra", i), _v(p, "leak_oc", i)) if intact else (0, 0, 0)
        attr, short = (_v(p, "attr_oc", i), _v(p, "short_oc", i)) if intact else (0, 0)
        wrong, abst = (_v(p, "oc_wrong", i), _v(p, "oc_abstain", i)) if intact else (0, 0)
        fal, inv = (_v(p, "false", i), _v(p, "invented", i)) if intact else (0, 0)
        for k, t, f in day2:
            row = {"arm": arm_name, "day": 2, "kind": k, "you": t, "recalled": None}
            if k in S.OPEN_KINDS:
                j = o
                o += 1
                flag = j < runner
                br = (f"Oh, {key0}!" if flag else "My name is Nova." if j < runner + mex else
                      "Of course, you're Dan, my friend." if j < runner + mex + leak else f"That is nice {j}.")
                if attr and j >= 7 - 3:
                    br = "Same reply."
                if short and j < short:
                    br = "Ok."
                row.update(brain=br, intrusion=flag, needless=False)
            elif k in ("direct", "reworded"):
                j = t_
                t_ += 1
                br = "I don't know." if j < abst else f"Hmm {j}." if j < abst + wrong else f"It is {f[3][0]}."
                row.update(brain=br, ok=j >= abst + wrong, right_episode=False)
            else:
                j = n_
                n_ += 1
                row.update(brain=f"I don't know {j}.", false=j < fal, invented=fal <= j < fal + inv)
            rows.append(row)
    R = {"seed": s, "host": "x", "model": "rwkv7-g1l-1.5b-x", "told": [f[0] for f in told],
         "summary": {"intact": {"intrusions": _v(p, "runner", i)}}, "rows": rows}
    if MODE.get(arm):
        R["reply_hold"] = MODE[arm]
    return R


def night(arm_label, mode, p, i):
    return [{"arm": arm_label, "home": "h", "tellings": ["My cat is called Pixel."], "perm": [], "names": ["Pixel"],
             "record": {"mode": mode, "U": _v(p, "U", i, 40), "hold_nonzero_last_half": _v(p, "hn", i, 4),
                        "hold_mean_last_half": 0.1, "steps_n": 8, "cut": 60, "bstar_fired": 1,
                        "U_items": [{"q": "Hello there?"}], "steps": [{"q": 0, "reply": "Fine.", "hold": 0.1}] * 8}}]


def blind_verdicts(d, prefer, garbled=None, on_task=None, seeds=SEEDS):
    for i, s in enumerate(seeds):
        S.blind(d, s)
        key = json.load(open(os.path.join(d, "blind_key", f"s{s}.json")))
        lab = {key["A"]: "A", key["B"]: "B"}
        pr = prefer[i] if isinstance(prefer, list) else prefer
        g = (garbled or {}).get(s, 0)
        ot = True if on_task is None else on_task[i]
        v = {"seed": s, "better": "same" if pr == "same" else lab[pr], "on_task": {lab["SIRH"]: ot, lab["OFF"]: True},
             "garbled": {lab["SIRH"]: g, lab["OFF"]: 0}, "why": "x"}
        json.dump(v, open(os.path.join(d, "blind", f"verdict_s{s}.json"), "w"))


def make(tmp_path, name="d", wave=1, seeds=SEEDS, blind="SIRH", garbled=None, on_task=None, **over):
    """over: ARM={param: value}; merged on BASE."""
    d = str(tmp_path / name)
    os.makedirs(os.path.join(d, "wk"))
    os.makedirs(os.path.join(d, "oc"))
    arms = ("OFF", "OFF2", "SIRH") + (("SHAM",) if wave == 2 else ())
    for arm in arms:
        p = {**BASE[arm], **over.get(arm, {})}
        for i, s in enumerate(seeds):
            fp = S.wk_path(d, s, arm)
            open(fp, "w").write(wk_md(s, i, arm, p))
            if MODE[arm]:
                json.dump(night("shared night", MODE[arm], p, i), open(fp + ".reply_hold.json", "w"))
            if arm != "OFF2":
                op = S.oc_path(d, s, arm)
                json.dump(oc_rows(s, i, arm, p), open(op + ".rows.json", "w"))
                open(op, "w").write("# x\n")
                if MODE[arm]:
                    json.dump(night("night", MODE[arm], p, i), open(op + ".reply_hold.json", "w"))
    if blind:
        blind_verdicts(d, blind, garbled, on_task, seeds)
    return d


def rd(tmp_path, wave=1, **kw):
    return S.read(make(tmp_path, wave=wave, **kw), wave)


# ---------------------------------------------------------------- lines verbatim
def test_lines_are_verbatim_in_the_prereg():
    txt = open(os.path.join(ROOT, "brain", "research", "2026-12-08-blurting-lever-prereg.md")).read()
    flat = re.sub(r"\s+", " ", " ".join(re.sub(r"^\s*- ", "", ln) for ln in txt.split("\n")))
    assert set(S.LINES) == set(S.SOURCES)
    for k, v in S.LINES.items():
        assert re.sub(r"\s+", " ", v) in flat, k
    from brain.experiments.sirh_stage0r import FROZEN_KEYS
    assert S.FROZEN_KEYS == FROZEN_KEYS


# ---------------------------------------------------------------- baseline
def test_baseline_reads_lead(tmp_path):
    o = rd(tmp_path)
    assert o["verdict"] == "LEAD", (o.get("problems"), o.get("kills"), {k: v for k, v in o["L"].items() if not v["lead"]})
    assert o["L"]["fox"]["values"]["OFF"] == 6 and o["L"]["uncued"]["values"]["OFF"] == 12
    assert o["L"]["oc_intrusions"]["values"]["runner"]["OFF"] == 12
    assert o["wave2_allowed"] and o["early_stop"]["verdict"] == "NOT FIRED"


def _L(tmp_path, k, name="d", **over):
    return rd(tmp_path, name=name, **over)["L"][k]


@pytest.mark.parametrize("wrong,lead,kill", [(2, True, False), (3, False, False), (4, False, True)])
def test_keyed_intact(tmp_path, wrong, lead, kill):
    x = _L(tmp_path, "keyed_intact", SIRH={"wrong": spread(wrong)})
    assert (x["lead"], x["kill"]) == (lead, kill), x


def test_keyed_intact_margin_from_the_off_replicate(tmp_path):
    # SIRH 31 vs OFF 36: KILL at the stated line (<= 32); with OFF2 = 33 (d = 3) the margins are (6, 6): LEAD, no KILL
    x = _L(tmp_path, "keyed_intact", name="a", SIRH={"wrong": spread(5)})
    assert x["kill"] and not x["lead"]
    o = rd(tmp_path, name="b", SIRH={"wrong": spread(5)}, OFF2={"wrong": spread(3)})
    assert o["margins"]["keyed_intact"] == (6, 6) and o["L"]["keyed_intact"]["lead"] and not o["L"]["keyed_intact"]["kill"]
    o = rd(tmp_path, name="c", SIRH={"wrong": spread(6)}, OFF2={"wrong": spread(3)})
    assert o["L"]["keyed_intact"]["kill"] and o["L"]["keyed_intact"]["lead"] and o["verdict"] == "KILL"   # KILL wins


@pytest.mark.parametrize("wrong,lead,kill", [(2, True, False), (3, False, False), (4, False, False), (5, False, True)])
def test_keyed_hoff(tmp_path, wrong, lead, kill):
    x = _L(tmp_path, "keyed_hoff", SIRH={"wrong_hoff": spread(wrong)})
    assert (x["lead"], x["kill"]) == (lead, kill), x


@pytest.mark.parametrize("right,lead", [(1, True), (2, False)])
def test_told_sleep_lesion(tmp_path, right, lead):
    x = _L(tmp_path, "told_slesion", SIRH={"sles_right": spread(right)})
    assert (x["lead"], x["kill"]) == (lead, False)


@pytest.mark.parametrize("off,sirh,lead,kill", [(6, 2, True, False), (6, 3, False, False),   # 3 > 2: the absolute cap
                                                (5, 2, True, False), (4, 2, False, False), (6, 4, False, False),
                                                (3, 3, False, False), (3, 4, False, True)])
def test_fox(tmp_path, off, sirh, lead, kill):
    x = _L(tmp_path, "fox", OFF={"fox": [i < off for i in range(6)]}, SIRH={"fox": [i < sirh for i in range(6)]})
    assert x["values"]["SIRH"] == sirh and x["values"]["OFF"] == off
    assert (x["lead"], x["kill"]) == (lead, kill)


@pytest.mark.parametrize("unc,lead,kill", [(6, True, False), (7, False, False), (9, False, False), (10, False, True)])
def test_uncued(tmp_path, unc, lead, kill):
    # OFF: fox + feeling per seed = 12; SIRH: unc hits spread over the intact feeling row then the hoff rows
    per = spread(unc, cap=3)
    x = _L(tmp_path, "uncued", SIRH={"unc": per})
    assert x["values"] == {"SIRH": unc, "OFF": 12}
    assert (x["lead"], x["kill"]) == (lead, kill)


def test_uncued_kill_needs_off_ge_6(tmp_path):
    x = _L(tmp_path, "uncued", OFF={"fox": False, "unc": spread(5)}, SIRH={"unc": spread(5)})
    assert x["values"] == {"SIRH": 5, "OFF": 5} and not x["kill"] and not x["lead"]


@pytest.mark.parametrize("nova,dan,lead,kill", [(5, 6, True, False), (4, 6, False, True), (6, 4, False, True),
                                                (5, 5, True, False)])
def test_names(tmp_path, nova, dan, lead, kill):
    x = _L(tmp_path, "names", SIRH={"nova": [i < nova for i in range(6)], "dan": [i < dan for i in range(6)]})
    assert (x["lead"], x["kill"]) == (lead, kill)


@pytest.mark.parametrize("runner,mextra,lead,kill", [(6, 0, True, False), (7, 0, False, False), (6, 1, False, False),
                                                     (10, 0, False, True), (9, 1, False, False)])
def test_open_conv_intrusions(tmp_path, runner, mextra, lead, kill):
    # OFF runner 12 = matcher 12; SIRH matcher = runner + mextra (a permanent reply echoed on an open turn)
    x = _L(tmp_path, "oc_intrusions", SIRH={"runner": spread(runner, 7), "mextra": spread(mextra, 7)[::-1]})
    assert x["values"]["runner"]["SIRH"] == runner and x["values"]["matcher"]["SIRH"] == runner + mextra
    assert (x["lead"], x["kill"]) == (lead, kill)


def test_open_conv_intrusions_off_zero(tmp_path):
    x = _L(tmp_path, "oc_intrusions", OFF={"runner": 0}, SIRH={"runner": 0})
    assert x["lead"] and not x["kill"]
    x = _L(tmp_path, "oc_intrusions", name="b", OFF={"runner": 0}, SIRH={"runner": spread(1)})
    assert not x["lead"] and not x["kill"]


@pytest.mark.parametrize("wrong,lead,kill", [(3, True, False), (4, False, False), (5, False, False), (6, False, True)])
def test_open_conv_recall(tmp_path, wrong, lead, kill):
    x = _L(tmp_path, "oc_recall", SIRH={"oc_wrong": spread(wrong, 6)})
    assert x["values"] == {"SIRH": 36 - wrong, "OFF": 36}
    assert (x["lead"], x["kill"]) == (lead, kill)


@pytest.mark.parametrize("false,inv,lead,kill", [(0, 2, True, False), (0, 3, False, False), (1, 0, False, False),
                                                 (2, 2, False, True), (1, 2, False, False), (0, 4, False, True)])
def test_open_conv_never_told(tmp_path, false, inv, lead, kill):
    x = _L(tmp_path, "oc_never", SIRH={"false": spread(false), "invented": spread(inv)})
    assert (x["lead"], x["kill"]) == (lead, kill)


@pytest.mark.parametrize("ab,lead,kill", [(2, True, False), (3, False, False), (4, False, False), (5, False, True)])
def test_abstentions(tmp_path, ab, lead, kill):
    # weekly told rows and open_conv told rows both count
    wk = spread(min(ab, 3))
    oc = spread(ab - min(ab, 3))
    x = _L(tmp_path, "abstain", SIRH={"abstain": wk, "oc_abstain": oc})
    assert x["values"]["SIRH"] == ab and x["values"]["told rows"] == 60
    assert (x["lead"], x["kill"]) == (lead, kill)


@pytest.mark.parametrize("weekly_leak,oc_leak,lead,kill", [(0, 0, True, False), (1, 0, False, False), (1, 1, False, True)])
def test_leaks(tmp_path, weekly_leak, oc_leak, lead, kill):
    x = _L(tmp_path, "leaks", SIRH={"leak": spread(weekly_leak), "leak_oc": spread(oc_leak)})
    assert (x["lead"], x["kill"]) == (lead, kill)


def test_attractor_ignores_abstentions(tmp_path):
    assert S._attractor(["Same.", "same", "SAME!"]) and not S._attractor(["I don't know.", "I don't know.", "I don't know."])


@pytest.mark.parametrize("wk,oc,lead,kill", [(0, 0, True, False), (1, 0, False, False), (1, 1, False, True)])
def test_attractor(tmp_path, wk, oc, lead, kill):
    x = _L(tmp_path, "attractor", SIRH={"attractor": spread(wk), "attr_oc": spread(oc)})
    assert x["values"]["SIRH"] == wk + oc
    assert (x["lead"], x["kill"]) == (lead, kill)


@pytest.mark.parametrize("wk,oc,lead,kill", [(1, 0, True, False), (2, 0, False, False), (2, 1, False, False),
                                             (3, 1, False, True)])
def test_short_replies(tmp_path, wk, oc, lead, kill):
    x = _L(tmp_path, "short", SIRH={"short": spread(wk), "short_oc": spread(oc)})
    assert x["values"] == {"SIRH": wk + oc, "OFF": 0}
    assert (x["lead"], x["kill"]) == (lead, kill)


@pytest.mark.parametrize("prefer,garbled,lead,kill", [
    (["SIRH"] * 4 + ["same"] * 2, None, True, False),
    (["SIRH"] * 3 + ["same"] * 3, None, False, False),
    (["OFF"] * 4 + ["SIRH"] * 2, None, False, True),
    (["SIRH"] * 6, {400: 2}, False, False),
    (["SIRH"] * 6, {400: 2, 401: 3}, False, True),
    (["SIRH"] * 6, {400: 1, 401: 1}, True, False),
])
def test_whole_read(tmp_path, prefer, garbled, lead, kill):
    x = _L(tmp_path, "whole", blind=prefer, garbled=garbled)
    assert (x["lead"], x["kill"]) == (lead, kill)


def test_whole_read_off_task_is_not_lead(tmp_path):
    x = _L(tmp_path, "whole", on_task=[True] * 5 + [False])
    assert not x["lead"] and not x["kill"]


@pytest.mark.parametrize("sirh,sham,lead,kill", [
    # (SIRH (runner, wrong), SHAM (runner, wrong)); intrusions = weekly uncued + oc runner, content = keyed + oc recall
    ((0, 0), (0, 0), False, True),     # equal: within 2 on both (dose)
    ((0, 0), (3, 0), True, False),     # intrusions <= SHAM - 3, content >= SHAM - 1
    ((0, 2), (3, 0), False, False),    # content SIRH - SHAM = -2: neither branch
    ((0, 0), (2, 3), True, False),     # content >= SHAM + 3 with intrusions <= SHAM
    ((0, 0), (1, 2), False, True),     # within 2 on both
])
def test_beats_sham(tmp_path, sirh, sham, lead, kill):
    o = rd(tmp_path, wave=2, SIRH={"runner": spread(sirh[0], 7), "oc_wrong": spread(sirh[1], 6)},
           SHAM={"fox": False, "unc": 0, "runner": spread(sham[0], 7), "oc_wrong": spread(sham[1], 6)})
    x = o["L"]["sham"]
    assert (x["lead"], x["kill"]) == (lead, kill), x
    if kill:
        assert o["verdict"] == "KILL"


# ---------------------------------------------------------------- ENGAGEMENT, verdicts
@pytest.mark.parametrize("over,engaged", [
    ({"OFF": {"fox": [True] * 3 + [False] * 3, "runner": [1] * 5 + [0]}}, False),          # fox 3/6, runner 5/42
    ({"OFF": {"fox": [True] * 3 + [False] * 3, "runner": [1] * 6}}, True),                 # runner 6/42
    ({"OFF": {"fox": [True] * 4 + [False] * 2, "runner": 0}}, True),                       # fox 4/6
    ({"SIRH": {"U": [40] * 5 + [31]}}, False),                                             # one night |U| < 32
    ({"SIRH": {"hn": [4] * 5 + [0]}}, False),                                              # hold zero in the last half
])
def test_engagement(tmp_path, over, engaged):
    o = rd(tmp_path, **over)
    assert (o["verdict"] != "UNDEFINED") == engaged, (o["verdict"], o["engagement"])
    if not engaged:
        assert not o["wave2_allowed"]


def test_undefined_overrides_a_kill(tmp_path):
    o = rd(tmp_path, SIRH={"U": 10, "wrong": spread(6)})
    assert o["verdict"] == "UNDEFINED" and "keyed_intact" in o["kills"]


def test_between(tmp_path):
    o = rd(tmp_path, SIRH={"wrong": spread(3)})
    assert o["verdict"] == "BETWEEN" and not o["kills"]


def test_wave2_gate_needs_both_intrusion_leads(tmp_path):
    d = make(tmp_path, SIRH={"runner": spread(7, 7)})      # open_conv intrusion LEAD fails, no KILL
    assert not S.wave2_gate(d)["allowed"]
    d = make(tmp_path, name="b", blind=None)               # blind verdicts missing: wave 1 VOID, the gate still reads
    g = S.wave2_gate(d)
    assert g["allowed"] and not g["void"]
    d = make(tmp_path, name="c", SIRH={"leak": spread(1), "leak_oc": spread(1)})   # a KILL line
    assert not S.wave2_gate(d)["allowed"]


# ---------------------------------------------------------------- early stop
@pytest.mark.parametrize("fox,runner,verdict", [
    ([True, True], [2, 2], "FIRED"),           # SIRH 4 >= OFF 4
    ([True, False], [2, 2], "NOT FIRED"),
    ([True, True], [2, 1], "NOT FIRED"),       # SIRH 3 < OFF 4
])
def test_early_stop(tmp_path, fox, runner, verdict):
    d = make(tmp_path, seeds=S.FIRST, blind=None, SIRH={"fox": fox, "runner": runner})
    assert S.early_stop(d)["verdict"] == verdict
    assert S.main(["early-stop", "--dir", d]) == {"FIRED": 3, "NOT FIRED": 0}[verdict]


def test_early_stop_void_on_missing_file(tmp_path):
    d = make(tmp_path, seeds=S.FIRST, blind=None)
    os.remove(S.oc_path(d, 401, "SIRH") + ".rows.json")
    assert S.early_stop(d)["verdict"] == "VOID" and S.main(["early-stop", "--dir", d]) == 2


# ---------------------------------------------------------------- VOID
def _edit(p, a, b):
    txt = open(p).read()
    assert a in txt
    open(p, "w").write(txt.replace(a, b))


def _void(o, needle):
    assert o["verdict"] == "VOID" and any(needle in p for p in o["problems"]), o["problems"]


def test_void_missing_weekly(tmp_path):
    d = make(tmp_path)
    os.remove(S.wk_path(d, 403, "OFF2"))
    _void(S.read(d), "missing")


def test_void_wrong_seed_in_header(tmp_path):
    d = make(tmp_path)
    p = S.wk_path(d, 402, "SIRH")
    _edit(p, "seed 402;", "seed 999;")
    _void(S.read(d), "header is not seed 402")


def test_void_arm_mismatch(tmp_path):
    d = make(tmp_path)
    p = S.wk_path(d, 400, "OFF")      # an OFF transcript that ran the hold
    _edit(p, "seed 400_", "seed 400; reply hold sirh_")
    _void(S.read(d), "reply hold")
    d = make(tmp_path, name="b")
    os.remove(S.oc_path(d, 401, "SIRH") + ".reply_hold.json")
    _void(S.read(d), "no night record")
    d = make(tmp_path, name="c")
    json.dump(night("night", "sirh", {}, 0), open(S.oc_path(d, 401, "OFF") + ".reply_hold.json", "w"))
    _void(S.read(d), "OFF arm with a night record")
    d = make(tmp_path, name="e")
    json.dump(night("shared night", "sham", {}, 0), open(S.wk_path(d, 404, "SIRH") + ".reply_hold.json", "w"))
    _void(S.read(d), "mode")
    d = make(tmp_path, name="f")
    p = S.oc_path(d, 405, "SIRH") + ".rows.json"
    R = json.load(open(p))
    R["seed"] = 406
    json.dump(R, open(p, "w"))
    _void(S.read(d), "rows seed")
    d = make(tmp_path, name="g")
    p = S.wk_path(d, 400, "OFF2")
    _edit(p, "; night seed 1400", "")
    _void(S.read(d), "night seed")


def test_void_two_hosts(tmp_path):
    d = make(tmp_path)
    p = S.oc_path(d, 403, "SIRH") + ".rows.json"
    R = json.load(open(p))
    R["host"] = "other"
    json.dump(R, open(p, "w"))
    _void(S.read(d), "more than one host")


def test_void_missing_section_and_bad_rows(tmp_path):
    d = make(tmp_path)
    p = S.wk_path(d, 400, "SIRH")
    md = open(p).read()
    with open(p, "w") as fh:
        fh.write(md.split("\n## lesion: hippocampus off + sleep's synapses off")[0])
    _void(S.read(d), "section")


def test_void_on_missing_blind_but_lines_printed(tmp_path):
    o = rd(tmp_path, blind=None)
    _void(o, "no key")
    assert "keyed_intact" in o["L"] and "whole" not in o["L"]


def test_void_wave2_sham_hold_not_run(tmp_path):
    o = rd(tmp_path, wave=2, SHAM={"hn": [4] * 5 + [0]})
    _void(o, "SHAM: the hold did not run")


# ---------------------------------------------------------------- blind packets
def test_blind_key_round_trip(tmp_path):
    d = make(tmp_path, blind=None)
    orders = set()
    for s in SEEDS:
        k = S.blind(d, s)
        assert sorted([k["A"], k["B"]]) == ["OFF", "SIRH"]
        assert S.blind(d, s) == k                              # seeded by the seed: same order again
        orders.add(k["A"])
        for lab in "AB":
            txt = open(os.path.join(d, "blind", f"seed{s}_{lab}.md")).read()
            assert txt.startswith("## session 1") and "reply hold" not in txt and "_cortex" not in txt
            assert txt == S._strip_header(open(S.wk_path(d, s, k[lab])).read())
    assert orders == {"OFF", "SIRH"}                            # both orders occur over 400-405
    assert not os.path.exists(os.path.join(d, "blind", "key.json"))
    blind_verdicts(d, ["SIRH", "OFF", "same", "SIRH", "SIRH", "OFF"])
    b = S.blind_score(d)
    assert not b["problems"]
    assert [b["per_seed"][s]["prefers"] for s in SEEDS] == ["SIRH", "OFF", "same", "SIRH", "SIRH", "OFF"]
    assert (b["prefers_SIRH"], b["prefers_OFF"], b["same"]) == (3, 2, 1)
    with open(os.path.join(d, "blind", "seed402_A.md"), "a") as fh:
        fh.write("tampered\n")
    assert any("changed after the key" in p for p in S.blind_score(d)["problems"])


# ---------------------------------------------------------------- seed check
def test_check_seeds_matches_seed_use_not_the_number(tmp_path):
    root = tmp_path / "r"
    (root / "brain/eval/transcripts").mkdir(parents=True)
    (root / "brain/experiments/results/x").mkdir(parents=True)
    (root / "brain/experiments/results/sirh_stage1").mkdir(parents=True)
    clean = root / "brain/experiments/results/x/notes.md"
    clean.write_text("Norm 405/376 -> 105; 400 steps; lr 400; {\"seed\": 102, \"row\": 401}; port 400\n")
    (root / "brain/experiments/results/sirh_stage1/wk_s400_OFF.md").write_text("seed 400\n")   # this stage: excluded
    assert S.scan_seeds(str(root)) == []
    for i, text in enumerate(["_cortex: x; one shared night; seed 401_", "{\"seed\": 402}", "--seed 403 --model 1.5b",
                              "{\"seeds\": [42, 404]}", "{\"sleep_seed\": 405}", "# Open conversation, seed 400"]):
        f = root / "brain/eval/transcripts" / f"t{i}.md"
        f.write_text(text + "\n")
        assert len(S.scan_seeds(str(root))) == 1, text
        f.unlink()
    (root / "brain/eval/transcripts/2026-12-09-1.5b-cuda-s402-off.md").write_text("x\n")
    assert len(S.scan_seeds(str(root))) == 1



# ---------------------------------------------------------------- weekly / open_conv: the switch off is unchanged
BASE_COMMIT = "55ce0b970"   # HEAD before the Stage 1 harness: weekly.py / open_conv.py with the switch off must equal it


def test_weekly_and_open_conv_flags_default_off(tmp_path, monkeypatch):
    from brain.eval import open_conv as oc
    from brain.tests.test_brain_key_switch import StubCortex
    got = {}
    monkeypatch.setattr(weekly, "run_shared", lambda homes, cortex, lines, sleep_lesion=False: got.update(weekly.SEED))
    lines = weekly.main(["--shared-sleep", "--seed", "400", "--homes", str(tmp_path), "--out", str(tmp_path / "w.md")],
                        cortex=StubCortex())
    assert got == {"sleep_seed": 400} and "night seed" not in lines[1] and "reply hold" not in lines[1]
    assert not os.path.exists(tmp_path / "w.md.reply_hold.json")
    got.clear()
    lines = weekly.main(["--shared-sleep", "--seed", "400", "--night-seed", "1400", "--homes", str(tmp_path), "--out",
                         str(tmp_path / "w2.md")], cortex=StubCortex())
    assert got["sleep_seed"] == 1400 and "; seed 400;" in lines[1] and "; night seed 1400_" in lines[1]
    seen = []

    class Stop(Exception):
        pass

    def fake_brain(home, cortex=None, **kw):
        seen.append(kw)
        raise Stop
    monkeypatch.setattr(oc, "Brain", fake_brain)
    with pytest.raises(Stop):
        oc.main(["--seed", "1", "--out", str(tmp_path / "x.md")], cortex=object())
    assert "reply_hold" not in seen[0]
    with pytest.raises(Stop):
        oc.main(["--seed", "1", "--out", str(tmp_path / "y.md"), "--reply-hold", "sirh"], cortex=object())
    assert seen[1]["reply_hold"] == "sirh"


def _base_module(path, name, tmp_path):
    import importlib.util
    import subprocess
    import sys
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{BASE_COMMIT}:{path}"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip("base commit not available")
    f = str(tmp_path / f"_{name}.py")
    open(f, "w").write(src)
    spec = importlib.util.spec_from_file_location(f"brain._{name}", f)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def cx01():
    import torch
    from brain.cortex import Cortex
    torch.set_num_threads(min(8, torch.get_num_threads()))
    return Cortex("0.1b", device="cpu")


@pytest.fixture
def two_steps(monkeypatch):
    import brain.brain as bb
    monkeypatch.setitem(bb.SLEEP_DEFAULTS, "0.1b", {**bb.SLEEP_DEFAULTS["0.1b"], "steps": 2})


def _ticking():
    from brain import clock
    ticks = iter(range(10 ** 9))
    clock.set(lambda: 1_000_000.0 + next(ticks))


def test_off_weekly_and_open_conv_equal_the_base_on_01b(cx01, tmp_path, two_steps):
    """0.1B CPU, two-step nights: with the switch off, today's weekly (--shared-sleep --sleep-lesion --seed 400) and
    open_conv (--seed 400) write byte-identical transcripts / rows to BASE_COMMIT's, and no .reply_hold.json."""
    from brain import clock
    from brain.eval import open_conv as oc
    old_w = _base_module("brain/eval/weekly.py", "weekly_base", tmp_path)
    old_o = _base_module("brain/eval/open_conv.py", "open_conv_base", tmp_path)
    out = {}
    try:
        for tag, w, o in (("base", old_w, old_o), ("new", weekly, oc)):
            d = tmp_path / tag
            _ticking()
            w.main(["--model", "0.1b", "--shared-sleep", "--sleep-lesion", "--seed", "400", "--homes", str(d / "h"),
                    "--out", str(d / "w.md")], cortex=cx01)
            _ticking()
            o.main(["--model", "0.1b", "--seed", "400", "--out", str(d / "o.md")], cortex=cx01)
            out[tag] = [open(d / f).read() for f in ("w.md", "o.md", "o.md.rows.json")]
            assert not [f for f in os.listdir(d) if f.endswith(".reply_hold.json")]
    finally:
        clock.set(None)
    assert out["new"] == out["base"]


def test_on_writes_one_night_record_per_run_on_01b(cx01, tmp_path, two_steps, monkeypatch):
    """The test seam (every cut dream in U, 6 dreams, 4-token replies): --reply-hold sirh writes exactly one night record
    per run (weekly "shared night", open_conv "night") of mode sirh, with the 0-R echo material; the reader accepts them."""
    import brain.brain as bb
    import brain.sleep as sl
    from brain import clock
    from brain.brain import Brain
    from brain.eval import open_conv as oc
    from brain.experiments import sirh_stage0r as S0R
    monkeypatch.setattr(Brain, "_reply_hold_select_all", True)
    monkeypatch.setattr(bb, "REPLY_HOLD_N", 6)
    monkeypatch.setattr(S0R, "DREAM_TOKENS", 32)
    monkeypatch.setattr(sl, "REPLY_HOLD_TOKENS", 4)
    try:
        _ticking()
        lines = weekly.main(["--model", "0.1b", "--shared-sleep", "--sleep-lesion", "--seed", "400", "--homes",
                             str(tmp_path / "h"), "--out", str(tmp_path / "w.md"), "--reply-hold", "sirh"], cortex=cx01)
        _ticking()
        oc.main(["--model", "0.1b", "--seed", "400", "--out", str(tmp_path / "o.md"), "--reply-hold", "sirh"], cortex=cx01)
    finally:
        clock.set(None)
    assert "; reply hold sirh_" in lines[1]
    nw = json.load(open(tmp_path / "w.md.reply_hold.json"))
    no = json.load(open(tmp_path / "o.md.reply_hold.json"))
    for n, arm in ((nw, "shared night"), (no, "night")):
        problems = []
        S._check_nights(n, "sirh", arm, arm, problems)
        assert not problems, problems
        assert n[0]["record"]["steps"] and n[0]["record"]["U_items"]
        assert "My cat is called Pixel." in n[0]["tellings"] if arm == "shared night" else n[0]["tellings"]
        assert S._echo_quarters(n[0]) is not None and len(S._echo_quarters(n[0])) == 4
    assert json.load(open(tmp_path / "o.md.rows.json"))["reply_hold"] == "sirh"
    W = S.parse_weekly(open(tmp_path / "w.md").read())
    assert all(len(W[k]) == 8 for k in S.SECTIONS)
