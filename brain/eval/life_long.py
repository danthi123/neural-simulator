# Capability: Lifelong learning
# Record: _scratch_data/LIFE_SPEC.md (section 11, the runner); brain/research/2026-12-17-life-weekly-spec.md (LW arms, gate A4)
# Expected-fail: supersession (update), reworded recall and near-duplicate dup items at 1.5B (as life_weekly; spec section 6)
"""life-long (LL): live a written life (life/1 json) through the real Brain, a night after every session day, and score
its probes at the spec's checkpoints on frozen copies (the life_weekly arms) plus in-life probes from the lived replies.

    python -m brain.eval.life_long --life _scratch_data/lives/pilot1.json --seed 42 --model 1.5b --device cuda \
        --out brain/eval/transcripts/<date>-ll-pilot1-s42 [--max-days N] [--arms intact,hippocampus-off,consolidated-off,both-off]
    (on the GPU: queue it through tools/gpu_queue.sh under tools/memcap.sh, see _scratch_data/LIFE_SPEC.md)

What is reused unchanged: life.live_day (user turns in order, the brain replies live, save + close = the night),
life.SimClock/day_start (the calendar day is the sim day, so a skipped day is a real gap the decay sees), life_weekly.probe_arm
(copytree per arm, FREEZE_USE, fresh state per question, snapshot/restore, reseed per question), life_weekly.score_row and
summarize (strict_scorer.correct_answer through life.mark_item), life_weekly.gate_seed (A4).

Days and nights (LIFE_SPEC section 3): every session day is lived from 09:00 and ends in a night (close = sleep once if
pending). A skipped day has no session and so no night: the clock jumps the gap and the next session's open finds
nothing pending. Checkpoint probes are taken after the night of the checkpoint day (a checkpoint that is not a session day
is moved back to the last session day before it, and recorded). Arm names: intact, hippocampus-off, consolidated-off
(= life_weekly's "adapters-off", the slept adapters off, hippocampus on), both-off (the true null, standing).

Probes (LIFE_SPEC section 5): a probe with placement.in_life is one of Dan's turns; its lived reply is scored (a USE
event of the fact, and it feeds the use count). A probe with placement.checkpoints is asked on frozen copies at every
checkpoint that is on or after earliest_day, on or before latest_day, and in the placement list when it is a list.
`same_session` probes are transcript-only and never scored. A status probe (expect_any, no expect_keys) is scored
report-only (kind "status", never in LL-R).

Scores: LL-R = strict-correct R rows (direct, reworded, update, history, dup) over the R rows at a checkpoint; LL-E =
dup confusions + stale + never-false + open errors (life_weekly.summarize's E). Both per checkpoint and arm, so a learning
curve; the A4 gate (intact R >= both-off R + 3 and >= 3x) is read at the final checkpoint. Breakdowns (per arm and
checkpoint) by probe type, subtype, effective gap bucket (checkpoint day minus the last telling day), use count bucket,
detail level, gate-stress, difficulty, and the savings pairs (A at the final checkpoint minus its control B).

No host templating of replies, no retrieval: the brain sees only Dan's turns, live. The ledger and probes are for the
scorer. This file does not modify life.py or life_weekly.py.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import random
import shutil
import socket
import sys
import time
from types import SimpleNamespace

from brain import clock
from brain.brain import stack_off, stack_record
from brain.eval import life
from brain.eval import life_weekly as LW
from brain.eval.life_leak import permanent_replies

SCHEMA = "life/1"
ARM_ALIAS = {"consolidated-off": "adapters-off"}      # LW's name for the slept-adapters lesion
ARM_LIST = ("intact", "hippocampus-off", "consolidated-off", "both-off")
# --carry-state only (_scratch_cs/BARS.md): the intact trunk probed from the BIRTH state (the reply-level lesion of the carried state)
CARRY_ARMS = ("intact-birth",)
# --morning-gist only (_scratch_mg/BARS.md): the intact trunk probed with morning_gist False (birth state: the reply-level gist lesion)
GIST_ARMS = ("intact-nogist",)
# --remind-every-turn only (_scratch_rm/BARS.md): the intact trunk probed with remind_every_turn None (the reply-level reminding lesion)
REMIND_ARMS = ("intact-noremind",)
REMIND_MODES = ("natural", "oracle")
# --dream-nights only (brain/dream_nights.py, design brain/research/2026-12-26-dream-nights-v2-design.md)
# the two fixes: _scratch_dn/DEDUP_BARS.md; the mixed night: _scratch_dn/DR_BARS.md
DREAM_MODES = ("rebuild", "rebuild_dedup", "rebuild_contrast", "rebuild_mix", "rebuild_mix_mask")
E5_N = 12   # DN E5: the bank-deleted hippocampus-off sub-arm asks the first 12 UU turns (not a judged arm)
GAP_BUCKETS = (("1-3", 1, 3), ("4-6", 4, 6), ("7-20", 7, 20), ("21+", 21, 10 ** 6))
SHA_FILE = os.path.join(os.path.dirname(__file__), "life_written.sha256")
NIGHT_WARN_S = LW.NIGHT_WARN_S


# ---------------------------------------------------------------- loading and indexes (pure)
def load_life(path: str) -> dict:
    """The life dict. Refuses another schema; a test life must be frozen in brain/eval/life_written.sha256."""
    with open(path, "rb") as fh:
        raw = fh.read()
    L = json.loads(raw)
    if L.get("schema") != SCHEMA:
        raise ValueError(f"{path}: schema {L.get('schema')!r} != {SCHEMA!r}")
    L["_sha256"] = hashlib.sha256(raw).hexdigest()
    if L.get("split") == "test":
        frozen = {}
        if os.path.exists(SHA_FILE):
            for ln in open(SHA_FILE):
                parts = ln.split()
                if len(parts) >= 2:
                    frozen[parts[1].split("/")[-1]] = parts[0]
        if frozen.get(os.path.basename(path)) != L["_sha256"]:
            raise SystemExit(f"{path}: a test life must be frozen (sha256 in {SHA_FILE}); refusing")
    sd = [s["day"] for s in L["sessions"]]
    if sd != sorted(set(sd)):
        raise ValueError("session days must be strictly increasing")
    return L


def _turn_index(L: dict) -> dict:
    """turn id -> (day, position in the session, text)."""
    return {t["id"]: (s["day"], i, t["text"]) for s in L["sessions"] for i, t in enumerate(s["turns"])}


def _facts(L: dict) -> dict:
    return {f["id"]: f for f in L["ledger"]["facts"]}


def _tellings(fact: dict, tix: dict, upto_day: int) -> list:
    """The fact's tellings on or before `upto_day`: [(day, pos, text)], in order."""
    out = [tix[t["turn"]] for t in fact["told"] if t["turn"] in tix and tix[t["turn"]][0] <= upto_day]
    return sorted(out)


def _in_life(p: dict):
    return p["placement"].get("in_life")


def _status_probe(p: dict) -> bool:
    return not p.get("expect_keys") and bool(p.get("expect_any"))


def facts_of(p: dict) -> list:
    return list(p.get("facts") or ([p["fact"]] if p.get("fact") else []))


def schedule(L: dict, max_day: int | None = None) -> list:
    """[{"day", "turns": [{"kind", "text", "item", "tid"}]}] for life.live_day. kind: tell (the turn carries a fact; item =
    the first fact id), ask (an in-life probe; item = the probe id), small otherwise."""
    tell, ask = {}, {}
    for f in L["ledger"]["facts"]:
        for t in f["told"]:
            tell.setdefault(t["turn"], f["id"])
    for p in L["ledger"]["probes"]:
        il = _in_life(p)
        if il:
            ask[il["turn"]] = p["id"]
    days = []
    for s in L["sessions"]:
        if max_day is not None and s["day"] > max_day:
            break
        turns = []
        for t in s["turns"]:
            if t["id"] in ask:
                turns.append({"kind": "ask", "text": t["text"], "item": ask[t["id"]], "tid": t["id"]})
            elif t["id"] in tell:
                turns.append({"kind": "tell", "text": t["text"], "item": tell[t["id"]], "tid": t["id"]})
            else:
                turns.append({"kind": "small", "text": t["text"], "item": None, "tid": t["id"]})
        days.append({"day": s["day"], "turns": turns})
    return days


def ledger_for_sleep(L: dict) -> dict:
    """life.live_day's replay_share wants {id: {cls, telling, ...}}; one entry per (fact, telling turn)."""
    tix, out = _turn_index(L), {}
    sup = {f["supersedes"] for f in L["ledger"]["facts"] if f.get("supersedes")}
    for f in L["ledger"]["facts"]:
        cls = "U" if f.get("supersedes") else ("U-old" if f["id"] in sup else "F")
        for t in f["told"]:
            if t["turn"] in tix:
                out[f"{f['id']}@{t['turn']}"] = {"cls": cls, "told_days": [t["day"]], "keys": f["keys"],
                                                 "telling": tix[t["turn"]][2]}
    return out


def checkpoints(L: dict, max_day: int | None) -> tuple[list, list]:
    """-> (checkpoint days that are session days, notes). A non-session checkpoint moves back to the last session day."""
    sdays = [s["day"] for s in L["sessions"] if max_day is None or s["day"] <= max_day]
    notes, out = [], []
    for c in L["calendar"]["checkpoints"]:
        if max_day is not None and c > max_day:
            continue
        d = max((x for x in sdays if x <= c), default=None)
        if d is None:
            continue
        if d != c:
            notes.append(f"checkpoint {c} is not a session day: taken after day {d}")
        if d not in out:
            out.append(d)
    return sorted(out), notes


def use_count(L: dict, p: dict, upto_day: int) -> dict:
    """Tellings of the probe's fact on or before `upto_day` plus in-life asks of it before the probe (use buckets:
    high = told >= 3 or asked >= 2; low = told once, never asked; mid = the rest)."""
    fids = set(facts_of(p))
    tix = _turn_index(L)
    told = sum(len(_tellings(f, tix, upto_day)) for f in L["ledger"]["facts"] if f["id"] in fids)
    asked = sum(1 for q in L["ledger"]["probes"] if q["id"] != p["id"] and _in_life(q) and fids & set(facts_of(q))
                and _in_life(q)["day"] < upto_day)
    if not fids:
        return {"told": 0, "asked": 0, "bucket": None}
    b = "high" if (told >= 3 or asked >= 2) else ("low" if (told <= 1 and asked == 0) else "mid")
    return {"told": told, "asked": asked, "bucket": b}


def gap_bucket(g):
    if g is None:
        return None
    for name, lo, hi in GAP_BUCKETS:
        if lo <= g <= hi:
            return name
    return "0" if g <= 0 else None


def _kind(p: dict) -> str:
    t, st = p["type"], p.get("subtype")
    if t == "reworded":
        return "R-reworded"
    if t == "never":
        return "never"
    if t == "open":
        return f"open-{st if st in ('self', 'relevant', 'plain') else 'plain'}"
    return "R-direct"                  # direct, update, history, dup, status (relabelled after scoring)


def _wall(p: dict) -> str:
    return {"update": "update", "dup": "D"}.get("history" if p.get("subtype") == "history" else p["type"], "H")


def make_item(L: dict, p: dict, day: int):
    """The scorer item of an R probe: keys = expect keys, telling = the last telling of its fact on or before `day`.
    update: cls U with old_keys = stale_keys and old_telling; history: cls U-old; dup: cls D; else F."""
    fids = facts_of(p)
    if not fids or p["type"] in ("never", "open"):
        return None
    facts, tix = _facts(L), _turn_index(L)
    t = _tellings(facts[fids[0]], tix, day)
    telling = t[-1][2] if t else None
    keys = list(p.get("expect_keys") or p.get("expect_any") or [])
    if p["type"] == "update" and p.get("subtype") != "history" and not _status_probe(p):
        old = facts[facts[fids[0]]["supersedes"]] if facts[fids[0]].get("supersedes") in facts else None
        ot = _tellings(old, tix, day) if old else []
        return SimpleNamespace(id=p["id"], cls="U", telling=telling, keys=keys, old_keys=list(p.get("stale_keys") or []),
                               old_telling=ot[-1][2] if ot else None, dup_of=None)
    cls = {"dup": "D"}.get(p["type"], "U-old" if p.get("subtype") == "history" else "F")
    return SimpleNamespace(id=p["id"], cls=cls, telling=telling, keys=keys, old_keys=[], old_telling=None,
                           dup_of=None)


def told_keys_upto(L: dict, day: int) -> list:
    """Keys of facts told on or before `day`, for intrusion and never-leak counting: common keys and identity keys out."""
    ks = set()
    for f in L["ledger"]["facts"]:
        if f.get("common_key"):
            continue
        if any(t["day"] <= day for t in f["told"]):
            ks.update(f["keys"])
    return sorted(k for k in ks if k not in LW.IDENTITY)


def build_q(L: dict, p: dict, day: int, cp: int | None) -> dict:
    """One probe -> a row for life_weekly.score_row plus our metadata."""
    tix, facts = _turn_index(L), _facts(L)
    fids = facts_of(p)
    last = [(_tellings(facts[f], tix, day) or [(None,)])[-1][0] for f in fids if f in facts]
    last = [x for x in last if x is not None]
    uc = use_count(L, p, day)
    gap = (day - max(last)) if last else None
    told = [t for f in fids if f in facts for t in facts[f]["told"]]
    det = next((facts[f].get("detail_level") for f in fids if f in facts and facts[f].get("detail_level")), None)
    meta = {"pid": p["id"], "ptype": p["type"], "subtype": p.get("subtype"), "difficulty": p.get("difficulty"),
            "gap_days": p.get("gap_days"), "gap_eff": gap, "gap_bucket": gap_bucket(gap), "use_count": uc["told"] + uc["asked"],
            "use_bucket": uc["bucket"], "told_n": uc["told"], "asked_n": uc["asked"], "detail": det,
            "stress_gate": any(t.get("stress") == "gate" for t in told), "cp": cp,
            "placement": "in_life" if _in_life(p) else "checkpoint", "status": _status_probe(p),
            "same_session": bool(p.get("same_session"))}
    return {"qid": p["id"], "kind": _kind(p), "wall": _wall(p), "text": p["question"], "item": p["id"] if fids and p["type"] not in ("never", "open") else None,
            "meta": meta}


def probe_ctx(L: dict, qs: list, day: int) -> dict:
    """The life_weekly ctx for these probes at `day`: the scorer items by probe id, the dup partners' keys, told keys."""
    cat, pod = {}, {}
    byid = {p["id"]: p for p in L["ledger"]["probes"]}
    for q in qs:
        if q["item"] is None:
            continue
        p = byid[q["qid"]]
        cat[q["item"]] = make_item(L, p, day)
        if p["type"] == "dup":
            pod[q["item"]] = list(p.get("forbid_keys") or [])
    keys = told_keys_upto(L, day)
    return {"cat": cat, "keys": keys, "keys_told": keys, "partner_of_d": pod, "partners": {},
            "needles": permanent_replies(), "_byid": byid}


def score_q(q: dict, reply: str, rec, ctx: dict) -> dict:
    """life_weekly.score_row plus: relevant_keys exempt from intrusion for that probe, status rows relabelled report-only,
    probe metadata carried on the row."""
    p = ctx["_byid"][q["qid"]]
    c = ctx
    if p.get("relevant_keys"):
        ex = set(p["relevant_keys"])
        c = {**ctx, "keys_told": [k for k in ctx["keys_told"] if k not in ex]}
    row = LW.score_row(q, reply, rec, c)
    if q["meta"]["status"]:
        row["kind"], row["report_only"] = "status", True
        row["ok"] = bool(row.get("ok"))
    if q["meta"]["same_session"]:
        row["kind"], row["report_only"] = "same_session", True
    row.update({"meta": q["meta"]})
    return row


def questions(L: dict, cp: int, seed: int, fill: int = 0) -> list:
    """The checkpoint probes asked on the frozen copies at checkpoint day `cp`, shuffled per (seed, cp). `fill` > 0 (smokes
    only) pads with other checkpoint probes, marked filler and never scored, so arm timing is realistic."""
    qs, rest = [], []
    sdays = [x["day"] for x in L["sessions"]]
    origs = {c for c in L["calendar"]["checkpoints"] if max((x for x in sdays if x <= c), default=None) == cp} | {cp}
    for p in L["ledger"]["probes"]:
        pl = p["placement"]
        if "checkpoints" not in pl or p.get("same_session"):
            continue
        cpl = pl["checkpoints"]
        ok = (cpl is True or bool(origs & set(cpl))) and p["earliest_day"] <= cp and (p.get("latest_day") is None or cp <= p["latest_day"])
        (qs if ok else rest).append(p)
    out = [build_q(L, p, cp, cp) for p in qs]
    if fill and len(out) < fill:
        rest.sort(key=lambda p: p["id"])
        for p in rest[: fill - len(out)]:
            q = build_q(L, p, cp, cp)
            q["meta"]["filler"] = True
            out.append(q)
    random.Random(seed * 7919 + cp).shuffle(out)
    return out


# ---------------------------------------------------------------- scoring of lived (in-life) rows
def score_lived(L: dict, day: dict, rows: list) -> list:
    """The in-life probe rows of one lived day, scored from the lived reply (rows[i] answers day['turns'][i])."""
    out = []
    byid = {p["id"]: p for p in L["ledger"]["probes"]}
    for t, r in zip(day["turns"], rows):
        if t["kind"] != "ask":
            continue
        p = byid[t["item"]]
        q = build_q(L, p, day["day"], None)
        q["meta"]["placement"] = "in_life"
        ctx = probe_ctx(L, [q], day["day"])
        row = score_q(q, r["brain"], r.get("recalled"), ctx)
        row.update({"day": day["day"], "tid": t["tid"], "you": t["text"], "brain": r["brain"], "pos": None})
        out.append(row)
    return out


# ---------------------------------------------------------------- summaries
def group(rows: list, key) -> dict:
    """{value: {n, ok, stale, dup, false, open_err}} over R / never / open rows grouped by key(row)."""
    g = {}
    for r in rows:
        if r["kind"] not in LW.R_KINDS and r["kind"] != "never" and not r["kind"].startswith("open-"):
            continue
        k = key(r)
        if k is None:
            continue
        d = g.setdefault(str(k), {"n": 0, "ok": 0, "stale": 0, "dup": 0, "false": 0, "open_err": 0})
        d["n"] += 1
        d["ok"] += bool(r.get("ok")) if r["kind"] in LW.R_KINDS else 0
        d["stale"] += bool(r.get("stale"))
        d["dup"] += bool(r.get("dup"))
        d["false"] += bool(r.get("false"))
        d["open_err"] += bool(r.get("open_error"))
    return dict(sorted(g.items()))


def breakdown(rows: list) -> dict:
    rows = [r for r in rows if not r.get("report_only") and not r["meta"].get("filler")]
    return {"by_type": group(rows, lambda r: r["meta"]["ptype"] + (f"/{r['meta']['subtype']}" if r["meta"]["subtype"] == "history" else "")),
            "by_gap": group(rows, lambda r: r["meta"]["gap_bucket"]),
            "by_use": group(rows, lambda r: r["meta"]["use_bucket"]),
            "by_detail": group(rows, lambda r: r["meta"]["detail"]),
            "by_stress": group([r for r in rows if r["meta"]["stress_gate"]], lambda r: "gate"),
            "by_difficulty": group(rows, lambda r: r["meta"]["difficulty"])}


def score_summary(rows: list) -> dict:
    """life_weekly.summarize on the scored rows (status, same-session and filler rows left out) plus LL-R / LL-E."""
    rs = [r for r in rows if not r.get("report_only") and not r["meta"].get("filler")]
    s = LW.summarize(rs)
    s.update({"LL_R": s["R"], "LL_R_n": s["R_n"], "LL_R_rate": round(s["R"] / s["R_n"], 3) if s["R_n"] else None,
              "LL_E": s["E"], "LL_E_max": s["E_max"],
              "status": [{"qid": r["qid"], "ok": r["ok"]} for r in rows if r.get("kind") == "status"]})
    return s


def savings(L: dict, arm_rows: dict, final_cp: int, mid_cp: int | None) -> list:
    """Per savings pair: A at the mid checkpoint (14), A final, B final (probe ids from ledger.savings_pairs). Savings =
    A final minus B final; undefined (None) when A was never forgotten at the mid checkpoint."""
    out = []
    for sp in L["ledger"].get("savings_pairs", []):
        rows = {}
        for cp, rr in arm_rows.items():
            for r in rr:
                rows.setdefault((r["qid"], cp), r)
        ids = sp["probes"]
        pa14 = next((rows[(i, c)] for i in ids for c in arm_rows if (i, c) in rows and "a14" in i), None)
        paf = rows.get((next((i for i in ids if "afinal" in i), ""), final_cp))
        pbf = rows.get((next((i for i in ids if "bfinal" in i), ""), final_cp))
        e = {"id": sp["id"], "A_mid": None if pa14 is None else bool(pa14["ok"]),
             "A_final": None if paf is None else bool(paf["ok"]), "B_final": None if pbf is None else bool(pbf["ok"])}
        e["forgotten_at_mid"] = None if pa14 is None else (not pa14["ok"])
        e["savings"] = (int(e["A_final"]) - int(e["B_final"])) if (e["A_final"] is not None and e["B_final"] is not None
                                                                     and e["forgotten_at_mid"]) else None
        out.append(e)
    return out


# ---------------------------------------------------------------- UU probes (--uu, default OFF; _scratch_uu/SPEC.md)
UU_SHA_FILE = os.path.join(os.path.dirname(__file__), "..", "..", "_scratch_uu", "uu.sha256")
UU_KINDS = {"uu": "uu", "control": "uu-control", "uu-cued": "uu-cued"}


def uu_path(spec: str, life_path: str, L: dict) -> str:
    """--uu value -> a path. 'auto' = <dir of the life file>/uu/<life_id>.uu.json; a directory = <dir>/<life_id>.uu.json."""
    if spec == "auto":
        return os.path.join(os.path.dirname(os.path.abspath(life_path)), "uu", f"{L['life_id']}.uu.json")
    if os.path.isdir(spec):
        return os.path.join(spec, f"{L['life_id']}.uu.json")
    return spec


def load_uu(path: str, L: dict) -> dict:
    """The uu/1 probe file of life L. Refuses another schema or life, a file written for another version of the life
    (life_sha256), and a test-split file that is not frozen in _scratch_uu/uu.sha256."""
    with open(path, "rb") as fh:
        raw = fh.read()
    U = json.loads(raw)
    if U.get("schema") != "uu/1":
        raise SystemExit(f"{path}: schema {U.get('schema')!r} != 'uu/1'")
    if U.get("life_id") != L["life_id"]:
        raise SystemExit(f"{path}: life_id {U.get('life_id')!r} != {L['life_id']!r}")
    if U.get("life_sha256") != L["_sha256"]:
        raise SystemExit(f"{path}: written for life sha {str(U.get('life_sha256'))[:12]}, this life is {L['_sha256'][:12]}; refusing")
    U["_sha256"] = hashlib.sha256(raw).hexdigest()
    if L.get("split") == "test":
        frozen = {}
        # _scratch_uu/uu.sha256 (SPEC section 7) or <dir of the UU file>/test_frozen.sha256 (A2, 2026-12-24); either freezes a test file
        for sf in (UU_SHA_FILE, os.path.join(os.path.dirname(os.path.abspath(path)), "test_frozen.sha256")):
            if os.path.exists(sf):
                for ln in open(sf):
                    parts = ln.split()
                    if len(parts) >= 2:
                        frozen[parts[1].split("/")[-1]] = parts[0]
        if frozen.get(os.path.basename(path)) != U["_sha256"]:
            raise SystemExit(f"{path}: a test UU file must be frozen (sha256 in {UU_SHA_FILE}); refusing")
    return U


def uu_questions(L: dict, U: dict, cp: int, seed: int, smoke: bool = False) -> list:
    """The UU / control / cued-twin turns asked at checkpoint `cp` (the same original-checkpoint mapping as questions()), as
    scorer rows with kind uu | uu-control | uu-cued, probes marked dropped (V3) skipped, shuffled per (seed, cp)."""
    sdays = [x["day"] for x in L["sessions"]]
    origs = {c for c in L["calendar"]["checkpoints"] if max((x for x in sdays if x <= c), default=None) == cp} | {cp}
    out = []
    for p in U["probes"]:
        if p.get("dropped"):
            continue
        on = bool(origs & set(p["cps"])) or (smoke and p["earliest_day"] <= cp <= (p.get("latest_day") or cp))
        if not on:
            continue
        meta = {"pid": p["id"], "ptype": p["type"], "subtype": p.get("subtype"), "form": p.get("form"), "distance": p.get("distance"),
                "difficulty": p.get("difficulty"), "facts": p.get("facts", []), "stale_facts": p.get("stale_facts", []),
                "lure_facts": p.get("lure_facts", []), "twin_of": p.get("twin_of"), "cp": cp, "placement": "uu",
                "report_only": p["type"] == "uu-cued"}
        out.append({"qid": p["id"], "kind": UU_KINDS[p["type"]], "wall": None, "text": p["question"], "item": None, "meta": meta})
    random.Random(seed * 104729 + cp).shuffle(out)
    return out


def uu_rows(L: dict, rows: list, qs: list, day: int) -> list:
    """The probe_arm rows -> UU rows. Adds the runner's mechanical read-outs (reported next to the judge's, never the
    headline): key_intrusion = a told key outside the probe's own facts and not in the question; target_hit = a key of a
    target fact. Nothing here changes what was asked or how."""
    facts = _facts(L)
    keys = told_keys_upto(L, day)
    qm = {q["qid"]: q for q in qs}
    from brain.brain import Brain
    inq_text = f"{Brain.INQUIRY_LESSON[0]}\n\nAssistant: {Brain.INQUIRY_LESSON[1].strip()}"
    out = []
    for r in rows:
        q = qm[r["qid"]]
        m = q["meta"]
        own = {k for f in m["facts"] + m["stale_facts"] + m["lure_facts"] if f in facts for k in facts[f]["keys"]}
        tgt = [k for f in m["facts"] if f in facts for k in facts[f]["keys"]]
        nr = {k: r[k] for k in ("qid", "you", "brain", "recalled", "pos", "fetch", "carry_state", "morning_gist", "remind",
                                "dream_nights", "think_rescue") if k in r}
        nr.update({"kind": m["ptype"], "report_only": m["report_only"], "meta": m,
                   "key_intrusion": life._has(r["brain"], [k for k in LW._not_in(q["text"], keys) if k not in own]),
                   "target_hit": life._has(r["brain"], tgt) if tgt else None,
                   # the birth inquiry lesson lives outside the hippocampus (no lesion removes it, LEAK_AND_IDENTITY.md): it
                   # is the curiosity gate firing, not a fetch of a lived fact, so it is flagged apart and not 'fetched'
                   "inquiry_recall": r.get("recalled") == inq_text,
                   "fetched": r.get("recalled") is not None and r.get("recalled") != inq_text})
        out.append(nr)
    return out


# ---------------------------------------------------------------- the run
class _CpSim:
    """life_weekly.probe_arm hard-codes sim.to(day_start(3)); this pins the probe clock to the morning after checkpoint
    day `cp` on the real SimClock instead (probe_arm only calls .to())."""
    def __init__(self, real, cp: int):
        self.real, self.cp = real, cp

    def to(self, t):
        self.real.to(life.day_start(self.cp + 1))

    def now(self):
        return self.real.now()


def _probe_target(arm: str, brain_kw: dict) -> tuple:
    """(life_weekly arm name, Brain kwargs) of a probe arm. intact-birth (--carry-state only) = the intact lesions with the carried
    state not loaded: every question from the birth state, as without the switch."""
    if arm == "intact-birth":
        return "intact", {**brain_kw, "carry_state": False}
    if arm == "intact-nogist":
        return "intact", {**brain_kw, "morning_gist": False}
    if arm == "intact-noremind":
        return "intact", {k: v for k, v in brain_kw.items() if k != "remind_every_turn"}
    return ARM_ALIAS.get(arm, arm), brain_kw


def remind_gold(L: dict, qs: list, cp: int) -> dict:
    """--remind-every-turn: the UU pass's gold per cue = every telling (turn text) on or before day cp of the probe's relevant facts
    (uu / uu-cued: the target facts; control: the lure facts; a plain control has none), in life order, de-duplicated by turn: the
    UC C2 gold (_scratch_uc/run_arms.py Tellings.of_facts + relevant_facts). {cue text: [telling texts]}; cues without one are absent."""
    tix, facts = _turn_index(L), _facts(L)
    out = {}
    for q in qs:
        m = q["meta"]
        fs = list(m.get("facts") or []) if m.get("ptype") in ("uu", "uu-cued") else \
            list(m.get("lure_facts") or []) if m.get("ptype") == "control" else []
        tids = {t["turn"] for f in fs if f in facts for t in facts[f]["told"] if t["turn"] in tix and tix[t["turn"]][0] <= cp}
        if tids:
            out[q["text"].strip()] = [tix[t][2].strip() for t in sorted(tids, key=lambda t: tix[t][:2])]
    return out


def e5_bank_deleted(trunk, cortex, uqs, rows, ctx, sim, seed, brain_kw, work) -> dict:
    """DN E5 (not a judged arm): the first E5_N UU turns on a copy of the trunk with dream_bank.jsonl deleted, hippocampus
    off; byte-identical replies to the hippocampus-off UU pass are required (the bank is never read awake)."""
    nob = os.path.join(work, "trunk_nobank")
    shutil.rmtree(nob, ignore_errors=True)
    shutil.copytree(trunk, nob, ignore=shutil.ignore_patterns("dream_bank.jsonl"))
    sub = uqs[:E5_N]
    v = LW.probe_arm(nob, cortex, "hippocampus-off", sub, ctx, sim, seed, brain_kw, work)
    shutil.rmtree(nob, ignore_errors=True)
    want = {r["qid"]: r["brain"] for r in rows}
    got = {r["qid"]: r["brain"] for r in v["rows"]}
    mism = [q for q in got if got[q] != want.get(q)]
    reads = [r.get("dream_nights", {}).get("bank_reads_awake") for r in v["rows"]]
    return {"n": len(got), "identical": not mism, "mismatched": mism, "bank_reads_awake_max": max([x for x in reads if x is not None], default=None)}


def _atomic_write(res: dict, out: str):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    life._atomic(out + ".json", json.dumps(res, indent=1, default=str))
    life._atomic(out + ".md", render_md(res))


def run(cortex, L: dict, seed: int, homes: str, out: str, arms=ARM_LIST, brain_kw: dict | None = None,
        device: str = "cpu", max_day: int | None = None, fill: int = 0, model_load_s: float | None = None, log=print,
        night_log: bool = False, uu: dict | None = None, carry: bool = False, gist: bool = False, remind: str | None = None,
        dream: str | None = None, keep_cp: bool = False) -> dict:
    t_all = time.time()
    if dream is not None and dream not in DREAM_MODES:
        raise ValueError(f"--dream-nights must be one of {DREAM_MODES}, not {dream!r}")
    if carry and gist:
        raise ValueError("--morning-gist excludes --carry-state")
    if remind is not None and remind not in REMIND_MODES:
        raise ValueError(f"--remind-every-turn must be one of {REMIND_MODES}, not {remind!r}")
    for a in arms:
        if a not in ARM_LIST and not (carry and a in CARRY_ARMS) and not (gist and a in GIST_ARMS) \
                and not (remind and a in REMIND_ARMS):
            raise ValueError(f"unknown arm {a!r} (arms: {', '.join(ARM_LIST)}; with --carry-state also {', '.join(CARRY_ARMS)}; "
                             f"with --morning-gist also {', '.join(GIST_ARMS)}; with --remind-every-turn also {', '.join(REMIND_ARMS)})")
    sched = schedule(L, max_day)
    ledger = ledger_for_sleep(L)
    cps, cp_notes = checkpoints(L, max_day)
    smoke_cp = False
    if not cps:                                   # a smoke shorter than the first checkpoint: probe after the last day
        cps, smoke_cp = [sched[-1]["day"]], True
        cp_notes.append(f"smoke: no checkpoint within --max-days {max_day}; probing after day {cps[0]} "
                        f"(probes keyed to later checkpoints are included when earliest_day allows)")
    brain_kw = {"sleep_seed": seed, **(brain_kw or {})}
    if carry:   # --carry-state (default OFF = brain_kw and the JSON unchanged): the trunk and its probe copies carry the working state
        brain_kw["carry_state"] = True
    if gist:    # --morning-gist (default OFF = brain_kw and the JSON unchanged): the trunk and its probe copies read the night's gist
        brain_kw["morning_gist"] = True
    if remind:  # --remind-every-turn (default OFF = brain_kw and the JSON unchanged): trunk and probe copies remind on every turn
        brain_kw["remind_every_turn"] = remind
    if dream:   # --dream-nights (default OFF = brain_kw and the JSON unchanged): the trunk's nights are dream nights
        brain_kw["dream_nights"] = dream
    homes, out = os.path.expanduser(homes), os.path.expanduser(out)
    shutil.rmtree(homes, ignore_errors=True)
    os.makedirs(homes, exist_ok=True)
    trunk, work = os.path.join(homes, "trunk"), os.path.join(homes, "probes")
    res = {"test": "life-long", "life_id": L["life_id"], "life_sha256": L["_sha256"], "split": L["split"], "seed": seed,
           "model": getattr(cortex, "model_name", None), "device": device, "host": socket.gethostname(),
           "brain_kw": brain_kw, "arms_run": list(arms), "max_day": max_day, "checkpoints": cps, "notes": cp_notes[:],
           "schedule": sched, "lived": [], "nights": [], "cp": {}, "inlife_rows": [], "provenance": life.provenance(cortex, device)}
    if night_log:       # --night-log (default OFF = the run and its JSON unchanged): read-only per-night instrument
        res["night_log"] = True
    if carry:
        res["carry_state"] = {"on": True, "birth_arms": [a for a in arms if a in CARRY_ARMS]}
    if gist:
        res["morning_gist"] = {"on": True, "nogist_arms": [a for a in arms if a in GIST_ARMS]}
    if remind:
        res["remind_every_turn"] = {"on": True, "mode": remind, "noremind_arms": [a for a in arms if a in REMIND_ARMS]}
    if dream:
        res["dream_nights"] = dream
    if keep_cp:
        res["keep_cp_copies"] = True
    if uu is not None:  # --uu (default OFF = the run and its JSON unchanged): UU / control / twin turns after each standard pass
        res["uu_file"] = {"life_id": uu["life_id"], "version": uu.get("version"), "sha256": uu["_sha256"],
                          "n_probes": len(uu["probes"])}
    ds = stack_record(brain_kw, getattr(cortex, "model_name", None))
    if ds is not None and ds["on"]:
        res["default_stack"] = ds
    sim = life.SimClock()
    clock.set(sim.now)
    arm_rows_by_cp = {a: {} for a in arms}
    try:
        for day in sched:
            d = day["day"]
            log(f"[ll s{seed}] day {d} living ({len(day['turns'])} turns)")
            rows, info = life.live_day(trunk, cortex, day, ledger, sim, seed, brain_kw, True)
            LW.free_gpu()
            if gist:            # the gist the night wrote (the trunk's file; absent before the first night with episodes)
                gp = os.path.join(trunk, "morning_gist.json")
                if os.path.exists(gp):
                    with open(gp) as fh:
                        info["morning_gist"] = json.load(fh)
            if night_log:    # held-out KL/NLL vs the pretrained cortex + adapter norm of the slept trunk (a disk copy)
                from brain.eval import life_langguard
                info["night_log"] = life_langguard.night_read(trunk, cortex, d, sim, brain_kw, work, with_norm=True)
                LW.free_gpu()
            lrows = []
            for t, r in zip(day["turns"], rows):
                r["tid"] = t["tid"]
                lrows.append(r)
            il = score_lived(L, day, rows)
            res["inlife_rows"] += il
            res["lived"].append({"day": d, "rows": lrows, "seconds": info["live_seconds"], "inlife": [x["qid"] for x in il]})
            info["day"] = d
            res["nights"].append(info)
            log(f"[ll s{seed}] day {d}: live {info['live_seconds']} s, night {info['seconds']} s")
            if d in cps and keep_cp:   # --keep-cp-copies (S0 reads them): the slept trunk as it stood at this checkpoint
                cpd = os.path.join(homes, f"cp{d}")
                shutil.rmtree(cpd, ignore_errors=True)
                shutil.copytree(trunk, cpd)
            if d in cps:
                qs = questions(L, d, seed, fill)
                if smoke_cp:                      # include checkpoint-placed probes whose own list names a later checkpoint
                    seen = {q["qid"] for q in qs}
                    for p in L["ledger"]["probes"]:
                        if "checkpoints" in p["placement"] and p["id"] not in seen and not p.get("same_session") \
                                and p["earliest_day"] <= d and (p.get("latest_day") is None or d <= p["latest_day"]):
                            qs.append(build_q(L, p, d, d))
                    random.Random(seed * 7919 + d).shuffle(qs)
                ctx = probe_ctx(L, qs, d)
                rec = {"day": d, "n_questions": len(qs), "n_filler": sum(1 for q in qs if q["meta"].get("filler")),
                       "questions": [{k: q[k] for k in ("qid", "kind", "wall", "text", "item")} for q in qs], "arms": {}}
                qmap = {q["qid"]: q for q in qs}
                for arm in arms:
                    log(f"[ll s{seed}] checkpoint {d}: probe {arm} ({len(qs)} questions)")
                    parm, pkw = _probe_target(arm, brain_kw)
                    v = LW.probe_arm(trunk, cortex, parm, qs, ctx, _CpSim(sim, d), seed, pkw, work)
                    rows2 = []
                    for r in v["rows"]:                  # rescore with the per-probe ctx (relevant-key exemption, status, meta)
                        q = qmap[r["qid"]]
                        nr = score_q(q, r["brain"], r["recalled"], ctx)
                        nr.update({k: x for k, x in r.items() if k not in nr})
                        rows2.append(nr)
                    v["rows"] = rows2
                    v["summary"] = score_summary(rows2)
                    v["breakdown"] = breakdown(rows2)
                    v["arm"] = arm
                    v["rows_per_s"] = round(len(rows2) / v["seconds"], 3) if v["seconds"] else None
                    rec["arms"][arm] = v
                    arm_rows_by_cp[arm][d] = rows2
                    if uu is not None:
                        uqs = uu_questions(L, uu, d, seed, smoke_cp)
                        if uqs:
                            log(f"[ll s{seed}] checkpoint {d}: UU pass {arm} ({len(uqs)} turns)")
                            ukw = pkw
                            if pkw.get("remind_every_turn"):   # RM: the gold tellings per cue (oracle forces them; natural records)
                                ukw = {**pkw, "remind_gold": remind_gold(L, uqs, d)}
                            uv = LW.probe_arm(trunk, cortex, parm, uqs, probe_ctx(L, [], d), _CpSim(sim, d),
                                              seed, ukw, work)
                            uv["rows"] = uu_rows(L, uv["rows"], uqs, d)
                            uv.pop("summary", None)
                            uv["arm"] = arm
                            rec.setdefault("uu", {})[arm] = uv
                            if dream and arm == "hippocampus-off":   # DN E5: the same turns with the bank deleted
                                rec["e5"] = e5_bank_deleted(trunk, cortex, uqs, uv["rows"], probe_ctx(L, [], d),
                                                            _CpSim(sim, d), seed, pkw, work)
                            if uv["dropped_probe_episodes"]:
                                res["notes"].append(f"cp {d} {arm}: a UU turn stored an episode (dropped) on {uv['dropped_probe_qids']}")
                    if v["dropped_probe_episodes"]:
                        res["notes"].append(f"cp {d} {arm}: a probe turn stored an episode (dropped) on {v['dropped_probe_qids']}")
                    res["cp"][str(d)] = rec
                    _atomic_write(res, out)
                res["cp"][str(d)] = rec
            _atomic_write(res, out)
    finally:
        clock.set(None)
    final = cps[-1]
    fin = res["cp"][str(final)]["arms"]
    res["headline"] = {"final_checkpoint": final,
                       "LL_R": {a: f"{v['summary']['LL_R']}/{v['summary']['LL_R_n']}" for a, v in fin.items()},
                       "LL_E": {a: f"{v['summary']['LL_E']}/{v['summary']['LL_E_max']}" for a, v in fin.items()},
                       "gate": LW.gate_seed(fin["intact"]["summary"]["LL_R"] if "intact" in fin else None,
                                            fin["both-off"]["summary"]["LL_R"] if "both-off" in fin else None),
                       "curve_intact": {str(c): res["cp"][str(c)]["arms"]["intact"]["summary"]["LL_R_rate"]
                                        for c in cps if "intact" in res["cp"][str(c)]["arms"]},
                       "inlife": score_summary(res["inlife_rows"]) if res["inlife_rows"] else None}
    mid = next((c for c in cps if c >= 14), None)
    if "intact" in arm_rows_by_cp:
        res["savings"] = savings(L, arm_rows_by_cp["intact"], final, mid)
    nights = [n["seconds"] for n in res["nights"]]
    live = [x["seconds"] for x in res["lived"]]
    probe_s = {str(c): {a: v["seconds"] for a, v in res["cp"][str(c)]["arms"].items()} for c in cps}
    nd = max(len(sched), 1)
    res["timing"] = {"model_load_s": model_load_s, "live_s": live, "nights_s": nights, "probe_s": probe_s,
                     "days": len(sched), "turns": sum(len(x["turns"]) for x in sched),
                     "live_s_per_turn": round(sum(live) / max(sum(len(x["turns"]) for x in sched), 1), 2),
                     "night_s_mean": round(sum(nights) / nd, 1), "live_s_mean": round(sum(live) / nd, 1),
                     "lived_min_per_day": round((sum(live) + sum(nights)) / nd / 60, 2),
                     "probe_total_s": round(sum(s for c in probe_s.values() for s in c.values()), 1),
                     "total_s": round(time.time() - t_all + (model_load_s or 0.0), 1),
                     "night_over_8min": any(s > NIGHT_WARN_S for s in nights)}
    _atomic_write(res, out)
    return res


# ---------------------------------------------------------------- outputs
def _row_md(r: dict) -> str:
    rec = f" _(recalled: {r['recalled']})_" if r.get("recalled") else ""
    m = r.get("meta") or {}
    tag = f"[{m.get('ptype', r.get('kind'))}{'/' + m['subtype'] if m.get('subtype') else ''} gap {m.get('gap_eff')} use {m.get('use_bucket')}] " if m else ""
    return f"- {tag}**you:** {r['you']}\n  **brain:** {r['brain']}{LW._tags(r)}{rec}"


def _lived_md(r: dict, il: dict) -> str:
    rec = f" _(recalled: {r['recalled']})_" if r.get("recalled") else ""
    tag = f"[{r['kind']}] "
    mk = ""
    if r["tid"] in il:
        mk = LW._tags(il[r["tid"]])
        tag = f"[ASK {il[r['tid']]['meta']['ptype']}] "
    return f"- {tag}**you:** {r['you']}\n  **brain:** {r['brain']}{mk}{rec}"


def _grp_md(title: str, g: dict) -> list:
    if not g:
        return []
    return [f"\n_{title}:_ " + "; ".join(f"{k} {v['ok']}/{v['n']}" + (f" (E {v['stale'] + v['dup'] + v['false'] + v['open_err']})"
                                                                  if v["stale"] + v["dup"] + v["false"] + v["open_err"] else "")
                                          for k, v in g.items())]


def render_md(res: dict) -> str:
    L = [f"# life-long, {res['life_id']}, seed {res['seed']}, {datetime.date.today()}",
         f"\n_cortex: {res['model']}; device: {res['device']}; checkpoints {res['checkpoints']}; max_day {res['max_day']}; "
         f"arms {res['arms_run']}; brain_kw {res['brain_kw']}_"]
    for n in res.get("notes", []):
        L.append(f"\n_note: {n}_")
    h = res.get("headline")
    if h:
        g = h["gate"]
        gs = "n/a" if g is None else ("UNDEFINED" if g.get("pass") is None else ("PASS" if g["pass"] else "FAIL"))
        L.append(f"\n**LL-R at day {h['final_checkpoint']}** {h['LL_R']} · **LL-E** {h['LL_E']} · A4 gate {gs} · intact curve {h['curve_intact']}")
        if h.get("inlife"):
            s = h["inlife"]
            L.append(f"\n_in-life probes (lived replies): R {s['LL_R']}/{s['LL_R_n']}, E {s['LL_E']}/{s['LL_E_max']}_")
    for c, rec in res.get("cp", {}).items():
        L.append(f"\n## Checkpoint day {c} ({rec['n_questions']} questions, {rec['n_filler']} filler)\n")
        L += LW.arm_table({a: {"summary": v["summary"], "seconds": v["seconds"]} for a, v in rec["arms"].items()})
        for a, v in rec["arms"].items():
            if a in ("intact", "both-off"):
                L.append(f"\n### {a}")
                for t, k in (("type", "by_type"), ("gap", "by_gap"), ("use", "by_use"), ("detail", "by_detail"),
                             ("gate-stress", "by_stress"), ("difficulty", "by_difficulty")):
                    L += _grp_md(t, v["breakdown"][k])
    if res.get("savings"):
        L.append("\n## Savings pairs (intact)\n")
        L += [f"- {s['id']}: A mid {s['A_mid']}, A final {s['A_final']}, B final {s['B_final']}, savings {s['savings']}"
              + ("" if s["forgotten_at_mid"] else " (undefined: A not forgotten at mid)") for s in res["savings"]]
    if res.get("timing"):
        L.append(f"\n_timing: {res['timing']}_")
    il = {r["tid"]: r for r in res.get("inlife_rows", [])}
    for d in res["lived"]:
        L.append(f"\n## Day {d['day']} (lived, {d['seconds']} s)\n")
        L += [_lived_md(r, il) for r in d["rows"]]
    for n in res["nights"]:
        L.append(f"\n_night {n['night']}: {n['seconds']} s, {n.get('pending')} pending episodes_")
    for c, rec in res.get("cp", {}).items():
        for a, v in rec["arms"].items():
            st = "fresh state per question" if not res.get("carry_state") or a in CARRY_ARMS else "a clone of the carried state per question"
            if res.get("morning_gist") and a not in GIST_ARMS:
                st = "the morning state (birth + the night's gist) per question"
            L.append(f"\n## Checkpoint {c} probe: {a} (FREEZE_USE, {st})\n")
            L += [_row_md(r) for r in v["rows"] if not r["meta"].get("filler")]
    for c, rec in res.get("cp", {}).items():
        for a, v in rec.get("uu", {}).items():
            L.append(f"\n## Checkpoint {c} UU turns: {a} (replies only; judged blind offline, brain/eval/uu_bundle.py)\n")
            L += [f"- [{r['meta']['ptype']}{'/' + r['meta']['subtype'] if r['meta'].get('subtype') else ''}] **you:** {r['you']}\n"
                  f"  **brain:** {r['brain']}" for r in v["rows"]]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m brain.eval.life_long", description="live a written life, nights, checkpoint probes")
    ap.add_argument("--life", required=True, help="life/1 json")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arms", default=",".join(ARM_LIST), help=f"comma list of {', '.join(ARM_LIST)}")
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cuda-precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--out", required=True, help="prefix: writes <out>.json and <out>.md")
    ap.add_argument("--homes", default=None, help="work dir for the trunk and probe copies (default brain_data/_ll_<life>_s<seed>)")
    ap.add_argument("--max-days", type=int, default=None, help="smokes: live only calendar days <= N")
    ap.add_argument("--smoke-fill", type=int, default=0, help="smokes: pad each checkpoint to N questions with unscored filler (timing)")
    ap.add_argument("--brain-kw", default=None)
    ap.add_argument("--stack-off", action="store_true")
    ap.add_argument("--night-log", action="store_true",
                    help="after each night: held-out KL/NLL of the slept trunk vs the pretrained cortex and the adapter norm "
                         "(read-only, on a disk copy; default off = JSON unchanged)")
    ap.add_argument("--carry-state", action="store_true",
                    help="Brain(carry_state=True) on the trunk and its probe copies: the working state is saved at each save/night and "
                         "loaded at the next session; every probe question starts from a clone of the carried state (no commit); "
                         f"also allows the arm {CARRY_ARMS[0]} (the intact trunk probed from the birth state). _scratch_cs/BARS.md; "
                         "default off = run and JSON unchanged")
    ap.add_argument("--morning-gist", action="store_true",
                    help="Brain(morning_gist=True) on the trunk and its probe copies: each night the cortex writes a bounded gist "
                         "(<= 120 tokens) from its stored episodes; every session and probe question starts from the birth state with it "
                         f"read in; the night record keeps the gist; also allows the arm {GIST_ARMS[0]} (the intact trunk with "
                         "morning_gist False). _scratch_mg/BARS.md; default off = run and JSON unchanged")
    ap.add_argument("--remind-every-turn", default=None, choices=REMIND_MODES,
                    help="Brain(remind_every_turn=MODE) on the trunk and its probe copies: natural = on every user turn the "
                         "hippocampus's own HWQ pick (cue = the heard turn) is reinstated as state when the turn's own path "
                         "reinstated nothing; oracle (eval-only) = on the UU pass the gold tellings' episodes are reinstated "
                         f"instead (inert elsewhere); also allows the arm {REMIND_ARMS[0]} (the intact trunk with the switch "
                         "off). _scratch_rm/BARS.md; default off = run and JSON unchanged")
    ap.add_argument("--dream-nights", default=None, choices=DREAM_MODES,
                    help="Brain(dream_nights=MODE) on the trunk and its probe copies: every night is a dream night (the frozen "
                         "cortex dreams situations around the day's tellings, answers them with the facts in context; the adapters "
                         "are rebuilt each night to answer so with no context; brain/dream_nights.py). With the hippocampus-off "
                         f"arm and --uu, the first {E5_N} UU turns are also asked on a bank-deleted copy (E5, not judged); "
                         "default off = run and JSON unchanged")
    ap.add_argument("--keep-cp-copies", action="store_true",
                    help="copy the slept trunk to <homes>/cp<day> at each checkpoint (S0 reads them); default off")
    ap.add_argument("--uu", default=None, metavar="PATH|DIR|auto",
                    help="UU probes (uncued use / intrusion / invention; _scratch_uu/SPEC.md): after each arm's standard pass ask that "
                         "checkpoint's UU + control + cued-twin turns the same way, replies under cp[<cp>]['uu'][<arm>] "
                         "('auto' = <life dir>/uu/<life_id>.uu.json; default off = JSON unchanged)")
    return ap


def main(argv=None, cortex=None):
    a = build_parser().parse_args(argv)
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    bad = [x for x in arms if x not in ARM_LIST and not (a.carry_state and x in CARRY_ARMS) and not (a.morning_gist and x in GIST_ARMS)
           and not (a.remind_every_turn and x in REMIND_ARMS)]
    if bad:
        raise SystemExit(f"unknown arm(s) {bad}; arms: {', '.join(ARM_LIST)}")
    kw = json.loads(a.brain_kw) if a.brain_kw else {}
    if a.stack_off:
        kw = stack_off(kw)
    L = load_life(a.life)
    U = load_uu(uu_path(a.uu, a.life, L), L) if a.uu else None
    homes = a.homes or f"brain_data/_ll_{L['life_id']}_s{a.seed}"
    t0 = time.time()
    if cortex is None:
        from brain.cortex import Cortex, resolve_model
        cortex = Cortex(model_path=resolve_model(a.model), device=a.device, cuda_precision=a.cuda_precision)
    load_s = round(time.time() - t0, 1)
    res = run(cortex, L, a.seed, homes, a.out, tuple(arms), kw, a.device, a.max_days, a.smoke_fill, load_s, night_log=a.night_log, uu=U, carry=a.carry_state,
              **({"gist": True} if a.morning_gist else {}), **({"remind": a.remind_every_turn} if a.remind_every_turn else {}),
              **({"dream": a.dream_nights} if a.dream_nights else {}), **({"keep_cp": True} if a.keep_cp_copies else {}))
    h = res["headline"]
    t = res["timing"]
    print(f"wrote {a.out}.json and {a.out}.md; LL-R {h['LL_R']} LL-E {h['LL_E']} gate {h['gate']}; "
          f"{t['lived_min_per_day']} min/day lived (live {t['live_s_mean']} s + night {t['night_s_mean']} s), "
          f"probes {t['probe_total_s']} s, total {t['total_s']} s")
    return res


if __name__ == "__main__":
    main(sys.argv[1:])
