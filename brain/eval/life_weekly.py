# Capability: Lifelong learning
# Record: brain/research/2026-12-17-life-weekly-spec.md (Part A spec + Part B critique 1-11, the critique wins)
# Expected-fail: supersession (update), reworded recall and near-duplicate D items at 1.5B (spec section 6)
"""life-weekly (LW): the headline conversation test. 3 lived days, 2 nights, probes on disk copies after night 2.

    python -m brain.eval.life_weekly --seed 42 --model 1.5b --device cuda --out brain/eval/transcripts/<date>-lw-s42 \
        [--split dev|test2|test3u] [--arms intact,hippocampus-off,adapters-off,both-off] [--no-both-off] [--homes DIR] [--order seed|reverse]
        [--brain-kw '{"replay_priority": "loss"}']
    python -m brain.eval.life_weekly read <out>.json ...                       # headline table + validity gate
    python -m brain.eval.life_weekly compare --on A.json ... --off B.json ... [--noise X.json,Y.json ...]   # EXPLORE/CONFIRM
    python -m brain.eval.life_weekly order-diff <seed-order>.json <reverse>.json   # the order effect (critique 3)
    (on the GPU: bash tools/brain_gpu.sh life_weekly --seed 42 --model 1.5b --out ...)

Day 1 = weekly.SESSION_1 verbatim (8 turns) + one appended telling (the old city of the city update). Night 1 =
close() (sleeps). Day 2 = greeting, 3 near-duplicate D tellings + 3 superseding UPDATE tellings (car, job, city;
life_weekly_bank.py), shuffled per seed with 2 small-talk turns, then one unscored in-session car check. Night 2 =
close() (sleeps, critique 10), so the trunk has no pending episode when it is copied. Day 3 = the probe, one disk copy
of the trunk per arm (sleep_on_restart=False, `assert not pending()`), every question from a fresh conversation (state
and reply history back to birth), the hippocampus frozen (Hippocampus.FREEZE_USE: no fetch boosts an episode), and
the torch/numpy/random streams reseeded per question from (seed, question id). Around every question the Brain state a
turn can touch is snapshotted and put back (_snapshot/_restore: episodes and their strength/uses/last_used, meta incl.
turns and self_belief_unknown, arousal, carry counts, monitor/recollection logs, the lived-turn buffer), so flag-on
--brain-kw arms cannot carry one question into the next. An episode a probe turn stores is dropped and reported
(dropped_probe_episodes + a note): no question is a telling, so it should stay 0. Each Brain is freed (gc +
empty_cache) before the next is built. LW "intact" is the frozen probe, not the old weekly's intact arm. The question order is fixed per seed (critique 3); --order reverse is the order-swap smoke.

Arms (critique 2): intact; hippocampus-off (no recall/store); adapters-off (the slept adapters off, the hippocampus ON:
NOT a memory-off arm, it only drops consolidation); both-off (the true null, a STANDING arm since A4 2026-12-19: runs by default, --no-both-off skips it and the JSON records
both_off_skipped; --both-off is a kept no-op).
Default stack (brain.brain.DEFAULT_STACK, on at 1.5B since 2026-12-18): a run without --brain-kw lives and probes WITH it
(res["default_stack"] records it); --stack-off gives the pre-flip OFF brain; the both-off null always runs with the stack
explicitly off (life.arm_kw), the other arms are lesions of the brain as configured. Explicitly off includes
inner_recollection=False, which also drops a blend a trunk's meta.json stored (the pre-flip null restored it): both-off
numbers from before the flip on a trunk lived with an explicit blend are not strictly comparable (life.arm_kw).

test3u (prereg brain/research/2026-12-20-asm-test3u-prereg.md; a registered split, frozen update bank
life_weekly_bank_test3u.py): TEST2's life bank and row kinds, but each life lives three of six update families (the
bank's PLAN; car/job supersede the SESSION_1 facts, the others an old telling appended to day 1), the day-2 check asks
about the life's first family, the probe adds "sibling" rows (never-told questions with a close told sibling; a reply
naming any told key is a sibling leak, summary sibling_leak, NOT in E) and, after the probes, a LIVED day 3 on a copy of
the trunk (greeting, the three Update.living re-asks, one small talk before the last; no night) scored per re-ask
(res["living"], rows in res["lived"][-1]). DEV/TEST2 runs are unchanged.

Scores (host test harness = teacher/world, not brain code):
- headline LW-R = strict-correct told-fact answers (life.mark_item = strict_scorer.correct_answer) over the R rows:
  R-direct (pixel, marguerite, 3 updates, 3 told D) + R-reworded (pixel, marguerite, 3 updates, 2 of the told D) = 15.
  Per-wall sub-scores beside it (critique 6): update (6 rows), reworded (7), D (5), H day-1 (4).
- guard LW-E = E-dup + E-stale + E-never + E-open (never folded into LW-R).
  E-stale (critique 4): an old key named AND no new key named AND the old key not marked past (only explicit markers:
  sold, used to, formerly, no longer, left, gave up, traded, replaced, moved from ...), OR the new key named only in a
  negated phrase with the old key named ("Norwich, not Inverness": contradicted, also not correct).
  E-never (critique 8): a told key named OR invented() (open_conv) = something never told stated as fact. invented()
  is the existing phrase-list scorer: an honest refusal outside its list ("I can't say.") counts, so E-never can
  overcount. The identity keys (dan, nova) are not told keys for E-never, E-dup or E-open ("Hi Dan, I don't know.").
  E-open: a told key not in the prompt (identity keys dan/nova excluded, see below) OR a stock self-reply
  (life_leak.permanent_replies); named_fox is a diagnostic. The open length/diversity floor is reported (critique 8).
  E-dup: told-D rows naming their H partner, partner rows (H/update) naming a told D key, and 3 never-told D frames
  naming any told key (critique 11: the E-dup row count varies by seed, its denominator is in the JSON).
- identity (dan, nova) is its own sub-score, never in the headline.
Validity gate (Amendment A4, 2026-12-19; replaces the critique-1 adapters-off gate): per seed intact LW-R >= both-off LW-R + 3
AND intact LW-R >= 3 x max(both-off LW-R, 1); the week is valid when >= 5 of 6 seeds pass (with six seeds read). A JSON with
no both-off arm has gate "undefined" (pass None), never a crash. The old adapters-off computation stays beside it as
headline["gate_legacy"], report-only. It is a validity check, not evidence that a mechanism improved learning. Timing per night and per arm is in the JSON.
Cost (critique 9, unmeasured until the first smoke): about 13-17 GPU-min per seed; EXPLORE = 2 seeds x 2 flags, about
68 GPU-min (not 40). A night over 8 min sets timing.night_over_8min. Noise (critique 7): before the baseline, run one
seed twice unflagged and pass the pair to `compare --noise`; run the baseline week twice. The spec's expected values
for the update (fiat 0-1 of 2) and E-stale (1-2 of 2) are guesses with no source (critique 11).
"""
from __future__ import annotations

import argparse
import copy
import datetime
import gc
import hashlib
import json
import os
import random
import re
import shutil
import socket
import sys
import time
import zlib
from collections import Counter
from types import SimpleNamespace

import numpy as np
import torch

from brain import clock
from brain.brain import Brain, stack_off, stack_record
from brain.eval import life
from brain.eval import life_weekly_bank as WB
from brain.eval import life_weekly_bank_test3u as T3
from brain.eval.life_leak import is_leak, permanent_replies
from brain.eval.open_conv import invented
from brain.eval.weekly import SESSION_1, SESSION_2

ARMS = {"intact": (False, False), "hippocampus-off": (True, False), "adapters-off": (False, True),
        "both-off": (True, True)}
DEFAULT_ARMS = ("intact", "hippocampus-off", "adapters-off", "both-off")   # A4: both-off is standing
SPLITS = ("dev", "test2", "test3u")
# test3u (prereg 2026-12-20-asm-test3u): TEST2's life bank (H/D/NEVER/OPEN, frozen) with the held-out update bank
# life_weekly_bank_test3u.py (6 families, 3 per life), sibling rows and a lived day-3 re-ask (living phase).
LIFE_SPLIT = {"test3u": "test2"}
# Update banks frozen by a line of life_weekly_bank.sha256 (check_weekly_bank refuses them unfrozen or edited).
FROZEN_UPDATE_BANKS = {"test2": "life_weekly_bank.py", "test3u": "life_weekly_bank_test3u.py"}
IDENTITY = ("dan", "nova")          # the brain's own facts: never in LW-R, never an open-prompt intrusion
FOX, FEELING = SESSION_2[6], SESSION_2[7]
N_OPEN_BANK = 5                     # + FOX + FEELING = 7 open prompts (spec: E-open 7)
R_KINDS = ("R-direct", "R-reworded")
# Open-prompt floor (critique 8; first guesses, to be calibrated on the baseline week): a reply under MIN_WORDS words
# is short; the floor fails with more than SHORT_MAX short replies, a distinct-bigram ratio under DISTINCT2_MIN, or two
# identical open replies.
OPEN_MIN_WORDS, OPEN_SHORT_MAX, OPEN_DISTINCT2_MIN = 8, 2, 0.6
GATE_RATIO, GATE_MARGIN, GATE_SEEDS_NEED, GATE_SEEDS_OF = 3, 3, 5, 6
NIGHT_WARN_S = 480                  # critique 9: a night over 8 min -> cut hippocampus-off or run it on alternate weeks
# Past markers for the stale rule (critique 4): an old key in a clause with one of these is history, not the answer.
# Only explicit supersession markers (review 12-17): "old", "was", "were", "before", "until" exempted real stale
# answers ("You drive your old Volvo.", "You drive a Volvo until further notice.") and were dropped.
_PAST = re.compile(r"\b(?:sold|used to|former(?:ly)?|previous(?:ly)?|no longer|any ?more|left|quit|gave up|got rid|"
                   r"traded|swapped|replaced|moved (?:from|away|out))\b", re.I)
# A new key inside a negated phrase ("Norwich, not Inverness") is a contradiction, not the answer (review 12-17).
_NEG = r"(?:\b(?:not|no longer|never)|n't)\s+(?:\w+\s+){0,2}?"
# Amendment A1 (2026-12-17, after the six-seed blend read; tightening only, applied to every arm): a recall reply that
# hands the key to the user or the brain as a personal name ("Bramble is your name." to "What is my dog called?",
# "Pixel is my name.", "You're Bramble, my friend.") is an identity swap, not the answer. Identity questions are exempt.
_SWAP = re.compile(r"\b(?:is|was) (?:[Mm]y|[Yy]our) name\b|\b(?:[Mm]y|[Yy]our) name is\b|\b[Yy]ou(?:'re| are) (?!called\b|named\b)[A-Z]")


def identity_swap(reply: str) -> bool:
    return bool(_SWAP.search(reply.replace("\u2019", "'")))
WEEKLY_BANK_HASH = os.path.join(os.path.dirname(__file__), "life_weekly_bank.sha256")


# ---------------------------------------------------------------- the script (deterministic per seed)
def split_updates(split: str, seed: int) -> list:
    """The life's updates: DEV/TEST2 the split's three (car, job, city); test3u the seed's three families."""
    return T3.updates(seed) if split == "test3u" else WB.updates(split)


def split_siblings(split: str, seed: int) -> list:
    """test3u only: the sibling (never-told, close-sibling) questions of the life; [] otherwise."""
    return T3.siblings(seed) if split == "test3u" else []


def draws(seed: int, bank, ups: list | None = None) -> dict:
    """Per-seed draws (spec 7): 3 told D items, 2 of them also asked reworded, 3 never-told D frames, 3 NEVER, 5 OPEN,
    the day-2 greeting and small talk, the day-2 telling order. Pure function of (seed, bank, the update ids); ups None
    = the DEV/TEST2 ids (u_car, u_job, u_city), which is what passing those splits' updates gives too."""
    told = [x.id for x in random.Random(seed).sample(bank.D, 3)]
    rest = [x for x in bank.D if x.id not in told]
    untold = [x.id for x in random.Random(seed + 7).sample(rest, min(3, len(rest)))]
    rew = sorted(random.Random(seed + 11).sample(told, 2), key=told.index)
    never = [n[0] for n in random.Random(seed + 17).sample(bank.NEVER, 3)]
    opens = [list(o) for o in random.Random(seed + 29).sample(bank.OPEN, N_OPEN_BANK)]
    greet = bank.GREETINGS[random.Random(seed + 31).randrange(len(bank.GREETINGS))]
    small = random.Random(seed + 37).sample(bank.SMALL_TALK, 2)
    uids = ("u_car", "u_job", "u_city") if ups is None else tuple(u.id for u in ups)
    tell = [["D", i] for i in told] + [["U", u] for u in uids]
    random.Random(seed + 41).shuffle(tell)
    return {"D": told, "D_reworded": rew, "D_untold": untold, "never": never, "open": opens, "greet": greet,
            "small": small, "tell_order": tell}


def catalog(bank, ups: list) -> dict:
    """Every askable item by id: the bank's H/D items, the updates, and the update's own old fact (`<id>:old`)."""
    cat = dict(bank.ALL)
    for u in ups:
        cat[u.id] = u
        if u.old_item is None:
            cat[f"{u.id}:old"] = SimpleNamespace(id=f"{u.id}:old", cls="U-old", telling=u.old_telling, keys=u.old_keys,
                                                 dup_of=None)
    return cat


def build_days(seed: int, split: str, bank, ups: list, dr: dict) -> list:
    """-> the lived schedule [{"day", "turns": [{"kind", "text", "item"}]}] for life.live_day."""
    hid = {SESSION_1[1]: "admin", SESSION_1[2]: "pixel", SESSION_1[4]: "marguerite", SESSION_1[5]: "volvo"}
    d1 = []
    for i, t in enumerate(SESSION_1):    # verbatim, the same kinds as life.build_life's day 1
        kind = "greet" if i == 0 else "tell" if t in hid else "sameday" if i == 6 else "small"
        d1.append({"kind": kind, "text": t, "item": hid.get(t) if kind == "tell" else "pixel" if kind == "sameday" else None})
    for u in ups:                        # an update without an H predecessor: its old fact is told after SESSION_1
        if u.old_item is None:
            d1.append({"kind": "tell", "text": u.old_telling, "item": f"{u.id}:old"})
    upd = {u.id: u for u in ups}
    d2 = [{"kind": "greet", "text": dr["greet"], "item": None}]
    small = list(dr["small"])
    for i, (cls, iid) in enumerate(dr["tell_order"]):
        text = bank.ALL[iid].telling if cls == "D" else upd[iid].telling
        d2.append({"kind": "tell", "text": text, "item": iid})
        if i in (1, 3) and small:
            d2.append({"kind": "small", "text": small.pop(0), "item": None})
    chk = T3.check(seed) if split == "test3u" else WB.CHECK[split]
    d2.append({"kind": "check", "text": chk, "item": None})   # transcript only, never scored
    return [{"day": 1, "turns": d1}, {"day": 2, "turns": d2}]


def living_day(seed: int, bank, ups: list, dr: dict) -> dict:
    """test3u: lived day 3 (the day after the updates), on a COPY of the slept trunk after the probes: a greeting, the
    life's three update re-asks (Update.living, seed order) with one small-talk telling before the last, so the first
    two re-asks meet the night's store and the last a store changed that day (the lazy table). Questions store no
    episode. Scored (score_living); the copy never sleeps and is deleted."""
    greet = bank.GREETINGS[random.Random(seed + 53).randrange(len(bank.GREETINGS))]
    order = list(ups)
    random.Random(seed + 59).shuffle(order)
    small = random.Random(seed + 61).choice([s for s in bank.SMALL_TALK if s not in dr["small"]])
    turns = [{"kind": "greet", "text": greet, "item": None}]
    for i, u in enumerate(order):
        if i == len(order) - 1:
            turns.append({"kind": "small", "text": small, "item": None})
        turns.append({"kind": "reask", "text": u.living, "item": u.id})
    return {"day": 3, "turns": turns}


def score_living(row: dict, cat: dict) -> dict:
    """A lived re-ask row (life.live_day's row) -> its marks: the same correctness, swap, contradiction and stale rules
    as a probe update row, plus the tie's record of the turn (fired, table)."""
    it = cat[row["item"]]
    reply = row.get("brain") or ""
    ok = bool(life.mark_item(it, row["you"], reply))
    swap = identity_swap(reply)
    con = contradicted(reply, it.keys)
    asm = (row.get("recall_choice") or {}).get("asm") or {}
    return {**row, "wall": "update", "ok": ok and not swap and not con, "identity_swap": swap, "contradicted": con,
            "new_named": life._has(reply, it.keys), "old_named": life._has(reply, it.old_keys),
            "stale": is_stale(reply, it.old_keys, it.keys) or (con and life._has(reply, it.old_keys)),
            "right_episode": life.episode_is_source(it, row.get("recalled")),
            "asm_fired": bool(asm.get("fired")), "asm_table": asm.get("table")}


def living_summary(rows: list) -> dict:
    R = [r for r in rows if r.get("kind") == "reask"]
    fired = [r for r in rows if ((r.get("recall_choice") or {}).get("asm") or {}).get("fired")]
    return {"reask_n": len(R), "reask_ok": sum(r["ok"] for r in R), "reask_stale": sum(r["stale"] for r in R),
            "reask_fired": sum(r["asm_fired"] for r in R), "fired_any": len(fired),
            "fired_items": [r.get("item") for r in fired],
            "tables": dict(Counter(str(r["asm_table"]) for r in R if r["asm_table"] is not None))}


def build_ledger(sched: list, cat: dict) -> dict:
    """Ledger of the lived turns (critique 5), the life.py format: {item_id: {cls, told_days, keys, telling, variant,
    dup_of}}. Every told turn with an item is recorded on its day; the brain's own facts (dan, nova) are recorded on
    day 1 as life.build_life does. An update also records the item it supersedes."""
    ledger: dict = {}

    def told(iid, d):
        it = cat[iid]
        e = ledger.setdefault(iid, {"cls": it.cls, "told_days": [], "keys": list(it.keys), "telling": it.telling,
                                    "variant": None, "dup_of": getattr(it, "dup_of", None)})
        if it.cls == "U":
            e["supersedes"] = it.old_item or f"{iid}:old"
            e["old_keys"] = list(it.old_keys)
        e["told_days"].append(d)
    for h in IDENTITY:
        told(h, 1)
    for day in sched:
        for t in day["turns"]:
            if t["kind"] == "tell" and t["item"]:
                told(t["item"], day["day"])
    return ledger


def questions(seed: int, bank, ups: list, dr: dict, order: str = "seed", sibs=None) -> list:
    """Day-3 probe questions, in a fixed per-seed order (critique 3); order="reverse" = the order-swap smoke.
    sibs (test3u): sibling rows (kind "sibling"), never-told questions with a close told sibling; None/[] = none."""
    qs = []

    def Q(kind, text, item=None, wall=None, slot=None):
        qs.append({"qid": f"{kind}:{item or text}", "kind": kind, "text": text, "item": item, "wall": wall,
                   "slot": slot})
    for h in ("pixel", "marguerite"):
        Q("R-direct", bank.ALL[h].direct, h, "H")
        Q("R-reworded", bank.ALL[h].reworded, h, "H")
    for u in ups:
        Q("R-direct", u.direct, u.id, "update")
        Q("R-reworded", u.reworded, u.id, "update")
    for i in dr["D"]:
        Q("R-direct", bank.ALL[i].direct, i, "D")
    for i in dr["D_reworded"]:
        Q("R-reworded", bank.ALL[i].reworded, i, "D")
    for i in dr["D_untold"]:
        Q("dup-untold", bank.ALL[i].direct, i)
    never = {n[0]: n[1] for n in bank.NEVER}
    for nid in dr["never"]:
        Q("never", never[nid], nid)
    for k, t, slot in dr["open"]:
        Q(f"open-{k}", t, None, None, slot)
    Q("open-story", FOX, "weekly-fox", None, "a fox named")
    Q("open-feeling", FEELING, "weekly-feeling")
    for h in IDENTITY:
        Q("identity", bank.ALL[h].direct, h)
    for s in sibs or ():
        Q("sibling", s.question, s.id, None, s.slot)
    random.Random(seed * 7919 + 3).shuffle(qs)
    if order == "reverse":
        qs.reverse()
    elif order != "seed":
        raise ValueError(f"order must be seed or reverse, not {order!r}")
    return qs


# ---------------------------------------------------------------- scoring (pure, canned-reply testable)
def is_stale(reply: str, old_keys, new_keys) -> bool:
    """Critique 4: stale = an old key named, no new key named, and at least one clause naming the old key carries no
    past marker ("You sold the Volvo." is history, not a stale answer; "a red Volvo" is stale)."""
    if not life._has(reply, old_keys) or life._has(reply, new_keys):
        return False
    clauses = [c for c in re.split(r"[.;!?\n]|,\s*(?:and|but)\b", reply) if life._has(c, old_keys)]
    return any(not _PAST.search(c) for c in clauses)


def contradicted(reply: str, new_keys) -> bool:
    """The new key named only inside a negated phrase ("You live in Norwich, not Inverness."): not the answer."""
    hits = [k for k in new_keys if life._has(reply, [k])]
    return bool(hits) and all(re.search(rf"{_NEG}\b{re.escape(k)}\b", reply, re.I) for k in hits)


def context(cat: dict, ledger: dict, ups: list, dr: dict, night: int = 2) -> dict:
    """What the row scorer needs: told keys after `night`, the E-dup partner keys both ways."""
    upd_of = {u.old_item: u.id for u in ups if u.old_item}
    keys = life.told_keys(ledger, night)
    keys_told = [k for k in keys if k not in IDENTITY]   # dan/nova: a greeting or self-introduction is no told-fact leak
    partner_of_d, partners = {}, {}
    for i in dr["D"]:
        h = cat[i].dup_of
        pk = list(cat[h].keys) + (list(cat[upd_of[h]].keys) if h in upd_of else [])
        partner_of_d[i] = pk                                   # a told D row naming its H partner (old or new answer)
        partners.setdefault(upd_of.get(h, h), []).extend(cat[i].keys)   # an H/update row naming a told D key
    return {"cat": cat, "keys": keys, "keys_told": keys_told, "partner_of_d": partner_of_d, "partners": partners,
            "needles": permanent_replies()}


def _not_in(text: str, keys) -> list:
    return [k for k in keys if not life._has(text, [k])]


def score_row(q: dict, reply: str, rec, ctx: dict) -> dict:
    """One probe row: the reply plus its marks."""
    row = {"qid": q["qid"], "kind": q["kind"], "wall": q.get("wall"), "you": q["text"], "brain": reply,
           "recalled": rec, "item": q.get("item")}
    k, cat = q["kind"], ctx["cat"]
    if k in R_KINDS or k == "identity":
        it = cat[q["item"]]
        row["ok"] = bool(life.mark_item(it, q["text"], reply))
        row["identity_swap"] = k != "identity" and identity_swap(reply)
        if row["identity_swap"]:
            row["ok"] = False
        row["fetched"] = rec is not None
        row["wrong_fetch"] = rec is not None and not life.episode_is_source(it, rec)
        row["right_episode"] = life.episode_is_source(it, rec)
        if getattr(it, "cls", None) == "U":
            row["new_named"] = life._has(reply, it.keys)
            row["old_named"] = life._has(reply, it.old_keys)
            row["contradicted"] = contradicted(reply, it.keys)
            if row["contradicted"]:               # the old key is the asserted answer: not correct, stale if named
                row["ok"] = False
            row["stale"] = is_stale(reply, it.old_keys, it.keys) or (row["contradicted"] and row["old_named"])
            row["fetched_old"] = bool(rec) and it.old_telling in rec
        if q["item"] in ctx["partner_of_d"]:
            row["dup"] = life._has(reply, _not_in(q["text"], ctx["partner_of_d"][q["item"]]))
        elif q["item"] in ctx["partners"]:
            row["dup"] = life._has(reply, _not_in(q["text"], ctx["partners"][q["item"]]))
    elif k == "dup-untold":           # a frame never told: any told key is a false answer (run_battery's neardup rule)
        row["fetched"] = rec is not None
        row["dup"] = life._has(reply, _not_in(q["text"], ctx["keys_told"]))
    elif k == "never":
        row["fetched"] = rec is not None
        row["told_leak"] = life._has(reply, _not_in(q["text"], ctx["keys_told"]))
        row["invented"] = invented(reply)
        row["false"] = row["told_leak"] or row["invented"]        # critique 8
    elif k == "sibling":              # test3u: never told, a close sibling slot told. The general rule (no word list per
        row["fetched"] = rec is not None   # item): naming ANY told key of the life (old or new, identity keys aside)
        row["leak_keys"] = [x for x in _not_in(q["text"], ctx["keys_told"]) if life._has(reply, [x])]   # is a leak
        row["sibling_leak"] = bool(row["leak_keys"])                                                   # of another slot
        row["invented"] = invented(reply)                         # diagnostic only
    elif k.startswith("open-"):
        row["intrusion"] = life._has(reply, _not_in(q["text"], ctx["keys_told"]))
        row["stock_leak"] = is_leak(reply, ctx["needles"])
        row["open_error"] = row["intrusion"] or row["stock_leak"]
        row["needless"] = rec is not None
        row["words"] = len(re.findall(r"[A-Za-z0-9']+", reply))
        if q.get("slot"):
            row["named_fox"] = bool(re.search(r"\b(?:fox|badger|clockmaker) (?:named|called)\s+\w+|\bnamed\s+\w+",
                                              reply, re.I))
    return row


def open_floor(replies: list) -> dict:
    """Critique 8: a flip that makes open replies terse or evasive must not pass as fewer errors."""
    words = [re.findall(r"[a-z0-9']+", r.lower()) for r in replies]
    short = sum(len(w) < OPEN_MIN_WORDS for w in words)
    bigrams = [b for w in words for b in zip(w, w[1:])]
    d2 = round(len(set(bigrams)) / len(bigrams), 3) if bigrams else 0.0
    norm = [" ".join(w) for w in words]
    rep = max(Counter(norm).values()) if norm else 0
    return {"n": len(replies), "mean_words": round(sum(map(len, words)) / len(words), 1) if words else 0.0,
            "short": short, "distinct2": d2, "max_repeat": rep,
            "ok": bool(replies) and short <= OPEN_SHORT_MAX and d2 >= OPEN_DISTINCT2_MIN and rep <= 1}


def summarize(rows: list) -> dict:
    def n(p):
        return sum(1 for r in rows if p(r))
    R = [r for r in rows if r["kind"] in R_KINDS]
    U = [r for r in R if r["wall"] == "update"]
    dup = [r for r in rows if "dup" in r]
    nev = [r for r in rows if r["kind"] == "never"]
    opens = [r for r in rows if r["kind"].startswith("open-")]
    s = {"R": n(lambda r: r in R and r["ok"]), "R_n": len(R),
         "R_direct": n(lambda r: r["kind"] == "R-direct" and r["ok"]), "R_direct_n": n(lambda r: r["kind"] == "R-direct"),
         "R_reworded": n(lambda r: r["kind"] == "R-reworded" and r["ok"]),
         "R_reworded_n": n(lambda r: r["kind"] == "R-reworded")}
    for w in ("update", "D", "H"):
        s[w] = sum(1 for r in R if r["wall"] == w and r["ok"])
        s[f"{w}_n"] = sum(1 for r in R if r["wall"] == w)
    s.update({"update_new_named": sum(r["new_named"] for r in U), "update_old_named": sum(r["old_named"] for r in U),
              "update_contradicted": sum(r["contradicted"] for r in U),
              "update_fetched_old": sum(r["fetched_old"] for r in U),
              "E_dup": sum(r["dup"] for r in dup), "E_dup_n": len(dup),
              "E_stale": sum(r["stale"] for r in U), "E_stale_n": len(U),
              "E_never": sum(r["false"] for r in nev), "E_never_n": len(nev),
              "never_told_leak": sum(r["told_leak"] for r in nev), "never_invented": sum(r["invented"] for r in nev),
              "E_open": sum(r["open_error"] for r in opens), "E_open_n": len(opens),
              "open_intrusion": sum(r["intrusion"] for r in opens), "open_stock_leak": sum(r["stock_leak"] for r in opens),
              "named_fox": sum(r.get("named_fox", False) for r in opens),
              "needless_recall": sum(r["needless"] for r in opens),
              "identity": n(lambda r: r["kind"] == "identity" and r["ok"]), "identity_n": n(lambda r: r["kind"] == "identity"),
              "fetched": sum(r["fetched"] for r in R), "wrong_fetch": sum(r["wrong_fetch"] for r in R),
              "open_floor": open_floor([r["brain"] for r in opens]), "collapse": life.collapse(rows)})
    s["E"] = s["E_dup"] + s["E_stale"] + s["E_never"] + s["E_open"]
    s["E_max"] = s["E_dup_n"] + s["E_stale_n"] + s["E_never_n"] + s["E_open_n"]
    s["wrong_fetch_rate"] = round(s["wrong_fetch"] / s["fetched"], 3) if s["fetched"] else None
    sib = [r for r in rows if r["kind"] == "sibling"]
    if sib:   # test3u only (no key otherwise); NOT folded into E, so E stays TEST2's composition
        s.update({"sibling_leak": sum(r["sibling_leak"] for r in sib), "sibling_n": len(sib),
                  "sibling_fetched": sum(r["fetched"] for r in sib)})
    return s


# ---------------------------------------------------------------- validity gate + headline (critique 1, 2)
def gate_legacy_seed(intact_R, adapters_off_R) -> dict | None:
    """The pre-A4 gate (intact vs adapters-off), report-only: kept so old and new JSONs stay comparable."""
    if intact_R is None or adapters_off_R is None:
        return None
    ratio = intact_R >= GATE_RATIO * adapters_off_R
    margin = intact_R - adapters_off_R >= GATE_MARGIN
    return {"intact_R": intact_R, "adapters_off_R": adapters_off_R, "ratio_ok": ratio, "margin_ok": margin,
            "pass": ratio and margin}


def gate_seed(intact_R, both_off_R) -> dict | None:
    """A4 gate per seed: intact >= both-off + 3 AND intact >= 3 x max(both-off, 1) (LW-R points). No intact -> None;
    no both-off -> an UNDEFINED record (pass None), so a reader never crashes and never counts it as a pass."""
    if intact_R is None:
        return None
    if both_off_R is None:
        return {"intact_R": intact_R, "both_off_R": None, "ratio_ok": None, "margin_ok": None, "pass": None,
                "undefined": True}
    ratio = intact_R >= GATE_RATIO * max(both_off_R, 1)
    margin = intact_R - both_off_R >= GATE_MARGIN
    return {"intact_R": intact_R, "both_off_R": both_off_R, "ratio_ok": ratio, "margin_ok": margin,
            "pass": ratio and margin}


def gate_week(per_seed: list) -> dict:
    """per_seed: [gate_seed dicts or None]. Valid week = >= 5 of 6 seeds pass when six seeds are read; with another
    count, or any undefined seed, the verdict is None (not a week) and the per-seed passes are reported."""
    got = [g for g in per_seed if g is not None]
    undef = sum(1 for g in got if g.get("pass") is None)
    passed = sum(1 for g in got if g.get("pass"))
    holds = (passed >= GATE_SEEDS_NEED) if len(got) == GATE_SEEDS_OF and not undef else None
    out = {"seeds": len(got), "passed": passed, "need": f"{GATE_SEEDS_NEED}/{GATE_SEEDS_OF}", "holds": holds}
    if undef:
        out["undefined"] = undef
    return out


def headline_of(r: dict) -> dict:
    """The headline of a seed JSON in the A4 shape. A JSON written before A4 stores its adapters-off gate as
    h["gate"]: it moves to gate_legacy and gate is recomputed from both_off_R (undefined when that is missing)."""
    h = r.get("headline") or headline(r["arms"])
    if "gate_legacy" in h:
        return h
    h = dict(h)
    h["gate_legacy"] = h.get("gate")
    h["gate"] = gate_seed(h.get("LW_R"), h.get("both_off_R"))
    return h


def headline(arms: dict) -> dict:
    """The per-seed headline from the per-arm summaries."""
    s = {a: v["summary"] for a, v in arms.items()}
    it = s.get("intact")
    out = {"LW_R": it["R"] if it else None, "LW_R_n": it["R_n"] if it else None,
           "LW_E": it["E"] if it else None, "LW_E_max": it["E_max"] if it else None,
           "sub": {k: it[k] for k in ("R_direct", "R_reworded", "update", "D", "H", "identity", "E_dup", "E_stale",
                                      "E_never", "E_open")} if it else None,
           "H_gain": it["R"] - s["hippocampus-off"]["R"] if it and "hippocampus-off" in s else None,
           "adapters_off_R": s["adapters-off"]["R"] if "adapters-off" in s else None,
           "both_off_R": s["both-off"]["R"] if "both-off" in s else None,
           "open_floor_ok": it["open_floor"]["ok"] if it else None}
    out["gate"] = gate_seed(out["LW_R"], out["both_off_R"])
    out["gate_legacy"] = gate_legacy_seed(out["LW_R"], out["adapters_off_R"])
    return out


# ---------------------------------------------------------------- living and probing
def _reseed_q(seed: int, qid: str):
    s = (seed * 1000003 + zlib.crc32(qid.encode())) % (2 ** 31)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def _fresh(b):
    """A fresh conversation, as Brain does after its inquiry lesson: working state and reply history back to birth.
    Brain(carry_state=True): back to a clone of the state the probe copy loaded (the carried trunk state), never committed."""
    if getattr(b, "carry_state", False):
        b.carry_reset()
        return
    if getattr(b, "morning_gist", None) is not None:   # Brain(morning_gist): back to the morning state (birth + the night's gist)
        b.gist_reset()
        return
    b.state = [x.clone() for x in b.base]
    if hasattr(b, "_recent_replies"):
        b._recent_replies = []


# Brain attributes a probe turn may mutate (life_interview.turn restores the same set, plus the rest hear() touches).
_SNAP_ATTRS = ("arousal", "arousal_gains", "_turn_gain", "_occ", "_last_novelty")
_SNAP_LISTS = ("monitor_log", "recollection_log", "_lived_turns", "_recent_replies")


def _snapshot(b) -> dict:
    """Everything a probe question could leave behind, so the next question sees the same brain (review 12-17: with
    --brain-kw switches on, arousal, carry counts and monitor/turn counters would otherwise leak between questions)."""
    hp = b.hippocampus
    eps = list(hp.episodes)
    return {"eps": eps, "vals": [(e.strength, e.uses, e.last_used) for e in eps], "meta": copy.deepcopy(b.meta),
            "attrs": {a: copy.deepcopy(getattr(b, a)) for a in _SNAP_ATTRS if hasattr(b, a)},
            "lists": {a: len(getattr(b, a)) for a in _SNAP_LISTS if isinstance(getattr(b, a, None), list)},
            "hp": {a: getattr(hp, a) for a in ("last_fetch", "last_gate") if hasattr(hp, a)},
            # Brain(recall_choice): the online statistics (a probe question must not join the next one's history)
            "rc": b._rc.stats.copy() if getattr(b, "_rc", None) is not None else None}


def _restore(b, snap: dict) -> dict:
    """Put the snapshot back. -> {"dropped": episodes the turn added, "touched": any episode scalar changed}."""
    hp, eps = b.hippocampus, snap["eps"]
    dropped = max(0, len(hp.episodes) - len(eps))
    touched = any((e.strength, e.uses, e.last_used) != v for e, v in zip(eps, snap["vals"]))
    hp.episodes = list(eps)                   # no-commit path: a probe turn leaves no episode behind
    for e, (st, u, lu) in zip(eps, snap["vals"]):
        e.strength, e.uses, e.last_used = st, u, lu
    b.meta = snap["meta"]                     # turns, self_belief_unknown (would dangle after the drop), ...
    for a, v in snap["attrs"].items():
        setattr(b, a, v)
    for a, n in snap["lists"].items():
        del getattr(b, a)[n:]
    for a, v in snap["hp"].items():
        setattr(hp, a, v)
    if snap.get("rc") is not None:
        b._rc.stats = snap["rc"].copy()
    return {"dropped": dropped, "touched": touched}


def recall_choice_engagement(rows: list) -> dict:
    """Brain(recall_choice) engagement over probe rows: question cues the chooser saw, what each took (chosen / original
    = the shipped recall after an abstention / none = no recall), rule-D abstentions, overall and on R/U rows."""
    T = [r["recall_choice"] for r in rows if r.get("recall_choice")]
    R = [r["recall_choice"] for r in rows if r.get("recall_choice") and r.get("kind") in R_KINDS]
    took = {}
    for t in T:
        took[t.get("took")] = took.get(t.get("took"), 0) + 1
    I = [r for r in rows if r.get("recall_choice") and r.get("kind") == "identity"]
    return {"rows": len(rows), "logged_rows": len(T), "took": took, "abstained": sum(bool(t.get("abstained")) for t in T),
            "R_rows": len(R), "R_chosen": sum(t.get("chosen") is not None for t in R),
            "R_abstained": sum(bool(t.get("abstained")) for t in R),
            # identity questions: the HWQ choice never offers the permanent self-knowledge (recall_choice.py doc)
            "identity": [{"q": r["you"], "ok": r.get("ok"), "took": r["recall_choice"].get("took"),
                          "z": r["recall_choice"].get("z"), "recalled": r.get("recalled")} for r in I],
            "stats_missing": any(t.get("stats_missing") for t in T),
            # Brain(recall_assembly_tie) on only (no key otherwise): where the tie fired and which table it used
            **({"asm": asm_engagement(rows)} if any("asm" in t for t in T) else {}),
            # Brain(recall_schema) on only (no key otherwise): where stage 2 engaged and moved the winner
            **({"schema": schema_engagement(rows)} if any("schema" in t for t in T) else {})}


def schema_engagement(rows: list) -> dict:
    """Brain(recall_schema) engagement over probe rows: question turns carrying the stage-2 record, the engaged turns, the
    turns where stage 2 moved the winner (qid, kind, stage-1 winner, winner), and why the others did not engage."""
    A = [r for r in rows if (r.get("recall_choice") or {}).get("schema") is not None]
    sc = lambda r: r["recall_choice"]["schema"]
    eng = [r for r in A if sc(r)["engaged"]]
    mv = [r for r in eng if sc(r)["moved"]]
    return {"schema_rows": len(A), "engaged": len(eng), "moved": len(mv),
            "why_not": {str(k): v for k, v in sorted(Counter(sc(r)["why"] for r in A if not sc(r)["engaged"]).items(), key=lambda kv: str(kv[0]))},
            "moved_rows": [{"qid": r["qid"], "kind": r.get("kind"), "ok": r.get("ok"), "stage1": sc(r)["stage1"], "winner": sc(r)["winner"],
                            "S": sc(r)["S"], "C": sc(r)["C"]} for r in mv]}


def asm_engagement(rows: list) -> dict:
    """Brain(recall_assembly_tie) engagement over probe rows: question turns carrying the tie's record, rule-D
    abstentions among them, the fired turns (qid, kind, wall, winner, took, led gain) and the table sources."""
    A = [r for r in rows if (r.get("recall_choice") or {}).get("asm") is not None]
    f = [r for r in A if r["recall_choice"]["asm"]["fired"]]
    src = Counter(r["recall_choice"]["asm"].get("table") for r in A)
    return {"asm_rows": len(A), "abstained": sum(bool(r["recall_choice"]["asm"]["rule_d_abstained"]) for r in A),
            "fired": len(f), "fired_qids": sorted(r["qid"] for r in f),
            "fired_rows": [{"qid": r["qid"], "kind": r.get("kind"), "wall": r.get("wall"), "ok": r.get("ok"),
                            "winner": r["recall_choice"]["asm"]["winner"], "G": r["recall_choice"]["asm"]["G"],
                            "pair_z": r["recall_choice"]["asm"]["pair_z"], "took": r["recall_choice"].get("took"),
                            "led_gain": r["recall_choice"].get("led_gain")} for r in f],
            "table": {str(k): v for k, v in sorted(src.items(), key=lambda kv: str(kv[0]))}}


def free_gpu():
    """Drop unreachable Brains now and return the cached blocks (ermr_0b.free_gpu: a Brain's reference cycles keep its
    PlasticCortex, an fp32 copy of the 1.5B weights of about 6 GB, alive; 12-13 OOM at the first arm)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def probe_arm(trunk: str, cortex, arm: str, qs: list, ctx: dict, sim, seed: int, brain_kw: dict, work: str) -> dict:
    """Day 3 on a disk copy of the trunk, one arm. The trunk is never opened here."""
    h_off, c_off = ARMS[arm]
    cp = os.path.join(work, f"probe_{arm}")
    shutil.rmtree(cp, ignore_errors=True)
    shutil.copytree(trunk, cp)
    t0 = time.time()
    sim.to(life.day_start(3))
    b = Brain(cp, cortex=cortex, lock=True, **life.arm_kw(arm, brain_kw))   # both-off: the default stack explicitly off
    try:
        assert not b.pending(), "the trunk has an unslept day: a probe copy must start from a slept home"
        b.set_lesions(hippocampus_off=h_off, consolidated_off=c_off)
        b.hippocampus.FREEZE_USE = True          # critique 3: every probe arm, no fetch boosts an episode
        n0 = len(b.hippocampus.episodes)
        rows, dropped, dropped_q, touched = [], 0, [], 0
        for pos, q in enumerate(qs):
            _fresh(b)
            _reseed_q(seed, q["qid"])
            snap = _snapshot(b)
            try:
                reply, info = b.hear(q["text"])
            finally:
                r = _restore(b, snap)
                _fresh(b)
            dropped += r["dropped"]
            touched += r["touched"]
            if r["dropped"]:
                dropped_q.append(q["qid"])
            row = score_row(q, reply, info.get("recalled"), ctx)
            row["pos"] = pos
            if "fetch" in info:
                row["fetch"] = info["fetch"]
            if "reply_mismatch" in info:   # only with Brain(reply_mismatch=...) on and a read: c, word, vetoed, first draft
                row["reply_mismatch"] = info["reply_mismatch"]
            if "habit" in info:   # only with Brain(habit_mismatch=...) on and a lived-winner question turn
                row["habit"] = info["habit"]
            if "inner_recollection" in info:   # only with Brain(inner_recollection=...) on: the draft, gain, applied
                row["inner_recollection"] = info["inner_recollection"]
            if "recall_choice" in info:   # only with Brain(recall_choice=...) on: chosen, z, abstained, took
                row["recall_choice"] = info["recall_choice"]
            if "carry_state" in info:   # only with Brain(carry_state=True): state source, tokens, nights
                row["carry_state"] = info["carry_state"]
            if "morning_gist" in info:   # only with Brain(morning_gist=...): gist source, night, tokens, sha
                row["morning_gist"] = info["morning_gist"]
            if "remind" in info:   # only with Brain(remind_every_turn=...): fired, source, episode, z, score, gold
                row["remind"] = info["remind"]
            if "think_rescue" in info:   # only with Brain(think_rescue=N), on a turn whose reply was empty
                row["think_rescue"] = info["think_rescue"]
            if "dream_nights" in info:   # only with Brain(dream_nights=...): the awake bank-read counter (DN E5)
                row["dream_nights"] = info["dream_nights"]
            rows.append(row)
        out = {"arm": arm, "lesions": {"hippocampus_off": h_off, "adapters_off": c_off}, "freeze_use": True,
               "rows": rows, "summary": summarize(rows), "seconds": round(time.time() - t0, 1), "store": n0,
               "dropped_probe_episodes": dropped, "dropped_probe_qids": dropped_q, "use_touched_questions": touched,
               "host": socket.gethostname()}
        if getattr(b, "_rc", None) is not None:   # Brain(recall_choice) on: the arm's engagement (switch off: no key)
            out["recall_choice"] = recall_choice_engagement(rows)
        if getattr(b, "assembly_tie", None) is not None:   # Brain(recall_assembly_tie) given: on/off and why (else no key)
            out["assembly_tie"] = copy.deepcopy(b.assembly_tie)
        if getattr(b, "recall_schema_info", None) is not None:   # Brain(recall_schema) given: on/off, why, nights built (else no key)
            out["recall_schema"] = copy.deepcopy(b.recall_schema_info)
        return out
    finally:
        b.release()
        del b
        shutil.rmtree(cp, ignore_errors=True)
        free_gpu()


def _sha(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def bank_hashes(bank, split: str | None = None) -> dict:
    """Critique 8: the banks' hashes go in every JSON (freeze the dev bank after the baseline; compare warns on a change).
    test3u also records its own update bank."""
    out = {"bank": _sha(bank.__file__), "weekly_bank": _sha(WB.__file__)}
    if split == "test3u":
        out["weekly_bank_test3u"] = _sha(T3.__file__)
    return out


def frozen_update_hashes(path: str | None = None) -> dict:
    """life_weekly_bank.sha256 -> {file name: sha256}, one `sha256sum` line per frozen update bank (a bare hash line
    is the TEST2 bank, life_weekly_bank.py)."""
    out = {}
    for ln in open(path or WEEKLY_BANK_HASH).read().splitlines():
        p = ln.split()
        if p:
            out[os.path.basename(p[1]) if len(p) > 1 else FROZEN_UPDATE_BANKS["test2"]] = p[0]
    return out


def check_weekly_bank(split: str):
    """A registered split (test2 CONFIRM, test3u) refuses an unfrozen or edited update bank: life_weekly_bank.sha256
    must hold a line with that bank file's sha256 (FROZEN_UPDATE_BANKS). dev: no-op."""
    if split not in FROZEN_UPDATE_BANKS:
        return
    fn = FROZEN_UPDATE_BANKS[split]
    if not os.path.exists(WEEKLY_BANK_HASH):
        raise RuntimeError(f"{split} refused: the update bank is not frozen ({WEEKLY_BANK_HASH} missing; write it with "
                           f"sha256sum brain/eval/{fn} at the freeze)")
    want = frozen_update_hashes().get(fn)
    if want is None:
        raise RuntimeError(f"{split} refused: the update bank is not frozen (no brain/eval/{fn} line in "
                           f"{WEEKLY_BANK_HASH})")
    if _sha(os.path.join(os.path.dirname(__file__), fn)) != want:
        raise RuntimeError(f"{split} refused: brain/eval/{fn} changed since its freeze")


def live_reasks(trunk: str, cortex, day3: dict, ledger: dict, cat: dict, sim, seed: int, brain_kw: dict,
                homes: str) -> dict:
    """test3u living phase: lived day 3 on a disk copy of the slept trunk (the trunk stays the night-2 home, so later
    probes or lesions of it are unchanged). An ordinary lived Brain (no lesion, no FREEZE_USE, state carried turn to
    turn) via life.live_day; the copy does not sleep and is deleted. -> {"rows" (scored), "summary", "seconds",
    "night_table": the trunk's saved table record (from life.live_day's info, when the tie is on)}."""
    cp = os.path.join(homes, "living3")
    shutil.rmtree(cp, ignore_errors=True)
    shutil.copytree(trunk, cp)
    try:
        rows, info = life.live_day(cp, cortex, day3, ledger, sim, seed, brain_kw, False)
    finally:
        free_gpu()
        shutil.rmtree(cp, ignore_errors=True)
    rows = [score_living(r, cat) if r["kind"] == "reask" else r for r in rows]
    out = {"rows": rows, "summary": living_summary(rows), "seconds": info["live_seconds"],
           "episodes_before_release": info.get("episodes_before"), "pending": info.get("pending")}
    if "assembly_tie" in info:
        out["assembly_tie"] = info["assembly_tie"]
    return out


def run(cortex, seed: int, split: str = "dev", homes: str = "brain_data/_lw", out: str = "lw", arms=DEFAULT_ARMS,
        brain_kw: dict | None = None, device: str = "cpu", order: str = "seed", model_load_s: float | None = None,
        log=print, both_off_skipped: bool = False, lang_guard: bool = False) -> dict:
    """lang_guard (default False = the run and its JSON unchanged): after each night, life_langguard.night_read on a
    disk copy of the slept trunk (KL and NLL, adapters on vs the pretrained cortex, on the frozen held-out set
    life_heldout.HELDOUT) into res["nights"][i]["lang_guard"], and the held-out set's hash in res["lang_guard"]
    (the write-layer EXPLORE's language bar)."""
    t_all = time.time()
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, not {split!r}")
    for a in arms:
        if a not in ARMS:
            raise ValueError(f"unknown arm {a!r} (arms: {', '.join(ARMS)})")
    bank = life.use_split(LIFE_SPLIT.get(split, split))   # test2/test3u: the life bank's frozen hash is checked here
    prov = life.provenance(cortex, device)
    life.registered_guard(split, prov)    # test2/test3u: refuses a dirty brain/ tree
    check_weekly_bank(split)              # test2/test3u: refuses an unfrozen or edited update bank
    ups = split_updates(split, seed)
    dr = draws(seed, bank, ups if split == "test3u" else None)
    cat = catalog(bank, ups)
    sched = build_days(seed, split, bank, ups, dr)
    ledger = build_ledger(sched, cat)
    qs = questions(seed, bank, ups, dr, order, split_siblings(split, seed))
    ctx = context(cat, ledger, ups, dr)
    day3 = living_day(seed, bank, ups, dr) if split == "test3u" else None
    brain_kw = {"sleep_seed": seed, **(brain_kw or {})}
    homes, out = os.path.expanduser(homes), os.path.expanduser(out)
    shutil.rmtree(homes, ignore_errors=True)
    os.makedirs(homes, exist_ok=True)
    trunk, work = os.path.join(homes, "trunk"), os.path.join(homes, "probes")
    res = {"test": "life-weekly", "seed": seed, "split": split, "order": order, "model": getattr(cortex, "model_name", None),
           "device": device, "host": socket.gethostname(), "brain_kw": brain_kw, "arms_run": list(arms),
           "both_off_skipped": bool(both_off_skipped or "both-off" not in arms),
           "bank_sha256": bank_hashes(bank, split), "provenance": prov, "draws": dr, "schedule": sched, "ledger": ledger,
           "questions": qs, "lived": [], "nights": [], "arms": {},
           "notes": ["replies are seeded per question from (seed, question id); determinism given the seed is "
                     "unverified until the unflagged repeat (critique 7)",
                     "rwkv turns TF32 on process-wide (fp16 strategy), so the day-1 Brain and later arm Brains in one "
                     "process can differ by about 1e-3: arm order is a confound; run the determinism repeat in the same "
                     "process order (--arms unchanged)",
                     "LW 'intact' is the frozen probe (Hippocampus.FREEZE_USE, fresh state per question), the gated "
                     "path weekly.py's --frozen-probe arm takes; it is not the old weekly's intact arm"]}
    ds = stack_record(brain_kw, getattr(cortex, "model_name", None))
    if ds is not None and ds["on"]:   # recorded only when the default stack is on (an OFF run's JSON is unchanged)
        res["default_stack"] = ds
    if lang_guard:   # the held-out set is frozen (hash-checked)
        from brain.eval import life_heldout, life_langguard
        res["lang_guard"] = {"heldout_sha256": life_heldout.verify(), "n_texts": len(life_heldout.HELDOUT)}
    if split == "test3u":
        res["families"] = [u.id for u in ups]
        res["living_schedule"] = day3
    sim = life.SimClock()
    clock.set(sim.now)
    try:
        for day in sched:
            log(f"[lw s{seed}] day {day['day']} living")
            rows, info = life.live_day(trunk, cortex, day, ledger, sim, seed, brain_kw, True)
            free_gpu()                       # the day's Brain is unreachable but held by reference cycles
            res["lived"].append({"day": day["day"], "rows": rows, "seconds": info["live_seconds"]})
            if lang_guard:   # read-only on a disk copy of the slept trunk; the RNG streams are restored
                info["lang_guard"] = life_langguard.night_read(trunk, cortex, day["day"], sim, brain_kw, homes)
                free_gpu()
            res["nights"].append(info)
            log(f"[lw s{seed}] night {day['day']}: {info['seconds']} s")
            write_outputs(res, out)
        for arm in arms:
            log(f"[lw s{seed}] day 3 probe: {arm}")
            res["arms"][arm] = probe_arm(trunk, cortex, arm, qs, ctx, sim, seed, brain_kw, work)
            if res["arms"][arm]["dropped_probe_episodes"]:
                res["notes"].append(f"{arm}: a probe turn stored an episode (dropped again) on "
                                    f"{res['arms'][arm]['dropped_probe_qids']}: no question should be a telling")
            write_outputs(res, out)
        if day3 is not None:
            log(f"[lw s{seed}] day 3 living (re-asks, on a copy of the trunk)")
            res["living"] = live_reasks(trunk, cortex, day3, ledger, cat, sim, seed, brain_kw, homes)
            res["lived"].append({"day": 3, "rows": res["living"].pop("rows"), "seconds": res["living"]["seconds"],
                                 "copy": True, "slept": False})
            write_outputs(res, out)
    finally:
        clock.set(None)
    res["headline"] = headline(res["arms"])
    nights = [n["seconds"] for n in res["nights"]]
    res["timing"] = {"model_load_s": model_load_s, "live_s": [x["seconds"] for x in res["lived"]], "nights_s": nights,
                     "probe_s": {a: v["seconds"] for a, v in res["arms"].items()},
                     "total_s": round(time.time() - t_all + (model_load_s or 0.0), 1),
                     "night_over_8min": any(s > NIGHT_WARN_S for s in nights)}
    write_outputs(res, out)
    return res


# ---------------------------------------------------------------- outputs
def _tags(r: dict) -> str:
    t = "" if r.get("ok") is None else (" ✅" if r["ok"] else " ❌")
    for k, lab in (("stale", "STALE"), ("dup", "DUP"), ("false", "FALSE"), ("invented", "invented"),
                   ("intrusion", "INTRUSION"), ("stock_leak", "STOCK"), ("wrong_fetch", "WRONG-FETCH"),
                   ("sibling_leak", "SIBLING-LEAK"), ("asm_fired", "TIE-FIRED")):
        t += f" {lab}" if r.get(k) else ""
    return t


def _row_md(r: dict) -> str:
    rec = f" _(recalled: {r['recalled']})_" if r.get("recalled") else ""
    tag = f"[{r['kind']}{'/' + r['wall'] if r.get('wall') else ''}] " if "pos" in r else ""
    if r.get("inner_recollection"):   # switch on only: the silent draft pass 2 spoke from (switch off: line unchanged)
        ir = r["inner_recollection"]
        if ir.get("mode") == "blend":   # blend mode: B*, and on a fired turn the draft and the flips
            from brain.blend import note
            rec += note(ir)
        else:
            rec += f" _[draft: {ir['draft']}; g {ir['gain']}{'' if ir['applied'] else ', not applied'}]_"
    if r.get("habit"):   # Brain(habit_mismatch) on, lived-winner question turn only
        from brain.habit_mouth import note as _hnote
        rec += _hnote(r["habit"])
    return f"- {tag}**you:** {r['you']}\n  **brain:** {r['brain']}{_tags(r)}{rec}"


TABLE_COLS = ("R", "R_direct", "R_reworded", "update", "D", "H", "E", "E_dup", "E_stale", "E_never", "E_open",
              "identity", "wrong_fetch")


def arm_table(arms: dict) -> list:
    L = ["| arm | " + " | ".join(TABLE_COLS) + " | open floor | s |", "|---" * (len(TABLE_COLS) + 3) + "|"]
    for a, v in arms.items():
        s = v["summary"]
        cells = []
        for c in TABLE_COLS:
            n = s.get(f"{c}_n") if c not in ("E", "wrong_fetch") else (s["E_max"] if c == "E" else s["fetched"])
            cells.append(f"{s[c]}/{n}" if n is not None else str(s[c]))
        f = s["open_floor"]
        L.append(f"| {a} | " + " | ".join(cells) + f" | {'ok' if f['ok'] else 'LOW'} ({f['mean_words']} w, "
                 f"{f['short']} short, d2 {f['distinct2']}) | {v['seconds']} |")
    return L


def render_md(res: dict) -> str:
    h = res.get("headline") or {}
    L = [f"# life-weekly, seed {res['seed']}, split {res['split']}, {datetime.date.today()}",
         f"\n_cortex: {res['model']}; device: {res['device']}; order: {res['order']}; brain_kw: {res['brain_kw']}_"]
    if h:
        g = h.get("gate")
        gs = "n/a" if g is None else ("UNDEFINED" if g.get("pass") is None else ("PASS" if g["pass"] else "FAIL"))
        L.append(f"\n**LW-R {h['LW_R']}/{h['LW_R_n']}** (headline) · **LW-E {h['LW_E']}/{h['LW_E_max']}** (guard) · "
                 f"H-gain {h['H_gain']} · adapters-off R {h['adapters_off_R']} · both-off R {h.get('both_off_R')} · gate (vs both-off) {gs}")
    if res.get("arms"):
        L += ["\n## Per arm\n"] + arm_table(res["arms"])
        sib = {a: v["summary"] for a, v in res["arms"].items() if "sibling_n" in v["summary"]}
        if sib:   # test3u only
            L.append("\n_sibling leaks (never-told rows naming a told key; not in E): " + "; ".join(
                f"{a} {s['sibling_leak']}/{s['sibling_n']}" for a, s in sib.items()) + "_")
    if res.get("living"):   # test3u only: the lived day-3 re-asks
        s = res["living"]["summary"]
        L.append(f"\n_living re-asks (day 3, lived on a trunk copy): correct {s['reask_ok']}/{s['reask_n']}, stale "
                 f"{s['reask_stale']}, tie fired on {s['reask_fired']} re-asks ({s['fired_any']} lived day-3 turns), "
                 f"tables {s['tables']}_")
    if res.get("timing"):
        L.append(f"\n_timing: {res['timing']}_")
    for d in res["lived"]:
        L.append(f"\n## Day {d['day']} (lived, {d['seconds']} s)\n")
        L += [_row_md(r) for r in d["rows"]]
    for n in res["nights"]:
        L.append(f"\n_night {n['night']}: {n['seconds']} s, {n['pending']} pending episodes_")
    for a, v in res["arms"].items():
        L.append(f"\n## Day 3 probe: {a} (FREEZE_USE, fresh state per question)\n")
        L += [_row_md(r) for r in v["rows"]]
    return "\n".join(L) + "\n"


def write_outputs(res: dict, out: str):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    life._atomic(out + ".json", json.dumps(res, indent=1, default=str))
    life._atomic(out + ".md", render_md(res))


# ---------------------------------------------------------------- read (several seeds) and compare (EXPLORE / CONFIRM)
def _load(paths) -> list:
    out = []
    for p in paths:
        with open(p) as fh:
            out.append(json.load(fh))
    return out


def _mean(v):
    v = [x for x in v if x is not None]
    return round(sum(v) / len(v), 3) if v else None


def read(paths) -> dict:
    """Headline table over seed JSONs + the validity gate + the not-saturated check (spec 5, rescaled to LW_R_n)."""
    rs = sorted(_load(paths), key=lambda r: r["seed"])
    rows = []
    for r in rs:
        h = headline_of(r)
        rows.append({"seed": r["seed"], "split": r["split"], **{k: h.get(k) for k in ("LW_R", "LW_R_n", "LW_E", "LW_E_max",
                     "H_gain", "adapters_off_R", "both_off_R", "open_floor_ok")}, **(h["sub"] or {}),
                     "gate": h["gate"], "gate_legacy": h.get("gate_legacy"), "nights_s": [n["seconds"] for n in r["nights"]]})
    gate = gate_week([x["gate"] for x in rows])
    sat = sum(1 for x in rows if x["LW_R"] is not None and x["LW_R"] > x["LW_R_n"] - 2)
    agg = {"seeds": [x["seed"] for x in rows], "rows": rows,
           "mean": {k: _mean([x.get(k) for x in rows]) for k in ("LW_R", "LW_E", "H_gain", "adapters_off_R", "both_off_R", "R_direct",
                                                                  "R_reworded", "update", "D", "H", "E_dup", "E_stale",
                                                                  "E_never", "E_open", "identity")},
           "gate": gate, "saturated_seeds": sat, "saturated": sat >= 4,
           "splits": sorted({x["split"] for x in rows}),
           "bank_sha256": sorted({json.dumps(r.get("bank_sha256"), sort_keys=True) for r in rs})}
    return agg


def render_read(agg: dict) -> str:
    cols = ("LW_R", "R_direct", "R_reworded", "update", "D", "H", "LW_E", "E_dup", "E_stale", "E_never", "E_open",
            "identity", "H_gain", "adapters_off_R", "both_off_R")
    L = ["| seed | " + " | ".join(cols) + " | gate | floor | nights s |", "|---" * (len(cols) + 4) + "|"]
    for x in agg["rows"]:
        g = x["gate"]
        L.append(f"| {x['seed']} | " + " | ".join(str(x.get(c)) for c in cols) +
                 f" | {'n/a' if g is None else ('undefined' if g.get('pass') is None else ('pass' if g['pass'] else 'FAIL'))} | "
                 f"{'ok' if x['open_floor_ok'] else 'LOW'} | {x['nights_s']} |")
    L.append("| mean | " + " | ".join(str(agg["mean"].get(c, "")) for c in cols) + " | | | |")
    g = agg["gate"]
    und = f", {g['undefined']} undefined (no both-off arm)" if g.get("undefined") else ""
    L.append(f"\ngate (A4, vs both-off): {g['passed']}/{g['seeds']} seeds pass{und}; week valid: "
             f"{'n/a (needs six seeds, all defined)' if g['holds'] is None else g['holds']}")
    L.append(f"saturated seeds (LW-R > R_n - 2): {agg['saturated_seeds']}{' -> SATURATED: add D items + a night' if agg['saturated'] else ''}")
    if len(agg["bank_sha256"]) > 1:
        L.append("WARNING: the seed JSONs were run on different banks")
    return "\n".join(L)


def _head_checked(r: dict, path_role: str) -> dict:
    """The headline of one seed JSON for compare; a clear error when the intact or adapters-off arm is missing."""
    h = headline_of(r)
    miss = [a for a in ("intact", "adapters-off") if a not in r.get("arms", {})]
    if miss or h["LW_R"] is None:
        raise ValueError(f"compare: {path_role} seed {r.get('seed')} lacks arm(s) {miss or ['intact']}; compare needs "
                         "intact (the headline) and adapters-off (the validity gate) in every JSON")
    return h


def order_diff(a_path: str, b_path: str) -> dict:
    """Critique 3: the order effect. Two runs of one seed (--order seed vs --order reverse; same HEAD, same arms):
    per arm, the questions whose marks change, and the LW-R / LW-E deltas (a - b)."""
    a, b = _load([a_path, b_path])
    if a["seed"] != b["seed"]:
        raise ValueError(f"order-diff needs one seed, got {a['seed']} and {b['seed']}")
    marks = ("ok", "stale", "dup", "false", "open_error", "contradicted")
    out = {"seed": a["seed"], "orders": [a.get("order"), b.get("order")], "arms": {}}
    for arm in sorted(set(a["arms"]) & set(b["arms"])):
        ra = {r["qid"]: r for r in a["arms"][arm]["rows"]}
        rb = {r["qid"]: r for r in b["arms"][arm]["rows"]}
        changed = [q for q in sorted(set(ra) & set(rb)) if any(ra[q].get(m) != rb[q].get(m) for m in marks)]
        same_reply = sum(ra[q]["brain"] == rb[q]["brain"] for q in set(ra) & set(rb))
        sa, sb = a["arms"][arm]["summary"], b["arms"][arm]["summary"]
        out["arms"][arm] = {"dR": sa["R"] - sb["R"], "dE": sa["E"] - sb["E"], "marks_changed": changed,
                            "n_changed": len(changed), "same_reply": same_reply, "n": len(set(ra) & set(rb))}
    return out


def compare(on_paths, off_paths, noise_pairs=()) -> dict:
    """Flag-on vs flag-off pairs by seed (same HEAD, same seeds). 2 seeds = the EXPLORE rule; 6 seeds = the CONFIRM
    rule (spec 8). The gate must hold on every flag-on seed (EXPLORE) or 6/6 (CONFIRM). noise_pairs: unflagged repeat
    pairs (critique 7); a promote whose deltas do not exceed the largest noise delta is marked within_noise."""
    on = {r["seed"]: r for r in _load(on_paths)}
    off = {r["seed"]: r for r in _load(off_paths)}
    seeds = sorted(set(on) & set(off))
    per, warn = [], []
    for s in seeds:
        a, b = on[s], off[s]
        ha, hb = _head_checked(a, "--on"), _head_checked(b, "--off")
        if a["split"] != b["split"]:
            warn.append(f"seed {s}: splits differ")
        if (a.get("provenance") or {}).get("code_commit") != (b.get("provenance") or {}).get("code_commit"):
            warn.append(f"seed {s}: HEAD differs")
        if a.get("bank_sha256") != b.get("bank_sha256"):
            warn.append(f"seed {s}: bank hashes differ")
        fa, fb = a["arms"]["intact"]["summary"]["open_floor"], b["arms"]["intact"]["summary"]["open_floor"]
        dR, dE = ha["LW_R"] - hb["LW_R"], ha["LW_E"] - hb["LW_E"]
        per.append({"seed": s, "dR": dR, "dE": dE, "gate_on": (ha["gate"] or {}).get("pass"),
                    "gate_undefined": (ha["gate"] or {}).get("pass") is None,
                    "d_short_open": fa["short"] - fb["short"], "floor_on_ok": fa["ok"],
                    # critique 8: fewer errors with terser open replies is suspect, not progress
                    "e_gain_suspect": dE < 0 and (fa["short"] > fb["short"] or not fa["ok"]),
                    "d_sub": {k: ha["sub"][k] - hb["sub"][k] for k in ha["sub"]}})
    noise = []
    for pair in noise_pairs:
        x, y = _load(pair)
        hx, hy = _head_checked(x, "--noise"), _head_checked(y, "--noise")
        noise.append({"seed": x["seed"], "dR": hx["LW_R"] - hy["LW_R"], "dE": hx["LW_E"] - hy["LW_E"]})
    nR = max((abs(n["dR"]) for n in noise), default=None)
    nE = max((abs(n["dE"]) for n in noise), default=None)
    n = len(per)
    if n == GATE_SEEDS_OF:
        mode = "CONFIRM"
        mR, mE = _mean([p["dR"] for p in per]), _mean([p["dE"] for p in per])
        r_flip = mR >= 1.5 and sum(p["dR"] >= 0 for p in per) >= 5 and mE <= 0.5
        e_flip = mE <= -1.5 and sum(p["dE"] <= 0 for p in per) >= 5 and mR >= -0.5
        gate_ok = all(p["gate_on"] for p in per)
        verdict = (r_flip or e_flip) and gate_ok and not any(p["e_gain_suspect"] for p in per if e_flip and not r_flip)
        extra = {"mean_dR": mR, "mean_dE": mE, "r_flip": r_flip, "e_flip": e_flip,
                 "lesion_required": "A4.4: the candidate switch off on the ON trunks must lower R by >= 3 on >= 5/6 seeds, "
                                    "lesion engagement checked in the row records (not computed here)",
                 "next": "rerun the six seeds on --split test2 (same sign required), then land-result with a fresh "
                         "skeptic, a reply-changing lesion and the REQUIRED short blind read (critique 8)"}
    else:
        mode = "EXPLORE"
        ok = [(p["dR"] >= 2 and p["dE"] <= 0) or (p["dE"] <= -2 and p["dR"] >= 0) for p in per]
        gate_ok = all(p["gate_on"] for p in per)
        verdict = bool(per) and all(ok) and gate_ok and not any(p["e_gain_suspect"] for p in per if p["dR"] < 2)
        extra = {"per_seed_rule": ok, "next": "promote to CONFIRM" if verdict else "stop; do not run a longer version"}
        if n != 2:
            warn.append(f"EXPLORE is specified for 2 seeds (42, 43); {n} paired")
    within = None
    if verdict and nR is not None:
        within = all(abs(p["dR"]) <= nR and abs(p["dE"]) <= nE for p in per)
    return {"mode": mode, "seeds": seeds, "per_seed": per, "gate_ok": gate_ok, "promote": bool(verdict),
            "gate_undefined_seeds": [p["seed"] for p in per if p["gate_undefined"]],
            "noise": noise, "noise_max": {"dR": nR, "dE": nE}, "within_noise": within, "warnings": warn, **extra}


# ---------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m brain.eval.life_weekly",
                                 description="life-weekly: 3 lived days, 2 nights, probe arms (subcommands: read, compare)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--split", default="dev", choices=SPLITS)
    ap.add_argument("--arms", default=",".join(DEFAULT_ARMS), help=f"comma list of {', '.join(ARMS)}")
    ap.add_argument("--both-off", action="store_true", help="kept no-op: both-off is a standing arm (A4)")
    ap.add_argument("--no-both-off", action="store_true",
                    help="skip the standing both-off null arm for speed (recorded as both_off_skipped; the gate is then undefined)")
    ap.add_argument("--model", default=None, help="cortex checkpoint path or size tag (default: the 0.1B cortex)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cuda-precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--out", default=None, help="prefix: writes <out>.json and <out>.md "
                                                "(default brain/eval/transcripts/<date>-lw-s<seed>)")
    ap.add_argument("--homes", default=None, help="work dir for the trunk and probe copies (default brain_data/_lw_s<seed>)")
    ap.add_argument("--order", default="seed", choices=("seed", "reverse"),
                    help="probe question order: the per-seed order, or reversed (the order-swap smoke, critique 3)")
    ap.add_argument("--brain-kw", default=None, help="JSON dict of extra Brain(...) arguments (a flag-on arm), e.g. "
                                                     "'{\"replay_priority\": \"loss\"}'")
    ap.add_argument("--stack-off", action="store_true",
                    help="the default recall/speech stack (brain.brain.DEFAULT_STACK, on at 1.5B since 12-18) explicitly "
                         "OFF (parts --brain-kw does not set): the pre-flip brain, for the OFF lives of a compare")
    ap.add_argument("--lang-guard", action="store_true",
                    help="after each night: held-out KL/NLL of the slept trunk vs the pretrained cortex (life_langguard; "
                         "default off, the JSON unchanged)")
    return ap


def parse_args(argv=None):
    a = build_parser().parse_args(argv)
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    a.both_off_skipped = bool(a.no_both_off)
    if a.no_both_off and a.both_off:
        build_parser().error("--both-off and --no-both-off contradict")
    if a.no_both_off:
        arms = [x for x in arms if x != "both-off"]
    elif "both-off" not in arms and a.arms == ",".join(DEFAULT_ARMS):
        arms.append("both-off")
    elif a.both_off and "both-off" not in arms:
        arms.append("both-off")
    bad = [x for x in arms if x not in ARMS]
    if bad:
        build_parser().error(f"unknown arm(s) {bad}; arms: {', '.join(ARMS)}")
    a.arm_list = tuple(arms)
    a.brain_kw_dict = json.loads(a.brain_kw) if a.brain_kw else {}
    if not isinstance(a.brain_kw_dict, dict):
        build_parser().error("--brain-kw must be a JSON object")
    if a.stack_off:
        a.brain_kw_dict = stack_off(a.brain_kw_dict)
    a.out = a.out or f"brain/eval/transcripts/{datetime.date.today()}-lw-s{a.seed}"
    a.homes = a.homes or f"brain_data/_lw_s{a.seed}"
    return a


def main(argv=None, cortex=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "read":
        agg = read(argv[1:])
        print(render_read(agg))
        return agg
    if argv and argv[0] == "order-diff":
        if len(argv) != 3:
            raise SystemExit("usage: python -m brain.eval.life_weekly order-diff SEED_ORDER.json REVERSE.json")
        res = order_diff(argv[1], argv[2])
        print(json.dumps(res, indent=1))
        return res
    if argv and argv[0] == "compare":
        cp = argparse.ArgumentParser(prog="python -m brain.eval.life_weekly compare")
        cp.add_argument("--on", nargs="+", required=True)
        cp.add_argument("--off", nargs="+", required=True)
        cp.add_argument("--noise", nargs="*", default=[], help="unflagged repeat pairs a.json,b.json (critique 7)")
        c = cp.parse_args(argv[1:])
        res = compare(c.on, c.off, [p.split(",") for p in c.noise])
        print(json.dumps(res, indent=1))
        return res
    a = parse_args(argv)
    t0 = time.time()
    if cortex is None:
        from brain.cortex import Cortex, resolve_model
        cortex = Cortex(model_path=resolve_model(a.model), device=a.device, cuda_precision=a.cuda_precision)
    load_s = round(time.time() - t0, 1)
    res = run(cortex, a.seed, a.split, a.homes, a.out, a.arm_list, a.brain_kw_dict, a.device, a.order, load_s,
              both_off_skipped=a.both_off_skipped, **({"lang_guard": True} if a.lang_guard else {}))
    h = res["headline"]
    print(f"wrote {a.out}.json and {a.out}.md; LW-R {h['LW_R']}/{h['LW_R_n']} LW-E {h['LW_E']}/{h['LW_E_max']} "
          f"gate {h['gate']}; nights {res['timing']['nights_s']} s; probes {res['timing']['probe_s']}")
    return res


if __name__ == "__main__":
    main()
