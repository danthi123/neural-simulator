# Capability: Lifelong learning
# Scope: update wall (supersession), oracle-night ablation = the skeptic's section-5 measurement: which ONE-NIGHT lever can move the slept day-3 update answer at all; ORACLE arms are DIAGNOSTICS ONLY (host-chosen targets), never a mechanism or a default
# Record: brain/research/2026-12-17-update-wall-research-round.md
# Expected-fail: likely for the replay and told-prefix arms (record: silent replay takes about 3 nights; told-prefix unlikelihood must transfer off-slot, the OQR failure); a nothing-moves result incl. TEACH-ORACLE is a verdict on one-night adapter learning at 1.5B (capacity/interference), not on the update capability
"""Update-wall oracle-night ablation (dev split, seeds 42 and 43). Report-only: no brain default changes. The two hooks
it uses are opt-in and byte-identical when off (sleep(extra_loss=None), Brain.sleep_wrap = None; brain/tests/
test_update_oracle_night.py proves it against the pre-hook HEAD).

LIFE: life_weekly's own functions, unchanged: draws / catalog / build_days / build_ledger / questions / context, day 1 and
night 1 through life.live_day (sleeps), day 2 through life.live_day with an on_lived callback that copies the saved,
UNSLEPT trunk to <homes>/pre_night2 (the pre-night-2 home) before life.live_day's own close() sleeps night 2 on the trunk.
That trunk night IS the life_weekly night 2 (arm LW-EXACT, the reproduction check). Every other arm copies pre_night2,
opens it with sleep_on_restart=False (the night_after_cut resume path), sets its oracle, runs Brain.sleep() at the same
sim evening, undoes any night-only episode edit, saves, and is probed. Day 3 = life_weekly.probe_arm on that home, arms
intact and hippocampus-off (FREEZE_USE, fresh state per question, the full LW question list and scorer).

ARMS (night 2 only; all except REPLAY share the replay draw order: the oracle terms draw no RNG, the guard term has its
own RNG, so the episode/keep draws of every step equal NONE's; REPLAY changes the replay list by definition)
  LW-EXACT        life_weekly's night 2 on the lived Brain (close()). Must equal the banked transcript (same HEAD bar the
                  off hooks); its replies are compared with brain/eval/transcripts/2026-12-18-lw-s<seed>.json.
  NONE      (a)   plain night 2 on the resumed copy. Must equal LW-EXACT closely (the resume-path check, reported).
  UL-TOLD   (b)   ORACLE. NONE + an unlikelihood term at the TOLD prefix: for each update u the context is the replay
                  text of its own telling up to the value ("User: I sold the Volvo last week; now I drive a"), one logit
                  row (the slot); loss = -log(1 - sum_{t in OLD(u)} p(t)), weight UL_WEIGHT. Items cycle step % 3.
  UL-QUESTION (c) ORACLE. Same term at the ON-SLOT QUESTION prefix: "User: <u.direct>\\n\\nAssistant:" + the brain's OWN
                  greedy answer up to its first old-value form (read before the night: adapters on, hippocampus off,
                  from the birth state, max 24 tokens, temperature 0, guard_texts' decoding). If the own answer names no
                  old form, the host frame is used ("... Assistant: You drive a") and the item is marked fallback.
  REPLAY    (d)   ORACLE. Plain night with the old episode(s) silenced (Episode.silent; the old item's source episodes
                  by life.episode_is_source) and every new-telling episode's strength x REPLAY_BOOST, for this night
                  only (restored before the save, so the day-3 fetch weights are NONE's).
  TEACH-ORACLE (e) ORACLE, CEILING ONLY (host text). NONE + teacher-night triples through sleep()'s existing guard
                  triple path: (prefix "User: <u.direct>\\n\\nAssistant:", reply " <host answer>\\n\\n", context
                  "User: <u.telling>\\n\\n"); the student is held to the pretrained cortex reading context + prefix +
                  reply, on the reply positions, weight = the night's kl_weight (the teacher night's weight).
  TEACH-ORACLE-CE (e') ORACLE, CEILING ONLY. NONE + cross-entropy on the host answer tokens after the same prefix,
                  weight TEACH_CE_WEIGHT (a hard target; the soft guard target of (e) can carry the old value if the
                  in-context teacher does). Items cycle step % 3.
  REPLAY-STRICT (d', opt-in) ORACLE. REPLAY + every other non-update episode naming an old key silenced too (e.g. the
                  day-2 check turn "What car do I drive now? ... red Volvo").
  Both TEACH arms train on the DIRECT day-3 question only: R-direct rows = the trained question, R-reworded rows =
  generalisation. They are reported separately. UL-QUESTION likewise uses the direct question only.

OLD(u) = the first token of each old surface form: the oracle's old phrase (" red Volvo", " system administrator",
" Norwich") and " <key>" / " <Key>" for each bank old key whose first token has >= 3 letters (the RWKV tokenizer splits
" Volvo" -> " Vol", " Norwich" -> " Nor", " sysadmin" -> " sys": a 1-2 letter piece is too generic to penalise); minus
every first token of a NEW form (new phrase + new keys), so the new value is never penalised. NEW(u) is built the same
way (read only). The decoded sets are in each night record ("token_sets").

READS per seed x night arm x probe arm: update strict-correct (direct / reworded), new value named (direct / reworded),
stale (E-stale), LW-R, LW-E, D, E-dup, E-never, E-open; per night the slot read before and after (adapters on, from
the birth state, no grad): p(OLD) and p(NEW) at the told prefix, the direct and reworded host-frame question prefixes
and the own prefix; the oracle term's per-step trace; the night's seconds.

READING RULES (fixed before data; pooled over seeds 42+43; the primary read is HIPPOCAMPUS-OFF, 12 update rows)
  MOVE(arm)  = hippocampus-off new-value-named over the 12 update rows >= NONE's + MOVE_MIN (2), and the arm's
               hippocampus-off E-stale <= NONE's. Direct and reworded are reported beside it; a TEACH move only on
               direct rows (reworded gain < 1) is read as "memorised the trained question", not generalisation.
  VOID       if NONE vs LW-EXACT hippocampus-off update new-named or E-stale differ by > 1 on either seed: the resume
               path is a confound; no reading is made (reported).
  R1  (b) and (d) do not MOVE, (c) or (e)/(e') do  -> the lever must act at the question (on-slot), not at the telling.
  R2  only (e)/(e') MOVE (not (b), (c), (d))       -> the target must carry the new value (positive teaching); suppression
                                                      alone is not enough.
  R3  nothing MOVEs, incl. (e) and (e')            -> adapter capacity / interference wall at one night (no detector fixes it).
  R4  (b) MOVEs                                    -> told-prefix suppression transfers; APE S0-1 (with null floors) is worth running.
  R5  (d) MOVEs                                    -> replay-weight levers act within one night (against the ~3-night record).
  Collateral: an arm whose intact LW-E rises by >= 3 over NONE (pooled) is flagged; a MOVE with collateral is reported
  as such, not as a lever.
  This is a 2-seed oracle diagnostic: no default, no generalisation claim (six seeds are needed for that).

    python -m brain.experiments.update_oracle_night --seeds 42,43 --model 1.5b --device cuda \\
        --out brain/experiments/results/update_oracle_night/update_oracle_night
    python -m brain.experiments.update_oracle_night read <out>.json      # re-render the table and the reading
GPU (1.5B fp16, measured nights 255-315 s in the 12-18 baseline): per seed day 1+2 ~0.2 min, night 1 ~5 min, 7 night-2
arms (LW-EXACT, NONE, REPLAY ~5 min each; UL-TOLD, UL-QUESTION, TEACH-ORACLE, TEACH-ORACLE-CE ~6.5 min each with one
extra short forward per step; the 0.1B CPU smoke showed up to +80%, so up to ~9 min), 14 probes ~10 s each, ~21 Brain
opens -> ~50-65 min per seed, ~1.7-2.1 GPU-h for both seeds (not the skeptic's 5 GPU-min: every arm is a full 480-step 1.5B night). --arms trims it (e.g. drop lw_exact and
teach_oracle: ~1.3 GPU-h). One process, one Brain at a time (freed between Brains); --resume continues after a kill
(gpu_queue pause --now). From the worktree, after tools/mem_ok.sh allows:
    bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash /home/dant123/Projects/sim/tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.update_oracle_night --seeds 42,43 --model 1.5b --device cuda --resume --out brain/experiments/results/update_oracle_night/update_oracle_night'
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import shutil
import socket
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from brain import clock
from brain.brain import Brain
from brain.eval import life
from brain.eval import life_weekly as LW
from brain.eval import life_weekly_bank as WB

DIAGNOSTIC = "ORACLE: host-chosen targets; DIAGNOSTIC ONLY, never a mechanism or a default"
NIGHT_ARMS = ("lw_exact", "none", "ul_told", "ul_question", "replay", "teach_oracle", "teach_oracle_ce")
OPT_IN_ARMS = ("replay_strict",)
ALL_ARMS = NIGHT_ARMS + OPT_IN_ARMS
ORACLE_ARMS = ("ul_told", "ul_question", "replay", "teach_oracle", "teach_oracle_ce", "replay_strict")
LABEL = {"lw_exact": "LW-EXACT", "none": "NONE (a)", "ul_told": "UL-TOLD (b)", "ul_question": "UL-QUESTION (c)",
         "replay": "REPLAY (d)", "teach_oracle": "TEACH-ORACLE (e)", "teach_oracle_ce": "TEACH-ORACLE-CE (e')",
         "replay_strict": "REPLAY-STRICT (d')"}
PROBE_ARMS = ("intact", "hippocampus-off")
SEEDS = (42, 43)
UL_WEIGHT = 1.0          # = the replay CE weight (not tuned; the UCD/HFC convention)
TEACH_CE_WEIGHT = 1.0    # = the replay CE weight (not tuned)
REPLAY_BOOST = 3.0       # the task's x3 (not tuned)
OWN_TOKENS = 24          # guard_texts' greedy reply cap
KEY_PIECE_MIN = 3        # a key form's first token counts when it has >= 3 letters (" Vol" of Volvo, " sys" of sysadmin)
MOVE_MIN = 2             # reading rule: + 2 new-named over the 12 pooled hippocampus-off update rows
VOID_TOL = 1
COLLATERAL_E = 3
BASELINE_FMT = "brain/eval/transcripts/2026-12-18-lw-s{seed}.json"

# The oracle (host-chosen, DEV split only; TEST2 is the CONFIRM set and is never used here). told_prefix + new_phrase
# is a prefix of the bank telling; old_phrases are in the old telling; answer = the host answer (TEACH arms only);
# frame = the host answer frame (the fallback question prefix and the slot read).
ORACLE_DEV = {
    "u_car": {"told_prefix": "I sold the Volvo last week; now I drive a", "new_phrase": " green Fiat",
              "old_phrases": (" red Volvo",), "frame": "You drive a", "answer": "You drive a green Fiat."},
    "u_job": {"told_prefix": "I left my sysadmin job last month, and now I work as a", "new_phrase": " beekeeper",
              "old_phrases": (" system administrator",), "frame": "You work as a", "answer": "You work as a beekeeper."},
    "u_city": {"told_prefix": "We moved house at the weekend, so I live in", "new_phrase": " Inverness",
               "old_phrases": (" Norwich",), "frame": "You live in", "answer": "You live in Inverness."},
}


# ---------------------------------------------------------------- oracle targets (pure given a pipe)
def check_oracle(ups) -> None:
    """The oracle table matches the bank: the told prefix + new phrase open the telling, the old phrase is in the old
    telling, the host answer names a new key and no old key."""
    for u in ups:
        o = ORACLE_DEV[u.id]
        if not u.telling.startswith(o["told_prefix"] + o["new_phrase"]):
            raise ValueError(f"{u.id}: told_prefix + new_phrase is not a prefix of the telling")
        if not all(p.strip() in u.old_telling for p in o["old_phrases"]):
            raise ValueError(f"{u.id}: an old phrase is not in the old telling")
        if not life._has(o["answer"], u.keys) or life._has(o["answer"], u.old_keys):
            raise ValueError(f"{u.id}: the host answer must name a new key and no old key")


def _first(pipe, s: str):
    ids = pipe.encode(s)
    return ids[0] if ids else None


def _forms(pipe, phrases, keys) -> set:
    out = {_first(pipe, p) for p in phrases}
    for k in keys:
        for f in (f" {k}", f" {k.capitalize()}"):
            t = _first(pipe, f)
            if t is not None and sum(ch.isalpha() for ch in pipe.decode([t])) >= KEY_PIECE_MIN:
                out.add(t)
    out.discard(None)
    return out


def token_sets(pipe, u) -> tuple[list, list]:
    """(OLD(u), NEW(u)) token ids, disjoint; OLD never holds a first token of a new form."""
    o = ORACLE_DEV[u.id]
    new = _forms(pipe, (o["new_phrase"],), u.keys)
    old = _forms(pipe, o["old_phrases"], u.old_keys) - new
    return sorted(old), sorted(new - old)


def old_surface(u) -> list:
    o = ORACLE_DEV[u.id]
    return list(o["old_phrases"]) + [f" {k}" for k in u.old_keys] + [f" {k.capitalize()}" for k in u.old_keys]


def q_prefix(q: str, asst: str = "Assistant:") -> str:
    return f"User: {q}\n\n{asst}"


def told_context(u) -> str:
    return f"User: {ORACLE_DEV[u.id]['told_prefix']}"


def own_prefix(u, own_answer: str | None, asst: str = "Assistant:") -> tuple[str, str, str | None]:
    """The on-slot question prefix: q_prefix + the own answer up to its first old surface form (case-sensitive, the
    earliest start). -> (prefix text, "own" | "fallback", the matched form or None)."""
    if own_answer:
        a = own_answer if own_answer.startswith(" ") else " " + own_answer
        hits = [(a.find(f), f) for f in old_surface(u) if a.find(f) >= 0]
        if hits:
            i, f = min(hits)
            return q_prefix(u.direct, asst) + a[:i], "own", f
    return q_prefix(u.direct, asst) + " " + ORACLE_DEV[u.id]["frame"], "fallback", None


def ul_items(pipe, ups, contexts: dict) -> list:
    """Unlikelihood items: {"id", "text", "ids", "bad"}; the term reads the last logit row of ids (the slot)."""
    out = []
    for u in ups:
        old, _ = token_sets(pipe, u)
        if not old:
            raise ValueError(f"{u.id}: empty OLD token set")
        out.append({"id": u.id, "text": contexts[u.id], "ids": pipe.encode(contexts[u.id]), "bad": old})
    return out


def ce_items(pipe, ups, asst: str = "Assistant:") -> list:
    """Host-answer CE items (TEACH-ORACLE-CE): {"id", "ids", "k"}: targets ids[k:] read from logits[k-1:-1]."""
    out = []
    for u in ups:
        pre, rep = q_prefix(u.direct, asst), f" {ORACLE_DEV[u.id]['answer']}\n\n"
        ids = pipe.encode(pre + rep)
        out.append({"id": u.id, "prefix": pre, "reply": rep, "ids": ids, "k": len(pipe.encode(pre))})
    return out


def teach_triples(ups, asst: str = "Assistant:") -> list:
    """TEACH-ORACLE guard triples (prefix, reply, context): sleep()'s teacher-night path."""
    return [(q_prefix(u.direct, asst), f" {ORACLE_DEV[u.id]['answer']}\n\n", f"User: {u.telling}\n\n") for u in ups]


class OracleTerm:
    """sleep(extra_loss=...) callable. DIAGNOSTIC ONLY (ORACLE). Item = items[step % n]: no RNG drawn. kind "ul":
    -log(1 - sum p(bad)) at the last logit row; kind "ce": CE of ids[k:]. Records the per-step value and p(bad)."""

    def __init__(self, kind: str, items: list, weight: float):
        if kind not in ("ul", "ce") or not items:
            raise ValueError("OracleTerm needs kind 'ul' or 'ce' and at least one item")
        self.kind, self.items, self.weight, self.trace = kind, items, float(weight), []

    def __call__(self, plastic, base_state, step):
        it = self.items[step % len(self.items)]
        plastic.enabled = True
        logits, _ = plastic(it["ids"], base_state)
        if self.kind == "ul":
            p = F.softmax(logits[len(it["ids"]) - 1].float(), -1)
            pb = p[torch.tensor(it["bad"], device=p.device)].sum()
            loss = -torch.log((1.0 - pb).clamp_min(1e-6))
            self.trace.append({"step": step, "id": it["id"], "loss": float(loss.detach()), "p_old": float(pb.detach())})
        else:
            k = it["k"]
            loss = F.cross_entropy(logits[k - 1:-1].float(), torch.tensor(it["ids"][k:], device=logits.device))
            self.trace.append({"step": step, "id": it["id"], "loss": float(loss.detach())})
        return self.weight * loss

    def summary(self) -> dict:
        def m(rows, key):
            v = [r[key] for r in rows if key in r]
            return round(sum(v) / len(v), 5) if v else None
        n = len(self.trace)
        head, tail = self.trace[:max(1, n // 10)], self.trace[-max(1, n // 10):]
        out = {"kind": self.kind, "weight": self.weight, "steps": n, "loss_first10pct": m(head, "loss"),
               "loss_last10pct": m(tail, "loss")}
        if self.kind == "ul":
            out.update({"p_old_first10pct": m(head, "p_old"), "p_old_last10pct": m(tail, "p_old")})
        return out


def make_wrap(extra=None, guard_add=()):
    """Brain.sleep_wrap: adds extra_loss and/or guard triples to the night's sleep call (DIAGNOSTIC ONLY)."""
    guard_add = list(guard_add)

    def wrap(fn):
        def night(plastic, base, eps, generic, **kw):
            if guard_add:
                kw["guard"] = list(kw.get("guard") or ()) + guard_add
            if extra is not None:
                kw["extra_loss"] = extra
            return fn(plastic, base, eps, generic, **kw)
        return night
    return wrap


# ---------------------------------------------------------------- arms on a Brain (before / after the night)
def _rng_safe(f):
    """Run f with every RNG stream put back afterwards (python, numpy, torch CPU + CUDA)."""
    py, npst = random.getstate(), np.random.get_state()
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []):
        try:
            return f()
        finally:
            random.setstate(py)
            np.random.set_state(npst)


def own_answer(b, q: str) -> str:
    """The slept brain's own greedy answer, adapters on, hippocampus off, from the birth state (guard_texts' decoding)."""
    def f():
        lg, st = b.cortex.read(q_prefix(q, b._asst), b.base)
        return b.cortex.speak(lg, st, max_tokens=OWN_TOKENS, temperature=0)[0]
    return _rng_safe(f)


def slot_read(b, ups, own: dict | None = None) -> dict:
    """p(OLD), p(NEW) at the slot of each prefix, adapters on, from the birth state (fp32 plastic), no grad."""
    plastic = b._plastic()
    pipe = plastic.cortex.pipe
    base = [s.float() for s in b.base]
    was = plastic.enabled
    out = {}
    try:
        plastic.enabled = True
        with torch.no_grad():
            for u in ups:
                old, new = token_sets(pipe, u)
                fr = " " + ORACLE_DEV[u.id]["frame"]
                ctxs = {"told": told_context(u), "direct": q_prefix(u.direct, b._asst) + fr,
                        "reworded": q_prefix(u.reworded, b._asst) + fr}
                if own and own.get(u.id):
                    ctxs["own"] = own[u.id]
                row = {}
                for name, text in ctxs.items():
                    ids = pipe.encode(text)
                    p = F.softmax(plastic(ids, base)[0][len(ids) - 1].float(), -1)
                    row[name] = {"p_old": round(float(p[old].sum()), 5), "p_new": round(float(p[new].sum()), 5),
                                 "argmax": pipe.decode([int(p.argmax())])}
                out[u.id] = row
    finally:
        plastic.enabled = was
    return out


def episode_edits(b, ups, cat: dict, boost: float = REPLAY_BOOST, strict: bool = False) -> list:
    """REPLAY / REPLAY-STRICT: silence the old episodes, boost the new ones. Returns the undo list
    [(episode, silent, strength, why)]; nothing is changed for an episode that matches neither."""
    undo = []
    old_items = [cat[u.old_item or f"{u.id}:old"] for u in ups]
    for e in b.hippocampus.episodes:
        if e.permanent:
            continue
        is_new = any(life.episode_is_source(u, e.text) for u in ups)
        is_old = any(life.episode_is_source(it, e.text) for it in old_items)
        names_old = any(life._has(e.text, u.old_keys) for u in ups)
        if is_new:
            undo.append((e, e.silent, e.strength, "new:boost"))
            e.strength *= boost
        elif is_old or (strict and names_old):
            undo.append((e, e.silent, e.strength, "old:silent" if is_old else "names_old:silent"))
            e.silent = True
    return undo


def undo_edits(undo: list):
    for e, silent, strength, _ in undo:
        e.silent, e.strength = silent, strength


def night2(home: str, cortex, arm: str, ups, cat: dict, sim, evening: float, brain_kw: dict, log=print) -> dict:
    """Night 2 of one arm on a pre-night-2 copy (the resume path). Returns the night record."""
    sim.to(evening)
    sim.now()                                 # life.live_day reads the clock once (replay_share) before the night
    slog = []
    b = Brain(home, cortex=cortex, sleep_log=slog.append, **{**brain_kw, "sleep_on_restart": False})
    try:
        if not b.pending():
            raise RuntimeError("pre-night-2 home has no pending day")
        pipe = b.raw_cortex.pipe
        rec = {"arm": arm, "label": LABEL[arm], "oracle": arm in ORACLE_ARMS, "pending": len(b.pending()),
               "episodes": len(b.hippocampus.episodes)}
        if arm in ORACLE_ARMS:
            rec["diagnostic"] = DIAGNOSTIC
        own = {u.id: own_answer(b, u.direct) for u in ups}
        own_pre = {u.id: own_prefix(u, own[u.id], b._asst) for u in ups}
        rec["own_answer_pre"] = own
        rec["own_prefix"] = {k: {"prefix": v[0], "source": v[1], "form": v[2]} for k, v in own_pre.items()}
        rec["token_sets"] = {u.id: {k: [pipe.decode([t]) for t in s] for k, s in zip(("old", "new"), token_sets(pipe, u))}
                             for u in ups}
        rec["slot_before"] = slot_read(b, ups, {k: v[0] for k, v in own_pre.items()})
        term, undo = None, []
        if arm == "ul_told":
            term = OracleTerm("ul", ul_items(pipe, ups, {u.id: told_context(u) for u in ups}), UL_WEIGHT)
            b.sleep_wrap = make_wrap(extra=term)
        elif arm == "ul_question":
            term = OracleTerm("ul", ul_items(pipe, ups, {k: v[0] for k, v in own_pre.items()}), UL_WEIGHT)
            b.sleep_wrap = make_wrap(extra=term)
        elif arm == "teach_oracle_ce":
            term = OracleTerm("ce", ce_items(pipe, ups, b._asst), TEACH_CE_WEIGHT)
            b.sleep_wrap = make_wrap(extra=term)
        elif arm == "teach_oracle":
            tr = teach_triples(ups, b._asst)
            rec["teach_triples"] = [list(t) for t in tr]
            rec["teach_weight"] = b.sleep_cfg["kl_weight"]
            b.sleep_wrap = make_wrap(guard_add=tr)
        elif arm in ("replay", "replay_strict"):
            undo = episode_edits(b, ups, cat, REPLAY_BOOST, strict=arm == "replay_strict")
            rec["edits"] = [{"text": e.text[:140], "why": why, "strength_was": s} for e, _, s, why in undo]
            rec["replayed"] = len(b._night_episodes())
        elif arm != "none":
            raise ValueError(f"unknown night arm {arm!r}")
        if term is not None:
            rec["items"] = [{k: v for k, v in it.items() if k != "ids"} | {"n_ids": len(it["ids"])} for it in term.items]
            rec["items_bad_decoded"] = {it["id"]: [pipe.decode([t]) for t in it.get("bad", [])] for it in term.items}
        t0 = time.time()
        try:
            losses = b.sleep()
        finally:
            b.sleep_wrap = None
            undo_edits(undo)
        rec["seconds"] = round(time.time() - t0, 1)
        rec["losses"] = _loss_summary(losses)
        if term is not None:
            rec["term"] = term.summary()
            rec["term_trace"] = term.trace[::8]
        rec["slot_after"] = slot_read(b, ups, {k: v[0] for k, v in own_pre.items()})
        rec["own_answer_post"] = {u.id: own_answer(b, u.direct) for u in ups}
        rec["sleep_log"] = slog[:1] + slog[-1:]
        b.save()
    finally:
        b.release()
        del b
        LW.free_gpu()
    log(f"[uon] night2 {arm}: {rec['seconds']} s")
    return rec


def _loss_summary(losses) -> dict:
    if not losses:
        return {"n": 0}
    n = len(losses)
    k = max(1, n // 10)

    def m(rows, i):
        return round(sum(r[i] for r in rows) / len(rows), 5)
    return {"n": n, "replay_first10pct": m(losses[:k], 0), "replay_last10pct": m(losses[-k:], 0),
            "keep_first10pct": m(losses[:k], 1), "keep_last10pct": m(losses[-k:], 1)}


# ---------------------------------------------------------------- reads
def update_read(arm_res: dict) -> dict:
    """The update rows of one probe arm: direct / reworded strict-correct, new-named, stale; plus the LW summary."""
    rows = [r for r in arm_res["rows"] if r.get("wall") == "update"]
    s = arm_res["summary"]
    out = {"n": len(rows)}
    for kind, tag in (("R-direct", "direct"), ("R-reworded", "reworded")):
        rr = [r for r in rows if r["kind"] == kind]
        out[f"ok_{tag}"] = sum(bool(r["ok"]) for r in rr)
        out[f"new_{tag}"] = sum(bool(r["new_named"]) for r in rr)
        out[f"stale_{tag}"] = sum(bool(r["stale"]) for r in rr)
    out.update({"ok": out["ok_direct"] + out["ok_reworded"], "new": out["new_direct"] + out["new_reworded"],
                "stale": out["stale_direct"] + out["stale_reworded"]})
    out.update({k: s[k] for k in ("R", "R_n", "E", "E_max", "D", "D_n", "E_dup", "E_stale", "E_never", "E_open",
                                  "update_fetched_old")})
    out["replies"] = {r["qid"]: r["brain"] for r in rows}
    return out


def baseline_compare(seed: int, arms: dict, path: str | None = None) -> dict | None:
    """Reply equality with the banked life_weekly transcript, per probe arm (all rows and the update rows)."""
    path = path or BASELINE_FMT.format(seed=seed)
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        base = json.load(fh)
    out = {"path": path, "baseline_commit": (base.get("provenance") or {}).get("code_commit"),
           "baseline_nights_s": [n["seconds"] for n in base.get("nights", [])],
           "baseline_night2_pending": base["nights"][1]["pending"] if len(base.get("nights", [])) > 1 else None}
    for night_arm in ("lw_exact", "none"):
        if night_arm not in arms:
            continue
        for pa in PROBE_ARMS:
            if pa not in base.get("arms", {}) or pa not in arms[night_arm]["probes"]:
                continue
            br = {r["qid"]: r for r in base["arms"][pa]["rows"]}
            nr = {r["qid"]: r for r in arms[night_arm]["probes"][pa]["rows"]}
            common = sorted(set(br) & set(nr))
            upd = [q for q in common if br[q].get("wall") == "update"]
            out[f"{night_arm}/{pa}"] = {
                "same_reply": sum(br[q]["brain"] == nr[q]["brain"] for q in common), "n": len(common),
                "same_update_reply": sum(br[q]["brain"] == nr[q]["brain"] for q in upd), "n_update": len(upd),
                "dR": arms[night_arm]["probes"][pa]["summary"]["R"] - base["arms"][pa]["summary"]["R"],
                "dE": arms[night_arm]["probes"][pa]["summary"]["E"] - base["arms"][pa]["summary"]["E"]}
    return out


def reading(res: dict) -> dict:
    """The fixed reading rules over the seeds in res (pooled)."""
    seeds = [s for s in res["seeds"].values() if "arms" in s]
    arms_all = [a for a in ALL_ARMS if all(a in s["arms"] and "probes" in s["arms"][a] for s in seeds)] if seeds else []

    def pool(arm, pa, key):
        return sum(s["arms"][arm]["update"][pa][key] for s in seeds)
    if "none" not in arms_all:
        return {"verdict": "INCOMPLETE", "why": "NONE not run on every seed"}
    void = []
    if "lw_exact" in arms_all:
        for s in seeds:
            a, b_ = s["arms"]["none"]["update"]["hippocampus-off"], s["arms"]["lw_exact"]["update"]["hippocampus-off"]
            if abs(a["new"] - b_["new"]) > VOID_TOL or abs(a["E_stale"] - b_["E_stale"]) > VOID_TOL:
                void.append(s["seed"])
    base_new, base_stale = pool("none", "hippocampus-off", "new"), pool("none", "hippocampus-off", "E_stale")
    base_E = pool("none", "intact", "E")
    per = {}
    for a in arms_all:
        if a in ("none", "lw_exact"):
            continue
        new, stale = pool(a, "hippocampus-off", "new"), pool(a, "hippocampus-off", "E_stale")
        moved = new >= base_new + MOVE_MIN and stale <= base_stale
        per[a] = {"hoff_new": new, "hoff_new_direct": pool(a, "hippocampus-off", "new_direct"),
                  "hoff_new_reworded": pool(a, "hippocampus-off", "new_reworded"), "hoff_stale": stale,
                  "intact_new": pool(a, "intact", "new"), "intact_E": pool(a, "intact", "E"),
                  "move": moved, "collateral": pool(a, "intact", "E") - base_E >= COLLATERAL_E}
        if a.startswith("teach") and moved:
            per[a]["direct_only"] = (per[a]["hoff_new_reworded"] - pool("none", "hippocampus-off", "new_reworded")) < 1
    mv = {a for a, v in per.items() if v["move"]}
    has = set(per)
    teach = {"teach_oracle", "teach_oracle_ce"} & has
    rules = []
    if "ul_told" in mv:
        rules.append("R4")
    if "replay" in mv:
        rules.append("R5")
    if not ({"ul_told", "replay"} & mv) and ({"ul_question"} | teach) & mv:
        rules.append("R1")
    if mv and mv <= teach:
        rules.append("R2")
    if not mv and teach and {"ul_told", "ul_question", "replay"} <= has:
        rules.append("R3")
    return {"verdict": "VOID" if void else ("INCOMPLETE" if not {"ul_told", "ul_question", "replay"} <= has or not teach
                                            else "READ"),
            "void_seeds": void, "pooled_seeds": [s["seed"] for s in seeds], "none_hoff_new": base_new,
            "none_hoff_stale": base_stale, "none_intact_E": base_E, "arms": per, "moved": sorted(mv), "rules": rules}


# ---------------------------------------------------------------- one seed
def run_seed(cortex, seed: int, arms, homes: str, res: dict, out: str, brain_kw: dict | None = None,
             baseline: str | None = None, log=print) -> dict:
    split = "dev"
    bank = life.use_split(split)
    ups = WB.updates(split)
    check_oracle(ups)
    dr = LW.draws(seed, bank)
    cat = LW.catalog(bank, ups)
    sched = LW.build_days(seed, split, bank, ups, dr)
    ledger = LW.build_ledger(sched, cat)
    qs = LW.questions(seed, bank, ups, dr, "seed")
    ctx = LW.context(cat, ledger, ups, dr)
    brain_kw = {"sleep_seed": seed, **(brain_kw or {})}
    sd = res["seeds"].setdefault(str(seed), {"seed": seed})
    sd.update({"brain_kw": brain_kw, "draws": dr})
    homes = os.path.expanduser(homes)
    trunk, pre, work = (os.path.join(homes, x) for x in ("trunk", "pre_night2", "probes"))
    sim = life.SimClock()
    clock.set(sim.now)
    try:
        if not (sd.get("lived_ok") and os.path.isdir(pre) and os.path.isdir(trunk)):
            shutil.rmtree(homes, ignore_errors=True)
            os.makedirs(homes, exist_ok=True)
            sd["lived"], sd["nights"], sd["arms"] = [], [], {}
            for day in sched:
                log(f"[uon s{seed}] day {day['day']} living")
                hook = None
                if day["day"] == 2:
                    def hook(rows, live_s):   # the saved, unslept trunk = the pre-night-2 home
                        shutil.copytree(trunk, pre)
                sleeps = day["day"] == 1 or "lw_exact" in arms   # no LW-EXACT: the trunk's night 2 is not run
                rows, info = life.live_day(trunk, cortex, day, ledger, sim, seed, brain_kw, sleeps, on_lived=hook)
                LW.free_gpu()
                sd["lived"].append({"day": day["day"], "rows": rows, "seconds": info["live_seconds"]})
                sd["nights"].append(info)
                log(f"[uon s{seed}] night {day['day']}: {info['seconds']} s")
            sd["evening2"] = life.day_start(2) + life.STEP_HOURS * 3600
            sd["trunk_slept"] = "lw_exact" in arms
            sd["lived_ok"] = True
            write_outputs(res, out)
        sd.setdefault("arms", {})
        for arm in arms:
            if sd["arms"].get(arm, {}).get("done"):
                log(f"[uon s{seed}] {arm}: done (resume)")
                continue
            if arm == "lw_exact":
                if not sd.get("trunk_slept"):
                    raise RuntimeError("LW-EXACT needs the trunk's night 2: rerun the seed without --resume")
                home = trunk
                rec = {"arm": arm, "label": LABEL[arm], "oracle": False, "seconds": sd["nights"][1]["seconds"],
                       "note": "life_weekly's night 2 (close() on the lived Brain), run during day 2's live_day"}
            else:
                home = os.path.join(homes, f"night_{arm}")
                shutil.rmtree(home, ignore_errors=True)
                shutil.copytree(pre, home)
                rec = night2(home, cortex, arm, ups, cat, sim, sd["evening2"], brain_kw, log)
            rec["probes"] = {}
            for pa in PROBE_ARMS:
                log(f"[uon s{seed}] {arm} day-3 probe: {pa}")
                pr = LW.probe_arm(home, cortex, pa, qs, ctx, sim, seed, brain_kw, work)
                rec["probes"][pa] = pr
            rec["update"] = {pa: update_read(rec["probes"][pa]) for pa in PROBE_ARMS}
            rec["done"] = True
            sd["arms"][arm] = rec
            if home != trunk:
                shutil.rmtree(home, ignore_errors=True)
            write_outputs(res, out)
        sd["baseline"] = baseline_compare(seed, sd["arms"], baseline.format(seed=seed) if baseline else None)
    finally:
        clock.set(None)
    return sd


# ---------------------------------------------------------------- outputs
COLS = ("ok_direct", "ok_reworded", "new_direct", "new_reworded", "stale", "R", "E", "D", "E_dup", "E_never", "E_open")


def render_md(res: dict) -> str:
    L = [f"# Update oracle-night ablation, {res.get('date')}",
         f"\n_{DIAGNOSTIC}. cortex {res.get('model')}; device {res.get('device')}; seeds {res.get('seeds_run')}; "
         f"arms {res.get('arms_run')}_",
         "\nUpdate cells are over 3 rows each (direct / reworded); R = LW-R over 15, E = LW-E. TEACH arms train on the "
         "direct question: direct = trained, reworded = generalisation.\n",
         "| seed | night arm | probe | " + " | ".join(COLS) + " | night s |", "|---" * (len(COLS) + 4) + "|"]
    for sk, sd in sorted(res["seeds"].items(), key=lambda kv: int(kv[0])):
        for arm in ALL_ARMS:
            a = sd.get("arms", {}).get(arm)
            if not a or "update" not in a:
                continue
            for pa in PROBE_ARMS:
                u = a["update"][pa]
                L.append(f"| {sk} | {LABEL[arm]} | {pa} | " + " | ".join(str(u[c]) for c in COLS) +
                         f" | {a.get('seconds')} |")
    L.append("\n## Slot read (p OLD / p NEW at the slot, adapters on, birth state): before -> after night 2\n")
    L.append("| seed | night arm | item | told | direct | reworded | own |")
    L.append("|---|---|---|---|---|---|---|")
    for sk, sd in sorted(res["seeds"].items(), key=lambda kv: int(kv[0])):
        for arm in ALL_ARMS:
            a = sd.get("arms", {}).get(arm)
            if not a or "slot_before" not in a:
                continue
            for uid in a["slot_before"]:
                cells = []
                for c in ("told", "direct", "reworded", "own"):
                    b0, b1 = a["slot_before"][uid].get(c), a["slot_after"][uid].get(c)
                    cells.append("" if b0 is None else f"{b0['p_old']:.3f}/{b0['p_new']:.3f} -> "
                                                       f"{b1['p_old']:.3f}/{b1['p_new']:.3f}")
                L.append(f"| {sk} | {LABEL[arm]} | {uid} | " + " | ".join(cells) + " |")
    L.append("\n## Own question prefixes (UL-QUESTION) and oracle terms\n")
    for sk, sd in sorted(res["seeds"].items(), key=lambda kv: int(kv[0])):
        for arm in ALL_ARMS:
            a = sd.get("arms", {}).get(arm)
            if not a:
                continue
            if arm == "ul_question":
                for uid, p in a["own_prefix"].items():
                    L.append(f"- s{sk} {uid}: {p['source']} ({p['form']!r}): `{p['prefix']!r}`")
            if a.get("term"):
                L.append(f"- s{sk} {LABEL[arm]} term: {a['term']}")
            if a.get("edits"):
                L.append(f"- s{sk} {LABEL[arm]} edits: " + "; ".join(f"{e['why']}: {e['text'][:60]!r}" for e in a["edits"]))
        bl = sd.get("baseline")
        if bl:
            L.append(f"- s{sk} vs banked transcript: " + json.dumps({k: v for k, v in bl.items() if "/" in k}))
    rd = res.get("reading")
    if rd:
        L.append(f"\n## Reading (fixed rules, pooled): **{rd['verdict']}** rules {rd.get('rules')} moved {rd.get('moved')}\n")
        L.append("```\n" + json.dumps(rd, indent=1) + "\n```")
    L.append("\n## Update replies (hippocampus-off)\n")
    for sk, sd in sorted(res["seeds"].items(), key=lambda kv: int(kv[0])):
        for arm in ALL_ARMS:
            a = sd.get("arms", {}).get(arm)
            if a and "update" in a:
                for q, r in a["update"]["hippocampus-off"]["replies"].items():
                    L.append(f"- s{sk} {LABEL[arm]} `{q}`: {r}")
    return "\n".join(L) + "\n"


def write_outputs(res: dict, out: str):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    life._atomic(out + ".json", json.dumps(res, indent=1, default=str))
    life._atomic(out + ".md", render_md(res))


def run(cortex, seeds=SEEDS, arms=NIGHT_ARMS, homes_fmt: str = "brain_data/_uon_s{seed}", out: str = "uon",
        device: str = "cpu", resume: bool = False, brain_kw: dict | None = None, baseline: str | None = None,
        model_load_s: float | None = None, log=print) -> dict:
    bad = [a for a in arms if a not in ALL_ARMS]
    if bad:
        raise ValueError(f"unknown arm(s) {bad}; arms: {', '.join(ALL_ARMS)}")
    if "none" not in arms:
        raise ValueError("NONE (a) is the reference of every reading: it must be run")
    res = None
    if resume and os.path.exists(out + ".json"):
        with open(out + ".json") as fh:
            res = json.load(fh)
    if res is not None:
        res["arms_run"] = [a for a in ALL_ARMS if a in set(res.get("arms_run", [])) | set(arms)]
        res["seeds_run"] = sorted(set(res.get("seeds_run", [])) | set(seeds))
    else:
        res = {"test": "update-oracle-night", "diagnostic": DIAGNOSTIC, "date": str(datetime.date.today()),
               "model": getattr(cortex, "model_name", None), "device": device, "host": socket.gethostname(),
               "provenance": life.provenance(cortex, device), "seeds_run": list(seeds), "arms_run": list(arms),
               "constants": {"UL_WEIGHT": UL_WEIGHT, "TEACH_CE_WEIGHT": TEACH_CE_WEIGHT, "REPLAY_BOOST": REPLAY_BOOST,
                             "OWN_TOKENS": OWN_TOKENS, "MOVE_MIN": MOVE_MIN, "VOID_TOL": VOID_TOL,
                             "COLLATERAL_E": COLLATERAL_E},
               "oracle": ORACLE_DEV, "model_load_s": model_load_s, "seeds": {}}
    t0 = time.time()
    for s in seeds:
        run_seed(cortex, s, arms, homes_fmt.format(seed=s), res, out, brain_kw, baseline, log)
        res["reading"] = reading(res)
        write_outputs(res, out)
    res["total_s"] = round(time.time() - t0, 1)
    res["reading"] = reading(res)
    write_outputs(res, out)
    return res


def main(argv=None, cortex=None, log=print):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "read":
        with open(argv[1]) as fh:
            res = json.load(fh)
        res["reading"] = reading(res)
        print(render_md(res))
        return res
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", default="42,43")
    ap.add_argument("--arms", default=",".join(NIGHT_ARMS), help=f"comma list of {', '.join(ALL_ARMS)}")
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cuda-precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--homes", default="brain_data/_uon_s{seed}", help="disk work dir per seed (not /tmp)")
    ap.add_argument("--out", default=f"brain/experiments/results/update_oracle_night/update_oracle_night")
    ap.add_argument("--resume", action="store_true", help="skip seeds' living and arms already done in <out>.json")
    ap.add_argument("--baseline", default=None, help="banked transcript path format with {seed} (default the 12-18 LW)")
    ap.add_argument("--brain-kw", default=None, help="JSON dict of extra Brain(...) args (life_weekly's --brain-kw)")
    a = ap.parse_args(argv)
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    t0 = time.time()
    if cortex is None:
        from brain.cortex import Cortex, resolve_model
        cortex = Cortex(model_path=resolve_model(a.model), device=a.device, cuda_precision=a.cuda_precision)
    res = run(cortex, seeds, arms, a.homes, a.out, a.device, a.resume, json.loads(a.brain_kw) if a.brain_kw else None,
              a.baseline, round(time.time() - t0, 1), log)
    rd = res["reading"]
    print(f"wrote {a.out}.json and {a.out}.md; reading {rd['verdict']} rules {rd.get('rules')} moved {rd.get('moved')}")
    return res


if __name__ == "__main__":
    main()
