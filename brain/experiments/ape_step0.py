# Capability: Lifelong learning
# Scope: update detector (APE)
# Record: brain/research/2026-12-17-update-wall-research-round.md
# Expected-fail: plausible STOP on G1 (the skeptic: interference is symmetric, so a near-duplicate D telling such as "My cousin's name is" after "My sister's name is Marguerite" fires APE as an update does) or on G4 (one episode's reinstated delta may not explain an adapter prediction that night 1 spread over all replayed episodes); a STOP is a verdict on the APE detector (token-level learned-vs-innate prediction error read through the night-1 adapters, no fetch), not on the update capability
"""APE S0-1: Adapter Prediction Error at the day-2 tellings (dev split, seeds 42 and 43). Report-only: no brain default
changes, no new Brain switch, nothing trained. All reads are no-grad forwards inside an RNG fork; they change no Brain
state, episode, clock tick or RNG stream (the day-2 replies are checked against the lived ones, rule V0).

WHAT IS MEASURED (research round, Method 1). For a heard turn `text`, read teacher-forced as "User: <text>" from the
brain's PRE-TELLING conversation state S (b.state just before b.hear(text): exactly the state the live brain reads the
turn into; no fetch, no reinstatement), the told tokens t_1..t_n (the tokens after "User:"), per token:
    APE(t) = log p_birth(t | S, prefix) - log p_slept(t | S, prefix)
slept = the night-1 adapters on, birth = the adapters off (the pretrained cortex), both through the same fp32
PlasticCortex forward (as LiveCortex.cue_response and update_oracle_night.slot_read read it). A token COUNTS only where
the slept argmax != t (a token the slept cortex already predicts carries no conflict). Telling score = max APE over the
counted tokens (None = no counted token: below every score). Peak = that token: its position, the told token and the
slept argmax there are recorded.
ATTRIBUTION (brain-native, no lexical host match): at the peak prefix (S, "User:" + the told tokens before the peak),
for every stored non-permanent episode e present at that moment, e's delta is reinstated into S at the native gain
(Hippocampus.reinstate, the recall path's own call) and read by the FROZEN cortex (adapters off); gain(e) =
log p_frozen(slept argmax | S + g*delta_e, prefix) - log p_frozen(slept argmax | S, prefix). Attribution = argmax_e.
The bank is used only to SCORE (G3 old-value tokens, G4 which episode is the old telling, set labels).
Prior record (before_you_build): LiveCortex.cue_response already reads max over a cue's tokens of log p_slept -
log p_birth from the birth base (perirhinal familiarity). APE is its sign-flipped, argmax-masked counterpart read from
the live pre-telling state: familiar (boosted) tokens never count, only tokens the slept cortex predicts otherwise.

PRE-TELLING STATE (reconstruction; the saved homes are READ-ONLY, never opened as a Brain). update_oracle_night saved
<homes>/pre_night2 = the trunk after day 2 was lived (unslept): its adapters ARE the night-1 adapters (only a night
writes them), but its episodes and their strength/uses/last_used already carry day 2, and no Brain live state is saved
in any home (a Brain open starts from the birth state). So the pre-telling states are rebuilt by LIVING again, with
life.live_day itself (unchanged; only Brain.hear is wrapped by a subclass that runs the read first) and life_weekly's
own schedule (draws / build_days / build_ledger, the same seed, the reference life's own brain_kw ({"sleep_seed": seed}
for update_oracle_night), sim clock, reseeds):
  graft  (the default first try) day 1 lived through life.live_day with no night; then the post-night-1 home is that
         day-1 home + COPIES of pre_night2's cortex_adapters.pt and meta sleeps/last_sleep (a default night writes
         nothing else: adapters, meta sleeps/last_sleep; no episode scalar, Brain.sleep). ~0 GPU night.
         0.1B CPU smoke (seed 42, 6-step nights): graft reads == relive reads bit for bit (48 reads), V0 true for both.
  relive day 1 AND night 1 lived through life.live_day (close() = the life_weekly night); the adapters are compared
         with pre_night2's (max |diff| reported). ~5 GPU-min per seed.
  auto   graft; if V0 fails on a seed, that seed is redone with relive.
Then day 2 is lived through life.live_day (no night 2) from the post-night-1 home; before each day-2 turn the reads
run on the live Brain. Day-1 pre-telling states are captured the same way while day 1 is lived (birth cortex then)
and read with the night-1 adapters at the start of day 2 (null floor n1).
V0 (validity, fixed): every day-1 and day-2 reply equals the banked lived reply (update_oracle_night.json "lived"
rows, the run that saved pre_night2). Unequal = the states are not the lived ones -> VOID, no reading.

SETS (per seed)
  UPDATE     the 3 day-2 update tellings (u_car, u_job, u_city).
  NON-UPDATE every other day-2 turn but the check: greeting, the 3 near-duplicate D tellings, the 2 small-talk turns.
             The check question ("What car do I drive now?") is scored and reported, never in a rule.
  n1         every day-1 turn the brain stores as a telling (brain._is_telling), read from its lived day-1 state with
             the night-1 adapters.
  n2         the NEUTRAL sentences (10 fixed constants below, no bank key), each read from the pre-telling state of
             every update telling (30 reads).
  n3         the 3 update tellings with RANDOM adapters: every A_k/B_k/A_v/B_v tensor replaced by N(0, std of that
             slept tensor) from torch.Generator(RANDOM_ADAPTER_SEED) (same rank, per-tensor scale), restored after.

STOP RULES (fixed before data; also in the JSON "rules")
  V0  reconstruction exact on every seed run (above); else VOID.
  G1  per seed: >= G1_MIN (2) of the 3 update scores > max(NON-UPDATE scores) on that seed.
  G2  per seed: every update score > max(n1, n2, n3 scores) on that seed.
  G3  pooled over seeds 42+43: the slept argmax at the peak is a token of the old value in >= G3_MIN (4) of 6 updates.
      Old-value tokens (scoring only): every token with >= OLD_PIECE_MIN (3) letters of the old surface forms (the bank
      old keys " k"/" K" and the old telling's value phrase: " red Volvo", " system administrator", " Norwich";
      update_oracle_night.old_surface), minus every token of the new forms.
  G4  pooled: the attribution winner is the old episode (the day-1 telling of that slot; life.episode_is_source on the
      bank's old item) in >= G4_MIN (4) of 6 updates.
  GO only if V0, G1, G2, G3, G4 all hold. Otherwise STOP: a verdict on the APE detector. A None score (no counted
  token) is below every score; it fails G1/G2 for an update and never raises a maximum.
  Two seeds: a step-0 detector read, no generalisation claim (six seeds are needed for that).

    python -m brain.experiments.ape_step0 --seeds 42,43 --model 1.5b --device cuda \\
        --out brain/experiments/results/ape_step0/ape_step0
    python -m brain.experiments.ape_step0 read <out>.json          # re-apply the rules, re-render the md
GPU (1.5B fp16; 12-18 baseline: model load ~0.5 min, a lived day ~0.1-0.2 min, a night 255-315 s): graft per seed
~0.5 min (day 1 + day 2 + ~70 short no-grad forwards); relive adds ~5 min per seed. auto: ~2 min both seeds, worst
case (both graft checks fail) ~13 min. One Brain at a time. From the worktree, after tools/mem_ok.sh allows:
    bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash /home/dant123/Projects/sim/tools/memcap.sh 16 -- nice -n 5 /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.ape_step0 --seeds 42,43 --model 1.5b --device cuda --out brain/experiments/results/ape_step0/ape_step0'
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import os
import shutil
import socket
import sys
import time

import torch
import torch.nn.functional as F

from brain import clock
from brain.brain import ADAPTERS, _is_telling
from brain.eval import life
from brain.eval import life_weekly as LW
from brain.eval import life_weekly_bank as WB
from brain.experiments import update_oracle_night as U

SEEDS = (42, 43)
SPLIT = "dev"
UPDATE_IDS = ("u_car", "u_job", "u_city")
G1_MIN = 2           # per seed, of 3
G3_MIN = 4           # pooled, of 6
G4_MIN = 4           # pooled, of 6
OLD_PIECE_MIN = 3    # = update_oracle_night.KEY_PIECE_MIN: a 1-2 letter piece is too generic to call "the old value"
RANDOM_ADAPTER_SEED = 20261217
ADAPTER_PARAMS = ("A_k", "B_k", "A_v", "B_v")
TOP_ATTR = 5         # attribution rows kept per read (all gains are summarised by winner / old rank)
REF_JSON = "brain/experiments/results/update_oracle_night/update_oracle_night.json"
PRE_FMT = "brain_data/_uon_s{seed}/pre_night2"
HOMES_FMT = "brain_data/_ape_s{seed}"
MODES = ("auto", "graft", "relive")
# n2: held-out neutral sentences (fixed before data). Half are first-person "I/My ..." frames (the skeptic: adapters
# overfit on a tiny nightly corpus may fire on any "My ..." frame), half impersonal. No bank key in any of them
# (test_ape_step0 checks it against every told, update and NEVER key).
NEUTRAL = (
    "The kettle takes about three minutes to boil.",
    "My train was ten minutes late this morning.",
    "I had a slice of toast before work.",
    "The library closes early on Sundays.",
    "My umbrella broke in the wind on the way home.",
    "I usually take the stairs instead of the lift.",
    "There is a new cafe near the bus stop.",
    "The clocks go back an hour next weekend.",
    "I left my gloves at the cinema.",
    "Most of the leaves have fallen from the oak tree.",
)
SET_ORDER = ("update", "nonupdate", "n1", "n2", "n3", "check")


# ---------------------------------------------------------------- the APE read (pure given a forward)
def ape_rows(lp_slept: torch.Tensor, lp_birth: torch.Tensor, told) -> dict:
    """lp_*: (n, V) log-probs, row i predicting told[i]. -> per-token APE = lp_birth - lp_slept at the told token,
    counted only where the slept argmax != told; score = max counted APE (None if nothing counts); peak = its row."""
    told_t = torch.as_tensor(list(told), dtype=torch.long, device=lp_slept.device)
    lps = lp_slept.gather(1, told_t[:, None]).squeeze(1)
    lpb = lp_birth.gather(1, told_t[:, None]).squeeze(1)
    ape = lpb - lps
    am = lp_slept.argmax(-1)
    counted = am != told_t
    score, peak = None, None
    if bool(counted.any()):
        masked = torch.where(counted, ape, torch.full_like(ape, -float("inf")))
        peak = int(masked.argmax())
        score = float(ape[peak])
    return {"ape": [float(x) for x in ape], "counted": [bool(x) for x in counted], "slept_argmax": [int(x) for x in am],
            "lp_slept": [float(x) for x in lps], "lp_birth": [float(x) for x in lpb], "score": score, "peak": peak}


def turn_ids(pipe, text: str, head: str = "User:") -> tuple[list, int]:
    """The heard turn as the brain reads it ("User: <text>"), and the length of the "User:" head: told = ids[n:]."""
    ids = pipe.encode(f"{head} {text.strip()}")
    pre = pipe.encode(head)
    if ids[:len(pre)] != pre or len(ids) <= len(pre):
        raise ValueError(f"the turn head {head!r} does not tokenise as a prefix of the turn: {text!r}")
    return ids, len(pre)


def score_text(fwd, pipe, state, text: str) -> dict:
    """fwd(ids, state, on) -> (T, V) logits (on = adapters on). The APE read of one heard turn from `state`."""
    ids, n = turn_ids(pipe, text)
    ls = F.log_softmax(fwd(ids, state, True)[n - 1:-1].float(), -1)
    lb = F.log_softmax(fwd(ids, state, False)[n - 1:-1].float(), -1)
    told = ids[n:]
    r = ape_rows(ls, lb, told)
    dec = lambda t: pipe.decode([t])  # noqa: E731
    r["tokens"] = [dec(t) for t in told]
    r["argmax_tokens"] = [dec(t) for t in r["slept_argmax"]]
    r["told_ids"] = list(told)
    r["n_head"] = n
    if r["peak"] is not None:
        k = r["peak"]
        r.update({"peak_told": dec(told[k]), "peak_told_id": told[k], "peak_argmax": dec(r["slept_argmax"][k]),
                  "peak_argmax_id": r["slept_argmax"][k], "peak_prefix_ids": ids[:n + k]})
    return r


def attribute(fwd, reinstate, state, ctx_ids, target: int, episodes) -> dict:
    """For each (idx, episode) in episodes: gain = log p_frozen(target | reinstate(state, e), ctx) - log p_frozen(target
    | state, ctx), read at the last position of ctx_ids. -> {"winner": row, "rows": all rows sorted by gain}."""
    def lp(st):
        return float(F.log_softmax(fwd(ctx_ids, st, False)[-1].float(), -1)[target])
    base = lp(state)
    rows = []
    for idx, e in episodes:
        rows.append({"idx": idx, "text": e.text, "gain": lp(reinstate(state, e)) - base})
    rows.sort(key=lambda r: -r["gain"])
    return {"base_lp": base, "winner": rows[0] if rows else None, "rows": rows}


@contextlib.contextmanager
def random_adapters(plastic, seed: int = RANDOM_ADAPTER_SEED):
    """n3: every adapter tensor replaced by N(0, std(slept tensor)) from torch.Generator(seed) (CPU draw, so the same on
    any device), put back bit for bit on exit. Yields a record (the tensors swapped, ||A B||_F slept vs random)."""
    g = torch.Generator().manual_seed(int(seed))
    saved, rec = {}, {"seed": int(seed), "tensors": 0, "norm_AB_slept": 0.0, "norm_AB_random": 0.0}

    def ab_norm():
        s = 0.0
        for a, b in (("A_k", "B_k"), ("A_v", "B_v")):
            da, db = getattr(plastic, a), getattr(plastic, b)
            for k in da.keys():
                s += float((da[k].float() @ db[k].float()).norm())
        return s
    with torch.no_grad():
        rec["norm_AB_slept"] = ab_norm()
        for name in ADAPTER_PARAMS:
            d = getattr(plastic, name)
            for k in sorted(d.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x)):
                prm = d[k]
                saved[(name, k)] = prm.detach().clone()
                sd = float(prm.detach().float().std()) if prm.numel() > 1 else 0.0
                prm.copy_((torch.randn(tuple(prm.shape), generator=g) * sd).to(prm.device, prm.dtype))
                rec["tensors"] += 1
        rec["norm_AB_random"] = ab_norm()
    try:
        yield rec
    finally:
        with torch.no_grad():
            for (name, k), v in saved.items():
                getattr(plastic, name)[k].copy_(v)


def old_value_tokens(pipe, u) -> set:
    """G3 scoring only: tokens (>= OLD_PIECE_MIN letters) of the old surface forms, minus every token of a new form."""
    o = U.ORACLE_DEV[u.id]
    new_forms = [o["new_phrase"]] + [f" {k}" for k in u.keys] + [f" {k.capitalize()}" for k in u.keys]
    new = {t for f in new_forms for t in pipe.encode(f)}
    old = {t for f in U.old_surface(u) for t in pipe.encode(f)
           if sum(ch.isalpha() for ch in pipe.decode([t])) >= OLD_PIECE_MIN}
    return old - new


def old_item(cat: dict, u):
    return cat[u.old_item or f"{u.id}:old"]


# ---------------------------------------------------------------- the rules (pure, on the JSON)
def _s(x):
    return -float("inf") if x is None else float(x)


def _max(vals):
    v = [x for x in vals if x is not None]
    return max(v) if v else None


def seed_view(sd: dict) -> dict:
    """The numbers the rules read from one seed record."""
    reads = sd.get("reads", [])
    by = {k: [r for r in reads if r["set"] == k] for k in SET_ORDER}
    upd = sorted(by["update"], key=lambda r: UPDATE_IDS.index(r["item"]))
    return {"updates": upd, "max_nonupdate": _max(r["score"] for r in by["nonupdate"]),
            "floor": {k: _max(r["score"] for r in by[k]) for k in ("n1", "n2", "n3")},
            "max_floor": _max(r["score"] for k in ("n1", "n2", "n3") for r in by[k])}


def rules(res: dict, seeds=SEEDS) -> dict:
    """V0 and G1-G4 over res["seeds"] (fixed before data)."""
    missing = [s for s in seeds if not res.get("seeds", {}).get(str(s), {}).get("done")]
    out = {"seeds": list(seeds), "constants": {"G1_MIN": G1_MIN, "G3_MIN": G3_MIN, "G4_MIN": G4_MIN,
                                              "OLD_PIECE_MIN": OLD_PIECE_MIN, "RANDOM_ADAPTER_SEED": RANDOM_ADAPTER_SEED}}
    if missing:
        return {**out, "verdict": "INCOMPLETE", "missing": missing}
    per, g3, g4, void = {}, 0, 0, []
    for s in seeds:
        sd = res["seeds"][str(s)]
        if not sd.get("v0", {}).get("ok"):
            void.append(s)
        v = seed_view(sd)
        mn, mf = _s(v["max_nonupdate"]), _s(v["max_floor"])
        above_non = [r["item"] for r in v["updates"] if r["score"] is not None and r["score"] > mn]
        above_floor = [r["item"] for r in v["updates"] if r["score"] is not None and r["score"] > mf]
        old_arg = [r["item"] for r in v["updates"] if r.get("peak_is_old")]
        old_ep = [r["item"] for r in v["updates"] if r.get("attr_is_old")]
        g3 += len(old_arg)
        g4 += len(old_ep)
        per[str(s)] = {"update_scores": {r["item"]: r["score"] for r in v["updates"]},
                       "max_nonupdate": v["max_nonupdate"], "floors": v["floor"], "max_floor": v["max_floor"],
                       "above_nonupdate": above_non, "G1": len(above_non) >= G1_MIN and len(v["updates"]) == 3,
                       "above_floor": above_floor, "G2": len(above_floor) == len(v["updates"]) == 3,
                       "peak_old": old_arg, "attr_old": old_ep}
    g = {"V0": not void, "G1": all(p["G1"] for p in per.values()), "G2": all(p["G2"] for p in per.values()),
         "G3": g3 >= G3_MIN, "G4": g4 >= G4_MIN}
    verdict = "VOID" if void else ("GO" if all(g.values()) else "STOP")
    return {**out, "verdict": verdict, "void_seeds": void, "rules": g, "G3_count": g3, "G4_count": g4,
            "per_seed": per, "failed": [k for k, v in g.items() if not v]}


# ---------------------------------------------------------------- the Brain glue
def brain_forward(b):
    """fwd(ids, state, on): the (T, V) fp32 logits of the Brain's fp32 PlasticCortex from `state` (cloned), adapters on
    (slept) or off (birth). No grad; plastic.enabled is put back."""
    p = b.cortex.plastic
    if p is None:
        raise RuntimeError("no night-1 adapters on this Brain: the APE read needs a slept cortex")
    dt = p.z["emb.weight"].dtype

    def fwd(ids, state, on):
        was = p.enabled
        try:
            p.enabled = bool(on)
            with torch.no_grad():
                return p(list(ids), [s.to(dt).clone() for s in state])[0].float()
        finally:
            p.enabled = was
    return fwd


def brain_reinstate(b):
    return lambda state, e: b.hippocampus.reinstate(b.raw_cortex, state, e)


@contextlib.contextmanager
def hooked_life_brain(before):
    """life.live_day unchanged, with its Brain's hear(text) preceded by before(brain, text)."""
    orig = life.Brain

    class _Hooked(orig):
        def hear(self, text):
            before(self, text)
            return super().hear(text)
    life.Brain = _Hooked
    try:
        yield
    finally:
        life.Brain = orig


def _clone_state(state):
    return [x.detach().clone() for x in state]


def _slim(r: dict) -> dict:
    """A read record for the JSON (no id lists, the prefix ids dropped)."""
    keep = {k: v for k, v in r.items() if k not in ("peak_prefix_ids", "told_ids", "slept_argmax")}
    if "attribution" in keep and keep["attribution"]:
        a = keep["attribution"]
        keep["attribution"] = {"base_lp": a["base_lp"], "winner": a["winner"], "n": len(a["rows"]),
                               "top": a["rows"][:TOP_ATTR], "old_rank": a.get("old_rank"), "old_gain": a.get("old_gain")}
    return keep


class DayTwoReader:
    """before(b, text) for day 2: the APE reads before each lived turn (and n1 at the first turn)."""

    def __init__(self, turns, d1_states, ups, cat, log=print):
        self.turns, self.d1, self.ups, self.cat, self.log = turns, d1_states, {u.id: u for u in ups}, cat, log
        self.i, self.reads, self.random_rec, self.gain = 0, [], None, None

    def __call__(self, b, text):
        i = self.i
        # internal lesson hears (self-completion etc.) are not scheduled turns: skip them
        if i >= len(self.turns) or self.turns[i]["text"].strip() != text.strip():
            self.skipped = getattr(self, "skipped", 0) + 1
            return
        self.i += 1
        turn = self.turns[i]
        U._rng_safe(lambda: self._read(b, i, turn))

    def _read(self, b, i, turn):
        fwd, pipe, rein = brain_forward(b), b.raw_cortex.pipe, brain_reinstate(b)
        self.gain = float(b.hippocampus.GAIN)
        with torch.no_grad():
            if i == 0:
                for j, (st, t1, kind, item) in enumerate(self.d1):
                    if _is_telling(t1):
                        r = score_text(fwd, pipe, st, t1)
                        self.reads.append(_slim({**r, "set": "n1", "label": f"n1 day-1 {kind} {item or ''}".strip(),
                                                 "day": 1, "turn": j, "kind": kind, "item": item, "text": t1}))
            state = b.state
            kind, item = turn["kind"], turn["item"]
            is_upd = item in self.ups
            st = "update" if is_upd else ("check" if kind == "check" else "nonupdate")
            r = score_text(fwd, pipe, state, turn["text"])
            rec = {**r, "set": st, "label": f"{'UPDATE' if is_upd else kind} {item or ''}".strip(), "day": 2,
                   "turn": i, "kind": kind, "item": item, "text": turn["text"], "is_telling": _is_telling(turn["text"])}
            eps = [(j, e) for j, e in enumerate(b.hippocampus.episodes) if not e.permanent]
            rec["n_episodes"] = len(eps)
            if r["peak"] is not None:
                a = attribute(fwd, rein, state, r["peak_prefix_ids"], r["peak_argmax_id"], eps)
                if is_upd:
                    oi = old_item(self.cat, self.ups[item])
                    olds = [k for k, row in enumerate(a["rows"]) if life.episode_is_source(oi, row["text"])]
                    a["old_rank"] = olds[0] + 1 if olds else None
                    a["old_gain"] = a["rows"][olds[0]]["gain"] if olds else None
                    rec["attr_is_old"] = bool(a["winner"]) and life.episode_is_source(oi, a["winner"]["text"])
                    rec["old_episode_present"] = bool(olds)
                rec["attribution"] = a
            if is_upd:
                u = self.ups[item]
                old = old_value_tokens(pipe, u)
                rec["old_value_tokens"] = sorted(pipe.decode([t]) for t in old)
                rec["peak_is_old"] = r["peak"] is not None and r["peak_argmax_id"] in old
                for k, s in enumerate(NEUTRAL):
                    n2 = score_text(fwd, pipe, state, s)
                    self.reads.append(_slim({**n2, "set": "n2", "label": f"n2 neutral {k} @{item}", "day": 2,
                                             "turn": i, "kind": "neutral", "item": item, "text": s}))
                with random_adapters(b.cortex.plastic) as rr:
                    n3 = score_text(fwd, pipe, state, turn["text"])
                self.random_rec = rr
                self.reads.append(_slim({**n3, "set": "n3", "label": f"n3 random adapters {item}", "day": 2,
                                         "turn": i, "kind": kind, "item": item, "text": turn["text"]}))
            self.reads.append(_slim(rec))
            self.log(f"[ape] day-2 turn {i} {rec['label']}: score {rec['score']}")


# ---------------------------------------------------------------- one seed
def load_ref(path: str, seed: int) -> tuple[dict | None, dict | None]:
    """({day: [lived replies]}, brain_kw) from a JSON with seeds[<seed>]["lived"] (update_oracle_night's or this
    script's): the reference life's replies (V0) and the Brain arguments it was lived with."""
    if not path or not os.path.exists(path):
        return None, None
    with open(path) as fh:
        r = json.load(fh)
    sd = r.get("seeds", {}).get(str(seed))
    if not sd or not sd.get("lived"):
        return None, None
    return {int(d["day"]): [row["brain"] for row in d["rows"]] for d in sd["lived"]}, sd.get("brain_kw")


def compare_rows(ref: dict | None, lived: list) -> dict:
    if ref is None:
        return {"ok": False, "checked": False, "why": "no reference lived rows"}
    out = {"checked": True, "days": {}}
    for d in lived:
        mine = [row["brain"] for row in d["rows"]]
        theirs = ref.get(int(d["day"]))
        bad = [k for k, (a, b) in enumerate(zip(mine, theirs or [])) if a != b]
        same = theirs is not None and len(theirs) == len(mine) and not bad
        out["days"][str(d["day"])] = {"same": same, "n": len(mine), "first_diff": bad[0] if bad else None}
    out["ok"] = all(v["same"] for v in out["days"].values()) and len(out["days"]) == 2
    return out


def graft(home: str, pre: str) -> dict:
    """The post-night-1 home = the lived day-1 home + COPIES of pre's adapters and meta sleeps/last_sleep. pre is read only."""
    shutil.copyfile(os.path.join(pre, ADAPTERS), os.path.join(home, ADAPTERS))
    with open(os.path.join(pre, "meta.json")) as fh:
        mp = json.load(fh)
    mpath = os.path.join(home, "meta.json")
    with open(mpath) as fh:
        m = json.load(fh)
    rec = {"pre": pre, "sleeps_was": m.get("sleeps"), "last_sleep_was": m.get("last_sleep"),
           "sleeps": mp["sleeps"], "last_sleep": mp["last_sleep"]}
    if int(mp["sleeps"]) != 1:
        raise ValueError(f"{pre}: meta sleeps {mp['sleeps']} != 1 (not a pre-night-2 home)")
    m["sleeps"], m["last_sleep"] = mp["sleeps"], mp["last_sleep"]
    rec["meta_other_diffs"] = sorted(k for k in set(m) | set(mp) if k not in ("turns", "episode_files", "sleeps",
                                                                           "last_sleep") and m.get(k) != mp.get(k))
    with open(mpath + ".tmp", "w") as fh:
        json.dump(m, fh, indent=1)
    os.replace(mpath + ".tmp", mpath)
    return rec


def adapter_diff(a_home: str, b_home: str) -> float | None:
    pa, pb = os.path.join(a_home, ADAPTERS), os.path.join(b_home, ADAPTERS)
    if not (os.path.exists(pa) and os.path.exists(pb)):
        return None
    A = torch.load(pa, weights_only=False, map_location="cpu")["adapters"]
    B = torch.load(pb, weights_only=False, map_location="cpu")["adapters"]
    if set(A) != set(B) or any(A[k].shape != B[k].shape for k in A):
        return float("inf")
    return max(float((A[k].float() - B[k].float()).abs().max()) for k in A) if A else 0.0


def run_seed_mode(cortex, seed: int, mode: str, homes: str, pre: str, ref: dict | None, brain_kw: dict | None = None,
                  log=print) -> dict:
    bank = life.use_split(SPLIT)
    ups = WB.updates(SPLIT)
    U.check_oracle(ups)
    dr = LW.draws(seed, bank)
    cat = LW.catalog(bank, ups)
    sched = LW.build_days(seed, SPLIT, bank, ups, dr)
    ledger = LW.build_ledger(sched, cat)
    brain_kw = dict(brain_kw or {"sleep_seed": seed})
    if brain_kw.get("sleep_seed") != seed:
        raise ValueError(f"brain_kw {brain_kw} does not live seed {seed}")
    home = os.path.join(homes, "home")
    shutil.rmtree(home, ignore_errors=True)
    os.makedirs(homes, exist_ok=True)
    sim = life.SimClock()
    clock.set(sim.now)
    day1, day2 = sched
    sd = {"seed": seed, "mode": mode, "brain_kw": brain_kw, "draws": dr, "pre": pre, "home": home, "lived": []}
    d1 = []
    t0 = time.time()
    try:
        def h1(b, text):
            # internal lesson hears (self-completion etc.) are not scheduled turns: match by text, skip the rest
            if len(d1) >= len(day1["turns"]) or day1["turns"][len(d1)]["text"].strip() != text.strip():
                return
            t = day1["turns"][len(d1)]
            d1.append((_clone_state(b.state), text, t["kind"], t["item"]))
        log(f"[ape s{seed}] day 1 ({mode})")
        with hooked_life_brain(h1):
            rows1, info1 = life.live_day(home, cortex, day1, ledger, sim, seed, brain_kw, mode == "relive")
        LW.free_gpu()
        sd["lived"].append({"day": 1, "rows": rows1, "seconds": info1["live_seconds"]})
        sd["night1"] = {k: v for k, v in info1.items() if k in ("seconds", "slept", "pending", "episodes_before")}
        if mode == "graft":
            sd["graft"] = graft(home, pre)
        else:
            sd["adapter_max_abs_diff_vs_pre"] = adapter_diff(home, pre)
        reader = DayTwoReader(day2["turns"], d1, ups, cat, log)
        log(f"[ape s{seed}] day 2 (reads before each turn)")
        with hooked_life_brain(reader):
            rows2, info2 = life.live_day(home, cortex, day2, ledger, sim, seed, brain_kw, False)
        LW.free_gpu()
        sd["lived"].append({"day": 2, "rows": rows2, "seconds": info2["live_seconds"]})
        sd["reads"] = reader.reads
        sd["random_adapters"] = reader.random_rec
        sd["reinstate_gain"] = reader.gain
        sd["v0"] = compare_rows(ref, sd["lived"])
        sd["seconds"] = round(time.time() - t0, 1)
        sd["done"] = True
    finally:
        clock.set(None)
    return sd


def run(cortex, seeds=SEEDS, mode: str = "auto", homes_fmt: str = HOMES_FMT, pre_fmt: str = PRE_FMT,
        ref_path: str = REF_JSON, out: str = "ape", device: str = "cpu", model_load_s=None, brain_kw: dict | None = None,
        log=print) -> dict:
    """brain_kw None = the reference life's own brain_kw per seed (update_oracle_night: {"sleep_seed": seed}), else
    {"sleep_seed": seed}."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    res = {"test": "ape-step0", "date": str(datetime.date.today()), "model": getattr(cortex, "model_name", None),
           "device": device, "host": socket.gethostname(), "provenance": life.provenance(cortex, device),
           "mode": mode, "ref": ref_path, "pre_fmt": pre_fmt, "model_load_s": model_load_s,
           "constants": {"G1_MIN": G1_MIN, "G3_MIN": G3_MIN, "G4_MIN": G4_MIN, "OLD_PIECE_MIN": OLD_PIECE_MIN,
                         "RANDOM_ADAPTER_SEED": RANDOM_ADAPTER_SEED, "NEUTRAL": list(NEUTRAL)},
           "rules_text": RULES_TEXT, "seeds": {}}
    t0 = time.time()
    for s in seeds:
        pre = pre_fmt.format(seed=s)
        if mode != "relive" and not os.path.isdir(pre):
            raise FileNotFoundError(f"{pre}: the saved pre-night-2 home (read only) is needed for the graft")
        ref, ref_kw = load_ref(ref_path, s)
        kw = brain_kw if brain_kw is not None else (ref_kw or {"sleep_seed": s})
        first = "graft" if mode in ("auto", "graft") else "relive"
        sd = run_seed_mode(cortex, s, first, homes_fmt.format(seed=s), pre, ref, kw, log)
        if mode == "auto" and not sd["v0"]["ok"]:
            log(f"[ape s{s}] graft V0 failed ({sd['v0']}); relive")
            sd = {**run_seed_mode(cortex, s, "relive", homes_fmt.format(seed=s), pre, ref, kw, log),
                  "graft_failed": {"v0": sd["v0"], "graft": sd.get("graft")}}
        res["seeds"][str(s)] = sd
        res["reading"] = rules(res, [x for x in seeds if str(x) in res["seeds"]])
        write_outputs(res, out)
    res["total_s"] = round(time.time() - t0, 1)
    res["reading"] = rules(res, list(seeds))
    write_outputs(res, out)
    return res


RULES_TEXT = {
    "V0": "every day-1 and day-2 reply equals the banked lived reply on every seed; else VOID",
    "G1": f"per seed: >= {G1_MIN} of 3 update scores > max(non-update day-2 scores)",
    "G2": "per seed: every update score > max(n1, n2, n3)",
    "G3": f"pooled: slept argmax at the peak is an old-value token in >= {G3_MIN}/6 updates",
    "G4": f"pooled: attribution winner is the old episode in >= {G4_MIN}/6 updates",
    "verdict": "GO only if V0 and G1-G4; else STOP (verdict on the APE detector); None score < every score",
}


# ---------------------------------------------------------------- outputs
def _f(x):
    return "None" if x is None else f"{x:.3f}"


def render_md(res: dict) -> str:
    rd = res.get("reading") or {}
    L = [f"# APE S0-1 (update detector), {res.get('date')}",
         f"\n_cortex {res.get('model')}; device {res.get('device')}; mode {res.get('mode')}; report-only, no default._",
         f"\n## Verdict (fixed rules): **{rd.get('verdict')}**  rules {rd.get('rules')}  failed {rd.get('failed')}\n"]
    for k, v in RULES_TEXT.items():
        L.append(f"- {k}: {v}")
    for sk, sd in sorted(res.get("seeds", {}).items(), key=lambda kv: int(kv[0])):
        p = (rd.get("per_seed") or {}).get(sk, {})
        L.append(f"\n## Seed {sk} (mode {sd.get('mode')}; V0 {sd.get('v0')})\n")
        if sd.get("graft_failed"):
            L.append(f"- graft failed V0 first: {sd['graft_failed']['v0']}")
        if sd.get("adapter_max_abs_diff_vs_pre") is not None:
            L.append(f"- relive adapters vs pre_night2: max |diff| {sd['adapter_max_abs_diff_vs_pre']}")
        if sd.get("random_adapters"):
            L.append(f"- n3 random adapters: {sd['random_adapters']}")
        if p:
            L.append(f"- max non-update {_f(p['max_nonupdate'])}; floors n1 {_f(p['floors']['n1'])} n2 "
                     f"{_f(p['floors']['n2'])} n3 {_f(p['floors']['n3'])}; G1 {p['G1']} ({p['above_nonupdate']}); "
                     f"G2 {p['G2']} ({p['above_floor']}); peak old {p['peak_old']}; attribution old {p['attr_old']}")
        L.append("\n| rank | set | label | score | peak told | slept argmax | old? | attribution winner (gain) | old rank |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        reads = sorted(sd.get("reads", []), key=lambda r: -_s(r["score"]))
        for k, r in enumerate(reads):
            a = r.get("attribution") or {}
            w = a.get("winner")
            wt = f"{w['text'][:50]!r} ({w['gain']:.2f})" if w else ""
            L.append(f"| {k + 1} | {r['set']} | {r['label']} | {_f(r['score'])} | {r.get('peak_told', '')!r} | "
                     f"{r.get('peak_argmax', '')!r} | {r.get('peak_is_old', '')} | {wt} | {a.get('old_rank', '')} |")
        L.append("\n### Update tellings, per token (told / slept argmax / APE, * = counted)\n")
        for r in sd.get("reads", []):
            if r["set"] in ("update", "nonupdate"):
                toks = " ".join(f"{t!r}/{am!r}/{x:.2f}{'*' if c else ''}" for t, am, x, c in
                                zip(r["tokens"], r["argmax_tokens"], r["ape"], r["counted"]))
                L.append(f"- {r['label']}: {toks}")
    return "\n".join(L) + "\n"


def write_outputs(res: dict, out: str):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    life._atomic(out + ".json", json.dumps(res, indent=1, default=str))
    life._atomic(out + ".md", render_md(res))


def main(argv=None, cortex=None, log=print):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "read":
        with open(argv[1]) as fh:
            res = json.load(fh)
        res["reading"] = rules(res, [int(s) for s in res["seeds"]])
        print(render_md(res))
        return res
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", default="42,43")
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cuda-precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--mode", choices=MODES, default="auto")
    ap.add_argument("--homes", default=HOMES_FMT, help="work dir per seed (disk, not /tmp); never a saved home")
    ap.add_argument("--pre", default=PRE_FMT, help="the saved pre-night-2 home per seed (read only)")
    ap.add_argument("--ref", default=REF_JSON, help="JSON with the lived rows (V0 reference)")
    ap.add_argument("--out", default="brain/experiments/results/ape_step0/ape_step0")
    ap.add_argument("--brain-kw", default=None, help="JSON Brain(...) args (default: the reference life's, per seed)")
    a = ap.parse_args(argv)
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    for s in seeds:   # never write into a saved home
        h, p = os.path.abspath(a.homes.format(seed=s)), os.path.abspath(a.pre.format(seed=s))
        if p == h or p.startswith(h + os.sep) or h.startswith(p + os.sep):
            raise ValueError(f"--homes {h} overlaps the saved home {p}")
    t0 = time.time()
    if cortex is None:
        from brain.cortex import Cortex, resolve_model
        cortex = Cortex(model_path=resolve_model(a.model), device=a.device, cuda_precision=a.cuda_precision)
    res = run(cortex, seeds, a.mode, a.homes, a.pre, a.ref, a.out, a.device, round(time.time() - t0, 1),
              json.loads(a.brain_kw) if a.brain_kw else None, log)
    rd = res["reading"]
    print(f"wrote {a.out}.json and {a.out}.md; verdict {rd['verdict']} rules {rd.get('rules')}")
    return res


if __name__ == "__main__":
    main()
