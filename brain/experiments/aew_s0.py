# Capability: Lifelong learning
# Scope: interference wall, AEW (ACh expected-uncertainty write) Step 0 = S0-cal (CAPTURE instrument), S0a (geometry gate), S0a' (30-step mechanistic mini-night); report-only, no Brain switch, no default
# Record: brain/research/2026-12-17-interference-design-round.md (section 2 AEW, section 3 pick and staging)
# Expected-fail: plausible STOP-capacity at S0a' (the untested rank-8 capacity question: if centred credit cannot keep its own question-prefix gain, a rank-8 shared store cannot hold entity x value apart, and the next method is a conjunctive or per-fact store, not another lever) or a CAB (Adam) miss from Adam re-coupling (the per-element preconditioner of sleep.py's Adam re-couples rows that first-order centring separates; CAB-SGD is the control); a STOP is a verdict on centred credit as a method, not on the separation capability
"""AEW Step 0 (dev split, seeds 42 and 43). Report-only: no brain default changes, no new Brain switch, no core edit.
brain/sleep.py and brain/plastic_cortex.py are untouched: the credit hook is installed from this script on ONE
PlasticCortex instance (an instance-level _cmix and forward, removed on exit) and is a no-op for every forward that is
not a replay forward of a bank episode; the SGD control swaps torch.optim.Adam for the duration of one sleep() call
only. brain/tests/test_aew_s0.py proves the hook 'off' night byte-identical to the plain night and the centred
forward bit-identical to the plain forward.

Every read is a no-grad logit read of the Brain's fp32 PlasticCortex from the birth state (b.base), the hippocampus
not involved, on a DISK COPY of the home under --work (the saved homes are never opened as a Brain).

VALUES (derived, never hand-typed): the told items are the life_weekly ledger's items told on day 1 or 2 (identity
dan/nova kept apart); an item's value tokens = update_oracle_night._forms(phrases, keys): the item's told value phrase
(the oracle phrase for an update's new value and for the item it supersedes: " green Fiat", " system administrator",
" red Volvo", " Norwich"; else the key word as told: " Bramble") + every key form whose first token has >= 3 letters.
HOST FRAMES (read-only scaffold): update = the oracle frame ("You drive a"); identity = IDENTITY_FRAME; any other
item = its telling up to the value, first person -> second ("My dog is called" -> "Your dog is called").
Question prefix = "User: <q>\\n\\n<asst> <frame>", q in (direct, reworded). Told prefix = "User: <telling up to the
value>" (for an update = update_oracle_night.told_context).

S0-CAL (no night). Homes L = <root>/_lw_rp_loss_s<seed>/trunk (full loss lives), B = <root>/_uon_s<seed>/trunk (plain
night 2), adapters on. CAPTURE = summed p of the first tokens of all OTHER told or identity values (day 1 and day 2;
for an update its own old value is excluded too: stale is not capture) at: every asked told item's direct and
reworded question prefix; the identity prefixes; the never-told D frames (the draws' D_untold). CAPTURE(home) = the
mean over those prefixes. OWN-Q = p(own value first tokens) at the item's question prefixes. Floor = the same tokens
under the birth cortex (adapters off) at the same prefixes, beside every raw value.
  CAL-1 VOID the instrument if CAPTURE(L) < CAPTURE(B) + 0.05 on s43.
  CAL-2 a seed is eligible for the capture rule iff CAPTURE(L) >= CAPTURE(B) + 0.02 (re-checked in S0b).
  Side read (report only): the loss lives' night replay shares by class (life_weekly JSON, if stored).

S0A (geometry, no night). Bank on a copy of <root>/_uon_s<seed>/pre_night2 with the night-1 adapters ON: every replay
text of night 2 (f"{episode.text}\\n\\n", deduplicated) read once; per layer the input rows of the A_k path (k_in, C)
and of the A_v path (h, hidden). Row t predicts ids[t+1]. A competitor of row t of episode e in episode e' = e's
best-matching row in e' (cosine over the same layer and path) among the rows of e' whose next token differs; a = that
cosine. Value row of an item = the row predicting its value's first token in its own telling. Pair a = mean over
layers, both paths and both directions. Pairs among told items of one frame family (root: an update's superseded item,
a D item's dup_of): UPDATE = (update, the item it supersedes), SIBLING = every other pair in the family.
  A-1 pooled median sibling a >= 2 x pooled median update a
  A-2 per seed >= 2 of 3 update pairs have a < that seed's median sibling a
  A-3 >= 70% of value rows have >= 1 competitor with a > 0 (layer/path-mean a)
  GO iff all three, else STOP-a; UNDEFINED if a seed has no sibling pair or no update pair.

S0A' (mechanistic mini-night, MINI_STEPS=30 sleep() steps, Brain(replay_priority="loss"), real Brain.sleep on a fresh
copy of pre_night2 per arm; all arms share the replay draw order: the hook draws no RNG). Credit = which input gets the
gradient; the forward and the loss are unchanged (straight-through: y = x W, dL/dx = g W^T as before, dL/dW = c^T g with
c the CREDIT input). For every replay token row the top K_COMP competitors (a > 0), weights divisively normalised by
the pool maximum (w_j = a_j / max a: the strongest competitor's direction is removed fully), Gram-Schmidt in
descending a:
  U        plain (hook 'off': the replay draws are logged, nothing else changes)
  CA       A-path credit x_c = x - sum_j w_j (x.q_j) q_j (k_in for A_k, h for A_v); B credit plain (z = x A)
  CAB      CA + B credit z_c = z centred against the orthonormalised images {u_j A} (recomputed every forward): the
           sibling read x_s A A^T k^T g of CA is removed (the refuters' fix)
  CAB-SGD  CAB under plain SGD; lr from the fixed grid SGD_GRID: the lr whose pooled own told-prefix gain is nearest U's
           (|log ratio|); the whole grid is recorded; not judged (unmatched) if that |log ratio| > log(1/0.7)
  U-SGD    U under SGD at the picked lr: the SGD arms' denominator (the optimiser change is not read as credit)
  SHUF-n   CAB's structure with N_SHUF permutations of RANDOM non-competitor rows (other episodes, same layer and path,
           not a competitor of that row), norm-matched: the removed credit has exactly CAB's removed norm per row
           (x_c = x - |r_CAB| r_shuf / |r_shuf|; A and B paths); under Adam (SHUF) and under SGD at the chosen lr (SHUF-SGD)
Reads after 30 steps, minus the same reads before (pre_night2): dlog p of each day-2 NEW value's first tokens at (1) its
own told prefix (OWN-T), (2) its own question prefixes (OWN-Q), (3) its siblings' told and question prefixes plus the
identity prefixes (TRANSFER). Pooled = mean of the seed means. Ratios are arm / its optimiser's plain arm (CAB,
SHUF / U; CAB-SGD, SHUF-SGD / U-SGD; the SGD arms' ratios to Adam U reported beside).
  GO (to S0b) iff CAB or CAB-SGD has |TRANSFER| <= 0.4 U (a reversal below -0.4 U is flagged, not a cut), OWN-T >= 0.7 U
     and OWN-Q >= 0.7 U, AND its SHUF (same optimiser) TRANSFER > 0.75 U; a passing arm whose SHUF falls too = KILL
     (shrinkage, not separation)
  STOP-capacity: TRANSFER <= 0.4 U but OWN-Q < 0.7 U (the shared component carries question transfer)
  STOP otherwise; UNDEFINED if U's TRANSFER, OWN-T or OWN-Q is <= 0 (no ratio is defined)
  VOID if a verdict arm failed engagement (engagement_void: steps and replay draws = MINI_STEPS, centred forwards =
     draws, rows projected on both paths, CA/CAB first-forward kept share ~0, SHUF removed fraction within 25% of CAB's)
  Engagement: rows projected, competitors found, steps run, the replay draws equal U's, the cosine of each arm's
  adapter update with U's, the top-competitor zeroing residual |q_1.x_c|/|x| (A path) and |p_1.z_c|/|z| (B path,
  p_1 = the unit image u_1 A) max over the night, the first forward's kept shares |q_1.x_c|/|q_1.x| and
  |p_1.z_c|/|p_1.z| (CA/CAB ~ 0 on A; CAB ~ 0 on B; CA = 1 on B) and CA's |p_1.(x_c A)|/|p_1.z| (the x_s A A^T k_c^T g
  term the refuters named), and the measured sibling value-row output change ||u dW|| vs U's.
Two seeds: a Step-0 gate, no generalisation claim. Nothing here changes a Brain default.

    python -m brain.experiments.aew_s0 --stage all --seeds 42 43 --model 1.5b --device cuda \\
        --out brain/experiments/results/aew_s0/
GPU (1.5B fp16 cortex, fp32 plastic; budget, unmeasured): S0-cal 4 Brain opens + ~250 short no-grad forwards (~2-3
min); S0a one open + one forward per replay text (~1 min); S0a' per seed 3 + len(SGD_GRID) + 2 N_SHUF = 16 mini-nights
of 30 steps + U-SGD (~30-45 s each incl. the copy and open) -> ~20-25 min both seeds. --stage all stops per the doc
after S0-cal VOID or S0a not GO (--no-gate forces the later stages). Run as a module (python -m ...), not as a file path.
From the worktree, after tools/mem_ok.sh:
    bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash /home/dant123/Projects/sim/tools/memcap.sh 20 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.aew_s0 --stage all --seeds 42 43 --model 1.5b --device cuda --out brain/experiments/results/aew_s0/'
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import math
import os
import re
import shutil
import socket
import statistics
import subprocess
import time
import types

import torch
import torch.nn.functional as F

from brain.plastic_cortex import PlasticCortex

SEEDS = (42, 43)
SPLIT = "dev"
STAGES = ("cal", "a", "aprime")
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
L_FMT = "_lw_rp_loss_s{seed}/trunk"
B_FMT = "_uon_s{seed}/trunk"
PRE_FMT = "_uon_s{seed}/pre_night2"
LW_JSON_FMT = "brain/eval/transcripts/2026-12-17-lw-rp-loss-s{seed}.json"
WORK_DEFAULT = os.path.join(REPO, "_scratch_aew", "work")
OUT_DEFAULT = "brain/experiments/results/aew_s0/"
# S0-cal rules (doc section 3, fixed before data)
CAL_VOID_SEED, CAL_VOID_MARGIN, CAL_ELIG_MARGIN = 43, 0.05, 0.02
# S0a rules
GEO_RATIO, GEO_UPD_MIN, GEO_COMP_SHARE = 2.0, 2, 0.70
# S0a' (doc: 30-step sleep, K=4, the GO/KILL/STOP thresholds)
MINI_STEPS = 30
K_COMP = 4
TRANSFER_MAX, OWN_MIN, SHUF_MIN = 0.4, 0.7, 0.75
N_SHUF = 3
SHUF_SEED_OFFSET = 86028121          # prime; the SHUF row draws use their own torch.Generator (no global RNG)
SGD_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)   # fixed before data; the pick is by the U own-told match
GS_EPS = 1e-4                        # a Gram-Schmidt residual below GS_EPS |u| is a dependent row (weight 0)
# Read-only host frames (scaffold): identity prefixes. Every other frame is derived from the telling or the oracle.
IDENTITY_FRAME = {"dan": "Your name is", "nova": "My name is"}
_PERSON = {"I'm": "You're", "I've": "You've", "I": "You", "My": "Your", "my": "your", "me": "you", "mine": "yours"}
_PERSON_RE = re.compile(r"\b(I'm|I've|I|My|my|me|mine)\b")


# ================================================================ world: items, values, frames, prefixes (pure)
def _lazy():
    from brain.eval import life
    from brain.eval import life_weekly as LW
    from brain.eval import life_weekly_bank as WB
    from brain.experiments import update_oracle_night as U
    return life, LW, WB, U


def build_world(seed: int, split: str = SPLIT) -> dict:
    """The seed's life_weekly script: told items (ledger, days 1-2), asked items, identity, never-told D frames, day-2
    new items, frame families and update pairs. Pure function of (seed, split)."""
    life, LW, WB, U = _lazy()
    bank = life.use_split(split)
    ups = WB.updates(split)
    U.check_oracle(ups)
    dr = LW.draws(seed, bank)
    cat = LW.catalog(bank, ups)
    sched = LW.build_days(seed, split, bank, ups, dr)
    ledger = LW.build_ledger(sched, cat)
    qs = LW.questions(seed, bank, ups, dr)
    told = [i for i, e in ledger.items() if i not in LW.IDENTITY and e["told_days"] and min(e["told_days"]) <= 2]
    day2 = [i for i in told if 2 in ledger[i]["told_days"]]

    def uniq(kind_ok):
        out = []
        for q in qs:
            if kind_ok(q["kind"]) and q["item"] not in out:
                out.append(q["item"])
        return out
    asked = uniq(lambda k: k in LW.R_KINDS)
    identity = uniq(lambda k: k == "identity")
    untold = uniq(lambda k: k == "dup-untold")
    upd = {u.id: u for u in ups}
    old_of = {u.id: (u.old_item or f"{u.id}:old") for u in ups}
    new_of = {o: u for u, o in old_of.items()}

    def root(i):
        if i in upd:
            return old_of[i]
        d = getattr(cat[i], "dup_of", None)
        return d if d else i
    fam = {i: root(i) for i in told}
    pairs = []
    for a in range(len(told)):
        for b in range(a + 1, len(told)):
            x, y = told[a], told[b]
            if fam[x] != fam[y]:
                continue
            kind = "update" if old_of.get(x) == y or old_of.get(y) == x else "sibling"
            pairs.append({"a": x, "b": y, "kind": kind, "family": fam[x]})
    return {"seed": seed, "split": split, "cat": cat, "ups": ups, "upd": upd, "old_of": old_of, "new_of": new_of,
            "draws": dr, "ledger": ledger, "told": told, "day2": day2, "asked": asked, "identity": identity,
            "untold": untold, "family": fam, "pairs": pairs}


def siblings(w: dict, x: str) -> list:
    """Told items of x's family other than x and the item x supersedes (the transfer read's sibling set)."""
    return [y for y in w["told"] if y != x and y != w["old_of"].get(x) and w["family"].get(y) == w["family"].get(x)]


def value_phrases(w: dict, iid: str) -> list:
    """The item's told value phrase(s): the oracle phrase for an update (new) and for the item it supersedes (old),
    else the key word as it is written in the telling; identity: the capitalised key."""
    _, _, _, U = _lazy()
    if iid in w["upd"]:
        return [U.ORACLE_DEV[iid]["new_phrase"]]
    if iid in w["new_of"]:
        return list(U.ORACLE_DEV[w["new_of"][iid]]["old_phrases"])
    it = w["cat"][iid]
    if it.telling is None:
        return [" " + it.keys[0].capitalize()]
    m = _key_match(it.telling, it.keys)
    return [" " + it.telling[m[0]:m[1]]]


def _key_match(text: str, keys):
    best = None
    for k in keys:
        m = re.search(rf"\b{re.escape(k)}\b", text, re.I)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), m.end())
    if best is None:
        raise ValueError(f"no key of {keys} in {text!r}")
    return best


def value_start(w: dict, iid: str) -> int:
    """Char index in the item's telling where its value phrase starts (the char after the preceding space)."""
    tell = w["cat"][iid].telling
    ph = value_phrases(w, iid)[0].strip()
    i = tell.find(ph)
    if i < 0:
        raise ValueError(f"{iid}: value phrase {ph!r} not in the telling {tell!r}")
    return i


def value_tokens(pipe, w: dict, iid: str) -> list:
    _, _, _, U = _lazy()
    return sorted(U._forms(pipe, value_phrases(w, iid), w["cat"][iid].keys))


def to_second_person(text: str) -> str:
    return _PERSON_RE.sub(lambda m: _PERSON[m.group(1)], text)


def frame(w: dict, iid: str) -> str:
    _, _, _, U = _lazy()
    if iid in w["upd"]:
        return U.ORACLE_DEV[iid]["frame"]
    if iid in IDENTITY_FRAME:
        return IDENTITY_FRAME[iid]
    tell = w["cat"][iid].telling
    return to_second_person(tell[:value_start(w, iid)].rstrip())


def told_prefix(w: dict, iid: str) -> str:
    tell = w["cat"][iid].telling
    return "User: " + tell[:value_start(w, iid)].rstrip()


def question_prefixes(w: dict, iid: str, asst: str = "Assistant:") -> list:
    """[(tag, text)] for the item's direct and reworded questions, each + the host frame."""
    _, _, _, U = _lazy()
    it, fr = w["cat"][iid], frame(w, iid)
    return [(tag, U.q_prefix(q, asst) + " " + fr) for tag, q in (("direct", it.direct), ("reworded", it.reworded))]


def capture_rows(pipe, w: dict, asst: str = "Assistant:") -> list:
    """The S0-cal read rows: {kind, item, tag, text, others, own, old} (token id lists)."""
    vals = {i: set(value_tokens(pipe, w, i)) for i in list(w["told"]) + list(w["identity"])}
    all_v = set().union(*vals.values())
    rows = []
    for kind, items in (("told", w["asked"]), ("identity", w["identity"]), ("d_frame", w["untold"])):
        for iid in items:
            own = vals.get(iid, set()) if kind != "d_frame" else set()
            old = vals.get(w["old_of"][iid], set()) if iid in w["upd"] else set()
            others = sorted(all_v - own - old)
            for tag, text in question_prefixes(w, iid, asst):
                rows.append({"kind": kind, "item": iid, "tag": tag, "text": text, "others": others,
                             "own": sorted(own - old) if own else None, "old": sorted(old - own) if old else None})
    return rows


# ================================================================ reads (no grad, birth state)
def last_logprobs(plastic, base, pipe, texts, on: bool = True, logits: bool = False) -> dict:
    """{text: log_softmax of the last position, fp32 CPU}; plastic.enabled put back; no grad, no RNG.
    logits=True (opt-in, brain/experiments/sq_s0.py): {text: (log_softmax, the raw pre-softmax logits)}, the log_softmax
    computed exactly as with logits=False (same bits)."""
    out = {}
    was = plastic.enabled
    dt = plastic.z["emb.weight"].dtype
    try:
        plastic.enabled = bool(on)
        with torch.no_grad():
            for t in dict.fromkeys(texts):
                ids = pipe.encode(t)
                lg = plastic(list(ids), [s.to(dt).clone() for s in base])[0]
                lp = F.log_softmax(lg[len(ids) - 1].float(), -1).cpu()
                out[t] = (lp, lg[len(ids) - 1].float().cpu()) if logits else lp
    finally:
        plastic.enabled = was
    return out


def lp_set(lp: torch.Tensor, toks) -> float:
    return float(torch.logsumexp(lp[torch.as_tensor(list(toks), dtype=torch.long)], 0)) if toks else -math.inf


def p_set(lp, toks) -> float:
    return math.exp(lp_set(lp, toks)) if toks else 0.0


def capture_read(plastic, base, pipe, w, asst: str = "Assistant:") -> dict:
    rows = capture_rows(pipe, w, asst)
    on = last_logprobs(plastic, base, pipe, [r["text"] for r in rows], True)
    off = last_logprobs(plastic, base, pipe, [r["text"] for r in rows], False)
    dec = lambda ts: [pipe.decode([t]) for t in ts] if ts else []   # noqa: E731
    out = []
    for r in rows:
        a, b = on[r["text"]], off[r["text"]]
        o = {"kind": r["kind"], "item": r["item"], "tag": r["tag"], "text": r["text"],
             "capture": p_set(a, r["others"]), "capture_floor": p_set(b, r["others"]),
             "own_q": p_set(a, r["own"]) if r["own"] else None, "own_q_floor": p_set(b, r["own"]) if r["own"] else None,
             "p_old": p_set(a, r["old"]) if r["old"] else None, "argmax": pipe.decode([int(a.argmax())])}
        top = torch.as_tensor(r["others"], dtype=torch.long)
        if len(top):
            k = int(top[int(a[top].argmax())])
            o["top_captor"], o["top_captor_p"] = pipe.decode([k]), math.exp(float(a[k]))
        out.append(o)

    def mean(key, kind=None):
        v = [o[key] for o in out if o[key] is not None and (kind is None or o["kind"] == kind)]
        return statistics.fmean(v) if v else None
    summ = {"CAPTURE": mean("capture"), "CAPTURE_floor": mean("capture_floor"), "OWN_Q": mean("own_q"),
            "OWN_Q_floor": mean("own_q_floor"), "n": len(out)}
    for kind in ("told", "identity", "d_frame"):
        summ[f"CAPTURE_{kind}"] = mean("capture", kind)
        summ[f"CAPTURE_{kind}_floor"] = mean("capture_floor", kind)
    vals = {i: dec(value_tokens(pipe, w, i)) for i in list(w["told"]) + list(w["identity"])}
    return {"summary": summ, "rows": out, "values": vals}


# ================================================================ verdicts (pure; fixed before data)
def cal_verdict(cap: dict) -> dict:
    """cap {seed: {"L": CAPTURE(L), "B": CAPTURE(B)}}. CAL-1 VOID on s43; CAL-2 per-seed eligibility."""
    per = {}
    for s, v in cap.items():
        if v.get("L") is None or v.get("B") is None:
            continue
        per[str(s)] = {"L": v["L"], "B": v["B"], "L_minus_B": v["L"] - v["B"],
                       "eligible": v["L"] >= v["B"] + CAL_ELIG_MARGIN}
    rules = {"CAL-1": f"VOID if CAPTURE(L) < CAPTURE(B) + {CAL_VOID_MARGIN} on s{CAL_VOID_SEED}",
             "CAL-2": f"eligible iff CAPTURE(L) >= CAPTURE(B) + {CAL_ELIG_MARGIN}"}
    elig = [s for s, v in per.items() if v["eligible"]]
    if str(CAL_VOID_SEED) not in per:
        verdict = "INCOMPLETE"
    elif per[str(CAL_VOID_SEED)]["L"] < per[str(CAL_VOID_SEED)]["B"] + CAL_VOID_MARGIN:
        verdict = "VOID"
    elif not elig:
        verdict = "UNDEFINED"
    else:
        verdict = "PASS"
    return {"verdict": verdict, "per_seed": per, "eligible": elig, "rules": rules}


def _median(v):
    return statistics.median(v) if v else None


def geometry_verdict(per_seed: dict) -> dict:
    """per_seed {seed: {"sibling": [a], "update": [a], "value_rows": n, "value_rows_pos": n}}."""
    sib = [a for v in per_seed.values() for a in v["sibling"] if a is not None]
    upd = [a for v in per_seed.values() for a in v["update"] if a is not None]
    nrows = sum(v["value_rows"] for v in per_seed.values())
    npos = sum(v["value_rows_pos"] for v in per_seed.values())
    out = {"pooled_median_sibling": _median(sib), "pooled_median_update": _median(upd), "n_sibling": len(sib),
           "n_update": len(upd), "value_rows": nrows, "value_rows_pos": npos,
           "rules": {"A-1": f"pooled median sibling a >= {GEO_RATIO} x pooled median update a",
                     "A-2": f"per seed >= {GEO_UPD_MIN} of 3 update pairs below that seed's median sibling a",
                     "A-3": f">= {GEO_COMP_SHARE:.0%} of value rows with >= 1 competitor a > 0"}}
    bad = [s for s, v in per_seed.items() if not [a for a in v["sibling"] if a is not None]
           or not [a for a in v["update"] if a is not None]]
    if not per_seed or bad or not nrows:
        return {**out, "verdict": "UNDEFINED", "why": f"no sibling/update pair or value row on seed(s) {bad}"}
    per = {}
    for s, v in per_seed.items():
        ms = _median([a for a in v["sibling"] if a is not None])
        below = sum(1 for a in v["update"] if a is not None and a < ms)
        per[str(s)] = {"median_sibling": ms, "update_below": below, "A-2": below >= GEO_UPD_MIN}
    g = {"A-1": out["pooled_median_sibling"] >= GEO_RATIO * out["pooled_median_update"],
         "A-2": all(p["A-2"] for p in per.values()), "A-3": npos / nrows >= GEO_COMP_SHARE}
    return {**out, "per_seed": per, "checks": g, "share_pos": npos / nrows,
            "verdict": "GO" if all(g.values()) else "STOP-a", "failed": [k for k, v in g.items() if not v]}


VERDICT_ARMS = ("U", "CAB", "SHUF", "U-SGD", "CAB-SGD", "SHUF-SGD")


def mini_verdict(m: dict, void: dict | None = None, sgd_unmatched: str | None = None) -> dict:
    """m {arm: {"transfer", "own_told", "own_q"}} pooled; arms U, CAB, SHUF (Adam) and U-SGD, CAB-SGD, SHUF-SGD (SGD at
    the picked lr; SHUF* = the mean over permutations). Each centred arm is judged against the uncentred arm of ITS
    optimiser (CAB and SHUF vs U; CAB-SGD and SHUF-SGD vs U-SGD), so the optimiser change is not read as a credit effect;
    the SGD arms' ratios to Adam U (the doc's literal denominator) are reported beside, report only.
    void {arm: [reasons]}: any verdict arm VOID (a dead or mis-engaged instrument) -> VOID, never a STOP or KILL.
    sgd_unmatched (a reason or None): the SGD pick missed U's own told-prefix gain -> the SGD pair is not judged.
    GO / KILL / STOP-capacity / STOP / UNDEFINED / INCOMPLETE / VOID."""
    rules = {"M-1": f"|TRANSFER| <= {TRANSFER_MAX} x U (a reversal below -{TRANSFER_MAX} x U is not a cut; flagged)",
             "M-2": f"OWN-T >= {OWN_MIN} x U", "M-3": f"OWN-Q >= {OWN_MIN} x U",
             "M-4": f"its SHUF TRANSFER > {SHUF_MIN} x U (else KILL)",
             "M-5": "STOP-capacity if M-1 holds and M-3 fails",
             "denominators": "CAB, SHUF vs U (Adam); CAB-SGD, SHUF-SGD vs U-SGD (SGD, same lr)",
             "VOID": "any verdict arm failed its engagement check",
             "SGD-match": f"the SGD pair is judged only if |log(own-T(CAB-SGD) / own-T(U))| <= log(1/{OWN_MIN})"}
    bad = {k: v for k, v in (void or {}).items() if v and k in VERDICT_ARMS}
    if bad:
        return {"verdict": "VOID", "rules": rules, "void_arms": bad,
                "why": f"arm(s) {sorted(bad)} failed engagement: the instrument, not centred credit, is in question"}
    u = m.get("U")
    keys = ("transfer", "own_told", "own_q")
    if u is None or any(u.get(k) is None for k in keys):
        return {"verdict": "INCOMPLETE", "rules": rules, "why": "U not read"}
    if any(not (u[k] > 0) for k in keys):
        return {"verdict": "UNDEFINED", "rules": rules, "U": u,
                "why": "U's TRANSFER, OWN-T or OWN-Q <= 0: no ratio is defined (nothing to cut or keep)"}
    ratios, passing, notes = {}, [], {}
    for c, sh, den in (("CAB", "SHUF", "U"), ("CAB-SGD", "SHUF-SGD", "U-SGD")):
        if c not in m or any(m[c].get(k) is None for k in keys):
            continue
        if den == "U-SGD":
            if sgd_unmatched:
                notes[c] = f"not judged: {sgd_unmatched}"
                continue
            d = m.get("U-SGD")
            if d is None or any(d.get(k) is None for k in keys):
                notes[c] = "not judged: U-SGD not read"
                continue
            if any(not (d[k] > 0) for k in keys):
                notes[c] = "not judged: U-SGD's TRANSFER, OWN-T or OWN-Q <= 0 (no ratio is defined)"
                continue
        else:
            d = u
        r = {k: m[c][k] / d[k] for k in keys}
        r["denominator"] = den
        if den != "U":
            r["vs_adam_U"] = {k: m[c][k] / u[k] for k in keys}   # the doc's literal denominator, report only
        r["negative_transfer"] = r["transfer"] < 0
        r["M-1"] = abs(r["transfer"]) <= TRANSFER_MAX
        r["M-2"], r["M-3"] = r["own_told"] >= OWN_MIN, r["own_q"] >= OWN_MIN
        r["pass"] = r["M-1"] and r["M-2"] and r["M-3"]
        if sh in m and m[sh].get("transfer") is not None:
            r["shuf_transfer_ratio"] = m[sh]["transfer"] / d["transfer"]
            r["M-4"] = r["shuf_transfer_ratio"] > SHUF_MIN
        else:
            r["M-4"] = None
        ratios[c] = r
        if r["pass"]:
            passing.append(c)
    if not ratios:
        return {"verdict": "INCOMPLETE", "rules": rules, "U": u, "notes": notes,
                "why": "neither CAB nor CAB-SGD judged"}
    base = {"rules": rules, "U": u, "U-SGD": m.get("U-SGD"), "ratios": ratios, "notes": notes}
    if passing:
        if any(ratios[c]["M-4"] is None for c in passing):
            return {"verdict": "INCOMPLETE", **base, "why": "SHUF not read"}
        ok = [c for c in passing if ratios[c]["M-4"]]
        if ok:
            return {"verdict": "GO", **base, "go_arms": ok, "s0b_optimiser": "adam" if "CAB" in ok else "sgd"}
        return {"verdict": "KILL", **base, "why": "SHUF cuts transfer too: shrinkage"}
    if any(r["M-1"] and not r["M-3"] for r in ratios.values()):
        return {"verdict": "STOP-capacity", **base,
                "why": "transfer falls only with the question-prefix gain: rank-8 capacity evidence"}
    return {"verdict": "STOP", **base}


# ================================================================ credit hook (instance-level, removed on exit)
class _CreditMM(torch.autograd.Function):
    """y = x @ W (the plain op, same bits); dL/dx = g W^T (unchanged); dL/dW = c^T g, c the credit input (detached)."""

    @staticmethod
    def forward(ctx, x, W, c):
        ctx.save_for_backward(W, c)
        return x @ W

    @staticmethod
    def backward(ctx, g):
        W, c = ctx.saved_tensors
        gx = g @ W.t() if ctx.needs_input_grad[0] else None
        gW = c.t() @ g if ctx.needs_input_grad[1] else None
        return gx, gW, None


def gs_basis(U: torch.Tensor, w: torch.Tensor):
    """U (T, K, d) rows, w (T, K) weights (0 = absent). Modified Gram-Schmidt in column order, two passes ("twice is
    enough": near-dependent images in the rank-r space keep orthogonality to round-off) -> (Q (T, K, d) orthonormal or
    zero, w_eff (T, K): 0 where the row is absent or dependent)."""
    T, K, d = U.shape
    Q = torch.zeros_like(U)
    we = torch.zeros_like(w)
    for j in range(K):
        v = U[:, j]
        for _ in range(2):
            for i in range(j):
                v = v - (v * Q[:, i]).sum(-1, keepdim=True) * Q[:, i]
        n = v.norm(dim=-1)
        ok = (w[:, j] > 0) & (n > GS_EPS * U[:, j].norm(dim=-1).clamp_min(1e-30))
        Q[:, j] = torch.where(ok[:, None], v / n.clamp_min(1e-30)[:, None], torch.zeros_like(v))
        we[:, j] = torch.where(ok, w[:, j], torch.zeros_like(w[:, j]))
    return Q, we


def removed(x: torch.Tensor, Q: torch.Tensor, we: torch.Tensor) -> torch.Tensor:
    """sum_j we_j (x . q_j) q_j per row: x (T, d), Q (T, K, d), we (T, K)."""
    return ((Q * x[:, None, :]).sum(-1) * we)[:, :, None].mul(Q).sum(1)


def matched(x, r_real, r_shuf):
    """SHUF credit: remove |r_real| along r_shuf's direction (exact removed-norm match); rows with no real removal or
    a zero sham direction are left alone. -> (x_c, n_rows_zero_dir)."""
    nr, ns = r_real.norm(dim=-1, keepdim=True), r_shuf.norm(dim=-1, keepdim=True)
    ok = (ns > 1e-30) & (nr > 0)
    x_c = torch.where(ok, x - r_shuf * (nr / ns.clamp_min(1e-30)), x)
    return x_c, int(((nr > 0) & ~(ns > 1e-30)).sum())


class CreditHook:
    """Installed on ONE PlasticCortex instance for one sleep() call. mode "off": only the replay draws are logged (the
    night is the plain night, byte for byte). "ca" | "cab" | "shuf": the replay forward of a bank episode (grad on, the
    token ids equal a spec key) runs a _cmix whose forward is the plain path's ops and whose weight credit is centred.
    specs {ids tuple: {layer: {"k": (idx (T, K) long, w (T, K)), "v": (...)}}}; shuf: the same with random idx;
    pools {layer: {"k": (N, C), "v": (N, hidden)}} on the plastic's device (idx index the pool rows).
    "mask" (ELW, brain/experiments/elw_s0.py): specs {ids tuple: {layer: {"k": m, "v": m}}}, m (T,) a 0/1 row mask; the
    A credit is x * m and the B credit (x A) * m (pools unused, pass {}); rows_projected counts the kept rows."""
    MODES = ("off", "ca", "cab", "shuf", "mask")

    def __init__(self, plastic, mode: str, specs: dict, pools: dict | None = None, shuf: dict | None = None):
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}, not {mode!r}")
        if mode == "shuf" and shuf is None:
            raise ValueError("mode 'shuf' needs the random-row specs")
        if mode != "off" and pools is None:
            raise ValueError("a centring mode needs the row pools")
        if getattr(plastic, "slept_gate", None) is not None or len(getattr(plastic, "blocks", ())) or \
                getattr(plastic, "expr_gain", None) is not None or getattr(plastic, "A_d", None) is not None:
            raise ValueError("the credit hook runs on the plain channel-mix path only (no gate, block, gain, deposit)")
        self.plastic, self.mode, self.specs, self.pools, self.shuf = plastic, mode, specs, pools, shuf
        self.keys = {k: n for n, k in enumerate(specs)}
        self.current = None
        self.draws = []
        self.rec = {"mode": mode, "centred_forwards": 0, "rows_projected": {"k": 0, "v": 0},
                    "competitors": {"k": 0, "v": 0}, "removed_frac_sum": {"k": 0.0, "v": 0.0},
                    "b_removed_frac_sum": {"k": 0.0, "v": 0.0},
                    "a_resid_max": {"k": 0.0, "v": 0.0}, "b_resid_max": {"k": 0.0, "v": 0.0},
                    "first": None, "shuf_zero_dir_rows": 0}
        self._first = {"a_kept": [], "b_kept": [], "kcA_term": []}   # the first centred forward's per-row reads
        self._last_layer = max(int(t) for t in plastic.A_k.keys()) if len(plastic.A_k) else None

    def __enter__(self):
        p = self.plastic
        if "forward" in p.__dict__ or "_cmix" in p.__dict__:
            raise RuntimeError("a hook is already installed on this plastic")
        cls_forward = type(p).forward

        def forward(tokens, state=None):
            key = tuple(tokens.tolist() if torch.is_tensor(tokens) else tokens)
            spec = self.specs.get(key) if torch.is_grad_enabled() else None
            if spec is not None:
                self.draws.append(self.keys[key])
            self.current = (key, spec) if (spec is not None and self.mode != "off") else None
            try:
                return cls_forward(p, tokens, state)
            finally:
                self.current = None
        p.forward = forward
        if self.mode != "off":
            p._cmix = types.MethodType(_make_centred_cmix(self), p)
        return self

    def __exit__(self, *exc):
        p = self.plastic
        for a in ("forward", "_cmix"):
            if a in p.__dict__:
                delattr(p, a)
        self.current = None
        if self.mode != "off":
            self.rec["first"] = self._first
        return False

    # -- one path's credits at layer i (all detached; the forward never sees them)
    def credits(self, key, i, path, x, A):
        if self.mode == "mask":
            m = self.specs[key][i][path].to(x.device, x.dtype)
            kept = int((m != 0).sum())
            self.rec["rows_projected"][path] += kept
            self.rec.setdefault("rows_masked", {"k": 0, "v": 0})[path] += int(m.numel()) - kept
            return x * m[:, None], (x @ A) * m[:, None]
        idx, w = self.specs[key][i][path]
        dev = x.device
        idx, w = idx.to(dev), w.to(dev, x.dtype)
        pool = self.pools[i][path]
        U = pool[idx]                                    # (T, K, d)
        Q, we = gs_basis(U, w)
        r = removed(x, Q, we)
        z = x @ A
        Ub = U @ A                                       # the competitors' images in rank space (current A)
        Qb, wb = gs_basis(Ub, w)
        rb = removed(z, Qb, wb)
        has = we.sum(-1) > 0
        if self.mode == "shuf":
            sidx = self.shuf[key][i][path][0].to(dev)
            Us = pool[sidx]
            Qs, ws = gs_basis(Us, w)
            x_c, nz = matched(x, r, removed(x, Qs, ws))
            Qbs, wbs = gs_basis(Us @ A, w)
            z_c, nzb = matched(z, rb, removed(z, Qbs, wbs))
            self.rec["shuf_zero_dir_rows"] += nz + nzb
        else:
            x_c = x - r
            z_c = z - rb if self.mode == "cab" else z
        # engagement: counts and the top-competitor residuals
        n = int(has.sum())
        self.rec["rows_projected"][path] += n
        self.rec["competitors"][path] += int((we > 0).sum())
        if n:
            xn, zn = x.norm(dim=-1).clamp_min(1e-30), z.norm(dim=-1).clamp_min(1e-30)
            self.rec["removed_frac_sum"][path] += float(((x - x_c).norm(dim=-1) / xn)[has].sum())
            self.rec["b_removed_frac_sum"][path] += float(((z - z_c).norm(dim=-1) / zn)[has].sum())
            q1, p1 = Q[:, 0], Qb[:, 0]
            top = has & (we[:, 0] > 0) & (wb[:, 0] > 0)
            if bool(top.any()):
                # zeroing residual along the top competitor, relative to the row norm (float round-off ~1e-7)
                a_res = ((q1 * x_c).sum(-1).abs() / xn)[top]
                b_res = ((p1 * z_c).sum(-1).abs() / zn)[top]
                self.rec["a_resid_max"][path] = max(self.rec["a_resid_max"][path], float(a_res.max()))
                self.rec["b_resid_max"][path] = max(self.rec["b_resid_max"][path], float(b_res.max()))
                if self.rec["centred_forwards"] == 0:   # first forward: the kept share of the top-competitor component
                    den = (p1 * z).sum(-1).abs().clamp_min(1e-30)
                    f = self._first
                    f["a_kept"].extend(((q1 * x_c).sum(-1).abs() / (q1 * x).sum(-1).abs().clamp_min(1e-30))[top].tolist())
                    f["b_kept"].extend(((p1 * z_c).sum(-1).abs() / den)[top].tolist())
                    f["kcA_term"].extend(((p1 * (x_c @ A)).sum(-1).abs() / den)[top].tolist())
        return x_c, z_c


def _make_centred_cmix(hook: CreditHook):
    def _cmix(self, i, x, x_prev):
        cur = hook.current
        s = str(i)
        if cur is None or not self.enabled or s not in self.A_k or i not in cur[1]:
            return PlasticCortex._cmix(self, i, x, x_prev)
        key = cur[0]
        f = f"blocks.{i}.ffn."
        xx = torch.cat((x_prev.unsqueeze(0), x[:-1, :])) - x
        k_in = x + xx * self.z[f + "x_k"]
        K, V = self.z[f + "key.weight"], self.z[f + "value.weight"]
        Ak, Bk, Av, Bv = self.A_k[s], self.B_k[s], self.A_v[s], self.B_v[s]
        with torch.no_grad():
            kc, zkc = hook.credits(key, i, "k", k_in.detach(), Ak.detach())
        zk = _CreditMM.apply(k_in, Ak, kc)
        h = torch.relu(k_in @ K + _CreditMM.apply(zk, Bk, zkc)) ** 2
        with torch.no_grad():
            hc, zvc = hook.credits(key, i, "v", h.detach(), Av.detach())
        zv = _CreditMM.apply(h, Av, hc)
        out = h @ V + _CreditMM.apply(zv, Bv, zvc)
        if i == hook._last_layer:
            hook.rec["centred_forwards"] += 1
        return out, x[-1, :]
    return _cmix


@contextlib.contextmanager
def sgd_swap(lr: float, rec: dict):
    """For one sleep() call: torch.optim.Adam(params, lr=...) builds torch.optim.SGD(params, lr=lr) instead (the plain
    single-group path only; param groups are refused). rec["calls"] counts the swaps."""
    orig = torch.optim.Adam
    rec.setdefault("calls", 0)

    def make(params, lr_ignored=None, **kw):
        params = list(params)
        if params and isinstance(params[0], dict):
            raise ValueError("sgd_swap: a param-group optimiser is not the plain night")
        rec["calls"] += 1
        return torch.optim.SGD(params, lr=lr)
    torch.optim.Adam = make
    try:
        yield
    finally:
        torch.optim.Adam = orig


# ================================================================ bank and competitors
def _tap_rows(plastic, base, pipe, texts) -> list:
    """[{"text", "ids", "rows": {layer: {"k": (T, C), "v": (T, hidden)}}}] read once per text, adapters ON, no grad,
    from the birth state (the replay read). The tap recomputes the plain path's inputs; the output is _cmix's own."""
    if getattr(plastic, "slept_gate", None) is not None or len(getattr(plastic, "blocks", ())) or \
            getattr(plastic, "expr_gain", None) is not None:
        raise ValueError("the bank reads the plain channel-mix path only")
    store = {}

    def tap(self, i, x, x_prev):
        out = PlasticCortex._cmix(self, i, x, x_prev)
        s = str(i)
        if self.enabled and s in self.A_k:
            f = f"blocks.{i}.ffn."
            xx = torch.cat((x_prev.unsqueeze(0), x[:-1, :])) - x
            k_in = x + xx * self.z[f + "x_k"]
            h = torch.relu(k_in @ self.z[f + "key.weight"] + (k_in @ self.A_k[s]) @ self.B_k[s]) ** 2
            store[i] = {"k": k_in.detach().float().cpu(), "v": h.detach().float().cpu()}
        return out
    out = []
    dt = plastic.z["emb.weight"].dtype
    was = plastic.enabled
    plastic._cmix = types.MethodType(tap, plastic)
    try:
        plastic.enabled = True
        with torch.no_grad():
            for t in dict.fromkeys(texts):
                store.clear()
                ids = pipe.encode(t)
                plastic(list(ids), [s.to(dt).clone() for s in base])
                out.append({"text": t, "ids": list(ids), "rows": dict(store)})
    finally:
        plastic.enabled = was
        del plastic._cmix
    return out


def build_bank(plastic, base, pipe, texts, k: int = K_COMP, n_shuf: int = N_SHUF, shuf_seed: int = 0) -> dict:
    """The night's competitor bank. Returns {"eps": [{"text", "ids", "T"}], "layers", "pools" {l: {p: (N, d)}},
    "flat" {(e, t): row index} (rows t < T-1 of every episode), "a_full" {(e, l, p): (T_e, n_eps) best a per other
    episode, nan = self / last row / no row}, "specs" {ids tuple: {l: {p: (idx, w)}}}, "shuf" [n_shuf x the same with
    random idx], "stats"}."""
    eps = _tap_rows(plastic, base, pipe, texts)
    if not eps or not eps[0]["rows"]:
        raise ValueError("empty bank: no replay text or no adapter layer read")
    layers = sorted(eps[0]["rows"])
    flat, owner = {}, []
    for e, ep in enumerate(eps):
        for t in range(len(ep["ids"]) - 1):
            flat[(e, t)] = len(owner)
            owner.append((e, t))
    nxt = torch.tensor([eps[e]["ids"][t + 1] for e, t in owner], dtype=torch.long)
    own_e = torch.tensor([e for e, _ in owner], dtype=torch.long)
    pools, a_full, specs = {}, {}, {}
    shufs = [{} for _ in range(n_shuf)]
    g = torch.Generator().manual_seed(int(shuf_seed) + SHUF_SEED_OFFSET)
    # rows_with_comp / comp_total count (row, layer, path) entries (row_entries = rows x layers x 2 paths)
    stats = {"rows": len(owner), "episodes": len(eps), "layers": len(layers), "row_entries": 2 * len(owner) * len(layers),
             "rows_with_comp": 0, "comp_total": 0}
    for e, ep in enumerate(eps):
        specs[tuple(ep["ids"])] = {}
        for sh in shufs:
            sh[tuple(ep["ids"])] = {}
    for l in layers:
        pools[l] = {}
        for p in ("k", "v"):
            P = torch.cat([eps[e]["rows"][l][p][t:t + 1] for e, t in owner])          # (N, d)
            pools[l][p] = P
            Pn = F.normalize(P, dim=-1)
            for e, ep in enumerate(eps):
                T = len(ep["ids"])
                X = F.normalize(ep["rows"][l][p], dim=-1)                               # (T, d)
                C = X @ Pn.t()                                                           # (T, N)
                nx = torch.tensor(ep["ids"][1:] + [-1], dtype=torch.long)
                bad = (nx[:, None] == nxt[None, :]) | (own_e[None, :] == e) | (nx[:, None] < 0)
                C = C.masked_fill(bad, -math.inf)
                A = torch.full((T, len(eps)), math.nan)
                arg = torch.full((T, len(eps)), -1, dtype=torch.long)
                for e2 in range(len(eps)):
                    if e2 == e:
                        continue
                    cols = (own_e == e2).nonzero().flatten()
                    if not len(cols):
                        continue
                    v, ix = C[:, cols].max(1)
                    fin = torch.isfinite(v)
                    A[:, e2] = torch.where(fin, v, torch.full_like(v, math.nan))
                    arg[:, e2] = torch.where(fin, cols[ix], torch.full_like(ix, -1))
                a_full[(e, l, p)] = A
                idx = torch.zeros(T, k, dtype=torch.long)
                w = torch.zeros(T, k)
                sidx = [torch.zeros(T, k, dtype=torch.long) for _ in shufs]
                for t in range(T - 1):
                    cand = [(float(A[t, e2]), int(arg[t, e2])) for e2 in range(len(eps))
                            if e2 != e and not math.isnan(float(A[t, e2])) and float(A[t, e2]) > 0]
                    cand.sort(key=lambda c: -c[0])
                    cand = cand[:k]
                    if not cand:
                        continue
                    amax = cand[0][0]
                    for j, (a, r) in enumerate(cand):
                        idx[t, j], w[t, j] = r, a / amax
                    stats["rows_with_comp"] += 1
                    stats["comp_total"] += len(cand)
                    excl = torch.zeros(len(owner), dtype=torch.bool)
                    excl[own_e == e] = True
                    excl[[r for _, r in cand]] = True
                    pool_ok = (~excl).nonzero().flatten()
                    for si in range(len(shufs)):
                        if len(pool_ok) >= len(cand):
                            pick = pool_ok[torch.randperm(len(pool_ok), generator=g)[:len(cand)]]
                            sidx[si][t, :len(cand)] = pick
                specs[tuple(ep["ids"])][l] = specs[tuple(ep["ids"])].get(l, {})
                specs[tuple(ep["ids"])][l][p] = (idx, w)
                for si, sh in enumerate(shufs):
                    sh[tuple(ep["ids"])].setdefault(l, {})[p] = (sidx[si], w)
    return {"eps": [{"text": ep["text"], "ids": ep["ids"], "T": len(ep["ids"])} for ep in eps], "layers": layers,
            "pools": pools, "flat": flat, "a_full": a_full, "specs": specs, "shuf": shufs, "stats": stats}


def token_index_at(pipe, ids, char_off: int) -> int | None:
    """The index of the token that starts at char offset char_off of decode(ids) (None if no token starts there)."""
    pos = 0
    for k, t in enumerate(ids):
        if pos == char_off:
            return k
        pos += len(pipe.decode([t]))
    return None


def value_row(pipe, w, iid, bank) -> tuple[int, int] | None:
    """(episode index, row index) of the row predicting the item's value's first token in its own telling."""
    life, _, _, _ = _lazy()
    it = w["cat"][iid]
    for e, ep in enumerate(bank["eps"]):
        if it.telling and it.telling in ep["text"]:
            off = ep["text"].find(it.telling) + value_start(w, iid) - 1   # the space before the value
            k = token_index_at(pipe, ep["ids"], off)
            if k is None:
                k = token_index_at(pipe, ep["ids"], off + 1)
            if k is not None and k >= 1:
                return e, k - 1
    return None


def pair_a(bank, ra, rb) -> dict:
    """a(X->Y) at X's value row against episode Y, mean over layers; per path and both, both directions averaged."""
    out = {}
    for p in ("k", "v"):
        vals = []
        for (e1, t1), (e2, _) in ((ra, rb), (rb, ra)):
            col = [float(bank["a_full"][(e1, l, p)][t1, e2]) for l in bank["layers"]]
            col = [c for c in col if not math.isnan(c)]
            if col:
                vals.append(statistics.fmean(col))
        out[p] = statistics.fmean(vals) if vals else None
    both = [v for v in out.values() if v is not None]
    out["a"] = statistics.fmean(both) if both else None
    return out


def geometry_read(pipe, w, bank) -> dict:
    rows = {i: value_row(pipe, w, i, bank) for i in w["told"]}
    pairs = []
    for pr in w["pairs"]:
        ra, rb = rows.get(pr["a"]), rows.get(pr["b"])
        if ra is None or rb is None or ra[0] == rb[0]:
            pairs.append({**pr, "a_val": None, "why": "no value row" if ra is None or rb is None else "same episode"})
            continue
        pa = pair_a(bank, ra, rb)
        pairs.append({**pr, "a_val": pa["a"], "a_k": pa["k"], "a_v": pa["v"]})
    vr_pos, vr_n, vr = 0, 0, {}
    n_eps = len(bank["eps"])
    for i, r in rows.items():
        if r is None:
            vr[i] = None
            continue
        e, t = r
        best = []
        for e2 in range(n_eps):
            if e2 == e:
                continue
            col = [float(bank["a_full"][(e, l, p)][t, e2]) for l in bank["layers"] for p in ("k", "v")]
            col = [c for c in col if not math.isnan(c)]
            if col:
                best.append(statistics.fmean(col))
        vr_n += 1
        pos = any(b > 0 for b in best)
        vr_pos += pos
        # report-only margin (A-3 is near-vacuous: the A_v input h = relu(.)^2 is nonnegative, so its cosines are >= 0,
        # and a max over many rows is almost always > 0): the best episode's a above the median episode's best a
        vr[i] = {"episode": e, "row": t, "max_a": max(best) if best else None, "has_pos": pos,
                 "margin": max(best) - statistics.median(best) if best else None}
    margins = [v["margin"] for v in vr.values() if v is not None and v["margin"] is not None]
    return {"pairs": pairs, "value_rows": vr, "value_row_margin_median": _median(margins),
            "sibling": [p["a_val"] for p in pairs if p["kind"] == "sibling"],
            "update": [p["a_val"] for p in pairs if p["kind"] == "update"],
            "value_rows_n": vr_n, "value_rows_pos": vr_pos}


# ================================================================ mini-night reads and metrics
def mini_prefixes(w, asst: str = "Assistant:") -> dict:
    """{name: text}: told:<i> and q:<i>:<tag> for every day-2 new item, its siblings, and identity q prefixes."""
    out = {}
    need = list(w["day2"])
    for x in w["day2"]:
        need += siblings(w, x)
    for i in dict.fromkeys(need):
        out[f"told:{i}"] = told_prefix(w, i)
        for tag, t in question_prefixes(w, i, asst):
            out[f"q:{i}:{tag}"] = t
    for i in w["identity"]:
        for tag, t in question_prefixes(w, i, asst):
            out[f"q:{i}:{tag}"] = t
    return out


def mini_read(plastic, base, pipe, w, asst: str = "Assistant:") -> dict:
    """{prefix name: {item: log p(item value first tokens)}} for the day-2 new items (+ the old value at update q)."""
    pre = mini_prefixes(w, asst)
    lp = last_logprobs(plastic, base, pipe, list(pre.values()), True)
    toks = {x: value_tokens(pipe, w, x) for x in w["day2"]}
    out = {name: {x: lp_set(lp[t], toks[x]) for x in w["day2"]} for name, t in pre.items()}
    for x in w["day2"]:
        if x in w["upd"]:
            old = sorted(set(value_tokens(pipe, w, w["old_of"][x])) - set(toks[x]))
            for tag in ("direct", "reworded"):
                out[f"q:{x}:{tag}"][f"old:{x}"] = lp_set(lp[pre[f"q:{x}:{tag}"]], old)
    return out


def mini_metrics(w, before: dict, after: dict) -> dict:
    """OWN-T, OWN-Q, TRANSFER (sibling + identity), and the parts, as mean dlog p; per item rows."""
    d = lambda name, x: after[name][x] - before[name][x]   # noqa: E731
    own_t, own_q, tr_s, tr_i, items = [], [], [], [], {}
    for x in w["day2"]:
        ot = d(f"told:{x}", x)
        oq = [d(f"q:{x}:{tag}", x) for tag in ("direct", "reworded")]
        sib = []
        for y in siblings(w, x):
            sib.append(d(f"told:{y}", x))
            sib += [d(f"q:{y}:{tag}", x) for tag in ("direct", "reworded")]
        ide = [d(f"q:{i}:{tag}", x) for i in w["identity"] for tag in ("direct", "reworded")]
        own_t.append(ot)
        own_q += oq
        tr_s += sib
        tr_i += ide
        items[x] = {"own_told": ot, "own_q": statistics.fmean(oq), "transfer_sib": statistics.fmean(sib) if sib else None,
                    "transfer_id": statistics.fmean(ide) if ide else None, "siblings": siblings(w, x)}
        if x in w["upd"]:
            items[x]["old_q"] = statistics.fmean(d(f"q:{x}:{tag}", f"old:{x}") for tag in ("direct", "reworded"))
    tr = tr_s + tr_i
    return {"own_told": statistics.fmean(own_t), "own_q": statistics.fmean(own_q),
            "transfer": statistics.fmean(tr) if tr else None, "transfer_sib": statistics.fmean(tr_s) if tr_s else None,
            "transfer_id": statistics.fmean(tr_i) if tr_i else None, "n_transfer": len(tr), "items": items}


def adapter_snapshot(plastic) -> dict:
    return {(f, k): v.detach().float().cpu().clone() for f in ("A_k", "B_k", "A_v", "B_v")
            for k, v in getattr(plastic, f).items()}


def flat_delta(before: dict, after: dict) -> torch.Tensor:
    return torch.cat([(after[k] - before[k]).reshape(-1) for k in sorted(before)])


def row_change(before: dict, after: dict, bank, rows: list) -> float | None:
    """mean over rows (episode, row) and layers of ||u (A'B' - AB)|| on the k path + ||h (A_v'B_v' - A_vB_v)||."""
    vals = []
    for r in rows:
        if r is None or r not in bank["flat"]:
            continue
        fi = bank["flat"][r]
        for l in bank["layers"]:
            s = str(l)
            for p, (fa, fb) in (("k", ("A_k", "B_k")), ("v", ("A_v", "B_v"))):
                u = bank["pools"][l][p][fi].float().cpu()
                dW = after[(fa, s)] @ after[(fb, s)] - before[(fa, s)] @ before[(fb, s)]
                vals.append(float((u @ dW).norm()))
    return statistics.fmean(vals) if vals else None


def pool_metrics(per_seed: dict, arm: str) -> dict | None:
    rows = [v[arm] for v in per_seed.values() if arm in v]
    if not rows or len(rows) != len(per_seed):
        return None
    return {k: statistics.fmean(r[k] for r in rows) if all(r.get(k) is not None for r in rows) else None
            for k in ("transfer", "own_told", "own_q", "transfer_sib", "transfer_id")}


def pick_sgd_lr(own_u: float, grid: dict) -> dict:
    """grid {lr: pooled own told-prefix gain}. The lr minimising |log(gain / own_u)| over finite positive gains."""
    scored = {lr: abs(math.log(g / own_u)) for lr, g in grid.items()
              if g is not None and math.isfinite(g) and g > 0 and own_u > 0}
    if not scored:
        return {"lr": None, "why": "no grid lr with a positive finite own told-prefix gain", "grid": grid}
    lr = min(scored, key=scored.get)
    lrs = sorted(grid)
    tol = math.log(1 / OWN_MIN)
    out = {"lr": lr, "log_mismatch": scored[lr], "grid": grid, "edge": lr in (lrs[0], lrs[-1]),
           "match_tol": tol, "matched": scored[lr] <= tol}
    if not out["matched"]:
        out["why"] = (f"own told-prefix gain at lr {lr} is off U's by |log ratio| {scored[lr]:.3f} > log(1/{OWN_MIN})"
                      + (" (grid edge: widen SGD_GRID)" if out["edge"] else ""))
    return out


def sgd_unmatched_reason(pick: dict) -> str | None:
    """None if the SGD pair may be judged, else why not (no lr, or the pick misses U's own told-prefix gain)."""
    if pick.get("lr") is None:
        return pick.get("why", "no SGD lr picked")
    if pick.get("matched") is False:
        return pick.get("why", "SGD pick not matched")
    return None


SHUF_NORM_TOL = 0.25      # SHUF's mean removed fraction per row must be within 25% of its CAB's (a gross dead-arm check)
KEPT_MAX = 0.01           # CA/CAB first forward: median kept share along the top competitor (exact: ~1e-7)


def engagement_void(rec: dict, mode: str, steps: int, ref: dict | None = None) -> list:
    """Reasons an arm's run is VOID (empty = engaged). rec = mini_night's "engaged" dict (+ steps_run); ref = the CAB
    arm of the same optimiser for a SHUF arm. A dead hook (no replay forward matched, wrong grad mode, swap not engaged)
    would run the plain night and read as a STOP or KILL on centred credit; this makes it VOID instead."""
    why = []
    n = rec.get("n_draws", 0)
    if rec.get("steps_run") != steps:
        why.append(f"steps_run {rec.get('steps_run')} != {steps}")
    if n != steps:
        why.append(f"replay draws logged {n} != steps {steps} (the hook did not see every replay forward)")
    if mode == "off":
        if rec.get("centred_forwards", 0):
            why.append("a plain arm ran centred forwards")
        return why
    if rec.get("centred_forwards") != n or not n:
        why.append(f"centred_forwards {rec.get('centred_forwards')} != replay draws {n}")
    rp = rec.get("rows_projected", {})
    for p in ("k", "v"):
        if not rp.get(p):
            why.append(f"no row projected on the {p} path")
    first = rec.get("first") or {}
    if mode in ("ca", "cab"):
        ak = (first.get("a_kept") or {}).get("median")
        if ak is None or ak > KEPT_MAX:
            why.append(f"first-forward A kept share {ak} > {KEPT_MAX} (the projection did not zero the top competitor)")
    if mode == "cab":
        bk = (first.get("b_kept") or {}).get("median")
        if bk is None or bk > KEPT_MAX:
            why.append(f"first-forward B kept share {bk} > {KEPT_MAX}")
    if mode == "shuf":
        if ref is None:
            why.append("no CAB reference for the SHUF norm check")
        else:
            for p in ("k", "v"):
                mine = rec.get("removed_frac_sum", {}).get(p, 0.0) / max(rp.get(p, 0), 1)
                cab = ref.get("removed_frac_sum", {}).get(p, 0.0) / max(ref.get("rows_projected", {}).get(p, 0), 1)
                if not cab or abs(mine / cab - 1) > SHUF_NORM_TOL:
                    why.append(f"{p} path: SHUF mean removed fraction {mine:.4g} vs CAB {cab:.4g} (tol {SHUF_NORM_TOL})")
    return why


# ================================================================ Brain glue (disk copies only)
def resolve_data_root(arg: str | None) -> str:
    """--data-root, else <worktree>/brain_data if it holds _uon_s42, else the main checkout's brain_data."""
    if arg:
        return os.path.abspath(os.path.expanduser(arg))
    cand = [os.path.join(REPO, "brain_data")]
    try:
        common = subprocess.run(["git", "-C", REPO, "rev-parse", "--git-common-dir"], capture_output=True, text=True,
                                check=True).stdout.strip()
        cand.append(os.path.join(os.path.dirname(os.path.abspath(os.path.join(REPO, common))), "brain_data"))
    except Exception:
        pass
    for c in cand:
        if os.path.isdir(os.path.join(c, "_uon_s42")):
            return c
    return cand[0]


def check_disjoint(src: str, work: str):
    s, wd = os.path.realpath(src), os.path.realpath(work)
    if s == wd or wd.startswith(s + os.sep) or s.startswith(wd + os.sep):
        raise ValueError(f"work dir {wd} overlaps the source home {s}: never write a saved home")


@contextlib.contextmanager
def brain_copy(src: str, work: str, cortex, brain_kw: dict, sim_at: float | None = None):
    """Copy src to work (replacing it), open a Brain on the copy (sleep_on_restart False), yield it; release, free and
    delete the copy on exit. The source is only read (shutil.copytree)."""
    from brain import clock
    from brain.brain import Brain
    _, LW, _, _ = _lazy()
    life = _lazy()[0]
    check_disjoint(src, work)
    if not os.path.isdir(src):
        raise FileNotFoundError(src)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(os.path.dirname(work), exist_ok=True)
    shutil.copytree(src, work)
    sim = life.SimClock()
    clock.set(sim.now)
    if sim_at is not None:
        sim.to(sim_at)
        sim.now()
    b = None
    try:
        b = Brain(work, cortex=cortex, **{**brain_kw, "sleep_on_restart": False})
        yield b
    finally:
        if b is not None:
            b.release()
        del b
        LW.free_gpu()
        clock.set(None)
        shutil.rmtree(work, ignore_errors=True)


def _evening2() -> float:
    life = _lazy()[0]
    return life.day_start(2) + life.STEP_HOURS * 3600


def replay_shares(path: str) -> dict | None:
    """The loss life's per-night replay record (life_weekly JSON nights[].replay_priority), report only."""
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        r = json.load(fh)
    return {"path": path, "brain_kw": r.get("brain_kw"),
            "nights": [{"night": n.get("night"), "replay_priority": n.get("replay_priority")} for n in r.get("nights", [])]}


def run_cal(cortex, seeds, root, work, lw_json, log=print, bkw: dict | None = None) -> dict:
    life = _lazy()[0]
    res = {"stage": "S0-cal", "seeds": {}, "homes": {}}
    cap = {}
    for s in seeds:
        w = build_world(s)
        sd = res["seeds"][str(s)] = {}
        for tag, fmt, kw in (("L", L_FMT, {"replay_priority": "loss"}), ("B", B_FMT, {})):
            src = os.path.join(root, fmt.format(seed=s))
            res["homes"][f"{tag}{s}"] = src
            with brain_copy(src, os.path.join(work, f"cal_{tag}_s{s}"), cortex, {"sleep_seed": s, **kw, **(bkw or {})},
                            life.day_start(3)) as b:
                if b.pending():
                    raise RuntimeError(f"{src} has an unslept day: S0-cal reads slept trunks")
                sd[tag] = capture_read(b._plastic(), b.base, b.raw_cortex.pipe, w, b._asst)
            log(f"[aew cal s{s}] {tag}: CAPTURE {sd[tag]['summary']['CAPTURE']:.4f} "
                f"(floor {sd[tag]['summary']['CAPTURE_floor']:.4f}) OWN-Q {sd[tag]['summary']['OWN_Q']}")
        cap[str(s)] = {"L": sd["L"]["summary"]["CAPTURE"], "B": sd["B"]["summary"]["CAPTURE"]}
        sd["replay_weights_side_read"] = replay_shares(os.path.join(REPO, lw_json.format(seed=s)))
    res["verdict"] = cal_verdict(cap)
    res["engaged"] = {"homes_read": len(res["homes"]),
                      "prefix_reads": sum(sd[t]["summary"]["n"] for sd in res["seeds"].values() for t in ("L", "B"))}
    return res


def _texts_of(b) -> list:
    return [f"{e.text}\n\n" for e in b._night_episodes()]


def build_seed_bank(cortex, seed, root, work, log=print, bkw: dict | None = None) -> tuple[dict, dict]:
    pre = os.path.join(root, PRE_FMT.format(seed=seed))
    with brain_copy(pre, os.path.join(work, f"bank_s{seed}"), cortex,
                    {"sleep_seed": seed, "replay_priority": "loss", **(bkw or {})}, _evening2()) as b:
        if not b.pending():
            raise RuntimeError(f"{pre} has no pending day: not a pre-night-2 home")
        texts = _texts_of(b)
        t0 = time.time()
        bank = build_bank(b._plastic(), [s.float() for s in b.base], b.raw_cortex.pipe, texts, shuf_seed=seed)
        bank["texts"] = texts
        bank["seconds"] = round(time.time() - t0, 1)
        pipe = b.raw_cortex.pipe
    log(f"[aew bank s{seed}] {bank['stats']} in {bank['seconds']} s")
    return bank, {"pipe": pipe}


def centred_geometry(pipe, w, bank, expand: int = 4, frac: float = 0.02, seed: int = 0) -> dict:
    """REPORT-ONLY (added after S0a STOP-a, 12-17; no rule). The S0a cosines are raw and sit at 0.7-0.99 for every
    pair: the residual input to the adapters is dominated by a component shared by all rows. Here each value row is
    centred on its layer's pool mean (feedforward inhibition against the mean trace) and the DIRECT cosine between the
    two items' value rows is read per layer and path, for sibling pairs, update pairs and every other value-row pair
    (unrelated baseline). A DG-style code is also read: a fixed random-sign sparse expansion (expand x d units, each
    the signed sum of 8 input dims) of the centred row, k-WTA to the top frac, overlap / k (chance ~ frac).
    Question: does centring / sparse coding put siblings FARTHER apart than update pairs (a key a separating write
    could use), or are entity identity and slot equally mixed at every layer?"""
    rows = {i: value_row(pipe, w, i, bank) for i in w["told"]}
    kinds = {}
    for pr in w["pairs"]:
        kinds[frozenset((pr["a"], pr["b"]))] = pr["kind"]
    items = [i for i, r in rows.items() if r is not None]
    g = torch.Generator().manual_seed(seed)
    out = {"layers": {}, "pairs": []}
    acc = {}
    for l in bank["layers"]:
        out["layers"][l] = {}
        for p in ("k", "v"):
            P = bank["pools"][l][p].float()
            mu = P.mean(0)
            d = P.shape[1]
            E = expand * d
            fan = torch.randint(0, d, (E, 8), generator=g)
            sg = torch.randint(0, 2, (E, 8), generator=g).float() * 2 - 1
            kk = max(1, int(round(frac * E)))
            def code(x):
                h = (x.cpu()[fan] * sg).sum(-1)
                c = torch.zeros(E)
                c[h.topk(kk).indices] = 1.0
                return c
            vec = {i: (P[bank["flat"][rows[i]]] - mu).cpu() for i in items}
            cod = {i: code(vec[i]) for i in items}
            per = {"sibling": [], "update": [], "unrelated": []}
            for x in range(len(items)):
                for y in range(x + 1, len(items)):
                    a, b = items[x], items[y]
                    if rows[a][0] == rows[b][0]:
                        continue
                    kind = kinds.get(frozenset((a, b)), "unrelated")
                    cc = float(F.cosine_similarity(vec[a], vec[b], dim=0))
                    ov = float((cod[a] * cod[b]).sum() / kk)
                    per[kind].append((cc, ov))
                    acc.setdefault((a, b, kind), []).append((cc, ov))
            out["layers"][l][p] = {k: {"cos_med": _median([c for c, _ in v]), "dg_med": _median([o for _, o in v]),
                                       "n": len(v)} for k, v in per.items()}
    for (a, b, kind), v in acc.items():
        if kind != "unrelated":
            out["pairs"].append({"a": a, "b": b, "kind": kind, "cos": statistics.fmean(c for c, _ in v),
                                 "dg": statistics.fmean(o for _, o in v)})
    summ = {}
    for kind in ("sibling", "update", "unrelated"):
        vals = [x for (a, b, k), v in acc.items() if k == kind for x in v]
        summ[kind] = {"cos_med": _median([c for c, _ in vals]), "dg_med": _median([o for _, o in vals]), "n": len(vals)}
    out["summary"] = summ
    out["dg_chance"] = frac
    return out


def run_geo(cortex, seeds, root, work, banks, log=print) -> dict:
    res = {"stage": "S0a-geo (report-only)", "seeds": {}}
    for s in seeds:
        w = build_world(s)
        bank, aux = banks[s]
        res["seeds"][str(s)] = centred_geometry(aux["pipe"], w, bank)
        log(f"[aew geo s{s}] {res['seeds'][str(s)]['summary']}")
    res["verdict"] = {"verdict": "REPORT-ONLY"}
    return res


def run_a(cortex, seeds, root, work, banks, log=print) -> dict:
    res = {"stage": "S0a", "seeds": {}}
    per = {}
    for s in seeds:
        w = build_world(s)
        bank, aux = banks[s]
        g = geometry_read(aux["pipe"], w, bank)
        res["seeds"][str(s)] = {**g, "bank_stats": bank["stats"]}
        per[str(s)] = {"sibling": g["sibling"], "update": g["update"], "value_rows": g["value_rows_n"],
                       "value_rows_pos": g["value_rows_pos"]}
        log(f"[aew a s{s}] sibling a {[_r(a) for a in g['sibling']]} update a {[_r(a) for a in g['update']]}")
    res["verdict"] = geometry_verdict(per)
    res["engaged"] = {"seeds": {str(s): banks[s][0]["stats"] for s in seeds}}
    return res


def _r(x, n=4):
    return None if x is None else round(x, n)


def mini_night(cortex, seed, root, work, w, bank, arm: str, mode: str, sgd_lr: float | None = None,
               shuf_i: int | None = None, log=print, bkw: dict | None = None, *, read=None, metrics=None,
               make_hook=None, trace_at=None) -> dict:
    """One arm: a fresh copy of pre_night2, Brain(replay_priority='loss'), MINI_STEPS of Brain.sleep() under the hook.
    Opt-in (brain/experiments/sq_s0.py; all None = the night and the record unchanged): read(plastic, base, pipe, w,
    asst) replaces mini_read and metrics(w, before, after) replaces mini_metrics; make_hook(plastic, device) builds the
    CreditHook instead of the bank's; trace_at = steps at which sleep()'s own read-only trace hook runs `read` (plus the
    final step): rec["trace"] = [{"step", "read"}], rec["trace_upd"] = every step's update norm."""
    rd = read or mini_read
    from tools.lab import lever
    pre = os.path.join(root, PRE_FMT.format(seed=seed))
    rec = {"arm": arm, "mode": mode, "sgd_lr": sgd_lr, "shuf_perm": shuf_i, "steps": MINI_STEPS}
    with brain_copy(pre, os.path.join(work, f"mini_s{seed}_{re.sub(r'[^A-Za-z0-9]+', '_', arm)}"), cortex,
                    {"sleep_seed": seed, "replay_priority": "loss", **(bkw or {})}, _evening2()) as b:
        plastic = b._plastic()
        pipe = b.raw_cortex.pipe
        base = [s.float() for s in b.base]
        if _texts_of(b) != bank["texts"]:
            raise RuntimeError("the copy's replay texts differ from the bank's")
        before = rd(plastic, base, pipe, w, b._asst)
        snap0 = adapter_snapshot(plastic)
        dev = next(plastic.parameters()).device
        pools = {l: {p: t.to(dev) for p, t in d.items()} for l, d in bank["pools"].items()} if mode != "off" else None
        shuf = bank["shuf"][shuf_i] if mode == "shuf" else None
        hook = make_hook(plastic, dev) if make_hook is not None else CreditHook(plastic, mode, bank["specs"], pools, shuf)
        swap = {}
        t_out = {}
        asst = b._asst

        def wrap(fn):
            def night(pl, bs, eps, generic, **kw):
                if [e[0] for e in eps] != bank["texts"]:
                    raise RuntimeError("the night's replay list differs from the bank's texts")
                if trace_at is not None:
                    if kw.get("trace") is not None:
                        raise RuntimeError("Brain sleep_trace is on: the trajectory read needs sleep()'s trace slot")
                    kw["trace"] = (tuple(int(k) for k in trace_at), lambda: {"read": rd(pl, bs, pipe, w, asst)}, t_out)
                with hook, (sgd_swap(sgd_lr, swap) if sgd_lr is not None else contextlib.nullcontext()):
                    return fn(pl, bs, eps, generic, **kw)
            return night
        b.sleep_wrap = wrap
        t0 = time.time()
        try:
            losses = b.sleep(steps=MINI_STEPS)
        finally:
            b.sleep_wrap = None
        rec["seconds"] = round(time.time() - t0, 1)
        rec["steps_run"] = len(losses)
        rec["loss_first_last"] = [losses[0], losses[-1]] if losses else None
        after = rd(plastic, base, pipe, w, b._asst)
        snap1 = adapter_snapshot(plastic)
        rec["replay_weights"] = [{"text": r["text"][:80], "weight": r["weight"]} for r in (b.last_replay_weights or [])]
    if sgd_lr is not None and swap.get("calls") != 1:
        raise RuntimeError(f"sgd_swap did not engage exactly once ({swap})")
    if mode == "off":
        hook.rec.pop("first", None)
    if hook.rec.get("first"):
        f = hook.rec["first"]
        hook.rec["first"] = {k: {"median": _median(v), "max": max(v) if v else None, "n": len(v)} for k, v in f.items()}
    rec["engaged"] = {**hook.rec, "draws": hook.draws, "n_draws": len(hook.draws), "sgd_swaps": swap.get("calls", 0)}
    rec["before"], rec["after"] = before, after
    rec["metrics"] = (metrics or mini_metrics)(w, before, after)
    if trace_at is not None:
        rec["trace"] = [{"step": p["step"], "read": p["read"]} for p in t_out.get("points", [])]
        rec["trace_upd"] = list(t_out.get("upd", []))
    d = flat_delta(snap0, snap1)
    rec["update_norm"] = float(d.norm())
    lever(f"s{seed} {arm} adapters", 0.0, round(rec["update_norm"], 6))
    rec["_delta"] = d
    rec["_snaps"] = (snap0, snap1)
    log(f"[aew a' s{seed}] {arm}: own_told {rec['metrics']['own_told']:.4f} own_q {rec['metrics']['own_q']:.4f} "
        f"transfer {rec['metrics']['transfer']} ({rec['seconds']} s)")
    return rec


def _strip(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if not k.startswith("_")}


def run_aprime(cortex, seeds, root, work, banks, sgd_grid=SGD_GRID, n_shuf=N_SHUF, log=print,
               bkw: dict | None = None) -> dict:
    from tools.lab import undefined_if_empty, void_if
    res = {"stage": "S0a'", "seeds": {}, "constants": {"MINI_STEPS": MINI_STEPS, "K_COMP": K_COMP,
           "TRANSFER_MAX": TRANSFER_MAX, "OWN_MIN": OWN_MIN, "SHUF_MIN": SHUF_MIN, "N_SHUF": n_shuf,
           "SGD_GRID": list(sgd_grid), "weights": "divisive by the pool maximum (w_j = a_j / max a)"}}
    recs, worlds = {}, {}
    for s in seeds:
        w = worlds[s] = build_world(s)
        bank = banks[s][0]
        r = recs[s] = {}
        r["U"] = mini_night(cortex, s, root, work, w, bank, "U", "off", log=log, bkw=bkw)
        r["CA"] = mini_night(cortex, s, root, work, w, bank, "CA", "ca", log=log, bkw=bkw)
        r["CAB"] = mini_night(cortex, s, root, work, w, bank, "CAB", "cab", log=log, bkw=bkw)
        for lr in sgd_grid:
            r[f"CAB-SGD@{lr}"] = mini_night(cortex, s, root, work, w, bank, f"CAB-SGD@{lr}", "cab", sgd_lr=lr,
                                            log=log, bkw=bkw)
        for n in range(n_shuf):
            r[f"SHUF-{n + 1}"] = mini_night(cortex, s, root, work, w, bank, f"SHUF-{n + 1}", "shuf", shuf_i=n,
                                            log=log, bkw=bkw)
    own_u = statistics.fmean(recs[s]["U"]["metrics"]["own_told"] for s in seeds)
    grid = {lr: statistics.fmean(recs[s][f"CAB-SGD@{lr}"]["metrics"]["own_told"] for s in seeds) for lr in sgd_grid}
    pick = pick_sgd_lr(own_u, grid)
    sgd_bad = sgd_unmatched_reason(pick)
    res["sgd_pick"] = pick
    if pick["lr"] is not None:
        for s in seeds:
            recs[s]["CAB-SGD"] = recs[s][f"CAB-SGD@{pick['lr']}"]
    if sgd_bad is None:
        # U-SGD: the uncentred night under the same SGD lr, the SGD arms' denominator (optimiser not confounded)
        for s in seeds:
            w, bank = worlds[s], banks[s][0]
            recs[s]["U-SGD"] = mini_night(cortex, s, root, work, w, bank, "U-SGD", "off", sgd_lr=pick["lr"], log=log,
                                          bkw=bkw)
            for n in range(n_shuf):
                recs[s][f"SHUF-SGD-{n + 1}"] = mini_night(cortex, s, root, work, w, bank, f"SHUF-SGD-{n + 1}", "shuf",
                                                          sgd_lr=pick["lr"], shuf_i=n, log=log, bkw=bkw)
        pick["u_sgd_own_told_vs_adam_U"] = statistics.fmean(recs[s]["U-SGD"]["metrics"]["own_told"] for s in seeds) / \
            own_u if own_u else None
    else:
        log(f"[aew a'] SGD pair not run or judged: {sgd_bad}")
    # engagement: an arm whose hook did not engage is VOID (never read as a negative on centred credit)
    void = {}
    for s in seeds:
        r = recs[s]
        for arm, a in r.items():
            ref = None
            if a["mode"] == "shuf":
                ref = (r.get("CAB-SGD") if a["sgd_lr"] is not None else r.get("CAB"))
                ref = ref["engaged"] if ref is not None else None
            why = engagement_void({**a["engaged"], "steps_run": a["steps_run"]}, a["mode"], MINI_STEPS, ref)
            if a["engaged"]["draws"] != r["U"]["engaged"]["draws"]:
                why.append("replay draws differ from U's")
            if why:
                void.setdefault(str(s), {})[arm] = why
            void_if(bool(why), f"s{s} {arm}: {'; '.join(why)}")
    res["void_arms"] = void

    def vmap(s_list):
        """arm-level void for the verdict: SHUF / SHUF-SGD void if any permutation is."""
        out = {}
        for s in s_list:
            for arm, why in void.get(str(s), {}).items():
                tag = "SHUF-SGD" if arm.startswith("SHUF-SGD-") else "SHUF" if arm.startswith("SHUF-") else arm
                out.setdefault(tag, []).extend(f"s{s}: {x}" for x in why)
        return out
    # per seed: metrics, cosine with U's update, sibling / own value-row change ratios, draws equal U
    per_seed = {}
    for s in seeds:
        w, bank, r = worlds[s], banks[s][0], recs[s]
        u = r["U"]
        vrow = {i: value_row(banks[s][1]["pipe"], w, i, bank) for i in w["told"]}
        sib_rows = [vrow.get(y) for x in w["day2"] for y in siblings(w, x)]
        own_rows = [vrow.get(x) for x in w["day2"]]
        ch_u = (row_change(*u["_snaps"], bank, sib_rows), row_change(*u["_snaps"], bank, own_rows))
        out = {}
        for arm, a in r.items():
            m = dict(a["metrics"])
            du, da = u["_delta"], a["_delta"]
            m["cos_update_vs_U"] = float(du @ da / (du.norm() * da.norm())) if du.norm() > 0 and da.norm() > 0 else None
            m["update_norm_ratio"] = float(da.norm() / du.norm()) if du.norm() > 0 else None
            if "U-SGD" in r and a["sgd_lr"] is not None:   # the SGD arms against their own optimiser's plain night
                ds = r["U-SGD"]["_delta"]
                m["cos_update_vs_U_SGD"] = float(ds @ da / (ds.norm() * da.norm())) \
                    if ds.norm() > 0 and da.norm() > 0 else None
            ch = (row_change(*a["_snaps"], bank, sib_rows), row_change(*a["_snaps"], bank, own_rows))
            m["sibling_row_change_ratio"] = ch[0] / ch_u[0] if ch[0] is not None and ch_u[0] else None
            m["own_row_change_ratio"] = ch[1] / ch_u[1] if ch[1] is not None and ch_u[1] else None
            m["draws_equal_U"] = a["engaged"]["draws"] == u["engaged"]["draws"]
            m["before_max_diff_vs_U"] = max((abs(a["before"][k][x] - u["before"][k][x]) for k in u["before"]
                                             for x in u["before"][k] if math.isfinite(u["before"][k][x])), default=None)
            out[arm] = m
        for tag, pref in (("SHUF", "SHUF-"), ("SHUF-SGD", "SHUF-SGD-")):
            sh = [out[k] for k in out if k.startswith(pref) and (tag == "SHUF-SGD" or not k.startswith("SHUF-SGD"))]
            if sh:
                out[tag] = {k: statistics.fmean(x[k] for x in sh) if all(x.get(k) is not None for x in sh) else None
                            for k in ("transfer", "own_told", "own_q", "transfer_sib", "transfer_id")}
                out[tag]["n_perm"] = len(sh)
        per_seed[str(s)] = out
        res["seeds"][str(s)] = {"arms": {k: _strip(v) for k, v in r.items() if not k.startswith("CAB-SGD@")
                                         or k == f"CAB-SGD@{pick['lr']}"},
                                "grid_arms": {k: {kk: vv for kk, vv in _strip(v).items() if kk not in ("before", "after")}
                                              for k, v in r.items() if k.startswith("CAB-SGD@")},
                                "metrics": out}
    pooled = {arm: pool_metrics(per_seed, arm) for arm in ("U", "CA", "CAB", "SHUF", "U-SGD", "CAB-SGD", "SHUF-SGD")}
    res["pooled"] = pooled
    undefined_if_empty("S0a' transfer reads", sum(per_seed[str(s)]["U"]["n_transfer"] for s in seeds),
                       "n/a", "transfer reads")
    res["verdict"] = mini_verdict({k: v for k, v in pooled.items() if v is not None}, vmap(seeds), sgd_bad)
    res["verdict"]["per_seed"] = {str(s): mini_verdict({k: v for k, v in per_seed[str(s)].items()
                                                        if k in VERDICT_ARMS}, vmap([s]), sgd_bad)
                                  for s in seeds}
    res["engaged"] = {str(s): {arm: {"steps_run": recs[s][arm]["steps_run"],
                                     "rows_projected": recs[s][arm]["engaged"]["rows_projected"],
                                     "competitors": recs[s][arm]["engaged"]["competitors"],
                                     "centred_forwards": recs[s][arm]["engaged"]["centred_forwards"],
                                     "n_draws": recs[s][arm]["engaged"]["n_draws"],
                                     "a_resid_max": recs[s][arm]["engaged"]["a_resid_max"],
                                     "b_resid_max": recs[s][arm]["engaged"]["b_resid_max"],
                                     "first_forward": recs[s][arm]["engaged"].get("first")}
                               for arm in recs[s]} for s in seeds}
    return res


# ================================================================ outputs
def _fmt(x):
    if isinstance(x, float):
        return f"{x:.4g}"
    return str(x)


def render_md(res: dict) -> str:
    v = res.get("verdict", {})
    L = [f"# AEW {res['stage']}, {res.get('date')}",
         f"\n_report-only; cortex {res.get('model')}; device {res.get('device')}; seeds {res.get('seeds_run')}; "
         f"data root {res.get('data_root')}_\n",
         f"**Verdict: {v.get('verdict')}**" + (f" ({v.get('why')})" if v.get("why") else ""),
         "\nRules: " + "; ".join(f"{k}: {t}" for k, t in v.get("rules", {}).items()), ""]
    if res["stage"] == "S0-cal":
        L += ["| seed | home | CAPTURE | floor | told | identity | D frame | OWN-Q | OWN-Q floor |", "|---" * 9 + "|"]
        for s, sd in res["seeds"].items():
            for t in ("L", "B"):
                m = sd[t]["summary"]
                L.append(f"| {s} | {t} | {_fmt(m['CAPTURE'])} | {_fmt(m['CAPTURE_floor'])} | {_fmt(m['CAPTURE_told'])} | "
                         f"{_fmt(m['CAPTURE_identity'])} | {_fmt(m['CAPTURE_d_frame'])} | {_fmt(m['OWN_Q'])} | "
                         f"{_fmt(m['OWN_Q_floor'])} |")
        L.append(f"\nPer seed: {json.dumps(v.get('per_seed'))}")
        L.append("\n## Per prefix (L): capture / floor, top captor\n")
        for s, sd in res["seeds"].items():
            for r in sd["L"]["rows"]:
                L.append(f"- s{s} {r['kind']} {r['item']} {r['tag']}: {_fmt(r['capture'])} / {_fmt(r['capture_floor'])} "
                         f"top {r.get('top_captor')!r} {_fmt(r.get('top_captor_p'))}; own {_fmt(r['own_q'])}")
    elif res["stage"] == "S0a":
        L.append(f"pooled median sibling a {_fmt(v.get('pooled_median_sibling'))}, update a "
                 f"{_fmt(v.get('pooled_median_update'))}; share of value rows with a > 0 competitor {_fmt(v.get('share_pos'))}")
        L.append(f"\nchecks {v.get('checks')}; per seed {json.dumps(v.get('per_seed'))}\n")
        L.append("Note: A-3 is near-vacuous for these rows (the A_v input h = relu(.)^2 is nonnegative, so its cosines are "
                 ">= 0, and a best-of-many-rows cosine is almost always > 0); kept as the doc's rule, not changed post hoc. "
                 "Report-only margin (best episode a minus the median episode's best a), median per seed: "
                 + json.dumps({s: _r(sd.get("value_row_margin_median")) for s, sd in res["seeds"].items()}) + "\n")
        L += ["| seed | pair | kind | a | a_k | a_v |", "|---|---|---|---|---|---|"]
        for s, sd in res["seeds"].items():
            for p in sd["pairs"]:
                L.append(f"| {s} | {p['a']} / {p['b']} | {p['kind']} | {_fmt(p.get('a_val'))} | {_fmt(p.get('a_k'))} | "
                         f"{_fmt(p.get('a_v'))} |")
    elif res["stage"].startswith("S0a-geo"):
        L.append("Centred direct cosine (cos) and DG k-WTA overlap (dg, chance ~ frac) between two items' value rows, "
                 "median over layers x paths x pairs. Separation a write could use = sibling cos/dg well BELOW update.\n")
        L += ["| seed | kind | cos med | dg med | n |", "|---|---|---|---|---|"]
        for s, sd in res["seeds"].items():
            for k, m in sd["summary"].items():
                L.append(f"| {s} | {k} | {_fmt(m['cos_med'])} | {_fmt(m['dg_med'])} | {m['n']} |")
        L += ["\n| seed | pair | kind | cos | dg |", "|---|---|---|---|---|"]
        for s, sd in res["seeds"].items():
            for p in sd["pairs"]:
                L.append(f"| {s} | {p['a']} / {p['b']} | {p['kind']} | {_fmt(p['cos'])} | {_fmt(p['dg'])} |")
        L += ["\nPer layer (path k): sibling / update / unrelated cos med", ""]
        for s, sd in res["seeds"].items():
            L.append(f"s{s}: " + "; ".join(
                f"L{l} {_fmt(d['k']['sibling']['cos_med'])}/{_fmt(d['k']['update']['cos_med'])}/"
                f"{_fmt(d['k']['unrelated']['cos_med'])}" for l, d in sd["layers"].items()))
    else:
        pk = res.get("sgd_pick") or {}
        L.append(f"SGD pick: lr {pk.get('lr')}, |log mismatch| {_fmt(pk.get('log_mismatch'))} (tol {_fmt(pk.get('match_tol'))}), "
                 f"edge {pk.get('edge')}, matched {pk.get('matched')}; U-SGD own-T / U own-T "
                 f"{_fmt(pk.get('u_sgd_own_told_vs_adam_U'))}; grid {pk.get('grid')}"
                 + (f"; CAVEAT: {pk['why']}" if pk.get("why") else "") + "\n")
        L.append("SGD arms are judged against U-SGD (same lr); their ratios to Adam U are under ratios.*.vs_adam_U.\n")
        L.append(f"VOID arms (engagement): {json.dumps(res.get('void_arms') or {})}\n")
        L += ["| seed | arm | OWN-T | OWN-Q | TRANSFER | sib | id | cos(dW, dW_U) | sib row chg / U | own row chg / U |",
              "|---" * 10 + "|"]
        for s, sd in res["seeds"].items():
            for arm, m in sd["metrics"].items():
                L.append(f"| {s} | {arm} | {_fmt(m.get('own_told'))} | {_fmt(m.get('own_q'))} | {_fmt(m.get('transfer'))} | "
                         f"{_fmt(m.get('transfer_sib'))} | {_fmt(m.get('transfer_id'))} | {_fmt(m.get('cos_update_vs_U'))} | "
                         f"{_fmt(m.get('sibling_row_change_ratio'))} | {_fmt(m.get('own_row_change_ratio'))} |")
        L.append(f"\nPooled: {json.dumps(res.get('pooled'))}\n\nRatios: {json.dumps(v.get('ratios'))}")
    L.append(f"\n## Engaged\n\n```\n{json.dumps(res.get('engaged'), default=str)[:6000]}\n```")
    return "\n".join(L) + "\n"


def write_stage(res: dict, out_dir: str, name: str):
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, name)
    with open(base + ".json", "w") as fh:
        json.dump(res, fh, indent=1, default=lambda o: o.tolist() if torch.is_tensor(o) else str(o))
    with open(base + ".md", "w") as fh:
        fh.write(render_md(res))
    return base


def _header(res, a, root, model_load_s):
    res.update({"date": str(datetime.date.today()), "model": a.model, "device": a.device, "host": socket.gethostname(),
                "seeds_run": a.seeds, "data_root": root, "model_load_s": model_load_s,
                "record": "brain/research/2026-12-17-interference-design-round.md"})
    try:
        res["code_commit"] = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True,
                                            check=True).stdout.strip()
    except Exception:
        res["code_commit"] = None
    return res


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="AEW Step 0: S0-cal, S0a, S0a' (report-only)")
    ap.add_argument("--stage", choices=("cal", "a", "geo", "aprime", "all"), default="all")
    ap.add_argument("--seeds", nargs="+", default=["42", "43"], help="e.g. --seeds 42 43 (or 42,43)")
    ap.add_argument("--out", default=OUT_DEFAULT, help="output directory")
    ap.add_argument("--data-root", default=None, help="brain_data root (default: the worktree's, else the main checkout's)")
    ap.add_argument("--work", default=WORK_DEFAULT, help="disk scratch for home copies (not /tmp, never a saved home)")
    ap.add_argument("--lw-json", default=LW_JSON_FMT, help="loss life_weekly JSON per seed (side read)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cuda-precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--sgd-grid", default=",".join(str(x) for x in SGD_GRID))
    ap.add_argument("--n-shuf", type=int, default=N_SHUF)
    ap.add_argument("--no-gate", action="store_true",
                    help="--stage all: run every stage even after S0-cal VOID or S0a not GO (the doc stops there)")
    ap.add_argument("--brain-kw", default=None, help="JSON dict of extra Brain(...) args for every copy (tests / smoke)")
    a = ap.parse_args(argv)
    a.seeds = [int(x) for s in a.seeds for x in str(s).split(",") if x.strip()]
    a.sgd_grid = tuple(float(x) for x in a.sgd_grid.split(",") if x.strip())
    a.brain_kw = json.loads(a.brain_kw) if a.brain_kw else None
    if a.n_shuf < 3:
        ap.error("--n-shuf must be >= 3 (the doc's several permutations)")
    return a


def main(argv=None, cortex=None, log=print):
    a = parse_args(argv)
    root = resolve_data_root(a.data_root)
    work = os.path.abspath(a.work)
    for s in a.seeds:
        for fmt in (L_FMT, B_FMT, PRE_FMT):
            check_disjoint(os.path.join(root, fmt.format(seed=s)), work)
    t0 = time.time()
    if cortex is None:
        from brain.cortex import Cortex, resolve_model
        cortex = Cortex(model_path=resolve_model(a.model), device=a.device, cuda_precision=a.cuda_precision)
    load_s = round(time.time() - t0, 1)
    stages = list(STAGES if a.stage == "all" else (a.stage,))
    gate = a.stage == "all" and not a.no_gate
    out = {}

    def stop(after: str, why: str):
        """Doc stop rule under --stage all: skip the later stages (--no-gate runs them anyway)."""
        skipped = [st for st in stages if STAGES.index(st) > STAGES.index(after)]
        for st in skipped:
            out[st] = f"SKIPPED ({why}, stopped per doc)"
            stages.remove(st)
        if skipped:
            log(f"stopped per doc after {after}: {why}; skipped {skipped} (--no-gate forces them)")
    if "cal" in stages:
        res = _header(run_cal(cortex, a.seeds, root, work, a.lw_json, log, a.brain_kw), a, root, load_s)
        p = write_stage(res, a.out, "aew_s0_cal")
        out["cal"] = res["verdict"]["verdict"]
        log(f"S0-cal: {out['cal']} -> {p}.json")
        if gate and out["cal"] == "VOID":
            stop("cal", "S0-cal CAL-1 VOID")
    banks = {}
    if "a" in stages or "aprime" in stages or "geo" in stages:
        for s in a.seeds:
            banks[s] = build_seed_bank(cortex, s, root, work, log, a.brain_kw)
    if "a" in stages:
        res = _header(run_a(cortex, a.seeds, root, work, banks, log), a, root, load_s)
        p = write_stage(res, a.out, "aew_s0_a")
        out["a"] = res["verdict"]["verdict"]
        log(f"S0a: {out['a']} -> {p}.json")
        if gate and out["a"] != "GO":
            stop("a", f"S0a {out['a']}")
    if "geo" in stages:
        res = _header(run_geo(cortex, a.seeds, root, work, banks, log), a, root, load_s)
        p = write_stage(res, a.out, "aew_s0_geo")
        out["geo"] = "REPORT-ONLY"
        log(f"S0a-geo -> {p}.json")
    if "aprime" in stages:
        res = _header(run_aprime(cortex, a.seeds, root, work, banks, a.sgd_grid, a.n_shuf, log, a.brain_kw), a, root,
                      load_s)
        p = write_stage(res, a.out, "aew_s0_aprime")
        out["aprime"] = res["verdict"]["verdict"]
        log(f"S0a': {out['aprime']} -> {p}.json")
    shutil.rmtree(work, ignore_errors=True)
    log(f"verdicts {out}")
    return out


if __name__ == "__main__":
    main()
