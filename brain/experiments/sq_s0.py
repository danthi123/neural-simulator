# Capability: Lifelong learning
# Scope: interference wall, the shared instrument fix + the Adam-vs-key read (research round section 1 + the refuter's cross-cutting point 0): absolute log p, told/question split of sibling transfer, sibling margin M, value-token logit change, S_Q; 30-step U / U-SGD / ENT-SGD / CENTRE-SGD / CENTRE-ENT-SGD mini-nights; a 480-step trajectory of U, U-SGD and a low-lr Adam night; report-only, no Brain switch, no default, no core edit
# Record: brain/research/2026-12-17-interference-research-round.md (sections 0, 1; Critique 0 "fact (4) was only ever measured under Adam"; "Order the refuter would run" item 1)
# Expected-fail: plausible KEY-WALL (ELW's masked arms all had update norms 0.92-0.96 x U under Adam; if SGD keeps S_Q near U-SGD's for every credit change, the raw key geometry, not Adam, carries the transfer) or MIXED; either is a verdict on the credit changes tested here, not on sibling separation as a capability
"""SQ Step 0 (dev split, seeds 42 and 43). Report-only: no brain default changes, no new Brain switch, no core edit.
brain/sleep.py, brain/plastic_cortex.py and brain/brain.py are untouched. The mini-night is aew_s0.mini_night (a fresh
disk copy of <root>/_uon_s<seed>/pre_night2, Brain(replay_priority="loss"), real Brain.sleep(), the same sleep_seed
and replay draws in every arm: no hook draws RNG) with its opt-in read / metrics / make_hook / trace_at arguments.

INSTRUMENT (sq_read / sq_metrics; replaces aew mini_read / mini_metrics here, which stay as they were). For every
day-2 NEW item x, at every read prefix, the no-grad last-position read of the fp32 PlasticCortex from the birth state
keeps: lp = log p(x's value first tokens) = logsumexp of log_softmax over the set (aew value_tokens), BEFORE and AFTER
the night (absolute, not only the change), and lg = logsumexp of the RAW pre-softmax logits over the same set (the
token's logit for a one-token set; linear in dW to first order, no saturation at log p = 0). Rows (prefix kinds):
  own_told  x's told prefix               own_q   x's direct + reworded question prefixes
  sib_told  each sibling y's told prefix  sib_q   each sibling y's question prefixes      id_q  the identity questions
  (siblings = aew_s0.siblings: told items of x's frame family except x and the item x supersedes)
dlogp = lp_after - lp_before, dlogit = lg_after - lg_before, per row. Means are flat over rows (as aew mini_metrics):
OWN-T, OWN-Q, TRANSFER-SIB (told + question rows, = ELW's number: the legacy mini_metrics is recomputed beside it as a
check), TRANSFER-SIB-T (told rows), TRANSFER-SIB-Q (question rows), TRANSFER-ID; the same in logits.
  S_Q       = TRANSFER-SIB-Q / OWN-Q (dlogp means; None if OWN-Q <= 0)
  S_Q_logit = the same on dlogit
  M (every sib_q row, before and after) = lp(y's own value first tokens) - lp(x's), each set minus the tokens the two
            share (None when either exclusive set is empty: counted, never read as 0). M > 0: the sibling's own value
            still wins at its own question.
ARMS (--stage arms; --steps 30, loss priority, pre_night2 homes; the credit hooks are aew_s0.CreditHook and a mask-mode
subclass, CentreHook; only replay forwards of bank episodes get the changed credit, the keep-KL forwards are plain):
  U               Adam (sleep.py's), hook off: report
  U-SGD@<lr>      hook off under plain SGD (aew sgd_swap), one per aew SGD_GRID lr
  U-SGD           U-SGD at the lr picked by aew pick_sgd_lr: pooled own told-prefix gain nearest Adam U's (the grid,
                  the pick, the |log ratio|, matched and the grid-edge flag are recorded)
  PLAIN-SGD       Brain.sleep under sgd_swap at that lr with no hook at all: U-SGD must equal it bit for bit
  ENT-SGD         ELW's ENT mask (elw_s0.build_masks: told episodes keep only the C3 entity rows) under SGD
  CENTRE-SGD      A_k credit (k - mu), B_k credit (k - mu) A_k, at every row; the A_v / B_v path plain; under SGD
  CENTRE-ENT-SGD  both: ((k - mu) * m, ((k - mu) A_k) * m) on the k path, the ENT mask on the v path; under SGD
  CENTRE-KV-SGD   report only (not in R1 / R2): CENTRE-SGD + the v path centred on mu_h (the mean adapter-free h)
  mu (per adapter layer) = the mean k_in (and mu_h the mean relu(k_in K)^2) over every token row of the brain's OWN
  lived stream: each day-1 and day-2 turn of that home's life as it heard and said it, "User: <heard>\\n\\n<asst>
  <said>\\n\\n", read adapters OFF from the birth state (base_state); source: --lived-json (update_oracle_night's
  results, the run that lived the _uon homes); n rows, n texts, |mu| per layer and a provenance check (every heard
  telling stored in the home is a lived 'you' line) are recorded.
TRAJECTORY (--stage traj; queued separately): U (Adam), U-SGD (the arms stage's pick, or --sgd-lr) and U-LOWLR (Adam,
Brain(sleep_lr=1.25e-4)) for --traj-steps (480) steps, read through sleep()'s own read-only trace hook (trace=(at, fn,
out): before the update of each step in at, and once after the last step) at --traj-points (30, 60, 120, 240, 480).
FIXED RULES (before data; pure functions, tested branch by branch; report-only: they name the next step, nothing else is
judged). Ratios are per seed, arm / U-SGD.
  R1 ADAM-ARTIFACT if S_Q(ENT-SGD) <= 0.4 x S_Q(U-SGD) or S_Q(CENTRE-SGD) <= 0.4 x S_Q(U-SGD), on both seeds, with
     OWN-Q of that arm >= 0.5 x U-SGD's (the key geometry works once Adam is removed; next = an SGD / centred slept
     write)
  R2 KEY-WALL if ENT-SGD, CENTRE-SGD and CENTRE-ENT-SGD all have S_Q >= 0.75 x S_Q(U-SGD) on both seeds
  MIXED otherwise; UNDEFINED if U-SGD's OWN-Q or S_Q <= 0 on a seed; VOID if U-SGD, ENT-SGD, CENTRE-SGD or
  CENTRE-ENT-SGD failed engagement (steps, draws = steps and = U's, kept / masked rows = the masks', centred rows = all
  rows of the drawn episodes, U-SGD == PLAIN-SGD bit for bit, every day-2 item located for the ENT arms, the lived
  source covers the home); INCOMPLETE if fewer than two seeds (the rule's outcome is kept as "provisional").
  T1 EARLY-PHASE if U's S_Q at the last trajectory step <= 0.5 on both seeds
  T2 PERSISTENT if U's S_Q >= 0.8 at the last step on both seeds and U-LOWLR's too
  T3 MARGIN-OK if, at the last step of U, >= 80% of the sib_q rows have M >= +3 nats (so the median M >= +3) on both
     seeds (then later gates use M); the share is over ALL sib_q rows, a row with no defined M (the sibling's and the
     new value's first tokens coincide) counts as not passing, and the undefined count is printed beside the flag
Two seeds: a Step-0 read, no generalisation claim. Nothing here changes a Brain default.

    python -m brain.experiments.sq_s0 --stage arms --seeds 42 43 --model 1.5b --device cuda --out brain/experiments/results/sq_s0/
    python -m brain.experiments.sq_s0 --stage traj --seeds 42 43 --model 1.5b --device cuda --out brain/experiments/results/sq_s0/
GPU (1.5B fp16 cortex, fp32 plastic; ELW measured ~15 s per 30-step night, ~0.5 s per step): arms per seed one bank
open, one lived read (~19 short forwards), 13 nights of 30 steps (U, 7 grid, PLAIN-SGD, 4 arms) -> ~12-15 min both seeds;
traj per seed 3 nights of 480 steps + 5 reads each -> ~30-35 min both seeds. Run as a module. The traj stage reads the
SGD lr from <out>/sq_s0.json (the arms stage) unless --sgd-lr is given, and merges into the same files.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import time
import types

import torch

from brain.experiments import aew_s0 as A
from brain.experiments import elw_s0 as E
from brain.experiments import wrb_s0 as W
from brain.plastic_cortex import PlasticCortex

REPO = A.REPO
RECORD = ("brain/research/2026-12-17-interference-research-round.md (sections 0, 1; Critique 0; refuter order item 1)")
OUT_DEFAULT = "brain/experiments/results/sq_s0/"
NAME = "sq_s0"
WORK_DEFAULT = os.path.join(REPO, "_scratch_sq", "work")
LIVED_DEFAULT = "brain/experiments/results/update_oracle_night/update_oracle_night.json"
STEPS_DEFAULT = 30
TRAJ_STEPS_DEFAULT = 480
TRAJ_POINTS = (30, 60, 120, 240, 480)
LOW_LR = 1.25e-4
TAGS = ("direct", "reworded")
KINDS = ("own_told", "own_q", "sib_told", "sib_q", "id_q")
# fixed before data
R1_SQ_MAX, R1_OWNQ_MIN, R2_SQ_MIN = 0.4, 0.5, 0.75
T1_SQ_MAX, T2_SQ_MIN, T3_M_MIN, T3_SHARE_MIN = 0.5, 0.8, 3.0, 0.8
R1_ARMS = ("ENT-SGD", "CENTRE-SGD")
SGD_ARMS = ("ENT-SGD", "CENTRE-SGD", "CENTRE-ENT-SGD")
VERDICT_ARMS = ("U-SGD",) + SGD_ARMS
REPORT_ARMS = ("U", "CENTRE-KV-SGD")
CENTRE_ARMS = {"CENTRE-SGD": ("ONES", ("k",)), "CENTRE-ENT-SGD": ("ENT", ("k",)), "CENTRE-KV-SGD": ("ONES", ("k", "v"))}
TRAJ_ARMS = ("U", "U-SGD", "U-LOWLR")
NEXT = {
    "ADAM-ARTIFACT": "the key geometry works once Adam is removed; next = an SGD / centred slept write",
    "KEY-WALL": "every SGD credit change keeps the sibling transfer: the raw key carries it, not Adam; next = Method 1 "
                "(whitened key, C from the lived stream), refuter order item 2",
    "MIXED": "no arm reaches the 0.4 cut on both seeds and not every arm stays at 0.75: read the per-seed ratios; "
             "next = Method 1 Step 0a judged on S_Q",
    "T1": "fact (4) is the early broad-mode phase of a night: method gates are also read at step 120",
    "T2": "the shared mode is not outgrown by a longer or slower night: a slow-cortex regime alone is ruled out",
    "T3": "the mini-night overstates capture: later gates use M instead of S_Q",
}


# ================================================================ instrument (reads: no grad, no RNG)
def token_sets(pipe, w: dict) -> dict:
    """{key: sorted token ids}: every day-2 item and its siblings (aew value_tokens), "old:<x>" for an update (the old
    value's tokens minus the new's) and, per (x, sibling y), the exclusive sets "ex:<y>|<x>" (y's minus x's) and
    "ex:<x>|<y>" (x's minus y's)."""
    need = list(w["day2"]) + [y for x in w["day2"] for y in A.siblings(w, x)]
    toks = {i: A.value_tokens(pipe, w, i) for i in dict.fromkeys(need)}
    out = dict(toks)
    for x in w["day2"]:
        if x in w["upd"]:
            out[f"old:{x}"] = sorted(set(A.value_tokens(pipe, w, w["old_of"][x])) - set(toks[x]))
        for y in A.siblings(w, x):
            out[f"ex:{y}|{x}"] = sorted(set(toks[y]) - set(toks[x]))
            out[f"ex:{x}|{y}"] = sorted(set(toks[x]) - set(toks[y]))
    return out


def sq_read(plastic, base, pipe, w, asst: str = "Assistant:") -> dict:
    """{"lp": {prefix name: {set key: log p of the set}}, "lg": {...: logsumexp of the raw logits over the set}} at
    every aew mini_prefixes prefix (the lp values are aew mini_read's, bit for bit)."""
    pre = A.mini_prefixes(w, asst)
    rd = A.last_logprobs(plastic, base, pipe, list(pre.values()), True, logits=True)
    ts = token_sets(pipe, w)
    return {"lp": {n: {k: A.lp_set(rd[t][0], v) for k, v in ts.items()} for n, t in pre.items()},
            "lg": {n: {k: A.lp_set(rd[t][1], v) for k, v in ts.items()} for n, t in pre.items()}}


def read_rows(w: dict) -> list:
    """The row plan: [{"x", "kind", "prefix", ("y")}] for every day-2 new item x (KINDS)."""
    rows = []
    for x in w["day2"]:
        rows.append({"x": x, "kind": "own_told", "prefix": f"told:{x}"})
        rows += [{"x": x, "kind": "own_q", "prefix": f"q:{x}:{t}"} for t in TAGS]
        for y in A.siblings(w, x):
            rows.append({"x": x, "y": y, "kind": "sib_told", "prefix": f"told:{y}"})
            rows += [{"x": x, "y": y, "kind": "sib_q", "prefix": f"q:{y}:{t}"} for t in TAGS]
        rows += [{"x": x, "kind": "id_q", "prefix": f"q:{i}:{t}"} for i in w["identity"] for t in TAGS]
    return rows


def margin(lp: dict, prefix: str, x: str, y: str) -> float | None:
    """M = lp(y's own value, exclusive) - lp(x's value, exclusive) at prefix; None if either exclusive set is empty."""
    a, b = lp[prefix].get(f"ex:{y}|{x}"), lp[prefix].get(f"ex:{x}|{y}")
    if a is None or b is None or not math.isfinite(a) or not math.isfinite(b):
        return None
    return a - b


def _mean(v):
    v = [x for x in v if x is not None]
    return statistics.fmean(v) if v else None


def _median(v):
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def s_q(sib, own):
    """S_Q = sibling question-row gain / own question gain; None unless own > 0."""
    if sib is None or own is None or not own > 0:
        return None
    return sib / own


def summarise_rows(rows: list) -> dict:
    """Flat means over rows per kind (dlogp and dlogit), absolute lp / logit means before and after, S_Q, S_Q_logit and
    the M distribution at the sib_q rows. Pure."""
    by = {k: [r for r in rows if r["kind"] == k] for k in KINDS}
    s = {}
    for k in KINDS:
        s[k] = _mean(r["dlogp"] for r in by[k])
        s[k + "_logit"] = _mean(r["dlogit"] for r in by[k])
        s["n_" + k] = len(by[k])
    sib = by["sib_told"] + by["sib_q"]
    tr = sib + by["id_q"]
    out = {"own_told": s["own_told"], "own_q": s["own_q"], "transfer_sib": _mean(r["dlogp"] for r in sib),
           "transfer_sib_told": s["sib_told"], "transfer_sib_q": s["sib_q"], "transfer_id": s["id_q"],
           "transfer": _mean(r["dlogp"] for r in tr), "n_transfer": len(tr),
           "own_told_logit": s["own_told_logit"], "own_q_logit": s["own_q_logit"],
           "transfer_sib_logit": _mean(r["dlogit"] for r in sib), "transfer_sib_told_logit": s["sib_told_logit"],
           "transfer_sib_q_logit": s["sib_q_logit"], "transfer_id_logit": s["id_q_logit"],
           "n_rows": {k: s["n_" + k] for k in KINDS}}
    out["S_Q"] = s_q(out["transfer_sib_q"], out["own_q"])
    out["S_Q_logit"] = s_q(out["transfer_sib_q_logit"], out["own_q_logit"])
    out["abs"] = {k: {"lp_before": _mean(r["lp_before"] for r in by[k]), "lp_after": _mean(r["lp_after"] for r in by[k]),
                      "logit_before": _mean(r["logit_before"] for r in by[k]),
                      "logit_after": _mean(r["logit_after"] for r in by[k])} for k in KINDS}
    mb = [r.get("M_before") for r in by["sib_q"]]
    ma = [r.get("M_after") for r in by["sib_q"]]
    defined = [m for m in ma if m is not None]
    out["M"] = {"median_before": _median(mb), "median_after": _median(ma),
                "median_change": _median(r.get("dM") for r in by["sib_q"]),
                # T3's share: over ALL sib_q rows, an undefined M (no exclusive first token) counts as not passing
                "share_after_ge_min": (sum(m >= T3_M_MIN for m in defined) / len(ma)) if ma else None,
                "share_after_ge_min_defined": (sum(m >= T3_M_MIN for m in defined) / len(defined)) if defined else None,
                "n": len(defined), "n_undefined": len(ma) - len(defined), "min_nats": T3_M_MIN}
    return out


def sq_metrics(w: dict, before: dict, after: dict) -> dict:
    """Per-row reads (absolute lp and logit before / after, dlogp, dlogit; M at sib_q rows), the summary, per-item
    summaries and the legacy aew mini_metrics on the same lp (a check: transfer_sib must agree)."""
    rows = []
    for r in read_rows(w):
        n, x = r["prefix"], r["x"]
        o = dict(r)
        o["lp_before"], o["lp_after"] = before["lp"][n][x], after["lp"][n][x]
        o["dlogp"] = o["lp_after"] - o["lp_before"]
        o["logit_before"], o["logit_after"] = before["lg"][n][x], after["lg"][n][x]
        o["dlogit"] = o["logit_after"] - o["logit_before"]
        if r["kind"] == "sib_q":
            mb, ma = margin(before["lp"], n, x, r["y"]), margin(after["lp"], n, x, r["y"])
            o.update({"M_before": mb, "M_after": ma, "dM": ma - mb if mb is not None and ma is not None else None})
        rows.append(o)
    out = summarise_rows(rows)
    out["items"] = {x: {**{k: v for k, v in summarise_rows([r for r in rows if r["x"] == x]).items()
                           if k in ("own_told", "own_q", "transfer_sib_q", "transfer_sib_told", "S_Q", "S_Q_logit", "M")},
                        "siblings": A.siblings(w, x)} for x in w["day2"]}
    leg = A.mini_metrics(w, before["lp"], after["lp"])
    out["legacy"] = {k: leg[k] for k in ("own_told", "own_q", "transfer", "transfer_sib", "transfer_id")}
    out["rows"] = rows
    return out


def light(m: dict) -> dict:
    """A summary without the per-row list (grid arms, trajectory points)."""
    return {k: v for k, v in m.items() if k != "rows"}


# ================================================================ rules (pure; fixed before data)
def _ratio(a, b):
    return a / b if a is not None and b not in (None, 0) else None


def arms_rules(per_seed: dict, void: dict | None = None, min_seeds: int = 2) -> dict:
    """per_seed {seed: {arm: {"own_q", "S_Q", ...}}} (arms U-SGD, ENT-SGD, CENTRE-SGD, CENTRE-ENT-SGD); void {arm:
    [reasons]}. -> ADAM-ARTIFACT / KEY-WALL / MIXED / UNDEFINED / INCOMPLETE / VOID, with the per-seed ratios."""
    rules = {"R1": f"ADAM-ARTIFACT if S_Q(ENT-SGD) or S_Q(CENTRE-SGD) <= {R1_SQ_MAX} x S_Q(U-SGD) on both seeds, with "
                   f"that arm's OWN-Q >= {R1_OWNQ_MIN} x U-SGD's (read per arm: the SAME arm must pass on both seeds; "
                   "ENT on one seed and CENTRE on the other does not count)",
             "R2": f"KEY-WALL if {', '.join(SGD_ARMS)} all have S_Q >= {R2_SQ_MIN} x S_Q(U-SGD) on both seeds",
             "else": "MIXED", "UNDEFINED": "U-SGD's OWN-Q or S_Q <= 0 (or not defined) on a seed",
             "VOID": f"{', '.join(VERDICT_ARMS)} failed engagement", "INCOMPLETE": f"an arm not read, or < {min_seeds} seeds",
             "report_only": f"{', '.join(REPORT_ARMS)} (never judged)"}
    bad = {k: v for k, v in (void or {}).items() if v and k in VERDICT_ARMS}
    if bad:
        return {"verdict": "VOID", "rules": rules, "void_arms": bad,
                "why": f"arm(s) {sorted(bad)} failed engagement: the instrument, not the credit change, is in question"}
    if not per_seed or any(per_seed[s].get(a) is None for s in per_seed for a in VERDICT_ARMS):
        return {"verdict": "INCOMPLETE", "rules": rules, "why": "a verdict arm was not read"}
    ratios, undefined = {}, []
    for s, arms in per_seed.items():
        u = arms["U-SGD"]
        if not (u.get("own_q") is not None and u["own_q"] > 0 and u.get("S_Q") is not None and u["S_Q"] > 0):
            undefined.append(str(s))
        ratios[str(s)] = {a: {"S_Q": arms[a].get("S_Q"), "S_Q_vs_U_SGD": _ratio(arms[a].get("S_Q"), u.get("S_Q")),
                              "own_q_vs_U_SGD": _ratio(arms[a].get("own_q"), u.get("own_q")),
                              "S_Q_logit_vs_U_SGD": _ratio(arms[a].get("S_Q_logit"), u.get("S_Q_logit"))}
                          for a in SGD_ARMS + tuple(a for a in arms if a in REPORT_ARMS)}
    base = {"rules": rules, "ratios": ratios, "n_seeds": len(per_seed)}
    if undefined:
        return {"verdict": "UNDEFINED", **base, "undefined_seeds": undefined,
                "why": "U-SGD's OWN-Q or S_Q <= 0: no ratio is defined"}
    r1 = {}
    for a in R1_ARMS:
        ok = []
        for s in ratios:
            q, o = ratios[s][a]["S_Q_vs_U_SGD"], ratios[s][a]["own_q_vs_U_SGD"]
            ok.append(q is not None and o is not None and q <= R1_SQ_MAX and o >= R1_OWNQ_MIN)
        r1[a] = all(ok)
    r2 = {a: all(ratios[s][a]["S_Q_vs_U_SGD"] is not None and ratios[s][a]["S_Q_vs_U_SGD"] >= R2_SQ_MIN
                 for s in ratios) for a in SGD_ARMS}
    reversal = sorted(f"s{s} {a}" for s in ratios for a in SGD_ARMS
                      if ratios[s][a]["S_Q_vs_U_SGD"] is not None and ratios[s][a]["S_Q_vs_U_SGD"] < -R1_SQ_MAX)
    if any(r1.values()):
        v = "ADAM-ARTIFACT"
    elif all(r2.values()):
        v = "KEY-WALL"
    else:
        v = "MIXED"
    # report-only: an SGD arm that barely learned its own answer (OWN-Q < R1_OWNQ_MIN x U-SGD's) can still read
    # S_Q >= 0.75 x and count toward R2 (no OWN-Q floor there, as specified); flagged, the verdict logic unchanged
    low_own_q = sorted(f"s{s} {a}" for s in ratios for a in SGD_ARMS
                       if ratios[s][a]["own_q_vs_U_SGD"] is not None and ratios[s][a]["own_q_vs_U_SGD"] < R1_OWNQ_MIN)
    out = {**base, "R1": r1, "R2": r2, "R1_holds": any(r1.values()), "R2_holds": all(r2.values()),
           "R1_arms": [a for a, x in r1.items() if x], "reversal": reversal, "low_own_q": low_own_q, "next": NEXT[v]}
    if len(per_seed) < min_seeds:
        return {"verdict": "INCOMPLETE", "provisional": v, **out,
                "why": f"{len(per_seed)} seed(s) < {min_seeds}: the rules need both seeds"}
    return {"verdict": v, **out}


def traj_rules(per_seed: dict, min_seeds: int = 2) -> dict:
    """per_seed {seed: {arm: summary at the last trajectory step}} (arms U, U-LOWLR; U-SGD report only). -> the T1 / T2
    / T3 flags (True / False / None = undefined), each with its next step. Report-only."""
    rules = {"T1": f"EARLY-PHASE if U's S_Q at the last step <= {T1_SQ_MAX} on both seeds",
             "T2": f"PERSISTENT if U's S_Q >= {T2_SQ_MIN} at the last step and U-LOWLR's too, on both seeds",
             "T3": f"MARGIN-OK if >= {T3_SHARE_MIN:.0%} of U's sib_q rows have M >= +{T3_M_MIN} nats at the last step "
                   "(so the median M >= +3) on both seeds"}

    def sq(s, a):
        return (per_seed[s].get(a) or {}).get("S_Q")

    seeds = list(per_seed)
    if not seeds or any(per_seed[s].get("U") is None for s in seeds):
        return {"rules": rules, "T1": None, "T2": None, "T3": None, "why": "U not read"}
    t1 = None if any(sq(s, "U") is None for s in seeds) else all(sq(s, "U") <= T1_SQ_MAX for s in seeds)
    t2 = None
    if all(sq(s, "U") is not None and sq(s, "U-LOWLR") is not None for s in seeds):
        t2 = all(sq(s, "U") >= T2_SQ_MIN and sq(s, "U-LOWLR") >= T2_SQ_MIN for s in seeds)
    elif any(sq(s, "U") is not None and sq(s, "U") < T2_SQ_MIN for s in seeds):
        t2 = False
    sh = {s: (per_seed[s]["U"].get("M") or {}).get("share_after_ge_min") for s in seeds}
    und = {s: (per_seed[s]["U"].get("M") or {}).get("n_undefined") for s in seeds}
    med = {s: (per_seed[s]["U"].get("M") or {}).get("median_after") for s in seeds}
    t3 = None if any(v is None for v in sh.values()) else all(sh[s] >= T3_SHARE_MIN for s in seeds)
    out = {"rules": rules, "T1": t1, "T2": t2, "T3": t3, "n_seeds": len(seeds),
           "S_Q": {str(s): {a: sq(s, a) for a in TRAJ_ARMS} for s in seeds},
           "S_Q_logit": {str(s): {a: (per_seed[s].get(a) or {}).get("S_Q_logit") for a in TRAJ_ARMS} for s in seeds},
           "M_share_U": {str(s): sh[s] for s in seeds}, "M_median_U": {str(s): med[s] for s in seeds},
           "M_n_undefined_U": {str(s): und[s] for s in seeds},
           "next": [NEXT[k] for k, f in (("T1", t1), ("T2", t2), ("T3", t3)) if f]}
    if len(seeds) < min_seeds:
        out["why"] = f"{len(seeds)} seed(s) < {min_seeds}: the flags need both seeds (provisional)"
        out["provisional"] = True
    return out


# ================================================================ centred credit (mask-mode CreditHook subclass)
class CentreHook(A.CreditHook):
    """aew CreditHook in "mask" mode whose credit input is centred first: on a path with a mean mu, the A credit is
    (x - mu) * m and the B credit ((x - mu) A) * m (m the 0/1 row mask; m = 1 everywhere for an unmasked arm); a path
    with no mu keeps the mask-mode credit. The forward and dL/dx are the plain path's (straight through). mu {layer:
    {"k": (C,) or None, "v": (hidden,) or None}} on the plastic's device."""

    def __init__(self, plastic, specs: dict, mu: dict):
        super().__init__(plastic, "mask", specs, {})
        self.mu = mu
        self.rec.update({"centred_rows": {"k": 0, "v": 0}, "centred_kept_norm_sum": {"k": 0.0, "v": 0.0},
                         "centred_shift_sum": {"k": 0.0, "v": 0.0}})

    def credits(self, key, i, path, x, A_):
        mu = (self.mu.get(i) or {}).get(path)
        if mu is not None:
            mu = mu.to(x.device, x.dtype)
            xc = x - mu
            xn = x.norm(dim=-1).clamp_min(1e-30)
            self.rec["centred_rows"][path] += int(x.shape[0])
            self.rec["centred_kept_norm_sum"][path] += float((xc.norm(dim=-1) / xn).sum())
            self.rec["centred_shift_sum"][path] += float((mu.norm() / xn).sum())
            x = xc
        return super().credits(key, i, path, x, A_)


def centre_mu(lv_mu: dict, paths, dev) -> dict:
    """The hook's mu for the paths centred (others None), on dev."""
    return {int(l): {p: (d[p].to(dev) if p in paths else None) for p in ("k", "v")} for l, d in lv_mu.items()}


# ================================================================ the lived stream (adapters off, birth state)
def lived_rows(path: str, seed: int) -> list:
    """[(heard, said)] of the seed's lived days 1 and 2 from an update_oracle_night results JSON (seeds[s].lived)."""
    with open(path) as fh:
        d = json.load(fh)
    sd = (d.get("seeds") or {}).get(str(seed)) or {}
    rows = [(r["you"], r["brain"]) for day in sd.get("lived", []) if day.get("day") in (1, 2) for r in day["rows"]]
    if not rows:
        raise ValueError(f"{path}: no lived day-1/2 rows for seed {seed}")
    return rows


def lived_texts(rows: list, asst: str = "Assistant:") -> list:
    return [f"User: {you}\n\n{asst} {said.strip()}\n\n" for you, said in rows]


def lived_mean(plastic, base, pipe, texts) -> dict:
    """Adapters OFF, birth state, every token row of every text: per adapter layer the mean k_in (the A_k input) and the
    mean adapter-free h = relu(k_in K)^2 (the A_v input with no slept term). fp64 sums; no grad, no RNG; the plastic's
    enabled flag and _cmix are put back."""
    layers = sorted(int(k) for k in plastic.A_k)
    if not layers:
        raise ValueError("no adapter layer")
    acc = {l: {"k": None, "v": None} for l in layers}
    n = {"rows": 0}

    def tap(self, i, x, x_prev):
        out = PlasticCortex._cmix(self, i, x, x_prev)
        if str(i) in self.A_k:
            f = f"blocks.{i}.ffn."
            xx = torch.cat((x_prev.unsqueeze(0), x[:-1, :])) - x
            k_in = x + xx * self.z[f + "x_k"]
            h = torch.relu(k_in @ self.z[f + "key.weight"]) ** 2
            for p, v in (("k", k_in), ("v", h)):
                s = v.double().sum(0)
                acc[i][p] = s if acc[i][p] is None else acc[i][p] + s
            if i == layers[0]:
                n["rows"] += int(x.shape[0])
        return out
    dt = plastic.z["emb.weight"].dtype
    was = plastic.enabled
    plastic._cmix = types.MethodType(tap, plastic)
    try:
        plastic.enabled = False
        with torch.no_grad():
            for t in texts:
                ids = pipe.encode(t)
                plastic(list(ids), [s.to(dt).clone() for s in base])
    finally:
        plastic.enabled = was
        del plastic._cmix
    if not n["rows"]:
        raise ValueError("no lived token row read")
    mu = {l: {p: (acc[l][p] / n["rows"]).float() for p in ("k", "v")} for l in layers}
    return {"mu": mu, "n_rows": n["rows"], "n_texts": len(texts), "layers": layers,
            "mu_norm": {l: {p: float(mu[l][p].norm()) for p in ("k", "v")} for l in layers}}


def lived_of_home(cortex, seed, root, work, rows, bkw: dict | None = None) -> dict:
    """lived_mean on a disk copy of pre_night2 (its birth state and pipe) + the provenance check: every non-permanent
    heard episode of the home is a lived 'you' line."""
    pre = os.path.join(root, A.PRE_FMT.format(seed=seed))
    with A.brain_copy(pre, os.path.join(work, f"lived_s{seed}"), cortex,
                      {"sleep_seed": seed, "replay_priority": "loss", **(bkw or {})}, A._evening2()) as b:
        texts = lived_texts(rows, b._asst)
        lv = lived_mean(b._plastic(), [s.float() for s in b.base], b.raw_cortex.pipe, texts)
        heard = [e.text.removeprefix("User: ").strip() for e in b.hippocampus.episodes if not e.permanent]
    you = {r[0].strip() for r in rows}
    miss = [h for h in heard if h not in you]
    lv.update({"heard_episodes": len(heard), "missing_from_lived": miss, "matches_home": not miss and bool(heard)})
    return lv


# ================================================================ Brain glue (disk copies only)
def plain_sgd_night(cortex, seed, root, work, steps, lr, bkw: dict | None = None) -> dict:
    """Brain.sleep under sgd_swap(lr) with no credit hook at all (the U-SGD == plain SGD night engagement read)."""
    pre = os.path.join(root, A.PRE_FMT.format(seed=seed))
    swap = {}
    with A.brain_copy(pre, os.path.join(work, f"mini_s{seed}_PLAIN_SGD"), cortex,
                      {"sleep_seed": seed, "replay_priority": "loss", **(bkw or {})}, A._evening2()) as b:
        plastic = b._plastic()
        s0 = A.adapter_snapshot(plastic)

        def wrap(fn):
            def night(*a, **kw):
                with A.sgd_swap(lr, swap):
                    return fn(*a, **kw)
            return night
        b.sleep_wrap = wrap
        try:
            losses = b.sleep(steps=steps)
        finally:
            b.sleep_wrap = None
        s1 = A.adapter_snapshot(plastic)
    if swap.get("calls") != 1:
        raise RuntimeError(f"sgd_swap did not engage exactly once ({swap})")
    return {"arm": "PLAIN-SGD", "sgd_lr": lr, "steps_run": len(losses), "losses": losses, "_snaps": (s0, s1)}


def _setup(cortex, seed, root, work, bkw):
    w = A.build_world(seed)
    bank = E.seed_bank(cortex, seed, root, work, bkw)
    mk = E.build_masks(bank["pipe"], w, bank["texts"], W.catalog_df(w), seed)
    return {"w": w, "bank": bank, "mk": mk, "layers": bank["layers"]}


def _night(cortex, seed, root, work, cx, arm, mode, mask="ONES", sgd_lr=None, make_hook=None, trace_at=None, log=print,
           bkw=None):
    specs = E.mask_specs(cx["mk"], mask, cx["layers"])
    return A.mini_night(cortex, seed, root, work, cx["w"], E._arm_bank(cx["bank"], specs), arm, mode, sgd_lr=sgd_lr,
                        log=log, bkw=bkw, read=sq_read, metrics=sq_metrics, make_hook=make_hook, trace_at=trace_at)


def _cos(a, b):
    return float(a @ b / (a.norm() * b.norm())) if a.norm() > 0 and b.norm() > 0 else None


def _read_diff(a: dict, b: dict) -> float | None:
    """max |a - b| over two reads' finite lp and lg values (0.0 = bit for bit)."""
    v = [abs(a[f][n][k] - b[f][n][k]) for f in ("lp", "lg") for n in a[f] for k in a[f][n]
         if math.isfinite(a[f][n][k]) and math.isfinite(b[f][n][k])]
    return max(v) if v else None


def centre_void(rec: dict, paths, exp_rows: int) -> list:
    """CENTRE arms: every row of every drawn episode centred on each centred path, and the centring moved the credit
    (mean |mu| / |x| over those rows > 1e-6; the kept norm share |x - mu| / |x| is reported, it may exceed 1)."""
    why = []
    cr = rec["engaged"].get("centred_rows") or {}
    sh = rec["engaged"].get("centred_shift_sum") or {}
    for p in paths:
        if cr.get(p) != exp_rows:
            why.append(f"{p} path: centred rows {cr.get(p)} != the drawn episodes' rows {exp_rows}")
        elif not cr.get(p) or not sh.get(p, 0.0) / cr[p] > 1e-6:
            why.append(f"{p} path: centring moved nothing (mean |mu| / |x| {sh.get(p, 0.0) / max(cr.get(p) or 0, 1)})")
    return why


def run_arms(cortex, seeds, root, work, steps=STEPS_DEFAULT, sgd_grid=A.SGD_GRID, lived_path=LIVED_DEFAULT,
             log=print, bkw=None) -> dict:
    t0 = time.time()
    res = {"stage": "arms", "seeds": {}, "constants": {
        "steps": steps, "SGD_GRID": list(sgd_grid), "R1_SQ_MAX": R1_SQ_MAX, "R1_OWNQ_MIN": R1_OWNQ_MIN,
        "R2_SQ_MIN": R2_SQ_MIN, "T3_M_MIN": T3_M_MIN, "replay_priority": "loss", "lived_source": lived_path,
        "pick": "aew pick_sgd_lr: U-SGD's pooled own told-prefix gain nearest Adam U's"}}
    cxs, recs = {}, {}
    for s in seeds:
        cx = cxs[s] = _setup(cortex, s, root, work, bkw)
        cx["lived"] = lived_of_home(cortex, s, root, work, lived_rows(lived_path, s), bkw)
        log(f"[sq s{s}] lived stream: {cx['lived']['n_texts']} texts, {cx['lived']['n_rows']} rows, matches home "
            f"{cx['lived']['matches_home']}")
        r = recs[s] = {}
        with E.mini_steps(steps):
            r["U"] = _night(cortex, s, root, work, cx, "U", "off", log=log, bkw=bkw)
            for lr in sgd_grid:
                r[f"U-SGD@{lr}"] = _night(cortex, s, root, work, cx, f"U-SGD@{lr}", "off", sgd_lr=lr, log=log, bkw=bkw)
    own_u = statistics.fmean(recs[s]["U"]["metrics"]["own_told"] for s in seeds)
    grid = {lr: statistics.fmean(recs[s][f"U-SGD@{lr}"]["metrics"]["own_told"] for s in seeds) for lr in sgd_grid}
    pick = A.pick_sgd_lr(own_u, grid)
    pick["own_told_adam_U"] = own_u
    res["sgd_pick"] = pick
    lr = pick.get("lr")
    if lr is None:
        log(f"[sq] no SGD lr picked: {pick.get('why')}")
    else:
        for s in seeds:
            cx, r = cxs[s], recs[s]
            r["U-SGD"] = r[f"U-SGD@{lr}"]
            r["PLAIN-SGD"] = plain_sgd_night(cortex, s, root, work, steps, lr, bkw)
            with E.mini_steps(steps):
                r["ENT-SGD"] = _night(cortex, s, root, work, cx, "ENT-SGD", "mask", "ENT", sgd_lr=lr, log=log, bkw=bkw)
                for arm, (mask, paths) in CENTRE_ARMS.items():
                    specs = E.mask_specs(cx["mk"], mask, cx["layers"])
                    mu = cx["lived"]["mu"]
                    mh = (lambda specs, paths: lambda pl, dev: CentreHook(pl, specs, centre_mu(mu, paths, dev)))(
                        specs, paths)
                    r[arm] = _night(cortex, s, root, work, cx, arm, "mask", mask, sgd_lr=lr, make_hook=mh, log=log,
                                    bkw=bkw)
    per_seed, voids = {}, {}
    for s in seeds:
        sm = summarise_arms_seed(cxs[s], recs[s], steps, lr)
        res["seeds"][str(s)] = sm
        per_seed[str(s)] = {a: light(m) for a, m in sm["metrics"].items()}
        for arm, why in sm["void"].items():
            voids.setdefault(arm, []).extend(f"s{s}: {x}" for x in why)
        log(f"[sq arms s{s}] " + "; ".join(f"{a} S_Q {_fmt(m.get('S_Q'))} own_q {_fmt(m.get('own_q'))}"
                                           for a, m in sm["metrics"].items()))
    res["void_arms"] = voids
    res["pooled"] = pool(per_seed)
    v = arms_rules({s: {a: m for a, m in d.items() if a in VERDICT_ARMS + REPORT_ARMS} for s, d in per_seed.items()},
                   voids)
    if pick.get("lr") is not None and not pick.get("matched", True):
        v["caveat"] = f"SGD lr unmatched to Adam U's own told gain: {pick.get('why')}"
    v["per_seed"] = {s: arms_rules({s: per_seed[s]}, {a: [x for x in why if x.startswith(f"s{s}:")]
                                                      for a, why in voids.items()}, min_seeds=1) for s in per_seed}
    res["rules"] = v
    res["seconds"] = round(time.time() - t0, 1)
    return res


def summarise_arms_seed(cx: dict, r: dict, steps: int, lr) -> dict:
    w, mk, layers = cx["w"], cx["mk"], cx["layers"]
    u = r["U"]
    u_draws = u["engaged"]["draws"]
    us = r.get("U-SGD")
    metrics, eng, void, grid = {}, {}, {}, {}
    for arm, a in r.items():
        if arm == "PLAIN-SGD":
            continue
        if arm.startswith("U-SGD@"):
            g = light(a["metrics"])
            grid[arm.split("@", 1)[1]] = {k: g.get(k) for k in ("own_told", "own_q", "transfer_sib_q", "S_Q",
                                                                "S_Q_logit")}
            grid[arm.split("@", 1)[1]]["void"] = E.arm_void(a, "off", steps, u_draws, None)
            continue                                   # the picked lr's night is also r["U-SGD"] (read below)
        mask = "ENT" if arm in ("ENT-SGD", "CENTRE-ENT-SGD") else "ONES"
        exp = E.expected_kept(mk, mask, a["engaged"]["draws"], len(layers)) if a["mode"] == "mask" else None
        why = E.arm_void(a, a["mode"], steps, None if arm == "U" else u_draws, exp)
        if arm in CENTRE_ARMS:
            rows = sum(mk["eps"][d]["T"] for d in a["engaged"]["draws"]) * len(layers)
            why += centre_void(a, CENTRE_ARMS[arm][1], rows)
            if not cx["lived"]["matches_home"]:
                why.append(f"the lived source does not cover the home's heard episodes "
                           f"({cx['lived']['missing_from_lived'][:3]})")
        if mask == "ENT":
            miss = E.day2_unlocated(w, mk)
            if miss:
                why.append(f"day-2 item(s) {miss} have no located entity row")
        m = dict(a["metrics"])
        m["cos_update_vs_U"] = _cos(u["_delta"], a["_delta"])
        m["update_norm_ratio_vs_U"] = float(a["_delta"].norm() / u["_delta"].norm()) if u["_delta"].norm() > 0 else None
        if us is not None:
            m["cos_update_vs_U_SGD"] = _cos(us["_delta"], a["_delta"])
            m["update_norm_ratio_vs_U_SGD"] = (float(a["_delta"].norm() / us["_delta"].norm())
                                               if us["_delta"].norm() > 0 else None)
        m["before_max_diff_vs_U"] = _read_diff(a["before"], u["before"])
        m["legacy_transfer_sib_diff"] = abs(m["legacy"]["transfer_sib"] - m["transfer_sib"]) \
            if m["legacy"]["transfer_sib"] is not None and m["transfer_sib"] is not None else None
        metrics[arm] = m
        e = a["engaged"]
        eng[arm] = {"mode": a["mode"], "sgd_lr": a["sgd_lr"], "steps_run": a["steps_run"], "n_draws": e["n_draws"],
                    "draws_equal_U": e["draws"] == u_draws, "centred_forwards": e["centred_forwards"],
                    "rows_kept": e["rows_projected"], "rows_masked": e.get("rows_masked"), "expected": exp,
                    "centred_rows": e.get("centred_rows"),
                    "centred_kept_norm_mean": ({p: e["centred_kept_norm_sum"][p] / e["centred_rows"][p]
                                                for p in ("k", "v") if e["centred_rows"][p]}
                                               if e.get("centred_rows") else None),
                    "centred_shift_mean": ({p: e["centred_shift_sum"][p] / e["centred_rows"][p]
                                            for p in ("k", "v") if e["centred_rows"][p]}
                                           if e.get("centred_rows") else None),
                    "sgd_swaps": e.get("sgd_swaps"), "void": why}
        if why:
            void[arm] = why
    exact = None
    if "PLAIN-SGD" in r and us is not None:
        pl = r["PLAIN-SGD"]
        d = E.snap_diff(pl["_snaps"][1], us["_snaps"][1])
        exact = {"U_SGD_vs_PLAIN_SGD_max_abs": d, "U_SGD_equals_PLAIN_SGD": d == 0.0,
                 "first_last_loss_equal": ([pl["losses"][0], pl["losses"][-1]] == us["loss_first_last"]
                                           if pl["losses"] else None), "PLAIN_SGD_steps_run": pl["steps_run"]}
        if d != 0.0:
            void.setdefault("U-SGD", []).append(f"U-SGD differs from the plain SGD night by {d:.3g}")
            eng["U-SGD"]["void"] = void["U-SGD"]
    lv = cx["lived"]
    return {"metrics": metrics, "grid": grid, "engaged": eng, "void": void, "bit_exact": exact,
            "lived": {k: lv[k] for k in ("n_rows", "n_texts", "layers", "mu_norm", "heard_episodes",
                                         "missing_from_lived", "matches_home")},
            "day2": w["day2"], "siblings": {x: A.siblings(w, x) for x in w["day2"]}, "layers": layers,
            "told_episodes": sum(ep["told"] for ep in mk["eps"]), "unique_episodes": len(mk["eps"]),
            "unlocated_day2": E.day2_unlocated(w, mk),
            "losses": {k: v.get("loss_first_last") for k, v in r.items() if k != "PLAIN-SGD"}}


POOL_KEYS = ("own_told", "own_q", "transfer_sib", "transfer_sib_told", "transfer_sib_q", "transfer_id", "transfer",
             "own_q_logit", "transfer_sib_q_logit", "transfer_sib_told_logit")


def pool(per_seed: dict) -> dict:
    """Mean of the seed means per arm (arms read on every seed); S_Q pooled = pooled SIB-Q / pooled OWN-Q."""
    arms = set.intersection(*(set(d) for d in per_seed.values())) if per_seed else set()
    out = {}
    for a in sorted(arms):
        rows = [per_seed[s][a] for s in per_seed]
        m = {k: (statistics.fmean(r[k] for r in rows) if all(r.get(k) is not None for r in rows) else None)
             for k in POOL_KEYS}
        m["S_Q"] = s_q(m["transfer_sib_q"], m["own_q"])
        m["S_Q_logit"] = s_q(m["transfer_sib_q_logit"], m["own_q_logit"])
        m["M_median_after"] = _mean((r.get("M") or {}).get("median_after") for r in rows)
        out[a] = m
    return out


# ================================================================ trajectory
def traj_points(steps: int, points) -> list:
    """The trace steps strictly inside the night (sleep() adds the last step itself)."""
    return sorted({int(p) for p in points if 0 < int(p) < steps})


def run_traj(cortex, seeds, root, work, steps=TRAJ_STEPS_DEFAULT, points=TRAJ_POINTS, sgd_lr=None, low_lr=LOW_LR,
             log=print, bkw=None, arms_res: dict | None = None) -> dict:
    t0 = time.time()
    at = traj_points(steps, points)
    res = {"stage": "traj", "seeds": {}, "constants": {"traj_steps": steps, "points": at + [steps], "sgd_lr": sgd_lr,
                                                       "low_lr": low_lr, "replay_priority": "loss"}}
    if sgd_lr is None:
        res["note"] = "no SGD lr (no arms-stage pick, no --sgd-lr): U-SGD not run"
    finals = {}
    for s in seeds:
        cx = _setup(cortex, s, root, work, bkw)
        r = {}
        with E.mini_steps(steps):
            r["U"] = _night(cortex, s, root, work, cx, "U-TRAJ", "off", trace_at=at, log=log, bkw=bkw)
            if sgd_lr is not None:
                r["U-SGD"] = _night(cortex, s, root, work, cx, "U-SGD-TRAJ", "off", sgd_lr=sgd_lr, trace_at=at, log=log,
                                    bkw=bkw)
            r["U-LOWLR"] = _night(cortex, s, root, work, cx, "U-LOWLR-TRAJ", "off", trace_at=at, log=log,
                                  bkw={**(bkw or {}), "sleep_lr": low_lr})
        u_draws = r["U"]["engaged"]["draws"]
        sd = {"arms": {}, "void": {}}
        for arm, a in r.items():
            why = E.arm_void(a, "off", steps, None if arm == "U" else u_draws, None)
            pts = a.get("trace") or []
            got = [p["step"] for p in pts]
            if got != at + [steps]:
                why.append(f"trace steps {got} != {at + [steps]}")
            last = pts[-1]["read"] if pts else None
            d_last = _read_diff(last, a["after"]) if last is not None else None
            if d_last != 0.0:
                why.append(f"the last trace read differs from the after read by {d_last}")
            series = []
            for p in pts:
                m = sq_metrics(cx["w"], a["before"], p["read"])
                series.append({"step": p["step"], **(m if p["step"] == steps else light(m))})
            sd["arms"][arm] = {"series": series, "steps_run": a["steps_run"], "n_draws": a["engaged"]["n_draws"],
                               "draws_equal_U": a["engaged"]["draws"] == u_draws, "sgd_lr": a["sgd_lr"],
                               "update_norm": a["update_norm"], "loss_first_last": a["loss_first_last"],
                               "upd_norm_at_points": {p: a["trace_upd"][p - 1] for p in at + [steps]
                                                      if 0 < p <= len(a["trace_upd"])},
                               "last_read_vs_after_max_abs": d_last, "void": why}
            if why:
                sd["void"][arm] = why
        sd["cos_update_U_SGD_vs_U"] = _cos(r["U"]["_delta"], r["U-SGD"]["_delta"]) if "U-SGD" in r else None
        if arms_res is not None:   # the same 30-step Adam night read twice (arms stage, trajectory): report the diff
            ua = (((arms_res.get("seeds") or {}).get(str(s)) or {}).get("metrics") or {}).get("U")
            st = (arms_res.get("constants") or {}).get("steps")
            pt = next((p for p in sd["arms"]["U"]["series"] if p["step"] == st), None)
            if ua is not None and pt is not None:
                sd["U_vs_arms_stage_at_step"] = {"step": st, **{k: (abs(pt[k] - ua[k]) if pt.get(k) is not None and
                                                                    ua.get(k) is not None else None)
                                                                for k in ("own_q", "transfer_sib_q", "own_told")}}
        res["seeds"][str(s)] = sd
        finals[str(s)] = {arm: light(v["series"][-1]) for arm, v in sd["arms"].items() if v["series"]}
        log(f"[sq traj s{s}] " + "; ".join(f"{arm} " + " ".join(f"{p['step']}:{_fmt(p.get('S_Q'))}"
                                                                for p in v["series"])
                                           for arm, v in sd["arms"].items()))
    res["void_arms"] = {f"s{s}:{arm}": why for s, sd in res["seeds"].items() for arm, why in sd["void"].items()}
    res["rules"] = traj_rules(finals)
    res["rules"]["at_step"] = steps
    res["seconds"] = round(time.time() - t0, 1)
    return res


# ================================================================ outputs
def _fmt(x):
    return f"{x:.4g}" if isinstance(x, float) else str(x)


def render_md(res: dict) -> str:
    L = [f"# SQ Step 0: shared instrument fix + Adam-vs-key read, {res.get('date')}",
         f"\n_report-only; cortex {res.get('model')}; device {res.get('device')}; seeds {res.get('seeds_run')}; data root "
         f"{res.get('data_root')}; record {res.get('record')}_\n"]
    ar = res.get("arms")
    if ar:
        v = ar.get("rules", {})
        pick = ar.get("sgd_pick", {})
        L += [f"## Arms ({ar['constants']['steps']} steps; commit {ar.get('code_commit')}; {ar.get('seconds')} s)\n",
              f"**Rules: {v.get('verdict')}**" + (f" (provisional {v['provisional']})" if v.get("provisional") else "")
              + (f": {v.get('why')}" if v.get("why") else ""),
              f"\nNext: {v.get('next')}" if v.get("next") else "",
              "\nPer seed: " + ", ".join(f"s{s} {x.get('verdict')}"
                                         + (f" ({x.get('provisional')})" if x.get("provisional") else "")
                                         for s, x in (v.get("per_seed") or {}).items()),
              f"\nR1 per arm {json.dumps(v.get('R1'))}; R2 per arm {json.dumps(v.get('R2'))}; reversal "
              f"{v.get('reversal')}; SGD arms with OWN-Q < {R1_OWNQ_MIN} x U-SGD's (they still count toward R2) "
              f"{v.get('low_own_q')}" + (f"; caveat: {v['caveat']}" if v.get("caveat") else ""),
              "\n### Rules (fixed before data)\n"]
        L += [f"- {k}: {t}" for k, t in v.get("rules", {}).items()]
        L += [f"\nSGD lr pick: {_fmt(pick.get('lr'))} (|log ratio| {_fmt(pick.get('log_mismatch'))}, matched "
              f"{pick.get('matched')}, grid edge {pick.get('edge')}); Adam U own told {_fmt(pick.get('own_told_adam_U'))}; "
              f"grid (pooled U-SGD own told gain): {json.dumps({str(k): _fmt(x) for k, x in (pick.get('grid') or {}).items()})}",
              "\n### Gains (nats; dlog p means, dlogit beside) and S_Q\n",
              "| seed | arm | OWN-T | OWN-Q | SIB-T | SIB-Q | ID | S_Q | S_Q logit | OWN-Q dlogit | SIB-Q dlogit | "
              "lp OWN-Q before / after | lp SIB-Q before / after | M median before / after | M >= 3 share | "
              "S_Q / U-SGD | OWN-Q / U-SGD | cos(dW, dW_U-SGD) | norm / U-SGD |", "|---" * 19 + "|"]
        rows = [(s, sd["metrics"]) for s, sd in ar["seeds"].items()] + [("pooled", ar.get("pooled") or {})]
        for s, ms in rows:
            us = ms.get("U-SGD") or {}
            for arm, m in ms.items():
                ab = m.get("abs") or {}
                Mm = m.get("M") or {}
                L.append(f"| {s} | {arm} | {_fmt(m.get('own_told'))} | {_fmt(m.get('own_q'))} | "
                         f"{_fmt(m.get('transfer_sib_told'))} | {_fmt(m.get('transfer_sib_q'))} | "
                         f"{_fmt(m.get('transfer_id'))} | {_fmt(m.get('S_Q'))} | {_fmt(m.get('S_Q_logit'))} | "
                         f"{_fmt(m.get('own_q_logit'))} | {_fmt(m.get('transfer_sib_q_logit'))} | "
                         f"{_fmt((ab.get('own_q') or {}).get('lp_before'))} / {_fmt((ab.get('own_q') or {}).get('lp_after'))} | "
                         f"{_fmt((ab.get('sib_q') or {}).get('lp_before'))} / {_fmt((ab.get('sib_q') or {}).get('lp_after'))} | "
                         f"{_fmt(Mm.get('median_before'))} / {_fmt(Mm.get('median_after', m.get('M_median_after')))} | "
                         f"{_fmt(Mm.get('share_after_ge_min'))} | {_fmt(_ratio(m.get('S_Q'), us.get('S_Q')))} | "
                         f"{_fmt(_ratio(m.get('own_q'), us.get('own_q')))} | {_fmt(m.get('cos_update_vs_U_SGD'))} | "
                         f"{_fmt(m.get('update_norm_ratio_vs_U_SGD'))} |")
        L.append(f"\nVOID arms (engagement): {json.dumps(ar.get('void_arms') or {})}")
        L.append("\n### Engagement\n")
        for s, sd in ar["seeds"].items():
            L.append(f"s{s}: bit-exact {json.dumps(sd['bit_exact'])}; lived stream {sd['lived']['n_texts']} texts, "
                     f"{sd['lived']['n_rows']} rows, covers the home {sd['lived']['matches_home']}; told episodes "
                     f"{sd['told_episodes']} of {sd['unique_episodes']}; unlocated day-2 {sd['unlocated_day2']}\n")
            L += ["| arm | mode | lr | steps | draws | = U | masked fwds | kept k/v | masked k/v | expected kept/masked | "
                  "centred rows k/v | kept norm share | mu/x | before diff vs U | legacy SIB diff |", "|---" * 15 + "|"]
            for arm, e in sd["engaged"].items():
                rk, rm, cr = e.get("rows_kept") or {}, e.get("rows_masked") or {}, e.get("centred_rows") or {}
                ex = e.get("expected") or {}
                m = sd["metrics"].get(arm, {})
                L.append(f"| {arm} | {e['mode']} | {_fmt(e['sgd_lr'])} | {e['steps_run']} | {e['n_draws']} | "
                         f"{e['draws_equal_U']} | {e['centred_forwards']} | {rk.get('k')}/{rk.get('v')} | "
                         f"{rm.get('k')}/{rm.get('v')} | {ex.get('kept')}/{ex.get('masked')} | {cr.get('k')}/{cr.get('v')} | "
                         f"{json.dumps({p: round(x, 4) for p, x in (e.get('centred_kept_norm_mean') or {}).items()})} | "
                         f"{json.dumps({p: round(x, 4) for p, x in (e.get('centred_shift_mean') or {}).items()})} | "
                         f"{_fmt(m.get('before_max_diff_vs_U'))} | {_fmt(m.get('legacy_transfer_sib_diff'))} |")
            L += ["\nGrid (per seed): | lr | OWN-T | OWN-Q | SIB-Q | S_Q |", "|---" * 5 + "|"]
            L += [f"| {lr} | {_fmt(g['own_told'])} | {_fmt(g['own_q'])} | {_fmt(g['transfer_sib_q'])} | {_fmt(g['S_Q'])} |"
                  for lr, g in sd["grid"].items()]
            L.append(f"\nmu norms per layer (k / v): " + ", ".join(f"{l}: {_fmt(d['k'])}/{_fmt(d['v'])}"
                                                                   for l, d in sd["lived"]["mu_norm"].items()) + "\n")
    tr = res.get("traj")
    if tr:
        v = tr.get("rules", {})
        L += [f"\n## Trajectory ({tr['constants']['traj_steps']} steps; reads at {tr['constants']['points']}; SGD lr "
              f"{_fmt(tr['constants']['sgd_lr'])}; low lr {_fmt(tr['constants']['low_lr'])}; commit {tr.get('code_commit')}; "
              f"{tr.get('seconds')} s)\n",
              f"**T1 EARLY-PHASE {v.get('T1')}, T2 PERSISTENT {v.get('T2')}, T3 MARGIN-OK {v.get('T3')}** (at step "
              f"{v.get('at_step')}; M share over all sib_q rows, undefined M counted as failing: share "
              f"{json.dumps(v.get('M_share_U'))}, undefined rows {json.dumps(v.get('M_n_undefined_U'))})"
              + (f"; {v['why']}" if v.get("why") else ""),
              f"\nNext: {v.get('next')}", "\n### Rules (fixed before data)\n"]
        L += [f"- {k}: {t}" for k, t in v.get("rules", {}).items()]
        if tr.get("note"):
            L.append(f"\nNote: {tr['note']}")
        L += ["\n| seed | arm | step | OWN-T | OWN-Q | SIB-T | SIB-Q | ID | S_Q | S_Q logit | lp OWN-Q | lp SIB-Q | "
              "M median | M >= 3 share | upd norm |", "|---" * 15 + "|"]
        for s, sd in tr["seeds"].items():
            for arm, a in sd["arms"].items():
                for p in a["series"]:
                    ab, Mm = p.get("abs") or {}, p.get("M") or {}
                    L.append(f"| {s} | {arm} | {p['step']} | {_fmt(p.get('own_told'))} | {_fmt(p.get('own_q'))} | "
                             f"{_fmt(p.get('transfer_sib_told'))} | {_fmt(p.get('transfer_sib_q'))} | "
                             f"{_fmt(p.get('transfer_id'))} | {_fmt(p.get('S_Q'))} | {_fmt(p.get('S_Q_logit'))} | "
                             f"{_fmt((ab.get('own_q') or {}).get('lp_after'))} | "
                             f"{_fmt((ab.get('sib_q') or {}).get('lp_after'))} | {_fmt(Mm.get('median_after'))} | "
                             f"{_fmt(Mm.get('share_after_ge_min'))} | "
                             f"{_fmt((a.get('upd_norm_at_points') or {}).get(p['step']))} |")
        L.append(f"\nVOID (engagement): {json.dumps(tr.get('void_arms') or {})}")
        for s, sd in tr["seeds"].items():
            L.append(f"\ns{s}: cos(dW U-SGD, dW U) {_fmt(sd.get('cos_update_U_SGD_vs_U'))}; U vs the arms stage "
                     f"{json.dumps(sd.get('U_vs_arms_stage_at_step'))}; draws equal U "
                     f"{ {a: x['draws_equal_U'] for a, x in sd['arms'].items()} }")
    return "\n".join(L) + "\n"


def load_existing(out_dir: str) -> dict:
    p = os.path.join(out_dir, NAME + ".json")
    if os.path.exists(p):
        with open(p) as fh:
            return json.load(fh)
    return {}


def write_out(res: dict, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, NAME)
    with open(base + ".json", "w") as fh:
        json.dump(res, fh, indent=1, default=lambda o: o.tolist() if torch.is_tensor(o) else str(o))
    with open(base + ".md", "w") as fh:
        fh.write(render_md(res))
    return base


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="SQ Step 0: instrument fix + Adam-vs-key read (report-only)")
    ap.add_argument("--stage", choices=("arms", "traj", "all"), default="arms")
    ap.add_argument("--seeds", nargs="+", default=["42", "43"], help="e.g. --seeds 42 43 (or 42,43)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cuda-precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--data-root", default=None, help="brain_data root (default: the worktree's, else the main checkout's)")
    ap.add_argument("--out", default=OUT_DEFAULT, help="output directory (sq_s0.json / .md; stages merge)")
    ap.add_argument("--work", default=WORK_DEFAULT, help="disk scratch for home copies (not /tmp, never a saved home)")
    ap.add_argument("--steps", type=int, default=STEPS_DEFAULT, help="sleep() steps per arms-stage mini-night")
    ap.add_argument("--sgd-grid", default=",".join(str(x) for x in A.SGD_GRID))
    ap.add_argument("--lived-json", default=LIVED_DEFAULT, help="results JSON with seeds[s].lived (the homes' lives)")
    ap.add_argument("--traj-steps", type=int, default=TRAJ_STEPS_DEFAULT)
    ap.add_argument("--traj-points", default=",".join(str(x) for x in TRAJ_POINTS))
    ap.add_argument("--sgd-lr", type=float, default=None, help="traj: the U-SGD lr (default: the arms stage's pick)")
    ap.add_argument("--low-lr", type=float, default=LOW_LR, help="traj: the low-lr Adam arm's Brain sleep_lr")
    ap.add_argument("--brain-kw", default=None, help="JSON dict of extra Brain(...) args for every copy (tests / smoke)")
    a = ap.parse_args(argv)
    a.seeds = [int(x) for s in a.seeds for x in str(s).split(",") if x.strip()]
    a.sgd_grid = tuple(float(x) for x in a.sgd_grid.split(",") if x.strip())
    a.traj_points = tuple(int(x) for x in a.traj_points.split(",") if x.strip())
    a.brain_kw = json.loads(a.brain_kw) if a.brain_kw else None
    if a.steps < 1 or a.traj_steps < 1:
        ap.error("--steps and --traj-steps must be >= 1")
    return a


def _stage_header(res: dict, a, load_s) -> dict:
    h = A._header({}, a, None, load_s)
    res.update({k: h[k] for k in ("date", "code_commit", "host", "device", "model")})
    res["model_load_s"] = load_s
    return res


def main(argv=None, cortex=None, log=print):
    a = parse_args(argv)
    root = A.resolve_data_root(a.data_root)
    work = os.path.abspath(a.work)
    for s in a.seeds:
        A.check_disjoint(os.path.join(root, A.PRE_FMT.format(seed=s)), work)
    t0 = time.time()
    if cortex is None:
        from brain.cortex import Cortex, resolve_model
        cortex = Cortex(model_path=resolve_model(a.model), device=a.device, cuda_precision=a.cuda_precision)
    load_s = round(time.time() - t0, 1)
    res = load_existing(a.out)
    lived = a.lived_json if os.path.isabs(a.lived_json) else os.path.join(REPO, a.lived_json)
    out = {}
    try:
        if a.stage in ("arms", "all"):
            res["arms"] = _stage_header(run_arms(cortex, a.seeds, root, work, a.steps, a.sgd_grid, lived, log,
                                                 a.brain_kw), a, load_s)
            out["arms"] = res["arms"]["rules"]["verdict"]
        if a.stage in ("traj", "all"):
            lr = a.sgd_lr if a.sgd_lr is not None else ((res.get("arms") or {}).get("sgd_pick") or {}).get("lr")
            res["traj"] = _stage_header(run_traj(cortex, a.seeds, root, work, a.traj_steps, a.traj_points, lr, a.low_lr,
                                                 log, a.brain_kw, res.get("arms")), a, load_s)
            out["traj"] = {k: res["traj"]["rules"].get(k) for k in ("T1", "T2", "T3")}
    finally:
        shutil.rmtree(work, ignore_errors=True)
    res = A._header(res, a, root, load_s)
    res["record"] = RECORD
    p = write_out(res, a.out)
    log(f"SQ-S0 {out} -> {p}.json")
    return out


if __name__ == "__main__":
    main()
