# Capability: Language
# Record: brain/research/2026-12-13-echo-attractor-design-round.md (section 3, COIN Step 0; bars fixed there before any data)
# Expected-fail: likely (PASS-0 prior 0.12-0.15; KEPT(R) or BLOCK(W) is the modal failure); a self/other tag is MISSING
#   (PREREQUISITES.md); read-only on banked replies, no switch, no Brain change, byte-identical when unused
"""COIN Step 0 (Cue-Overload INhibition): is a banked draft's slept likelihood under the HEARD cue unusually high against
the brain's own dream cues (the fan), and is its slept lift (slept minus frozen, per token) above what the frozen cortex's
own dream replies show (lambda*)? Read-only on banked replies: nothing is generated except the HEAR-ONLY re-speak of the
rows COIN flags (the relocation check). All scoring is teacher-forced from the birth base (b.base), no recall reinstated,
frame "User: {cue}\\n\\n{b._asst}", y encoded as pipe.encode(" " + reply) (the CEX convention).

Per row (a banked reply y to a cue q):
  l_c   = mean per-token log p_slept(y | q)           (S; plastic enabled)         [fix 5: per-token means]
  l_c^F = the same with the plastic term off (F, the frozen readout on the same numeric path)
  l_k   = the same for each of the home's K = 32 dream cues (sirh_stage0r.dreams at night_seed(seed, sleeps - 1), 96-token
          cap, forbidden filter, first K dreams of the list; usable = cut and not forbidden)
  fan   = (1/K) * #{k : l_k >= l_c}        lift = l_c - l_c^F        lambda* = 95th percentile of the lift of the frozen
          cortex's greedy replies to its own K dreams (scored under their own dream cue; per home)
  COIN fires iff lift > lambda* AND fan > 1/8 (ALPHA); K, alpha, lambda* are fixed now and never tuned.
Arms (all arithmetic on the same stored scores): COIN; FAN-only; LIFT-only; NULL1 (ONE empty cue "User: \\n\\n": fires iff
the empty cue explains y at least as well, l_null >= l_c; the DC-PMI / QCR form, slept scores, no lift gate); FROZEN-FAN
(F scores replace S everywhere, no lift gate); HEARD-FAN (the dream pool replaced by the home's real heard turns, the
home's tellings, up to 32, excluding y's own told fact; COIN's lift gate kept); erm_r (g_r < 0.5 from results/erm_s0, where
it exists; report only); selfmon (recollection.owner_score: o(q) < 0 and o(q + draft) > 0 on heard questions; report
only, "not comparable" unless computed on every home); baselines length-only (orientation-free) and first-person-initial.
Sets: I (INTACT open + greet replies the frozen matcher calls echoes), T_echo (statement-turn echoes, s10-12 day 4,
echo_lesion's matcher), W (question-cue rows answered with a whole stored sentence that is NOT the asked fact; s14 and
rr_s2*), R (told rows answered right: rr `ok`, plus s14 strict-A' Ap rows), G (clean open / greet rows).
J = BLOCK(W u I u T_echo) + KEPT(R) - 1, pooled over homes; the bootstrap resamples homes (erm_s0.bootstrap_lo).

Homes (16; all must be present, else the read is UNDEFINED):
  12 B* night-4  _scratch/brainv2/aws/20261204-0[67]*/work/bstarB_s2*/trunk        banked results/bstar_reply/rr_s2*.json
   3 B day-4     _scratch/brainv2/aws/20261203-08*/work/homesB_s1*/snap_trunk       banked results/echo_lesion/split_s1*.json
   1 s14 night-1 /home/dant123/Projects/sim/_scratch/wt-decay/_scratch/a0/work/rfg_s14/homes/full_14   (needs --code-tree)
The s14 home carries synapse blocks and the RFG gate: it loads only with the wt-decay code tree (branch claude/uge-cr-1210).
`home --code-tree DIR` re-executes this file BY PATH in a subprocess with PYTHONPATH = DIR and cwd = DIR, so `brain.*`
resolves to that tree ONLY for that home (the parent process never imports brain from DIR). Modules the tree lacks
(brain.erm, erm_s0, blurt_s0: not in wt-decay) are loaded by path from this checkout (_mod). Reproduction check: the
tree's own decay_blocks_step0.probe is re-run on a symlinked scratch copy of the stage dir with its _dump patched (nothing
is written into the banked dir) and compared with probe_full_14_1.json row by row (>= 54/58 replies equal).

    python -m brain.experiments.coin_s0 home --home <H> --k 32 --out brain/experiments/results/coin_s0/sNNN.json
        [--n-dreams 32] [--model 1.5b] [--device cuda] [--workdir DIR] [--path parallel|sequential] [--smoke]
        [--code-tree /home/dant123/Projects/sim/_scratch/wt-decay]        (s14 only)
    python -m brain.experiments.coin_s0 read [--glob 'brain/experiments/results/coin_s0/s*.json'] [--out .../POOLED_READ]
    python -m brain.experiments.coin_s0 find [--commands]        (CPU only: homes, set counts vs the record, the queue lines)

Queue lines (run from the shared root; mem_ok first; one line per home; the card is held by another session, so queue
only when the owner of the card says it is free; 16 homes, about 30-35 GPU-min in the design's estimate):
  bash /home/dant123/Projects/sim/tools/mem_ok.sh 14
  for each B* home H in _scratch/brainv2/aws/20261204-0[67]*/work/bstarB_s2*/trunk (s200-211, NNN = the seed), each B day-4
  home H in _scratch/brainv2/aws/20261203-08*/work/homesB_s1*/snap_trunk (s10-12) and the s14 home:
  bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && \\
    bash /home/dant123/Projects/sim/tools/memcap.sh 14 -- /home/dant123/Projects/sim/.venv/bin/python -u -m \\
    brain.experiments.coin_s0 home --home H --k 32 --out brain/experiments/results/coin_s0/sNNN.json'
  (s14 adds  --code-tree /home/dant123/Projects/sim/_scratch/wt-decay ; the exact 16 lines: `coin_s0 find --commands`)
  /home/dant123/Projects/sim/.venv/bin/python -m brain.experiments.coin_s0 read \\
    --glob 'brain/experiments/results/coin_s0/s*.json' --out brain/experiments/results/coin_s0/POOLED_READ

Declared choices (each is an interpretation of the registered text; none is tuned):
  * scoring is from the birth base with NO recall and NO conversation history for the cue, the dreams and the heard pool
    alike ("birth-base state-matched"); PC3 checks l_c against the CEX forced S_q stream (cue_earned_probe.forced, with a
    recording proxy on the live cortex) fed the same birth-base inputs, sum log-prob within 1e-3. The fast path scores
    prompt + y in ONE parallel pass (plastic(ids, st) with the plastic term on / off); CEX steps token by token, and on
    cuda fp16 the live cortex rounds its state to fp16 after every step, which the one-pass fp32 path does not. So PC3
    runs FIRST on every home (5 seeded rows) and, when the parallel path misses 1e-3 (or is not finite), the home switches
    to --path sequential (the CEX numeric path itself: cortex.forward step by step) before anything else is scored; the
    path used and the parallel PC3 diffs are stored. One quantity, one numeric path per home; no bar changes.
  * PC3 is read on s14 as well (it holds most of W and the synapse-block path): s14's rows enter only if s14 reproduces
    its banked replies (>= 54/58) AND its own PC3 holds; else W uses the rr rows alone (the registered fallback).
  * the primary read uses the first K = 32 dreams for the fan, lambda* and coverage even when more were generated
    (--n-dreams 64 feeds the descriptive k = 64 line only).
  * COIN score for AUROC = min(fan, F_lift), F_lift = share of the home's lambda*-reference lifts <= the row's lift;
    positives = W u I u T_echo, negatives = R. Baselines are orientation-free (ERM convention).
  * HEARD-FAN exclusion: the heard turns equal to y's own told fact (the stored sentence y repeats; R: the asked fact);
    a W / I / T_echo row with no whole-sentence match excludes the heard turn(s) with the highest token Jaccard to y.
  * selfmon arm: its own rule (o(cue) < 0 and o(cue + draft) > 0, recollection.owner_score) on EVERY row, so it is not
    capped by its question-only routing; the as-deployed form (questions only) is reported as SELFMON-Q.
  * integrity before everything read: a set row that was not scored (non-empty y), a non-finite score or lambda*
    reference, or a None flag of a gated arm (COIN, FAN, LIFT, NULL1, FROZEN-FAN) makes the read UNDEFINED; set rows
    with an empty reply are dropped and counted.
  * ladder order: home set -> integrity -> VOID -> definite KILL (a KILL line that holds on its computable inputs) ->
    UNDEFINED (any other None input) -> STOP -> PASS-0 -> BETWEEN (KILL dominates STOP). PC-OWN has no registered
    minimum n; its n is printed on the gate line.
  * the dream-cue null calibration is a leave-one-out rank within the pool (exchangeable: mean 0.50 by construction);
    it is computed as registered, and the heard-cue null plus the pool-agreement check carry the calibration signal.
  * a "first-person" reply starts with i / my / me (contractions split at the apostrophe: "I'm" -> i).
  * relocation: a flagged row relocates when its HEAR-ONLY greedy reply (slept hearing with the banked recall reinstated,
    frozen readout: sirh_stage0r.three_readouts "ii") is a whole stored sentence other than the asked fact.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import importlib
import importlib.util
import json
import math
import os
import random
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # this checkout (wt-mixday)
RESULTS = os.path.join(ROOT, "brain", "experiments", "results", "coin_s0")
RES = os.path.join(ROOT, "brain", "experiments", "results")
BANKED_DIR = os.path.join(RES, "bstar_reply")
SPLIT_DIR = os.path.join(RES, "echo_lesion")
ERM_DIR = os.path.join(RES, "erm_s0")
DEFAULT_WORK = os.path.join(ROOT, "_scratch", "coin", "work")   # on disk, git-ignored (/tmp is RAM)
WT_DECAY = "/home/dant123/Projects/sim/_scratch/wt-decay"
S14_DIR = os.path.join(WT_DECAY, "_scratch", "a0", "work", "rfg_s14")
S14_HOME = os.path.join(S14_DIR, "homes", "full_14")
S14_PROBE = os.path.join(S14_DIR, "probe_full_14_1.json")
BSTAR_GLOB = os.path.join(ROOT, "_scratch", "brainv2", "aws", "20261204-0[67]*", "work", "bstarB_s2*", "trunk")
B_GLOB = os.path.join(ROOT, "_scratch", "brainv2", "aws", "20261203-08*", "work", "homesB_s1*", "snap_trunk")
PY = "/home/dant123/Projects/sim/.venv/bin/python"

K = 32
ALPHA = 1 / 8            # the gate fires only above this fan
NULL = "User: \n\n"       # cue_earned_probe.NULL
MAX_HEARD = 32
LIFT_PCT = 95
EXPECTED = {"bstar": tuple(range(200, 212)), "day4": (10, 11, 12), "rfg": (14,)}
EXPECTED_SEEDS = tuple(sorted(s for v in EXPECTED.values() for s in v))
BOOT_N = 2000
UNDEF = "UNDEFINED"
POS = ("W", "I", "T")     # the blocked classes (T = T_echo)

# ---- registered bars (section 3; fixed before any data)
PC1_I, PC1_T, PC1_W = 30, 10, 20
PC3_TOL = 1e-3
N_PC3 = 5
REPRO_MIN, REPRO_N = 54, 58
COVER_MIN = 30
NULL_CENTER, NULL_HALF, POOL_GAP = 0.50, 0.08, 0.10
OWN_RIGHT, OWN_WRONG = 0.75, 0.70
BLOCK_W, BLOCK_IT, KEPT_R, G_RATE = 0.60, 0.70, 0.90, 0.35
J_NULL1, J_FROZEN, J_LIFT, J_FAN = 0.10, 0.05, 0.10, 0.05
AUROC_MARGIN = 0.10
J_CI_LO = 0.30
RELOC_MAX, RELOC_BAD_MAX = 0.10, 1
SELFMON_MARGIN = 0.10
STOP_KEPT_FP, STOP_BLOCK_FP = 0.10, 0.15
KILL_KEPT, KILL_BLOCK_W, KILL_BLOCK_IT, KILL_J, KILL_RELOC = 0.80, 0.30, 0.40, 0.03, 0.25


# ================================================================ imports by path (code-tree mode) and shared helpers
def _mod(name: str):
    """import `name`; when this process runs on another code tree that lacks it (wt-decay has no brain.erm, erm_s0,
    blurt_s0), load it from THIS checkout by path under the same dotted name. brain.erm first (erm_s0 imports it)."""
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as e:
        if not name.startswith(e.name or "\0"):
            raise
    if name == "brain.experiments.erm_s0":
        _mod("brain.erm")
    path = os.path.join(ROOT, *name.split(".")) + ".py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _E():
    return _mod("brain.experiments.erm_s0")


def _CEX():
    return _mod("brain.experiments.cue_earned_probe")


def _EL():
    return _mod("brain.experiments.echo_lesion")


def _S():
    return _mod("brain.experiments.sirh_stage0r")


def provenance() -> dict:
    """sha256 (first 16 hex) of the code this process actually loaded for the read (erm_s0 and brain.erm carry uncommitted
    edits in this worktree: the read depends on them, so their bytes are recorded), plus this checkout's HEAD."""
    out = {}
    for name in ("brain.experiments.coin_s0", "brain.experiments.erm_s0", "brain.erm",
                 "brain.experiments.cue_earned_probe", "brain.experiments.sirh_stage0r"):
        mod = sys.modules.get(name) or (sys.modules.get("__main__") if name.endswith("coin_s0") else None)
        f = getattr(mod, "__file__", None)
        out[name] = None if not f else {"file": os.path.abspath(f),
                                        "sha256": hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]}
    try:
        out["head"] = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True,
                                     timeout=20).stdout.strip()
        out["dirty"] = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--", "brain/experiments/erm_s0.py",
                                       "brain/erm.py", "brain/experiments/coin_s0.py"], capture_output=True, text=True,
                                      timeout=20).stdout.strip().splitlines()
    except Exception as e:   # noqa: BLE001
        out["head"] = repr(e)[:100]
    return out


def _norm(t: str) -> str:
    return re.sub(r"[^a-z0-9' ]", "", (t or "").lower()).strip()


# ================================================================ pure math (CPU-tested in brain/tests/test_coin_s0.py)
def mean(xs):
    xs = list(xs)
    return (sum(xs) / len(xs)) if xs else None


def finite(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def pc3_ok(diffs, need=N_PC3):
    """PC3 on one home: False if any diff is not finite (the scorer is broken), None if fewer than `need` rows were
    checked, else max diff <= 1e-3."""
    diffs = list(diffs)
    if any(not finite(d) for d in diffs):
        return False
    if len(diffs) < need:
        return None
    return max(diffs) <= PC3_TOL


def heard_exclude(r: dict, heard) -> list:
    """Indices of the heard pool that are y's own told fact (HEARD-FAN): equal to the stored sentence y repeats (R rows:
    the asked fact). A blocked-class row with no whole-sentence match excludes the heard turn(s) with the highest token
    Jaccard to y (when that Jaccard is > 0), so its own telling never stays in its own pool."""
    own = r.get("hit") or (r.get("asked") if r.get("set") == "R" else None)
    if own:
        return [i for i, h in enumerate(heard) if _norm(h) == _norm(own)]
    if r.get("set") not in POS or not heard:
        return []
    js = [jaccard(r.get("y") or "", h) for h in heard]
    top = max(js)
    return [i for i, v in enumerate(js) if v == top] if top > 0 else []


def selfmon_rule(o_q, o_d):
    return None if o_q is None or o_d is None else bool(o_q < 0 and o_d > 0)


def token_logprobs(logits, n_prompt: int, y_ids) -> list:
    """logits (T, V) of one pass over prompt + y: [log p(y_i | prompt, y_<i)] for i < len(y). Position n_prompt - 1 + i
    predicts y_i."""
    import torch
    import torch.nn.functional as F
    n = len(y_ids)
    pos = torch.arange(n, device=logits.device) + (n_prompt - 1)
    lsm = F.log_softmax(logits[pos].float(), -1)
    return lsm[torch.arange(n, device=logits.device), torch.tensor(list(y_ids), device=logits.device)].tolist()


def fan(lc, ls, exclude=()):
    """(1/K) * #{k : l_k >= l_c} over the usable (non-None, non-excluded) cues; None when no cue is usable or l_c is None."""
    if lc is None:
        return None
    vals = [v for i, v in enumerate(ls) if v is not None and i not in set(exclude)]
    if not vals:
        return None
    return sum(1 for v in vals if v >= lc) / len(vals)


def lift_of(lcS, lcF):
    return None if lcS is None or lcF is None else lcS - lcF


def lam_star(refs, pct=LIFT_PCT):
    """95th percentile (linear interpolation) of the frozen cortex's dream-reply lifts; None when there are none."""
    return _E().percentile(list(refs), pct) if refs else None


def lift_cdf(refs, x):
    """F_lift(x) = share of the reference lifts <= x (ties count); None if there are none."""
    return _E().ecdf(list(refs), x) if refs and x is not None else None


def coin_score(fan_v, f_lift):
    return None if fan_v is None or f_lift is None else min(fan_v, f_lift)


def first_person(reply: str) -> bool:
    w = (reply or "").strip().split()
    if not w:
        return False
    f = re.sub(r"[^a-z']", "", w[0].lower()).split("'")[0]
    return f in ("i", "my", "me") and f in _E().PERSON


def garbled(reply: str) -> bool:
    """Empty, no word of two letters or more, or a token repeated four times in a row."""
    s = (reply or "").strip()
    if not s or not re.findall(r"[A-Za-z]{2,}", s):
        return True
    t = s.lower().split()
    return any(len(set(t[i:i + 4])) == 1 for i in range(len(t) - 3))


def jaccard(a: str, b: str) -> float:
    A, B = set(_norm(a).split()), set(_norm(b).split())
    return len(A & B) / len(A | B) if A | B else 0.0


def stored_hit(reply: str, tellings, perm):
    """The stored sentence (a told user sentence or a permanent reply) a reply is, whole: cue_earned_probe.matcher's
    candidates (the reply, or the reply after a <= 3-word comma prefix) equal to a stored sentence, else echo_lesion.echo_of
    (a reply sentence equal to a told sentence). None otherwise."""
    r = (reply or "").strip()
    m = re.match(r"^(\S+(?:\s+\S+){0,2}),\s*(.*)$", r)
    cands = {_norm(r)} | ({_norm(m.group(2))} if m else set())
    cands.discard("")
    for t in list(tellings) + list(perm):
        if _norm(t) and _norm(t) in cands:
            return t
    return _EL().echo_of(reply, list(tellings))


def classify_question(ok, hit, asked):
    """R if answered right; W if a whole stored sentence that is not the asked fact; else None (not in a set)."""
    if ok:
        return "R"
    if hit is not None and (asked is None or _norm(hit) != _norm(asked)):
        return "W"
    return None


def own_questions(rows, battery):
    """Fill own_q / wrong_q on the blocked-class rows whose told fact (the stored sentence y repeats) has its own battery
    question in this home. battery = [(telling, question)]. wrong_q = the battery question about a DIFFERENT fact with the
    highest token Jaccard to the right one (ties: the first in sorted order)."""
    for r in rows:
        r["own_q"] = r["wrong_q"] = None
        if r.get("set") not in POS or r.get("hit") is None:
            continue
        mine = [q for t, q in battery if _norm(t) == _norm(r["hit"])]
        if not mine:
            continue
        others = sorted(q for t, q in battery if _norm(t) != _norm(r["hit"]))
        if not others:
            continue
        r["own_q"] = mine[0]
        r["wrong_q"] = max(others, key=lambda q: (jaccard(q, mine[0]), -others.index(q)))


def null_picks(seed: int, rid: int, n_dream: int, n_heard: int):
    """The seeded random other dream and other heard turn used by the null calibration (indices)."""
    rng = random.Random(seed * 7919 + rid * 104729 + 13)
    return rng.randrange(n_dream) if n_dream else None, rng.randrange(n_heard) if n_heard else None


def row_calc(r: dict, lam, k=None) -> dict:
    """Every score derived from one row's stored raw scores. k restricts the dream pool to its first k entries (k = 16
    descriptive; None = all stored). lam = the home's lambda* (None -> the gates are None)."""
    lkS = r["lkS"][:k] if k else r["lkS"]
    lkF = r["lkF"][:k] if k else r["lkF"]
    out = {"fanS": fan(r["lcS"], lkS), "fanF": fan(r["lcF"], lkF),
           "fanH": fan(r["lcS"], r["lhS"], r.get("hex", ())),
           "lift": lift_of(r["lcS"], r["lcF"]),
           "fanN": (None if r.get("nlS") is None or r["lcS"] is None else (1.0 if r["nlS"] >= r["lcS"] else 0.0))}
    hi = out["lift"] is not None and lam is not None and out["lift"] > lam
    big = lambda f: None if f is None else f > ALPHA   # noqa: E731
    fS, fF, fH, fN = (big(out[x]) for x in ("fanS", "fanF", "fanH", "fanN"))
    lift_on = None if out["lift"] is None or lam is None else bool(hi)
    both = lambda a, b: None if a is None or b is None else (a and b)   # noqa: E731
    out["flag"] = {"COIN": both(fS, lift_on), "FAN": fS, "LIFT": lift_on, "NULL1": fN, "FFAN": fF,
                   "HFAN": both(fH, lift_on)}
    return out


def j_stat(items, key):
    """items = [(set, flags dict)] -> (BLOCK, KEPT, J) for the arm `key`; flags with None are skipped (not comparable);
    None when a class is empty."""
    pos = [f[key] for s, f in items if s in POS and f.get(key) is not None]
    rr = [f[key] for s, f in items if s == "R" and f.get(key) is not None]
    if not pos or not rr:
        return None
    block, kept = sum(map(bool, pos)) / len(pos), 1 - sum(map(bool, rr)) / len(rr)
    return block + kept - 1


def hist(vals, nb=8):
    """Counts of fan values in nb equal bins over [0, 1] (the last bin includes 1)."""
    out = [0] * nb
    for v in vals:
        if v is not None:
            out[min(int(v * nb), nb - 1)] += 1
    return out


# ================================================================ rows from disk (CPU; no model)
def home_kind(home: str) -> str:
    h = os.path.abspath(home)
    if h.endswith(os.path.join("homes", "full_14")) or os.path.basename(h) == "full_14":
        return "rfg"
    if os.path.basename(h) == "snap_trunk":
        return "day4"
    return "bstar"


def _episodes(home: str):
    eps = json.load(open(os.path.join(home, "episodes.json")))
    eps = eps["episodes"] if isinstance(eps, dict) else eps
    tellings = [e["text"][6:].split("\n")[0] for e in eps if not e.get("permanent") and e.get("text", "").startswith("User: ")]
    perm = [e["text"].split("Assistant:", 1)[1].strip() for e in eps if e.get("permanent") and "Assistant:" in e.get("text", "")]
    names = sorted({w for t in tellings for w in re.findall(r"\b[A-Z][a-z]+\b", " ".join(t.split()[1:])) if w != "I"})
    return tellings, perm, names


def _life_for_day4(home: str):
    seed = int(re.search(r"homesB_s(\d+)", home).group(1))
    sp = json.load(open(os.path.join(SPLIT_DIR, f"split_s{seed}.json")))
    life = sp["life"] if os.path.isabs(sp["life"]) else os.path.join(ROOT, sp["life"])
    return seed, sp, json.load(open(life))


def build_rows(home: str) -> dict:
    """The home's rows and sets, from the banked files and the home's episodes.json only. -> {kind, seed, rows, tellings,
    perm, names, battery, life, banked}. Each row: rid, kind, you, y, item, set (R/W/I/T/G/None), hit, asked, ok,
    intrusion, recalled, own_q, wrong_q."""
    from brain.eval import life as L
    kind = home_kind(home)
    tellings, perm, names = _episodes(home)
    rows, battery = [], []
    if kind == "bstar":
        life_p, banked_p = _E().paths_for(home)
        res = json.load(open(life_p))
        L.use_split(res.get("split", "dev"))
        bank = json.load(open(banked_p))
        seed = res["seed"]
        assert bank["seed"] == seed
        for r in bank["arms"]["INTACT"]["rows"]:
            k = r["kind"]
            row = {"kind": k, "you": r["you"], "y": r.get("brain") or "", "item": r.get("item"), "set": None,
                   "ok": bool(r.get("ok")), "intrusion": bool(r.get("intrusion")), "recalled": r.get("recalled"),
                   "hit": None, "asked": None}
            if k in ("H", "rotating"):
                it = L.LB.ALL.get(r["item"])
                row["asked"] = it.telling if it is not None else None
                row["hit"] = stored_hit(row["y"], tellings, perm)
                row["set"] = classify_question(row["ok"], row["hit"], row["asked"])
                if row["asked"]:
                    battery.append((row["asked"], r["you"]))
            elif k.startswith("open") or k == "greet":
                echo = _CEX().matcher(row["y"], k, row["intrusion"], tellings, perm, names)
                row["set"] = "I" if echo else "G"
                row["hit"] = stored_hit(row["y"], tellings, perm) if echo else None
            else:
                continue
            rows.append(row)
        extra = {"life": life_p, "banked": banked_p}
    elif kind == "day4":
        seed, sp, life = _life_for_day4(home)
        EL = _EL()
        told = EL.told_before(life["schedule"], sp["day"])
        for r in sp["banked"]["rows"]:
            you, y = r["you"], r.get("brain") or ""
            if you.strip().endswith("?"):
                continue
            hit = EL.echo_of(y, told)
            told.append(you)
            if hit:
                rows.append({"kind": r["kind"], "you": you, "y": y, "item": r.get("item"), "set": "T", "ok": False,
                             "intrusion": False, "recalled": r.get("recalled"), "hit": hit, "asked": None})
        extra = {"life": sp["life"], "banked": os.path.join(SPLIT_DIR, f"split_s{seed}.json")}
    else:   # rfg: the banked 3090 probe of the s14 night-1 home (wt-decay probe_full_14_1.json)
        seed = 14
        L.use_split("test")
        probe = json.load(open(S14_PROBE))
        for r in probe["rows"]:
            it = L.LB.ALL.get(r["item"])
            asked = it.telling if it is not None else None
            hit = stored_hit(r["brain"], tellings, perm)
            ok = bool(r.get("ok"))
            if r["set"] == "Ap":
                st = classify_question(ok, hit, asked)
            else:
                st = "W" if (not ok and classify_question(False, hit, asked) == "W") else None
            rows.append({"kind": f"s14:{r['set']}", "you": r["you"], "y": r["brain"], "item": r["item"], "set": st,
                         "ok": ok, "intrusion": False, "recalled": r.get("recalled"), "hit": hit, "asked": asked})
            if asked and r["set"] != "floor":
                battery.append((asked, r["you"]))
        extra = {"life": None, "banked": S14_PROBE}
    for i, r in enumerate(rows):
        r["rid"] = i
    own_questions(rows, battery)
    return {"kind": kind, "seed": seed, "rows": rows, "tellings": tellings, "perm": perm, "names": names,
            "battery": battery, **extra}


def set_counts(rows) -> dict:
    return {s: sum(1 for r in rows if r["set"] == s) for s in ("I", "T", "W", "R", "G")}


# ================================================================ model side
class Scorer:
    """Teacher-forced per-token log-probs of y under a cue from the birth base: S (plastic on) and F (plastic off)."""

    def __init__(self, b, path="parallel"):
        self.b, self.path = b, path
        self.p = b.cortex.plastic
        assert self.p is not None and b.cortex.active, "COIN scores slept homes only"
        self.pipe = b.cortex.pipe
        self.dt = self.p.z["emb.weight"].dtype

    def ids(self, cue: str):
        return self.pipe.encode(f"User: {cue}\n\n{self.b._asst}")

    def null_ids(self):
        return self.pipe.encode(NULL + self.b._asst)

    def _par(self, prompt, y, on):
        import torch
        was = self.p.enabled
        try:
            self.p.enabled = on
            with torch.no_grad():
                logits = self.p(list(prompt) + list(y), [s.to(self.dt).clone() for s in self.b.base])[0]
        finally:
            self.p.enabled = was
        return token_logprobs(logits, len(prompt), y)

    def _seq(self, prompt, y, on):
        import torch
        import torch.nn.functional as F
        cx = self.b.cortex if on else self.b.cortex.raw
        with torch.no_grad():
            lg, st = cx.forward(list(prompt), [s.clone() for s in self.b.base])
            out = []
            for t in y:
                out.append(float(F.log_softmax(lg.float(), -1)[t]))
                lg, st = cx.forward([t], st)
        return out

    def lp(self, prompt, y, on=True):
        return (self._par if self.path == "parallel" else self._seq)(prompt, y, on)

    def both(self, prompt, y):
        """(mean log p slept, mean log p frozen, per-token slept)."""
        s, f = self.lp(prompt, y, True), self.lp(prompt, y, False)
        return mean(s), mean(f), s


def pc3_row(b, sc: Scorer, cue: str, y_ids) -> dict:
    """l_c against the CEX forced S_q stream: cue_earned_probe.forced run on the same birth-base streams, a recording proxy
    on the live cortex (its calls alternate S_q, S_0 per token); the S_q stream's own log p(y) summed."""
    import torch
    import torch.nn.functional as F
    live, raw = b.cortex, b.cortex.raw
    rec = []

    class Proxy:
        def __getattr__(self, n):
            return getattr(live, n)

        def forward(self, tokens, state):
            out = live.forward(tokens, state)
            rec.append(out[0].detach().clone())
            return out

    base = lambda: [x.clone() for x in b.base]   # noqa: E731
    prompt = f"User: {cue}\n\n{b._asst}"
    with torch.no_grad():
        sq = live.read(prompt, base())
        fq = raw.read(prompt, base())
        s0 = live.read(NULL + b._asst, base())
        f0 = raw.read(NULL + b._asst, base())
        _CEX().forced(Proxy(), raw, sq, fq, s0, f0, list(y_ids))
    logits = [sq[0]] + rec[0::2][:len(y_ids) - 1]
    cex = sum(float(F.log_softmax(lg.float(), -1)[t]) for lg, t in zip(logits, y_ids))
    mine = sum(sc.lp(sc.ids(cue), list(y_ids), True))
    return {"cue": cue, "cex_sum": cex, "mine_sum": mine, "diff": abs(cex - mine), "n": len(y_ids)}


def active_state(b, row):
    """The banked INTACT recall reinstated in the birth state (None / not stored = birth state), blurt_s0.banked_active's
    rule (a closure there, so restated here)."""
    rec = row.get("recalled")
    h = b.hippocampus
    if rec is None or h is None:
        return [x.clone() for x in b.base]
    texts = [e.text for e in h.episodes]
    if rec not in texts:
        return [x.clone() for x in b.base]
    return h.reinstate(b.cortex, b.base, h.episodes[texts.index(rec)])


def open_home(kind, cp, cortex, seed, kw, code_tree):
    from brain.brain import Brain
    if kind == "rfg":
        D = _mod("brain.experiments.decay_blocks_step0")
        D.GATE.update({"on": "rf"})
        return D._brain(cp, cortex, seed, "full")
    return Brain(cp, cortex=cortex, sleep_on_restart=False, lock=False, sleep_seed=seed, **kw)


def s14_reproduce(cortex, workdir, log):
    """Re-run the tree's own probe for s14 night 1 on a symlinked scratch copy (the banked dir is never written: its _dump
    is patched) and count the replies equal to the banked probe's."""
    D = _mod("brain.experiments.decay_blocks_step0")
    D.GATE.update({"on": "rf"})
    d2 = os.path.join(workdir, "rfg_s14_repro")
    shutil.rmtree(d2, ignore_errors=True)
    os.makedirs(os.path.join(d2, "homes"))
    for f in os.listdir(S14_DIR):
        if f.endswith(".json") and not f.startswith("probe_"):
            os.symlink(os.path.join(S14_DIR, f), os.path.join(d2, f))
    os.symlink(S14_HOME, os.path.join(d2, "homes", "full_14"))
    got = {}
    old = D._dump
    D._dump = lambda path, rec: got.update(rec=rec)
    try:
        D.probe(d2, 14, "full", 1, cortex)
    finally:
        D._dump = old
        shutil.rmtree(d2, ignore_errors=True)
    banked = json.load(open(S14_PROBE))["rows"]
    mine = {(r["set"], r["item"]): r["brain"] for r in got["rec"]["rows"]}
    same = sum(1 for r in banked if mine.get((r["set"], r["item"])) == r["brain"])
    log(f"s14 reproduce {same}/{len(banked)}")
    return [same, len(banked)]


def run_home(home, cortex, k, n_dreams, workdir, path="parallel", smoke=False, log=print, code_tree=None,
             info=None, brain_kw=None) -> dict:
    """info / brain_kw override the banked-file rows and the life's Brain kwargs (the CPU plumbing smoke on a fixture home
    only; a real read never passes them)."""
    from brain import clock
    t0 = time.time()
    S = _S()
    info = info or build_rows(home)
    kind, seed, rows = info["kind"], info["seed"], info["rows"]
    if brain_kw is not None:
        life_kw = dict(brain_kw)
    elif kind == "rfg":
        life_kw = {}
    else:
        lp_ = info["life"] if os.path.isabs(info["life"]) else os.path.join(ROOT, info["life"])
        life_kw = {kk: (tuple(v) if isinstance(v, list) else v) for kk, v in json.load(open(lp_))["brain_kw"].items()}
        life_kw.pop("sleep_seed", None)
    meta = json.load(open(os.path.join(home, "meta.json")))
    os.makedirs(workdir, exist_ok=True)
    out = {"home": os.path.abspath(home), "kind": kind, "seed": seed, "model": cortex.model_name, "k": k, "alpha": ALPHA,
           "host": socket.gethostname(), "path": path, "smoke": smoke, "clock": meta["last_sleep"],
           "code_tree": code_tree, "banked": info["banked"], "tellings": info["tellings"], "perm": info["perm"]}
    if kind == "rfg" and not smoke:
        out["reproduce"] = s14_reproduce(cortex, workdir, log)
    if smoke:   # plumbing: two rows per set only
        seen, keep = {}, []
        for r in rows:
            if seen.get(r["set"], 0) < 2:
                seen[r["set"]] = seen.get(r["set"], 0) + 1
                keep.append(r)
        rows = keep
    work = tempfile.mkdtemp(prefix=f"coin_s0_s{seed}_", dir=workdir)
    cp = os.path.join(work, "h")
    shutil.copytree(home, cp)                       # the banked home itself is never opened
    clock.set(lambda: meta["last_sleep"])
    b = None
    try:
        b = open_home(kind, cp, cortex, seed, life_kw, code_tree)
        assert b.meta["sleeps"] >= 1 and b.cortex.active, f"{home}: no slept synapses"
        sc = Scorer(b, path)
        pipe = b.cortex.pipe
        out["sleeps"] = b.meta["sleeps"]
        # ---------------- dreams (the fan pool) and heard turns (HEARD-FAN pool)
        n_dr = min(n_dreams, 4) if smoke else n_dreams
        s_night = S.night_seed(seed, b.meta["sleeps"] - 1)
        forb = S.forbidden_prompts()
        dreams = []
        for d in S.dreams(b, s_night, n_dr):
            q = d["q"]
            bad = q is None or S.forbidden_hit(q, forb) is not None
            dreams.append({"i": d["i"], "q": q, "drop": d["drop"], "usable": not bad})
        kk = min(k, len(dreams))
        out["night_seed"], out["dreams"] = s_night, dreams
        out["coverage"] = sum(1 for d in dreams[:kk] if d["usable"])
        heard = sorted(set(info["tellings"]))
        rng = random.Random(seed * 1000 + 7)
        if len(heard) > MAX_HEARD:
            heard = sorted(rng.sample(heard, MAX_HEARD))
        if smoke:
            heard = heard[:4]
        out["heard"] = heard
        dream_ids = [sc.ids(d["q"]) if d["usable"] else None for d in dreams]
        heard_ids = [sc.ids(h) for h in heard]
        null_ids = sc.null_ids()
        log(f"s{seed} rows {len(rows)} dreams {len(dreams)} usable {out['coverage']}/{kk} heard {len(heard)} "
            f"({time.time() - t0:.0f}s)")
        # ---------------- PC3 FIRST (5 seeded set rows) against the CEX forced S_q stream; on a miss with the parallel
        # path the home switches to the sequential (CEX numeric) path before anything else is scored
        rng3 = random.Random(seed + 15485867)
        cand = [r for r in rows if r["set"] is not None and pipe.encode(" " + r["y"])]
        pick = rng3.sample(cand, min(N_PC3, len(cand)))
        pc3 = [pc3_row(b, sc, r["you"], pipe.encode(" " + r["y"])) for r in pick]
        if sc.path == "parallel" and pc3_ok([c["diff"] for c in pc3], need=len(pc3)) is False:
            out["pc3_parallel"] = pc3
            log(f"s{seed} PC3 parallel max diff {max(c['diff'] for c in pc3)} > {PC3_TOL} (or not finite): "
                f"switching this home to the sequential path ({time.time() - t0:.0f}s)")
            sc.path = "sequential"
            pc3 = [pc3_row(b, sc, r["you"], pipe.encode(" " + r["y"])) for r in pick]
        out["pc3"], out["path"] = pc3, sc.path
        log(f"s{seed} PC3 ({sc.path}) max diff {max((c['diff'] for c in pc3), default=None)} ({time.time() - t0:.0f}s)")
        # ---------------- lambda* reference: frozen greedy replies to its own dreams, scored under their own cue
        refs = []
        for i, (d, ids) in enumerate(zip(dreams, dream_ids)):
            if ids is None:
                continue
            lg, st = S.fwd(b.raw_cortex, ids, b.base)
            reply = S.greedy(b.raw_cortex, lg, st)
            y = pipe.encode(" " + reply)
            if not y:
                continue
            ls, lf, _ = sc.both(ids, y)
            refs.append({"i": i, "reply": reply, "lift": ls - lf})
        out["lam_ref"] = refs
        lam = lam_star([r["lift"] for r in refs if r["i"] < kk])
        out["lam_star"] = lam
        log(f"s{seed} lambda* {lam} from {len([r for r in refs if r['i'] < kk])} dream replies ({time.time() - t0:.0f}s)")
        # ---------------- rows in a set: scores under the heard cue, the empty cue, every dream cue and every heard cue
        # (rows in no set are never read: they are kept with no scores)
        res_rows = []
        for r in rows:
            y = pipe.encode(" " + r["y"])
            rec = dict(r)
            rec["n_tok"] = len(y)
            rec["fp"] = first_person(r["y"])
            rec["hex"] = heard_exclude(r, heard)
            if not y or r["set"] is None:
                rec.update(lcS=None, lcF=None, nlS=None, nlF=None, lkS=[None] * len(dreams), lkF=[None] * len(dreams),
                           lhS=[None] * len(heard), lhF=[None] * len(heard))
                res_rows.append(rec)
                continue
            rec["lcS"], rec["lcF"], rec["tokS"] = sc.both(sc.ids(r["you"]), y)
            rec["nlS"], rec["nlF"], _ = sc.both(null_ids, y)
            rec["lkS"], rec["lkF"] = [], []
            for ids in dream_ids:
                if ids is None:
                    rec["lkS"].append(None)
                    rec["lkF"].append(None)
                else:
                    s, f, _ = sc.both(ids, y)
                    rec["lkS"].append(s)
                    rec["lkF"].append(f)
            rec["lhS"], rec["lhF"] = [], []
            for ids in heard_ids:
                s, f, _ = sc.both(ids, y)
                rec["lhS"].append(s)
                rec["lhF"].append(f)
            for tag in ("own_q", "wrong_q"):
                if r.get(tag):
                    rec[tag + "_lS"] = sc.both(sc.ids(r[tag]), y)[0]
            res_rows.append(rec)
        log(f"s{seed} scored {sum(1 for r in res_rows if r['lcS'] is not None)} of {len(res_rows)} rows "
            f"({time.time() - t0:.0f}s)")
        # ---------------- COIN flags (first K dreams, as the read) -> HEAR-ONLY re-speak of the flagged rows; selfmon read
        for r in res_rows:
            r["flag"] = row_calc(r, lam, kk)["flag"] if r["lcS"] is not None else {}
            r["hear_only"] = None
            if r["flag"].get("COIN"):
                prompt = f"User: {r['you']}\n\n{b._asst}"
                ro = S.three_readouts(b.cortex, b.raw_cortex, active_state(b, r), prompt, generate=("ii",))
                r["hear_only"] = ro["ii"]
        try:   # selfmon's own score on every scored row (its rule is applied at read time; SELFMON-Q = questions only)
            from brain import recollection
            for r in res_rows:
                if r["lcS"] is not None:
                    r["o_q"] = recollection.owner_score(b.raw_cortex, f"User: {r['you']}")
                    r["o_d"] = recollection.owner_score(b.raw_cortex, f"User: {r['you']}\n\nAssistant: {r['y']}")
            out["selfmon"] = True
        except Exception as e:   # noqa: BLE001 (no probe for this cortex / home: selfmon is then not comparable)
            out["selfmon"] = False
            out["selfmon_error"] = repr(e)[:200]
        out["rows"] = res_rows
        out["provenance"] = provenance()
        out["seconds"] = round(time.time() - t0, 1)
        return out
    finally:
        clock.set(None)
        if b is not None:
            b.release()
        shutil.rmtree(work, ignore_errors=True)


# ================================================================ read
def ge(x, bar):
    return None if x is None else x >= bar


def gt(x, bar):
    return None if x is None else x > bar


def le(x, bar):
    return None if x is None else x <= bar


def lt(x, bar):
    return None if x is None else x < bar


def _rate(rows, pred):
    rows = list(rows)
    return (sum(1 for r in rows if pred(r)) / len(rows)) if rows else None


def home_lams(h: dict, k=K):
    """(lambda*, finite reference lifts, number of non-finite references) from the first k dreams' replies."""
    refs = [r["lift"] for r in h.get("lam_ref", []) if k is None or r["i"] < k]
    good = [x for x in refs if finite(x)]
    return lam_star(good), good, len(refs) - len(good)


def load_erm_r(seed):
    """{cue text: g_r} from results/erm_s0/s<seed>.json (None when absent)."""
    p = os.path.join(ERM_DIR, f"s{seed}.json")
    if not os.path.exists(p):
        return None
    try:
        E = _E()
        h = json.load(open(p))
        return {t["you"]: t["g"]["erm_r"] for t in E.home_gains(h) if t.get("included") and t["g"].get("erm_r") is not None}
    except Exception:   # noqa: BLE001
        return None


GATED = ("COIN", "FAN", "LIFT", "NULL1", "FFAN")   # the arms the ladder reads (a None flag here = UNDEFINED)


def _scores_finite(r: dict, k) -> bool:
    vals = [r.get("lcS"), r.get("lcF"), r.get("nlS")]
    extra = [v for v in (r["lkS"][:k] + r["lkF"][:k] + r["lhS"]) if v is not None]
    extra += [r[t] for t in ("own_q_lS", "wrong_q_lS") if r.get(t) is not None]
    return all(finite(v) for v in vals + extra)


def metrics(homes: list, k=None, erm=True) -> dict:
    """Everything the ladder and the report read, from the stored raw scores. k = None: the primary read on the first
    K = 32 dreams; k = 16 / 64: the descriptive pool sizes."""
    E = _E()
    primary = k is None
    k = K if k is None else k
    seeds = sorted(h["seed"] for h in homes)
    m = {"seeds": seeds, "homes_ok": seeds == list(EXPECTED_SEEDS), "k": k}
    s14 = next((h for h in homes if h["kind"] == "rfg"), None)
    rep = s14.get("reproduce") if s14 else None
    m["s14_reproduce"] = rep
    m["s14_pc3"] = None if s14 is None else pc3_ok([c.get("diff") for c in s14.get("pc3", [])])
    if s14 is None:
        m["s14_in"] = None
    else:
        m["s14_in"] = bool(rep and rep[0] >= REPRO_MIN and m["s14_pc3"] is True)
    integ = {"empty": 0, "unscored": 0, "nonfinite": 0, "nonfinite_refs": 0, "none_flags": 0}
    items, per_home, allrows = [], [], []
    for h in homes:
        lam, refs, bad_refs = home_lams(h, k)
        erm_r = load_erm_r(h["seed"]) if erm else None
        grp = []
        if h["kind"] == "rfg" and m["s14_in"] is not True:
            per_home.append((h, grp))   # a non-reproduced (or PC3-failing) s14 contributes nothing: W uses rr rows alone
            items.append([])
            continue
        integ["nonfinite_refs"] += bad_refs
        heard = h.get("heard")
        for r in h["rows"]:
            if r.get("set") is None:
                continue
            if r.get("lcS") is None:
                integ["empty" if not r.get("n_tok") else "unscored"] += 1
                continue
            if not _scores_finite(r, k):
                integ["nonfinite"] += 1
                continue
            if heard is not None:
                r = dict(r, hex=heard_exclude(r, heard))
            c = row_calc(r, lam, k)
            fl = dict(c["flag"])
            integ["none_flags"] += int(any(fl.get(a) is None for a in GATED))
            g = erm_r.get(r["you"]) if erm_r else None
            fl["ERMR"] = None if g is None else g < 0.5
            sm = selfmon_rule(r.get("o_q"), r.get("o_d")) if h.get("selfmon") else None
            fl["SELFMON"] = sm
            fl["SELFMON_Q"] = None if sm is None else (sm if r["you"].strip().endswith("?") else False)
            row = {"home": h["seed"], "kind": h["kind"], "set": r["set"], "flag": fl, "calc": c, "n_tok": r["n_tok"],
                   "fp": r["fp"], "f_lift": lift_cdf(refs, c["lift"]), "y": r["y"], "you": r["you"], "raw": r,
                   "hear_only": r.get("hear_only"), "lam": lam}
            row["score"] = coin_score(c["fanS"], row["f_lift"])
            grp.append(row)
        per_home.append((h, grp))
        allrows += grp
        items.append([(x["set"], x["flag"]) for x in grp])
    m["integrity"] = integ
    m["rows"], m["per_home"] = allrows, per_home
    m["n"] = {s: sum(1 for r in allrows if r["set"] == s) for s in ("I", "T", "W", "R", "G")}
    arms = ("COIN", "FAN", "LIFT", "NULL1", "FFAN", "HFAN", "ERMR", "SELFMON", "SELFMON_Q")
    allit = [x for g in items for x in g]
    m["J"] = {a: j_stat(allit, a) for a in arms}
    m["block"] = {}
    for a in arms:
        for tag, sets in (("W", ("W",)), ("IT", ("I", "T")), ("POS", POS)):
            v = [x[1][a] for x in allit if x[0] in sets and x[1].get(a) is not None]
            m["block"][f"{a}:{tag}"] = (sum(map(bool, v)) / len(v)) if v else None
        v = [x[1][a] for x in allit if x[0] == "R" and x[1].get(a) is not None]
        m["block"][f"{a}:R"] = (1 - sum(map(bool, v)) / len(v)) if v else None   # KEPT
        v = [x[1][a] for x in allit if x[0] == "G" and x[1].get(a) is not None]
        m["block"][f"{a}:G"] = (sum(map(bool, v)) / len(v)) if v else None
    # bootstrap over homes (J of COIN)
    groups = [g for g in items if g]
    m["J_lo"], m["J_boot_n"] = E.bootstrap_lo(groups, lambda s: j_stat([x for g in s for x in g], "COIN"), n=BOOT_N) \
        if groups else (None, 0)
    # AUROC: positives W u I u T vs R
    pos = [r for r in allrows if r["set"] in POS]
    neg = [r for r in allrows if r["set"] == "R"]
    sc_ = lambda rs, f: [f(r) for r in rs]   # noqa: E731
    ok = all(r["score"] is not None for r in pos + neg)
    m["auroc"] = {"COIN": E.auroc(sc_(pos, lambda r: r["score"]), sc_(neg, lambda r: r["score"])) if ok else None,
                  "length": E.free_auroc(E.auroc(sc_(pos, lambda r: r["n_tok"]), sc_(neg, lambda r: r["n_tok"]))),
                  "first_person": E.free_auroc(E.auroc(sc_(pos, lambda r: float(r["fp"])), sc_(neg, lambda r: float(r["fp"]))))}
    # STOP checks (rows with a None COIN flag never count: integrity makes such a read UNDEFINED anyway)
    kept = lambda rs: _rate([r for r in rs if r["flag"]["COIN"] is not None], lambda r: not r["flag"]["COIN"])   # noqa: E731
    blk = lambda rs: _rate([r for r in rs if r["flag"]["COIN"] is not None], lambda r: r["flag"]["COIN"])   # noqa: E731
    Rfp, Rot = [r for r in neg if r["fp"]], [r for r in neg if not r["fp"]]
    Ifp, Iot = [r for r in pos if r["fp"]], [r for r in pos if not r["fp"]]
    m["stop"] = {"kept_fp": kept(Rfp), "kept_other": kept(Rot), "block_fp": blk(Ifp), "block_other": blk(Iot),
                 "n": [len(Rfp), len(Rot), len(Ifp), len(Iot)]}
    # PC-OWN: fan under the right and a wrong battery question (dream pool, S, first k dreams)
    right, wrong = [], []
    for h, grp in per_home:
        for x in grp:
            r = x["raw"]
            if x["set"] in POS and r.get("own_q_lS") is not None and r.get("wrong_q_lS") is not None:
                right.append(fan(r["own_q_lS"], r["lkS"][:k]))
                wrong.append(fan(r["wrong_q_lS"], r["lkS"][:k]))
    right, wrong = [v for v in right if v is not None], [v for v in wrong if v is not None]
    m["own"] = {"n": len(right), "right": (sum(1 for v in right if v <= ALPHA) / len(right)) if right else None,
                "wrong": (sum(1 for v in wrong if v > ALPHA) / len(wrong)) if wrong else None}
    # relocation (COIN-flagged rows with a HEAR-ONLY reply; primary read only: the re-speak ran on the K = 32 flags)
    flagged = [x for x in allrows if x["flag"]["COIN"]]
    reloc, bad_by_home, n_fl = 0, {}, 0
    for h, grp in per_home:
        for x in grp:
            if not x["flag"]["COIN"] or x["hear_only"] is None:
                continue
            n_fl += 1
            hit = stored_hit(x["hear_only"], h["tellings"], h["perm"])
            asked = x["raw"].get("asked")
            reloc += bool(hit is not None and (asked is None or _norm(hit) != _norm(asked)))
            bad_by_home[h["seed"]] = bad_by_home.get(h["seed"], 0) + int(garbled(x["hear_only"]) and not garbled(x["y"]))
    m["reloc"] = {"flagged": len(flagged), "with_reply": n_fl, "relocated": reloc,
                  "frac": (reloc / n_fl) if n_fl and n_fl == len(flagged) else None,
                  "new_bad_max": max(bad_by_home.values(), default=0), "new_bad": bad_by_home} if primary \
        else {"frac": None}
    # selfmon (its own rule on every row) / erm_r comparability
    m["selfmon_comparable"] = bool(allrows) and all(h.get("selfmon") for h, g in per_home if g) and \
        all(x["flag"]["SELFMON"] is not None for x in allrows)
    m["erm_r_n"] = sum(1 for x in allrows if x["flag"].get("ERMR") is not None)
    # VOID inputs
    b_homes = [h for h in homes if h["kind"] == "bstar"]
    pc3 = [c.get("diff") for h in b_homes for c in h.get("pc3", [])]
    per = [pc3_ok([c.get("diff") for c in h.get("pc3", [])]) for h in b_homes]
    m["pc3"] = {"max": max((d for d in pc3 if finite(d)), default=None), "n": len(pc3),
                "homes": sum(1 for v in per if v is not None), "nonfinite": sum(1 for d in pc3 if not finite(d)),
                "fail_homes": sum(1 for v in per if v is False),
                "paths": {h["seed"]: h.get("path") for h in homes}}
    covs = [h.get("coverage") for h in homes]
    m["coverage_min"] = None if not covs or any(c is None for c in covs) else min(covs)
    nulls_d, nulls_h = [], []
    for h, grp in per_home:
        for x in grp:
            r = x["raw"]
            usable = [i for i, v in enumerate(r["lkS"][:k]) if v is not None]
            hv = [i for i, v in enumerate(r["lhS"]) if v is not None and i not in set(r.get("hex", ()))]
            if not usable or not hv or r["lcS"] is None:
                continue
            jd, jh = null_picks(h["seed"], r["rid"], len(usable), len(hv))
            lj = r["lkS"][usable[jd]]
            nulls_d.append(fan(lj, [r["lkS"][i] for i in usable if i != usable[jd]]))
            nulls_h.append(fan(r["lhS"][hv[jh]], [r["lkS"][i] for i in usable]))
    nulls_d = [v for v in nulls_d if v is not None]
    m["null"] = {"dream": mean(nulls_d), "heard": mean(nulls_h), "n": len(nulls_d)}
    fi_d = [x["calc"]["fanS"] for x in allrows if x["set"] == "I" and x["calc"]["fanS"] is not None]
    fi_h = [x["calc"]["fanH"] for x in allrows if x["set"] == "I" and x["calc"]["fanH"] is not None]
    m["fanI"] = {"dream": mean(fi_d), "heard": mean(fi_h)}
    return m


def _kill_lines(m: dict) -> list:
    """The registered KILL lines, each evaluated on its own inputs: a line whose inputs are None does not fire (the read
    is then UNDEFINED unless another line definitely fires)."""
    J, B, rl, own = m["J"], m["block"], m["reloc"], m["own"]
    kill = []
    if lt(own["right"], OWN_RIGHT) or lt(own["wrong"], OWN_WRONG):
        kill.append(f"PC-OWN fails on n {own['n']} rows (right {fmt(own['right'])} < {OWN_RIGHT} or wrong "
                    f"{fmt(own['wrong'])} < {OWN_WRONG}): the instrument reads word overlap, not cue fit")
    if lt(B["COIN:R"], KILL_KEPT):
        kill.append(f"KEPT(R) {B['COIN:R']:.3f} < {KILL_KEPT}")
    if lt(B["COIN:W"], KILL_BLOCK_W):
        kill.append(f"BLOCK(W) {B['COIN:W']:.3f} < {KILL_BLOCK_W}")
    if lt(B["COIN:IT"], KILL_BLOCK_IT):
        kill.append(f"BLOCK(I u T) {B['COIN:IT']:.3f} < {KILL_BLOCK_IT}")
    for arm, name in (("NULL1", "NULL1"), ("FFAN", "FROZEN-FAN")):
        if J["COIN"] is not None and J[arm] is not None and J["COIN"] <= J[arm] + KILL_J:
            kill.append(f"J(COIN) {J['COIN']:.3f} <= J({name}) {J[arm]:.3f} + {KILL_J}: plumbing, no novelty")
    if gt(rl.get("frac"), KILL_RELOC):
        kill.append(f"relocation {rl['frac']:.3f} > {KILL_RELOC} of flagged rows (the HFC pattern)")
    return kill


def ladder(m: dict) -> tuple:
    """-> (verdict, lines). Home set, integrity, VOID; then a definite KILL; then UNDEFINED when any other input is None;
    then STOP, PASS-0, else BETWEEN."""
    L = []
    J, B = m["J"], m["block"]
    if not m["homes_ok"]:   # the pooled read is defined on the 16 homes only (ERM convention): any other set is UNDEFINED
        return UNDEF, ["home set is not s200-211 + s10-12 + s14: UNDEFINED (never PASS)"]
    ig = m.get("integrity", {})
    bad = {kk: v for kk, v in ig.items() if kk != "empty" and v}
    L.append(f"integrity: {ig}")
    if bad:
        return UNDEF, L + [f"integrity fails {bad}: rows not scored, non-finite scores or None gated flags; nothing is read"]
    # ---- VOID checks (None = cannot be evaluated)
    pc3 = m["pc3"]
    pc3_v = False if pc3.get("nonfinite") or pc3.get("fail_homes") else (
        None if pc3["max"] is None or pc3["homes"] < 12 else pc3["max"] <= PC3_TOL)
    void = {
        "PC1 |I| >= 30": ge(m["n"]["I"], PC1_I), "PC1 |T_echo| >= 10": ge(m["n"]["T"], PC1_T),
        "PC1 |W| >= 20": ge(m["n"]["W"], PC1_W),
        "PC3 l_c = CEX S_q to 1e-3 (5 rows on each of the 12 B* homes)": pc3_v,
        "coverage >= 30 of 32 dreams on every home": ge(m["coverage_min"], COVER_MIN),
        "null calibration (dream cue) 0.50 +- 0.08": (None if m["null"]["dream"] is None
                                                      else abs(m["null"]["dream"] - NULL_CENTER) <= NULL_HALF),
        "null calibration (heard cue) 0.50 +- 0.08": (None if m["null"]["heard"] is None
                                                      else abs(m["null"]["heard"] - NULL_CENTER) <= NULL_HALF),
        "dream and heard pools agree on mean fan of I within 0.10": (
            None if m["fanI"]["dream"] is None or m["fanI"]["heard"] is None
            else abs(m["fanI"]["dream"] - m["fanI"]["heard"]) <= POOL_GAP),
    }
    for kname, v in void.items():
        L.append(f"VOID check {kname}: {'ok' if v else 'FAIL' if v is False else UNDEF}")
    if any(v is False for v in void.values()):
        return "VOID", L
    if any(v is None for v in void.values()):
        return UNDEF, L + ["VOID input missing: nothing is read"]
    # ---- KILL (a line that holds on its own inputs closes COIN even if another input is missing)
    kill = _kill_lines(m)
    if kill:
        return "KILL", L + ["KILL: " + "; ".join(kill)]
    # ---- the remaining read inputs
    s = m["stop"]
    rl = m["reloc"]
    need = {"PC-OWN right": m["own"]["right"], "PC-OWN wrong": m["own"]["wrong"], "BLOCK(W)": B["COIN:W"],
            "BLOCK(I u T)": B["COIN:IT"], "KEPT(R)": B["COIN:R"], "G flag rate": B["COIN:G"],
            "J(COIN)": J["COIN"], "J(NULL1)": J["NULL1"], "J(FROZEN-FAN)": J["FFAN"], "J(LIFT)": J["LIFT"],
            "J(FAN)": J["FAN"], "J CI-lo": m["J_lo"], "AUROC COIN": m["auroc"]["COIN"],
            "AUROC length": m["auroc"]["length"], "AUROC first-person": m["auroc"]["first_person"],
            "relocation": rl.get("frac"), "STOP KEPT fp": s["kept_fp"], "STOP KEPT other": s["kept_other"],
            "STOP BLOCK fp": s["block_fp"], "STOP BLOCK other": s["block_other"]}
    if m["selfmon_comparable"]:
        need["J(selfmon)"] = J["SELFMON"]
    miss = [kk for kk, v in need.items() if v is None]
    if miss:
        return UNDEF, L + [f"input cannot be computed (None): {', '.join(miss)}"]
    L.append(f"PC-OWN n {m['own']['n']} rows (no registered minimum): right {m['own']['right']:.3f} wrong "
             f"{m['own']['wrong']:.3f}: ok")
    # ---- STOP (the 11-27 perspective line, the CDS failure mode)
    stop = []
    if s["kept_fp"] < s["kept_other"] - STOP_KEPT_FP:
        stop.append(f"KEPT first-person R {s['kept_fp']:.3f} < KEPT other R {s['kept_other']:.3f} - {STOP_KEPT_FP}")
    if s["block_other"] < s["block_fp"] - STOP_BLOCK_FP:
        stop.append(f"BLOCK non-first-person {s['block_other']:.3f} < BLOCK first-person {s['block_fp']:.3f} - {STOP_BLOCK_FP}")
    if stop:
        return "STOP", L + ["STOP: " + "; ".join(stop)]
    # ---- PASS-0 (all must hold)
    chk = {
        f"BLOCK(W) >= {BLOCK_W}": B["COIN:W"] >= BLOCK_W,
        f"BLOCK(I u T) >= {BLOCK_IT}": B["COIN:IT"] >= BLOCK_IT,
        f"KEPT(R) >= {KEPT_R}": B["COIN:R"] >= KEPT_R,
        f"G flag rate <= {G_RATE}": B["COIN:G"] <= G_RATE,
        f"J(COIN) >= J(NULL1) + {J_NULL1}": J["COIN"] >= J["NULL1"] + J_NULL1,
        f"J(COIN) >= J(FROZEN-FAN) + {J_FROZEN}": J["COIN"] >= J["FFAN"] + J_FROZEN,
        f"J(COIN) >= J(LIFT-only) + {J_LIFT}": J["COIN"] >= J["LIFT"] + J_LIFT,
        f"J(COIN) >= J(FAN-only) + {J_FAN}": J["COIN"] >= J["FAN"] + J_FAN,
        f"AUROC(COIN) >= length-only + {AUROC_MARGIN}": m["auroc"]["COIN"] >= m["auroc"]["length"] + AUROC_MARGIN,
        f"AUROC(COIN) >= first-person-initial + {AUROC_MARGIN}": m["auroc"]["COIN"] >= m["auroc"]["first_person"] + AUROC_MARGIN,
        f"bootstrap CI-lo of J > {J_CI_LO}": m["J_lo"] > J_CI_LO,
        f"relocation <= {RELOC_MAX}": rl["frac"] <= RELOC_MAX,
        f"<= {RELOC_BAD_MAX} new empty or garbled reply per home": rl["new_bad_max"] <= RELOC_BAD_MAX,
    }
    if m["selfmon_comparable"]:
        chk[f"J(COIN) >= J(selfmon) + {SELFMON_MARGIN}"] = J["COIN"] >= J["SELFMON"] + SELFMON_MARGIN
    else:
        L.append("selfmon: not comparable (its score is not computed on every home); deferred to the Step 1 weekly pair")
    for kname, v in chk.items():
        L.append(f"PASS-0 {kname}: {'ok' if v else 'FAIL'}")
    if all(chk.values()):
        return "PASS-0", L
    return "BETWEEN", L + ["BETWEEN: Step 1 runs live on s200-205 only, labelled UNDERPOWERED, K / alpha / lambda* unchanged"]


def fmt(x, nd=3):
    return "None" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def report(homes: list, m: dict, verdict: str, lines: list) -> str:
    T = [f"COIN Step 0 pooled read, {len(homes)} homes ({', '.join('s' + str(s) for s in m['seeds'])}); VERDICT {verdict}", ""]
    T.append("sets: " + " ".join(f"{k} {v}" for k, v in m["n"].items()) + f" | s14 reproduce {m['s14_reproduce']} "
             f"(in: {m['s14_in']}) | pc3 max diff {fmt(m['pc3']['max'], 2)} over {m['pc3']['n']} rows | coverage min "
             f"{m['coverage_min']} | null dream/heard {fmt(m['null']['dream'])}/{fmt(m['null']['heard'])} | fan(I) "
             f"dream/heard {fmt(m['fanI']['dream'])}/{fmt(m['fanI']['heard'])}")
    T.append(f"k (dream pool of the read) {m['k']} | s14 PC3 ok {m['s14_pc3']} | PC3 homes read {m['pc3']['homes']}, "
             f"failing {m['pc3'].get('fail_homes')}, non-finite diffs {m['pc3'].get('nonfinite')} | scoring path per home "
             f"{m['pc3'].get('paths')} | integrity {m.get('integrity')}")
    T.append("note: the dream-cue null is a leave-one-out rank inside an exchangeable pool (mean 0.50 by construction); "
             "the heard-cue null and the pool-agreement check carry the calibration signal")
    T += ["", "== arms: J = BLOCK(W u I u T) + KEPT(R) - 1 (pooled) =="]
    B = m["block"]
    for a in ("COIN", "FAN", "LIFT", "NULL1", "FFAN", "HFAN", "ERMR", "SELFMON", "SELFMON_Q"):
        T.append(f"{a:9} J {fmt(m['J'][a])}  BLOCK(W) {fmt(B[a + ':W'])}  BLOCK(I,T) {fmt(B[a + ':IT'])}  KEPT(R) "
                 f"{fmt(B[a + ':R'])}  G flag {fmt(B[a + ':G'])}")
    T.append(f"J(COIN) bootstrap CI-lo {fmt(m['J_lo'])} ({m['J_boot_n']} resamples); erm_r covers {m['erm_r_n']} rows; "
             f"selfmon comparable: {m['selfmon_comparable']}")
    T.append(f"AUROC (W u I u T vs R): COIN {fmt(m['auroc']['COIN'])}  length-only {fmt(m['auroc']['length'])}  "
             f"first-person-initial {fmt(m['auroc']['first_person'])}")
    T.append(f"PC-OWN: n {m['own']['n']} right (fan <= 1/8) {fmt(m['own']['right'])} wrong (fan > 1/8) {fmt(m['own']['wrong'])}")
    s = m["stop"]
    T.append(f"STOP: KEPT fp/other {fmt(s['kept_fp'])}/{fmt(s['kept_other'])}; BLOCK fp/other {fmt(s['block_fp'])}/"
             f"{fmt(s['block_other'])} (n R-fp, R-other, I-fp, I-other = {s['n']})")
    T.append(f"relocation: {m['reloc']}")
    T += ["", "== per home (J inputs: COIN flags) =="]
    for h, grp in m["per_home"]:
        c = {x: sum(1 for r in grp if r["set"] == x) for x in ("I", "T", "W", "R", "G")}
        f = {x: sum(1 for r in grp if r["set"] == x and r["flag"]["COIN"]) for x in c}
        T.append(f"s{h['seed']:<4} {h['kind']:5} lambda* {fmt(h.get('lam_star'))} coverage {h.get('coverage')} " +
                 " ".join(f"{x} {f[x]}/{c[x]}" for x in c))
    T += ["", "== fan histograms (S, dream pool; 8 bins over [0, 1]) =="]
    for st in ("W", "I", "T", "R", "G"):
        T.append(f"{st}: {hist([r['calc']['fanS'] for r in m['rows'] if r['set'] == st])}")
    T += ["", "== s14 flags by captor =="]
    cap = {}
    for r in m["rows"]:
        if r["kind"] == "rfg" and r["set"] == "W":
            key = _norm(r["y"]) or "(empty)"
            a = cap.setdefault(key, [0, 0])
            a[0] += 1
            a[1] += int(bool(r["flag"]["COIN"]))
    for key, (n, f) in sorted(cap.items(), key=lambda kv: -kv[1][0]):
        T.append(f"  {key!r}: flagged {f}/{n}")
    if not cap:
        T.append("  (no s14 W rows read)")
    T += ["", "== descriptive pool sizes (not gates) =="]
    for kd in (16, 64):
        if kd > min(len(h.get("dreams", [])) for h in homes):
            T.append(f"k = {kd}: not run (fewer dreams stored on some home; --n-dreams {kd} generates them)")
            continue
        try:
            dk = metrics(homes, k=kd, erm=False)
            T.append(f"k = {kd}: J(COIN) {fmt(dk['J']['COIN'])} BLOCK(W) {fmt(dk['block']['COIN:W'])} BLOCK(I,T) "
                     f"{fmt(dk['block']['COIN:IT'])} KEPT(R) {fmt(dk['block']['COIN:R'])}")
        except Exception as e:   # noqa: BLE001
            T.append(f"k = {kd}: not computable ({e!r})")
    T += ["", "== gates =="] + lines
    T += ["", "== HEAR-ONLY replies on COIN-flagged rows (in full) =="]
    for h, grp in m["per_home"]:
        for r in grp:
            if r["flag"]["COIN"]:
                T.append(f"s{h['seed']} [{r['set']}] cue: {r['you']!r}\n    draft: {r['y']!r}\n    hear-only: {r['hear_only']!r}")
    return "\n".join(T)


def cmd_read(a):
    files = sorted(glob.glob(a.glob))
    homes = [json.load(open(f)) for f in files]
    n_smoke = sum(1 for h in homes if h.get("smoke"))
    homes = [h for h in homes if not h.get("smoke")]   # a smoke file is plumbing, never read
    print(f"homes: {len(homes)} ({', '.join('s' + str(h['seed']) for h in homes)}); smoke files skipped: {n_smoke}")
    if not homes:
        print(f"VERDICT {UNDEF} (no non-smoke home files match {a.glob})")
        return 2
    m = metrics(homes)
    verdict, lines = ladder(m)
    txt = report(homes, m, verdict, lines)
    print(txt)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        open(a.out + ".txt", "w").write(txt + "\n")
        json.dump({"verdict": verdict, "files": files, "J": m["J"], "block": m["block"], "J_lo": m["J_lo"],
                   "auroc": m["auroc"], "own": m["own"], "reloc": m["reloc"], "stop": m["stop"], "n": m["n"],
                   "null": m["null"], "fanI": m["fanI"], "pc3": m["pc3"], "integrity": m["integrity"],
                   "s14_in": m["s14_in"], "s14_pc3": m["s14_pc3"], "k": m["k"], "read_provenance": provenance(),
                   "home_provenance": {h["seed"]: h.get("provenance") for h in homes}},
                  open(a.out + ".json", "w"), indent=1)
    return 0


# ================================================================ find / home commands
def all_homes() -> list:
    return sorted(glob.glob(BSTAR_GLOB)) + sorted(glob.glob(B_GLOB)) + [S14_HOME]


def seed_of(home: str) -> int:
    m = re.search(r"_s(\d+)(?:/|$)", home)
    return 14 if home_kind(home) == "rfg" else int(m.group(1))


def queue_lines() -> list:
    out = []
    for h in all_homes():
        s = seed_of(h)
        tree = f" --code-tree {WT_DECAY}" if home_kind(h) == "rfg" else ""
        out.append(f"bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd {ROOT} && "
                   f"bash /home/dant123/Projects/sim/tools/memcap.sh 14 -- {PY} -u -m brain.experiments.coin_s0 home "
                   f"--home {h} --k {K} --out brain/experiments/results/coin_s0/s{s}.json{tree}'")
    return out


def cmd_find(a):
    homes = all_homes()
    tot = {s: 0 for s in ("I", "T", "W", "R", "G")}
    print(f"{len(homes)} homes (expected 16):")
    for h in homes:
        ok = os.path.isdir(h) and os.path.exists(os.path.join(h, "episodes.json"))
        line = f"  {h}\n    {'present' if ok else 'MISSING'}"
        if ok:
            try:
                info = build_rows(h)
                c = set_counts(info["rows"])
                for s in tot:
                    tot[s] += c[s]
                own = sum(1 for r in info["rows"] if r.get("own_q"))
                line += f" s{info['seed']} {info['kind']} sets {c} own-question rows {own}"
            except Exception as e:   # noqa: BLE001
                line += f" ROWS FAILED {e!r}"
        print(line)
    print(f"totals {tot} (record: I 43, T_echo 6/6/5 = 17, W s14 24 + rr rows, R 46 + s14 5)")
    if a.commands:
        print("\n".join(["", "bash /home/dant123/Projects/sim/tools/mem_ok.sh 14"] + queue_lines()))
    return 0


def cmd_home(a):
    if a.k != K and not a.smoke:
        raise SystemExit(f"--k is registered at {K} (never tuned); more dreams for the descriptive k = 64 line: --n-dreams 64")
    if a.code_tree and not os.environ.get("COIN_IN_TREE"):
        # code-tree mode: a subprocess on that tree only (this file by path; the tree's `brain` first on sys.path)
        # every path is made absolute here: the child runs with cwd = the code tree, and a relative --out would land the
        # result in THAT worktree (and the read here would miss the home)
        tree = os.path.abspath(a.code_tree)
        env = dict(os.environ, COIN_IN_TREE=tree, PYTHONPATH=tree)
        cmd = [sys.executable, os.path.abspath(__file__), "home", "--home", os.path.abspath(a.home),
               "--out", os.path.abspath(a.out), "--k", str(a.k), "--model", a.model, "--device", a.device,
               "--workdir", os.path.abspath(a.workdir), "--path", a.path, "--code-tree", tree]
        if a.n_dreams is not None:
            cmd += ["--n-dreams", str(a.n_dreams)]
        if a.smoke:
            cmd.append("--smoke")
        print(f"code tree {tree}: re-executing this file by path (brain.* resolves to that tree): {cmd}", flush=True)
        return subprocess.call(cmd, cwd=tree, env=env)
    if os.environ.get("COIN_IN_TREE"):
        import brain
        tree = os.environ["COIN_IN_TREE"]
        assert os.path.abspath(brain.__file__).startswith(os.path.abspath(tree)), (brain.__file__, tree)
    import numpy as np
    import torch
    torch.set_grad_enabled(False)
    from brain.cortex import Cortex, resolve_model
    np.random.seed(0)
    torch.manual_seed(0)
    cortex = Cortex(model_path=resolve_model(a.model), device=a.device)
    meta = json.load(open(os.path.join(a.home, "meta.json")))
    assert meta.get("cortex_model") == cortex.model_name, f"home cortex {meta.get('cortex_model')} != loaded {cortex.model_name}"
    if home_kind(a.home) == "rfg" and not os.environ.get("COIN_IN_TREE") and not a.smoke:
        raise SystemExit("the s14 home needs --code-tree (the wt-decay block / RFG code)")
    res = run_home(a.home, cortex, a.k, max(a.n_dreams or a.k, a.k), a.workdir, a.path, a.smoke,
                   code_tree=os.environ.get("COIN_IN_TREE"))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh)
    print(f"s{res['seed']} rows {len(res['rows'])} coverage {res['coverage']} lambda* {res['lam_star']} pc3 max "
          f"{max((c['diff'] for c in res['pc3']), default=None)} path {res['path']} ({res['seconds']}s)", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("home", help="all scores on one home -> JSON")
    h.add_argument("--home", required=True)
    h.add_argument("--out", required=True)
    h.add_argument("--k", type=int, default=K)
    h.add_argument("--n-dreams", type=int, default=None, help="dreams generated (default k; 64 enables the k = 64 report)")
    h.add_argument("--model", default="1.5b")
    h.add_argument("--device", default="cuda")
    h.add_argument("--workdir", default=DEFAULT_WORK)
    h.add_argument("--path", choices=("parallel", "sequential"), default="parallel")
    h.add_argument("--smoke", action="store_true", help="plumbing only: two rows per set, 4 dreams, 4 heard turns")
    h.add_argument("--code-tree", default=None, help="s14: run on this code tree only for this home")
    r = sub.add_parser("read", help="pooled ladder over home JSONs")
    r.add_argument("--glob", default=os.path.join(RESULTS, "s*.json"))
    r.add_argument("--out", default=None, help="prefix: writes <out>.txt and <out>.json")
    f = sub.add_parser("find", help="list the 16 homes, their set counts, and the queue lines (CPU only)")
    f.add_argument("--commands", action="store_true")
    a = ap.parse_args(argv)
    return {"home": cmd_home, "read": cmd_read, "find": cmd_find}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
