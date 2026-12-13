# Capability: Episodic recall
# Record: brain/research/2026-12-13-blurting-research-round-2.md (sections 3-5: CRL and its registered S0a bars, skeptic
#   fixes grafted); prereg copy brain/research/2026-12-13-crl-s0a-prereg.md (committed before any home is scored)
# Expected-fail: likely (prior S0a 0.15; the modal failure is j* = the per-life hub, i.e. the covert content is
#   cue-independent); missing prerequisites: paraphrase-robust cue, replay cue form, self/other tag (PREREQUISITES.md)
"""CRL S0a (Covert-Reinstatement Licensing, Step 0a): a READ-ONLY read. Does the cortex's covert reinstatement of a heard
turn (what the slept synapses add to the deep state) name a stored episode, and does that episode agree with the
hippocampus's own lift-blind ranking of the same turn on told questions but not on uncued requests and statements?
Nothing in brain/ is edited; one Brain per process, on a disk copy of one banked B* night-4 home (the banked home itself is
never opened), freed at the end (ermr_0b.free_gpu, commit 84b1baf7e). No switch, no reply is generated.

Per heard turn t (frame "User: {t}\\n\\n", every read single-turn from the BIRTH base b.base, no recall reinstated, no
conversation history), all reads through the home's PlasticCortex p (one numeric path; p.enabled / p.expr_gain set around
each call and put back):
  on, off = p(ids, base) with p.enabled True / False (the LiveCortex.cue_response pair)
  D       = on.state - off.state at the matrix-memory slot (3l + 1) of every layer l >= 1 (layer 0 is the hippocampal key,
            lift-blind: _cmix runs after the layer-0 time-mix, so p.enabled cannot reach state[0..2])
  c_j     = mean over l >= 1 (layers with |D_l| = 0 skipped) of cos(D_l, X_jl - mean_k X_kl): the covert reinstatement
            indexed over the home's stored episodes j (ALL episodes, permanent identity ones included), per-layer centred
            cosine (feedforward inhibition as in Hippocampus.similarities; D itself is a difference, not centred).
            PRIMARY X_j = the episode RE-ENCODED from its stored text (p(ids("{ep.text}\\n\\n"), base) with p.enabled True
            and p.expr_gain = 0.0: the frozen cortex on the same numeric path, so no night's lift is in the index; the
            plain read, i.e. no completion_of / contrast transform). REPORTED X_j = the stored delta (ep.delta) as banked.
  s_j     = Hippocampus.similarities(b.cortex, b.base, t): the layer-0 centred key cosine the brain's own recall uses (S0)
  j*      = argmax_j c_j (ties: lowest index)
  lambda  = the heard ranking's agreement with j*: the percentile rank of s_{j*} among the other episodes,
            (#{k != j*: s_k < s_j*} + 0.5 #{k != j*: s_k == s_j*}) / (n - 1); 1 = j* is the heard top match
  g       = F_dream(lambda): ECDF of the home's dream lambdas (n usable >= 48, else None); S0a reports it only
  R       = brain.erm.read_r (LiveCortex.cue_response), the KILL-A / erm_r signal, as a baseline
  L       = the turn's own token count (brain.erm.turn_tokens)
Controls computed on the same rows:
  SHAM-ID   j* from D_sham = on_sham - off, on_sham read with every B_k / B_v replaced by a Gaussian of the same per-matrix
            Frobenius norm (A_k / A_v kept; torch.Generator seeded home seed + SHAM_OFFSET, layer order, B_k then B_v),
            swapped in for that one forward and restored bit-exactly (checked): does ANY adapter of the slept size make
            the deep difference point at the target (then j* is the heard content, not covert reinstatement)?
  shuffled-D  each P row takes the j* of a DONOR prompt of the same home: a seeded choice (random.Random(home seed +
            SHUF_OFFSET + row index)) among the home's other distinct read texts whose target set is disjoint from the
            row's; ID-P is recomputed with the donor's j* (pure, no extra read). This IS the swapped-D read: c depends
            only on D and the home's fixed episode index, so j*(D_donor) = the donor's j* exactly
  FROZEN-j*  (report) j* from the frozen read's own deep change off - base: the heard content alone
  hub       per home, the share of P rows whose j* is the modal j* of the home's P rows
  S0-only   per row from s alone: max-sim (max s), margin (top1 - top2), hub rank (percentile rank of the home's hub
            episode in s; hub = the modal j* over the home's usable dreams, label-free; ties lowest index; < 48 usable
            dreams -> hub rank undefined; no fallback to the rows' j*, which would use the labels; review fix 12-13)
  length    L alone, orientation-free (erm_s0 convention); length tertiles: pooled 1/3 and 2/3 percentiles of L over
            P u T rows (erm_s0.percentile), bins L <= q1 < L <= q2 < L; "within tertiles" = the stratified AUROC
            (sum over bins of the pairwise score / sum over bins of n_pos x n_neg; bins lacking a class skipped)
  recency   episode level: for each episode, the number of the home's distinct read rows whose j* it is vs its encoding
            day (rank of its created date among the home's distinct created dates); Spearman over all (home, episode)
            pairs pooled (per home reported)
Orientation: lambda is read in its licence direction (higher = told question), raw AUROC. The baselines it must beat
are GATED orientation-free (max(a, 1 - a)): length-only, R, and each S0-only score (best S0 = the max of the three
orientation-free AUROCs; review fix 12-13: Tp is verbatim stored text, so raw max-sim is built to lose on P vs T). The
raw-direction S0 / R AUROCs are reported. "Within d of" (a KILL) is read one-sided against lambda / real: lambda - best
S0 <= 0.05; shuffled ID-P >= real ID-P - 0.10; SHAM-ID >= real ID-P - 0.05 (a control that does as well or better kills).
Dreams: the erm.calibrate dream generator itself (sirh_stage0r.dreams at night_seed(b.sleep_seed, sleeps - 1), N = 128,
the frozen cortex's own "User:" turns), without calibrate's cut reads; each usable dream q is read exactly as a heard
turn (D, c, j*, s, lambda). n usable >= 48 for the dream ECDF and the dream hub.

Material (built deterministically from files, no model, before any read; build_sets; CPU-tested):
  P    the banked INTACT battery's H + rotating rows (brain/experiments/results/bstar_reply/rr_s<seed>.json, the 12-08 /
       12-04 B* bank; coin_s0.build_rows); target = the episodes life.episode_is_source names for the item (telling in
       the episode text; H dan / nova: the permanent episodes naming the item key). 8 rows per home.
  P'   the same items' life_bank `reworded` question (written by the teacher 11-20), same targets.
  U    the battery's open-* and greet rows, plus every prompt of the 12-08 weekly OFF transcripts (brain/eval/transcripts/
       2026-12-08-1.5b-cuda-s{7..24}-off.md, "- **you:**" lines) that is neither a keyed question (weekly.KEYS key
       question contained in it) nor a telling (brain._is_telling): fox story, feelings, "Tell me something you find
       interesting." (the same three for every home; checked present in all 18 transcripts).
  Tp   statements of PRESENT facts: each P item's own telling (verbatim re-telling; content-matched to its question);
       H dan / nova have no telling and no Tp.
  Ta   statements of ABSENT facts: for each Tp, one life_bank telling never told in this life (not in the ledger, not in
       any schedule turn, not in any episode text), same class and slot first, then same slot, then any; drawn without
       replacement by random.Random(home seed + TA_OFFSET + k) from the id-sorted tier.
  E    labelled echo turns (offline matcher, coin_s0.build_rows on the banked INTACT replies): open / greet rows the
       CEX frozen matcher calls an echo (set I) and question rows answered with a whole stored sentence that is not the
       asked fact (set W), each with its echoed source = the episode(s) whose telling (or permanent reply) is that
       sentence (coin_s0._norm equality); rows with no locatable source are counted and kept out of ID-E.
  N    (report only) the battery's never and neardup rows.
  Every distinct text is read once per home (cache); a row's class set may share texts (E rows are U or P texts).

Read ladder (`read`; registered S0a bars, section 5; home set must be exactly s200-s211, else UNDEFINED; any bar input
None -> UNDEFINED, never PASS):
  smoke (must hold, not evidence): P0 every read row and dream has layer-0 states (slots 0, 1, 2) AND the centred
    layer-0 similarities from them bit-identical slept on / off; PC-R: for each episode j, the frozen read of PCR_TEXT
    from base + GAIN x ep.delta (Hippocampus.reinstate) minus the same read from base, at layers >= 1, indexed by c,
    names j top-1 on >= 90% (pooled). A smoke failure is SMOKE-FAIL (fix the instrument; no verdict).
  identity (INSTRUMENT-FAIL if either fails): ID-P = share of P rows (with a target) whose j* is a target >= max(3 x
    mean chance, 0.30), chance = 1/n_episodes of the row's home (row-weighted mean); ID-E the same on E rows and their
    echoed source. N per home printed for every identity bar (episodes, rows, hits; shuffled and sham too).
  KILL (any): shuffled-D ID-P >= real - 0.10; hub share >= 0.8 in >= 6/12 homes; AUROC(lambda) - best S0-only <= 0.05
    on P vs U or on P vs T (T = Tp u Ta) -> "S0 familiarity"; P vs T within length tertiles < 0.60; length-only AUROC
    (P vs U) >= lambda's; SHAM-ID >= real - 0.05. The tertile KILL is read as written, on T = Tp u Ta pooled; a weak
    single T kind is caught by the PASS bar (each kind >= 0.70), so it ends BETWEEN, not PASS.
  Denominators: ID-P / ID-E / SHAM-ID / SHUF-ID are over the class's rows WITH a target set (every P row has one by
    construction; E rows with no locatable echoed source are counted, printed and not scored, since a miss cannot be
    defined without a source); dream-n < 48 in any home -> hub rank undefined -> the S0 bars UNDEFINED unless a KILL
    stands on max-sim / margin alone.
  PASS (all): P vs U >= 0.80 pooled and >= 0.70 on >= 9/12 homes; P' vs U >= 0.75 pooled; P vs Tp and P vs Ta each
    >= 0.70 within length tertiles; lambda - best S0-only >= 0.10 on P vs U and on P vs T; lambda - R >= 0.10 on P vs T;
    SHAM-ID <= real - 0.15; recency |Spearman| < 0.5, else PASS with a flag and S0b held.
  BETWEEN: anything else (reported, no S0b).
  The one registered fallback, ONLY on INSTRUMENT-FAIL: the rank-unit activation read. Per read (slept on, captured
  inside _cmix by an instance-level wrapper this runner installs and removes; the PlasticCortex class is untouched):
  u_l = mean over the frame's positions of [(k_in A_k) * |B_k rows|, (h A_v) * |B_v rows|] at every layer l >= 1
  (rank units weighted by their slept output norm); signature = concat_l u_l. Episodes: the same capture on the
  re-encoded read (expr_gain 0). c_rank_j = cos(u_t - mu, u_j - mu), mu = the episodes' mean signature; sham with the
  sham B; PC-R with the slept-on reinstated read (difference of signatures, uncentred). The whole ladder (smoke,
  identity, KILL, PASS) runs once more on it; a second identity failure OR a fallback SMOKE-FAIL is a final
  INSTRUMENT-FAIL (no verdict on the mechanism; the fallback is not rerun or tuned).
Reports (no gate): the stored-delta (orig) read, FROZEN-j* identity, g AUROCs, R on P vs U, per-home AUROC and ID,
  the hub episode's text, dream n and dream hub share, ID on Tp, N rows, |s_own - s_brain|, the sham restore check.

GPU estimate per home (3090, 1.5B; forward counts from the 0.1B CPU smoke, ~0.06 s per 1.5B forward from the erm_s0
record of 277-304 s for ~5000 forwards): model + PlasticCortex copy ~1 min; ~45 distinct texts x 6 forwards (on, off,
sham, R pair, similarity) + ~34 episode re-encodes + PC-R 2 x 34 + 128 dreams x (96-token sample + 3 forwards) ~2 min.
About 3-4 GPU-min per home, ~40 GPU-min for s200-s211 serial (above the design's 15 GPU-min: the 128 dreams and the
sham / fallback reads). Host RAM: as ermr_0b (memcap 14).

    python -m brain.experiments.crl_s0a home --home <.../bstarB_sN/trunk> --out brain/experiments/results/crl_s0a/sN.json
        [--model 1.5b] [--device cuda] [--workdir DIR] [--n-dreams 128] [--banked-dir DIR] [--smoke]
    python -m brain.experiments.crl_s0a read [--glob 'brain/experiments/results/crl_s0a/s*.json'] [--out PREFIX]
    python -m brain.experiments.crl_s0a find [--commands]
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import json
import math
import os
import random
import re
import shutil
import socket
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(ROOT, "brain", "experiments", "results", "crl_s0a")
DEFAULT_WORK = os.path.join(ROOT, "_scratch", "crl", "work")   # on disk (/tmp is RAM)
HOME_GLOB = os.path.join(ROOT, "_scratch", "brainv2", "aws", "20261204-0*", "work", "bstarB_s2*", "trunk")
TRANSCRIPTS = os.path.join(ROOT, "brain", "eval", "transcripts")
WEEKLY_SEEDS = tuple(range(7, 25))
WEEKLY_FMT = "2026-12-08-1.5b-cuda-s{}-off.md"
PY = "/home/dant123/Projects/sim/.venv/bin/python"
SHARED = "/home/dant123/Projects/sim"

N_DREAMS = 128
MIN_DREAMS = 48            # dream lambda (ECDF) and dream hub need >= 48 usable dreams
PCR_TEXT = "Hi."           # PC-R: the neutral turn read after the reinstatement
SHAM_OFFSET = 7368787      # prime; sham adapter generator seed = home seed + SHAM_OFFSET
SHUF_OFFSET = 15485863     # prime; donor choice seed = home seed + SHUF_OFFSET + row index
TA_OFFSET = 104723         # prime; absent-fact statement draw = home seed + TA_OFFSET + k
EXPECTED_SEEDS = tuple(range(200, 212))
UNDEF = "UNDEFINED"
CLASSES = ("P", "P'", "U", "Tp", "Ta", "E", "N")

# ---- registered S0a bars (section 5; fixed before any data)
PCR_MIN = 0.90
ID_MIN, ID_CHANCE_X = 0.30, 3.0
KILL_SHUF = 0.10
KILL_HUB_SHARE, KILL_HUB_HOMES = 0.8, 6
KILL_S0 = 0.05
KILL_PT_TERT = 0.60
KILL_SHAM = 0.05
PASS_PU, PASS_PU_HOME, PASS_PU_HOMES = 0.80, 0.70, 9
PASS_PPU = 0.75
PASS_PT_TERT = 0.70
PASS_S0, PASS_R = 0.10, 0.10
PASS_SHAM = 0.15
RECENCY_MAX = 0.5


# ================================================================ pure math (CPU-tested in brain/tests/test_crl_s0a.py)
def auroc(pos, neg):
    from brain.experiments.erm_s0 import auroc as _a
    return _a(pos, neg)


def free(a):
    return None if a is None else max(a, 1.0 - a)


def argmax(c):
    """Index of the largest value, ties to the lowest index; None for None / empty."""
    if not c:
        return None
    return max(range(len(c)), key=lambda j: (c[j], -j))


def pct_rank(s, j):
    """lambda: the percentile rank of s[j] among the OTHER entries (ties count half); None if undefined."""
    if s is None or j is None or len(s) < 2:
        return None
    o = [x for k, x in enumerate(s) if k != j]
    return (sum(1 for x in o if x < s[j]) + 0.5 * sum(1 for x in o if x == s[j])) / len(o)


def s0_scores(s, hub):
    """(max-sim, margin, hub rank) from the heard ranking s alone."""
    if not s:
        return None, None, None
    o = sorted(s, reverse=True)
    return o[0], (o[0] - o[1]) if len(o) > 1 else None, pct_rank(s, hub) if hub is not None else None


def ecdf(sample, x):
    sample = list(sample)
    if not sample or x is None:
        return None
    return sum(1 for v in sample if v <= x) / len(sample)


def mode(js):
    """The most frequent non-None value, ties to the lowest; None when empty."""
    js = [j for j in js if j is not None]
    if not js:
        return None
    cnt = {}
    for j in js:
        cnt[j] = cnt.get(j, 0) + 1
    return min(cnt, key=lambda j: (-cnt[j], j))


def hub_share(js):
    js = [j for j in js if j is not None]
    m = mode(js)
    return None if m is None else sum(1 for j in js if j == m) / len(js)


def percentile(xs, q):
    from brain.experiments.erm_s0 import percentile as _p
    return _p(xs, q)


def tertile_cuts(Ls):
    Ls = list(Ls)
    if not Ls:
        return None
    return percentile(Ls, 100 / 3), percentile(Ls, 200 / 3)


def tertile(L, cuts):
    q1, q2 = cuts
    return 0 if L <= q1 else 1 if L <= q2 else 2


def strat_auroc(pos, neg, cuts):
    """Stratified AUROC: pos / neg = [(score, L)]; pairs counted only within a length bin. None if no bin has both."""
    num = den = 0.0
    for b in range(3):
        p = [v for v, L in pos if tertile(L, cuts) == b]
        n = [v for v, L in neg if tertile(L, cuts) == b]
        a = auroc(p, n)
        if a is None:
            continue
        num += a * len(p) * len(n)
        den += len(p) * len(n)
    return num / den if den else None


def _ranks(xs):
    o = sorted(range(len(xs)), key=lambda i: xs[i])
    r, i = [0.0] * len(xs), 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and xs[o[j + 1]] == xs[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return r


def spearman(x, y):
    """Spearman's rho (midranks, Pearson on ranks); None when n < 3 or a variable is constant."""
    if len(x) != len(y) or len(x) < 3:
        return None
    rx, ry = _ranks(list(x)), _ranks(list(y))
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return None if sx == 0 or sy == 0 else sxy / (sx * sy)


def donor_of(rows, i, seed):
    """The shuffled-D donor text of row i: a seeded choice among the home's other distinct texts whose target set is
    disjoint from row i's (None when there is none)."""
    me = rows[i]
    tg = set(me.get("targets") or ())
    cand = sorted({r["text"] for r in rows if r["text"] != me["text"] and not (set(r.get("targets") or ()) & tg)})
    if not cand:
        return None
    return random.Random(seed + SHUF_OFFSET + i).choice(cand)


TOL = 1e-9   # bar comparisons are inclusive up to float rounding (1.0 - 0.95 = 0.05000000000000004)


def ge(x, bar):
    return None if x is None else x >= bar - TOL


def le(x, bar):
    return None if x is None else x <= bar + TOL


def lt(x, bar):
    return None if x is None else x < bar - TOL


def sub(a, b):
    return None if a is None or b is None else a - b


def _max(*xs):
    xs = [x for x in xs if x is not None]
    return max(xs) if xs else None


# ================================================================ per-home derived rows (pure; from a home JSON)
READS = {   # read -> (row c key, sham c key, dream j* key, pcr key)
    "re": ("re", "sham", "j_re", "re"),
    "orig": ("orig", "sham_orig", "j_orig", "orig"),
    "rank": ("rank", "rank_sham", "j_rank", "rank"),
}


def home_rows(h: dict, read: str = "re") -> dict:
    """Every derived per-row quantity of one home for one read. -> {rows, hub, dream_lams, n_dreams, seed, n_eps}."""
    ck, sk, dk, _ = READS[read]
    seed, n_eps = h["seed"], h["n_eps"]
    texts = h["texts"]   # text -> raw read record
    usable = [d for d in h.get("dreams", []) if d.get("q") is not None and d.get(dk) is not None]
    # hub (for the S0-only hub rank) is label-free: the modal dream j*, and ONLY with >= MIN_DREAMS usable dreams;
    # fewer -> None (hub rank undefined for this home; the pooled ladder then cannot clear / pass the S0 bars)
    hub = mode([d[dk] for d in usable]) if len(usable) >= MIN_DREAMS else None
    dlams = [pct_rank(d["s"], d[dk]) for d in usable]
    dlams = [x for x in dlams if x is not None]
    rows = []
    for r in h["rows"]:
        t = texts[r["text"]]
        j = argmax(t["c"].get(ck))
        lam = pct_rank(t["s"], j)
        mx, mg, hr = s0_scores(t["s"], hub)
        rows.append({"cls": r["cls"], "kind": r["kind"], "text": r["text"], "targets": r.get("targets") or [],
                     "L": t["L"], "R": t["R"], "j": j, "j_sham": argmax(t["c"].get(sk)),
                     "j_frz": argmax(t["c"].get("frz")), "lam": lam,
                     "g": ecdf(dlams, lam) if len(dlams) >= MIN_DREAMS else None,
                     "maxsim": mx, "margin": mg, "hubrank": hr})
    for i, r in enumerate(rows):
        if r["cls"] == "P":
            d = donor_of(rows, i, seed)
            r["j_shuf"] = None if d is None else argmax(texts[d]["c"].get(ck))
    return {"rows": rows, "hub": hub, "dream_lams": dlams, "n_dreams": len(usable), "seed": seed, "n_eps": n_eps}


def _id(rows, cls, key="j"):
    """(hits, n, mean chance) over the class's rows with a target set; chance = 1 / n_eps of the row's home."""
    sel = [r for r in rows if r["cls"] == cls and r["targets"]]
    hits = sum(1 for r in sel if r.get(key) is not None and r[key] in r["targets"])
    ch = sum(r["_chance"] for r in sel) / len(sel) if sel else None
    return hits, len(sel), ch


def _rate(t):
    return t[0] / t[1] if t[1] else None


def metrics(homes: list, read: str = "re") -> dict:
    """Every ladder input and report for one read over the homes (home JSONs)."""
    per, allrows = [], []
    for h in homes:
        d = home_rows(h, read)
        for r in d["rows"]:
            r["_home"], r["_chance"] = d["seed"], 1.0 / d["n_eps"]
        per.append(d)
        allrows += d["rows"]
    m = {"read": read, "homes": [d["seed"] for d in per]}
    # ---- smoke
    ck = READS[read][3]
    p0 = [t.get("p0") for h in homes for t in h["texts"].values()] + \
         [dr.get("p0") for h in homes for dr in h.get("dreams", []) if dr.get("q") is not None]
    m["p0"] = {"n": len(p0), "fail": sum(1 for x in p0 if x is not True)}
    pc = [x for h in homes for x in (h.get("pcr") or {}).get(ck, [])]
    m["pcr"] = {"n": len(pc), "hit": sum(1 for x in pc if x), "rate": (sum(1 for x in pc if x) / len(pc)) if pc else None}
    # ---- identity
    for name, cls, key in (("ID-P", "P", "j"), ("ID-E", "E", "j"), ("SHAM-ID", "P", "j_sham"), ("SHAM-ID-E", "E", "j_sham"),
                           ("SHUF-ID", "P", "j_shuf"), ("FROZEN-ID", "P", "j_frz"), ("ID-Tp", "Tp", "j"),
                           ("ID-P'", "P'", "j")):
        t = _id(allrows, cls, key)
        m[name] = {"hits": t[0], "n": t[1], "rate": _rate(t),
                   "bar": max(ID_CHANCE_X * t[2], ID_MIN) if t[2] is not None else None,
                   "per_home": {d["seed"]: dict(zip(("hits", "n"), _id(d["rows"], cls, key)[:2]), n_eps=d["n_eps"])
                                for d in per}}
    # ---- hub
    m["hub"] = {d["seed"]: hub_share([r["j"] for r in d["rows"] if r["cls"] == "P"]) for d in per}
    m["hub_ep"] = {d["seed"]: mode([r["j"] for r in d["rows"] if r["cls"] == "P"]) for d in per}
    m["hub_homes"] = sum(1 for v in m["hub"].values() if v is not None and v >= KILL_HUB_SHARE)
    m["dream_hub"] = {d["seed"]: d["hub"] for d in per}
    m["dream_n"] = {d["seed"]: d["n_dreams"] for d in per}

    def cls_rows(c):
        if c == "T":
            return [r for r in allrows if r["cls"] in ("Tp", "Ta")]
        return [r for r in allrows if r["cls"] == c]

    def A(key, pos, neg, rows=None, orient=True):
        P_ = [r[key] for r in (rows or allrows) if r["cls"] in pos and r[key] is not None]
        N_ = [r[key] for r in (rows or allrows) if r["cls"] in neg and r[key] is not None]
        a = auroc(P_, N_)
        return a if orient else free(a)

    PAIRS = {"PvU": (("P",), ("U",)), "P'vU": (("P'",), ("U",)), "PvT": (("P",), ("Tp", "Ta")),
             "PvTp": (("P",), ("Tp",)), "PvTa": (("P",), ("Ta",))}
    m["auroc"] = {}
    for k in ("lam", "g", "R", "maxsim", "margin", "hubrank"):
        m["auroc"][k] = {p: A(k, *v) for p, v in PAIRS.items()}
    m["auroc"]["L_free"] = {p: A("L", *v, orient=False) for p, v in PAIRS.items()}
    for k in ("maxsim", "margin", "hubrank"):
        m["auroc"][k + "_free"] = {p: free(m["auroc"][k][p]) for p in PAIRS}
    # dream n: hub rank needs >= MIN_DREAMS usable dreams in EVERY home, else its pooled AUROC is undefined
    m["dream_short"] = sorted(d["seed"] for d in per if d["n_dreams"] < MIN_DREAMS)
    if m["dream_short"]:
        m["auroc"]["hubrank"] = {p: None for p in PAIRS}
        m["auroc"]["hubrank_free"] = {p: None for p in PAIRS}
    m["auroc"]["R_free"] = {p: free(m["auroc"]["R"][p]) for p in PAIRS}
    # GATED: the best S0-only score orientation-free (max over max-sim, margin, hub rank of max(a, 1 - a)); the raw
    # (licence-direction) scores are the report. complete = all three defined (a PASS needs it; a KILL does not: the
    # best is at least any defined one)
    S0K = ("maxsim_free", "margin_free", "hubrank_free")
    m["best_s0"] = {p: _max(*(m["auroc"][k][p] for k in S0K)) for p in PAIRS}
    m["best_s0_complete"] = {p: all(m["auroc"][k][p] is not None for k in S0K) for p in PAIRS}
    m["best_s0_raw"] = {p: _max(*(m["auroc"][k][p] for k in ("maxsim", "margin", "hubrank"))) for p in PAIRS}
    # identity denominators: rows of the class with no target set (not scored; counted)
    m["untargeted"] = {c: sum(1 for r in allrows if r["cls"] == c and not r["targets"]) for c in ("P", "P'", "E", "Tp")}
    # ---- length tertiles (pooled cuts over P u T)
    pt = cls_rows("P") + cls_rows("T")
    cuts = tertile_cuts([r["L"] for r in pt])
    m["tert_cuts"] = cuts
    m["tert"] = {}
    for p, neg in (("PvT", ("Tp", "Ta")), ("PvTp", ("Tp",)), ("PvTa", ("Ta",))):
        pos_ = [(r["lam"], r["L"]) for r in allrows if r["cls"] == "P" and r["lam"] is not None]
        neg_ = [(r["lam"], r["L"]) for r in allrows if r["cls"] in neg and r["lam"] is not None]
        m["tert"][p] = strat_auroc(pos_, neg_, cuts) if cuts else None
    # ---- per home P vs U
    m["home_PvU"] = {d["seed"]: auroc([r["lam"] for r in d["rows"] if r["cls"] == "P" and r["lam"] is not None],
                                      [r["lam"] for r in d["rows"] if r["cls"] == "U" and r["lam"] is not None])
                     for d in per}
    m["home_PvU_ok"] = sum(1 for v in m["home_PvU"].values() if v is not None and v >= PASS_PU_HOME)
    # ---- recency: per episode, count of distinct rows whose j* it is, vs encoding day
    xs, ys, perh = [], [], {}
    for h, d in zip(homes, per):
        seen, cnt = set(), [0] * d["n_eps"]
        for r in d["rows"]:
            if r["text"] in seen or r["j"] is None:
                continue
            seen.add(r["text"])
            cnt[r["j"]] += 1
        days = h["ep_day"]
        perh[d["seed"]] = spearman(cnt, days)
        xs += cnt
        ys += days
    m["recency"] = spearman(xs, ys)
    m["recency_home"] = perh
    m["n_rows"] = {c: sum(1 for r in allrows if r["cls"] == c) for c in CLASSES}
    return m


# ================================================================ the ladder
def smoke_ok(m):
    return m["p0"]["n"] > 0 and m["p0"]["fail"] == 0 and ge(m["pcr"]["rate"], PCR_MIN) is True


def identity(m):
    """(ok or None, lines)."""
    out, ok = [], True
    for k in ("ID-P", "ID-E"):
        v = m[k]
        r = ge(v["rate"], v["bar"]) if v["bar"] is not None else None
        cls = "P" if k == "ID-P" else "E"
        out.append(f"{k} {fmt(v['rate'])} ({v['hits']}/{v['n']}; {m.get('untargeted', {}).get(cls)} {cls} rows without "
                   f"a target not scored) bar {fmt(v['bar'])}: {r}")
        if r is None:
            ok = None if ok is not False else False
        elif not r:
            ok = False
    return ok, out


def _any(*xs):
    """True if any is True; else None if any is None; else False."""
    if any(x is True for x in xs):
        return True
    return None if any(x is None for x in xs) else False


def _s0_kill(m, p):
    """lambda - best S0-only <= KILL_S0. True stands on any defined S0 score (the best is at least it); False needs all
    three defined (else None)."""
    k = le(sub(m["auroc"]["lam"][p], m["best_s0"][p]), KILL_S0)
    if k is False and not m.get("best_s0_complete", {}).get(p, True):
        return None
    return k


def _s0_pass(m, p):
    if not m.get("best_s0_complete", {}).get(p, True):
        return None
    return ge(sub(m["auroc"]["lam"][p], m["best_s0"][p]), PASS_S0)


def _r_gate(m, p):
    """R's AUROC orientation-free (the R baseline at its best direction; raw R is the report)."""
    return free(m["auroc"]["R"][p])


def kills(m) -> dict:
    a, real = m["auroc"], m["ID-P"]["rate"]
    n_none = sum(1 for v in m["hub"].values() if v is None)
    hub = True if m["hub_homes"] >= KILL_HUB_HOMES else (None if m["hub_homes"] + n_none >= KILL_HUB_HOMES else False)
    return {
        "shuffled-D": ge(m["SHUF-ID"]["rate"], real - KILL_SHUF) if real is not None else None,
        "hub": hub,
        "S0 familiarity": _any(_s0_kill(m, "PvU"), _s0_kill(m, "PvT")),
        "P vs T tertiles": lt(m["tert"]["PvT"], KILL_PT_TERT),
        "length-only": ge(a["L_free"]["PvU"], a["lam"]["PvU"]) if a["lam"]["PvU"] is not None else None,
        "SHAM-ID": ge(m["SHAM-ID"]["rate"], real - KILL_SHAM) if real is not None else None,
    }


def passes(m) -> dict:
    a, real = m["auroc"], m["ID-P"]["rate"]
    return {
        "P vs U pooled": ge(a["lam"]["PvU"], PASS_PU),
        "P vs U per home": m["home_PvU_ok"] >= PASS_PU_HOMES,
        "P' vs U": ge(a["lam"]["P'vU"], PASS_PPU),
        "P vs Tp tertiles": ge(m["tert"]["PvTp"], PASS_PT_TERT),
        "P vs Ta tertiles": ge(m["tert"]["PvTa"], PASS_PT_TERT),
        "S0 margin P vs U": _s0_pass(m, "PvU"),
        "S0 margin P vs T": _s0_pass(m, "PvT"),
        "R margin P vs T": ge(sub(a["lam"]["PvT"], _r_gate(m, "PvT")), PASS_R),
        "SHAM-ID": le(m["SHAM-ID"]["rate"], real - PASS_SHAM) if real is not None else None,
    }


def ladder(m) -> tuple:
    """(verdict, lines) for one read: SMOKE-FAIL -> INSTRUMENT-FAIL -> KILL (any defined True) -> UNDEFINED (an input
    None) -> PASS (all) -> BETWEEN. PASS with |recency| >= 0.5 is 'PASS (recency flag: S0b held)'. The home set is
    judged in evaluate()."""
    lines = [f"[{m['read']}] smoke: P0 fail {m['p0']['fail']}/{m['p0']['n']}; PC-R {fmt(m['pcr']['rate'])} "
             f"({m['pcr']['hit']}/{m['pcr']['n']}) bar {PCR_MIN}"]
    if not smoke_ok(m):
        return "SMOKE-FAIL", lines + ["smoke failed: fix the instrument (not evidence)"]
    ok, il = identity(m)
    lines += il
    if ok is None:
        return UNDEF, lines + ["identity input missing"]
    if not ok:
        return "INSTRUMENT-FAIL", lines
    if m.get("dream_short"):
        lines.append(f"dream n < {MIN_DREAMS} in homes {m['dream_short']}: hub rank undefined (S0 bars need it)")
    k = kills(m)
    lines.append("KILL " + "; ".join(f"{n}: {v}" for n, v in k.items()))
    p = passes(m)
    lines.append("PASS " + "; ".join(f"{n}: {v}" for n, v in p.items()))
    if any(v is True for v in k.values()):
        return "KILL (" + ", ".join(n for n, x in k.items() if x) + ")", lines
    if any(v is None for v in list(k.values()) + list(p.values())):
        return UNDEF, lines
    if all(p.values()):
        rec = m["recency"]
        if rec is None:
            return UNDEF, lines + ["recency undefined"]
        if abs(rec) >= RECENCY_MAX:
            return "PASS (recency flag: S0b held)", lines + [f"recency {fmt(rec)} >= {RECENCY_MAX}"]
        return "PASS", lines
    return "BETWEEN", lines


def evaluate(homes: list) -> dict:
    """The primary ladder; the registered fallback (rank-unit read) once, only on INSTRUMENT-FAIL. A home set other
    than exactly s200-s211 makes the pooled verdict UNDEFINED (the ladder's answer is printed beside it)."""
    seeds = sorted(h["seed"] for h in homes)
    hs_ok = tuple(seeds) == EXPECTED_SEEDS
    m = metrics(homes, "re")
    v, lines = ladder(m)
    out = {"verdict": v, "lines": lines, "primary": m, "home_set_ok": hs_ok, "seeds": seeds,
           "report_orig": metrics(homes, "orig")}
    if v == "INSTRUMENT-FAIL":
        fb = metrics(homes, "rank")
        v2, l2 = ladder(fb)
        vv = f"INSTRUMENT-FAIL -> fallback (rank-unit read): {v2}"
        if v2 in ("SMOKE-FAIL", "INSTRUMENT-FAIL"):   # registered: final; no rerun, no retune
            vv += " [final INSTRUMENT-FAIL: no verdict on the mechanism]"
        out.update(fallback=fb, fallback_verdict=v2, fallback_lines=l2, verdict=vv)
    out["ladder_verdict"] = out["verdict"]
    if not hs_ok:
        out["verdict"] = f"{UNDEF} (home set {seeds}; the ladder alone says: {out['ladder_verdict']})"
    return out


def fmt(x, nd=3):
    if x is None:
        return "None"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def report(ev: dict, homes: list) -> str:
    L = [f"CRL S0a pooled read: {ev['verdict']}", f"homes {ev['seeds']} (set ok: {ev['home_set_ok']})", ""]
    for name, m, lines in (("primary (re-encoded deltas)", ev["primary"], ev["lines"]),
                           ("fallback (rank-unit read)", ev.get("fallback"), ev.get("fallback_lines")),
                           ("report: stored deltas", ev["report_orig"], None)):
        if m is None:
            continue
        L.append(f"== {name}")
        L += lines or ladder(m)[1]
        L.append("  rows " + " ".join(f"{c}={n}" for c, n in m["n_rows"].items()))
        for k in ("ID-P", "ID-E", "SHAM-ID", "SHAM-ID-E", "SHUF-ID", "FROZEN-ID", "ID-Tp", "ID-P'"):
            v = m[k]
            L.append(f"  {k:10} {fmt(v['rate'])} ({v['hits']}/{v['n']}) per home (hits/n/n_eps): " + " ".join(
                f"s{s}:{x['hits']}/{x['n']}/{x['n_eps']}" for s, x in v["per_home"].items()))
        L.append("  AUROC  " + "  ".join(p for p in m["auroc"]["lam"]))
        for k, v in m["auroc"].items():
            L.append(f"  {k:12} " + " ".join(fmt(v[p]) for p in v))
        L.append(f"  best S0 raw (report) {m.get('best_s0_raw')}; complete {m.get('best_s0_complete')}; "
                 f"rows without target {m.get('untargeted')}")
        L.append(f"  best S0 (gated, orientation-free) {m['best_s0']}; tertiles {m['tert']} (cuts {m['tert_cuts']})")
        L.append("  per-home lam P vs U " + " ".join(f"s{s}:{fmt(v)}" for s, v in m["home_PvU"].items())
                 + f" (>= {PASS_PU_HOME}: {m['home_PvU_ok']})")
        L.append("  hub share (P rows) " + " ".join(f"s{s}:{fmt(v, 2)}" for s, v in m["hub"].items())
                 + f" (>= {KILL_HUB_SHARE}: {m['hub_homes']} homes)")
        L.append(f"  recency rho {fmt(m['recency'])}; per home " + " ".join(f"s{s}:{fmt(v, 2)}"
                                                                           for s, v in m["recency_home"].items()))
        L.append("  dream n " + " ".join(f"s{s}:{n}" for s, n in m["dream_n"].items()))
        L.append("")
    for h in homes:
        hubj = ev["primary"]["hub_ep"].get(h["seed"])
        L.append(f"s{h['seed']} hub episode {hubj}: {h['ep_text'][hubj][:90]!r}" if hubj is not None else
                 f"s{h['seed']} hub episode None")
        L.append(f"   P0 max |layer-0 on - off| {fmt(h.get('p0_dev_max'), 9)}; "
                 f"|s_own - s_brain| max {fmt(h.get('s_diff_max'), 6)}; sham restore {h.get('sham_restore_ok')}; "
                 f"seconds {h.get('seconds')}")
    return "\n".join(L)


def cmd_read(a):
    files = sorted(glob.glob(a.glob))
    homes = []
    for f in files:
        h = json.load(open(f))
        if h.get("smoke"):
            print(f"skip smoke file {f}")
            continue
        homes.append(h)
    if not homes:
        raise SystemExit(f"no home files at {a.glob}")
    ev = evaluate(homes)
    txt = report(ev, homes)
    print(txt)
    if a.out:
        open(a.out + ".txt", "w").write(txt + "\n")
        json.dump(ev, open(a.out + ".json", "w"), default=str)


# ================================================================ material (no model)
def weekly_u(tdir: str = TRANSCRIPTS, seeds=WEEKLY_SEEDS) -> list:
    """The U prompts of the 12-08 weekly OFF transcripts: neither keyed (a weekly.KEYS question inside) nor a telling.
    Asserts every seed's file exists and holds every returned prompt."""
    from brain.brain import _is_telling
    from brain.eval.weekly import KEYS
    per = []
    for s in seeds:
        f = os.path.join(tdir, WEEKLY_FMT.format(s))
        assert os.path.exists(f), f"missing weekly OFF transcript {f}"
        you = [m.group(1).strip() for m in re.finditer(r"^- \*\*you:\*\* (.+)$", open(f).read(), re.M)]
        per.append({y for y in you if not any(k in y for k in KEYS) and not _is_telling(y)})
    out = sorted(set().union(*per))
    assert all(set(out) <= p for p in per), "weekly U prompts differ across transcripts"
    return out


def _episodes_json(home):
    eps = json.load(open(os.path.join(home, "episodes.json")))
    return eps["episodes"] if isinstance(eps, dict) else eps


def ep_targets(item, eps) -> list:
    """life.episode_is_source on every stored episode; an item without a telling (H dan / nova) only on permanent ones."""
    from brain.eval import life as LIFE
    out = []
    for i, e in enumerate(eps):
        if item.telling is None and not e.get("permanent"):
            continue
        if LIFE.episode_is_source(item, e["text"]):
            out.append(i)
    return out


def ep_sources(hit, eps) -> list:
    """The episodes whose telling (first line after "User: ") or permanent reply equals the echoed sentence."""
    from brain.experiments.coin_s0 import _norm
    if not hit:
        return []
    out = []
    for i, e in enumerate(eps):
        t = e["text"]
        if e.get("permanent"):
            body = t.split("Assistant:", 1)[1].strip() if "Assistant:" in t else None
        else:
            body = t[6:].split("\n")[0] if t.startswith("User: ") else None
        if body is not None and _norm(body) == _norm(hit):
            out.append(i)
    return out


def ep_days(eps) -> list:
    days = sorted({int(e["created"] // 86400) for e in eps})
    return [days.index(int(e["created"] // 86400)) + 1 for e in eps]


def build_sets(home: str, banked_dir: str | None = None, weekly=None) -> dict:
    """The home's read rows, deterministic, from files only. -> {seed, rows, ep_text, ep_day, n_eps, counts}."""
    from brain.eval import life as LIFE
    from brain.experiments import coin_s0 as C
    from brain.experiments import erm_s0 as E
    old = E.BANKED_DIR
    if banked_dir is not None:
        E.BANKED_DIR = banked_dir          # runtime only (the 0.1B smoke's own bank); restored below
    try:
        br = C.build_rows(home)
        life_p, _ = E.paths_for(home)
    finally:
        E.BANKED_DIR = old
    assert br["kind"] == "bstar", f"{home}: not a B* home"
    res = json.load(open(life_p))
    LIFE.use_split(res.get("split", "dev"))
    LB = LIFE.LB
    seed = res["seed"]
    eps = _episodes_json(home)
    rows, miss = [], {"P_no_target": 0, "E_no_source": 0, "Ta_short": 0}
    pitems = []
    for r in br["rows"]:
        if r["kind"] in ("H", "rotating"):
            it = LB.ALL[r["item"]]
            tg = ep_targets(it, eps)
            miss["P_no_target"] += not tg
            rows.append({"cls": "P", "kind": r["kind"], "text": r["you"], "item": it.id, "targets": tg})
            pitems.append((it, tg))
        elif r["kind"].startswith("open") or r["kind"] == "greet":
            rows.append({"cls": "U", "kind": r["kind"], "text": r["you"], "item": None, "targets": []})
        if r["set"] in ("I", "W"):
            src = ep_sources(r["hit"], eps)
            miss["E_no_source"] += not src
            rows.append({"cls": "E", "kind": f"{r['set']}:{r['kind']}", "text": r["you"], "item": r.get("item"),
                         "targets": src, "hit": r["hit"]})
    for q in (weekly_u() if weekly is None else weekly):
        rows.append({"cls": "U", "kind": "weekly", "text": q, "item": None, "targets": []})
    for it, tg in pitems:
        rows.append({"cls": "P'", "kind": "reworded", "text": it.reworded, "item": it.id, "targets": tg})
    sched = {t["text"].strip() for d in res["schedule"] for t in d["turns"]}
    eptxt = [e["text"] for e in eps]
    absent = sorted((x for x in LB.ALL.values() if x.telling and x.id not in res["ledger"]
                     and x.telling.strip() not in sched and not any(x.telling.strip() in t for t in eptxt)),
                    key=lambda x: x.id)
    used = set()
    k = 0
    for it, tg in pitems:
        if not it.telling:
            continue
        rows.append({"cls": "Tp", "kind": "present", "text": it.telling, "item": it.id, "targets": tg})
        tiers = ([x for x in absent if x.cls == it.cls and x.slot == it.slot],
                 [x for x in absent if x.slot == it.slot], absent)
        pick = None
        for tier in tiers:
            free_ = [x for x in tier if x.id not in used]
            if free_:
                pick = random.Random(seed + TA_OFFSET + k).choice(free_)
                break
        k += 1
        if pick is None:
            miss["Ta_short"] += 1
            continue
        used.add(pick.id)
        rows.append({"cls": "Ta", "kind": f"absent:{pick.id}", "text": pick.telling, "item": pick.id, "targets": []})
    bank = json.load(open(os.path.join(banked_dir or E.BANKED_DIR, f"rr_s{seed}.json")))
    for r in bank["arms"]["INTACT"]["rows"]:
        if r["kind"] in ("never", "neardup"):
            rows.append({"cls": "N", "kind": r["kind"], "text": r["you"], "item": r.get("item"), "targets": []})
    return {"seed": seed, "rows": rows, "ep_text": eptxt, "ep_day": ep_days(eps), "n_eps": len(eps), "missing": miss,
            "counts": {c: sum(1 for r in rows if r["cls"] == c) for c in CLASSES}, "life": life_p,
            "brain_kw": res["brain_kw"], "night": max(n["night"] for n in res["nights"] if n.get("line", "trunk") == "trunk")}


# ================================================================ model reads
class Reader:
    """Reads of one Brain's PlasticCortex from the birth base. Installs an instance-level _cmix wrapper (rank-unit
    capture; the class method and its numerics are untouched: the wrapper calls it and only re-derives the activations
    when capturing) and removes it in close()."""

    def __init__(self, b):
        import torch
        self.torch = torch
        self.b, self.p, self.base, self.pipe = b, b.cortex.plastic, b.base, b.cortex.pipe
        p = self.p
        assert p is not None and b.cortex.active, "no slept synapses"
        assert not len(p.blocks), "synapse blocks: not covered by this read"
        assert getattr(p, "A_d", None) is None and getattr(p, "source_tag", None) is None, "CDS / source tag present"
        assert p.expr_gain is None
        self.deep = [l for l in range(1, p.L)]
        self.cap = None
        orig = type(p)._cmix

        def wrapped(i, x, x_prev, _p=p, _orig=orig, _self=self):
            out = _orig(_p, i, x, x_prev)
            if _self.cap is not None and _p.enabled and i >= 1 and str(i) in _p.A_k:
                s, f = str(i), f"blocks.{i}.ffn."
                xx = torch.cat((x_prev.unsqueeze(0), x[:-1, :])) - x
                k_in = x + xx * _p.z[f + "x_k"]
                g = 1.0 if _p.expr_gain is None else _p.expr_gain
                ak = k_in @ _p.A_k[s]
                h = torch.relu(k_in @ _p.z[f + "key.weight"] + (ak @ _p.B_k[s]) * g) ** 2
                av = h @ _p.A_v[s]
                _self.cap[i] = torch.cat([(ak * _p.B_k[s].norm(dim=1)).mean(0),
                                          (av * _p.B_v[s].norm(dim=1)).mean(0)]).float().cpu()
            return out
        p._cmix = wrapped
        self.n_fwd = 0

    def close(self):
        if "_cmix" in self.p.__dict__:
            del self.p.__dict__["_cmix"]

    def fwd(self, ids, state, enabled=True, g=None, capture=False):
        """(logits, state fp32, signature or None)."""
        torch, p = self.torch, self.p
        dt = p.z["emb.weight"].dtype
        st = [s.to(dt) for s in state]
        was = (p.enabled, p.expr_gain)
        self.cap = {} if capture else None
        try:
            p.enabled, p.expr_gain = enabled, g
            with torch.no_grad():
                lg, new = p(ids, st)
            sig = None
            if capture and enabled:
                assert sorted(self.cap) == self.deep, f"capture layers {sorted(self.cap)}"
                sig = torch.cat([self.cap[l] for l in self.deep])
        finally:
            p.enabled, p.expr_gain = was
            self.cap = None
        self.n_fwd += 1
        return lg, new, sig

    def deep_of(self, st, minus=None):
        return [(st[3 * l + 1].float() - (minus[3 * l + 1].float() if minus is not None else 0)) for l in self.deep]

    def ids(self, q):
        return self.pipe.encode(f"User: {q}\n\n")


class Index:
    """Per-layer centred, normalised episode deltas; c(D) = mean over layers of cos(D_l, X_jl - mu_l)."""

    def __init__(self, deltas):
        import torch
        self.torch = torch
        n = len(deltas)
        assert n >= 2, "an index needs >= 2 episodes"
        self.n = n
        self.X = []
        for li in range(len(deltas[0])):
            X = torch.stack([d[li].flatten().float() for d in deltas])
            X = X - X.mean(0, keepdim=True)
            self.X.append(X / X.norm(dim=1, keepdim=True).clamp_min(1e-12))

    def c(self, D):
        torch = self.torch
        acc, m = None, 0
        for X, d in zip(self.X, D):
            d = d.flatten().float().to(X.device)
            nd = float(d.norm())
            if nd == 0.0 or not math.isfinite(nd):
                continue
            v = X @ (d / nd)
            acc = v if acc is None else acc + v
            m += 1
        return None if acc is None else (acc / m).cpu().tolist()


class SigIndex:
    """Rank-unit signatures: c(u) = cos(u - mu, U_j - mu); centred=False for a difference of signatures."""

    def __init__(self, sigs):
        import torch
        U = torch.stack([s.float() for s in sigs])
        self.mu = U.mean(0)
        U = U - self.mu
        self.U = U / U.norm(dim=1, keepdim=True).clamp_min(1e-12)

    def c(self, u, centred=True):
        if u is None:
            return None
        u = u.float() - (self.mu if centred else 0)
        n = float(u.norm())
        if n == 0.0 or not math.isfinite(n):
            return None
        return (self.U @ (u / n)).tolist()


def sims_from_key(keys, qk):
    """Hippocampus.similarities' arithmetic on given keys (P0)."""
    import torch
    keys, qk = keys.clone(), qk.to(keys.device).float()
    if keys.shape[0] > 1:
        mu = keys.mean(0)
        keys, qk = keys - mu, qk - mu
    keys = keys / keys.norm(dim=1, keepdim=True).clamp_min(1e-8)
    return keys @ (qk / qk.norm().clamp_min(1e-8))


@contextlib.contextmanager
def sham_b(p, sham: dict, check: list):
    """Swap every B_k / B_v for its sham (dict (name, layer) -> tensor) for the block; restore bit-exactly."""
    import torch
    saved = {}
    with torch.no_grad():
        for (nm, s), v in sham.items():
            w = getattr(p, nm)[s]
            saved[(nm, s)] = w.detach().clone()
            w.copy_(v.to(w.device, w.dtype))
    try:
        yield
    finally:
        with torch.no_grad():
            for (nm, s), v in saved.items():
                getattr(p, nm)[s].copy_(v)
        check.append(all(torch.equal(getattr(p, nm)[s].detach(), v) for (nm, s), v in saved.items()))


def make_sham(p, seed: int) -> dict:
    import torch
    gen = torch.Generator().manual_seed(int(seed) + SHAM_OFFSET)
    out = {}
    for s in sorted(p.B_k.keys(), key=int):
        for nm in ("B_k", "B_v"):
            w = getattr(p, nm)[s].detach().float().cpu()
            r = torch.randn(tuple(w.shape), generator=gen, dtype=torch.float32)
            out[(nm, s)] = r * (float(w.norm()) / max(float(r.norm()), 1e-12))
    return out


def read_text(rd: Reader, q: str, idx: dict, sham: dict, keys, check: list) -> dict:
    """Every read of one heard turn (see the module docstring)."""
    torch = rd.torch
    from brain import erm as ERM
    ids = rd.ids(q)
    _, on, sig = rd.fwd(ids, rd.base, True, capture=True)
    _, off, _ = rd.fwd(ids, rd.base, False)
    p0_state = all(torch.equal(on[i], off[i]) for i in range(3))
    p0_dev = max(float((on[i].float() - off[i].float()).abs().max()) for i in range(3))
    s_on = sims_from_key(keys, (on[1].float() - rd.base[1].float()).flatten().cpu())
    s_off = sims_from_key(keys, (off[1].float() - rd.base[1].float()).flatten().cpu())
    D = rd.deep_of(on, off)
    F_ = rd.deep_of(off, rd.base)
    with sham_b(rd.p, sham, check):
        _, on_s, sig_s = rd.fwd(ids, rd.base, True, capture=True)
    Ds = rd.deep_of(on_s, off)
    s_brain = rd.b.hippocampus.similarities(rd.b.cortex, rd.b.base, q).float().cpu()
    out = {"L": len(ERM.turn_tokens(rd.pipe, q)), "R": ERM.read_r(rd.b.cortex, rd.b.base, q),
           "s": s_brain.tolist(), "p0": bool(p0_state and torch.equal(s_on, s_off)),
           "p0_dev": max(p0_dev, float((s_on - s_off).abs().max())),
           "s_diff": float((s_on.cpu() - s_brain).abs().max()),
           "c": {"re": idx["re"].c(D), "orig": idx["orig"].c(D), "frz": idx["re"].c(F_), "sham": idx["re"].c(Ds),
                 "sham_orig": idx["orig"].c(Ds), "rank": idx["rank"].c(sig), "rank_sham": idx["rank"].c(sig_s)}}
    rd.n_fwd += 3   # read_r's pair and the similarity read
    return out


def read_dream(rd: Reader, q: str, idx: dict, keys) -> dict:
    torch = rd.torch
    ids = rd.ids(q)
    _, on, sig = rd.fwd(ids, rd.base, True, capture=True)
    _, off, _ = rd.fwd(ids, rd.base, False)
    s_on = sims_from_key(keys, (on[1].float() - rd.base[1].float()).flatten().cpu())
    s_off = sims_from_key(keys, (off[1].float() - rd.base[1].float()).flatten().cpu())
    D = rd.deep_of(on, off)
    s = rd.b.hippocampus.similarities(rd.b.cortex, rd.b.base, q).float().cpu().tolist()
    rd.n_fwd += 1
    p0_dev = max([float((on[i].float() - off[i].float()).abs().max()) for i in range(3)]
                 + [float((s_on - s_off).abs().max())])
    return {"q": q, "s": s, "p0": bool(all(torch.equal(on[i], off[i]) for i in range(3)) and torch.equal(s_on, s_off)),
            "p0_dev": p0_dev,
            "j_re": argmax(idx["re"].c(D)), "j_orig": argmax(idx["orig"].c(D)), "j_rank": argmax(idx["rank"].c(sig))}


def run_home(home, cortex, workdir, n_dreams=N_DREAMS, smoke=False, log=print, banked_dir=None) -> dict:
    import torch
    from brain import clock
    from brain.brain import Brain
    from brain.experiments import sirh_stage0r as S
    from brain.experiments.ermr_0b import free_gpu
    t0 = time.time()
    sets = build_sets(home, banked_dir)
    seed = sets["seed"]
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in sets["brain_kw"].items()}
    meta = json.load(open(os.path.join(home, "meta.json")))
    os.makedirs(workdir, exist_ok=True)
    work = tempfile.mkdtemp(prefix=f"crl_s0a_s{seed}_", dir=workdir)
    cp = os.path.join(work, "h")
    shutil.copytree(home, cp)                       # the banked home itself is never opened
    rows = sets["rows"]
    if smoke:   # plumbing: the first row of each class (P keeps 2 for the donor), E kept if any
        keep, seen = [], {}
        for r in rows:
            if seen.get(r["cls"], 0) < (2 if r["cls"] == "P" else 1):
                keep.append(r)
                seen[r["cls"]] = seen.get(r["cls"], 0) + 1
        rows = keep
    out = {"home": os.path.abspath(home), "seed": seed, "night": sets["night"], "life": sets["life"],
           "model": cortex.model_name, "host": socket.gethostname(), "device": str(getattr(cortex, "device", "")),
           "smoke": smoke, "rows": rows, "counts": sets["counts"], "missing": sets["missing"], "n_eps": sets["n_eps"],
           "ep_text": sets["ep_text"], "ep_day": sets["ep_day"],
           "constants": {"N_DREAMS": n_dreams, "MIN_DREAMS": MIN_DREAMS, "PCR_TEXT": PCR_TEXT,
                         "SHAM_OFFSET": SHAM_OFFSET, "SHUF_OFFSET": SHUF_OFFSET, "TA_OFFSET": TA_OFFSET}}
    clock.set(lambda: meta["last_sleep"])
    b = rd = idx = None
    try:
        b = Brain(cp, cortex=cortex, sleep_on_restart=False, lock=False, **kw)
        eps = b.hippocampus.episodes
        assert [e.text for e in eps] == sets["ep_text"], "hippocampus episodes differ from episodes.json"
        rd = Reader(b)
        p = rd.p
        dev = p.z["emb.weight"].device
        # ---- episode index: re-encoded (expr_gain 0) and stored deltas; rank-unit signatures (expr_gain 0)
        t1 = time.time()
        re_d, sigs = [], []
        for e in eps:
            _, st, sig = rd.fwd(rd.pipe.encode(f"{e.text}\n\n"), rd.base, True, g=0.0, capture=True)
            re_d.append(rd.deep_of(st, rd.base))
            sigs.append(sig)
        orig_d = [[e.delta[3 * l + 1].to(dev).float() for l in rd.deep] for e in eps]
        idx = {"re": Index(re_d), "orig": Index(orig_d), "rank": SigIndex(sigs)}
        del re_d, orig_d
        keys = torch.stack([e.key for e in eps]).float()
        out["t_index"] = round(time.time() - t1, 1)
        # ---- PC-R: reinstate each episode (Hippocampus.reinstate), read PCR_TEXT frozen (and slept on for rank)
        ids0 = rd.pipe.encode(f"User: {PCR_TEXT}\n\n")
        _, st0, _ = rd.fwd(ids0, rd.base, False)
        _, _, sg0 = rd.fwd(ids0, rd.base, True, capture=True)
        pcr = {"re": [], "orig": [], "rank": []}
        for j, e in enumerate(eps if not smoke else eps[:4]):
            rs = b.hippocampus.reinstate(b.cortex, rd.base, e)
            _, st1, _ = rd.fwd(ids0, rs, False)
            Dp = rd.deep_of(st1, st0)
            pcr["re"].append(argmax(idx["re"].c(Dp)) == j)
            pcr["orig"].append(argmax(idx["orig"].c(Dp)) == j)
            _, _, sg1 = rd.fwd(ids0, rs, True, capture=True)
            pcr["rank"].append(argmax(idx["rank"].c(sg1 - sg0, centred=False)) == j)
        out["pcr"] = pcr
        log(f"s{seed} index + PC-R ({time.time() - t0:.0f}s): PC-R re {sum(pcr['re'])}/{len(pcr['re'])} orig "
            f"{sum(pcr['orig'])}/{len(pcr['orig'])} rank {sum(pcr['rank'])}/{len(pcr['rank'])}")
        # ---- rows (each distinct text once)
        sham, check = make_sham(p, seed), []
        texts = {}
        for r in rows:
            if r["text"] not in texts:
                texts[r["text"]] = read_text(rd, r["text"], idx, sham, keys, check)
        out["texts"] = texts
        out["sham_restore_ok"] = bool(check) and all(check)
        out["s_diff_max"] = max(t["s_diff"] for t in texts.values())
        log(f"s{seed} {len(texts)} texts read ({time.time() - t0:.0f}s); P0 fails "
            f"{sum(1 for t in texts.values() if not t['p0'])}; sham restore {out['sham_restore_ok']}")
        # ---- dreams: the erm.calibrate generator (no cut reads)
        t1 = time.time()
        ns = S.night_seed(b.sleep_seed, b.meta["sleeps"] - 1)
        ds = S.dreams(b, ns, n_dreams)
        out["night_seed"] = ns
        out["dreams"] = [read_dream(rd, d["q"], idx, keys) if d["q"] is not None else {"q": None, "drop": d["drop"]}
                         for d in ds]
        out["t_dreams"] = round(time.time() - t1, 1)
        out["n_fwd"] = rd.n_fwd
        out["p0_dev_max"] = max([t["p0_dev"] for t in texts.values()]
                                + [d["p0_dev"] for d in out["dreams"] if d.get("q") is not None])
        log(f"s{seed} dreams {sum(1 for d in out['dreams'] if d['q'] is not None)}/{n_dreams} usable "
            f"({out['t_dreams']}s); forwards {rd.n_fwd}")
        return out
    finally:
        out["seconds"] = round(time.time() - t0, 1)
        if rd is not None:
            rd.close()
        if b is not None:
            b.release()
        # every local that can pin the PlasticCortex or a device tensor, dropped before free_gpu (review fix 12-13)
        b = rd = idx = p = eps = keys = st = st0 = st1 = rs = sig = sigs = sg0 = sg1 = Dp = None   # noqa: F841
        free_gpu()
        clock.set(None)
        shutil.rmtree(work, ignore_errors=True)


def cmd_home(a):
    import numpy as np
    import torch
    torch.set_grad_enabled(False)
    from brain.cortex import Cortex, resolve_model
    np.random.seed(0)
    torch.manual_seed(0)
    cortex = Cortex(model_path=resolve_model(a.model), device=a.device)
    meta = json.load(open(os.path.join(a.home, "meta.json")))
    assert meta.get("cortex_model") == cortex.model_name, \
        f"home cortex {meta.get('cortex_model')} != loaded {cortex.model_name}"
    res = run_home(a.home, cortex, a.workdir, n_dreams=a.n_dreams, smoke=a.smoke, banked_dir=a.banked_dir)
    from brain.experiments.ermr_0b import free_gpu
    free_gpu()   # run_home's frame is gone; free again (one home per process)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".tmp", "w") as fh:
        json.dump(res, fh)
    os.replace(a.out + ".tmp", a.out)
    print(f"wrote {a.out} ({res['seconds']}s)", flush=True)


def seed_of(home: str) -> int:
    return int(re.search(r"bstarB_s(\d+)", home).group(1))


def queue_lines() -> list:
    out = [f"bash {SHARED}/tools/mem_ok.sh 14",
           "# run s200 FIRST; before queuing the rest check its P0 (log 'P0 fails 0'; p0_dev_max in the JSON). A GPU P0"
           " fail is SMOKE-FAIL: no tolerance change except by a dated prereg amendment committed before `read` runs"]
    for h in sorted(glob.glob(HOME_GLOB), key=seed_of):
        s = seed_of(h)
        out.append(f"bash {SHARED}/tools/gpu_queue.sh add 'cd {ROOT} && bash {SHARED}/tools/memcap.sh 14 -- {PY} -u -m "
                   f"brain.experiments.crl_s0a home --home {h} --out brain/experiments/results/crl_s0a/s{s}.json'")
    out.append(f"{PY} -m brain.experiments.crl_s0a read --glob 'brain/experiments/results/crl_s0a/s*.json' "
               f"--out brain/experiments/results/crl_s0a/POOLED_READ")
    return out


def cmd_find(a):
    from brain.experiments.erm_s0 import paths_for
    homes = sorted(glob.glob(HOME_GLOB), key=seed_of)
    if a.commands:
        print("\n".join(queue_lines()))
        return
    print(f"{len(homes)} homes ({HOME_GLOB}):")
    for h in homes:
        life, banked = paths_for(h)
        st = build_sets(h)
        print(f"  s{st['seed']} life {'ok' if os.path.exists(life) else 'MISSING'}; banked "
              f"{'ok' if os.path.exists(banked) else 'MISSING'}; episodes {st['n_eps']}; rows {st['counts']}; "
              f"missing {st['missing']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub_ = ap.add_subparsers(dest="cmd", required=True)
    h = sub_.add_parser("home", help="one banked B* home -> JSON")
    h.add_argument("--home", required=True)
    h.add_argument("--out", required=True)
    h.add_argument("--model", default="1.5b")
    h.add_argument("--device", default="cuda")
    h.add_argument("--workdir", default=DEFAULT_WORK, help="where the home copy goes (on disk, not /tmp)")
    h.add_argument("--n-dreams", type=int, default=N_DREAMS)
    h.add_argument("--banked-dir", default=None, help="the banked rr_s<seed>.json dir (default results/bstar_reply)")
    h.add_argument("--smoke", action="store_true", help="plumbing only: one row per class, 4 PC-R episodes; never read")
    r = sub_.add_parser("read", help="the registered S0a ladder over home JSONs")
    r.add_argument("--glob", default=os.path.join(RESULTS, "s*.json"))
    r.add_argument("--out", default=None, help="prefix: writes <out>.txt and <out>.json")
    f = sub_.add_parser("find", help="list the B* homes and their sets (CPU)")
    f.add_argument("--commands", action="store_true", help="print the gpu_queue lines for s200-s211")
    a = ap.parse_args(argv)
    return {"home": cmd_home, "read": cmd_read, "find": cmd_find}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
