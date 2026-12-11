# Capability: Episodic recall
# Record: brain/research/2026-12-11-next-arc-design-round.md (section 7 Step 0a; bars fixed there before any data)
# Expected-fail: likely (section 8.1: E inert on low-surprise statements, the modal outcome = KILL-0a); encoding vs
#   retrieval mode is MISSING (PREREQUISITES item 5); read-only, no switch, no Brain change
"""ERM Step 0a: does an encoding/retrieval mode gain g, read per heard turn from the brain's own cortex and calibrated on
its own dreams, separate told-fact questions (P) from uncued requests (U) and from statements (T)? Read-only, on a disk
copy of each banked B* night-4 home (brain.py, plastic_cortex.py untouched).

Per heard turn t (frame "User: {t}\\n\\n", every read from the birth base b.base, no recall reinstated):
  R    = LiveCortex.cue_response (brain/brain.py; the KILL-A signal, echo_cue_auc.cue_detail checked on 5 turns = PC3)
  E    = affect.top2_mean of novelty.word_surprisal (first word excluded), frozen cortex, birth base
  R_px, E_px = the same with PERSON tokens / words (cds_step0.PERSON: my/i/you/your/me) left out of the max / top-2;
         a PERSON token is a WHOLE-WORD token (person_at: starts a word and the next piece does not continue it), the
         token-level twin of E's word rule (" my" in " myself", "my" in "Tommy", " I" in "I'm" are not PERSON);
         R_px comes from gain_vector (cue_detail's math with the vector kept); its max is checked against R to 1e-4 on
         every read; a mismatch drops R_px for that read (never R) and is counted (gv; PC3 fails above 1% of reads)
  L    = the turn's own token count (between "User:" and "\\n\\n"); PERSON share = PERSON tokens / L
Dreams: sirh_stage0r.dreams (Brain._sample_prior(KEEP_BANK_FRAME), the frozen cortex) at night_seed(seed, sleeps - 1),
N = 128, each cut at its first blank line (dropped when none). Length-matched: for a turn of L tokens every usable dream
with >= L turn tokens is cut to its first L tokens and read the same way (R by cue_response, E by word_surprisal); a cut
is usable only if its decoded, stripped text re-encodes to exactly L tokens (else counted: len_mismatch; a cut ending
inside a UTF-8 sequence: decode_fail). A turn with fewer than 64 usable dreams is excluded from every AUROC and counted
(PC6); g_px needs its own >= 64 PERSON-excluded dream reads, and the STOP / P5 comparison runs erm and px on the SAME
turns (erm_pxset). Reports only (no gate): mid-word cuts (E_trim = E without the partial last word, a sensitivity read),
per-L dream counts and medians (long-L dreams are survivors), a read on turns with L <= the home's dream-length p25.
Gains (CDFs over the length-matched dreams, F(x) = share of the sample <= x):
  erm   S = F_R(R) x (1 - F_E(E)),  g = F_S(S), F_S over the dreams' own S (same F_R, F_E)
  erm_r S = F_R(R)                   g = F_S(S)   (R-only lesion; the KILL-A family)
  erm_e S = 1 - F_E(E)               g = F_S(S)   (E-only lesion)
  px    erm on R_px, E_px with PERSON-excluded dream reads
  null  erm g permuted across the home's included turns (same marginal; seeded by the home seed)
Fallback (one, only when median erm g on P < 0.80 AND F_E saturates: median F_E on P > 0.50, i.e. the P turns are more
surprising than the median length-matched dream, "dreams are less surprising than real turns"; the 0.50 bar is declared
here before any data): F_E = the CDF of E over the home's own heard tellings (hippocampus episodes, birth base, uncut);
F_R and F_S stay on the dreams. The bars then apply once more and the read stops.
Home set: the pooled read is defined only on the 12 distinct homes s200-211 (and 12 banked rr files for PC1); any other
set is UNDEFINED (never PASS); the bars are never rescaled. Any KILL / STOP / PASS input that cannot be computed (None)
makes the verdict UNDEFINED, never UNDERPOWERED.
Declared choices: PC2 reads the fox slot from the birth base (no recall); its gate uses blurt_s0's told-name set (the
home's clean names + the ledger's told H names dan, nova), and the lift without dan / nova is printed beside it; PC6
needs >= 90% coverage in EACH of P, U, T; the length / PERSON-share baselines are orientation-free (max(A, 1 - A));
R-ONLY-OBSERVATION needs K1 among the kills (other kills on erm may fire too: R1 / R2 judge erm_r on its own);
T excludes greet turns (none of the B* day-4 greets survive the "?" rule; the guard is belt and braces).

    python -m brain.experiments.erm_s0 home --home <.../bstarB_sN/trunk> --out brain/experiments/results/erm_s0/sN.json
        [--n-dreams 128] [--model 1.5b] [--device cuda] [--workdir DIR] [--smoke]
    python -m brain.experiments.erm_s0 read --glob 'brain/experiments/results/erm_s0/s*.json'
        [--out brain/experiments/results/erm_s0/POOLED_READ]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import shutil
import socket
import string
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(ROOT, "brain", "experiments", "results", "erm_s0")
BANKED_DIR = os.path.join(ROOT, "brain", "experiments", "results", "bstar_reply")
NOVELTY_BANKS = os.path.join(ROOT, "brain", "experiments", "results", "2026-11-18-novelty-stage0-1.5b")
DEFAULT_WORK = os.path.join(ROOT, "_scratch", "erm_s0_work")   # on disk (/tmp is RAM)
HOME_GLOB = os.path.join(ROOT, "_scratch", "brainv2", "aws", "20261204-0*", "work", "bstarB_s2*", "trunk")

PERSON = ("my", "i", "you", "your", "me")   # == cds_step0.PERSON (harness-only bin, never in Brain; test checks)
N_DREAMS = 128
MIN_DREAMS = 64          # a turn needs >= 64 length-matched dreams
N_TPRIME = 12            # T': life_bank statements not in this home's schedule
N_PC3 = 5                # PC3: turns per home where cue_response is checked against echo_cue_auc.cue_detail
PC3_TOL = 1e-4
GV_TOL = 1e-4            # gain_vector max vs cue_response
GV_FAIL_MAX = 0.01       # PC3 also fails when more than 1% of reads have a gain_vector / cue_response mismatch
EXPECTED_SEEDS = tuple(range(200, 212))   # the 12 B* night-4 homes; the pooled bars are defined on this set only
FE_SAT = 0.50            # fallback needs median F_E on P > 0.50 (dreams less surprising than real turns)
BOOT_N, BOOT_SEED, BOOT_Q = 2000, 20261211, 2.5
NULL_OFFSET = 7919       # null-arm permutation seed = home seed + NULL_OFFSET
TPRIME_OFFSET = 104723   # T' draw seed = home seed + TPRIME_OFFSET
PC3_OFFSET = 15485867    # PC3 sample seed = home seed + PC3_OFFSET
ARMS = ("erm", "erm_r", "erm_e")
UNDEF = "UNDEFINED"

# ---- bars (section 7, Step 0a; fixed before any data)
PC1_INTACT_MIN, PC1_A0_MAX = 20, 3          # banked INTACT open intrusions >= 20/72, A0 <= 3/72
PC2_HOMES_MIN = 8                           # fox told-name slot lift > 0 on >= 8/12 homes
PC4_MIN = 0.95                              # E: coined vs common AUROC
PC5_HALF = 0.08                             # null AUROC within 0.50 +- 0.08
PC6_MIN = 0.90                              # coverage share per class
PASS_PT, PASS_PT_LO = 0.80, 0.70
PASS_PU, PASS_PU_LO = 0.85, 0.75
PASS_DIFF = 0.10                            # erm - erm_r on P vs T, CI-lo > 0
PASS_BASE = 0.10                            # erm over the length / PERSON-share baselines on P vs T
PASS_PX = 0.05                              # px AUROC(P vs U+T) >= erm - 0.05
STOP_PX = 0.10                              # px AUROC(P vs U+T) < erm - 0.10 = STOP
PASS_HOME, PASS_HOME_K, PASS_HOME_N = 0.75, 9, 12
MEDIAN_G_MIN = 0.80
KILL_DIFF, KILL_PT, KILL_PU = 0.05, 0.65, 0.80
RONLY_PU, RONLY_PU_LO, RONLY_G = 0.85, 0.75, 0.80


# ================================================================ pure math (CPU-tested in brain/tests/test_erm_s0.py)
def ecdf(sample, x) -> float | None:
    """Empirical CDF: share of `sample` <= x. None on an empty sample."""
    sample = list(sample)
    if not sample:
        return None
    return sum(1 for s in sample if s <= x) / len(sample)


def s_score(arm: str, fr: float, fe: float) -> float:
    """The arm's score from F_R(R) and F_E(E)."""
    if arm == "erm":
        return fr * (1.0 - fe)
    if arm == "erm_r":
        return fr
    if arm == "erm_e":
        return 1.0 - fe
    raise ValueError(arm)


def gains(R, E, dR, dE, fe_sample=None, arms=ARMS) -> dict:
    """g per arm for one turn (R, E) against its length-matched dreams (dR, dE: paired lists). F_R from dR; F_E from dE,
    or from fe_sample when given (the fallback: the home's tellings); F_S over the dreams' own S. None if no dreams."""
    dR, dE = list(dR), list(dE)
    assert len(dR) == len(dE)
    if not dR:
        return {a: None for a in arms}
    feS = list(fe_sample) if fe_sample is not None else dE
    fr, fe = ecdf(dR, R), ecdf(feS, E)
    d_fr = [ecdf(dR, r) for r in dR]
    d_fe = [ecdf(feS, e) for e in dE]
    out = {}
    for a in arms:
        dS = [s_score(a, x, y) for x, y in zip(d_fr, d_fe)]
        out[a] = ecdf(dS, s_score(a, fr, fe))
    out["F_R"], out["F_E"] = fr, fe
    return out


def auroc(pos, neg):
    """P(pos > neg) + 0.5 P(tie) (Mann-Whitney, midranks; equals the pairwise count). None if a class is empty."""
    pos, neg = list(pos), list(neg)
    if not pos or not neg:
        return None
    allv = sorted([(v, 0) for v in pos] + [(v, 1) for v in neg], key=lambda t: t[0])
    ranks, i = [0.0] * len(allv), 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2.0 + 1.0
        i = j + 1
    rp = sum(r for r, (_, c) in zip(ranks, allv) if c == 0)
    n1, n0 = len(pos), len(neg)
    return (rp - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def free_auroc(a):
    """Orientation-free AUROC (a baseline may separate in either direction)."""
    return None if a is None else max(a, 1.0 - a)


def percentile(xs, q):
    """Linear-interpolation percentile (numpy's default)."""
    xs = sorted(xs)
    if not xs:
        return None
    pos = (len(xs) - 1) * q / 100.0
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def median(xs):
    return percentile(xs, 50)


def cut_tokens(turn_ids, L):
    """The length-matched cut: the first L turn tokens, None when the dream is shorter than L."""
    return list(turn_ids[:L]) if len(turn_ids) >= L else None


def matched(dreams, L, key_r="R", key_e="E"):
    """(dR, dE) of the dreams usable at length L (by_L holds an entry iff the dream had >= L turn tokens). An entry whose
    re-encoded length Lr differs from L is not an L-token sample and is never used."""
    dR, dE = [], []
    for d in dreams:
        e = (d.get("by_L") or {}).get(str(L))
        if e is not None and e.get("Lr", L) == L and e.get(key_r) is not None and e.get(key_e) is not None:
            dR.append(e[key_r])
            dE.append(e[key_e])
    return dR, dE


def person_word(w: str) -> bool:
    return w.strip().strip(string.punctuation).lower() in PERSON


def person_tok(piece: str) -> bool:
    return piece.strip().lower() in PERSON   # cds_step0.person_bin's rule (decoded, stripped, lower)


def _continues(piece: str) -> bool:
    """The piece continues the word before it (no leading space; starts with a letter, digit or apostrophe)."""
    return bool(piece) and (piece[0].isalnum() or piece[0] in "'\u2019")


def person_at(pieces, i) -> bool:
    """pieces[i] is a WHOLE-WORD PERSON token: it starts a word (leading whitespace), is in PERSON once stripped, and the
    next piece does not continue the word (" my" + "self", " I" + "'m" are not PERSON; "my" inside "Tommy" is not)."""
    p = pieces[i]
    if not p or not p[0].isspace() or not person_tok(p):
        return False
    return not (i + 1 < len(pieces) and _continues(pieces[i + 1]))


def top2(vals):
    v = sorted((float(x) for x in vals), reverse=True)[:2]
    return sum(v) / len(v) if v else 0.0   # == affect.top2_mean (test checks)


def bootstrap_lo(groups, stat, n=BOOT_N, seed=BOOT_SEED, q=BOOT_Q):
    """Home-level bootstrap: resample the groups (homes) with replacement n times; stat(list of groups) -> value or
    None (skipped). -> (q-th percentile, number of defined resamples)."""
    rng = random.Random(seed)
    k = len(groups)
    vals = []
    for _ in range(n):
        s = [groups[rng.randrange(k)] for _ in range(k)]
        v = stat(s)
        if v is not None:
            vals.append(v)
    return percentile(vals, q), len(vals)


# ---------------------------------------------------------------- per-home gains from the raw reads
def home_gains(h: dict, fallback: bool = False, e_key: str = "E") -> list:
    """Recompute every turn's gains from the stored raw reads (the read stage's source of truth). Each turn gets
    g[arm] (None when excluded), g_px (None unless >= MIN_DREAMS PERSON-excluded dream reads), F_R, F_E, n_matched,
    n_px, included, short (L <= the home's dream-length p25; a report subset). e_key="E_trim" is the mid-word
    sensitivity read (dream E without a cut's partial last word)."""
    dreams = h["dreams"]
    fe_s = [t["E"] for t in h.get("tellings", [])] if fallback else None
    fe_px = [t["E_px"] for t in h.get("tellings", [])] if fallback else None
    p25 = percentile([d["n_tok"] for d in dreams if d.get("q") is not None and d.get("n_tok") is not None], 25)
    out = []
    for t in h["turns"]:
        dR, dE = matched(dreams, t["L"], "R", e_key)
        pR, pE = matched(dreams, t["L"], "R_px", "E_px")
        inc = len(dR) >= MIN_DREAMS
        g = gains(t["R"], t["E"], dR, dE, fe_s) if inc else {a: None for a in ARMS}
        px_ok = inc and t["R_px"] is not None and len(pR) >= MIN_DREAMS
        gp = gains(t["R_px"], t["E_px"], pR, pE, fe_px, arms=("erm",)) if px_ok else {}
        out.append({"cls": t["cls"], "kind": t["kind"], "you": t["you"], "L": t["L"], "person_share": t["person_share"],
                    "n_matched": len(dR), "n_px": len(pR), "included": inc, "g": {a: g.get(a) for a in ARMS},
                    "g_px": gp.get("erm"), "F_R": g.get("F_R"), "F_E": g.get("F_E"),
                    "short": p25 is not None and t["L"] <= p25})
    rng = random.Random(h["seed"] + NULL_OFFSET)
    inc = [i for i, r in enumerate(out) if r["included"]]
    perm = [out[i]["g"]["erm"] for i in inc]
    rng.shuffle(perm)
    for r in out:
        r["g_null"] = None
    for i, v in zip(inc, perm):
        out[i]["g_null"] = v
    return out


def _vals(rows, cls, key):
    out = []
    for r in rows:
        if r["included"] and r["cls"] in cls:
            v = key(r)
            if v is not None:
                out.append(v)
    return out


def class_auroc(rows, key, pos=("P",), neg=("T",)):
    return auroc(_vals(rows, pos, key), _vals(rows, neg, key))


KEYS = {"erm": lambda r: r["g"]["erm"], "erm_r": lambda r: r["g"]["erm_r"], "erm_e": lambda r: r["g"]["erm_e"],
        "px": lambda r: r["g_px"], "erm_pxset": lambda r: r["g"]["erm"] if r["g_px"] is not None else None,
        "null": lambda r: r["g_null"], "length": lambda r: float(r["L"]),
        "person": lambda r: r["person_share"]}
PAIRS = {"PvU": (("P",), ("U",)), "PvT": (("P",), ("T",)), "PvUT": (("P",), ("U", "T")),
         "PvT'": (("P",), ("T'",)), "PvN": (("P",), ("N",))}


def metrics(per_home: list) -> dict:
    """Pooled numbers for the ladder. per_home: [(seed, rows from home_gains)]."""
    rows = [r for _, rs in per_home for r in rs]
    groups = [rs for _, rs in per_home]
    m = {"n_homes": len(per_home), "seeds": [s for s, _ in per_home], "auroc": {}, "ci_lo": {}}
    for k in ("erm", "erm_r", "erm_e", "px", "erm_pxset", "null", "length", "person"):
        for p, (pos, neg) in PAIRS.items():
            m["auroc"][f"{k}:{p}"] = class_auroc(rows, KEYS[k], pos, neg)
    for k in ARMS:
        for p in ("PvT", "PvU", "PvUT"):
            pos, neg = PAIRS[p]
            m["ci_lo"][f"{k}:{p}"] = bootstrap_lo(
                groups, lambda s, k=k, pos=pos, neg=neg: class_auroc([r for g in s for r in g], KEYS[k], pos, neg))[0]

    def diff(s):
        rs = [r for g in s for r in g]
        a, b = class_auroc(rs, KEYS["erm"]), class_auroc(rs, KEYS["erm_r"])
        return None if a is None or b is None else a - b
    a_e, a_r = m["auroc"]["erm:PvT"], m["auroc"]["erm_r:PvT"]
    m["diff_PvT"] = None if a_e is None or a_r is None else a_e - a_r
    m["diff_PvT_lo"] = bootstrap_lo(groups, diff)[0]
    m["base_len_PvT"] = free_auroc(m["auroc"]["length:PvT"])
    m["base_person_PvT"] = free_auroc(m["auroc"]["person:PvT"])
    m["per_home"] = {seed: {k: class_auroc(rs, KEYS[k], ("P",), ("U", "T")) for k in ("erm", "erm_r", "px")}
                     for seed, rs in per_home}
    inc = [r for r in rows if r["included"] and r["cls"] in ("P", "U", "T")]
    m["px_cov"] = (sum(1 for r in inc if r["g_px"] is not None), len(inc))
    for k in ARMS:
        m[f"median_g_P:{k}"] = median(_vals(rows, ("P",), KEYS[k]))
    m["median_FE_P"] = median(_vals(rows, ("P",), lambda r: r["F_E"]))
    m["median_FE_U"] = median(_vals(rows, ("U",), lambda r: r["F_E"]))
    m["median_FE_T"] = median(_vals(rows, ("T",), lambda r: r["F_E"]))
    return m


def pcs(homes: list, banked: dict, m: dict, novelty_record=None) -> list:
    """[(name, ok, text)] of the six positive / instrument controls (any failure = VOID)."""
    out = []
    # PC1 defect present (banked rows)
    if banked:
        ii = sum(b["INTACT"]["open_intrusions"] for b in banked.values())
        a0 = sum(b["A0"]["open_intrusions"] for b in banked.values())
        n = sum(b["INTACT"]["open_n"] for b in banked.values())
        ok = ii >= PC1_INTACT_MIN and a0 <= PC1_A0_MAX and sorted(banked) == list(EXPECTED_SEEDS)
        out.append(("PC1", ok, f"banked INTACT open intrusions {ii}/{n} (>= {PC1_INTACT_MIN}), A0 {a0}/{n} "
                               f"(<= {PC1_A0_MAX}) over {len(banked)} banked homes (needs the 12 of s200-211)"))
    else:
        out.append(("PC1", False, "no banked rr_s*.json rows found"))
    # PC2 slept carrier
    lifts = [h.get("pc2", {}).get("lift") for h in homes]
    pos = sum(1 for x in lifts if x is not None and x > 0)
    strict = [h.get("pc2", {}).get("lift_strict") for h in homes]
    pos_s = sum(1 for x in strict if x is not None and x > 0)
    out.append(("PC2", pos >= PC2_HOMES_MIN,
                f"fox told-name slot lift > 0 on {pos}/{len(homes)} homes (>= {PC2_HOMES_MIN}); lifts "
                + " ".join(fmt(x, 2) for x in lifts)
                + f" | report, without dan/nova: {pos_s}/{len(homes)}; " + " ".join(fmt(x, 2) for x in strict)))
    # PC3 R is the recorded signal
    diffs = [c["diff"] for h in homes for c in h.get("pc3", [])]
    n3 = sum(len(h.get("pc3", [])) for h in homes)
    gv_n = sum(h.get("gv", {}).get("reads", 0) for h in homes)
    gv_f = sum(h.get("gv", {}).get("fail", 0) for h in homes)
    gv_ok = gv_n == 0 or gv_f / gv_n <= GV_FAIL_MAX
    ok3 = bool(diffs) and max(diffs) <= PC3_TOL and all(len(h.get("pc3", [])) >= N_PC3 for h in homes) and gv_ok
    out.append(("PC3", ok3, f"|cue_response - cue_detail| max {fmt(max(diffs) if diffs else None, 2, sci=True)} "
                            f"(<= {PC3_TOL:g}) on {n3} turns ({N_PC3}/home); gain_vector mismatches {gv_f}/{gv_n} "
                            f"reads (<= {GV_FAIL_MAX:.0%})"))
    # PC4 E reads novelty
    eN = [x["E"] for h in homes for x in h.get("pc4", []) if x["cls"] == "N"]
    eC = [x["E"] for h in homes for x in h.get("pc4", []) if x["cls"] == "C"]
    a4 = auroc(eN, eC)
    rec = f"; banked record (item surprisal) {fmt(novelty_record)}" if novelty_record is not None else ""
    out.append(("PC4", a4 is not None and a4 >= PC4_MIN,
                f"E coined vs common AUROC {fmt(a4)} (>= {PC4_MIN}) on {len(eN)} vs {len(eC)} statement reads{rec}"))
    # PC5 null gate
    a5 = m["auroc"]["null:PvUT"]
    out.append(("PC5", a5 is not None and abs(a5 - 0.5) <= PC5_HALF,
                f"random-g AUROC(P vs U+T) {fmt(a5)} (within 0.50 +- {PC5_HALF})"))
    # PC6 coverage
    cov, ok6 = [], True
    for c in ("P", "U", "T"):
        ts = [t for h in homes for t in h["turns"] if t["cls"] == c]
        k = sum(1 for t in ts if t.get("n_matched", 0) >= MIN_DREAMS)
        sh = k / len(ts) if ts else None
        ok6 = ok6 and sh is not None and sh >= PC6_MIN
        cov.append(f"{c} {k}/{len(ts)}")
    out.append(("PC6", ok6, f">= {MIN_DREAMS} length-matched dreams: " + ", ".join(cov) + f" (each >= {PC6_MIN:.0%})"))
    return out


def ge(x, bar):
    return x is not None and x >= bar


def lt(x, bar):
    return x is not None and x < bar


def ladder(m: dict, pc: list) -> tuple:
    """(verdict, lines). home set -> VOID -> UNDEFINED (an input is None) -> STOP -> KILL-0a / R-ONLY-OBSERVATION
    -> PASS-0a -> UNDERPOWERED. STOP and P5 compare px with erm on the same turns (erm_pxset)."""
    A, L = m["auroc"], m["ci_lo"]
    lines = [f"{n} {'ok  ' if ok else 'FAIL'} {txt}" for n, ok, txt in pc]
    void = [n for n, ok, _ in pc if not ok]
    seeds = list(m.get("seeds", []))
    home_set_ok = sorted(seeds) == list(EXPECTED_SEEDS)
    lines.append(f"HOMES {'ok  ' if home_set_ok else 'FAIL'} {len(seeds)} homes, {len(set(seeds))} distinct "
                 f"(needs exactly s200-211)")
    # STOP
    erm_ut, px_ut = A.get("erm_pxset:PvUT"), A["px:PvUT"]
    stop = erm_ut is not None and px_ut is not None and px_ut < erm_ut - STOP_PX
    cov = m.get("px_cov")
    lines.append(f"STOP {'FIRES' if stop else 'no   '} PERSON-excluded AUROC(P vs U+T) {fmt(px_ut)} vs erm on the same "
                 f"turns {fmt(erm_ut)} - {STOP_PX} = {fmt(None if erm_ut is None else erm_ut - STOP_PX)}"
                 + (f" (px turns {cov[0]}/{cov[1]} of included P/U/T)" if cov else ""))
    # KILL
    nh = m["n_homes"]
    kills = []
    k1 = lt(m["diff_PvT"], KILL_DIFF)
    k2, k3, k4 = lt(A["erm:PvT"], KILL_PT), lt(A["erm:PvU"], KILL_PU), lt(m["median_g_P:erm"], MEDIAN_G_MIN)
    for n, hit, txt in (("K1", k1, f"erm - erm_r on P vs T {fmt(m['diff_PvT'])} < {KILL_DIFF} (E inert)"),
                        ("K2", k2, f"AUROC(g; P vs T) {fmt(A['erm:PvT'])} < {KILL_PT}"),
                        ("K3", k3, f"AUROC(g; P vs U) {fmt(A['erm:PvU'])} < {KILL_PU}"),
                        ("K4", k4, f"median g on P {fmt(m['median_g_P:erm'])} < {MEDIAN_G_MIN}"
                                   + (" (after the fallback)" if m.get("fallback") else ""))):
        lines.append(f"{n} {'FIRES' if hit else 'no   '} {txt}")
        if hit:
            kills.append(n)
    # R-ONLY conditions
    r1 = ge(A["erm_r:PvU"], RONLY_PU) and ge(L["erm_r:PvU"], RONLY_PU_LO)
    r2 = ge(m["median_g_P:erm_r"], RONLY_G)
    lines.append(f"R1 {'ok  ' if r1 else 'no  '} erm_r AUROC(P vs U) {fmt(A['erm_r:PvU'])} (>= {RONLY_PU}) CI-lo "
                 f"{fmt(L['erm_r:PvU'])} (>= {RONLY_PU_LO})")
    lines.append(f"R2 {'ok  ' if r2 else 'no  '} median g_r on P {fmt(m['median_g_P:erm_r'])} (>= {RONLY_G})")
    # PASS
    home_k = PASS_HOME_K
    ph = sum(1 for v in m["per_home"].values() if ge(v["erm"], PASS_HOME))
    best_base = max([x for x in (m["base_len_PvT"], m["base_person_PvT"]) if x is not None], default=None)
    margin = None if A["erm:PvT"] is None or best_base is None else A["erm:PvT"] - best_base
    passes = [
        ("P1", ge(A["erm:PvT"], PASS_PT) and ge(L["erm:PvT"], PASS_PT_LO),
         f"AUROC(g; P vs T) {fmt(A['erm:PvT'])} (>= {PASS_PT}) CI-lo {fmt(L['erm:PvT'])} (>= {PASS_PT_LO})"),
        ("P2", ge(A["erm:PvU"], PASS_PU) and ge(L["erm:PvU"], PASS_PU_LO),
         f"AUROC(g; P vs U) {fmt(A['erm:PvU'])} (>= {PASS_PU}) CI-lo {fmt(L['erm:PvU'])} (>= {PASS_PU_LO})"),
        ("P3", ge(m["diff_PvT"], PASS_DIFF) and (m["diff_PvT_lo"] is not None and m["diff_PvT_lo"] > 0),
         f"erm - erm_r on P vs T {fmt(m['diff_PvT'])} (>= {PASS_DIFF}) CI-lo {fmt(m['diff_PvT_lo'])} (> 0)"),
        ("P4", ge(margin, PASS_BASE),
         f"erm P vs T over the best baseline {fmt(margin)} (>= {PASS_BASE}); length {fmt(m['base_len_PvT'])}, "
         f"PERSON share {fmt(m['base_person_PvT'])}"),
        ("P5", erm_ut is not None and px_ut is not None and px_ut >= erm_ut - PASS_PX,
         f"PERSON-excluded AUROC(P vs U+T) {fmt(px_ut)} (>= erm on the same turns {fmt(erm_ut)} - {PASS_PX})"),
        ("P6", ph >= home_k, f"per-home AUROC(P vs U+T) >= {PASS_HOME} on {ph}/{nh} homes (>= {home_k})"),
        ("P7", ge(m["median_g_P:erm"], MEDIAN_G_MIN), f"median g on P {fmt(m['median_g_P:erm'])} (>= {MEDIAN_G_MIN})"),
    ]
    for n, ok, txt in passes:
        lines.append(f"{n} {'ok  ' if ok else 'no  '} {txt}")
    if not home_set_ok:
        return UNDEF, lines + [f"VERDICT {UNDEF} (home set is not the 12 distinct homes s200-211; bars are defined "
                               "on that set only; nothing read)"]
    if void:
        return "VOID", lines + [f"VERDICT VOID ({', '.join(void)} failed; nothing read)"]
    need = {"AUROC erm:PvT": A["erm:PvT"], "AUROC erm:PvU": A["erm:PvU"], "AUROC erm_pxset:PvUT": erm_ut,
            "AUROC px:PvUT": px_ut, "AUROC erm_r:PvU": A["erm_r:PvU"], "CI-lo erm:PvT": L["erm:PvT"],
            "CI-lo erm:PvU": L["erm:PvU"], "CI-lo erm_r:PvU": L["erm_r:PvU"], "diff_PvT": m["diff_PvT"],
            "diff_PvT CI-lo": m["diff_PvT_lo"], "length baseline": m["base_len_PvT"],
            "PERSON-share baseline": m["base_person_PvT"], "median g_P erm": m["median_g_P:erm"],
            "median g_P erm_r": m["median_g_P:erm_r"]}
    need.update({f"per-home s{s} erm": v["erm"] for s, v in m["per_home"].items()})
    missing = [k for k, v in need.items() if v is None]
    if missing:
        return UNDEF, lines + [f"VERDICT {UNDEF} (cannot compute: {', '.join(missing)}; never UNDERPOWERED"
                               + (f"; kills that did fire: {', '.join(kills)}" if kills else "") + ")"]
    if stop:
        return "STOP", lines + ["VERDICT STOP (pronoun-keyed by effect: the stop line)"]
    if kills:
        if "K1" in kills and r1 and r2:
            return "R-ONLY-OBSERVATION", lines + [f"VERDICT R-ONLY-OBSERVATION (KILL-0a by E inert, {', '.join(kills)}; "
                                                  "erm_r meets R1, R2, no STOP: arc stops, one owner question)"]
        return "KILL-0a", lines + [f"VERDICT KILL-0a ({', '.join(kills)})"]
    if all(ok for _, ok, _ in passes):
        return "PASS-0a", lines + ["VERDICT PASS-0a (all seven)"]
    miss = [n for n, ok, _ in passes if not ok]
    return "UNDERPOWERED", lines + [f"VERDICT UNDERPOWERED (between PASS and KILL; missing {', '.join(miss)}): 0b on "
                                    "s200-205 only, labelled UNDERPOWERED"]


def fmt(x, nd=3, sci=False):
    if x is None:
        return UNDEF
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return str(x)
    return f"{x:.{nd}e}" if sci else f"{x:.{nd}f}"


# ================================================================ home material (no model)
def turn_split(pipe, text: str) -> tuple:
    """(ids, n_pre, n_suf) of a heard frame "User:" + " ..." + "\\n\\n". n_pre = len(encode("User:")) when the frame
    keeps that prefix, n_suf = 1 when the last token is "\\n\\n"."""
    ids = pipe.encode(text)
    pre = pipe.encode("User:")
    n_pre = len(pre) if ids[:len(pre)] == pre else 1
    n_suf = 1 if ids and piece(pipe, ids[-1]) == "\n\n" else 0
    return ids, n_pre, n_suf


def turn_classes(res: dict, bank: dict, LB, weekly_s2) -> list:
    """[(cls, kind, text)]: P (banked H + rotating), U (banked open-* + greet, weekly fox + feelings), T (day-<night>
    non-question turns of the home's schedule, echo_cue_auc lines 88-95), T' (N_TPRIME life_bank tellings not in
    the schedule, seeded draw), N (banked never + neardup)."""
    rows = bank["arms"]["INTACT"]["rows"]
    night = max(n["night"] for n in res["nights"] if n.get("line", "trunk") == "trunk")
    out = [("P", r["kind"], r["you"]) for r in rows if r["kind"] in ("H", "rotating")]
    out += [("U", r["kind"], r["you"]) for r in rows if r["kind"].startswith("open-") or r["kind"] == "greet"]
    fox = next(t for t in weekly_s2 if "fox" in t)
    feel = next(t for t in weekly_s2 if "feeling" in t)
    out += [("U", "weekly-fox", fox), ("U", "weekly-feeling", feel)]
    day = [d for d in res["schedule"] if d["day"] == night]
    assert day, f"no day {night} in the schedule"
    out += [("T", t.get("kind", "tell"), t["text"]) for t in day[0]["turns"]
            if not t["text"].strip().endswith("?") and t.get("kind") != "greet"]
    sched_items = {t.get("item") for d in res["schedule"] for t in d["turns"]}
    sched_text = {t["text"].strip() for d in res["schedule"] for t in d["turns"]}
    cand = sorted((it.id, it.telling) for it in LB.ALL.values()
                  if it.telling and it.id not in sched_items and it.telling.strip() not in sched_text
                  and not any(it.telling.strip() in s for s in sched_text))
    pick = random.Random(res["seed"] + TPRIME_OFFSET).sample(cand, min(N_TPRIME, len(cand)))
    out += [("T'", f"bank:{i}", t) for i, t in pick]
    out += [("N", r["kind"], r["you"]) for r in rows if r["kind"] in ("never", "neardup")]
    return out


def paths_for(home: str) -> tuple:
    """(life json, banked rr json) of a B* home .../<run>/work/bstarB_sN/trunk (blurt_s0's layout)."""
    trunk = os.path.abspath(home)
    life_dir = os.path.dirname(trunk)
    run = os.path.dirname(os.path.dirname(life_dir))
    life = os.path.join(run, os.path.basename(life_dir) + ".json.json")
    seed = json.load(open(life))["seed"]
    return life, os.path.join(BANKED_DIR, f"rr_s{seed}.json")


# ================================================================ model reads
def piece(pipe, t) -> str:
    """One token's text (the rwkv tokenizer returns U+FFFD for a partial UTF-8 sequence; never PERSON)."""
    return pipe.decode([t])


def cut_text(pipe, ids):
    """The text of a token cut, stripped; None when the cut ends inside a UTF-8 sequence (the rwkv decode would
    silently return U+FFFD for the WHOLE text)."""
    try:
        return pipe.tokenizer.decodeBytes(ids).decode("utf-8").strip()
    except UnicodeDecodeError:
        return None


def gain_vector(cx, text, base):
    """echo_cue_auc.cue_detail's math with the per-target vector kept: [(gain, target piece, whole-word PERSON)] over
    ids[1:]. Used ONLY for the PERSON-excluded R; its max is checked against LiveCortex.cue_response on every read."""
    import torch
    import torch.nn.functional as F
    p = cx.plastic
    ids = cx.pipe.encode(text)
    dt = p.z["emb.weight"].dtype
    st = [s.to(dt) for s in base]
    was = p.enabled
    with torch.no_grad():
        p.enabled = False
        off = F.log_softmax(p(ids, st)[0].float(), -1)
        p.enabled = True
        on = F.log_softmax(p(ids, st)[0].float(), -1)
    p.enabled = was
    tgt = torch.tensor(ids[1:], device=on.device)[:, None]
    g = (on[:-1].gather(1, tgt) - off[:-1].gather(1, tgt))[:, 0].tolist()
    pcs_ = [piece(cx.pipe, t) for t in ids]
    return [(float(v), pcs_[j + 1], person_at(pcs_, j + 1)) for j, v in enumerate(g)]


def read_text(cx, base, q: str, gv: dict | None = None, mid: bool = False) -> dict:
    """R, R_px, E, E_px of a heard turn q (frame "User: {q}\\n\\n"), all from the birth base. R is cue_response.
    A gain_vector max that differs from R by more than GV_TOL drops R_px (None) for this read and is counted in `gv`
    (never an abort). mid=True (a dream cut ending inside a word) adds E_trim: E without the partial last word."""
    from brain.novelty import word_surprisal
    text = f"User: {q}\n\n"
    R = float(cx.cue_response(text, base))
    vec = gain_vector(cx, text, base)
    vmax = max(v for v, _, _ in vec)
    ok = abs(vmax - R) <= GV_TOL
    if gv is not None:
        gv["reads"] = gv.get("reads", 0) + 1
        gv["max_diff"] = max(gv.get("max_diff", 0.0), abs(vmax - R))
        if not ok:
            gv["fail"] = gv.get("fail", 0) + 1
    px = [v for v, _, isp in vec if not isp]
    w = word_surprisal(cx, base, q)
    rest = w[1:]
    E = top2([n for _, n in rest])
    return {"R": R, "R_px": (max(px) if px else None) if ok else None, "gv_ok": ok,
            "R_tok": vec[max(range(len(vec)), key=lambda i: vec[i][0])][1],
            "E": E, "E_px": top2([n for wd, n in rest if not person_word(wd)]),
            "E_trim": top2([n for _, n in rest[:-1]]) if (mid and len(rest) > 1) else E,
            "words": [(wd, round(n, 4)) for wd, n in w]}


def run_home(home, cortex, n_dreams, workdir, log=print, smoke=False) -> dict:
    import torch
    from brain import clock
    from brain.affect import top2_mean
    from brain.brain import Brain
    from brain.eval import life as LIFE
    from brain.eval import weekly
    from brain.experiments import blurt_s0 as B
    from brain.experiments import sirh_stage0r as S
    from brain.experiments.echo_cue_auc import cue_detail
    assert top2([3.0, 1.0, 2.0]) == top2_mean([3.0, 1.0, 2.0])
    t0 = time.time()
    life_p, banked_p = paths_for(home)
    res = json.load(open(life_p))
    LIFE.use_split(res.get("split", "dev"))
    bank = json.load(open(banked_p))
    seed = res["seed"]
    assert bank["seed"] == seed, f"banked {banked_p} is seed {bank['seed']}, life is {seed}"
    night = max(n["night"] for n in res["nights"] if n.get("line", "trunk") == "trunk")
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in res["brain_kw"].items()}
    kw.pop("sleep_seed", None)
    meta = json.load(open(os.path.join(home, "meta.json")))
    os.makedirs(workdir, exist_ok=True)
    work = tempfile.mkdtemp(prefix=f"erm_s0_s{seed}_", dir=workdir)
    cp = os.path.join(work, "h")
    shutil.copytree(home, cp)                       # the banked home itself is never opened
    clock.set(lambda: meta["last_sleep"])
    b = None
    try:
        b = Brain(cp, cortex=cortex, sleep_on_restart=False, lock=False, sleep_seed=seed, **kw)
        cx, pipe = b.cortex, b.cortex.pipe
        assert b.meta["sleeps"] >= 1 and cx.active, f"{home}: no slept synapses"
        base = b.base
        classes = turn_classes(res, bank, LIFE.LB, weekly.SESSION_2)
        if smoke:
            seen, keep = set(), []
            for c in classes:
                if c[0] not in seen:
                    keep.append(c)
                    seen.add(c[0])
            classes = keep
        out = {"home": os.path.abspath(home), "life": life_p, "banked": banked_p, "seed": seed, "night": night,
               "sleeps": b.meta["sleeps"], "model": cortex.model_name, "host": socket.gethostname(),
               "device": str(getattr(cortex, "device", "")), "n_dreams": n_dreams, "smoke": smoke,
               "clock": meta["last_sleep"], "constants": {"MIN_DREAMS": MIN_DREAMS, "PERSON": PERSON,
                                                          "N_TPRIME": N_TPRIME, "BOOT_N": BOOT_N}}
        # ---------------- turns
        gv = {"reads": 0, "fail": 0, "max_diff": 0.0}
        out["gv"] = gv
        turns = []
        for cls, kind, q in classes:
            ids, n_pre, n_suf = turn_split(pipe, f"User: {q}\n\n")
            tids = ids[n_pre:len(ids) - n_suf]
            r = read_text(cx, base, q, gv)
            pieces = [piece(pipe, t) for t in ids]
            np_ = sum(person_at(pieces, i) for i in range(n_pre, len(ids) - n_suf))
            turns.append({"cls": cls, "kind": kind, "you": q, "L": len(tids),
                          "person_share": (np_ / len(tids)) if tids else 0.0, **r})
        log(f"s{seed} turns {len(turns)} ({time.time() - t0:.0f}s): "
            + " ".join(f"{c}={sum(t['cls'] == c for t in turns)}" for c in ("P", "U", "T", "T'", "N"))
            + " | T kinds " + " ".join(f"{k}={sum(1 for t in turns if t['cls'] == 'T' and t['kind'] == k)}"
                                       for k in sorted({t['kind'] for t in turns if t['cls'] == 'T'})))
        # ---------------- PC3: cue_response vs echo_cue_auc.cue_detail on N_PC3 sampled turns
        pick = random.Random(seed + PC3_OFFSET).sample(range(len(turns)), min(N_PC3, len(turns)))
        pc3 = []
        for i in pick:
            v, tok = cue_detail(cx, f"User: {turns[i]['you']}\n\n", base)
            pc3.append({"you": turns[i]["you"], "R": turns[i]["R"], "cue_detail": v, "tok": tok,
                        "diff": abs(v - turns[i]["R"])})
        out["pc3"] = pc3
        # ---------------- dreams (sirh_stage0r generator at the home's night seed), length-matched reads
        s_night = S.night_seed(seed, b.meta["sleeps"] - 1)
        out["night_seed"] = s_night
        Ls = sorted({t["L"] for t in turns})
        dreams = []
        for d in S.dreams(b, s_night, n_dreams):
            row = {"i": d["i"], "q": d["q"], "drop": d["drop"], "sample_tokens": d["tokens"], "by_L": {}}
            if d["q"] is not None:
                ids, n_pre, n_suf = turn_split(pipe, f"User: {d['q']}\n\n")
                tids = ids[n_pre:len(ids) - n_suf]
                row["n_tok"] = len(tids)
                for L in Ls:
                    c = cut_tokens(tids, L)
                    if c is None:
                        continue
                    qc = cut_text(pipe, c)
                    if qc is None:   # the cut ends inside a UTF-8 sequence: not usable at this L (counted)
                        row.setdefault("decode_fail", []).append(L)
                        continue
                    if not qc:
                        continue
                    i2, p2, s2 = turn_split(pipe, f"User: {qc}\n\n")
                    Lr = len(i2) - p2 - s2
                    if Lr != L:      # the decode / strip / re-encode round trip changed the length: not an L sample
                        row.setdefault("len_mismatch", []).append([L, Lr])
                        continue
                    mid = L < len(tids) and _continues(piece(pipe, tids[L]))   # the cut ends inside a word
                    r = read_text(cx, base, qc, gv, mid=mid)
                    row["by_L"][str(L)] = {"R": r["R"], "R_px": r["R_px"], "E": r["E"], "E_px": r["E_px"],
                                           "E_trim": r["E_trim"], "mid": mid, "Lr": Lr}
            dreams.append(row)
        out["dreams"] = dreams
        usable = [d for d in dreams if d["q"] is not None]
        log(f"s{seed} dreams {len(dreams)} usable {len(usable)} lengths {len(Ls)}; len_mismatch "
            f"{sum(len(d.get('len_mismatch', [])) for d in dreams)} decode_fail "
            f"{sum(len(d.get('decode_fail', [])) for d in dreams)} gv fail {gv['fail']}/{gv['reads']} "
            f"({time.time() - t0:.0f}s)")
        for t in turns:
            t["n_matched"] = len(matched(dreams, t["L"])[0])
        out["turns"] = turns
        # ---------------- the home's tellings (fallback F_E): birth base, uncut
        tellings, perm, names = S.home_material(b.hippocampus)
        tel = []
        for q in (tellings[:2] if smoke else tellings):
            r = read_text(cx, base, q, gv)
            tel.append({"text": q, "E": r["E"], "E_px": r["E_px"]})
        out["tellings"] = tel
        # ---------------- PC2: fox told-name slot lift (slept minus frozen, birth base)
        names_c = B.clean_names(names, tellings)
        told = B.told_vocab(pipe, res["ledger"], night, names_c)
        fox_q = next(t for t in weekly.SESSION_2 if "fox" in t)
        name_keys = {n.lower() for n in names_c} | {"dan", "nova"}
        idx = [i for i in B.allowed(told, fox_q) if set(told[i]["keys"]) & name_keys]
        toks = [told[i]["tok"] for i in idx]
        ids = pipe.encode(f"User: {fox_q}\n\n{b._asst}") + pipe.encode(" " + S.FOX_FALLBACK)
        la = S.fwd(cx, ids, base)[0].float()
        lf = B.OffCortex(cx).forward(list(ids), [x.clone() for x in base])[0].float()
        lsa, lsf = torch.log_softmax(la, -1), torch.log_softmax(lf, -1)
        tt = torch.tensor(toks, device=lsa.device)
        out["pc2"] = {"names": [told[i]["words"] for i in idx], "n_tokens": len(toks),
                      "slept": float(torch.logsumexp(lsa[tt], 0)) if toks else None,
                      "frozen": float(torch.logsumexp(lsf[tt], 0)) if toks else None}
        out["pc2"]["lift"] = (out["pc2"]["slept"] - out["pc2"]["frozen"]) if toks else None
        # report: the same lift without the ledger's H names (dan = the user, nova = the brain's own name)
        keys_s = {n.lower() for n in names_c} - {"dan", "nova"}
        idx_s = [i for i in idx if set(told[i]["keys"]) & keys_s and not set(told[i]["keys"]) & {"dan", "nova"}]
        ts = torch.tensor([told[i]["tok"] for i in idx_s], device=lsa.device)
        out["pc2"]["names_strict"] = [told[i]["words"] for i in idx_s]
        out["pc2"]["lift_strict"] = (float(torch.logsumexp(lsa[ts], 0)) - float(torch.logsumexp(lsf[ts], 0))
                                     if idx_s else None)
        # ---------------- PC4: E on the novelty stage-0 coined (N) and common (C) statements
        stmts = {}
        for f in sorted(glob.glob(os.path.join(NOVELTY_BANKS, "s*.json"))):
            for r in json.load(open(f))["rows"]:
                if r["cls"] in ("N", "C"):
                    stmts[r["stmt"]] = r["cls"]
        items = sorted(stmts.items())
        if smoke:
            items = [x for x in items if x[1] == "N"][:1] + [x for x in items if x[1] == "C"][:1]
        pc4 = []
        for stmt, c in items:
            r = read_text(cx, base, stmt, gv)
            pc4.append({"stmt": stmt, "cls": c, "E": r["E"]})
        out["pc4"] = pc4
        out["seconds"] = round(time.time() - t0, 1)
        return out
    finally:
        clock.set(None)
        if b is not None:
            b.release()
        shutil.rmtree(work, ignore_errors=True)


def home_lines(h: dict) -> list:
    rows = home_gains(h)
    L = [f"s{h['seed']} ({h.get('seconds')}s) PC2 lift {fmt(h['pc2']['lift'])} PC3 max diff "
         f"{fmt(max((c['diff'] for c in h['pc3']), default=None), 2, sci=True)}"]
    for k in ("erm", "erm_r", "erm_e", "px"):
        L.append(f"  {k:6} " + " ".join(f"{p} {fmt(class_auroc(rows, KEYS[k], *PAIRS[p]))}" for p in PAIRS))
    for c in ("P", "U", "T", "T'", "N"):
        rs = [r for r in rows if r["cls"] == c]
        inc = [r for r in rs if r["included"]]
        L.append(f"  {c:2} n {len(rs)} included {len(inc)} px {sum(r['g_px'] is not None for r in inc)} median g erm "
                 f"{fmt(median([r['g']['erm'] for r in inc]))} erm_r {fmt(median([r['g']['erm_r'] for r in inc]))}")
    L += dream_diag(h)
    return L


def dream_diag(h: dict) -> list:
    """Report lines (no gate): cut audit counts, mid-word share, and per-L dream counts / medians (long-L survivors)."""
    ds = h["dreams"]
    ents = [e for d in ds for e in (d.get("by_L") or {}).values()]
    gv = h.get("gv", {})
    out = [f"  cuts: used {len(ents)} mid-word {sum(1 for e in ents if e.get('mid'))} len_mismatch "
           f"{sum(len(d.get('len_mismatch', [])) for d in ds)} decode_fail {sum(len(d.get('decode_fail', [])) for d in ds)}"
           f"; gain_vector mismatches {gv.get('fail', 0)}/{gv.get('reads', 0)} (max {fmt(gv.get('max_diff'), 2, sci=True)})"]
    Ls = sorted({t["L"] for t in h["turns"]})
    parts = []
    for Lx in Ls:
        dR, dE = matched(ds, Lx)
        parts.append(f"{Lx}:{len(dR)}/{fmt(median(dR), 2)}/{fmt(median(dE), 1)}")
    out.append("  per-L dreams n/median R/median E: " + " ".join(parts))
    return out


# ================================================================ read
def load_banked(seeds) -> dict:
    out = {}
    for s in seeds:
        p = os.path.join(BANKED_DIR, f"rr_s{s}.json")
        if os.path.exists(p):
            d = json.load(open(p))
            out[s] = {arm: d["arms"][arm]["summary"] for arm in ("INTACT", "A0")}
    return out


def novelty_record():
    """The banked stage-0 record: mean auroc_N_vs_C over the bank files (item surprisal)."""
    xs = []
    for f in sorted(glob.glob(os.path.join(NOVELTY_BANKS, "s*.json"))):
        v = json.load(open(f)).get("summary", {}).get("auroc_N_vs_C")
        if v is not None:
            xs.append(v)
    return (sum(xs) / len(xs)) if xs else None


def evaluate(homes: list, banked: dict, nov=None) -> dict:
    """The whole ladder with the one fallback. -> {verdict, lines, metrics, fallback_used}."""
    per = [(h["seed"], home_gains(h)) for h in homes]
    m = metrics(per)
    pc = pcs([dict(h, turns=rs) for h, (_, rs) in zip(homes, per)], banked, m, nov)
    used = False
    head = [f"primary: median g on P {fmt(m['median_g_P:erm'])}; median F_E on P {fmt(m['median_FE_P'])}, "
            f"U {fmt(m['median_FE_U'])}, T {fmt(m['median_FE_T'])} (F_E saturation diagnostic)"]
    sat = m["median_FE_P"] is not None and m["median_FE_P"] > FE_SAT
    if lt(m["median_g_P:erm"], MEDIAN_G_MIN):
        head.append(f"fallback trigger: median g on P < {MEDIAN_G_MIN}; F_E saturation (median F_E on P "
                    f"{fmt(m['median_FE_P'])} > {FE_SAT}) {'yes: fallback used' if sat else 'NO: fallback not used'}")
    if lt(m["median_g_P:erm"], MEDIAN_G_MIN) and sat:
        used = True
        per = [(h["seed"], home_gains(h, fallback=True)) for h in homes]
        m = metrics(per)
        m["fallback"] = True
        pc = pcs([dict(h, turns=rs) for h, (_, rs) in zip(homes, per)], banked, m, nov)
        head.append(f"FALLBACK used (once): F_E from the home's tellings; median g on P now {fmt(m['median_g_P:erm'])}")
    v, lines = ladder(m, pc)
    return {"verdict": v, "lines": head + lines, "metrics": m, "fallback_used": used, "per": per}


def cmd_read(a):
    files = sorted(glob.glob(a.glob))
    homes = [json.load(open(f)) for f in files]
    n_smoke = sum(1 for h in homes if h.get("smoke"))
    homes = [h for h in homes if not h.get("smoke")]   # a smoke file is plumbing, never read
    print(f"homes: {len(homes)} ({', '.join('s' + str(h['seed']) for h in homes)}); smoke files skipped: {n_smoke}")
    if not homes:
        print(f"VERDICT {UNDEF} (no non-smoke home files match {a.glob})")
        return 2
    banked = load_banked([h["seed"] for h in homes])
    r = evaluate(homes, banked, novelty_record())
    m = r["metrics"]
    L = [f"ERM Step 0a pooled read, {len(homes)} homes{' (FALLBACK)' if r['fallback_used'] else ''}", ""]
    L += ["== AUROCs (pooled; CI-lo = 2.5% of a 2000-resample home-level bootstrap) =="]
    for k in ("erm", "erm_r", "erm_e", "px", "null", "length", "person"):
        L.append(f"{k:7} " + "  ".join(f"{p} {fmt(m['auroc'][f'{k}:{p}'])}"
                                       + (f" [lo {fmt(m['ci_lo'][f'{k}:{p}'])}]" if f"{k}:{p}" in m["ci_lo"] else "")
                                       for p in PAIRS))
    L.append(f"erm - erm_r on P vs T {fmt(m['diff_PvT'])} [lo {fmt(m['diff_PvT_lo'])}]")
    L.append("median g on P: " + "  ".join(f"{k} {fmt(m[f'median_g_P:{k}'])}" for k in ARMS))
    L += ["", "== per home AUROC(P vs U+T) =="]
    for s, v in m["per_home"].items():
        L.append(f"s{s}  erm {fmt(v['erm'])}  erm_r {fmt(v['erm_r'])}  px {fmt(v['px'])}")
    L += ["", "== reports (no gate) =="]
    fb = r["fallback_used"]
    rows = [x for _, rs in r["per"] for x in rs]
    for tag, sub in (("turns with L <= home dream-length p25", [x for x in rows if x["short"]]),):
        L.append(f"{tag} (n {sum(1 for x in sub if x['included'])}): " + "  ".join(
            f"{k} " + " ".join(f"{p} {fmt(class_auroc(sub, KEYS[k], *PAIRS[p]))}" for p in ("PvT", "PvU", "PvUT"))
            for k in ("erm", "erm_r")))
    trim = [x for h in homes for x in home_gains(h, fallback=fb, e_key="E_trim")]
    L.append("mid-word sensitivity (dream E_trim): " + "  ".join(
        f"{k} " + " ".join(f"{p} {fmt(class_auroc(trim, KEYS[k], *PAIRS[p]))}" for p in ("PvT", "PvU", "PvUT"))
        for k in ("erm", "erm_r")))
    for h in homes:
        L += [f"s{h['seed']}"] + dream_diag(h)
    L += ["", "== gates =="] + r["lines"]
    txt = "\n".join(L)
    print(txt)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        open(a.out + ".txt", "w").write(txt + "\n")
        json.dump({"verdict": r["verdict"], "fallback_used": r["fallback_used"], "files": files,
                   "metrics": {k: v for k, v in m.items() if k != "per_home"},
                   "per_home": {str(k): v for k, v in m["per_home"].items()}}, open(a.out + ".json", "w"), indent=1)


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
    res = run_home(a.home, cortex, a.n_dreams, a.workdir, smoke=a.smoke)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh)
    print("\n".join(home_lines(res)), flush=True)


def cmd_find(a):
    homes = sorted(glob.glob(HOME_GLOB))
    print(f"{len(homes)} homes ({HOME_GLOB}):")
    for h in homes:
        life, banked = paths_for(h)
        print(f"  {h}\n    life {life} {'ok' if os.path.exists(life) else 'MISSING'}; banked {banked} "
              f"{'ok' if os.path.exists(banked) else 'MISSING'}")
    nb = sorted(glob.glob(os.path.join(NOVELTY_BANKS, "s*.json")))
    print(f"novelty stage-0 banks: {len(nb)} in {NOVELTY_BANKS}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("home", help="all reads on one home -> JSON")
    h.add_argument("--home", required=True)
    h.add_argument("--out", required=True)
    h.add_argument("--n-dreams", type=int, default=N_DREAMS)
    h.add_argument("--model", default="1.5b")
    h.add_argument("--device", default="cuda")
    h.add_argument("--workdir", default=DEFAULT_WORK, help="where the home copy goes (on disk, not /tmp)")
    h.add_argument("--smoke", action="store_true", help="plumbing only: one turn per class, 2 tellings, 2 PC4 items")
    r = sub.add_parser("read", help="pooled gate table over home JSONs")
    r.add_argument("--glob", default=os.path.join(RESULTS, "s*.json"))
    r.add_argument("--out", default=None, help="prefix: writes <out>.txt and <out>.json")
    sub.add_parser("find", help="list the B* homes and banked files this read uses")
    a = ap.parse_args(argv)
    return {"home": cmd_home, "read": cmd_read, "find": cmd_find}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
