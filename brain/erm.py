# Capability: Episodic recall (expression of the slept synapses)
# Record: brain/research/2026-12-11-next-arc-design-round.md (sections 4, 6),
#   brain/research/2026-12-13-erm-r-plumbing-0b-prereg.md (the R-only gate run as plumbing),
#   brain/research/2026-12-13-hil-0b-prereg.md (hil / hilshuf: B*-licensed gains) and
#   brain/research/2026-12-15-sbl-0b-prereg.md (hilsb: B* OR the S_all top-1 candidate's rho)
# Expected-fail: likely (prereg: PASS-0b about 35%); encoding vs retrieval mode is MISSING (PREREQUISITES item 5)
"""Expression mode: a wake-side gain g in [0, 1] on every slept low-rank term of the cortex (PlasticCortex.expr_gain),
for one heard turn's read and its reply only (Brain(expression_mode=...), switch, default None = this module is never
imported). Commit and sleep run at full gain; recall runs at full gain (it sits before the gain site).

Per heard turn t (frame "User: {t}\\n\\n", every read from the birth base Brain.base, no recall reinstated):
  R = LiveCortex.cue_response (slept synapses on minus off, max per-token log-prob gain of the turn's own tokens)
  E = top-2 mean of novelty.word_surprisal (first word excluded), frozen cortex
  L = the turn's own token count (between "User:" and "\\n\\n")
Criterion: after each night (mode on only) the frozen cortex dreams N_DREAMS "User:" turns from the birth state
(sirh_stage0r.dreams at night_seed(sleep_seed, sleeps - 1), the ERM Step 0a generator); for every L from 1 up to the
largest L with >= MIN_DREAMS dreams of >= L tokens, each such dream is cut to its first L tokens (usable only if the cut
decodes and re-encodes to exactly L tokens, erm_s0's rule) and read the same way. Stored in <home>/erm_calib.pt.
Gain per mode (CDFs over the length-matched dreams, F(x) = share of the sample <= x; erm_s0.gains):
  erm    S = F_R(R) x (1 - F_E(E)), g = F_S(S)       erm_r  S = F_R(R), g = F_S(S)      erm_e  S = 1 - F_E(E), g = F_S(S)
  damp:<c>  g = c (constant; no read, no calibration)
  shuf   g = the conversation's erm_r gains (expression_shuf_from, given by the harness) permuted by an own
         random.Random(sleep_seed + SHUF_OFFSET + sleeps); one per heard turn, in order; g_r is still read and logged
  hil:<g_fire>:<g_nofire>  HIL, hippocampal-index licensing (brain/research/2026-12-13-hil-0b-prereg.md): g = g_fire when
         B* fires on the heard turn (brain/recollection.py: the same bstar call and size bar as the recollection path,
         read from the birth base before the reply; a turn that is not a question, or an empty / lesioned hippocampus,
         does not fire), else g_nofire. No dream read, no calibration.
  hilshuf:<g_fire>:<g_nofire>  the same gains with the home's fire flags (expression_shuf_from, the hil arm's per-turn
         flags given by the harness) permuted by the shuf generator; B* is still read and logged (fire_read)
  hilfix:<g_fire>:<g_nofire>  the same gains on licence flags given verbatim by the harness (expression_shuf_from, one per
         heard turn, no permutation, B* NOT read): the HIL 0b licence controls (every question, told rows only,
         within-class permutations of the hil flags; brain/experiments/hil_0b.py, prereg Amendment A1)
  hilsb:<g_fire>:<g_nofire>  SBL, semantic-recollection licensing (brain/research/2026-12-15-sbl-0b-prereg.md): as hil,
         but the licence fires when B* fires OR the S_all top-1 candidate (recollection.sb_read: a KeyedHippocampus
         S_all view of the same episodes, same skip) has S_all similarity >= SB_SIM and its own B* rho >= SB_RHO
         (recollection.SB_BY_SIZE, declared scaffold)
Length rule (declared): a turn longer than L_max (the largest L with >= MIN_DREAMS usable dreams) uses the CDF at L_max
(R grows with L, so g errs toward open = today's behaviour); a turn at L <= L_max whose own L has < MIN_DREAMS usable
dreams uses the nearest shorter L that has them (else L_max). No calibrated L at all: g = 1.0 (open), flagged.
"""
from __future__ import annotations

import math
import os
import random

CALIB_FILE = "erm_calib.pt"
CALIB_VERSION = 1
N_DREAMS = 128           # == erm_s0.N_DREAMS (test checks)
MIN_DREAMS = 64          # == erm_s0.MIN_DREAMS (test checks)
ARMS = ("erm", "erm_r", "erm_e")
CALIB_KINDS = ("erm", "erm_r", "erm_e", "shuf")   # modes that read R (and E) against the dream CDFs
SHUF_OFFSET = 15485863   # prime; the shuf permutation seed = sleep_seed + SHUF_OFFSET + sleeps
HIL_KINDS = ("hil", "hilshuf", "hilfix", "hilsb")   # licensed gains (no calibration); hilshuf permutes the given fire
#                                            flags, hilfix applies given licence flags verbatim (no B* read), hilsb
#                                            licenses on B* OR the S_all top-1 candidate's rho (SBL, 12-15 prereg)
SHUF_KINDS = ("shuf", "hilshuf", "hilfix")  # the modes that take expression_shuf_from


# ================================================================ the switch value
def _unit(x: str):
    """float(x) if it is a number in [0, 1], else None."""
    try:
        g = float(x)
    except ValueError:
        return None
    return g if not math.isnan(g) and 0.0 <= g <= 1.0 else None


def parse_mode(mode) -> tuple:
    """(kind, constant): None -> (None, None); "erm" | "erm_r" | "erm_e" | "shuf" -> (kind, None);
    "damp:<g>" with 0 <= g <= 1 -> ("damp", g); "hil" | "hilshuf" | "hilfix" | "hilsb" + ":<g_fire>:<g_nofire>" (each
    in [0, 1]) -> (kind, (g_fire, g_nofire)). Anything else raises ValueError."""
    if mode is None:
        return None, None
    if isinstance(mode, str):
        if mode in ARMS or mode == "shuf":
            return mode, None
        if mode.startswith("damp:"):
            g = _unit(mode[5:])
            if g is not None:
                return "damp", g
        kind, _, rest = mode.partition(":")
        if kind in HIL_KINDS and rest.count(":") == 1:
            gf, gn = (_unit(x) for x in rest.split(":"))
            if gf is not None and gn is not None:
                return kind, (gf, gn)
    raise ValueError(f"expression_mode: None, 'erm', 'erm_r', 'erm_e', 'damp:<g>' (0 <= g <= 1), 'shuf', "
                     f"'hil:<g_fire>:<g_nofire>', 'hilshuf:<g_fire>:<g_nofire>', 'hilfix:<g_fire>:<g_nofire>' or "
                     f"'hilsb:<g_fire>:<g_nofire>', not {mode!r}")


def hil_gain(consts: tuple, fire: bool) -> float:
    """HIL's gain for one heard turn: g_fire when B* fired, else g_nofire."""
    return float(consts[0] if fire else consts[1])


def needs_e(kind) -> bool:
    return kind in ("erm", "erm_e")


def arm_of(kind) -> str:
    """The gain formula a kind reads (shuf permutes erm_r gains, prereg)."""
    return "erm_r" if kind == "shuf" else kind


# ================================================================ pure math (moved from brain/experiments/erm_s0.py)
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


def cut_tokens(turn_ids, L):
    """The length-matched cut: the first L turn tokens, None when the dream is shorter than L."""
    return list(turn_ids[:L]) if len(turn_ids) >= L else None


def top2(vals):
    v = sorted((float(x) for x in vals), reverse=True)[:2]
    return sum(v) / len(v) if v else 0.0   # == affect.top2_mean (test checks)


def _continues(piece: str) -> bool:
    """The piece continues the word before it (no leading space; starts with a letter, digit or apostrophe)."""
    return bool(piece) and (piece[0].isalnum() or piece[0] in "'’")


# ================================================================ tokenizer helpers (moved from erm_s0.py)
def piece(pipe, t) -> str:
    """One token's text (the rwkv tokenizer returns U+FFFD for a partial UTF-8 sequence; never PERSON)."""
    return pipe.decode([t])


def cut_text(pipe, ids):
    """The text of a token cut, stripped; None when the cut ends inside a UTF-8 sequence (the rwkv decode would
    silently return U+FFFD for the WHOLE text)."""
    try:
        dec = pipe.tokenizer.decodeBytes(ids) if hasattr(pipe, "tokenizer") else None
        return (dec.decode("utf-8") if dec is not None else pipe.decode(ids)).strip()
    except UnicodeDecodeError:
        return None


def turn_split(pipe, text: str) -> tuple:
    """(ids, n_pre, n_suf) of a heard frame "User:" + " ..." + "\\n\\n". n_pre = len(encode("User:")) when the frame
    keeps that prefix, n_suf = 1 when the last token is "\\n\\n"."""
    ids = pipe.encode(text)
    pre = pipe.encode("User:")
    n_pre = len(pre) if ids[:len(pre)] == pre else 1
    n_suf = 1 if ids and piece(pipe, ids[-1]) == "\n\n" else 0
    return ids, n_pre, n_suf


def turn_tokens(pipe, q: str) -> list:
    """The heard turn's own tokens (between "User:" and "\\n\\n") in the frame "User: {q}\\n\\n"."""
    ids, n_pre, n_suf = turn_split(pipe, f"User: {q}\n\n")
    return ids[n_pre:len(ids) - n_suf]


# ================================================================ reads (the cortex)
def read_r(cx, base, q: str) -> float:
    """R: LiveCortex.cue_response of the heard frame "User: {q}\\n\\n" from `base` (the KILL-A signal)."""
    return float(cx.cue_response(f"User: {q}\n\n", base))


def read_e(cx, base, q: str) -> tuple:
    """(E, words): E = top-2 mean of novelty.word_surprisal with the first word excluded, frozen cortex, from `base`."""
    from brain.novelty import word_surprisal
    w = word_surprisal(cx, base, q)
    return top2([n for _, n in w[1:]]), w


# ================================================================ calibration (after each night, mode on only)
def read_cuts(cx, base, texts, need_e: bool, min_dreams: int | None = None, Ls=None) -> dict:
    """The cut / decode / re-encode / read part of the calibration on a list of dream texts (q, or None for a dropped
    dream). For every L from 1 up to the cap (the largest L with >= min_dreams dreams of >= L turn tokens), or for the
    given Ls, each dream with >= L turn tokens is cut to its first L tokens; a cut is usable only if it decodes and
    re-encodes to exactly L tokens (erm_s0's rule); R (and E when need_e) per usable cut, from `base`.
    {by_L, drops, idx, n_usable}: idx[L] = the usable dream indices in order (by_L[L]["R"][j] is texts[idx[L][j]]'s).
    Read-only (no RNG, no synapse, no state). Used by calibrate() and by the 0b C4 on Step 0a's stored texts."""
    m = MIN_DREAMS if min_dreams is None else int(min_dreams)
    pipe = cx.pipe
    tids = [turn_tokens(pipe, q) if q is not None else None for q in texts]
    lens = [len(t) for t in tids if t]
    by_L, idx, drops = {}, {}, {"decode_fail": 0, "len_mismatch": 0, "empty": 0}

    def at(L):
        R, E, ix = [], [], []
        for i, t in enumerate(tids):
            c = cut_tokens(t, L) if t else None
            if c is None:
                continue
            qc = cut_text(pipe, c)
            if qc is None:
                drops["decode_fail"] += 1
                continue
            if not qc:
                drops["empty"] += 1
                continue
            if len(turn_tokens(pipe, qc)) != L:   # the decode / strip / re-encode round trip changed the length
                drops["len_mismatch"] += 1
                continue
            R.append(read_r(cx, base, qc))
            if need_e:
                E.append(read_e(cx, base, qc)[0])
            ix.append(i)
        by_L[L] = {"R": R, "E": E if need_e else None}
        idx[L] = ix

    if Ls is None:
        L = 1
        while sum(1 for x in lens if x >= L) >= m:
            at(L)
            L += 1
    else:
        for L in Ls:
            at(int(L))
    return {"by_L": by_L, "drops": drops, "idx": idx, "n_usable": len(lens)}


def calibrate(b, need_e: bool, n: int | None = None, min_dreams: int | None = None) -> dict:
    """The dream CDF material of Brain b's current night: n dreams (sirh_stage0r.dreams at
    night_seed(b.sleep_seed, sleeps - 1)), every L from 1 to the cap, R (and E when need_e) per usable cut (read_cuts).
    Read-only: draws no global RNG (_sample_prior forks np and torch), writes no synapse and no state."""
    from brain.experiments import sirh_stage0r as S
    n = N_DREAMS if n is None else int(n)
    m = MIN_DREAMS if min_dreams is None else int(min_dreams)
    s = S.night_seed(b.sleep_seed, b.meta["sleeps"] - 1)
    ds = S.dreams(b, s, n)
    r = read_cuts(b.cortex, b.base, [d["q"] for d in ds], need_e, m)
    by_L = r["by_L"]
    ok = [k for k, v in by_L.items() if len(v["R"]) >= m]
    return {"version": CALIB_VERSION, "night_seed": s, "sleeps": int(b.meta["sleeps"]), "n_dreams": n, "min_dreams": m,
            "need_e": bool(need_e), "cortex_model": getattr(b, "cortex_model", None),
            "dreams": [{"q": d["q"], "drop": d["drop"], "tokens": d["tokens"]} for d in ds],
            "n_usable": r["n_usable"], "drops": r["drops"], "by_L": by_L, "L_max": max(ok) if ok else None}


def save_calib(home: str, calib: dict):
    import torch
    path = os.path.join(home, CALIB_FILE)
    torch.save(calib, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_calib(home: str):
    import torch
    path = os.path.join(home, CALIB_FILE)
    if not os.path.exists(path):
        return None
    return torch.load(path, weights_only=True)


def calib_fits(calib, sleeps: int, need_e: bool, n: int | None = None, min_dreams: int | None = None) -> bool:
    """The stored calibration belongs to this night, carries E if needed and used the current N / MIN."""
    return (calib is not None and calib.get("version") == CALIB_VERSION and calib.get("sleeps") == sleeps
            and (calib.get("need_e") or not need_e)
            and calib.get("n_dreams") == (N_DREAMS if n is None else n)
            and calib.get("min_dreams") == (MIN_DREAMS if min_dreams is None else min_dreams))


# ================================================================ the per-turn gain
def pick_L(calib: dict, L: int):
    """The dream length whose CDF a turn of L tokens uses (the declared length rule; None = no calibrated L)."""
    m, lmax = calib["min_dreams"], calib["L_max"]
    if lmax is None:
        return None
    if L >= lmax:
        return lmax
    for k in range(L, 0, -1):
        v = calib["by_L"].get(k)
        if v is not None and len(v["R"]) >= m:
            return k
    return lmax


def turn_gain(calib, kind: str, R: float, E, L: int) -> dict:
    """{g, S, F_R, F_E, L_used} of one heard turn for a calibrated kind (erm / erm_r / erm_e / shuf -> erm_r)."""
    arm = arm_of(kind)
    if calib is None:
        return {"g": 1.0, "S": None, "F_R": None, "F_E": None, "L_used": None, "open": "uncalibrated"}
    Lu = pick_L(calib, L)
    if Lu is None:
        return {"g": 1.0, "S": None, "F_R": None, "F_E": None, "L_used": None, "open": "no calibrated length"}
    v = calib["by_L"][Lu]
    dR = v["R"]
    dE = v["E"] if (needs_e(arm) and v["E"] is not None) else [0.0] * len(dR)
    out = gains(R, 0.0 if E is None else E, dR, dE, arms=(arm,))
    fe = out["F_E"] if needs_e(arm) else None
    return {"g": out[arm], "S": s_score(arm, out["F_R"], out["F_E"] if fe is not None else 0.0), "F_R": out["F_R"],
            "F_E": fe, "L_used": Lu}


def shuf_order(source, seed: int) -> list:
    """The conversation's erm_r gains (hilshuf: fire flags as 0 / 1) permuted by an own generator (never the global
    streams)."""
    out = [float(x) for x in source]
    random.Random(seed).shuffle(out)
    return out
