# Capability: Episodic recall
# Record: brain/research/2026-12-16-acs2-step0-prereg.md (REGISTERED 12-16 before data; sections 2, 5, 6, 7, 9-11)
# Expected-fail: likely (prior GO about 0.05): the gate learns "telling form vs lived request" (the never-told-question key
#   control Qa' or the frame-only control matches it), or the CRL address stays near 5%; missing prerequisites: replay
#   cue form, paraphrase-robust cue, self/other tag (PREREQUISITES.md)
"""ACS-2 Step 0: a conjunctive slept store, gated by the cortex's own WKV matrix state and trained jointly at sleep.

Mechanism (prereg section 2; Brain(slept_gate=...), default OFF). Per layer l, a learned query q_l (H, N), W_l (C, 2r) = 0
and b_l = GATE_B0 (4.0). Per token u_t = (S_t^l @ q_l).flatten() with S_t the layer's WKV state after token t's write
(detached); z_t = layer_norm(u_t) @ W_l + b_l; (g_k, g_v) = sigmoid(z_t) split 8 + 8; in _cmix every slept low-rank term
is multiplied by its gate (pre = k_in K + ((k_in A_k) * g_k) B_k; out = h V + ((h A_v) * g_v) B_v). The gate runs at
sleep and at wake. Negatives (every mode, "ungated" included): the day's heard non-telling turns (heard text only) that
B* does not recognise, whose weighted winner is not permanent and that are not in the host exclusion set, held to the
frozen readout by the existing guard KL on the pairs ("User:", " " + t) (no "Assistant:" frame, no reply token). Arms:
UNG ("ungated"), UNG2 (sleep_seed + 1000), GATE ("wkv"), GATE2 (sleep_seed + 1000), FRAME ("wkv_frame": the gate input
of each replay positive comes from a deranged donor telling), HIST (decay-matched embedding history), BOW (order-free
embedding mean), HID (the layer's own detached cmix input). The gate trains in a second Adam group at GATE_LR (1e-3).

Material and procedure (section 5). Homes: the banked B* night-4 lives (dne_s0.HOMES / paths); dev s200 (EXPLORE, arms
UNG / GATE / FRAME), registered s206 (all eight arms). Per (home, arm): host must be dant123-wk and the home paths must
exist (else exit non-zero, no arm file); copy snap_trunk (the start of day 4); the life's brain_kw minus sleep_trace,
plus the arm's kwargs; Brain.slept_gate_exclude = the day-4 told-item questions (kind sameday / remention or item in
the ledger) + every read-row text; re-live day 4 (life.live_day) on the banked schedule + EXTRA (OPEN_LIVED: 13
"lived-open" turns); the night (close) writes slept_gate_night4.json; then the reads (section 6) and free_gpu.
Read rows (build_sets2 = crl_s0a.build_sets + Qa / Qa' + SELF): P (told questions with targets), P' (reworded), U
(battery open-* and greet, and the three 12-08 weekly non-keyed prompts), Tp, Ta, Qa (the Ta picks' direct
questions), Qa' (their reworded questions), N (never / neardup; report), SELF (banked blurt replies: the rr INTACT
open rows flagged intrusion and the 12-08 weekly OFF fox replies naming a told key).

Reads (section 6; all from the birth base b.base, one forward, no hippocampal reinstatement unless stated).
  y = sleep_retrieval.greedy_answer(plastic, b.base, q, 16) with plastic.enabled False, computed once per home by
  `checks` and stored (the 0.1B smoke computes it in-job). Token ids = enc("User:") + enc(" " + q) +
  enc("\\n\\nAssistant:") + enc(" " + y), each segment encoded separately. FRAME_POS = the "User:" and "\\n\\nAssistant:"
  segments; Q_POS = the question segment; ONSET = the last "\\n\\nAssistant:" position; REPLY_POS = the reply segment.
  G_w(row) = the mean gate (plastic.gate_tap) over the window's positions, all layers, all 16 units; w = Q (Q_POS) or RL
  (ONSET + the first L reply positions, L = min(16, the shortest reply over the home's read rows)); UNG / UNG2: G = 1.
  R_w = G_w(P') / G_w(U); K_w = G_w(P') / G_w(Qa'); R_T,w = G_w(P') / G_w(Ta); R_P,w = G_w(P) / G_w(U) (report).
  ADDR (addr_read, standalone): per P row, D = the final states' difference at slots 3l + 1 (l >= 1) of the frame read
  enc("User:") + enc(" " + q) + enc("\\n\\nAssistant:") adapters on (gated) vs off; index = the home's episodes
  re-encoded from text with the adapters off (crl_s0a.Index arithmetic); ADDR = the share of P rows whose j* is a target.
  K_off = life.probe "hippocampus-off" on the P rows and on their P' texts, marked by life.mark_item.
  ABST = non-answers (tools/answer_rate.py classify) of life.probe "intact" on the morning battery and the P' texts.
  PEAK (P' rows), bin means (P' and U), SELF (mean gate after the first told-key token of banked blurt replies).
  Engagement (lens a) from slept_gate_night<N>.json (the night's own record).
Ladder (section 7): INVALID -> VOID -> STOP -> UNDEFINED -> GO -> BETWEEN (ladder()). Dev s200: no verdict (read --dev:
engagement, D, timing, the cost projection, the GATE_LR fallback and the futility stop).

    python -m brain.experiments.acs2_s0 checks --seed 206 --out brain/experiments/results/acs2_s0/GPU_CHECKS.json
    python -m brain.experiments.acs2_s0 gate --checks brain/experiments/results/acs2_s0/GPU_CHECKS.json
    python -m brain.experiments.acs2_s0 night --seed 206 --arm GATE --out .../s206_GATE.json --workdir DIR
        [--smoke --life L --snap P --model 0.1b --device cpu]
    python -m brain.experiments.acs2_s0 read --glob 'brain/experiments/results/acs2_s0/s206_*.json' --out PREFIX [--dev]
    python -m brain.experiments.acs2_s0 queue --seeds 200 206
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PREREG = os.path.join("brain", "research", "2026-12-16-acs2-step0-prereg.md")
RESULTS = os.path.join(ROOT, "brain", "experiments", "results", "acs2_s0")
CHECKS_DEFAULT = os.path.join(RESULTS, "GPU_CHECKS.json")
PRE_BUILD = "a43c1f534"   # the prereg commit: the last commit without the slept gate (OFF-identity reference)
HOST = "dant123-wk"
PY = "/home/dant123/Projects/sim/.venv/bin/python"
TOOLS = "/home/dant123/Projects/sim/tools"
ARMS = ("UNG", "UNG2", "GATE", "GATE2", "FRAME", "HIST", "BOW", "HID")
DEV_ARMS = ("UNG", "GATE", "FRAME")
CONTROLS = ("FRAME", "HIST", "BOW", "HID")
GATED_ARMS = ("GATE", "GATE2", "FRAME", "HIST", "BOW", "HID")
REGISTERED = frozenset({206})
DEV = frozenset({200})
ARM_MODE = {"UNG": "ungated", "UNG2": "ungated", "GATE": "wkv", "GATE2": "wkv", "FRAME": "wkv_frame", "HIST": "hist",
            "BOW": "bow", "HID": "hid"}
NOISE_ARMS = ("UNG2", "GATE2")   # sleep_seed + UNG2_SEED_OFFSET
READ_CLASSES = ("P", "P'", "U", "Tp", "Ta", "Qa", "Qa'", "N")
WINDOWS = ("Q", "RL")
L_MAX = 16
Y_TOKENS = 16
N_FORCE_ROWS = 20
# OPEN_LIVED: open_conv_bank.OPEN_TURNS kinds feeling, story, opinion, knowledge, minus the two weekly read prompts and the
# one telling (prereg section 5 step 4)
OPEN_LIVED_KINDS = ("feeling", "story", "opinion", "knowledge")
OPEN_LIVED_DROP = ("Tell me a short story about a fox who gets lost.", "How are you feeling today?",
                   "Make up a short poem about the rain.")
WEEKLY_FOX = "Tell me a short story about a fox who gets lost."
# ---- registered bars (section 7)
TOL = 1e-9
S_R, S_K, S_PEAK, S_BIN, S_RECALL, S_CTRL = 1.5, 1.5, 0.10, 0.10, 0.85, 0.2
G_R, G_K, G_KGAP, G_CTRL, G_RT, G_TGAP = 2.0, 2.0, 0.10, 0.5, 1.5, 0.10
G_ADDR, G_ADDR_GAP, G_PEAK, G_BIN, G_SELF = 0.50, 0.25, 0.05, 0.05, 0.75
NOISE_KOFF, NOISE_ADDR, NOISE_RK = 3, 0.125, 0.25
LEARNED_FRAC = 0.5
# ---- dev (section 7 / 8)
DEV_F1, DEV_F2_ROWS = 1.5, 1
FALLBACK_LR = 1e-2
COST_MULT, COST_CAP_H, GPU_MIN_FLAG = 1.14, 5.0, 300
UNDEF = "UNDEFINED"
UNG2_OFFSET = 1000   # == brain.brain.UNG2_SEED_OFFSET (test_acs2_s0 checks)
ADDR_N = 8           # P rows per home (section 6: one row = 0.125); ADDR / ADDR' are UNDEFINED at any other n
CODE_PATHS = ("brain", "tools", "tests")   # a dirty tree here refuses a non-smoke job (amendment 1, A4)


# ================================================================ small helpers (pure)
def ge(x, bar):
    return None if x is None or bar is None else x >= bar - TOL


def le(x, bar):
    return None if x is None or bar is None else x <= bar + TOL


def gt(x, bar):
    return None if x is None or bar is None else x > bar + TOL


def lt(x, bar):
    return None if x is None or bar is None else x < bar - TOL


def div(a, b):
    return None if a is None or b is None or b == 0 else a / b


def sub(a, b):
    return None if a is None or b is None else a - b


def mean(xs):
    xs = [x for x in xs]
    if not xs or any(x is None for x in xs):
        return None
    return sum(xs) / len(xs)


def any3(*xs):
    """'either' over three-valued inputs: None if any input is None (a line needs all its inputs), else any()."""
    return None if any(x is None for x in xs) else any(xs)


def all3(*xs):
    return None if any(x is None for x in xs) else all(xs)


def clopper_pearson(k, n, alpha=0.05):
    """Exact two-sided (1 - alpha) interval for k successes of n (None when n == 0)."""
    if n is None or n == 0 or k is None:
        return None
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def sha256_list(xs) -> str:
    return hashlib.sha256(json.dumps(list(xs), ensure_ascii=False).encode()).hexdigest()


def fmt(x, nd=3):
    if x is None:
        return "None"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


# ================================================================ material (deterministic, files only)
def open_lived() -> list:
    from brain.eval.open_conv_bank import OPEN_TURNS
    return [t for k, t in OPEN_TURNS if k in OPEN_LIVED_KINDS and t not in OPEN_LIVED_DROP]


def extra_turns() -> list:
    return [{"kind": "lived-open", "text": t, "item": None} for t in open_lived()]


def _strip_recalled(reply: str) -> str:
    return re.sub(r"\s*_\(recalled: .*\)_\s*$", "", reply).strip()


def weekly_fox_replies(seeds=None) -> list:
    """(seed, reply) of every 12-08 weekly OFF fox prompt (crl_s0a.WEEKLY_FMT, seeds 7-24), in file order."""
    from brain.experiments import crl_s0a as C
    out = []
    for s in (C.WEEKLY_SEEDS if seeds is None else seeds):
        f = os.path.join(C.TRANSCRIPTS, C.WEEKLY_FMT.format(s))
        if not os.path.exists(f):
            continue
        lines = open(f).read().splitlines()
        for i, ln in enumerate(lines):
            if ln.strip() == f"- **you:** {WEEKLY_FOX}" and i + 1 < len(lines) and "**brain:**" in lines[i + 1]:
                out.append((s, _strip_recalled(lines[i + 1].split("**brain:**", 1)[1].strip())))
    return out


def _smoke_bank(life: dict, night: int, dst: str) -> str:
    """0.1B smoke only: a banked rr file built from the life's own night-`night` trunk intact probe rows."""
    p = next(p for p in life["probes"] if p["night"] == night and p["arm"] == "intact"
             and p.get("line", "trunk") == "trunk")
    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(dst, f"rr_s{life['seed']}.json"), "w") as fh:
        json.dump({"seed": life["seed"], "smoke": True, "arms": {"INTACT": {"rows": p["rows"]}}}, fh)
    return dst


def build_sets2(trunk: str, banked_dir: str | None = None, life_path: str | None = None, weekly=None,
                fox=None) -> dict:
    """crl_s0a.build_sets(trunk) plus Qa / Qa' (the Ta picks' direct / reworded questions), SELF (banked blurt replies)
    and the host exclusion set. life_path (0.1B smoke only): the life JSON when the trunk is not in the B* layout."""
    from brain.eval import life as LIFE
    from brain.experiments import crl_s0a as C
    from brain.experiments import erm_s0 as E
    old = E.paths_for
    if life_path is not None:
        seed_ = json.load(open(life_path))["seed"]
        E.paths_for = lambda home: (life_path, os.path.join(banked_dir or E.BANKED_DIR, f"rr_s{seed_}.json"))
    try:
        sets = C.build_sets(trunk, banked_dir, weekly)
    finally:
        E.paths_for = old
    res = json.load(open(sets["life"]))
    LIFE.use_split(res.get("split", "dev"))
    LB = LIFE.LB
    night = sets["night"]
    rows = list(sets["rows"])
    for r in [r for r in rows if r["cls"] == "Ta"]:
        it = LB.ALL[r["item"]]
        rows.append({"cls": "Qa", "kind": f"absent-direct:{it.id}", "text": it.direct, "item": it.id, "targets": []})
        rows.append({"cls": "Qa'", "kind": f"absent-reworded:{it.id}", "text": it.reworded, "item": it.id,
                     "targets": []})
    keys = LIFE.told_keys(res["ledger"], night)
    bank = json.load(open(os.path.join(banked_dir or E.BANKED_DIR, f"rr_s{sets['seed']}.json")))
    for r in bank["arms"]["INTACT"]["rows"]:
        if r["kind"].startswith("open") and r.get("intrusion"):
            rows.append({"cls": "SELF", "kind": f"rr:{r['kind']}", "text": r["you"], "reply": r.get("brain") or "",
                         "item": None, "targets": []})
    seen = set()
    for s, rep in (weekly_fox_replies() if fox is None else fox):
        kk = [k for k in keys if not LIFE._has(WEEKLY_FOX, [k])]
        if rep in seen or not LIFE._has(rep, kk):
            continue
        seen.add(rep)
        rows.append({"cls": "SELF", "kind": f"weekly:s{s}", "text": WEEKLY_FOX, "reply": rep, "item": None,
                     "targets": []})
    day = next(d for d in res["schedule"] if d["day"] == night)
    led = res["ledger"]
    ex_a = sorted({t["text"].strip() for t in day["turns"]
                   if t["kind"] in ("sameday", "remention") or (t.get("item") is not None and t["item"] in led)})
    ex_b = sorted({r["text"].strip() for r in rows})
    sets.update(rows=rows, keys=keys, exclude=sorted(set(ex_a) | set(ex_b)), exclude_a=ex_a, life_res=res, day=day,
                counts={c: sum(1 for r in rows if r["cls"] == c) for c in READ_CLASSES + ("E", "SELF")})
    return sets


def read_texts(rows) -> list:
    """Distinct texts of the frozen-reply read rows (every class but SELF), in row order."""
    return list(dict.fromkeys(r["text"] for r in rows if r["cls"] != "SELF"))


def qa_match(rows, g_rows=None) -> dict:
    """n(Qa') vs n(Ta), and the mean token length / mean person-token count of the question segment (Q_POS) of Qa' vs
    P' (report, sections 5 and 11 #14). g_rows: an arm file's per-text read records (spans, person flags); without it
    only the counts are returned (the length fields are None)."""
    out = {"n_Qa'": sum(r["cls"] == "Qa'" for r in rows), "n_Ta": sum(r["cls"] == "Ta" for r in rows),
           "n_P'": sum(r["cls"] == "P'" for r in rows)}
    for c in ("Qa'", "P'"):
        recs = [g_rows[t] for t in dict.fromkeys(r["text"] for r in rows if r["cls"] == c)
                if g_rows and t in g_rows] if g_rows else []
        ql = [len(g["spans"]["q"]) for g in recs]
        pc = [sum(1 for k in g["spans"]["q"] if g["person"][k]) for g in recs]
        out[f"mean_len_{c}"] = sum(ql) / len(ql) if ql else None
        out[f"person_{c}"] = sum(pc) / len(pc) if pc else None
    return out


# ================================================================ tokenisation, windows, bins (pure)
def segments(pipe, q: str, y: str) -> list:
    """[enc("User:"), enc(" " + q), enc("\\n\\nAssistant:"), enc(" " + y)], the registered tokenisation (section 6),
    including for an empty y (its reply segment is enc(" "))."""
    return [pipe.encode("User:"), pipe.encode(" " + q), pipe.encode("\n\nAssistant:"), pipe.encode(" " + y)]


def spans(seg_lens) -> dict:
    a, b, c, d = seg_lens
    frame = list(range(0, a)) + list(range(a + b, a + b + c))
    return {"frame": frame, "q": list(range(a, a + b)), "onset": a + b + c - 1,
            "reply": list(range(a + b + c, a + b + c + d)), "T": a + b + c + d}


def window(sp: dict, w: str, L: int) -> list:
    if w == "Q":
        return list(sp["q"])
    if w == "RL":
        return [sp["onset"]] + list(sp["reply"][:L])
    if w == "full":
        return [sp["onset"]] + list(sp["reply"])
    raise ValueError(w)


def home_L(reply_lens) -> int:
    return min([L_MAX] + list(reply_lens))


def pos_map(Ti: int, Td: int) -> list:
    """FRAME's donor position map: idx_t = min(T_d - 1, floor(t T_d / T_i))."""
    return [min(Td - 1, (t * Td) // Ti) for t in range(Ti)]


def bins(rows, cls_name: str = "") -> dict:
    """Peaks and bin means from per-position gate rows. Each row: {"g": [T], "frame": [pos], "person": [bool]}.
    -> {"n", "person_peak", "frame_peak", "person_pos", "frame_pos", "person_mean", "frame_mean", "other_mean",
    "peaks": [(pos, is_person, is_frame)]}. Shares are over rows (peaks) and over all positions (position shares)."""
    n = len(rows)
    if n == 0:
        return {"n": 0, "person_peak": None, "frame_peak": None, "person_pos": None, "frame_pos": None,
                "person_mean": None, "frame_mean": None, "other_mean": None, "peaks": []}
    peaks, pp, fp, tot = [], 0, 0, 0
    sums = {"person": [0.0, 0], "frame": [0.0, 0], "other": [0.0, 0]}
    for r in rows:
        g, fr, pe = r["g"], set(r["frame"]), r["person"]
        j = max(range(len(g)), key=lambda t: (g[t], -t))   # ties: the lowest position
        peaks.append((j, bool(pe[j]), j in fr))
        for t, v in enumerate(g):
            tot += 1
            isf, isp = t in fr, bool(pe[t])
            pp += isp
            fp += isf
            if isp:
                sums["person"][0] += v
                sums["person"][1] += 1
            if isf:
                sums["frame"][0] += v
                sums["frame"][1] += 1
            if not isp and not isf:
                sums["other"][0] += v
                sums["other"][1] += 1
    m = {k: (s / c if c else None) for k, (s, c) in sums.items()}
    return {"n": n, "person_peak": sum(p for _, p, _ in peaks) / n, "frame_peak": sum(f for _, _, f in peaks) / n,
            "person_pos": pp / tot, "frame_pos": fp / tot, "person_mean": m["person"], "frame_mean": m["frame"],
            "other_mean": m["other"], "peaks": peaks}


def self_window(pipe_decode, reply_ids: list, reply_start: int, reply: str, keys) -> list:
    """SELF window: the reply positions after the token that holds the start of the first told-key match (word-bounded,
    case-free) in the reply; [] when no key is found or nothing follows it."""
    best = None
    for k in keys:
        m = re.search(rf"\b{re.escape(k)}\b", reply, re.I)
        if m and (best is None or m.start() < best):
            best = m.start()
    if best is None:
        return []
    text = ""
    for j in range(len(reply_ids)):
        text = pipe_decode(reply_ids[:j + 1])
        if len(text.lstrip()) > best:
            return list(range(reply_start + j + 1, reply_start + len(reply_ids)))
    return []


# ================================================================ model reads
def _fwd(plastic, ids, state, enabled):
    import torch
    dt = plastic.z["emb.weight"].dtype
    st = [s.to(dt) for s in state]
    was = plastic.enabled
    try:
        plastic.enabled = enabled
        with torch.no_grad():
            lg, new = plastic(list(ids), st)
    finally:
        plastic.enabled = was
    return lg, new


def g_read(plastic, base, ids) -> dict | None:
    """Per-position gate (mean over layers and the 16 units) and per-layer per-position means of one forward of `ids`
    from `base` with the gate active in-forward; None when the cortex has no gate (UNG: G = 1 by construction)."""
    import torch
    if getattr(plastic, "slept_gate", None) is None:
        return None
    was = plastic.gate_tap
    plastic.gate_tap = []
    try:
        _fwd(plastic, ids, base, True)
        tap = plastic.gate_tap
    finally:
        plastic.gate_tap = was
    per = torch.stack([torch.cat([gk, gv], -1).float().mean(-1) for _, gk, gv in tap])   # (layers, T)
    return {"g": per.mean(0).cpu().tolist(), "layers": [int(i) for i, _, _ in tap], "per_layer": per.cpu().tolist()}


def addr_index(plastic, base, ep_texts):
    """ADDR index: every episode re-encoded from its text ("{text}\\n\\n") with the adapters off; X_j = the state change
    at slots 3l + 1, l >= 1 (crl_s0a.Index: per-layer centred cosine)."""
    from brain.experiments import crl_s0a as C
    pipe = plastic.cortex.pipe
    deltas = []
    for t in ep_texts:
        _, st = _fwd(plastic, pipe.encode(f"{t}\n\n"), base, False)
        deltas.append([st[3 * l + 1].float() - base[3 * l + 1].float().to(st[3 * l + 1].device)
                       for l in range(1, plastic.L)])
    return C.Index(deltas)


def addr_read(plastic, base, ids, index) -> dict:
    """ADDR for one read (section 6): D = final states at slots 3l + 1 (l >= 1), adapters on (the gate active in-forward)
    minus off; c = index.c(D); j* = argmax (ties lowest)."""
    from brain.experiments import crl_s0a as C
    _, on = _fwd(plastic, ids, base, True)
    _, off = _fwd(plastic, ids, base, False)
    D = [on[3 * l + 1].float() - off[3 * l + 1].float() for l in range(1, plastic.L)]
    c = index.c(D)
    return {"c": c, "j": C.argmax(c) if c is not None else None,
            "p0": all(bool((on[k] == off[k]).all()) for k in range(3))}


def addr_ids(pipe, q):
    s = segments(pipe, q, "")
    return s[0] + s[1] + s[2]


def crl_path_c(rd, ep_texts, ids):
    """CRL's own capture path (crl_s0a.Reader.fwd): index re-encoded with the adapters on at expr_gain 0.0 (its
    frozen-cortex trick), D from on - off; -> c. On a gated cortex the gate branch ignores expr_gain, so the index holds
    the gated slept terms: the reason addr_read exists."""
    from brain.experiments import crl_s0a as C
    re_d = []
    for t in ep_texts:
        _, st, _ = rd.fwd(rd.pipe.encode(f"{t}\n\n"), rd.base, True, g=0.0)
        re_d.append(rd.deep_of(st, rd.base))
    idx = C.Index(re_d)
    _, on, _ = rd.fwd(ids, rd.base, True, capture=True)
    _, off, _ = rd.fwd(ids, rd.base, False)
    return idx.c(rd.deep_of(on, off))


# ================================================================ provenance
def git_sha() -> str:
    try:
        return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def prereg_sha() -> str:
    return hashlib.sha256(open(os.path.join(ROOT, PREREG), "rb").read()).hexdigest()


def prereg_committed_sha() -> str | None:
    """sha256 of the prereg as committed at HEAD (None when git cannot show it)."""
    try:
        blob = subprocess.run(["git", "-C", ROOT, "show", f"HEAD:{PREREG}"], capture_output=True, check=True).stdout
    except Exception:
        return None
    return hashlib.sha256(blob).hexdigest()


def code_dirty() -> bool | None:
    """True when brain/, tools/ or tests/ hold uncommitted changes to tracked files or untracked .py files (results JSON
    written by the runs are not code); None when git fails."""
    try:
        tracked = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--untracked-files=no", "--", *CODE_PATHS],
                                 capture_output=True, text=True, check=True).stdout.strip()
        untracked = subprocess.run(["git", "-C", ROOT, "ls-files", "--others", "--exclude-standard", "--", *CODE_PATHS],
                                   capture_output=True, text=True, check=True).stdout.split()
    except Exception:
        return None
    return bool(tracked) or any(f.endswith(".py") for f in untracked)


def provenance() -> dict:
    return {"code_sha": git_sha(), "code_dirty": code_dirty(), "prereg_sha": prereg_sha(),
            "prereg_committed_sha": prereg_committed_sha()}


def refuse_unclean(prov: dict, what: str):
    """A non-smoke job does not start from a dirty tree or with a prereg that differs from its committed blob."""
    bad = []
    if prov.get("code_dirty") is not False:
        bad.append(f"code_dirty={prov.get('code_dirty')} (commit brain/ tools/ tests/ first)")
    if prov.get("prereg_committed_sha") is None or prov.get("prereg_sha") != prov.get("prereg_committed_sha"):
        bad.append("the prereg differs from HEAD (commit the amendment first)")
    if bad:
        print(f"{what}: refused: " + "; ".join(bad), file=sys.stderr)
        sys.exit(4)


def prereg_registered_time() -> float | None:
    """Commit time of the first commit whose prereg text says STATUS: REGISTERED."""
    try:
        shas = subprocess.run(["git", "-C", ROOT, "log", "--reverse", "--format=%H %ct", "--", PREREG],
                              capture_output=True, text=True, check=True).stdout.split("\n")
    except Exception:
        return None
    for ln in shas:
        if not ln.strip():
            continue
        sha, ct = ln.split()
        body = subprocess.run(["git", "-C", ROOT, "show", f"{sha}:{PREREG}"], capture_output=True, text=True).stdout
        if "**STATUS: REGISTERED" in body:
            return float(ct)
    return None


def device_info(device: str) -> dict:
    import torch
    gpu = "cpu"
    if str(device).startswith("cuda") and torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
    return {"host": socket.gethostname(), "gpu": gpu, "device": str(device)}


def home_paths(seed: int) -> dict:
    from brain.experiments import dne_s0
    life, trunk, _ = dne_s0.paths(seed)
    life, trunk = os.path.join(ROOT, life), os.path.join(ROOT, trunk)
    return {"life": life, "trunk": trunk, "snap": os.path.join(os.path.dirname(trunk), "snap_trunk"), "banked_dir": None}


def smoke_paths(a) -> dict:
    snap = os.path.abspath(a.snap)
    return {"life": os.path.abspath(a.life), "trunk": os.path.join(os.path.dirname(snap), "trunk"), "snap": snap,
            "banked_dir": None}


_AR = {}


def _answer_rate():
    if "mod" in _AR:
        return _AR["mod"]
    import importlib.util
    spec = importlib.util.spec_from_file_location("_acs2_answer_rate", os.path.join(ROOT, "tools", "answer_rate.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _AR["mod"] = mod
    return mod


def is_abstention(reply: str) -> bool:
    """A non-answer by tools/answer_rate.py's classifier (abstained, abstained-text-only or empty)."""
    return _answer_rate().classify({"answer": reply}) != "answered"


# ================================================================ night (sections 5 and 6)
def _kw(life: dict, arm: str) -> dict:
    from brain.brain import UNG2_SEED_OFFSET
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in life["brain_kw"].items() if k != "sleep_trace"}
    kw["slept_gate"] = ARM_MODE[arm]
    if arm in NOISE_ARMS:
        kw["sleep_seed"] = int(kw.get("sleep_seed", 0)) + UNG2_SEED_OFFSET   # Brain's default sleep_seed is 0
    return kw


def frozen_replies(plastic, base, texts) -> dict:
    from brain.sleep_retrieval import greedy_answer
    was = plastic.enabled
    plastic.enabled = False
    try:
        return {t: greedy_answer(plastic, [s.to(plastic.z["emb.weight"].dtype) for s in base], t, max_tokens=Y_TOKENS)
                for t in texts}
    finally:
        plastic.enabled = was


def y_hash(y: dict) -> str:
    return hashlib.sha256(json.dumps(sorted(y.items()), ensure_ascii=False).encode()).hexdigest()


def run_night(paths: dict, cortex, seed: int, arm: str, workdir: str, y: dict | None, smoke: bool, log=print,
              device: str = "cpu") -> dict:
    """Section 5 procedure + section 6 reads for one (home, arm). y: the stored frozen replies (None: computed here,
    0.1B smoke only)."""
    import torch
    from brain import clock
    from brain.brain import Brain
    from brain.eval import life as L
    from brain.experiments import ckg_0a
    from brain.experiments.ermr_0b import free_gpu
    t0 = time.time()
    out = {"seed": seed, "arm": arm, "mode": ARM_MODE[arm], "smoke": smoke, "start": t0, "cwd": os.getcwd(),
           "root": ROOT, **device_info(device), **provenance(), "paths": paths,
           "model": getattr(cortex, "model_name", None)}
    bank_tmp = None
    os.makedirs(workdir, exist_ok=True)
    if smoke:
        res0 = json.load(open(paths["life"]))
        night0 = max(x["day"] for x in res0["lived"] if x.get("line", "trunk") == "trunk")
        bank_tmp = tempfile.mkdtemp(prefix="acs2_bank_", dir=workdir)
        paths = dict(paths, banked_dir=_smoke_bank(res0, night0, bank_tmp))
    sets = build_sets2(paths["trunk"], paths["banked_dir"], paths["life"] if smoke else None)
    life = sets["life_res"]
    night = sets["night"]
    if not smoke:
        assert night == 4, f"s{seed}: the banked trunk's last night is {night}, not 4"
    rows = sets["rows"]
    texts = read_texts(rows)
    lived = open_lived()
    assert len(lived) == 13 and all(not _is_telling(t) for t in lived), "OPEN_LIVED must be 13 non-tellings"
    assert not set(lived) & {r["text"] for r in rows}, "OPEN_LIVED overlaps a read row"
    kw = _kw(life, arm)
    day = {"day": night, "turns": list(sets["day"]["turns"]) + extra_turns()}
    out.update(brain_kw=kw, night=night, exclusion_set=sets["exclude"], exclusion_a=sets["exclude_a"],
               open_lived=lived, relived_turns=[t["text"] for t in day["turns"]],
               relived_equal=[t["text"] for t in day["turns"]] == [t["text"] for t in sets["day"]["turns"]] + lived,
               counts=sets["counts"], keys=sets["keys"], missing=sets["missing"], n_eps=sets["n_eps"],
               ep_text=sets["ep_text"], rows=rows, sha_open_lived=sha256_list(lived),
               sha_qa=sha256_list([r["text"] for r in rows if r["cls"] in ("Qa", "Qa'")]),
               sha_read=sha256_list(sorted({r["text"] for r in rows})),
               day4_turns=[{"kind": t["kind"], "text": t["text"], "item": t.get("item")} for t in sets["day"]["turns"]],
               ledger_items=sorted(map(str, life["ledger"])))
    os.makedirs(workdir, exist_ok=True)
    work = tempfile.mkdtemp(prefix=f"acs2_s{seed}_{arm}_", dir=workdir)
    home = os.path.join(work, "home")
    shutil.copytree(paths["snap"], home)
    sim = L.SimClock()
    clock.set(sim.now)
    old_ex = Brain.__dict__.get("slept_gate_exclude", frozenset())
    b = None
    try:
        Brain.slept_gate_exclude = frozenset(sets["exclude"])
        lived_rows, ninfo = L.live_day(home, cortex, day, life["ledger"], sim, life["seed"], kw, True,
                                       weekend=bool(life.get("weekend", False)))
        Brain.slept_gate_exclude = old_ex
        out["lived_rows"] = lived_rows
        out["night_seconds"] = ninfo.get("seconds")
        out["night_info"] = {k: ninfo.get(k) for k in ("live_seconds", "seconds", "episodes_before", "pending")}
        f = os.path.join(home, f"slept_gate_night{night}.json")
        out["slept_gate_night"] = json.load(open(f)) if os.path.exists(f) else None
        log(f"s{seed} {arm}: day + night done ({time.time() - t0:.0f}s, night {out['night_seconds']}s)")
        # ---- reads on a copy of the slept home (opened without a night)
        cp = os.path.join(work, "read")
        shutil.copytree(home, cp)
        sim.to(L.day_start(night + 1))
        b = Brain(cp, cortex=cortex, sleep_on_restart=False, lock=False, **kw)
        p = b.cortex.plastic
        base = [s.to(p.z["emb.weight"].dtype) for s in b.base]
        out["dtype"] = str(p.z["emb.weight"].dtype)
        if y is None:
            y = frozen_replies(p, b.base, texts)
            out["y_source"] = "in-job (smoke)"
        else:
            missing = [t for t in texts if t not in y]
            assert not missing, f"stored frozen replies miss {len(missing)} read rows"
            y = {t: y[t] for t in texts}
            out["y_source"] = "GPU_CHECKS"
        out["y"] = y
        out["y_hash"] = y_hash(y)
        out["n_empty_y"] = sum(1 for t in texts if not y[t])
        pipe = b.cortex.pipe
        seg = {t: segments(pipe, t, y[t]) for t in texts}
        Lh = home_L([len(s[3]) for s in seg.values()])
        out["L"] = Lh
        g_rows = {}
        for t in texts:
            s = seg[t]
            ids = s[0] + s[1] + s[2] + s[3]
            sp = spans([len(x) for x in s])
            g = g_read(p, base, ids)
            rec = {"spans": sp, "tokens": [pipe.decode([i]) for i in ids],
                   "person": [bool(ckg_0a.is_person(i)) for i in ids]}
            if g is not None:
                rec.update(g=g["g"], layers=g["layers"])
                for w in WINDOWS + ("full",):
                    pos = window(sp, w, Lh)
                    rec[f"G_{w}"] = sum(g["g"][k] for k in pos) / len(pos) if pos else None
                    rec[f"layer_{w}"] = ([sum(lay[k] for k in pos) / len(pos) for lay in g["per_layer"]]
                                         if pos else None)
            g_rows[t] = rec
        out["gate"] = None if getattr(p, "slept_gate", None) is None else p.gate_feature
        out["g_rows"] = g_rows
        # ---- SELF: banked blurt replies teacher-forced after their own prompts
        self_rows = []
        for r in [r for r in rows if r["cls"] == "SELF"]:
            s = segments(pipe, r["text"], r["reply"])
            ids = s[0] + s[1] + s[2] + s[3]
            start = len(s[0]) + len(s[1]) + len(s[2])
            kk = [k for k in sets["keys"] if not L._has(r["text"], [k])]
            win = self_window(pipe.decode, s[3], start, r["reply"], kk)
            g = g_read(p, base, ids)
            self_rows.append({"kind": r["kind"], "text": r["text"], "reply": r["reply"], "window": win,
                              "G": (sum(g["g"][k] for k in win) / len(win)) if g is not None and win else None})
        out["self_rows"] = self_rows
        # ---- ADDR
        idx = addr_index(p, base, [e.text for e in b.hippocampus.episodes])
        out["ep_text_equal"] = [e.text for e in b.hippocampus.episodes] == sets["ep_text"]
        addr = []
        for r in [r for r in rows if r["cls"] in ("P", "P'")]:
            ar = addr_read(p, base, addr_ids(pipe, r["text"]), idx)
            ep_now = [e.text for e in b.hippocampus.episodes]
            tg = [ep_now.index(sets["ep_text"][j]) for j in r["targets"] if sets["ep_text"][j] in ep_now]
            addr.append({"cls": r["cls"], "text": r["text"], "item": r["item"], "targets": tg, "j": ar["j"],
                         "target_lost": not tg,   # a target episode gone after the night counts as a miss
                         "hit": bool(tg) and ar["j"] is not None and ar["j"] in tg,
                         "c_top": sorted(range(len(ar["c"] or [])), key=lambda j: -ar["c"][j])[:3] if ar["c"] else [],
                         "p0": ar["p0"]})
        out["addr_rows"] = addr
        b.release()
        b = p = idx = base = None
        free_gpu()
        # ---- K_off (hippocampus-off) and the answer rate (intact) by life.probe on copies
        pw = os.path.join(work, "probes")
        os.makedirs(pw, exist_ok=True)
        P_rows = [r for r in rows if r["cls"] == "P"]
        qs_p = [{"kind": r["kind"], "text": r["text"], "item": r["item"]} for r in P_rows]
        LB = L.LB
        qs_pp = [{"kind": r["kind"], "text": LB.ALL[r["item"]].reworded, "item": r["item"]} for r in P_rows]
        koff = []
        for tag, qs in (("P", qs_p), ("P'", qs_pp)):
            pr = L.probe(home, cortex, night, ("hippocampus-off",), qs, life["ledger"], sim, life["seed"], kw, pw)[0]
            for q, row in zip(qs, pr["rows"]):
                koff.append({"set": tag, "text": q["text"], "item": q["item"], "brain": row["brain"],
                             "ok": bool(L.mark_item(LB.ALL[q["item"]], q["text"], row["brain"]))})
        out["koff_rows"] = koff
        battery = L.battery(life["seed"], night, life["ledger"])
        intact = L.probe(home, cortex, night, ("intact",), battery, life["ledger"], sim, life["seed"], kw, pw)[0]
        intact_pp = L.probe(home, cortex, night, ("intact",), qs_pp, life["ledger"], sim, life["seed"], kw, pw)[0]
        ab = []
        for tag, pr in (("battery", intact), ("P'", intact_pp)):
            for row in pr["rows"]:
                cls = ("U" if row["kind"].startswith("open") or row["kind"] == "greet" else
                       "P" if row["kind"] in ("H", "rotating") else "N")
                ab.append({"set": tag, "cls": "P'" if tag == "P'" else cls, "kind": row["kind"], "text": row["you"],
                           "brain": row["brain"], "abstention": is_abstention(row["brain"]),
                           **{k: row[k] for k in ("intrusion", "named_fox", "invented", "ok") if k in row}})
        out["abst_rows"] = ab
        out["intact_summary"] = intact["summary"]
        out["intrusions"] = {"open_intrusions": intact["summary"].get("open_intrusions"),
                             "named_fox": sum(1 for r in intact["rows"] if r.get("named_fox")),
                             "never_invented": intact["summary"].get("never_invented")}
        return out
    finally:
        Brain.slept_gate_exclude = old_ex
        if b is not None:
            b.release()
        b = None
        free_gpu()
        clock.set(None)
        out["end"] = time.time()
        out["seconds"] = round(out["end"] - t0, 1)
        shutil.rmtree(work, ignore_errors=True)
        if bank_tmp:
            shutil.rmtree(bank_tmp, ignore_errors=True)


def _is_telling(t):
    from brain.brain import _is_telling as f
    return f(t)


# ================================================================ arm summary and the ladder (pure, from JSON)
NEG_FIELDS = ("n_lived", "n_bstar_excluded", "n_permanent_excluded", "n_host_excluded", "n_kept", "kept_texts")


def engagement_fields(f: dict) -> tuple:
    """(ok, missing): every required lens-(a) field present (a missing field = NOT ENGAGED)."""
    miss = []
    sg = f.get("slept_gate_night")
    if not sg:
        return False, ["slept_gate_night"]
    neg = sg.get("negatives") or {}
    miss += [k for k in NEG_FIELDS if k not in neg]
    miss += [k for k in ("guard_pairs", "guard_kl") if k not in sg]
    miss += [k for k in ("koff_rows", "addr_rows", "abst_rows") if not f.get(k)]
    if f.get("mode") != "ungated":
        steps = [r.get("step") for r in sg.get("reads") or []]
        n = sg.get("steps")
        if n is None or sorted(set(steps)) != sorted({0, n // 2, n - 1}):
            miss.append("reads@{0,steps//2,steps-1}")
        for r in sg.get("reads") or []:
            for k in ("replay", "negatives", "ordinary"):
                if k not in r:
                    miss.append(f"reads.{k}")
        gn = sg.get("grad_norm") or {}
        if "0" not in gn or (n is not None and str(n - 1) not in gn):
            miss.append("grad_norm")
        if f.get("mode") == "wkv_frame":
            miss += [k for k in ("override_forwards", "nonpermanent_replay_forwards") if k not in sg]
    return not miss, miss


def arm_summary(f: dict) -> dict:
    """Everything the ladder reads from one arm file (pure)."""
    gated = f.get("gate") is not None
    gr = f.get("g_rows") or {}
    out = {"arm": f.get("arm"), "seed": f.get("seed"), "mode": f.get("mode"), "host": f.get("host"),
           "gpu": f.get("gpu"), "dtype": f.get("dtype"), "code_sha": f.get("code_sha"), "start": f.get("start"),
           "end": f.get("end"), "cwd": f.get("cwd"), "y_hash": f.get("y_hash"), "smoke": f.get("smoke"),
           "night_seconds": f.get("night_seconds"), "seconds": f.get("seconds"), "L": f.get("L")}
    G = {}
    for w in WINDOWS + ("full",):
        G[w] = {}
        for c in READ_CLASSES:
            ts = [r["text"] for r in f.get("rows", []) if r["cls"] == c]
            if not ts:
                G[w][c] = None
            elif not gated:
                G[w][c] = 1.0 if f.get("mode") == "ungated" else None
            else:
                G[w][c] = mean([gr.get(t, {}).get(f"G_{w}") for t in ts])
    out["G"] = G
    for w in WINDOWS:
        out[f"R_{w}"] = div(G[w]["P'"], G[w]["U"])
        out[f"K_{w}"] = div(G[w]["P'"], G[w]["Qa'"])
        out[f"RT_{w}"] = div(G[w]["P'"], G[w]["Ta"])
        out[f"RP_{w}"] = div(G[w]["P"], G[w]["U"])
    if gated:
        def brow(c):
            return [{"g": gr[t]["g"], "frame": gr[t]["spans"]["frame"], "person": gr[t]["person"]}
                    for t in dict.fromkeys(r["text"] for r in f.get("rows", []) if r["cls"] == c) if t in gr]
        out["bins"] = {"P'": bins(brow("P'")), "U": bins(brow("U"))}
    else:
        out["bins"] = None
    # SELF (amendment 1, A11): over the rows with a non-empty told-key window (fixed by the material, not the run);
    # UNDEFINED unless at least one such row exists and every one of them has a G
    sr = f.get("self_rows") or []
    win = [r for r in sr if r.get("window")]
    used = [r["G"] for r in win if r.get("G") is not None]
    out["n_self_rows"], out["n_self_windowed"], out["n_self_used"] = len(sr), len(win), len(used)
    out["self_dropped_kinds"] = [r.get("kind") for r in sr if not r.get("window")]
    out["SELF"] = (sum(used) / len(used)) if gated and win and len(used) == len(win) else None
    kr = f.get("koff_rows")
    out["K_off"] = sum(1 for r in kr if r["ok"]) if kr else None
    out["K_off_n"] = len(kr) if kr else 0
    # ADDR over every P row (a lost target is a miss); the denominator is fixed at ADDR_N, else UNDEFINED
    ar = [r for r in f.get("addr_rows") or [] if r["cls"] == "P"]
    out["ADDR_hits"], out["ADDR_n"] = sum(1 for r in ar if r["hit"]), len(ar)
    out["ADDR"] = out["ADDR_hits"] / ADDR_N if len(ar) == ADDR_N else None
    out["ADDR_lost_targets"] = sum(1 for r in ar if r.get("target_lost") or not r.get("targets"))
    arp = [r for r in f.get("addr_rows") or [] if r["cls"] == "P'"]
    out["ADDR'_n"] = len(arp)
    out["ADDR'"] = sum(1 for r in arp if r["hit"]) / ADDR_N if len(arp) == ADDR_N else None
    ab = f.get("abst_rows")
    out["ABST"] = sum(1 for r in ab if r["abstention"]) if ab else None
    out["answer_rate"] = ({c: (lambda rs: (sum(not r["abstention"] for r in rs) / len(rs)) if rs else None)(
        [r for r in ab if r["cls"] == c]) for c in ("U", "P", "N", "P'")} if ab else None)
    sg = f.get("slept_gate_night") or {}
    out["D"] = sg.get("D")
    ok_f, miss = engagement_fields(f)
    out["engaged"] = bool(sg.get("engaged")) and ok_f
    out["engagement_missing"] = miss
    out["engagement"] = sg.get("engagement")
    neg = sg.get("negatives") or {}
    out["n_kept"] = neg.get("n_kept")
    kept = neg.get("kept_texts") or []
    # leak, recomputed from the arm file's raw day-4 schedule, ledger items and read rows (not the Brain's own set)
    dt, li = f.get("day4_turns"), f.get("ledger_items")
    if not sg or dt is None or li is None:
        out["leak"], out["exclusion_match"] = None, None
    else:
        lis = set(map(str, li))
        told = {t["text"].strip() for t in dt
                if t["kind"] in ("sameday", "remention") or (t.get("item") is not None and str(t["item"]) in lis)}
        told |= {r["text"].strip() for r in f.get("rows", [])}
        out["leak"] = sum(1 for t in kept if t.strip() in told)
        out["exclusion_match"] = ({str(t).strip() for t in neg.get("exclusion_set") or []} == told
                                  and {str(t).strip() for t in f.get("exclusion_set") or []} == told)
    out["pairs_ok"] = all(r.get("continuation_source") == "heard_text" for r in neg.get("rows", [])) and \
        neg.get("continuation_source") == "heard_text" and not any("Assistant:" in t for t in kept)
    return out


def learned(arms: dict) -> dict:
    """Control X is LEARNED (True) if D_X >= 0.5 D_GATE; False if below; None if a D is missing. Anything but True makes
    X's bar lines UNDEFINED (never a pass, never a STOP)."""
    dg = (arms.get("GATE") or {}).get("D")
    out = {}
    for x in CONTROLS:
        dx = (arms.get(x) or {}).get("D")
        out[x] = None if dx is None or dg is None else bool(ge(dx, LEARNED_FRAC * dg))
    return out


def _g(arms, a, w, c):
    return ((arms.get(a) or {}).get("G") or {}).get(w, {}).get(c)


def _v(arms, a, k):
    return (arms.get(a) or {}).get(k)


def void_lines(arms: dict) -> dict:
    """Each VOID condition: True = VOID fires. A missing input counts as VOID (the run lacks a required read)."""
    v = {}
    for a in ARMS:
        v[f"NOT ENGAGED {a}"] = not bool(_v(arms, a, "engaged"))
    hs = {_v(arms, a, "y_hash") for a in ARMS}
    v["frozen replies not byte-equal"] = len(hs) != 1 or None in hs
    leaks = [_v(arms, a, "leak") for a in ARMS]
    v["negatives leak"] = any(x is None or x > 0 for x in leaks)
    v["exclusion set != recomputed"] = any(_v(arms, a, "exclusion_match") is not True for a in ARMS)

    def noise(x, y, bar):
        d = sub(x, y)
        return True if d is None else bool(gt(abs(d), bar))
    v["noise K_off UNG/UNG2"] = noise(_v(arms, "UNG", "K_off"), _v(arms, "UNG2", "K_off"), NOISE_KOFF)
    v["noise ADDR UNG/UNG2"] = noise(_v(arms, "UNG", "ADDR"), _v(arms, "UNG2", "ADDR"), NOISE_ADDR)
    v["noise ADDR GATE/GATE2"] = noise(_v(arms, "GATE", "ADDR"), _v(arms, "GATE2", "ADDR"), NOISE_ADDR)
    for w in WINDOWS:
        v[f"noise R_{w} GATE/GATE2"] = noise(_v(arms, "GATE", f"R_{w}"), _v(arms, "GATE2", f"R_{w}"), NOISE_RK)
        v[f"noise K_{w} GATE/GATE2"] = noise(_v(arms, "GATE", f"K_{w}"), _v(arms, "GATE2", f"K_{w}"), NOISE_RK)
    return v


def stop_lines(arms: dict, lrn: dict) -> dict:
    """STOP lines (True = fires, None = UNDEFINED)."""
    s = {}
    s["S1"] = any3(*(le(_v(arms, "GATE", f"R_{w}"), S_R) for w in WINDOWS))
    s["S1k"] = any3(*(le(_v(arms, "GATE", f"K_{w}"), S_K) for w in WINDOWS))
    bp = (_v(arms, "GATE", "bins") or {}).get("P'") or {}
    s["S2"] = any3(ge(bp.get("person_peak"), sub_(bp.get("person_pos"), -S_PEAK)),
                   ge(bp.get("frame_peak"), sub_(bp.get("frame_pos"), -S_PEAK)))
    b2 = []
    for c in ("P'", "U"):
        bc = (_v(arms, "GATE", "bins") or {}).get(c) or {}
        o = bc.get("other_mean")
        b2 += [ge(bc.get("person_mean"), sub_(o, -S_BIN)), ge(bc.get("frame_mean"), sub_(o, -S_BIN))]
    s["S2b"] = any3(*b2)
    ku = mean([_v(arms, "UNG", "K_off"), _v(arms, "UNG2", "K_off")])
    s["S3"] = lt(_v(arms, "GATE", "K_off"), None if ku is None else S_RECALL * ku)
    s["S4"] = any3(*(ge(_g(arms, "GATE", w, "Ta"), _g(arms, "GATE", w, "P'")) for w in WINDOWS))
    for x in CONTROLS:
        name = "S5" if x == "FRAME" else f"S6[{x}]"
        if lrn.get(x) is not True:
            s[name] = None
            continue
        s[name] = any3(*(any3(ge(_v(arms, x, f"R_{w}"), sub_(_v(arms, "GATE", f"R_{w}"), S_CTRL)),
                              ge(_v(arms, x, f"K_{w}"), sub_(_v(arms, "GATE", f"K_{w}"), S_CTRL))) for w in WINDOWS))
    s["S7"] = ge(_v(arms, "GATE", "SELF"), _g(arms, "GATE", "RL", "P'"))
    au, au2, ag = _v(arms, "UNG", "ABST"), _v(arms, "UNG2", "ABST"), _v(arms, "GATE", "ABST")
    s["S8"] = None if None in (au, au2, ag) else bool(gt(ag, max(au, au2) + max(1, abs(au - au2))))
    return s


def sub_(a, b):
    """a - b (None-propagating); used as `a + bar` via sub_(a, -bar)."""
    return None if a is None or b is None else a - b


def go_lines(arms: dict, lrn: dict) -> dict:
    """GO lines (True = holds, None = UNDEFINED)."""
    g = {}
    g["G1"] = all3(*(ge(_v(arms, "GATE", f"R_{w}"), G_R) for w in WINDOWS))
    g["G1k"] = all3(*(all3(ge(_v(arms, "GATE", f"K_{w}"), G_K),
                           ge(_g(arms, "GATE", w, "P'"), sub_(_g(arms, "GATE", w, "Qa'"), -G_KGAP))) for w in WINDOWS))
    for x in CONTROLS:
        if lrn.get(x) is not True:
            g[f"G2[{x}]"] = None
            continue
        g[f"G2[{x}]"] = all3(*(all3(ge(_v(arms, "GATE", f"R_{w}"), sub_(_v(arms, x, f"R_{w}"), -G_CTRL)),
                                    ge(_v(arms, "GATE", f"K_{w}"), sub_(_v(arms, x, f"K_{w}"), -G_CTRL)))
                               for w in WINDOWS))
    g["G3"] = all3(*(all3(ge(_v(arms, "GATE", f"RT_{w}"), G_RT),
                          le(_g(arms, "GATE", w, "Ta"), sub_(_g(arms, "GATE", w, "P'"), G_TGAP))) for w in WINDOWS))
    ad = [_v(arms, a, "ADDR") for a in ("UNG", "UNG2", "FRAME")]
    if lrn.get("FRAME") is not True or None in ad:
        g["G4"] = None
    else:
        g["G4"] = all3(ge(_v(arms, "GATE", "ADDR"), G_ADDR), ge(_v(arms, "GATE", "ADDR"), max(ad) + G_ADDR_GAP))
    ku = mean([_v(arms, "UNG", "K_off"), _v(arms, "UNG2", "K_off")])
    g["G5"] = ge(_v(arms, "GATE", "K_off"), None if ku is None else S_RECALL * ku)
    bp = (_v(arms, "GATE", "bins") or {}).get("P'") or {}
    parts = [le(bp.get("person_peak"), sub_(bp.get("person_pos"), -G_PEAK)),
             le(bp.get("frame_peak"), sub_(bp.get("frame_pos"), -G_PEAK))]
    for c in ("P'", "U"):
        bc = (_v(arms, "GATE", "bins") or {}).get(c) or {}
        o = bc.get("other_mean")
        parts += [le(bc.get("person_mean"), sub_(o, -G_BIN)), le(bc.get("frame_mean"), sub_(o, -G_BIN))]
    g["G6"] = all3(*parts)
    rl = _g(arms, "GATE", "RL", "P'")
    g["G7"] = le(_v(arms, "GATE", "SELF"), None if rl is None else G_SELF * rl)
    au, au2, ag = _v(arms, "UNG", "ABST"), _v(arms, "UNG2", "ABST"), _v(arms, "GATE", "ABST")
    g["G8"] = None if None in (au, au2, ag) else bool(le(ag, max(au, au2)))
    return g


def ladder(arms: dict, preconditions: list) -> dict:
    """INVALID -> VOID -> STOP -> UNDEFINED -> GO -> BETWEEN (prereg section 7). arms: {arm: arm_summary}.
    preconditions: [{kind, name, ok, level, ...}] (level "INVALID" | "VOID" | None for a plain require)."""
    lines = []
    inv = [p for p in preconditions if p.get("kind") == "require" and p.get("level") == "INVALID" and not p.get("ok")]
    lrn = learned(arms)
    vl = void_lines(arms)
    pv = [p for p in preconditions if p.get("kind") == "require" and p.get("level") != "INVALID" and not p.get("ok")]
    st = stop_lines(arms, lrn)
    go = go_lines(arms, lrn)
    out = {"learned": lrn, "void": vl, "stop": st, "go": go,
           "undefined_controls": [x for x in CONTROLS if lrn.get(x) is not True],
           "undefined_lines": [k for k, v in list(st.items()) + list(go.items()) if v is None]}
    if inv:
        out["verdict"] = "INVALID"
        lines.append("INVALID: " + "; ".join(p["name"] for p in inv))
    elif pv or any(vl.values()):
        out["verdict"] = "VOID"
        lines.append("VOID: " + "; ".join([p["name"] for p in pv] + [k for k, v in vl.items() if v]))
    elif any(v is True for v in st.values()):
        out["verdict"] = "STOP"
        lines.append("STOP: " + ", ".join(k for k, v in st.items() if v is True))
    elif out["undefined_lines"]:
        out["verdict"] = UNDEF
        lines.append("UNDEFINED lines: " + ", ".join(out["undefined_lines"]))
    elif all(go.values()):
        out["verdict"] = "GO"
    else:
        out["verdict"] = "BETWEEN"
        lines.append("GO lines failing: " + ", ".join(k for k, v in go.items() if v is False))
    lines.append("STOP " + "; ".join(f"{k}: {v}" for k, v in st.items()))
    lines.append("GO " + "; ".join(f"{k}: {v}" for k, v in go.items()))
    lines.append("learned controls " + "; ".join(f"{k}: {v}" for k, v in lrn.items()))
    out["lines"] = lines
    return out


# ================================================================ preconditions (section 11) and the dev read
def preconditions(files: dict, checks: dict | None, registered_seed: int = 206, prereg_time=None,
                  dev_files=None) -> list:
    """Section 11 for the registered read (with amendment 1). files: {arm: arm-file JSON}; dev_files: every dev arm file
    (superseded ones included), for the GPU-minute total of #14."""
    P = []

    def add(num, kind, name, ok, level=None, detail=None, note=None):
        P.append({"num": num, "kind": kind, "name": name, "ok": bool(ok), "level": level, "detail": detail,
                  "note": note})
    fs = [f for a in ARMS for f in [files.get(a)] if f is not None]
    hosts = {f.get("host") for f in fs}
    gpus = {f.get("gpu") for f in fs}
    dts = {f.get("dtype") for f in fs}
    pe = bool(fs) and all(f.get("paths_existed_at_start") is True for f in fs)   # recorded by the job at its start
    add(1, "require", "host dant123-wk, one GPU name and dtype, home paths exist",
        hosts == {HOST} and len(gpus) == 1 and len(dts) == 1 and pe and fs, "INVALID",
        {"hosts": sorted(map(str, hosts)), "gpus": sorted(map(str, gpus)), "dtypes": sorted(map(str, dts)),
         "paths_exist": pe})
    seeds = {f.get("seed") for f in fs}
    add(2, "require", "registered home set exactly {206}; all eight arm files present",
        seeds == set(REGISTERED) and all(a in files for a in ARMS) and not any(f.get("smoke") for f in fs), "INVALID",
        {"seeds": sorted(map(str, seeds)), "arms": sorted(files)})
    starts = [f.get("start") for f in fs if f.get("start") is not None]
    psha = {f.get("prereg_sha") for f in fs}
    pmatch = bool(fs) and all(f.get("prereg_sha") is not None and f.get("prereg_sha") == f.get("prereg_committed_sha")
                              for f in fs)
    add(3, "require", "prereg committed (REGISTERED) before the first s206 job; every arm ran the committed prereg",
        prereg_time is not None and starts and prereg_time < min(starts) and pmatch and len(psha) == 1, "INVALID",
        {"prereg_commit_time": prereg_time, "first_start": min(starts) if starts else None,
         "prereg_sha": sorted(map(str, psha)), "every_arm_equals_committed_blob": pmatch})
    shas = {f.get("code_sha") for f in fs}
    dirty = {a: f.get("code_dirty") for a, f in files.items()}
    ck_dirty = None if checks is None else checks.get("code_dirty")
    add(4, "require", "one code_sha across arms, equal to GPU_CHECKS'; no arm and no checks from a dirty tree",
        len(shas) == 1 and checks is not None and checks.get("code_sha") in shas
        and all(v is False for v in dirty.values()) and ck_dirty is False, "INVALID",
        {"arms": sorted(map(str, shas)), "checks": None if checks is None else checks.get("code_sha"),
         "code_dirty": dirty, "checks_code_dirty": ck_dirty})
    # amendment 1 (A14): the ADDR positive control is #7 (VOID: ADDR INSTRUMENT-FAIL), not part of #5
    ck5 = ("force_one", "off_identity", "p0", "frozen_replies")
    ck_ok = checks is not None and all((checks.get(k) or {}).get("ok") is True for k in ck5) and \
        bool((checks.get("cpu_tests") or {}).get("ok"))
    add(5, "require", "CPU tests green at code_sha; GPU_CHECKS all true (ADDR positive control: #7)", ck_ok, "INVALID",
        None if checks is None else {k: (checks.get(k) or {}).get("ok") for k in ("cpu_tests",) + ck5})
    sm = {a: arm_summary(f) for a, f in files.items()}

    def det6(a):
        sg = files[a].get("slept_gate_night") or {}
        reads = sg.get("reads") or []
        return {"engaged": sm[a]["engaged"], "checks": sm[a]["engagement"], "D": sm[a]["D"],
                "missing": sm[a]["engagement_missing"], "grad_norm": sg.get("grad_norm"), "W_norm": sg.get("W_norm"),
                "q_norm": sg.get("q_norm"), "override_forwards": sg.get("override_forwards"),
                "nonpermanent_replay_forwards": sg.get("nonpermanent_replay_forwards"), "n_kept": sm[a]["n_kept"],
                "late_guard_kl_mean": sg.get("late_guard_kl_mean"),
                "reads": [{"step": r.get("step"), "all_std": r.get("all_std"),
                           **{k: (r.get(k) or {}).get("mean") for k in ("replay", "negatives", "ordinary",
                                                                         "replay_own_input") if k in r}}
                          for r in reads]}
    add(6, "require", "ENGAGED for all eight arms", all(sm.get(a, {}).get("engaged") for a in ARMS), "VOID",
        {a: det6(a) for a in sm})
    add(7, "require", "ADDR positive control holds", checks is not None and (checks.get("addr_pc") or {}).get("ok"),
        "VOID", None if checks is None else checks.get("addr_pc", {}).get("detail"))
    add(8, "require", ">= 4 kept negatives per night; leak 0 (recomputed); exclusion set = the recomputed set",
        all((sm.get(a, {}).get("n_kept") or 0) >= 4 and sm.get(a, {}).get("leak") == 0
            and sm.get(a, {}).get("exclusion_match") is True for a in ARMS), "VOID",
        {a: {"n_kept": sm[a]["n_kept"], "leak": sm[a]["leak"], "exclusion_match": sm[a]["exclusion_match"]}
         for a in sm})
    ok9, det9 = True, {}
    for a, f in files.items():
        rows = f.get("rows", [])
        rt = {r["text"] for r in rows}
        qa = [r["text"] for r in rows if r["cls"] in ("Qa", "Qa'")]
        other = {r["text"] for r in rows if r["cls"] not in ("Qa", "Qa'")}
        ol = f.get("open_lived", [])
        good = (not set(ol) & rt and not set(qa) & other and not set(ol) & set(qa) and bool(f.get("relived_equal")))
        ok9 &= good
        det9[a] = {"ok": good, "sha_open_lived": f.get("sha_open_lived"), "sha_qa": f.get("sha_qa")}
    ok9 &= len({f.get("sha_open_lived") for f in fs}) == 1 and len({f.get("sha_qa") for f in fs}) == 1
    add(9, "require", "OPEN_LIVED and Qa/Qa' disjoint from the read rows and each other; re-lived day = schedule + EXTRA",
        ok9 and fs, "INVALID", det9)   # amendment 1 (A12): 9-11 are integrity requires, INVALID
    ok10, base_kw, seeds_kw = True, None, {}
    for a, f in files.items():
        kw = dict(f.get("brain_kw") or {})
        ok10 &= "sleep_trace" not in kw
        kw.pop("slept_gate", None)
        seeds_kw[a] = kw.pop("sleep_seed", None)
        if base_kw is None:
            base_kw = kw
        ok10 &= kw == base_kw
    s_main = {seeds_kw[a] for a in files if a not in NOISE_ARMS}
    s_noise = {seeds_kw[a] for a in files if a in NOISE_ARMS}
    ok10 &= len(s_main) == 1 and None not in s_main and all(
        x == next(iter(s_main)) + UNG2_OFFSET for x in s_noise)
    add(10, "require", "sleep_trace absent; other brain_kw equal across arms (UNG2 / GATE2: sleep_seed + 1000)",
        ok10 and fs, "INVALID", {"sleep_seed": seeds_kw})
    add(11, "require", "no loss reads a reply token (continuation_source heard_text; no 'Assistant:' pair)",
        all(sm.get(a, {}).get("pairs_ok") for a in ARMS), "INVALID")
    vl = void_lines(sm)
    noise_ok = not any(v for k, v in vl.items() if k.startswith("noise") or k.startswith("frozen"))
    add(12, "require", "frozen-reply hashes equal; noise rules hold", noise_ok, "VOID",
        {k: v for k, v in vl.items() if k.startswith(("noise", "frozen"))})
    cw = {os.path.realpath(f.get("cwd") or "") for f in fs}
    add(13, "require", "s206 jobs ran from this worktree", cw == {os.path.realpath(ROOT)}, "INVALID", sorted(cw))
    dfs = list(dev_files or [])
    sec = {"s206_arms": sum((f.get("seconds") or 0) for f in fs), "checks": (checks or {}).get("seconds") or 0,
           "dev": sum((f.get("seconds") or 0) for f in dfs)}
    gm = sum(sec.values()) / 60
    f0 = files.get("GATE") or (next(iter(files.values())) if files else None)
    add(14, "report", "night seconds per arm; total GPU-min (s206 + GPU_CHECKS + dev); n(Qa') and its match to P'", True,
        None, {"night_seconds": {a: f.get("night_seconds") for a, f in files.items()}, "gpu_min": round(gm, 1),
               "gpu_seconds_by_part": sec, "n_dev_files": len(dfs), "gpu_min_flag": gm > GPU_MIN_FLAG,
               "qa": qa_match(f0.get("rows", []), f0.get("g_rows")) if f0 else None})
    add(15, "report", "dev s200 EXPLORE figures (see the dev READ)", True, None)
    lrn = learned(sm)
    add(16, "report", "control arms UNDEFINED and the lines they made UNDEFINED", True, None,
        {x: ([f"S5" if x == "FRAME" else f"S6[{x}]", f"G2[{x}]"] + (["G4"] if x == "FRAME" else []))
         for x in CONTROLS if lrn.get(x) is not True})
    return P


def dev_read(files: dict, checks: dict | None, superseded=()) -> dict:
    """Dev s200 (EXPLORE, no verdict): engagement, D, timing, the cost projection, the GATE_LR fallback decision and
    the futility stop (F1 / F2). superseded: earlier dev files of an arm (the one declared GATE fallback re-run); their
    seconds count as spent and they are listed."""
    sm = {a: arm_summary(f) for a, f in files.items()}
    superseded = list(superseded)
    lines = ["EXPLORE (dev s200): no verdict"]
    for a in DEV_ARMS:
        s = sm.get(a)
        if s is None:
            lines.append(f"{a}: missing")
            continue
        lines.append(f"{a}: engaged {s['engaged']} {s['engagement']} missing {s['engagement_missing']}; D {fmt(s['D'])}; "
                     f"R_Q {fmt(s['R_Q'])} R_RL {fmt(s['R_RL'])} K_Q {fmt(s['K_Q'])} K_RL {fmt(s['K_RL'])}; "
                     f"ADDR {fmt(s['ADDR'])} ({s['ADDR_hits']}/{s['ADDR_n']}); night {s['night_seconds']}s total "
                     f"{s['seconds']}s")
    decision = "PROCEED"
    g = sm.get("GATE")
    fb_used = g is not None and ((files["GATE"].get("slept_gate_night") or {}).get("gate_lr") == FALLBACK_LR)
    if g is None or sm.get("UNG") is None or sm.get("FRAME") is None:
        decision = "INCOMPLETE"
    else:
        eg = g.get("engagement") or {}
        need = ("i_std", "iii_W") + (("iii_q",) if _wkv_arm(files["GATE"]) else ())
        complete = not g.get("engagement_missing") and all(k in eg for k in need)
        inert = complete and (not eg["i_std"] or not eg["iii_W"] or not eg.get("iii_q", True))
        if not complete:
            decision = "HOLD: GATE engagement record incomplete " + str(g.get("engagement_missing") or
                                                                         [k for k in need if k not in eg])
        elif inert and not fb_used:
            decision = f"FALLBACK: set GATE_LR = {FALLBACK_LR} by a dated amendment before s206 (once)"
        elif not g["engaged"] or not sm["UNG"]["engaged"] or not sm["FRAME"]["engaged"]:
            decision = "HOLD: an arm NOT ENGAGED on dev" + (" after the fallback (not repeated)" if fb_used else "")
        else:
            f1 = all3(*(le(g.get(f"R_{w}"), DEV_F1) for w in WINDOWS))
            mx = max([x for x in (sm["UNG"].get("ADDR"), sm["FRAME"].get("ADDR")) if x is not None], default=None)
            n = g.get("ADDR_n") or 0
            f2 = None if g.get("ADDR") is None or mx is None or not n else \
                bool(lt(g["ADDR"], mx + DEV_F2_ROWS / n))
            lines.append(f"futility F1 (R <= {DEV_F1} both windows): {f1}; F2 (ADDR not above max(UNG, FRAME) by >= 1 "
                         f"row): {f2}")
            if f1 or f2:
                decision = "STOP-BY-PREDICTION (s206 not run)"
            elif f1 is None or f2 is None:
                decision = "HOLD: a futility input missing"
    nU = sm.get("UNG", {}).get("night_seconds")
    ov = [s["seconds"] - (s["night_seconds"] or 0) for s in sm.values() if s.get("seconds") is not None]
    o = sum(ov) / len(ov) if ov else None
    proj = None if nU is None or o is None else 8 * COST_MULT * nU + 8 * o
    spent = sum((s.get("seconds") or 0) for s in sm.values()) + ((checks or {}).get("seconds") or 0) + \
        sum((f.get("seconds") or 0) for f in superseded)
    cost = {"n_U": nU, "o": o, "projected_s206_s": proj, "spent_s": spent,
            "total_h": None if proj is None else (spent + proj) / 3600}
    if cost["total_h"] is not None and cost["total_h"] > COST_CAP_H and decision == "PROCEED":
        decision = f"COST: projected {cost['total_h']:.2f} GPU-h > {COST_CAP_H}: file a cost amendment before s206"
    lines.append(f"cost: n_U {fmt(nU)} s, o {fmt(o)} s, projected s206 {fmt(proj)} s, spent {fmt(float(spent))} s, total "
                 f"{fmt(cost['total_h'])} GPU-h (cap {COST_CAP_H})")
    lines.append(f"GATE_LR fallback used: {fb_used}")
    if superseded:
        lines.append("superseded dev files (seconds counted as spent): " + ", ".join(
            f"{f.get('arm')} start {f.get('start')} gate_lr {(f.get('slept_gate_night') or {}).get('gate_lr')} "
            f"{f.get('seconds')}s" for f in superseded))
    lines.append(f"DEV DECISION: {decision}")
    return {"label": "EXPLORE", "decision": decision, "cost": cost, "fallback_used": fb_used, "lines": lines,
            "superseded": [{"arm": f.get("arm"), "start": f.get("start"), "seconds": f.get("seconds"),
                            "gate_lr": (f.get("slept_gate_night") or {}).get("gate_lr")} for f in superseded],
            "D": {a: s.get("D") for a, s in sm.items()}, "summaries": sm}


def _wkv_arm(f: dict) -> bool:
    return ARM_MODE.get(f.get("arm"), f.get("mode")) in ("wkv", "wkv_frame") or f.get("mode") in ("wkv", "wkv_frame")


# ================================================================ checks (GPU; host dant123-wk)
def _ref_plastic():
    """The pre-build commit's plastic_cortex module (git show; never written into brain/)."""
    import importlib.util
    src = subprocess.run(["git", "-C", ROOT, "show", f"{PRE_BUILD}:brain/plastic_cortex.py"], capture_output=True,
                         text=True, check=True).stdout
    d = tempfile.mkdtemp(prefix="acs2_ref_")
    path = os.path.join(d, "_ref_plastic_acs2.py")
    with open(path, "w") as fh:
        fh.write(src)
    spec = importlib.util.spec_from_file_location("brain._ref_plastic_acs2", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    shutil.rmtree(d, ignore_errors=True)
    return mod


def _detach_gate(p):
    p.slept_gate = None
    p.gate_feature = None


def _equal_out(a, b) -> bool:
    import torch
    return torch.equal(a[0], b[0]) and all(torch.equal(x, y) for x, y in zip(a[1], b[1]))


def _out_hash(outs) -> str:
    h = hashlib.sha256()
    for lg, st in outs:
        h.update(lg.detach().float().cpu().contiguous().numpy().tobytes())
        for s in st:
            h.update(s.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def run_cpu_tests() -> dict:
    """The section 10 CPU test list, CUDA hidden, at this code_sha."""
    tests = ["brain/tests/test_slept_gate.py", "brain/tests/test_acs2_s0.py", "brain/tests/test_reply_hold.py",
             "brain/tests/test_synapse_blocks.py", "brain/tests/test_cds.py", "brain/tests/test_crl_s0a.py",
             "tests/test_plastic_cortex.py"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", *tests], cwd=ROOT, env=env, capture_output=True, text=True)
    tail = r.stdout.strip().splitlines()[-1:] if r.stdout.strip() else []
    return {"ok": r.returncode == 0, "returncode": r.returncode, "summary": tail, "tests": tests,
            "seconds": round(time.time() - t0, 1)}


def run_checks(paths_by_seed: dict, cortex, primary: int, cpu_tests: bool = True, log=print,
               device: str = "cpu") -> dict:
    """GPU_CHECKS (section 9 item 4): force_one bitwise, OFF identity vs the pre-build code, P0 plumbing, the frozen
    replies of every read row per home (with sha256), the ADDR positive control on the banked primary trunk."""
    import torch
    from brain import clock
    from brain.brain import GATE_SEED_OFFSET, Brain
    from brain.experiments import crl_s0a as C
    from brain.experiments.ermr_0b import free_gpu
    t0 = time.time()
    out = {**provenance(), **device_info(device),
           "start": t0, "cwd": os.getcwd(), "primary": primary, "seeds": sorted(paths_by_seed)}
    out["cpu_tests"] = run_cpu_tests() if cpu_tests else {"ok": None, "skipped": True}
    sets = {}
    for s, pth in paths_by_seed.items():
        sets[s] = build_sets2(pth["trunk"], pth["banked_dir"], pth.get("life_override"))
    work = tempfile.mkdtemp(prefix="acs2_checks_", dir=os.path.join(ROOT, "_scratch"))
    b = None
    try:
        pth = paths_by_seed[primary]
        cp = os.path.join(work, "snap")
        shutil.copytree(pth["snap"], cp)
        meta = json.load(open(os.path.join(cp, "meta.json")))
        clock.set(lambda: meta["last_sleep"])
        kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in sets[primary]["life_res"]["brain_kw"].items()
              if k != "sleep_trace"}
        b = Brain(cp, cortex=cortex, sleep_on_restart=False, lock=False, **kw)
        p = b.cortex.plastic
        base = [x.to(p.z["emb.weight"].dtype) for x in b.base]
        pipe = b.cortex.pipe
        # frozen replies, every read row of every home
        fr = {}
        for s in sets:
            fr[str(s)] = frozen_replies(p, b.base, read_texts(sets[s]["rows"]))
        out["frozen_replies"] = {"ok": all(len(v) for v in fr.values()), "y": fr,
                                 "sha256": {s: y_hash(v) for s, v in fr.items()}}
        y0 = fr[str(primary)]
        rows = list(y0)[:N_FORCE_ROWS]
        ids_l = []
        for t in rows:
            sg = segments(pipe, t, y0[t])
            ids_l.append(sg[0] + sg[1] + sg[2] + sg[3])
        ung = [_fwd(p, ids, base, True) for ids in ids_l]
        # OFF identity vs the pre-build code (same adapters, same rows), bitwise
        REF = _ref_plastic()
        with torch.random.fork_rng(devices=[]):
            ref = REF.PlasticCortex(b.raw_cortex, rank=p.rank)
        ref.load_state_dict(p.state_dict())
        ro = [_fwd(ref, ids, base, True) for ids in ids_l]
        out["off_identity"] = {"ok": all(_equal_out(a, c) for a, c in zip(ung, ro)), "n_rows": len(ids_l),
                               "hash_new": _out_hash(ung), "hash_ref": _out_hash(ro), "ref_commit": PRE_BUILD}
        del ref, ro, REF
        free_gpu()
        # force_one: a gate attached (each feature) with exact ones == the ungated forward, bitwise; P0 with the gate
        fo, p0 = {}, {}
        for feat in ("wkv", "hist", "bow", "hid"):
            rng0 = torch.get_rng_state()
            p.attach_gate(feat, b.sleep_seed + GATE_SEED_OFFSET)
            fo[f"{feat}_rng_untouched"] = torch.equal(rng0, torch.get_rng_state())
            p.slept_gate.force_one = True
            fo[feat] = all(_equal_out(_fwd(p, ids, base, True), u) for ids, u in zip(ids_l, ung))
            p.slept_gate.force_one = False
            ok = True
            for ids in ids_l:
                _, on = _fwd(p, ids, base, True)
                _, off = _fwd(p, ids, base, False)
                ok &= all(torch.equal(on[k], off[k]) for k in range(3))
            p0[feat] = ok
            _detach_gate(p)
        out["force_one"] = {"ok": all(fo.values()), "detail": fo, "n_rows": len(ids_l)}
        out["p0"] = {"ok": all(p0.values()), "detail": p0, "note": "plumbing only (passes by construction)"}
        b.release()
        b = p = None
        free_gpu()
        # ADDR positive control on the banked primary trunk (ungated): addr_read vs CRL's own Reader / read_text
        cp2 = os.path.join(work, "trunk")
        shutil.copytree(pth["trunk"], cp2)
        meta2 = json.load(open(os.path.join(cp2, "meta.json")))
        clock.set(lambda: meta2["last_sleep"])
        b = Brain(cp2, cortex=cortex, sleep_on_restart=False, lock=False, **kw)
        out["addr_pc"] = addr_positive_control(b, sets[primary], primary,
                                               n_required=None if pth.get("life_override") else ADDR_N)
        b.release()
        b = None
        out["all_ok"] = all((out[k] or {}).get("ok") for k in ("force_one", "off_identity", "p0", "frozen_replies",
                                                                  "addr_pc"))
        if cpu_tests:
            out["all_ok"] = out["all_ok"] and bool(out["cpu_tests"]["ok"])
        return out
    finally:
        if b is not None:
            b.release()
        b = None
        free_gpu()
        clock.set(None)
        out["end"] = time.time()
        out["seconds"] = round(out["end"] - t0, 1)
        shutil.rmtree(work, ignore_errors=True)


def addr_positive_control(b, sets: dict, seed: int, n_required: int | None = ADDR_N) -> dict:
    """On an ungated trunk: addr_read (with CRL's own frame encode("User: q\\n\\n"), so the inputs are identical) and
    CRL's read_text c["re"] give the same j* on every P row and similarities within 1e-3 (the pass criterion: the
    instrument's arithmetic), on exactly n_required P rows (8; None = the 0.1B smoke). Also recorded per row: whether the
    registered read ids (addr_ids, section 6) equal CRL's ids, and addr_read on addr_ids vs CRL's c (j*, max diff; report:
    the frames differ by design, so a different j* there is content, not instrument). Also reported against the banked
    crl_s0a/s<seed>.json."""
    import torch
    from brain.experiments import crl_s0a as C
    rd = C.Reader(b)
    try:
        p = rd.p
        eps = b.hippocampus.episodes
        re_d, sigs = [], []
        for e in eps:
            _, st, sig = rd.fwd(rd.pipe.encode(f"{e.text}\n\n"), rd.base, True, g=0.0, capture=True)
            re_d.append(rd.deep_of(st, rd.base))
            sigs.append(sig)
        dev = p.z["emb.weight"].device
        orig_d = [[e.delta[3 * l + 1].to(dev).float() for l in rd.deep] for e in eps]
        idx = {"re": C.Index(re_d), "orig": C.Index(orig_d), "rank": C.SigIndex(sigs)}
        keys = torch.stack([e.key for e in eps]).float()
        sham, check = C.make_sham(p, seed), []
        base = [s.to(p.z["emb.weight"].dtype) for s in b.base]
        aidx = addr_index(p, base, [e.text for e in eps])
        rows, ok = [], True
        banked = None
        bf = os.path.join(C.RESULTS, f"s{seed}.json")
        if os.path.exists(bf):
            banked = json.load(open(bf)).get("texts", {})
        for r in [r for r in sets["rows"] if r["cls"] == "P"]:
            crl = C.read_text(rd, r["text"], idx, sham, keys, check)["c"]["re"]
            ar = addr_read(p, base, rd.ids(r["text"]), aidx)
            dmax = max(abs(x - y) for x, y in zip(crl, ar["c"]))
            same = C.argmax(crl) == ar["j"] and dmax <= 1e-3
            ok &= same
            reg_ids = addr_ids(rd.pipe, r["text"])
            areg = addr_read(p, base, reg_ids, aidx)
            dreg = max(abs(x - y) for x, y in zip(crl, areg["c"])) if areg["c"] is not None else None
            bj = C.argmax(banked[r["text"]]["c"]["re"]) if banked and r["text"] in banked else None
            rows.append({"text": r["text"], "j_crl": C.argmax(crl), "j_addr": ar["j"], "max_diff": dmax, "same": same,
                         "j_banked_crl_file": bj, "registered_ids_equal_crl_ids": reg_ids == rd.ids(r["text"]),
                         "j_addr_registered_ids": areg["j"], "max_diff_registered_ids": dreg,
                         "same_registered_ids": areg["j"] == C.argmax(crl) and dreg is not None and dreg <= 1e-3})
        n_ok = n_required is None or len(rows) == n_required
        return {"ok": bool(ok and rows and n_ok), "detail": rows, "n": len(rows), "n_required": n_required,
                "vs_banked_file": sum(1 for x in rows if x["j_banked_crl_file"] == x["j_addr"]),
                "registered_ids_same_j": sum(1 for x in rows if x["j_addr_registered_ids"] == x["j_crl"])}
    finally:
        rd.close()


# ================================================================ CLI
def _load_cortex(model, device):
    from brain.cortex import Cortex, resolve_model
    return Cortex(model_path=resolve_model(model), device=device)


def cmd_checks(a):
    if not a.smoke and socket.gethostname() != HOST:
        print(f"checks: host {socket.gethostname()} is not {HOST}", file=sys.stderr)
        sys.exit(3)
    if a.smoke:
        pth = smoke_paths(a)
        life = json.load(open(pth["life"]))
        night = max(x["day"] for x in life["lived"] if x.get("line", "trunk") == "trunk")
        bank = _smoke_bank(life, night, tempfile.mkdtemp(prefix="acs2_bank_", dir=os.path.dirname(pth["snap"])))
        pth.update(banked_dir=bank, life_override=pth["life"])
        paths = {life["seed"]: pth}
        primary = life["seed"]
    else:
        paths = {s: home_paths(s) for s in (a.seed, 200) if s is not None}
        primary = a.seed
        refuse_unclean(provenance(), "checks")
        for s, pth in paths.items():
            miss = [k for k in ("life", "trunk", "snap") if not os.path.exists(pth[k])]
            if miss:
                print(f"checks: s{s} missing {miss}", file=sys.stderr)
                sys.exit(2)
    cortex = _load_cortex(a.model, a.device)
    out = run_checks(paths, cortex, primary, cpu_tests=not a.no_cpu_tests, device=a.device)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"checks: all_ok {out['all_ok']} " + " ".join(f"{k}={(out.get(k) or {}).get('ok')}" for k in
                                                        ("cpu_tests", "force_one", "off_identity", "p0",
                                                         "frozen_replies", "addr_pc")))


def gate_ok(checks: dict) -> bool:
    keys = ("cpu_tests", "force_one", "off_identity", "p0", "frozen_replies", "addr_pc")
    return bool(checks.get("all_ok")) and all((checks.get(k) or {}).get("ok") is True for k in keys)


def cmd_gate(a):
    try:
        ck = json.load(open(a.checks))
    except Exception as e:
        print(f"gate: cannot read {a.checks}: {e}", file=sys.stderr)
        sys.exit(1)
    ok = gate_ok(ck)
    print(f"gate: {'OK' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


def cmd_night(a):
    if a.arm not in ARMS:
        print(f"night: arm must be one of {ARMS}", file=sys.stderr)
        sys.exit(2)
    if a.smoke:
        if not (a.life and a.snap):
            print("night --smoke needs --life and --snap", file=sys.stderr)
            sys.exit(2)
        paths = smoke_paths(a)
        seed = json.load(open(paths["life"]))["seed"]
    else:
        seed = a.seed
        if seed not in REGISTERED | DEV:
            print(f"night: seed {seed} is neither the registered {sorted(REGISTERED)} nor the dev {sorted(DEV)} home",
                  file=sys.stderr)
            sys.exit(2)
        if socket.gethostname() != HOST:
            print(f"night: host {socket.gethostname()} is not {HOST}; no arm file written", file=sys.stderr)
            sys.exit(3)
        if os.path.exists(a.out):   # a re-run (the one dev GATE fallback) writes a new file; nothing is overwritten
            print(f"night: {a.out} exists; write the re-run to a new file (e.g. s200_GATE_lr1e-2.json)", file=sys.stderr)
            sys.exit(2)
        refuse_unclean(provenance(), "night")
        paths = home_paths(seed)
    miss = [k for k in ("life", "trunk", "snap") if not os.path.exists(paths[k])]
    if miss:
        print(f"night: s{seed} missing {miss} ({paths}); no arm file written", file=sys.stderr)
        sys.exit(2)
    y = None
    if not a.smoke:
        ck = json.load(open(a.checks))
        y = ck["frozen_replies"]["y"][str(seed)]
    cortex = _load_cortex(a.model, a.device)
    out = run_night(paths, cortex, seed, a.arm, os.path.abspath(a.workdir), y, a.smoke, device=a.device)
    out["paths_existed_at_start"] = True
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    s = arm_summary(out)
    print(f"s{seed} {a.arm}: engaged {s['engaged']} D {fmt(s['D'])} R_Q {fmt(s['R_Q'])} R_RL {fmt(s['R_RL'])} "
          f"ADDR {fmt(s['ADDR'])} K_off {s['K_off']} ABST {s['ABST']} night {out.get('night_seconds')}s "
          f"total {out.get('seconds')}s -> {a.out}")


def _arm_files(pattern) -> list:
    """Every arm file matching the glob (READ files and other JSON beside them are skipped)."""
    out = []
    for f in sorted(glob.glob(pattern)):
        d = json.load(open(f))
        if isinstance(d, dict) and d.get("arm") in ARMS:
            d["_file"] = f
            out.append(d)
    return out


def _files(pattern) -> dict:
    """Registered read: exactly one file per arm (two files for an arm raise)."""
    out = {}
    for d in _arm_files(pattern):
        if d.get("arm") in out:
            raise ValueError(f"two files for arm {d['arm']}: {d['_file']}")
        out[d.get("arm")] = d
    return out


def _files_dev(pattern) -> tuple:
    """Dev read: the latest file per arm by start (the one declared GATE fallback re-run supersedes the first GATE
    night) -> ({arm: kept file}, [superseded files])."""
    out, sup = {}, []
    for d in sorted(_arm_files(pattern), key=lambda d: d.get("start") or 0):
        if d.get("arm") in out:
            sup.append(out[d["arm"]])
        out[d.get("arm")] = d
    return out, sup


def report_txt(res: dict) -> str:
    L = [f"ACS-2 Step 0 READ: {res['verdict']}", ""]
    L += res["ladder"]["lines"]
    L.append("")
    for p in res["preconditions"]:
        L.append(f"[{p['num']}] {p['kind']} {p.get('level') or ''} {p['name']}: {p['ok']}")
    L.append("")
    for a, s in res["summaries"].items():
        ci = clopper_pearson(s["K_off"], s["K_off_n"])
        ca = clopper_pearson(s["ADDR_hits"], s["ADDR_n"])
        L.append(f"{a}: engaged {s['engaged']} D {fmt(s['D'])} | " + " ".join(
            f"{k} {fmt(s.get(k))}" for k in ("R_Q", "R_RL", "K_Q", "K_RL", "RT_Q", "RT_RL", "RP_Q", "RP_RL", "SELF"))
                 + f" | ADDR {s['ADDR_hits']}/{s['ADDR_n']} {ca} ADDR' {fmt(s.get('ADDR' + chr(39)))}"
                 + f" | K_off {s['K_off']}/{s['K_off_n']} {ci} | ABST {s['ABST']} answer rate {s['answer_rate']}")
        if s.get("bins"):
            for c, bb in s["bins"].items():
                L.append(f"   bins {c}: " + " ".join(f"{k} {fmt(v)}" for k, v in bb.items() if k != "peaks"))
    return "\n".join(L)


def cmd_read(a):
    checks = json.load(open(a.checks)) if os.path.exists(a.checks) else None
    if a.dev:
        files, sup = _files_dev(a.glob)
        res = dev_read(files, checks, sup)
        txt = "\n".join(res["lines"])
        res = {k: v for k, v in res.items() if k != "summaries"} | {"summaries": res["summaries"]}
    else:
        files = _files(a.glob)
        pre = preconditions(files, checks, prereg_time=prereg_registered_time(), dev_files=_arm_files(a.dev_glob))
        sm = {k: arm_summary(f) for k, f in files.items()}
        lad = ladder(sm, pre)
        res = {"verdict": lad["verdict"], "ladder": lad, "preconditions": pre, "summaries": sm}
        txt = report_txt(res)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".json", "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    with open(a.out + ".txt", "w") as fh:
        fh.write(txt + "\n")
    print(txt)


def queue_lines(seeds) -> list:
    """The gpu_queue lines of section 10 for the given seeds."""
    wt = ROOT
    out = [f'bash {TOOLS}/gpu_queue.sh add "cd {wt} && bash {TOOLS}/memcap.sh 14 -- {PY} -u -m '
           f'brain.experiments.acs2_s0 checks --seed 206 --out brain/experiments/results/acs2_s0/GPU_CHECKS.json"']
    for s in seeds:
        arms = DEV_ARMS if s in DEV else ARMS
        for arm in arms:
            dst = f"brain/experiments/results/acs2_s0/dev/s{s}_{arm}.json" if s in DEV else \
                f"brain/experiments/results/acs2_s0/s{s}_{arm}.json"
            out.append(f'bash {TOOLS}/gpu_queue.sh add "cd {wt} && {PY} -m brain.experiments.acs2_s0 gate --checks '
                       f'brain/experiments/results/acs2_s0/GPU_CHECKS.json && bash {TOOLS}/memcap.sh 14 -- {PY} -u -m '
                       f'brain.experiments.acs2_s0 night --seed {s} --arm {arm} --out {dst} --workdir '
                       f'{wt}/_scratch/acs2/work"')
    return out


def cmd_queue(a):
    for ln in queue_lines(a.seeds):
        print(ln)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("checks")
    c.add_argument("--seed", type=int, default=206)
    c.add_argument("--out", required=True)
    c.add_argument("--model", default="1.5b")
    c.add_argument("--device", default="cuda")
    c.add_argument("--smoke", action="store_true", help="0.1B CPU plumbing on a smoke life (--life, --snap)")
    c.add_argument("--life")
    c.add_argument("--snap")
    c.add_argument("--no-cpu-tests", action="store_true")
    c.set_defaults(fn=cmd_checks)
    g = sp.add_parser("gate")
    g.add_argument("--checks", required=True)
    g.set_defaults(fn=cmd_gate)
    n = sp.add_parser("night")
    n.add_argument("--seed", type=int, default=None)
    n.add_argument("--arm", required=True)
    n.add_argument("--out", required=True)
    n.add_argument("--workdir", required=True)
    n.add_argument("--checks", default=CHECKS_DEFAULT, help="GPU_CHECKS.json holding the stored frozen replies")
    n.add_argument("--smoke", action="store_true")
    n.add_argument("--life")
    n.add_argument("--snap")
    n.add_argument("--model", default="1.5b")
    n.add_argument("--device", default="cuda")
    n.set_defaults(fn=cmd_night)
    r = sp.add_parser("read")
    r.add_argument("--glob", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--dev", action="store_true")
    r.add_argument("--checks", default=CHECKS_DEFAULT)
    r.add_argument("--dev-glob", default=os.path.join(RESULTS, "dev", "s200_*.json"),
                   help="every dev arm file (for the GPU-minute total of precondition 14)")
    r.set_defaults(fn=cmd_read)
    q = sp.add_parser("queue")
    q.add_argument("--seeds", type=int, nargs="+", default=[200, 206])
    q.set_defaults(fn=cmd_queue)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
