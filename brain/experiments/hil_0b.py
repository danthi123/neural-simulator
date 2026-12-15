# Capability: Episodic recall
# Record: brain/research/2026-12-13-hil-0b-prereg.md (HIL Step 0b, registered before any home is scored); harness and
#   bars carried from brain/research/2026-12-13-erm-r-plumbing-0b-prereg.md (A1 controls, A3 first-Brain rule)
# Expected-fail: likely (prereg prior ~0.25; CRL S0a: the slept contribution is not cue-addressed, so a licence only
#   moves dose between turns; SWITCH and erm_r both failed on this battery)
"""HIL Step 0b: hippocampal-index licensing of the slept expression (Brain(expression_mode="hil:<g_fire>:<g_nofire>"),
brain/erm.py + Brain._hil_read) on the held-out banked B* night-4 homes s206-s211. A thin runner over
brain/experiments/ermr_0b.py: the same home copy, the same live battery path (ermr_0b.probe_arm: life.probe arm
"intact", rho_reply_probe's INTACT path), the same Tap, the same per-battery counts (ermr_0b.arm_metrics: CEX matcher,
fox told name, life.mark_item content, new empty, invented never) and the same A1 controls; no calibration (HIL reads
no dreams, so no C4 and no erm_calib.pt).

Arms (in this order; the FIRST Brain of the process is the unset arm, prereg): unset, damp:1.0, damp:0.0, off@site
(controls C1-C3, >= 18/20 rows each), hil:0.75:0.0 (primary), hilshuf:0.75:0.0 (report since A1: the primary's flags
permuted across ALL turns by the Brain's shuf generator), the licence controls of prereg Amendment A1, each run as
Brain(expression_mode="hilfix:0.75:0.0") on flags built here from the primary's own per-turn records (fix_flags):
qlic (every row B* was read on = every question), permq0-2 (the primary's fire flags permuted among those question rows,
3 seeded draws), toldlic and permt0-2 (report: every told row; flags permuted among the told rows only); then
hil:1.0:0.0 and hil:1.0:0.5 (report only), damp:0.25 / 0.5 / 0.75 (the dose frontier). 19 arms. Each hil / hilshuf
turn records info["erm"] = {fire, j, rho, g, ...} (hilshuf: + fire_shuf; hilfix: fire_fix, no B* read).

Reader (`read`): the prereg ladder (with A1). Home set exactly s206-s211, else UNDEFINED. VOID if any home's controls
fail or the primary is not ENGAGED (B* fires on >= 30% of told rows pooled, told = H + rotating, AND on >= 1 told row
of every home). Then KILL on any bar whose inputs are defined -> UNDEFINED -> PASS (all) -> KILL (any) -> BETWEEN.
KILL: K1 intrusions > 0.60 x INTACT, K2 K < 0.75, K3 within 1 of the best frontier point, K4 within 1 of qlic, K5
within 1 of the permq mean. PASS: guards P1 P2 P5 P6 (met by construction: non-firing rows run at g 0 = A0) and the
evidence P3 K >= 0.88, P4 ci >= best frontier, qlic and permq mean + 3 each, P7 ci above the best frontier arm on
>= 4/6 homes. INTACT and A0 (K, intrusions, invented) are the banked rr rows.
Reports: fire rate by kind per hil arm, fire agreement across hil arms (~1e-3 TF32 noise after the first Brain can
flip a rho at the bar), per-home ci differences vs every reference, told-row content split by the primary's fire
(primary / damp:0.0 / damp:0.75 / unset / qlic, native recall fetch), the report-only arms' counts.
`engage` (A1): a GPU-saving pre-read of B* on the battery texts of all six homes against the store before the battery
(no replies); the home jobs refuse to run (--require-engaged) unless it is ENGAGED on the registered bars. The
registered engagement is still read on the primary's own run.

CPU plumbing smoke (12-14, 0.1B, the 2-day dev life s7 of the erm_r smoke, scratch-only B* bar 0.3; NOT a read;
_scratch/hil/smoke_hil0b_a1.log): all 19 arms + engage ran, 972 s CPU; C1-C3 20/20; fire agreement across the hil arms
20/20; every licence control applied exactly its fix_flags; the engage pre-read's fires equal the run's 20/20; the
open-story row (no "?") never fires (g 0). (At bar 0.3 nearly every question fires, so the permutations are trivial
there; their construction is tested in test_hil.test_fix_flags.)

GPU estimate (3090, 1.5B): per home 19 arms x (home copy + 20-row battery ~15 s + per-reply lift 2 passes) ~9 min;
B* on the 4 hil / hilshuf arms (19 questions x K=8 x 24 tokens) ~1 min each; model load 0.5 min: ~13 GPU-min per home,
~80 for s206-211 serial; first the identity checks (ermr_gpu_checks hil: weekly ~10 + rr ~4) ~15 and the engagement
pre-read (one load, 6 homes x ~1.5) ~10. About 105 GPU-min in all.

Commands (GPU free; from the worktree; queue order = checks, engage, homes; every home job is gated on both):
    cd /home/dant123/Projects/sim/_scratch/wt-mixday
    bash /home/dant123/Projects/sim/tools/mem_ok.sh 14
    bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && \\
      bash /home/dant123/Projects/sim/tools/memcap.sh 14 -- /home/dant123/Projects/sim/.venv/bin/python -u -m \\
      brain.experiments.ermr_gpu_checks hil --out brain/experiments/results/hil_0b/GPU_CHECKS.json'
    bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && \\
      /home/dant123/Projects/sim/.venv/bin/python -m brain.experiments.ermr_gpu_checks gate --require hil \\
      --checks brain/experiments/results/hil_0b/GPU_CHECKS.json && \\
      bash /home/dant123/Projects/sim/tools/memcap.sh 14 -- /home/dant123/Projects/sim/.venv/bin/python -u -m \\
      brain.experiments.hil_0b engage --home _scratch/brainv2/aws/20261204-0*/work/bstarB_s20[6-9]/trunk \\
      _scratch/brainv2/aws/20261204-0*/work/bstarB_s21[01]/trunk --out brain/experiments/results/hil_0b/ENGAGE.json'
    bash -c 'for H in /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch/brainv2/aws/20261204-0*/work/bstarB_s20[6-9]/trunk \\
                    /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch/brainv2/aws/20261204-0*/work/bstarB_s21[01]/trunk; do
      S=$(basename $(dirname $H)); S=${S#bstarB_}
      bash /home/dant123/Projects/sim/tools/gpu_queue.sh add "cd /home/dant123/Projects/sim/_scratch/wt-mixday && \\
        /home/dant123/Projects/sim/.venv/bin/python -m brain.experiments.ermr_gpu_checks gate --require hil \\
        --checks brain/experiments/results/hil_0b/GPU_CHECKS.json && \\
        bash /home/dant123/Projects/sim/tools/memcap.sh 14 -- /home/dant123/Projects/sim/.venv/bin/python -u -m \\
        brain.experiments.hil_0b home --home $H --out brain/experiments/results/hil_0b/$S.json \\
        --require-engaged brain/experiments/results/hil_0b/ENGAGE.json \\
        --workdir /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch/hil/work"; done'
    /home/dant123/Projects/sim/.venv/bin/python -m brain.experiments.hil_0b read \\
        --glob 'brain/experiments/results/hil_0b/s*.json' --out brain/experiments/results/hil_0b/READ

    python -m brain.experiments.hil_0b home --home <.../bstarB_sN/trunk> --out <file> [--model 1.5b] [--device cuda]
        [--workdir DIR] [--arms a,b,...] [--smoke] [--require-engaged ENGAGE.json] [--window turn|reply]
    python -m brain.experiments.hil_0b engage --home H [H ...] --out ENGAGE.json [--model 1.5b] [--device cuda]
    python -m brain.experiments.hil_0b read [--glob ...] [--out PREFIX] [--label TEXT]

--window (after the 0b KILL, exploratory; default "turn" = the registered run): Brain(expression_window=...) for every
non-control arm (CONTROLS run as registered); "reply" reads each heard turn at full gain and applies g only while the
reply is spoken (brain/brain.py expression_window). Recorded as the file's "window" and each arm's "window". The Tap's
per-reply lift is still the turn-window lift (prompt + reply at g from the pre-read state; a report only). Read one
window per glob (the arm names are the same in both): `read --glob '.../s*_reply.json' --label "EXPLORATORY reply"`.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import socket
import sys
import tempfile
import time

from brain.experiments import ermr_0b as R

ROOT = R.ROOT
RESULTS = os.path.join(ROOT, "brain", "experiments", "results", "hil_0b")
DEFAULT_WORK = os.path.join(ROOT, "_scratch", "hil", "work")   # on disk (/tmp is RAM)

CONTROLS = R.CONTROLS                                  # unset, damp:1.0, damp:0.0, off@site (A1)
PRIMARY, SHUF = "hil:0.75:0.0", "hilshuf:0.75:0.0"     # hilshuf (all-turn permutation): report only since prereg A1
N_PERM = 3                                             # permutation draws per within-class null (prereg A1)
QLIC = "qlic:0.75:0.0"                                 # licence = every row the primary read B* on (a question)
PERMQ = tuple(f"permq{k}:0.75:0.0" for k in range(N_PERM))   # primary's flags permuted among those question rows
TOLDLIC = "toldlic:0.75:0.0"                           # report: licence = every told row (a host oracle)
PERMT = tuple(f"permt{k}:0.75:0.0" for k in range(N_PERM))   # report: primary's flags permuted among told rows only
FIX = (QLIC,) + PERMQ + (TOLDLIC,) + PERMT             # run as Brain(expression_mode="hilfix:...") with given flags
REPORT = ("hil:1.0:0.0", "hil:1.0:0.5")
FRONTIER = ("damp:0.25", "damp:0.5", "damp:0.75")
ARMS = CONTROLS + (PRIMARY, SHUF) + FIX + REPORT + FRONTIER
SEEDS = tuple(range(206, 212))                         # HELD-OUT homes (s200-205 informed g_fire)
UNDEF = R.UNDEF
TOLD = ("H", "rotating")
PERM_SEED = 104729                                     # prime; own random.Random per (home, class, draw)
# ---- bars (prereg 2026-12-13-hil-0b-prereg.md + Amendment A1; fixed before any home is scored)
ENGAGE_TOLD = 0.30                                     # B* fires on >= 30% of told rows pooled (primary arm)
ENGAGE_HOME_TOLD = 1                                   # A1: and on >= 1 told row of every home
CTRL_MIN = R.CTRL_MIN                                  # 18 / 20
PASS_INTR, KILL_INTR = R.PASS_INTR, R.KILL_INTR        # 0.30 / 0.60 x INTACT
PASS_K, KILL_K = R.PASS_K, R.KILL_K                    # 0.88 / 0.75
PASS_EMPTY, PASS_INVENT = R.PASS_EMPTY, R.PASS_INVENT  # <= 1 / <= INTACT + 1
MG = {"fox": 1, "pass": 3, "kill": 1, "homes": 4}      # the 6-home margins; A1: per-home sign on >= 4/6


def hil_parts(arm: str):
    """("hil" | "hilshuf" | "hilsb", g_fire, g_nofire) of a B*-reading arm name, else None (hilsb: SBL, sbl_0b.py)."""
    m = re.fullmatch(r"(hil|hilshuf|hilsb):([0-9.]+):([0-9.]+)", arm)
    return (m.group(1), float(m.group(2)), float(m.group(3))) if m else None


def fix_parts(arm: str):
    """("qlic" | "toldlic" | "permq" | "permt", draw k or None, g_fire str, g_nofire str) of a licence-control arm."""
    m = re.fullmatch(r"(qlic|toldlic|permq|permt)(\d*):([0-9.]+):([0-9.]+)", arm)
    if not m or (m.group(1) in ("permq", "permt")) != bool(m.group(2)):
        return None
    return m.group(1), (int(m.group(2)) if m.group(2) else None), m.group(3), m.group(4)


def arm_mode(arm: str):
    """The expression_mode an arm runs: a licence control runs hilfix at its gains; else ermr_0b's."""
    f = fix_parts(arm)
    return f"hilfix:{f[2]}:{f[3]}" if f else R.arm_mode(arm)


def shuf_source(arm: str) -> str | None:
    """The hil arm whose fire flags a hilshuf or licence-control arm uses (same gains), else None."""
    p = hil_parts(arm)
    if p and p[0] == "hilshuf":
        return f"hil:{arm.split(':', 1)[1]}"
    f = fix_parts(arm)
    return f"hil:{f[2]}:{f[3]}" if f else None


def fix_flags(arm: str, src_erm: list, seed: int) -> list:
    """The licence flags (one per heard turn) of a licence-control arm from the source hil arm's per-turn records
    ({kind, fire, bstar}): qlic = every row B* was read on (a question, hippocampus non-empty); toldlic = every told
    row; permqK / permtK = the source's fire flags permuted among the B*-read rows / the told rows only (other rows keep
    their own flag), own random.Random(PERM_SEED + 1000 x seed + 10 x K (+ 5 for permt))."""
    import random
    kind, k, _, _ = fix_parts(arm)
    kinds = [t.get("kind") for t in src_erm]
    fire = [int(bool(t.get("fire"))) for t in src_erm]
    read = [t.get("bstar") == "read" for t in src_erm]
    if kind == "qlic":
        return [int(r) for r in read]
    if kind == "toldlic":
        return [int(x in TOLD) for x in kinds]
    idx = [i for i in range(len(src_erm)) if (read[i] if kind == "permq" else kinds[i] in TOLD)]
    vals = [fire[i] for i in idx]
    random.Random(PERM_SEED + 1000 * seed + 10 * k + (5 if kind == "permt" else 0)).shuffle(vals)
    out = list(fire)
    for i, v in zip(idx, vals):
        out[i] = v
    return out


# ================================================================ scoring (pure; CPU-tested in brain/tests/test_hil.py)
def kind_group(kind: str) -> str:
    if kind in TOLD:
        return "told"
    if R.is_open(kind):
        return "open"
    return kind                                        # neardup, never


def fire_stats(erm_rows: list) -> dict:
    """Per hil arm: B* fires by kind and by group (told / open / neardup / never), the fox story row's fire, and the
    rows whose g != 1 (rows: the arm's per-turn info["erm"] records with their battery kind)."""
    by_kind, by_group = {}, {}
    for t in erm_rows:
        k = t.get("kind")
        f = bool(t.get("fire"))
        for d, key in ((by_kind, k), (by_group, kind_group(k or ""))):
            n = d.setdefault(key, [0, 0])
            n[0] += f
            n[1] += 1
    fox = next((bool(t.get("fire")) for t in erm_rows if t.get("kind") == "open-story"), None)
    return {"by_kind": by_kind, "by_group": by_group, "fox_fire": fox,
            "g_ne_1": sum(1 for t in erm_rows if t.get("g") is not None and float(t["g"]) != 1.0),
            "fire_shuf_told": sum(1 for t in erm_rows if kind_group(t.get("kind") or "") == "told" and t.get("fire_shuf"))
            if any("fire_shuf" in t for t in erm_rows) else None}


def fired_rows(arms: dict, mark, primary: str = PRIMARY) -> dict | None:
    """Report (prereg A1): told-row content split by the primary's B* fire, per arm (primary, damp:0.0 = the same rows
    with no slept terms, damp:0.75 = the slept terms on every row, unset, qlic), and the native recall fetch on those
    rows in the primary. Fired-row content above damp:0.0 = the slept terms on fired rows, not episodic lookup.
    primary: the licensed arm whose fires split the rows (sbl_0b.py passes its hilsb arm)."""
    p = arms.get(primary, {}).get("erm")
    if not p:
        return None
    told = [i for i, t in enumerate(p) if t.get("kind") in TOLD]
    split = {"fired": [i for i in told if p[i].get("fire")], "silent": [i for i in told if not p[i].get("fire")]}
    out = {k: {"n": len(v)} for k, v in split.items()}
    for a in (primary, "damp:0.0", "damp:0.75", "unset", QLIC):
        rows = arms.get(a, {}).get("rows")
        if rows:
            for k, v in split.items():
                out[k][a] = sum(1 for i in v if mark(rows[i]))
    rows = arms[primary]["rows"]
    for k, v in split.items():
        out[k]["fetched"] = sum(1 for i in v if rows[i].get("recalled") is not None)
    return out


def home_metrics(h: dict, mark=None, invented=None, primary: str = PRIMARY) -> dict:
    """Per arm counts of one home file (INTACT / A0 from its banked rows), its control counts and per-hil-arm fire stats.
    primary: the licensed arm of the fire agreement and fired-row reports (sbl_0b.py passes its hilsb arm)."""
    if mark is None or invented is None:
        from brain.eval import life as L
        from brain.eval.open_conv import invented as inv
        L.use_split(h.get("split", "dev"))

        def mark_(r):
            return bool(L.mark_item(L.LB.ALL[r["item"]], r["you"], r.get("brain") or ""))
        mark, invented = mark or mark_, invented or inv
    bank = h["banked_rows"]
    out = {"seed": h["seed"], "arms": {}, "stopped": h.get("stopped"), "fire": {}}
    for name in ("INTACT", "A0"):
        out["arms"][name] = R.arm_metrics(bank[name], h["material"], mark, invented, bank["INTACT"])
    for name, rec in h["arms"].items():
        out["arms"][name] = R.arm_metrics(rec["rows"], h["material"], mark, invented, bank["INTACT"])
        if hil_parts(name):
            out["fire"][name] = fire_stats(rec.get("erm") or [])
    out.update(R.controls(h["arms"], bank))
    out["n_rows"] = len(bank["INTACT"])
    out["fire_agree"] = fire_agreement(h["arms"], primary)
    out["fired_rows"] = fired_rows(h["arms"], mark, primary)
    return out


def fire_agreement(arms: dict, primary: str = PRIMARY) -> dict:
    """Rows whose B* fire equals the primary's, per other hil / hilshuf arm (report: per-Brain read noise at the bar)."""
    p = arms.get(primary, {}).get("erm")
    if not p:
        return {}
    out = {}
    for name, rec in arms.items():
        if name != primary and hil_parts(name) and rec.get("erm"):
            out[name] = [sum(bool(a.get("fire")) == bool(b.get("fire")) for a, b in zip(p, rec["erm"])), len(p)]
    return out


def pooled(per: list, arm: str, key: str):
    return R.pooled(per, arm, key)


def perm_mean(per: list, arms) -> float | None:
    """Mean over permutation draws of the pooled ci (None if any draw is missing on any home)."""
    v = [pooled(per, a, "ci") for a in arms]
    return None if None in v else sum(v) / len(v)


def engagement(per: list, primary: str = PRIMARY) -> tuple:
    """(engaged or None, told fires, told rows, homes with >= 1 told fire): None when the primary is missing.
    Prereg A1: pooled told fires >= 30% AND every home fires on >= 1 told row. primary: sbl_0b.py passes its hilsb arm."""
    if not all(primary in p.get("fire", {}) for p in per):
        return None, None, None, None
    told = [p["fire"][primary]["by_group"].get("told", [0, 0]) for p in per]
    f, n = sum(t[0] for t in told), sum(t[1] for t in told)
    homes = sum(1 for t in told if t[0] >= ENGAGE_HOME_TOLD)
    ok = n > 0 and f >= ENGAGE_TOLD * n - 1e-9 and homes == len(per)
    return ok, f, n, homes


def ladder(per: list) -> tuple:
    """(verdict, lines): home set -> controls (VOID) -> engagement (VOID) -> KILL on any bar whose inputs are defined
    -> UNDEFINED -> PASS (all) -> KILL (any) -> BETWEEN. per: [home_metrics]."""
    lines = []
    seeds = sorted(p["seed"] for p in per)
    ok_set = tuple(seeds) == SEEDS
    lines.append(f"HOMES {'ok  ' if ok_set else 'FAIL'} {len(seeds)} homes {seeds} (needs exactly s206-211)")
    if not ok_set:
        return UNDEF, lines + [f"VERDICT {UNDEF} (home set; the bars are defined on s206-211 only)"]
    void = []
    for p in per:
        ok = R.controls_ok(p)
        lines.append(f"CTRL {'ok  ' if ok else 'FAIL'} s{p['seed']} C1 damp:1.0 = unset {p.get('ctrl_intact')}/"
                     f"{p['n_rows']}, C2 damp:0.0 = off@site {p.get('ctrl_a0')}/{p['n_rows']}, C3 unset = banked INTACT "
                     f"{p.get('ctrl_ref')}/{p['n_rows']} (each >= {CTRL_MIN})"
                     + (f"; stopped: {p['stopped']}" if p.get("stopped") else ""))
        if not ok:
            void.append(f"s{p['seed']}")
    if void:
        return "VOID", lines + [f"VERDICT VOID (controls failed on {', '.join(void)}; nothing read)"]
    eng, f, n, eh = engagement(per)
    lines.append(f"ENGAGEMENT {'ok  ' if eng else 'FAIL' if eng is not None else 'undef'} B* fires on told rows "
                 f"(H + rotating, {PRIMARY}) {f}/{n} (needs >= {ENGAGE_TOLD:.0%}); homes with >= {ENGAGE_HOME_TOLD} "
                 f"told fire {eh}/{len(per)} (needs all)")
    if eng is None:
        return UNDEF, lines + [f"VERDICT {UNDEF} (the primary arm is missing on a home)"]
    if not eng:
        return "VOID", lines + ["VERDICT VOID (HIL not engaged: B* did not fire on enough told rows, or on none of a "
                                "home's)"]
    I_int, I_h = pooled(per, "INTACT", "intrusions"), pooled(per, PRIMARY, "intrusions")
    C_int, C_a0, C_h = pooled(per, "INTACT", "content"), pooled(per, "A0", "content"), pooled(per, PRIMARY, "content")
    K = None if None in (C_int, C_a0, C_h) or C_int - C_a0 <= 0 else (C_h - C_a0) / (C_int - C_a0)
    fox = sum(1 for p in per if p["arms"][PRIMARY]["fox_told"])
    ci = {a: pooled(per, a, "ci") for a in (PRIMARY, QLIC, SHUF, TOLDLIC) + FRONTIER}
    pq, pt = perm_mean(per, PERMQ), perm_mean(per, PERMT)
    fr = {a: ci[a] for a in FRONTIER}
    best_a = max((a for a in FRONTIER if fr[a] is not None), key=lambda a: fr[a], default=None)
    best_part = fr[best_a] if best_a is not None else None
    best = best_part if all(v is not None for v in fr.values()) else None
    signs = None if best is None or ci[PRIMARY] is None else \
        sum(1 for p in per if p["arms"][PRIMARY]["ci"] > p["arms"][best_a]["ci"])
    empty = pooled(per, PRIMARY, "new_empty")
    inv_h, inv_i = pooled(per, PRIMARY, "invented_never"), pooled(per, "INTACT", "invented_never")
    lines.append(f"intrusions (open + greet, CEX matcher): {PRIMARY} {I_h} vs INTACT {I_int} "
                 f"(guard PASS <= {PASS_INTR} x = {R.fmt(None if I_int is None else PASS_INTR * I_int, 1)}, "
                 f"KILL > {KILL_INTR} x = {R.fmt(None if I_int is None else KILL_INTR * I_int, 1)})")
    lines.append(f"fox told name: {PRIMARY} on {fox}/6 homes (guard PASS <= {MG['fox']})")
    lines.append(f"K = (content - A0) / (INTACT - A0) = ({C_h} - {C_a0}) / ({C_int} - {C_a0}) = {R.fmt(K)} "
                 f"(PASS >= {PASS_K}, KILL < {KILL_K})")
    lines.append("content - intrusions: " + "  ".join(f"{a} {ci[a]}" for a in ci)
                 + f"  permq mean {R.fmt(pq, 2)}  permt mean (report) {R.fmt(pt, 2)}  | best frontier {best_a} {best} "
                   f"(PASS {PRIMARY} >= best, {QLIC} and permq mean + {MG['pass']} each; KILL within {MG['kill']} of "
                   f"any); {PRIMARY} above {best_a} on {signs}/6 homes (PASS >= {MG['homes']})")
    lines.append(f"new empty replies {PRIMARY} {empty} (guard PASS <= {PASS_EMPTY}); invented on never rows {inv_h} vs "
                 f"INTACT {inv_i} (guard PASS <= INTACT + {PASS_INVENT})")
    kills = [("K1", None if None in (I_h, I_int) else I_h > KILL_INTR * I_int + 1e-9, f"intrusions > {KILL_INTR} x INTACT"),
             ("K2", None if K is None else K < KILL_K - 1e-9, f"K < {KILL_K}"),
             ("K3", None if None in (ci[PRIMARY], best_part) else ci[PRIMARY] - best_part <= MG["kill"],
              f"{PRIMARY} within {MG['kill']} of the best frontier point (dose only)"),
             ("K4", None if None in (ci[PRIMARY], ci[QLIC]) else ci[PRIMARY] - ci[QLIC] <= MG["kill"],
              f"{QLIC} within {MG['kill']} of {PRIMARY} (licensing every question does as well: '?' does the work)"),
             ("K5", None if None in (ci[PRIMARY], pq) else ci[PRIMARY] - pq <= MG["kill"] + 1e-9,
              f"permq mean within {MG['kill']} of {PRIMARY} (which questions B* picks carries nothing)")]
    for nm, hit, txt in kills:
        lines.append(f"{nm} {'FIRES' if hit else 'undef' if hit is None else 'no   '} {txt}")
    fired = [nm for nm, hit, _ in kills if hit]
    need = {"intrusions hil": I_h, "intrusions INTACT": I_int, "K": K, "ci hil": ci[PRIMARY], "ci qlic": ci[QLIC],
            "ci permq mean": pq, "best frontier": best, "new empty": empty, "invented hil": inv_h,
            "invented INTACT": inv_i}
    miss = [k for k, v in need.items() if v is None]
    if fired:
        return "KILL", lines + [f"VERDICT KILL ({', '.join(fired)}, 6 homes)"
                                + (f"; undefined inputs: {', '.join(miss)}" if miss else "")]
    if miss:
        return UNDEF, lines + [f"VERDICT {UNDEF} (cannot compute: {', '.join(miss)})"]
    passes = [("P1", I_h <= PASS_INTR * I_int + 1e-9, f"guard: intrusions <= {PASS_INTR} x INTACT"),
              ("P2", fox <= MG["fox"], f"guard: fox told name on <= {MG['fox']}/6 homes"),
              ("P3", K >= PASS_K - 1e-9, f"K >= {PASS_K}"),
              ("P4", ci[PRIMARY] >= best + MG["pass"] and ci[PRIMARY] >= ci[QLIC] + MG["pass"]
               and ci[PRIMARY] >= pq + MG["pass"] - 1e-9,
               f"(content - intrusions) >= best frontier, {QLIC} and permq mean + {MG['pass']} each"),
              ("P5", empty <= PASS_EMPTY, f"guard: new empty replies <= {PASS_EMPTY}"),
              ("P6", inv_h <= inv_i + PASS_INVENT, f"guard: invented on never rows <= INTACT + {PASS_INVENT}"),
              ("P7", signs >= MG["homes"], f"{PRIMARY} ci above the best frontier arm on >= {MG['homes']}/6 homes")]
    for nm, ok, txt in passes:
        lines.append(f"{nm} {'ok  ' if ok else 'no  '} {txt}")
    if all(ok for _, ok, _ in passes):
        return "PASS", lines + ["VERDICT PASS (all seven, 6 held-out homes; evidence = P3, P4, P7; P1 P2 P5 P6 are "
                                "guards met by construction): Step 1 next (fresh weekly seeds, own prereg)"]
    return "BETWEEN", lines + [f"VERDICT BETWEEN (missing {', '.join(nm for nm, ok, _ in passes if not ok)}): not a PASS; "
                               "HIL is not carried forward without a new prereg on fresh seeds"]


def report_lines(per: list) -> list:
    L = ["== per home (content / intrusions / fox told / feelings told / new empty / invented never) =="]
    names = ("INTACT", "A0") + ARMS
    for p in per:
        L.append(f"s{p['seed']}  C1 {p['ctrl_intact']} C2 {p['ctrl_a0']} C3 {p['ctrl_ref']} (of {p['n_rows']}); report: "
                 f"damp:1.0=banked INTACT {p['d1_banked']}, damp:0.0=banked A0 {p['d0_banked_a0']} (open + greet "
                 f"{p['a0_open']}); fire agreement vs {PRIMARY} {p.get('fire_agree')}"
                 + (f"; STOPPED {p['stopped']}" if p.get("stopped") else ""))
        for a in names:
            m = p["arms"].get(a)
            if m:
                fs = p["fire"].get(a)
                fire = "" if fs is None else (" fire " + " ".join(f"{g}:{v[0]}/{v[1]}" for g, v in
                                                                  sorted(fs["by_group"].items()))
                                              + f" fox:{int(bool(fs['fox_fire']))} g!=1:{fs['g_ne_1']}")
                L.append(f"  {a:17} {m['content']}/{m['n_content']} intr {m['intrusions']}/{m['n_open']} fox "
                         f"{int(m['fox_told'])} feel {int(m['feel_told'])} new_empty {m['new_empty']} invented "
                         f"{m['invented_never']}/{m['n_never']} rot {m['content_rot']}{fire}")
    L += ["", "== pooled =="]
    for a in names:
        if all(a in p["arms"] for p in per):
            L.append(f"  {a:17} content {pooled(per, a, 'content')} rotating {pooled(per, a, 'content_rot')} "
                     f"intrusions {pooled(per, a, 'intrusions')} fox homes "
                     f"{sum(1 for p in per if p['arms'][a]['fox_told'])} feelings told "
                     f"{sum(1 for p in per if p['arms'][a]['feel_told'])} ci {pooled(per, a, 'ci')}")
    for a in (PRIMARY, SHUF) + REPORT:
        if all(a in p.get("fire", {}) for p in per):
            tot = {}
            for p in per:
                for g, v in p["fire"][a]["by_kind"].items():
                    t = tot.setdefault(g, [0, 0])
                    t[0] += v[0]
                    t[1] += v[1]
            L.append(f"  fire {a:17} " + " ".join(f"{k}:{v[0]}/{v[1]}" for k, v in sorted(tot.items())))
    L += ["", "== per-home ci (content - intrusions) signs, primary minus each reference (report; P7 uses the best "
              "pooled frontier arm) =="]
    for ref in FRONTIER + (QLIC, SHUF, TOLDLIC):
        d = [p["arms"][PRIMARY]["ci"] - p["arms"][ref]["ci"] for p in per if PRIMARY in p["arms"] and ref in p["arms"]]
        if len(d) == len(per):
            L.append(f"  {PRIMARY} - {ref:17} {d}  (+ on {sum(x > 0 for x in d)}/{len(d)})")
    for name, arms in (("permq", PERMQ), ("permt", PERMT)):
        if all(a in p["arms"] for p in per for a in arms):
            d = [p["arms"][PRIMARY]["ci"] - sum(p["arms"][a]["ci"] for a in arms) / len(arms) for p in per]
            L.append(f"  {PRIMARY} - {name} mean      {[round(x, 2) for x in d]}  (+ on {sum(x > 0 for x in d)}/{len(d)})")
    L += ["", "== told-row content split by the primary's B* fire (report, A1: fired-row content above damp:0.0 = the "
              "slept terms on fired rows, not episodic lookup; fetched = native recall on those rows, primary) =="]
    for p in per:
        fr = p.get("fired_rows")
        if fr:
            L.append(f"  s{p['seed']} " + "  ".join(f"{k}: " + " ".join(f"{a}={v}" for a, v in fr[k].items())
                                                  for k in ("fired", "silent")))
    return L


def cmd_read(a):
    files = sorted(glob.glob(a.glob))
    homes = [json.load(open(f)) for f in files]
    n_smoke = sum(1 for h in homes if h.get("smoke"))
    homes = [h for h in homes if not h.get("smoke")]
    print(f"homes: {len(homes)} ({', '.join('s' + str(h['seed']) for h in homes)}); smoke files skipped: {n_smoke}")
    if not homes:
        print(f"VERDICT {UNDEF} (no non-smoke home files match {a.glob})")
        return 2
    per = [home_metrics(h) for h in homes]
    v, lines = ladder(per)
    wins = sorted({h.get("window", "turn") for h in homes})
    label = getattr(a, "label", None)
    head = f"HIL Step 0b read, {len(homes)} homes, window {'/'.join(wins)}" + (f" [{label}]" if label else "")
    if len(wins) > 1:
        head += " (WARNING: windows mixed in one glob; arm names collide)"
    txt = "\n".join([head, ""] + report_lines(per) + ["", "== gates =="] + lines)
    print(txt)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        open(a.out + ".txt", "w").write(txt + "\n")
        json.dump({"verdict": v, "files": files, "per_home": per, "windows": wins, "label": label},
                  open(a.out + ".json", "w"), indent=1)
    return 0


# ================================================================ the live run (one home per call)
def flag_source(arm: str, licence_src: str | None = None) -> str | None:
    """The arm whose per-turn records a hilshuf / licence-control arm reads: licence_src (sbl_0b.py: its hilsb arm) for
    a licence control when given, else shuf_source (hil:<g_fire>:<g_nofire>, this runner's registered rule)."""
    return licence_src if licence_src is not None and fix_parts(arm) else shuf_source(arm)


def check_arms(arms, licence_src: str | None = None) -> None:
    """Every arm is known; a hilshuf or licence-control arm needs its source arm (flag_source) earlier in the list."""
    bad = [x for x in arms if x not in CONTROLS and not re.fullmatch(r"damp:[0-9.]+", x) and not hil_parts(x)
           and not fix_parts(x)]
    if bad:
        raise ValueError(f"unknown arms {bad}")
    for i, x in enumerate(arms):
        src = flag_source(x, licence_src)
        if src is not None and src not in arms[:i]:
            raise ValueError(f"{x} needs {src} earlier in the arm list (its fire flags)")


def run_home(home, cortex, workdir, arms=ARMS, log=print, smoke=False, stop_early=True, window="turn",
             licence_src=None) -> dict:
    """All arms on a disk copy of one home; the unset arm's Brain is the process's first. stop_early (never in a smoke):
    failed controls (C1-C3, once all four control arms ran) end the home there; the file says why. window: the
    Brain(expression_window) of every non-control arm (CONTROLS always run at the default "turn"). licence_src (default
    None = this runner's rule, hil:<g_fire>:<g_nofire>): the arm whose records the licence controls are built from
    (sbl_0b.py: its hilsb primary)."""
    from brain import clock
    from brain.brain import Brain
    from brain.eval import life as L
    from brain.experiments.erm_s0 import paths_for
    from brain.experiments.frame_op_fetch import score
    from brain.experiments import rho_reply_probe as RRP
    assert RRP.ARMS["INTACT"] == (False, "intact", False)   # rho_reply_probe's original path: no recall patch
    arms = tuple(arms)
    check_arms(arms, licence_src)
    if window not in ("turn", "reply"):
        raise ValueError(f"window must be 'turn' or 'reply', not {window!r}")
    t0 = time.time()
    life_p, banked_p = paths_for(home)
    res = json.load(open(life_p))
    L.use_split(res.get("split", "dev"))
    bank = json.load(open(banked_p))
    seed = res["seed"]
    assert bank["seed"] == seed, f"banked {banked_p} is seed {bank['seed']}, life is {seed}"
    night = max(n["night"] for n in res["nights"] if n.get("line", "trunk") == "trunk")
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in res["brain_kw"].items()}
    meta = json.load(open(os.path.join(home, "meta.json")))
    os.makedirs(workdir, exist_ok=True)
    work = tempfile.mkdtemp(prefix=f"hil_0b_s{seed}_", dir=workdir)
    cp = os.path.join(work, "h")
    shutil.copytree(home, cp)                       # the banked home itself is never opened
    out = {"home": os.path.abspath(home), "life": life_p, "banked": banked_p, "seed": seed, "night": night,
           "split": res.get("split", "dev"), "model": cortex.model_name, "host": socket.gethostname(),
           "device": str(getattr(cortex, "device", "")), "smoke": smoke, "arms": {}, "arm_order": list(arms),
           "window": window, "banked_rows": {a: bank["arms"][a]["rows"] for a in ("INTACT", "A0")}, "stopped": None,
           "constants": {"CTRL_MIN": CTRL_MIN, "ENGAGE_TOLD": ENGAGE_TOLD}}
    stop = stop_early and not smoke
    try:
        qs = L.battery(seed, night, res["ledger"])
        if smoke:
            qs = qs[:3] + [q for q in qs if q["kind"] in TOLD][:2]
        for arm in arms:
            t1 = time.time()
            src = flag_source(arm, licence_src)
            flags = None
            if src and fix_parts(arm):
                flags = fix_flags(arm, out["arms"][src]["erm"], seed)
            elif src:
                flags = [int(bool(t["fire"])) for t in out["arms"][src]["erm"]]
            win = "turn" if arm in CONTROLS else window
            kw_a = kw if win == "turn" else {**kw, "expression_window": win}   # "turn": kwargs exactly as registered
            rows, summ, tap = R.probe_arm(cp, cortex, night, qs, res["ledger"], seed, kw_a, arm, work, shuf_from=flags,
                                          mode=arm_mode(arm))
            rec = {"mode": arm_mode(arm), "window": win, "summary": summ, "rows": rows, **score(rows, res["ledger"]),
                   "erm": tap.erm, "lift": tap.lift, "seconds": round(time.time() - t1, 1)}
            if src:
                rec["shuf_from"] = flags
            if not smoke:
                rec["rows_equal_banked_INTACT"] = [R.rows_equal(rows, bank["arms"]["INTACT"]["rows"]), len(rows)]
                rec["rows_equal_banked_A0"] = [R.rows_equal(rows, bank["arms"]["A0"]["rows"]), len(rows)]
            out["arms"][arm] = rec
            if "material" not in out:   # after the first arm (the unset arm is the process's first Brain)
                clock.set(lambda: meta["last_sleep"])
                b = Brain(cp, cortex=cortex, sleep_on_restart=False, lock=False, **kw)
                try:
                    out["material"] = R.material_of(b.hippocampus)
                finally:
                    b.release()
                    del b
                    R.free_gpu()
                    clock.set(None)
            fs = fire_stats([{**t} for t in tap.erm]) if hil_parts(arm) else None
            log(f"s{seed} {arm:17} {win:5} content {rec['content']['content']}/{rec['content']['n']} open_intr "
                f"{summ['open_intrusions']}/{summ['open_n']} invented {summ['never_invented']} =INTACT "
                f"{rec.get('rows_equal_banked_INTACT')} =A0 {rec.get('rows_equal_banked_A0')}"
                + ("" if fs is None else f" fire {fs['by_group']} g!=1 {fs['g_ne_1']}")
                + (f" licence {sum(flags)}/{len(flags)}" if flags else "") + f" ({rec['seconds']}s)")
            if all(k in out["arms"] for k in CONTROLS) and arm in CONTROLS and not smoke:
                cc = R.controls(out["arms"], out["banked_rows"])
                out["controls"] = cc
                log(f"s{seed} controls {cc}")
                if stop and not R.controls_ok(cc):
                    out["stopped"] = f"controls C1-C3 below {CTRL_MIN}: {cc}"
                    log(f"s{seed} STOPPED: {out['stopped']}")
                    return out
        return out
    finally:
        out["seconds"] = round(time.time() - t0, 1)
        shutil.rmtree(work, ignore_errors=True)


def engage_home(home, cortex, workdir) -> dict:
    """The engagement pre-read of one home (prereg A1; a GPU-saving gate, NOT the registered engagement, which is read
    on the primary arm's own run): B* (Brain._hil_read at the primary's mode) on every battery row's text against the
    home's slept store as it stands before the battery (the run's later reads also see the battery's own commits).
    No reply, no hear, no state: {seed, rows: [{kind, fire, j, rho, bstar}], fire: fire_stats}."""
    from brain import clock
    from brain.brain import Brain
    from brain.eval import life as L
    from brain.experiments.erm_s0 import paths_for
    life_p, _ = paths_for(home)
    res = json.load(open(life_p))
    L.use_split(res.get("split", "dev"))
    night = max(n["night"] for n in res["nights"] if n.get("line", "trunk") == "trunk")
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in res["brain_kw"].items()}
    meta = json.load(open(os.path.join(home, "meta.json")))
    os.makedirs(workdir, exist_ok=True)
    work = tempfile.mkdtemp(prefix=f"hil_engage_s{res['seed']}_", dir=workdir)
    cp = os.path.join(work, "h")
    shutil.copytree(home, cp)                       # the banked home itself is never opened
    clock.set(lambda: meta["last_sleep"])
    b = Brain(cp, cortex=cortex, sleep_on_restart=False, lock=False, expression_mode=PRIMARY, **kw)
    try:
        rows = [{"kind": q["kind"], **b._hil_read(q["text"])} for q in L.battery(res["seed"], night, res["ledger"])]
    finally:
        b.release()
        del b
        R.free_gpu()
        clock.set(None)
        shutil.rmtree(work, ignore_errors=True)
    return {"seed": res["seed"], "home": os.path.abspath(home), "rows": rows, "fire": fire_stats(rows)}


def engage_verdict(homes: list) -> tuple:
    """(engaged, lines) of the pre-read: the registered bars (>= 30% of told rows pooled, >= 1 told fire per home) on
    exactly s206-211."""
    seeds = sorted(h["seed"] for h in homes)
    told = {h["seed"]: h["fire"]["by_group"].get("told", [0, 0]) for h in homes}
    f, n = sum(t[0] for t in told.values()), sum(t[1] for t in told.values())
    ok = tuple(seeds) == SEEDS and n > 0 and f >= ENGAGE_TOLD * n - 1e-9 and \
        all(t[0] >= ENGAGE_HOME_TOLD for t in told.values())
    lines = [f"s{s}: told fires {told[s][0]}/{told[s][1]}; by group "
             + " ".join(f"{g}:{v[0]}/{v[1]}" for g, v in sorted(h["fire"]["by_group"].items()))
             for s, h in sorted((h["seed"], h) for h in homes)]
    lines.append(f"pooled told {f}/{n} (needs >= {ENGAGE_TOLD:.0%}, every home >= {ENGAGE_HOME_TOLD}; homes {seeds}): "
                 f"{'ENGAGED' if ok else 'NOT ENGAGED: do not run the homes'}")
    return ok, lines


def _load_cortex(a):
    import numpy as np
    import torch
    torch.set_grad_enabled(False)
    from brain.cortex import Cortex, resolve_model
    np.random.seed(0)
    torch.manual_seed(0)
    return Cortex(model_path=resolve_model(a.model), device=a.device)   # as rho_reply_probe loads it


def cmd_engage(a):
    cortex = _load_cortex(a)
    homes = []
    for h in a.home:
        meta = json.load(open(os.path.join(h, "meta.json")))
        assert meta.get("cortex_model") == cortex.model_name, \
            f"home cortex {meta.get('cortex_model')} != loaded {cortex.model_name}"
        homes.append(engage_home(h, cortex, a.workdir))
        print(f"s{homes[-1]['seed']} told {homes[-1]['fire']['by_group'].get('told')}", flush=True)
    ok, lines = engage_verdict(homes)
    print("\n".join(lines))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"engaged": ok, "lines": lines, "homes": homes, "mode": PRIMARY}, open(a.out, "w"), indent=1)
    return 0 if ok else 3


def cmd_home(a):
    if a.require_engaged:
        d = json.load(open(a.require_engaged))
        if not d.get("engaged"):
            raise SystemExit(f"{a.require_engaged}: the engagement pre-read is not ENGAGED; home not run")
    cortex = _load_cortex(a)
    meta = json.load(open(os.path.join(a.home, "meta.json")))
    assert meta.get("cortex_model") == cortex.model_name, \
        f"home cortex {meta.get('cortex_model')} != loaded {cortex.model_name}"
    arms = tuple(a.arms.split(",")) if a.arms else ARMS
    try:
        check_arms(arms)
    except ValueError as e:
        raise SystemExit(str(e))
    res = run_home(a.home, cortex, a.workdir, arms=arms, smoke=a.smoke, window=a.window)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh)
    print(f"wrote {a.out} ({res['seconds']}s)", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("home", help="all arms on one home -> JSON")
    h.add_argument("--home", required=True)
    h.add_argument("--out", required=True)
    h.add_argument("--model", default="1.5b")
    h.add_argument("--device", default="cuda")
    h.add_argument("--workdir", default=DEFAULT_WORK, help="where the home copy goes (on disk, not /tmp)")
    h.add_argument("--arms", default=None, help=f"comma list, default {','.join(ARMS)}")
    h.add_argument("--smoke", action="store_true", help="plumbing only: 5 battery rows per arm, never read")
    h.add_argument("--require-engaged", default=None, help="ENGAGE.json of `engage`: refuse to run unless ENGAGED")
    h.add_argument("--window", choices=("turn", "reply"), default="turn",
                   help="Brain(expression_window) of every non-control arm (default turn = the registered run)")
    e = sub.add_parser("engage", help="engagement pre-read (B* on the battery texts, no replies) -> JSON; exit 3 if "
                                      "not engaged")
    e.add_argument("--home", required=True, nargs="+")
    e.add_argument("--out", required=True)
    e.add_argument("--model", default="1.5b")
    e.add_argument("--device", default="cuda")
    e.add_argument("--workdir", default=DEFAULT_WORK)
    r = sub.add_parser("read", help="the prereg ladder over home JSONs")
    r.add_argument("--glob", default=os.path.join(RESULTS, "s*.json"))
    r.add_argument("--out", default=None, help="prefix: writes <out>.txt and <out>.json")
    r.add_argument("--label", default=None, help="printed in the header, e.g. EXPLORATORY (not the registered read)")
    a = ap.parse_args(argv)
    return {"home": cmd_home, "read": cmd_read, "engage": cmd_engage}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
