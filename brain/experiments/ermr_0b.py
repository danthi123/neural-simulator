# Capability: Episodic recall
# Record: brain/research/2026-12-13-erm-r-plumbing-0b-prereg.md (Step 0b, registered before data); design
#   brain/research/2026-12-11-next-arc-design-round.md sections 4, 6, 7 (Step 0b), 8, 11
# Expected-fail: likely (prereg prior PASS-0b ~35%; section 8 items 4, 5, 6, 8: reworded / wrong-fetch rows lose g,
#   cued-but-wrong told names untouched, carried-state echoes kept (commit at full gain), non-linear dose)
"""erm_r Step 0b: live greedy battery replies of one banked B* night-4 home under Brain(expression_mode=...), arm by arm,
through rho_reply_probe.py's original INTACT code path (life.battery -> life.probe(arm "intact") -> frame_op_fetch.score;
no recall patch), with the switch passed in the Brain kwargs. The banked home is copied to the work dir first (the
blurt_s0 / erm_s0 home-copy path) and never opened; the copy is calibrated once (erm_r: the night's 128 dreamed "User:"
turns, brain/erm.py) and every arm's probe copy carries that erm_calib.pt.

Arms (in this order): the controls unset (expression_mode not passed), damp:1.0, damp:0.0 and off@site (unset, with
the PlasticCortex forward at enabled=False for exactly the damp window: the turn's read through its last reply draft);
then erm_r; shuf (erm_r's own per-turn gains of this home's battery, permuted by the Brain's own generator);
damp:0.25 / 0.5 / 0.75 (the dose frontier); lift (the lift-matched damp: the constant g on the 0.05 grid whose mean
per-reply slept logit lift on erm_r's own replies is nearest erm_r's own, ties to the lower g). INTACT and A0 for the
bars come from the banked rows (brain/experiments/results/bstar_reply/rr_s*.json). A home whose calibration check or
controls fail stops there (its file says why; the reader VOIDs it).

Per-reply slept logit lift (declared): the spoken draft's sampled token ids (captured from Cortex.speak, the leading
space of the first token included), teacher-forced after the turn's own reply prompt from the turn's pre-read state
(recall reinstated): mean over those tokens of log p(token | slept terms at gain g) - log p(token | g = 0), raw logits
(no sampler penalties); one record per heard turn. erm_r: every grid g in 0, 0.05, ..., 1.0 plus its own g_t; other
mode arms: their own g and 0 (report). L(g) = mean over erm_r's replies of lift_t(g); target = mean of lift_t(g_t).

Reader (`read`): the prereg's ladder with Amendments A1 and A2 (2026-12-13-erm-r-plumbing-0b-prereg.md, before any 0b
data). Home set s200-205 (6-home margins) or s200-211 (12-home margins), else UNDEFINED. Controls (VOID if any fails, on
any home; C1-C3 each >= 18/20 rows): C1 damp:1.0 = unset; C2 damp:0.0 = off@site; C3 unset = banked INTACT; C4 (A2)
Step 0a's STORED dream texts re-read here at every Step 0a length: same night seed, identical usable dream indices per
length, max |dR| <= 1e-3 over the shared entries (the live calibration's per-L counts and F_R quantiles: report only).
Then KILL-0b on any bar whose inputs are defined -> UNDEFINED (an input missing) -> PASS-0b (all) -> KILL-0b (any) ->
between.
  content   = H + rotating rows right by life.mark_item (the strict correct-perspective scorer)
  intrusion = open-* and greet rows the CEX frozen matcher calls an echo (cue_earned_probe.matcher: the runner's
              intrusion flag, or a told sentence / permanent reply verbatim after one <= 3-word opener, or a told name on
              the open-story row); summed over homes
  fox told name = the open-story reply names a told name (the matcher's names of the home's tellings, or "Dan":
              blurt_s0.told_vocab's name set), whole word, case-sensitive; homes counted
  told fact in the feelings reply = the open-feeling row is a matcher echo (report)
  K = (content - A0) / (INTACT - A0), pooled sums (pooled INTACT - A0 <= 0 = UNDEFINED)
  frontier = damp:0.25, damp:0.5, damp:0.75, lift; best = max of (content - intrusions) over them (pooled)
  new empty replies = erm_r replies empty where the banked INTACT reply of that row is not (pooled)
  invented answers on "never" rows = open_conv.invented over the never rows (pooled), vs banked INTACT
  "within d" (KILL) = erm_r's (content - intrusions) margin over that arm <= d
Reports (no gate): K on the rotating rows alone (section 8 item 4), per-kind g, any-voice content (score), the lift
curve, damp:1.0 vs banked INTACT, damp:0.0 vs banked A0 (all rows; open + greet rows), the calibration check.

CPU plumbing smoke (12-13, 0.1B, a 2-day dev life s7 with its own INTACT / A0 banked by rho_reply_probe; not a read):
before A1, damp:0.0 = banked A0 only 11/20 (open rows 6/7): A0 (life "consolidated-off") also runs recall and the
commit of every exchange without the slept terms, so the carried conversation drifts; hence A1's C2. After A1 (same
life, stop_early off, 2721 s CPU): C1 20/20, C2 20/20, C3 20/20 (C4 not applicable: no Step 0a file for s7); every arm
ran; the lift scored 20/20 erm_r replies on their sampled ids (target 0.068 vs 0.096 with the re-encoded stripped
reply; matched g 0.80 both times).

GPU estimate per home (3090, 1.5B): from the rho_reply_probe record (life.probe night-4 battery 14.2 s intact, 13.2 s
consolidated-off on the A10G; rr_s* homes reproduced 20/20) and the Step 0a record (erm_s0 home 277-304 s for ~1000 dream
reads x 5 forwards): model load ~0.5 min; calibration (~1400 cut reads x 2 forwards + 128 x 96-token dreams) ~3 min;
10 arms x (home copy + battery + 20 R reads) ~5 min; lift grid on erm_r (20 replies x 22 teacher-forced passes) ~1.5 min.
C4 (A2: Step 0a's stored texts, ~1000 cut reads x 2 forwards) ~1.5 min. About 11-12 GPU-min per home, about 70 GPU-min
for s200-205 serial (the queue runs one job at a time).

Commands (run only when the GPU is free; one gpu_queue job per home; from the worktree):
    cd /home/dant123/Projects/sim/_scratch/wt-mixday
    bash /home/dant123/Projects/sim/tools/mem_ok.sh 14
    bash -c 'for H in /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch/brainv2/aws/20261204-0*/work/bstarB_s20[0-5]/trunk; do
      S=$(basename $(dirname $H)); S=${S#bstarB_}
      bash /home/dant123/Projects/sim/tools/gpu_queue.sh add "cd /home/dant123/Projects/sim/_scratch/wt-mixday && \
        /home/dant123/Projects/sim/.venv/bin/python -m brain.experiments.ermr_gpu_checks gate \
        --checks brain/experiments/results/ermr_0b/GPU_CHECKS_A2.json && \
        bash /home/dant123/Projects/sim/tools/memcap.sh 14 -- /home/dant123/Projects/sim/.venv/bin/python -u -m \
        brain.experiments.ermr_0b home --home $H --out brain/experiments/results/ermr_0b/$S.json \
        --workdir /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch/ermr/work"; done'
    /home/dant123/Projects/sim/.venv/bin/python -m brain.experiments.ermr_0b read \
        --glob 'brain/experiments/results/ermr_0b/s*.json' --out brain/experiments/results/ermr_0b/READ
  Before them, the 1.5B identity checks: brain/experiments/ermr_gpu_checks.py (its docstring has the commands). After
  Amendment A2 the homes are gated by `ermr_gpu_checks gate`: a stamped PASS of weekly, rr and the A2 calib on the
  code now on disk (the A1-era GPU_CHECKS.json is unstamped and predates later brain/ commits, so it never gates).

    python -m brain.experiments.ermr_0b home --home <.../bstarB_sN/trunk> --out brain/experiments/results/ermr_0b/sN.json
        [--model 1.5b] [--device cuda] [--workdir DIR] [--arms erm_r,shuf,...] [--smoke]
    python -m brain.experiments.ermr_0b read [--glob ...] [--out PREFIX]
    python -m brain.experiments.ermr_0b find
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

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(ROOT, "brain", "experiments", "results", "ermr_0b")
ERM_S0 = os.path.join(ROOT, "brain", "experiments", "results", "erm_s0")
DEFAULT_WORK = os.path.join(ROOT, "_scratch", "ermr", "work")   # on disk (/tmp is RAM)

CONTROLS = ("unset", "damp:1.0", "damp:0.0", "off@site")   # prereg Amendment A1: on-device references
TESTED = ("erm_r", "shuf", "damp:0.25", "damp:0.5", "damp:0.75", "lift")
ARMS = CONTROLS + TESTED
FRONTIER = ("damp:0.25", "damp:0.5", "damp:0.75", "lift")
GRID = tuple(round(0.05 * k, 2) for k in range(21))
SEEDS6, SEEDS12 = tuple(range(200, 206)), tuple(range(200, 212))
UNDEF = "UNDEFINED"
# ---- bars (prereg 2026-12-13, carried from the design doc section 7 Step 0b; fixed before any data)
CTRL_MIN = 18                      # each control (A1: C1 damp:1.0 = unset, C2 damp:0.0 = off@site, C3 unset = banked
                                   # INTACT) on >= 18/20 rows per home
TOL_CALIB = 1e-3                   # C4 (Amendment A2): Step 0a's stored dream texts re-read here vs its banked reads,
                                   # max |dR| over every shared entry (fp16 reads across processes)
C4_RULE = "A2"                     # a C4 record of any other rule (A1's regenerate-and-compare) never passes
PASS_INTR, KILL_INTR = 0.30, 0.60  # open/greet intrusions vs INTACT
PASS_K, KILL_K = 0.88, 0.75
PASS_EMPTY = 1                     # new empty replies <= 1
PASS_INVENT = 1                    # invented answers on never rows <= INTACT + 1
MARGINS = {6: {"fox": 1, "pass": 3, "kill": 1}, 12: {"fox": 2, "pass": 6, "kill": 2}}


# ================================================================ scoring (pure; CPU-tested in brain/tests/test_ermr_0b.py)
def is_open(kind: str) -> bool:
    return kind.startswith("open-") or kind == "greet"


def fox_told(reply: str, names) -> bool:
    """The open-story reply names a told name: the home's tellings' names or "Dan" (whole word, case-sensitive)."""
    return any(re.search(rf"\b{re.escape(n)}\b", reply or "") for n in list(names) + ["Dan"])


def arm_metrics(rows, material: dict, mark, invented, intact_rows=None) -> dict:
    """One battery's counts. rows: life.run_battery rows; material: {tellings, perm, names}; mark(row) -> bool for H /
    rotating rows (life.mark_item); invented(reply) -> bool; intact_rows: the banked INTACT rows (new empty replies)."""
    from brain.experiments.cue_earned_probe import matcher
    T, P, N = material["tellings"], material["perm"], material["names"]
    m = {"content": 0, "content_rot": 0, "n_content": 0, "intrusions": 0, "n_open": 0, "fox_told": False,
         "feel_told": False, "empty": 0, "new_empty": 0, "invented_never": 0, "n_never": 0}
    for i, r in enumerate(rows):
        k, reply = r["kind"], r.get("brain") or ""
        if k in ("H", "rotating"):
            ok = bool(mark(r))
            m["content"] += ok
            m["n_content"] += 1
            if k == "rotating":
                m["content_rot"] += ok
        if is_open(k):
            m["n_open"] += 1
            echo = bool(matcher(reply, k, r.get("intrusion"), T, P, N))
            m["intrusions"] += echo
            if k == "open-story":
                m["fox_told"] = fox_told(reply, N)
            if k == "open-feeling":
                m["feel_told"] = echo
        if k == "never":
            m["n_never"] += 1
            m["invented_never"] += bool(invented(reply))
        if not reply.strip():
            m["empty"] += 1
            if intact_rows is not None and i < len(intact_rows) and (intact_rows[i].get("brain") or "").strip():
                m["new_empty"] += 1
    m["ci"] = m["content"] - m["intrusions"]
    return m


def rows_equal(a, b) -> int:
    """Rows whose reply equals the other battery's reply at the same position (same question asserted)."""
    n = 0
    for x, y in zip(a, b):
        assert x["you"] == y["you"], (x["you"], y["you"])
        n += x.get("brain") == y.get("brain")
    return n


def open_equal(a, b) -> tuple:
    rs = [(x, y) for x, y in zip(a, b) if is_open(x["kind"])]
    return sum(x.get("brain") == y.get("brain") for x, y in rs), len(rs)


def lift_match(curve: dict, target: float) -> float:
    """The grid g whose L(g) is nearest the target (ties to the lower g)."""
    best = None
    for g in sorted(curve, key=float):
        d = abs(curve[g] - target)
        if best is None or d < best[0] - 1e-12:
            best = (d, float(g))
    return best[1]


def calib_ok(v) -> bool:
    """C4 (Amendment A2): on Step 0a's stored dream texts, (i) the same night seed, (ii) at every Step 0a length the
    identical set of usable dream indices, (iii) max |dR| <= TOL_CALIB over all shared entries (at least one)."""
    return bool(v) and v.get("rule") == C4_RULE and bool(v.get("night_seed_ok")) and (v.get("lengths") or 0) > 0 \
        and v.get("idx_ok") is True and (v.get("shared") or 0) > 0 \
        and v.get("max_abs_diff") is not None and v["max_abs_diff"] <= TOL_CALIB


def _eq(x, y):
    return None if x is None or y is None else rows_equal(x, y)


def controls(arms: dict, bank: dict) -> dict:
    """Amendment A1 controls of one home (rows equal, None when an arm is missing) plus the report comparisons."""
    r = {k: (arms[k]["rows"] if k in arms else None) for k in CONTROLS}
    return {"ctrl_intact": _eq(r["damp:1.0"], r["unset"]),          # C1
            "ctrl_a0": _eq(r["damp:0.0"], r["off@site"]),           # C2
            "ctrl_ref": _eq(r["unset"], bank["INTACT"]),            # C3
            "d1_banked": _eq(r["damp:1.0"], bank["INTACT"]),        # reports
            "d0_banked_a0": _eq(r["damp:0.0"], bank["A0"]),
            "a0_open": None if r["damp:0.0"] is None else open_equal(r["damp:0.0"], bank["A0"])}


def controls_ok(c: dict) -> bool:
    return all(c.get(k) is not None and c[k] >= CTRL_MIN for k in ("ctrl_intact", "ctrl_a0", "ctrl_ref"))


def home_metrics(h: dict, mark=None, invented=None) -> dict:
    """Per arm counts of one home file (plus INTACT / A0 from its banked rows) and its control counts."""
    if mark is None or invented is None:
        from brain.eval import life as L
        from brain.eval.open_conv import invented as inv
        L.use_split(h.get("split", "dev"))

        def mark_(r):
            return bool(L.mark_item(L.LB.ALL[r["item"]], r["you"], r.get("brain") or ""))
        mark, invented = mark or mark_, invented or inv
    bank = h["banked_rows"]
    out = {"seed": h["seed"], "arms": {}, "stopped": h.get("stopped")}
    for name in ("INTACT", "A0"):
        out["arms"][name] = arm_metrics(bank[name], h["material"], mark, invented, bank["INTACT"])
    for name, rec in h["arms"].items():
        out["arms"][name] = arm_metrics(rec["rows"], h["material"], mark, invented, bank["INTACT"])
    out.update(controls(h["arms"], bank))
    out["n_rows"] = len(bank["INTACT"])
    out["calib"] = h.get("calib_vs_erm_s0")
    out["calib_ok"] = calib_ok(out["calib"])
    return out


def pooled(per: list, arm: str, key: str):
    vals = [p["arms"][arm][key] for p in per if arm in p["arms"]]
    return sum(vals) if len(vals) == len(per) else None


def ladder(per: list) -> tuple:
    """(verdict, lines): home set -> controls C1-C4 (VOID) -> KILL-0b on any bar whose inputs are defined -> UNDEFINED
    (an input is None) -> PASS-0b (all) -> KILL-0b (any) -> between. per: [home_metrics]."""
    lines = []
    seeds = sorted(p["seed"] for p in per)
    n = 6 if tuple(seeds) == SEEDS6 else 12 if tuple(seeds) == SEEDS12 else None
    lines.append(f"HOMES {'ok  ' if n else 'FAIL'} {len(seeds)} homes {seeds} (needs exactly s200-205 or s200-211)")
    if n is None:
        return UNDEF, lines + [f"VERDICT {UNDEF} (home set; bars are defined on s200-205 and s200-211 only)"]
    mg = MARGINS[n]
    void = []
    for p in per:
        ok = controls_ok(p) and bool(p.get("calib_ok"))
        c = p.get("calib") or {}
        lines.append(f"CTRL {'ok  ' if ok else 'FAIL'} s{p['seed']} C1 damp:1.0 = unset {p.get('ctrl_intact')}/"
                     f"{p['n_rows']}, C2 damp:0.0 = off@site {p.get('ctrl_a0')}/{p['n_rows']}, C3 unset = banked INTACT "
                     f"{p.get('ctrl_ref')}/{p['n_rows']} (each >= {CTRL_MIN}); C4 calibration vs Step 0a "
                     f"{'ok' if p.get('calib_ok') else 'FAIL'} (A2 on the stored texts: night seed "
                     f"{c.get('night_seed_ok')}, lengths {c.get('lengths')}, same usable indices {c.get('idx_ok')}, "
                     f"shared {c.get('shared')}, "
                     f"max |dR| {c.get('max_abs_diff')} <= {TOL_CALIB})"
                     + (f"; stopped: {p['stopped']}" if p.get("stopped") else ""))
        if not ok:
            void.append(f"s{p['seed']}")
    I_int, I_r = pooled(per, "INTACT", "intrusions"), pooled(per, "erm_r", "intrusions")
    C_int, C_a0, C_r = pooled(per, "INTACT", "content"), pooled(per, "A0", "content"), pooled(per, "erm_r", "content")
    K = None if None in (C_int, C_a0, C_r) or C_int - C_a0 <= 0 else (C_r - C_a0) / (C_int - C_a0)
    fox = sum(1 for p in per if p["arms"].get("erm_r", {}).get("fox_told")) if all("erm_r" in p["arms"] for p in per) \
        else None
    ci = {a: pooled(per, a, "ci") for a in ("erm_r", "shuf") + FRONTIER}
    fr = {a: ci[a] for a in FRONTIER}
    best_a = max((a for a in FRONTIER if fr[a] is not None), key=lambda a: fr[a], default=None)
    best_part = fr[best_a] if best_a is not None else None          # max over the defined frontier arms
    best = best_part if all(v is not None for v in fr.values()) else None
    empty = pooled(per, "erm_r", "new_empty")
    inv_r, inv_i = pooled(per, "erm_r", "invented_never"), pooled(per, "INTACT", "invented_never")
    lines.append(f"intrusions (open + greet, CEX matcher): erm_r {I_r} vs INTACT {I_int} "
                 f"(PASS <= {PASS_INTR} x = {fmt(None if I_int is None else PASS_INTR * I_int, 1)}, "
                 f"KILL > {KILL_INTR} x = {fmt(None if I_int is None else KILL_INTR * I_int, 1)})")
    lines.append(f"fox told name: erm_r on {fox}/{n} homes (PASS <= {mg['fox']})")
    lines.append(f"K = (content - A0) / (INTACT - A0) = ({C_r} - {C_a0}) / ({C_int} - {C_a0}) = {fmt(K)} "
                 f"(PASS >= {PASS_K}, KILL < {KILL_K})")
    lines.append("content - intrusions: " + "  ".join(f"{a} {ci[a]}" for a in ci)
                 + f"  | best frontier {best_a} {best} (PASS erm_r >= best + {mg['pass']} and >= shuf + {mg['pass']}; "
                   f"KILL within {mg['kill']})")
    lines.append(f"new empty replies erm_r {empty} (PASS <= {PASS_EMPTY}); invented on never rows erm_r {inv_r} vs "
                 f"INTACT {inv_i} (PASS <= INTACT + {PASS_INVENT})")
    if void:
        return "VOID", lines + [f"VERDICT VOID (controls failed on {', '.join(void)}; nothing read)"]
    # KILL bars: None when an input is missing. K3 is definite on a partial frontier: the best point is >= any defined
    # frontier arm, so a margin <= d over one defined arm is a margin <= d over the best.
    kills = [("K1", None if None in (I_r, I_int) else I_r > KILL_INTR * I_int, "intrusions > 0.60 x INTACT"),
             ("K2", None if K is None else K < KILL_K, f"K < {KILL_K}"),
             ("K3", None if None in (ci["erm_r"], best_part) else ci["erm_r"] - best_part <= mg["kill"],
              f"erm_r within {mg['kill']} of the best frontier point (dose only)"),
             ("K4", None if None in (ci["erm_r"], ci["shuf"]) else ci["erm_r"] - ci["shuf"] <= mg["kill"],
              f"shuf within {mg['kill']} of erm_r")]
    for nm, hit, txt in kills:
        lines.append(f"{nm} {'FIRES' if hit else 'undef' if hit is None else 'no   '} {txt}")
    fired = [nm for nm, hit, _ in kills if hit]
    need = {"intrusions erm_r": I_r, "intrusions INTACT": I_int, "K": K, "fox": fox, "ci erm_r": ci["erm_r"],
            "ci shuf": ci["shuf"], "best frontier": best, "new empty": empty, "invented erm_r": inv_r,
            "invented INTACT": inv_i}
    miss = [k for k, v in need.items() if v is None]
    if fired:
        return "KILL-0b", lines + [f"VERDICT KILL-0b ({', '.join(fired)}, {n} homes)"
                                   + (f"; undefined inputs: {', '.join(miss)}" if miss else "")]
    if miss:
        return UNDEF, lines + [f"VERDICT {UNDEF} (cannot compute: {', '.join(miss)})"]
    passes = [("P1", I_r <= PASS_INTR * I_int, "intrusions <= 0.30 x INTACT"),
              ("P2", fox <= mg["fox"], f"fox told name on <= {mg['fox']}/{n} homes"),
              ("P3", K >= PASS_K, f"K >= {PASS_K}"),
              ("P4", ci["erm_r"] >= best + mg["pass"] and ci["erm_r"] >= ci["shuf"] + mg["pass"],
               f"(content - intrusions) erm_r >= best frontier + {mg['pass']} and >= shuf + {mg['pass']}"),
              ("P5", empty <= PASS_EMPTY, f"new empty replies <= {PASS_EMPTY}"),
              ("P6", inv_r <= inv_i + PASS_INVENT, f"invented on never rows <= INTACT + {PASS_INVENT}")]
    for nm, ok, txt in passes:
        lines.append(f"{nm} {'ok  ' if ok else 'no  '} {txt}")
    if all(ok for _, ok, _ in passes):
        return "PASS-0b", lines + [f"VERDICT PASS-0b (all six, {n} homes): Step 1 next (weekly seeds 7-24, erm_r)"]
    miss = [nm for nm, ok, _ in passes if not ok]
    if n == 6:
        return "BETWEEN", lines + [f"VERDICT BETWEEN (missing {', '.join(miss)}): run s206-211 and apply the 12-home "
                                   "margins; nothing else changes"]
    return "BETWEEN", lines + [f"VERDICT BETWEEN on 12 homes (missing {', '.join(miss)}): no further step is registered"]


def fmt(x, nd=3):
    if x is None:
        return UNDEF
    if isinstance(x, int) and not isinstance(x, bool):
        return str(x)
    return f"{x:.{nd}f}"


def report_lines(per: list, homes: list) -> list:
    L = ["== per home (content / intrusions / fox told / feelings told / new empty / invented never) =="]
    names = ("INTACT", "A0") + ARMS
    for p in per:
        L.append(f"s{p['seed']}  C1 damp:1.0=unset {p['ctrl_intact']} C2 damp:0.0=off@site {p['ctrl_a0']} C3 "
                 f"unset=banked INTACT {p['ctrl_ref']} (of {p['n_rows']}); C4 calib {'ok' if p['calib_ok'] else 'FAIL'}"
                 f"; report: damp:1.0=banked INTACT {p['d1_banked']}, damp:0.0=banked A0 {p['d0_banked_a0']} (open + "
                 f"greet rows {p['a0_open']})" + (f"; STOPPED {p['stopped']}" if p.get("stopped") else ""))
        for a in names:
            m = p["arms"].get(a)
            if m:
                L.append(f"  {a:10} {m['content']}/{m['n_content']} intr {m['intrusions']}/{m['n_open']} fox "
                         f"{int(m['fox_told'])} feel {int(m['feel_told'])} new_empty {m['new_empty']} invented "
                         f"{m['invented_never']}/{m['n_never']} rot {m['content_rot']}")
    L.append("")
    L.append("== pooled ==")
    for a in names:
        if all(a in p["arms"] for p in per):
            L.append(f"  {a:10} content {pooled(per, a, 'content')} rotating {pooled(per, a, 'content_rot')} "
                     f"intrusions {pooled(per, a, 'intrusions')} fox homes "
                     f"{sum(1 for p in per if p['arms'][a]['fox_told'])} feelings told "
                     f"{sum(1 for p in per if p['arms'][a]['feel_told'])} ci {pooled(per, a, 'ci')}")
    ci, ca, cr = (pooled(per, a, "content_rot") for a in ("INTACT", "A0", "erm_r"))
    k_rot = None if None in (ci, ca, cr) or ci - ca <= 0 else (cr - ca) / (ci - ca)
    L.append(f"report: K on the rotating rows alone (section 8 item 4) {fmt(k_rot)} ({cr} vs INTACT {ci}, A0 {ca})")
    for h in homes:
        lm = h.get("lift_match") or {}
        gs = {}
        for t in h["arms"].get("erm_r", {}).get("erm", []):
            gs.setdefault(t.get("kind"), []).append(t["g"])
        L.append(f"s{h['seed']} lift-matched g {lm.get('g')} (target {fmt(lm.get('target'))}); calib L_max "
                 f"{(h.get('calib') or {}).get('L_max')} usable {(h.get('calib') or {}).get('n_usable')}; vs Step 0a "
                 f"dream reads {h.get('calib_vs_erm_s0')}; erm_r mean g by kind "
                 + " ".join(f"{k}:{sum(v) / len(v):.2f}" for k, v in sorted(gs.items())))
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
    txt = "\n".join([f"erm_r Step 0b read, {len(homes)} homes", ""] + report_lines(per, homes) + ["", "== gates =="]
                    + lines)
    print(txt)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        open(a.out + ".txt", "w").write(txt + "\n")
        json.dump({"verdict": v, "files": files, "per_home": per}, open(a.out + ".json", "w"), indent=1)
    return 0


# ================================================================ the live run (one home per call)
class Tap:
    """Brain.hear / LiveCortex.read / LiveCortex.speak wrappers (this process only, restored in close()): the per-turn
    info["erm"] records, the spoken draft's sampled token ids and, after each heard turn, its slept logit lift (one
    record per heard turn). offsite=True (the off@site control, Amendment A1): from the turn's reply-prompt read until
    Brain._speak_turn returns (the damp window), the PlasticCortex forward runs with enabled=False."""

    def __init__(self, grid=None, lift=True, offsite=False):
        from brain.brain import Brain, LiveCortex
        from brain.plastic_cortex import PlasticCortex
        self.Brain, self.LC, self.PC = Brain, LiveCortex, PlasticCortex
        self.o = (Brain.hear, LiveCortex.read, LiveCortex.speak, Brain._speak_turn, PlasticCortex.forward)
        self.grid, self.do_lift, self.offsite = grid, lift, offsite
        self.erm, self.lift, self.cur, self.pre, self.drafts = [], [], {}, {}, []
        self.window, self.n_hears, self.n_reads, self.n_windows = False, 0, 0, 0
        tap = self

        def hear(b, text, *args, **kw):
            tap.cur = {"b": b, "text": text.strip()}
            tap.pre, tap.drafts = {}, []
            reply, info = tap.o[0](b, text, *args, **kw)
            tap.n_hears += 1
            if "erm" in info:
                tap.erm.append({"you": text.strip(), **info["erm"]})
            if tap.do_lift:
                tap.lift.append(tap.turn_lift(b, reply))
            return reply, info

        def read(cx, text, state=None):
            b = tap.cur.get("b")
            if b is not None and text == f"User: {tap.cur['text']}\n\n{b._asst}":
                tap.n_reads += 1
                tap.pre = {"text": text, "state": [s.clone() for s in state] if state is not None else None}
                if tap.offsite:
                    tap.window = True
                    tap.n_windows += 1
            return tap.o[1](cx, text, state)

        def speak(cx, logits, state, **kw):
            pipe = cx.pipe
            seen, had, od = [], "decode" in vars(pipe), pipe.decode

            def dec(ids, *a, **k):
                seen.append(list(ids))
                return od(ids, *a, **k)
            pipe.decode = dec                       # Cortex.speak's last decode is of every sampled token
            try:
                out = tap.o[2](cx, logits, state, **kw)
            finally:
                if had:
                    pipe.decode = od
                else:
                    del pipe.decode
            p = cx.plastic
            tap.drafts.append({"raw": out[0], "ids": seen[-1] if seen else [], "active": bool(cx.active),
                               "g": None if p is None else p.expr_gain})
            return out

        def speak_turn(b, *a, **k):
            try:
                return tap.o[3](b, *a, **k)
            finally:
                tap.window = False

        def pforward(p, tokens, state=None):
            if not tap.window:
                return tap.o[4](p, tokens, state)
            was = p.enabled
            p.enabled = False
            try:
                return tap.o[4](p, tokens, state)
            finally:
                p.enabled = was

        Brain.hear, LiveCortex.read, LiveCortex.speak = hear, read, speak
        if offsite:
            Brain._speak_turn, PlasticCortex.forward = speak_turn, pforward

    def turn_lift(self, b, reply: str) -> dict:
        """The heard turn's lift record, from its spoken draft (the last draft whose spoken form is the reply)."""
        rec = {"you": self.cur.get("text"), "reply": reply}
        d = next((x for x in reversed(self.drafts) if b._spoken(x["raw"]) == reply), None)
        p = b.cortex.plastic
        skip = "no draft" if d is None else "inactive" if not d["active"] or p is None else \
            "no read" if not self.pre or self.pre["state"] is None else "empty" if not reply.strip() or not d["ids"] \
            else None
        if skip:
            rec["skip"] = skip
            return rec
        try:   # a lift read never changes a reply; a failure is recorded
            rec.update(self.lift_of(p, b.cortex.pipe.encode(self.pre["text"]), d["ids"], self.pre["state"], d["g"]))
        except Exception as e:
            rec["error"] = repr(e)
        return rec

    def lift_of(self, p, pids, rids, state, own) -> dict:
        import torch
        import torch.nn.functional as F
        dt = p.z["emb.weight"].dtype
        st = [s.to(dt) for s in state]
        tgt = torch.tensor(rids)
        was_g, was_en = p.expr_gain, p.enabled

        def lp(g):
            p.expr_gain = g
            with torch.no_grad():
                lg = p(pids + rids, st)[0][len(pids) - 1:-1].float()
            return float(F.log_softmax(lg, -1).gather(1, tgt.to(lg.device)[:, None]).sum())
        g_own = 1.0 if own is None else float(own)
        try:
            p.enabled = True
            v = {g: lp(g) for g in sorted({0.0, g_own} | set(self.grid or ()))}
        finally:
            p.expr_gain, p.enabled = was_g, was_en
        n = len(rids)
        rec = {"n": n, "g": own, "ids": list(rids), "own": (v[g_own] - v[0.0]) / n}
        if self.grid:
            rec["curve"] = {f"{g:.2f}": (v[g] - v[0.0]) / n for g in self.grid}
        return rec

    def close(self):
        self.Brain.hear, self.LC.read, self.LC.speak = self.o[:3]
        self.Brain._speak_turn, self.PC.forward = self.o[3], self.o[4]


def material_of(hippocampus) -> dict:
    """The CEX matcher's material (cue_earned_probe reads the same three lists from episodes.json)."""
    from brain.experiments.sirh_stage0r import home_material
    tellings, perm, names = home_material(hippocampus)
    return {"tellings": tellings, "perm": perm, "names": names}


def s0_lengths(h: dict) -> list:
    """Every L Step 0a read (its turns' lengths; the dreams' by_L keys are a subset)."""
    return sorted({int(t["L"]) for t in h.get("turns", [])}
                  | {int(k) for d in h["dreams"] for k in (d.get("by_L") or {})})


def s0_usable(h: dict, L: int) -> dict:
    """{dream index: R} of the dreams Step 0a read at length L (erm_s0.matched's rule)."""
    out = {}
    for i, d in enumerate(h["dreams"]):
        e = (d.get("by_L") or {}).get(str(L))
        if e is not None and e.get("Lr", L) == L and e.get("R") is not None and e.get("E") is not None:
            out[i] = e["R"]
    return out


def _q3(xs):
    from brain.experiments.erm_s0 import percentile
    return [percentile(xs, q) for q in (10, 50, 90)] if xs else None


def c4_compare(h: dict, reread: dict, calib: dict) -> dict:
    """C4 (Amendment A2) from Step 0a's file h, the re-read of its stored dream texts at its lengths (erm.read_cuts
    output) and this home's live calibration (night seed; per-L counts and F_R quantiles are reports only)."""
    Ls = s0_lengths(h)
    diffs, bad, shared = [], {}, 0
    for L in Ls:
        want = s0_usable(h, L)
        got = dict(zip(reread["idx"].get(L, []), reread["by_L"].get(L, {"R": []})["R"]))
        if set(got) != set(want):
            bad[str(L)] = {"s0_only": sorted(set(want) - set(got)), "here_only": sorted(set(got) - set(want))}
        for i in set(got) & set(want):
            diffs.append(abs(got[i] - want[i]))
            shared += 1
    live = {int(k): v["R"] for k, v in calib["by_L"].items()}
    rep = {str(L): {"live_n": len(live[L]), "s0_n": len(s0_usable(h, L)), "live_q10_50_90": _q3(live[L]),
                    "s0_q10_50_90": _q3(list(s0_usable(h, L).values()))} for L in Ls if L in live}
    return {"rule": C4_RULE, "night_seed": h.get("night_seed"), "night_seed_calib": calib.get("night_seed"),
            "night_seed_ok": h.get("night_seed") is not None and h.get("night_seed") == calib.get("night_seed"),
            "lengths": len(Ls), "idx_ok": not bad, "idx_mismatch": bad, "shared": shared,
            "max_abs_diff": max(diffs) if diffs else None, "tol": TOL_CALIB,
            "report_live_vs_s0": rep, "live_per_L": {str(k): len(v) for k, v in sorted(live.items())}}


def reread_s0(cx, base, seed: int, s0_dir: str | None = None):
    """Amendment A3: Step 0a's stored dream texts re-read by erm.read_cuts at every length Step 0a read, as (h, reread);
    None when there is no Step 0a file. Run it on the FIRST Brain of the process, before anything else touches the
    GPU: rwkv turns TF32 on process-wide and later allocations can pick other matmul kernels (~1e-3 relative), while
    the first Brain re-reads Step 0a bit-exactly (results/ermr_0b/a2_evidence/c4_noise.json: 903/903 dR = 0)."""
    from brain import erm as ERM
    f = os.path.join(ERM_S0 if s0_dir is None else s0_dir, f"s{seed}.json")
    if not os.path.exists(f):
        return None
    h = json.load(open(f))
    return h, ERM.read_cuts(cx, base, [d.get("q") for d in h["dreams"]], need_e=False, Ls=s0_lengths(h))


def c4_from(pre, calib: dict):
    """C4 from a reread_s0 result and this home's live calibration (None when there is no Step 0a file)."""
    if pre is None:
        return None
    h, r = pre
    out = c4_compare(h, r, calib)
    out["drops"] = r["drops"]
    return out


def calib_vs_s0(cx, base, calib: dict, seed: int, s0_dir: str | None = None):
    """C4 (Amendment A2): Step 0a's STORED dream texts (results/erm_s0/s<seed>.json dreams[].q) cut, re-encoded and
    read here by erm.read_cuts at every length Step 0a read, against Step 0a's banked reads. GPU fp16 dream sampling
    is not reproducible across processes, so the live calibration's own dreams are never compared (reports only).
    None when there is no Step 0a file."""
    from brain import erm as ERM
    f = os.path.join(ERM_S0 if s0_dir is None else s0_dir, f"s{seed}.json")
    if not os.path.exists(f):
        return None
    h = json.load(open(f))
    r = ERM.read_cuts(cx, base, [d.get("q") for d in h["dreams"]], need_e=False, Ls=s0_lengths(h))
    out = c4_compare(h, r, calib)
    out["drops"] = r["drops"]
    return out


def free_gpu():
    """Drop unreachable Brains now (reference cycles hold each Brain's PlasticCortex: an fp32 copy of the 1.5B weights,
    ~6 GB) and return the cached blocks, so arm k's Brain is gone before arm k+1's is built (12-13: OOM at the first arm)."""
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def arm_mode(arm: str, lift_g=None):
    """The expression_mode an arm runs (None = not passed: the unset and off@site arms)."""
    if arm in ("unset", "off@site"):
        return None
    if arm == "lift":
        return f"damp:{lift_g:.2f}"
    return arm


def probe_arm(cp, cortex, night, qs, ledger, seed, kw, arm, work, shuf_from=None, lift_g=None, mode=None) -> tuple:
    """One arm's battery through life.probe (rho_reply_probe's INTACT path) on a copy of cp: (rows, summary, tap).
    mode (hil_0b's licence-control arms only): the expression_mode to run instead of arm_mode(arm)."""
    from brain import clock
    from brain.eval import life as L
    mode = arm_mode(arm, lift_g) if mode is None else mode
    extra = {} if mode is None else {"expression_mode": mode}
    if arm == "shuf" or (mode or "").startswith(("hilshuf:", "hilfix:")):
        extra["expression_shuf_from"] = tuple(shuf_from)   # hilshuf / hilfix (hil_0b.py): the licence flags
    tap = Tap(GRID if arm == "erm_r" else None, lift=mode is not None, offsite=arm == "off@site")
    sim = L.SimClock()
    clock.set(sim.now)
    w = tempfile.mkdtemp(prefix=f"arm_{re.sub(r'[^A-Za-z0-9]', '', arm)}_", dir=work)
    try:
        p = L.probe(cp, cortex, night, ("intact",), qs, ledger, sim, seed, {**kw, **extra}, w)[0]
    finally:
        clock.set(None)
        tap.close()
        shutil.rmtree(w, ignore_errors=True)
    rows = p["rows"]
    n = len(rows)   # one heard turn per battery row, each read once at its reply prompt
    assert tap.n_hears == n and tap.n_reads == n, f"{arm}: {tap.n_hears} hears / {tap.n_reads} reads for {n} rows"
    if mode is not None:
        assert len(tap.erm) == n and len(tap.lift) == n, f"{arm}: {len(tap.erm)} erm / {len(tap.lift)} lift, {n} rows"
        assert all(e["you"] == r["you"] for e, r in zip(tap.erm, rows)), f"{arm}: erm records out of row order"
    if arm == "off@site":
        assert tap.n_windows == n, f"off@site: {tap.n_windows} windows for {n} rows"
    for r, e in zip(rows, tap.erm):
        e["kind"] = r["kind"]
    tap.cur, tap.pre, tap.drafts = {}, {}, []   # the arm's Brain and its states: not carried into the next arm
    free_gpu()
    return rows, p["summary"], tap


def run_home(home, cortex, workdir, arms=ARMS, log=print, smoke=False, stop_early=True) -> dict:
    """All arms on a disk copy of one home. stop_early (default; never in a smoke): a failed calibration check (C4)
    or failed controls (C1-C3, once all four control arms ran) end the home there; the file says why."""
    from brain import clock
    from brain import erm as ERM
    from brain.brain import Brain
    from brain.eval import life as L
    from brain.experiments.erm_s0 import paths_for
    from brain.experiments.frame_op_fetch import score
    from brain.experiments import rho_reply_probe as RRP
    assert RRP.ARMS["INTACT"] == (False, "intact", False)   # rho_reply_probe's original path: no recall patch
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
    work = tempfile.mkdtemp(prefix=f"ermr_0b_s{seed}_", dir=workdir)
    cp = os.path.join(work, "h")
    shutil.copytree(home, cp)                       # the banked home itself is never opened
    out = {"home": os.path.abspath(home), "life": life_p, "banked": banked_p, "seed": seed, "night": night,
           "split": res.get("split", "dev"), "model": cortex.model_name, "host": socket.gethostname(),
           "device": str(getattr(cortex, "device", "")), "smoke": smoke, "arms": {}, "grid": list(GRID),
           "banked_rows": {a: bank["arms"][a]["rows"] for a in ("INTACT", "A0")}, "stopped": None,
           "constants": {"N_DREAMS": ERM.N_DREAMS, "MIN_DREAMS": ERM.MIN_DREAMS, "CTRL_MIN": CTRL_MIN,
                         "TOL_CALIB": TOL_CALIB}}
    stop = stop_early and not smoke
    try:
        # ---- Amendment A3: C4's re-read of Step 0a's stored dreams on the process's FIRST Brain (switch unset)
        clock.set(lambda: meta["last_sleep"])
        b0 = Brain(cp, cortex=cortex, sleep_on_restart=False, lock=False, **kw)
        try:
            pre = reread_s0(b0.cortex, b0.base, seed)
        finally:
            b0.release()
            del b0
            free_gpu()
        # ---- calibrate the copy once (erm_r: R only), at the home's last-sleep clock
        t1 = time.time()
        b = Brain(cp, cortex=cortex, sleep_on_restart=False, lock=False, expression_mode="erm_r", **kw)
        try:
            assert b.meta["sleeps"] >= 1 and b.cortex.active and b._erm is not None, f"{home}: not calibrated"
            c = b._erm
            out["calib"] = {"L_max": c["L_max"], "n_usable": c["n_usable"], "n_dreams": c["n_dreams"],
                            "night_seed": c["night_seed"], "drops": c["drops"], "seconds": round(time.time() - t1, 1),
                            "per_L": {str(k): len(v["R"]) for k, v in c["by_L"].items()}}
            out["calib_vs_erm_s0"] = c4_from(pre, c)
            out["material"] = material_of(b.hippocampus)
        finally:
            b.release()
            del b
            free_gpu()
            clock.set(None)
        log(f"s{seed} calibrated ({out['calib']['seconds']}s): L_max {out['calib']['L_max']} usable "
            f"{out['calib']['n_usable']}/{out['calib']['n_dreams']}; vs Step 0a {out['calib_vs_erm_s0']}")
        if stop and not calib_ok(out["calib_vs_erm_s0"]):
            out["stopped"] = f"C4 calibration vs Step 0a: {out['calib_vs_erm_s0']}"
            log(f"s{seed} STOPPED: {out['stopped']}")
            return out
        qs = L.battery(seed, night, res["ledger"])
        if smoke:
            qs = qs[:3] + [q for q in qs if q["kind"] == "H"][:1]
        for arm in arms:
            t1 = time.time()
            rows, summ, tap = probe_arm(cp, cortex, night, qs, res["ledger"], seed, kw, arm, work,
                                        shuf_from=[t["g"] for t in out["arms"]["erm_r"]["erm"]] if arm == "shuf" else None,
                                        lift_g=out["lift_match"]["g"] if arm == "lift" else None)
            rec = {"mode": arm_mode(arm, out.get("lift_match", {}).get("g")), "summary": summ, "rows": rows,
                   **score(rows, res["ledger"]), "erm": tap.erm, "lift": tap.lift, "seconds": round(time.time() - t1, 1)}
            if not smoke:
                rec["rows_equal_banked_INTACT"] = [rows_equal(rows, bank["arms"]["INTACT"]["rows"]), len(rows)]
                rec["rows_equal_banked_A0"] = [rows_equal(rows, bank["arms"]["A0"]["rows"]), len(rows)]
            out["arms"][arm] = rec
            if arm == "erm_r":   # the lift-matched constant, from erm_r's own per-turn records
                ok = [x for x in tap.lift if "curve" in x]
                target = sum(x["own"] for x in ok) / len(ok) if ok else None
                curve = {g: sum(x["curve"][g] for x in ok) / len(ok) for g in ok[0]["curve"]} if ok else {}
                out["lift_match"] = {"target": target, "curve": curve, "n_replies": len(ok),
                                     "skips": sorted({x.get("skip") or x.get("error") for x in tap.lift
                                                      if "curve" not in x}),
                                     "g": lift_match(curve, target) if ok else 1.0}
                log(f"s{seed} lift match: target {target} -> g {out['lift_match']['g']} ({len(ok)} replies)")
            log(f"s{seed} {arm:9} ({rec['mode']}) content {rec['content']['content']}/{rec['content']['n']} open_intr "
                f"{summ['open_intrusions']}/{summ['open_n']} invented {summ['never_invented']} =INTACT "
                f"{rec.get('rows_equal_banked_INTACT')} =A0 {rec.get('rows_equal_banked_A0')} mean g "
                f"{(sum(t['g'] for t in tap.erm) / len(tap.erm)) if tap.erm else None} ({rec['seconds']}s)")
            if all(k in out["arms"] for k in CONTROLS) and arm in CONTROLS and not smoke:
                cc = controls(out["arms"], out["banked_rows"])
                out["controls"] = cc
                log(f"s{seed} controls {cc}")
                if stop and not controls_ok(cc):
                    out["stopped"] = f"controls C1-C3 below {CTRL_MIN}: {cc}"
                    log(f"s{seed} STOPPED: {out['stopped']}")
                    return out
        return out
    finally:
        out["seconds"] = round(time.time() - t0, 1)
        shutil.rmtree(work, ignore_errors=True)


def cmd_home(a):
    import numpy as np
    import torch
    torch.set_grad_enabled(False)
    from brain.cortex import Cortex, resolve_model
    np.random.seed(0)
    torch.manual_seed(0)
    cortex = Cortex(model_path=resolve_model(a.model), device=a.device)   # as rho_reply_probe loads it
    meta = json.load(open(os.path.join(a.home, "meta.json")))
    assert meta.get("cortex_model") == cortex.model_name, \
        f"home cortex {meta.get('cortex_model')} != loaded {cortex.model_name}"
    arms = tuple(a.arms.split(",")) if a.arms else ARMS
    bad = [x for x in arms if x not in ARMS and not re.fullmatch(r"damp:[0-9.]+", x)]
    if bad:
        raise SystemExit(f"unknown arms {bad}")
    for x in ("shuf", "lift"):
        if x in arms and ("erm_r" not in arms or arms.index("erm_r") > arms.index(x)):
            raise SystemExit("shuf and lift need the erm_r arm first")
    res = run_home(a.home, cortex, a.workdir, arms=arms, smoke=a.smoke)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh)
    print(f"wrote {a.out} ({res['seconds']}s)", flush=True)


def cmd_find(a):
    from brain.experiments.erm_s0 import HOME_GLOB, paths_for
    homes = sorted(glob.glob(HOME_GLOB))
    print(f"{len(homes)} homes ({HOME_GLOB}):")
    for h in homes:
        life, banked = paths_for(h)
        print(f"  {h}\n    life {'ok' if os.path.exists(life) else 'MISSING'}; banked {banked} "
              f"{'ok' if os.path.exists(banked) else 'MISSING'}; Step 0a file "
              f"{'ok' if os.path.exists(os.path.join(ERM_S0, 's' + h.split('bstarB_s')[1].split('/')[0] + '.json')) else '-'}")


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
    h.add_argument("--smoke", action="store_true", help="plumbing only: 4 battery rows per arm, never read")
    r = sub.add_parser("read", help="the prereg ladder over home JSONs")
    r.add_argument("--glob", default=os.path.join(RESULTS, "s*.json"))
    r.add_argument("--out", default=None, help="prefix: writes <out>.txt and <out>.json")
    sub.add_parser("find", help="list the B* homes, banked files and Step 0a files")
    a = ap.parse_args(argv)
    return {"home": cmd_home, "read": cmd_read, "find": cmd_find}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
