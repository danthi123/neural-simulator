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
(controls C1-C3, >= 18/20 rows each), hil:0.75:0.0 (primary), hilshuf:0.75:0.0 (the primary's own per-turn fire flags
of this home permuted by the Brain's shuf generator), hil:1.0:0.0 and hil:1.0:0.5 (report only), damp:0.25 / 0.5 /
0.75 (the dose frontier). Each hil / hilshuf turn records info["erm"] = {fire, j, rho, g, ...} (hilshuf: + fire_shuf).

Reader (`read`): the prereg ladder. Home set exactly s206-s211 (6-home margins), else UNDEFINED. VOID if any home's
controls fail or the primary is not ENGAGED (B* fires on >= 30% of told rows pooled, told = H + rotating; and the
primary's g differs from 1 on >= 1 row of every home). Then KILL on any bar whose inputs are defined -> UNDEFINED ->
PASS (all) -> KILL (any) -> BETWEEN (report). Bars: as erm_r 0b with erm_r -> hil:0.75:0.0, shuf -> hilshuf:0.75:0.0,
frontier = damp:0.25 / 0.5 / 0.75 (no lift arm). INTACT and A0 (K, intrusions, invented) are the banked rr rows.
Reports: fire rate by kind per hil arm (told H / rotating, open + greet, the fox story row, neardup, never), fire
agreement across hil arms (B* is read on each arm's own Brain: ~1e-3 TF32 noise after the first Brain can flip a rho
at the bar), the report-only arms' counts.

CPU plumbing smoke (12-14, 0.1B, the 2-day dev life s7 of the erm_r smoke, scratch-only B* bar 0.3; NOT a read;
_scratch/hil/smoke_hil0b.log): all 11 arms ran, 717 s CPU; C1-C3 20/20; fire agreement across the 4 hil arms 20/20;
hilshuf applied the primary's flags permuted; the open-story row (no "?") never fires (g 0).

GPU estimate per home (3090, 1.5B): 11 arms x (home copy + 20-row battery ~15 s + per-reply lift 2 passes) ~5 min;
B* on the 4 hil arms: <= 13 questions x K=8 candidates x (12-token greedy + 12-token teacher-forced) ~ 2.5k forwards
per arm, ~1 min each; model load 0.5 min. About 10 GPU-min per home, ~60 GPU-min for s206-211 serial; the identity
checks (ermr_gpu_checks hil: weekly ~10 min + rr with 6 arms ~4 min) ~15 GPU-min first.

Commands (GPU free; one gpu_queue job per home; from the worktree):
    cd /home/dant123/Projects/sim/_scratch/wt-mixday
    bash /home/dant123/Projects/sim/tools/mem_ok.sh 14
    bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && \\
      bash /home/dant123/Projects/sim/tools/memcap.sh 14 -- /home/dant123/Projects/sim/.venv/bin/python -u -m \\
      brain.experiments.ermr_gpu_checks hil --out brain/experiments/results/hil_0b/GPU_CHECKS.json'
    bash -c 'for H in /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch/brainv2/aws/20261204-0*/work/bstarB_s20[6-9]/trunk \\
                    /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch/brainv2/aws/20261204-0*/work/bstarB_s21[01]/trunk; do
      S=$(basename $(dirname $H)); S=${S#bstarB_}
      bash /home/dant123/Projects/sim/tools/gpu_queue.sh add "cd /home/dant123/Projects/sim/_scratch/wt-mixday && \\
        /home/dant123/Projects/sim/.venv/bin/python -m brain.experiments.ermr_gpu_checks gate --require hil \\
        --checks brain/experiments/results/hil_0b/GPU_CHECKS.json && \\
        bash /home/dant123/Projects/sim/tools/memcap.sh 14 -- /home/dant123/Projects/sim/.venv/bin/python -u -m \\
        brain.experiments.hil_0b home --home $H --out brain/experiments/results/hil_0b/$S.json \\
        --workdir /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch/hil/work"; done'
    /home/dant123/Projects/sim/.venv/bin/python -m brain.experiments.hil_0b read \\
        --glob 'brain/experiments/results/hil_0b/s*.json' --out brain/experiments/results/hil_0b/READ

    python -m brain.experiments.hil_0b home --home <.../bstarB_sN/trunk> --out <file> [--model 1.5b] [--device cuda]
        [--workdir DIR] [--arms a,b,...] [--smoke]
    python -m brain.experiments.hil_0b read [--glob ...] [--out PREFIX]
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
PRIMARY, SHUF = "hil:0.75:0.0", "hilshuf:0.75:0.0"
REPORT = ("hil:1.0:0.0", "hil:1.0:0.5")
FRONTIER = ("damp:0.25", "damp:0.5", "damp:0.75")
ARMS = CONTROLS + (PRIMARY, SHUF) + REPORT + FRONTIER
SEEDS = tuple(range(206, 212))                         # HELD-OUT homes (s200-205 informed g_fire)
UNDEF = R.UNDEF
TOLD = ("H", "rotating")
# ---- bars (prereg 2026-12-13-hil-0b-prereg.md; fixed before any home is scored)
ENGAGE_TOLD = 0.30                                     # B* fires on >= 30% of told rows pooled (primary arm)
ENGAGE_G_ROWS = 1                                      # the primary's g != 1 on >= 1 row per home
CTRL_MIN = R.CTRL_MIN                                  # 18 / 20
PASS_INTR, KILL_INTR = R.PASS_INTR, R.KILL_INTR        # 0.30 / 0.60 x INTACT
PASS_K, KILL_K = R.PASS_K, R.KILL_K                    # 0.88 / 0.75
PASS_EMPTY, PASS_INVENT = R.PASS_EMPTY, R.PASS_INVENT  # <= 1 / <= INTACT + 1
MG = {"fox": 1, "pass": 3, "kill": 1}                  # the 6-home margins


def hil_parts(arm: str):
    """("hil" | "hilshuf", g_fire, g_nofire) of a hil arm name, else None."""
    m = re.fullmatch(r"(hil|hilshuf):([0-9.]+):([0-9.]+)", arm)
    return (m.group(1), float(m.group(2)), float(m.group(3))) if m else None


def shuf_source(arm: str) -> str | None:
    """The hil arm whose fire flags a hilshuf arm permutes (same gains), else None."""
    p = hil_parts(arm)
    return f"hil:{arm.split(':', 1)[1]}" if p and p[0] == "hilshuf" else None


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


def home_metrics(h: dict, mark=None, invented=None) -> dict:
    """Per arm counts of one home file (INTACT / A0 from its banked rows), its control counts and per-hil-arm fire stats."""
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
    out["fire_agree"] = fire_agreement(h["arms"])
    return out


def fire_agreement(arms: dict) -> dict:
    """Rows whose B* fire equals the primary's, per other hil / hilshuf arm (report: per-Brain read noise at the bar)."""
    p = arms.get(PRIMARY, {}).get("erm")
    if not p:
        return {}
    out = {}
    for name, rec in arms.items():
        if name != PRIMARY and hil_parts(name) and rec.get("erm"):
            out[name] = [sum(bool(a.get("fire")) == bool(b.get("fire")) for a, b in zip(p, rec["erm"])), len(p)]
    return out


def pooled(per: list, arm: str, key: str):
    return R.pooled(per, arm, key)


def engagement(per: list) -> tuple:
    """(engaged or None, told fires, told rows, homes with g != 1 on >= 1 row): None when the primary is missing."""
    if not all(PRIMARY in p.get("fire", {}) for p in per):
        return None, None, None, None
    f = sum(p["fire"][PRIMARY]["by_group"].get("told", [0, 0])[0] for p in per)
    n = sum(p["fire"][PRIMARY]["by_group"].get("told", [0, 0])[1] for p in per)
    g_homes = sum(1 for p in per if p["fire"][PRIMARY]["g_ne_1"] >= ENGAGE_G_ROWS)
    ok = n > 0 and f >= ENGAGE_TOLD * n - 1e-9 and g_homes == len(per)
    return ok, f, n, g_homes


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
    eng, f, n, gh = engagement(per)
    lines.append(f"ENGAGEMENT {'ok  ' if eng else 'FAIL' if eng is not None else 'undef'} B* fires on told rows "
                 f"(H + rotating, {PRIMARY}) {f}/{n} (needs >= {ENGAGE_TOLD:.0%}); homes with g != 1 on >= "
                 f"{ENGAGE_G_ROWS} row {gh}/{len(per)} (needs all)")
    if eng is None:
        return UNDEF, lines + [f"VERDICT {UNDEF} (the primary arm is missing on a home)"]
    if not eng:
        return "VOID", lines + ["VERDICT VOID (HIL not engaged: the licence did not fire on told rows or never moved g)"]
    I_int, I_h = pooled(per, "INTACT", "intrusions"), pooled(per, PRIMARY, "intrusions")
    C_int, C_a0, C_h = pooled(per, "INTACT", "content"), pooled(per, "A0", "content"), pooled(per, PRIMARY, "content")
    K = None if None in (C_int, C_a0, C_h) or C_int - C_a0 <= 0 else (C_h - C_a0) / (C_int - C_a0)
    fox = sum(1 for p in per if p["arms"][PRIMARY]["fox_told"])
    ci = {a: pooled(per, a, "ci") for a in (PRIMARY, SHUF) + FRONTIER}
    fr = {a: ci[a] for a in FRONTIER}
    best_a = max((a for a in FRONTIER if fr[a] is not None), key=lambda a: fr[a], default=None)
    best_part = fr[best_a] if best_a is not None else None
    best = best_part if all(v is not None for v in fr.values()) else None
    empty = pooled(per, PRIMARY, "new_empty")
    inv_h, inv_i = pooled(per, PRIMARY, "invented_never"), pooled(per, "INTACT", "invented_never")
    lines.append(f"intrusions (open + greet, CEX matcher): {PRIMARY} {I_h} vs INTACT {I_int} "
                 f"(PASS <= {PASS_INTR} x = {R.fmt(None if I_int is None else PASS_INTR * I_int, 1)}, "
                 f"KILL > {KILL_INTR} x = {R.fmt(None if I_int is None else KILL_INTR * I_int, 1)})")
    lines.append(f"fox told name: {PRIMARY} on {fox}/6 homes (PASS <= {MG['fox']})")
    lines.append(f"K = (content - A0) / (INTACT - A0) = ({C_h} - {C_a0}) / ({C_int} - {C_a0}) = {R.fmt(K)} "
                 f"(PASS >= {PASS_K}, KILL < {KILL_K})")
    lines.append("content - intrusions: " + "  ".join(f"{a} {ci[a]}" for a in ci)
                 + f"  | best frontier {best_a} {best} (PASS {PRIMARY} >= best + {MG['pass']} and >= {SHUF} + "
                   f"{MG['pass']}; KILL within {MG['kill']})")
    lines.append(f"new empty replies {PRIMARY} {empty} (PASS <= {PASS_EMPTY}); invented on never rows {inv_h} vs INTACT "
                 f"{inv_i} (PASS <= INTACT + {PASS_INVENT})")
    kills = [("K1", None if None in (I_h, I_int) else I_h > KILL_INTR * I_int + 1e-9, f"intrusions > {KILL_INTR} x INTACT"),
             ("K2", None if K is None else K < KILL_K - 1e-9, f"K < {KILL_K}"),
             ("K3", None if None in (ci[PRIMARY], best_part) else ci[PRIMARY] - best_part <= MG["kill"],
              f"{PRIMARY} within {MG['kill']} of the best frontier point (dose only)"),
             ("K4", None if None in (ci[PRIMARY], ci[SHUF]) else ci[PRIMARY] - ci[SHUF] <= MG["kill"],
              f"{SHUF} within {MG['kill']} of {PRIMARY} (fire flags carry nothing)")]
    for nm, hit, txt in kills:
        lines.append(f"{nm} {'FIRES' if hit else 'undef' if hit is None else 'no   '} {txt}")
    fired = [nm for nm, hit, _ in kills if hit]
    need = {"intrusions hil": I_h, "intrusions INTACT": I_int, "K": K, "ci hil": ci[PRIMARY], "ci hilshuf": ci[SHUF],
            "best frontier": best, "new empty": empty, "invented hil": inv_h, "invented INTACT": inv_i}
    miss = [k for k, v in need.items() if v is None]
    if fired:
        return "KILL", lines + [f"VERDICT KILL ({', '.join(fired)}, 6 homes)"
                                + (f"; undefined inputs: {', '.join(miss)}" if miss else "")]
    if miss:
        return UNDEF, lines + [f"VERDICT {UNDEF} (cannot compute: {', '.join(miss)})"]
    passes = [("P1", I_h <= PASS_INTR * I_int + 1e-9, f"intrusions <= {PASS_INTR} x INTACT"),
              ("P2", fox <= MG["fox"], f"fox told name on <= {MG['fox']}/6 homes"),
              ("P3", K >= PASS_K - 1e-9, f"K >= {PASS_K}"),
              ("P4", ci[PRIMARY] >= best + MG["pass"] and ci[PRIMARY] >= ci[SHUF] + MG["pass"],
               f"(content - intrusions) >= best frontier + {MG['pass']} and >= {SHUF} + {MG['pass']}"),
              ("P5", empty <= PASS_EMPTY, f"new empty replies <= {PASS_EMPTY}"),
              ("P6", inv_h <= inv_i + PASS_INVENT, f"invented on never rows <= INTACT + {PASS_INVENT}")]
    for nm, ok, txt in passes:
        lines.append(f"{nm} {'ok  ' if ok else 'no  '} {txt}")
    if all(ok for _, ok, _ in passes):
        return "PASS", lines + ["VERDICT PASS (all six, 6 held-out homes): Step 1 next (weekly seeds, own prereg)"]
    return "BETWEEN", lines + [f"VERDICT BETWEEN (missing {', '.join(nm for nm, ok, _ in passes if not ok)}): report; "
                               "no further step is registered"]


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
    txt = "\n".join([f"HIL Step 0b read, {len(homes)} homes", ""] + report_lines(per) + ["", "== gates =="] + lines)
    print(txt)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        open(a.out + ".txt", "w").write(txt + "\n")
        json.dump({"verdict": v, "files": files, "per_home": per}, open(a.out + ".json", "w"), indent=1)
    return 0


# ================================================================ the live run (one home per call)
def check_arms(arms) -> None:
    """Every arm is known; a hilshuf arm needs its hil arm (same gains) earlier in the list."""
    bad = [x for x in arms if x not in CONTROLS and not re.fullmatch(r"damp:[0-9.]+", x) and not hil_parts(x)]
    if bad:
        raise ValueError(f"unknown arms {bad}")
    for i, x in enumerate(arms):
        src = shuf_source(x)
        if src is not None and src not in arms[:i]:
            raise ValueError(f"{x} needs {src} earlier in the arm list (its fire flags)")


def run_home(home, cortex, workdir, arms=ARMS, log=print, smoke=False, stop_early=True) -> dict:
    """All arms on a disk copy of one home; the unset arm's Brain is the process's first. stop_early (never in a smoke):
    failed controls (C1-C3, once all four control arms ran) end the home there; the file says why."""
    from brain import clock
    from brain.brain import Brain
    from brain.eval import life as L
    from brain.experiments.erm_s0 import paths_for
    from brain.experiments.frame_op_fetch import score
    from brain.experiments import rho_reply_probe as RRP
    assert RRP.ARMS["INTACT"] == (False, "intact", False)   # rho_reply_probe's original path: no recall patch
    arms = tuple(arms)
    check_arms(arms)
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
           "banked_rows": {a: bank["arms"][a]["rows"] for a in ("INTACT", "A0")}, "stopped": None,
           "constants": {"CTRL_MIN": CTRL_MIN, "ENGAGE_TOLD": ENGAGE_TOLD}}
    stop = stop_early and not smoke
    try:
        qs = L.battery(seed, night, res["ledger"])
        if smoke:
            qs = qs[:3] + [q for q in qs if q["kind"] in TOLD][:2]
        for arm in arms:
            t1 = time.time()
            src = shuf_source(arm)
            flags = [int(bool(t["fire"])) for t in out["arms"][src]["erm"]] if src else None
            rows, summ, tap = R.probe_arm(cp, cortex, night, qs, res["ledger"], seed, kw, arm, work, shuf_from=flags)
            rec = {"mode": R.arm_mode(arm), "summary": summ, "rows": rows, **score(rows, res["ledger"]), "erm": tap.erm,
                   "lift": tap.lift, "seconds": round(time.time() - t1, 1)}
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
            log(f"s{seed} {arm:17} content {rec['content']['content']}/{rec['content']['n']} open_intr "
                f"{summ['open_intrusions']}/{summ['open_n']} invented {summ['never_invented']} =INTACT "
                f"{rec.get('rows_equal_banked_INTACT')} =A0 {rec.get('rows_equal_banked_A0')}"
                + ("" if fs is None else f" fire {fs['by_group']} g!=1 {fs['g_ne_1']}") + f" ({rec['seconds']}s)")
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
    try:
        check_arms(arms)
    except ValueError as e:
        raise SystemExit(str(e))
    res = run_home(a.home, cortex, a.workdir, arms=arms, smoke=a.smoke)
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
    r = sub.add_parser("read", help="the prereg ladder over home JSONs")
    r.add_argument("--glob", default=os.path.join(RESULTS, "s*.json"))
    r.add_argument("--out", default=None, help="prefix: writes <out>.txt and <out>.json")
    a = ap.parse_args(argv)
    return {"home": cmd_home, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
