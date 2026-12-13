# Capability: Episodic recall
# Record: brain/research/2026-12-11-next-arc-design-round.md section 6 tests (1)-(2) on the 1.5B;
#   brain/research/2026-12-13-erm-r-plumbing-0b-prereg.md
# Expected-fail: none (identity checks of the switch on the real 1.5B; GPU only, NOT run on the CPU)
"""The 1.5B identity checks of Brain(expression_mode) that the CPU tests (brain/tests/test_expression_mode.py, 0.1B)
cannot make. Run BEFORE the 0b homes; any FAIL stops 0b.

  weekly  s9 weekly (--shared-sleep --seed 9, the 12-08 OFF command) with the switch unset: the transcript equals the
          banked brain/eval/transcripts/2026-12-08-1.5b-cuda-s9-off.md byte for byte below its date line. With
          --mode damp:1.0 also: the same transcript once the " _[g 1.000]_" turn notes and the header's "; expression
          mode damp:1.0" are removed (session 2 runs with the gain multiply at 1.0).
  rr      banked rr_s200 INTACT rows: life.probe (rho_reply_probe's INTACT path) on a disk copy of the s200 home with the
          switch unset, then with damp:1.0: each reproduces the banked INTACT replies 20/20, and the two are equal.
  calib   erm_r calibration of a disk copy of the s200 home vs the banked Step 0a dream reads
          (brain/experiments/results/erm_s0/s200.json; same generator, cuts and cue_response): max |dR| <= 1e-4.

Commands (GPU free; from the worktree; ~6 GPU-min weekly, ~2 rr, ~4 calib):
    cd /home/dant123/Projects/sim/_scratch/wt-mixday
    bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && \
      /home/dant123/Projects/sim/tools/memcap.sh 14 -- /home/dant123/Projects/sim/.venv/bin/python -u -m \
      brain.experiments.ermr_gpu_checks all --out brain/experiments/results/ermr_0b/GPU_CHECKS.json'
    (or one at a time: ... ermr_gpu_checks weekly [--mode damp:1.0] | rr | calib)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.path.join(ROOT, "_scratch", "ermr", "gpu_checks")    # on disk (/tmp is RAM)
BANKED_S9 = os.path.join(ROOT, "brain", "eval", "transcripts", "2026-12-08-1.5b-cuda-s9-off.md")
TOL_CALIB = 1e-4


def _body(text: str, mode: str | None) -> str:
    """The transcript below its date line; with a mode, its notes removed (the comparison against the OFF transcript)."""
    lines = text.split("\n")[1:]
    out = "\n".join(lines)
    if mode is not None:
        out = re.sub(r" _\[g (?:[0-9.]+|-)\]_", "", out).replace(f"; expression mode {mode}", "")
    return out


def check_weekly(cortex, mode=None) -> dict:
    from brain.eval import weekly
    os.makedirs(WORK, exist_ok=True)
    tag = "none" if mode is None else mode.replace(":", "")
    out = os.path.join(WORK, f"s9-{tag}.md")
    homes = tempfile.mkdtemp(prefix=f"weekly_s9_{tag}_", dir=WORK)
    argv = ["--model", "1.5b", "--device", "cuda", "--shared-sleep", "--seed", "9", "--homes", homes, "--out", out]
    if mode is not None:
        argv += ["--expression-mode", mode]
    try:
        weekly.main(argv, cortex=cortex)
    finally:
        shutil.rmtree(homes, ignore_errors=True)
    got, want = _body(open(out).read(), mode), _body(open(BANKED_S9).read(), None)
    diff = [i for i, (x, y) in enumerate(zip(got.split("\n"), want.split("\n"))) if x != y]
    ok = got == want
    return {"check": f"weekly s9 {mode or 'unset'}", "ok": ok, "out": out, "first_diff_lines": diff[:5],
            "lines": [len(got.split("\n")), len(want.split("\n"))]}


def _s200():
    from brain.experiments.erm_s0 import HOME_GLOB
    hs = [h for h in sorted(glob.glob(HOME_GLOB)) if "bstarB_s200/" in h + "/"]
    assert hs, f"no s200 home under {HOME_GLOB}"
    return hs[0]


def check_rr(cortex) -> dict:
    from brain import clock
    from brain.eval import life as L
    from brain.experiments.erm_s0 import paths_for
    from brain.experiments.ermr_0b import rows_equal
    home = _s200()
    life_p, banked_p = paths_for(home)
    res = json.load(open(life_p))
    L.use_split(res.get("split", "dev"))
    bank = json.load(open(banked_p))["arms"]["INTACT"]["rows"]
    night = max(n["night"] for n in res["nights"] if n.get("line", "trunk") == "trunk")
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in res["brain_kw"].items()}
    os.makedirs(WORK, exist_ok=True)
    work = tempfile.mkdtemp(prefix="rr_s200_", dir=WORK)
    cp = os.path.join(work, "h")
    shutil.copytree(home, cp)                     # the banked home is never opened
    qs = L.battery(res["seed"], night, res["ledger"])
    rows = {}
    try:
        for tag, extra in (("unset", {}), ("damp:1.0", {"expression_mode": "damp:1.0"})):
            sim = L.SimClock()
            clock.set(sim.now)
            w = tempfile.mkdtemp(prefix="arm_", dir=work)
            try:
                rows[tag] = L.probe(cp, cortex, night, ("intact",), qs, res["ledger"], sim, res["seed"],
                                    {**kw, **extra}, w)[0]["rows"]
            finally:
                clock.set(None)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    eq = {t: rows_equal(r, bank) for t, r in rows.items()}
    same = rows_equal(rows["unset"], rows["damp:1.0"])
    return {"check": "rr_s200 INTACT", "ok": all(v == len(bank) for v in eq.values()) and same == len(bank),
            "equal_banked": eq, "unset_vs_damp1": same, "n": len(bank)}


def check_calib(cortex) -> dict:
    from brain import clock
    from brain.brain import Brain
    from brain.experiments.erm_s0 import paths_for
    from brain.experiments.ermr_0b import calib_vs_s0
    home = _s200()
    life_p, _ = paths_for(home)
    res = json.load(open(life_p))
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in res["brain_kw"].items()}
    meta = json.load(open(os.path.join(home, "meta.json")))
    os.makedirs(WORK, exist_ok=True)
    work = tempfile.mkdtemp(prefix="calib_s200_", dir=WORK)
    cp = os.path.join(work, "h")
    shutil.copytree(home, cp)
    clock.set(lambda: meta["last_sleep"])
    try:
        b = Brain(cp, cortex=cortex, sleep_on_restart=False, lock=False, expression_mode="erm_r", **kw)
        c = b._erm
        b.release()
    finally:
        clock.set(None)
        shutil.rmtree(work, ignore_errors=True)
    v = calib_vs_s0(c, res["seed"])
    ok = v is not None and v["lengths"] > 0 and v["max_abs_diff"] is not None and v["max_abs_diff"] <= TOL_CALIB
    return {"check": "calib s200 vs Step 0a", "ok": ok, **(v or {}), "L_max": c["L_max"], "n_usable": c["n_usable"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("which", choices=("weekly", "rr", "calib", "all"))
    ap.add_argument("--mode", default=None, help="weekly only: an expression mode to compare against OFF (damp:1.0)")
    ap.add_argument("--out", default=None, help="JSON with every check's record")
    a = ap.parse_args(argv)
    from brain.cortex import Cortex, resolve_model
    cortex = Cortex(model_path=resolve_model("1.5b"), device="cuda")
    recs = []
    if a.which in ("weekly", "all"):
        recs.append(check_weekly(cortex, a.mode))
        if a.which == "all":
            recs.append(check_weekly(cortex, "damp:1.0"))
    if a.which in ("rr", "all"):
        recs.append(check_rr(cortex))
    if a.which in ("calib", "all"):
        recs.append(check_calib(cortex))
    for r in recs:
        print(f"{'PASS' if r['ok'] else 'FAIL'} {r['check']}: {r}", flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(recs, open(a.out, "w"), indent=1)
    return 0 if all(r["ok"] for r in recs) else 1


if __name__ == "__main__":
    sys.exit(main())
