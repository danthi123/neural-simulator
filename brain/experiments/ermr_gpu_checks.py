# Capability: Episodic recall
# Record: brain/research/2026-12-11-next-arc-design-round.md section 6 tests (1)-(2) on the 1.5B;
#   brain/research/2026-12-13-erm-r-plumbing-0b-prereg.md
# Expected-fail: none (identity checks of the switch on the real 1.5B; GPU only, NOT run on the CPU)
"""The 1.5B identity checks of Brain(expression_mode) that the CPU tests (brain/tests/test_expression_mode.py, 0.1B)
cannot make. Run BEFORE the 0b homes; any FAIL stops 0b. Plumbing checks compare two arms run in THIS job on THIS device;
"vs banked" checks compare to files banked earlier (same host, dant123-wk) and test the unset path against the code that
banked them (design section 6 test 1; a FAIL there is either a code or a device difference and stops 0b too, since the
0b control C3 would VOID every home).

  weekly  s9 weekly (--shared-sleep --seed 9, the 12-08 OFF command): (1) unset vs the banked
          brain/eval/transcripts/2026-12-08-1.5b-cuda-s9-off.md byte for byte below its date line; (2) plumbing:
          --mode (default damp:1.0) vs the on-device unset transcript once the " _[g 1.000]_" turn notes and the
          header's "; expression mode damp:1.0" are removed (session 2 runs with the gain multiply at 1.0); its match
          to the banked file is reported.
  rr      the s200 home's battery through ermr_0b.probe_arm (rho_reply_probe's INTACT path) on a disk copy, arms unset,
          damp:1.0, damp:0.0 and off@site: (1) plumbing: damp:1.0 = unset and damp:0.0 = off@site, 20/20 each (the 0b
          controls C1 and C2); (2) unset = banked rr_s200 INTACT 20/20 (C3).
  calib   C4 (prereg Amendments A2 + A3; runs FIRST, its re-read on the process's first Brain) on a disk copy of the s200 home calibrated in erm_r mode: Step 0a's STORED dream
          texts (brain/experiments/results/erm_s0/s200.json dreams[].q) cut, re-encoded and read here at every length
          Step 0a read: same night seed, identical usable dream indices per length, max |dR| <= 1e-3 over the shared
          entries (ermr_0b.calib_vs_s0). The live calibration's per-L counts and F_R quantiles are reports only (GPU
          fp16 dream sampling is not reproducible across processes: A1's regenerate-and-compare could never pass).

  hil     (HIL 0b, 2026-12-13-hil-0b-prereg.md; no calib) weekly, then rr with two more arms hil:1.0:1.0 and
          hil:0.0:0.0: hil:1.0:1.0 = unset and hil:0.0:0.0 = off@site, 20/20 each ("rr_s200 hil plumbing").
  gate    (CPU, no model) exit 0 only if the given record files together hold a PASS of every required check
          (REQUIRED below; calib with rule A2) and every record's code stamp still matches the files on disk. Each
          record is stamped with git HEAD and the sha256 of every brain/ module the checking process had loaded, so a
          pass from older code (incl. the unstamped A1-era GPU_CHECKS.json) never gates later edits.

Commands (GPU free; from the worktree; ~10 GPU-min weekly, ~3 rr, ~5 calib):
    cd /home/dant123/Projects/sim/_scratch/wt-mixday
    bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && \
      bash /home/dant123/Projects/sim/tools/memcap.sh 14 -- /home/dant123/Projects/sim/.venv/bin/python -u -m \
      brain.experiments.ermr_gpu_checks all --out brain/experiments/results/ermr_0b/GPU_CHECKS_A2.json'
    (or one at a time: ... ermr_gpu_checks weekly [--mode damp:1.0] | rr | calib --out <file>; C4 alone:
     ... ermr_gpu_checks calib --out brain/experiments/results/ermr_0b/GPU_CHECKS_C4.json)
    /home/dant123/Projects/sim/.venv/bin/python -m brain.experiments.ermr_gpu_checks gate \
      --checks brain/experiments/results/ermr_0b/GPU_CHECKS_A2.json      (the 0b gate; several files allowed)
    HIL 0b: ... ermr_gpu_checks hil --out brain/experiments/results/hil_0b/GPU_CHECKS.json, then
      ... ermr_gpu_checks gate --require hil --checks brain/experiments/results/hil_0b/GPU_CHECKS.json
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.path.join(ROOT, "_scratch", "ermr", "gpu_checks")    # on disk (/tmp is RAM)
BANKED_S9 = os.path.join(ROOT, "brain", "eval", "transcripts", "2026-12-08-1.5b-cuda-s9-off.md")


def _body(text: str, mode: str | None) -> str:
    """The transcript below its date line; with a mode, its notes removed (the comparison against the OFF transcript)."""
    lines = text.split("\n")[1:]
    out = "\n".join(lines)
    if mode is not None:
        out = re.sub(r" _\[g (?:[0-9.]+|-)\]_", "", out).replace(f"; expression mode {mode}", "")
    return out


def _weekly(cortex, mode=None) -> str:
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
    return out


def _cmp(got: str, want: str) -> dict:
    diff = [i for i, (x, y) in enumerate(zip(got.split("\n"), want.split("\n"))) if x != y]
    return {"ok": got == want, "first_diff_lines": diff[:5], "lines": [len(got.split("\n")), len(want.split("\n"))]}


def check_weekly(cortex, mode="damp:1.0") -> list:
    """[unset vs banked, mode vs on-device unset (plumbing; its banked match reported)]."""
    f_un = _weekly(cortex, None)
    un, banked = _body(open(f_un).read(), None), _body(open(BANKED_S9).read(), None)
    recs = [{"check": "weekly s9 unset vs banked (test 1)", "out": f_un, **_cmp(un, banked)}]
    f_m = _weekly(cortex, mode)
    got = _body(open(f_m).read(), mode)
    recs.append({"check": f"weekly s9 {mode} vs on-device unset (plumbing)", "out": f_m, **_cmp(got, un),
                 "vs_banked_report": _cmp(got, banked)["ok"]})
    return recs


def _s200():
    from brain.experiments.erm_s0 import HOME_GLOB
    hs = [h for h in sorted(glob.glob(HOME_GLOB)) if "bstarB_s200/" in h + "/"]
    assert hs, f"no s200 home under {HOME_GLOB}"
    return hs[0]


def check_rr(cortex, hil: bool = False) -> list:
    from brain.eval import life as L
    from brain.experiments.erm_s0 import paths_for
    from brain.experiments.ermr_0b import probe_arm, rows_equal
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
        for arm in ("unset", "damp:1.0", "damp:0.0", "off@site") + (HIL_ARMS if hil else ()):
            rows[arm] = probe_arm(cp, cortex, night, qs, res["ledger"], res["seed"], kw, arm, work)[0]
    finally:
        shutil.rmtree(work, ignore_errors=True)
    n = len(bank)
    c1, c2 = rows_equal(rows["damp:1.0"], rows["unset"]), rows_equal(rows["damp:0.0"], rows["off@site"])
    c3 = rows_equal(rows["unset"], bank)
    out = [{"check": "rr_s200 plumbing: damp:1.0 = unset, damp:0.0 = off@site (C1, C2)", "ok": c1 == n and c2 == n,
            "c1": c1, "c2": c2, "n": n, "damp1_vs_banked_report": rows_equal(rows["damp:1.0"], bank)},
           {"check": "rr_s200 unset = banked INTACT (C3, test 1)", "ok": c3 == n, "c3": c3, "n": n}]
    if hil:   # HIL (2026-12-13-hil-0b-prereg.md): gain 1 on both branches is the switch off; gain 0 is off@site
        h1, h0 = rows_equal(rows[HIL_ARMS[0]], rows["unset"]), rows_equal(rows[HIL_ARMS[1]], rows["off@site"])
        out.append({"check": "rr_s200 hil plumbing: hil:1.0:1.0 = unset, hil:0.0:0.0 = off@site", "ok": h1 == n and h0 == n,
                    "h1": h1, "h0": h0, "n": n})
    return out


HIL_ARMS = ("hil:1.0:1.0", "hil:0.0:0.0")


def check_calib(cortex) -> dict:
    from brain import clock
    from brain.brain import Brain
    from brain.experiments.erm_s0 import paths_for
    from brain.experiments.ermr_0b import c4_from, calib_ok, free_gpu, reread_s0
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
        b0 = Brain(cp, cortex=cortex, sleep_on_restart=False, lock=False, **kw)   # A3: the process's first Brain
        try:
            pre = reread_s0(b0.cortex, b0.base, res["seed"])
        finally:
            b0.release()
            del b0
            free_gpu()
        b = Brain(cp, cortex=cortex, sleep_on_restart=False, lock=False, expression_mode="erm_r", **kw)
        c = b._erm
        v = c4_from(pre, c)
        b.release()
        del b
        free_gpu()
    finally:
        clock.set(None)
        shutil.rmtree(work, ignore_errors=True)
    ok = calib_ok(v)
    return {"check": "calib s200: Step 0a stored dream texts re-read (C4, Amendments A2 + A3)", "ok": ok, **(v or {}),
            "L_max": c["L_max"], "n_usable": c["n_usable"], "live_drops": c["drops"]}


# The 0b gate: one PASS of each (a check name starts with the prefix; calib must carry rule "A2").
REQUIRED = ("weekly s9 unset vs banked", "weekly s9 damp:1.0 vs on-device unset", "rr_s200 plumbing",
            "rr_s200 unset = banked INTACT", "calib s200: Step 0a stored dream texts")
# The HIL 0b gate (2026-12-13-hil-0b-prereg.md): no calibration (C4 not needed), plus the hil plumbing check.
REQUIRED_HIL = ("weekly s9 unset vs banked", "weekly s9 damp:1.0 vs on-device unset", "rr_s200 plumbing",
                "rr_s200 unset = banked INTACT", "rr_s200 hil plumbing")


def _sha(path: str) -> str | None:
    try:
        return hashlib.sha256(open(path, "rb").read()).hexdigest()
    except OSError:
        return None


def code_stamp() -> dict:
    """git HEAD + sha256 of every brain/ module loaded in this process (the code the checks exercised)."""
    import subprocess
    files = {}
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if f and os.path.abspath(f).startswith(os.path.join(ROOT, "brain") + os.sep) and f.endswith(".py"):
            rel = os.path.relpath(os.path.abspath(f), ROOT)
            files[rel] = _sha(os.path.join(ROOT, rel))
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        head = None
    return {"git_head": head, "files": dict(sorted(files.items()))}


def stale_files(stamp) -> list:
    """Stamped files whose content changed (or that vanished) since the record was written; no stamp = stale."""
    if not isinstance(stamp, dict) or not stamp.get("files"):
        return ["<no code stamp>"]
    return [f for f, h in stamp["files"].items() if _sha(os.path.join(ROOT, f)) != h]


def gate(paths: list, required=REQUIRED) -> tuple:
    """(ok, lines): every required check has a PASS record, every record given passes with a fresh stamp."""
    recs, lines = [], []
    for p in paths:
        try:
            recs += [(p, r) for r in json.load(open(p))]
        except Exception as e:                    # noqa: BLE001 (a missing / broken file fails the gate)
            lines.append(f"FAIL {p}: unreadable ({e})")
            return False, lines
    ok = True
    for p, r in recs:
        st = stale_files(r.get("code"))
        good = bool(r.get("ok")) and not st and (not r.get("check", "").startswith("calib") or r.get("rule") == "A2")
        ok &= good
        lines.append(f"{'ok  ' if good else 'FAIL'} {os.path.basename(p)}: {r.get('check')}"
                     + ("" if not st else f" (stale: {', '.join(st[:5])})"))
    for req in required:
        if not any(r.get("check", "").startswith(req) for _, r in recs):
            ok = False
            lines.append(f"FAIL missing: {req}")
    return ok, lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("which", choices=("weekly", "rr", "calib", "all", "hil", "gate"))
    ap.add_argument("--require", choices=("ermr", "hil"), default="ermr", help="gate only: the check set (ermr = "
                    "REQUIRED, the erm_r 0b gate; hil = REQUIRED_HIL, the HIL 0b gate)")
    ap.add_argument("--mode", default=None, help="weekly only: the mode compared against the on-device unset run "
                    "(default damp:1.0)")
    ap.add_argument("--out", default=None, help="JSON with every check's record")
    ap.add_argument("--checks", nargs="+", default=None, help="gate only: the record files to read")
    a = ap.parse_args(argv)
    if a.which == "gate":
        ok, lines = gate(a.checks or [], REQUIRED_HIL if a.require == "hil" else REQUIRED)
        print("\n".join(lines) + f"\nermr_gpu_checks gate: {'PASS' if ok else 'FAIL'}", flush=True)
        return 0 if ok else 1
    from brain.cortex import Cortex, resolve_model
    cortex = Cortex(model_path=resolve_model("1.5b"), device="cuda")
    recs = []
    if a.which in ("calib", "all"):   # Amendment A3: first, so its re-read runs on the process's first Brain
        recs.append(check_calib(cortex))
    if a.which in ("weekly", "all", "hil"):
        recs += check_weekly(cortex, a.mode or "damp:1.0")
    if a.which in ("rr", "all", "hil"):
        recs += check_rr(cortex, hil=a.which == "hil")
    stamp = code_stamp()
    for r in recs:
        r["code"] = stamp
        print(f"{'PASS' if r['ok'] else 'FAIL'} {r['check']}: {r}", flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(recs, open(a.out, "w"), indent=1)
    return 0 if all(r["ok"] for r in recs) else 1


if __name__ == "__main__":
    sys.exit(main())
