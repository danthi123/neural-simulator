"""aws_brain_batch job lines for brain.eval.life_long (CPU only; no AWS call).

  python3 _scratch_data/mk_life_jobs.py --lives pilot1,L-dev-03 --seeds 42 --arms intact,hippocampus-off,consolidated-off,both-off \
      --kw '{"my_switch":true}' --tag mine [--max-days N] [--out FILE] [--no-off]

Output: FILE (default _scratch_data/aws_jobs_<tag>.txt) with, for every (life, seed): one flag-ON line (kw merged over {})
and, unless --no-off, the matching flag-OFF line (kw {}) on the SAME instance family (AWS lives are never compared with
3090 lives). Arms are probe-time lesions on frozen copies of ONE lived trunk, so all arms of a life/seed are ONE job
(intact trunk is lived once). Also stages copies of the needed lives in _scratch_data/lives/_aws_stage/ (git-ignored) and
prints the env to launch with. Lives are never committed. A test life must be frozen in brain/eval/life_written.sha256
(committed, ships with brain/) or life_long refuses it on the instance.
"""
import argparse, json, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
LIVES = os.path.join(HERE, "lives")
STAGE = os.path.join(LIVES, "_aws_stage")
MODEL = "rwkv7-g1l-1.5b-20261031-ctx34304.pth"
ARMS = ("intact", "hippocampus-off", "consolidated-off", "both-off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lives", required=True, help="comma list of life file stems in _scratch_data/lives (pilot1, L-dev-03, ...)")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--kw", default="{}", help="Brain kw JSON of the flag-ON arm ({} = baseline only)")
    ap.add_argument("--tag", default="on")
    ap.add_argument("--no-off", action="store_true", help="omit the matching flag-OFF lines (baseline already queued)")
    ap.add_argument("--max-days", type=int, default=None)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    arms = [x for x in a.arms.split(",") if x]
    bad = [x for x in arms if x not in ARMS]
    if bad:
        sys.exit(f"unknown arm(s) {bad}")
    kw = json.loads(a.kw)
    lives = [x for x in a.lives.split(",") if x]
    os.makedirs(STAGE, exist_ok=True)
    for l in lives:
        src = os.path.join(LIVES, l + ".json")
        if not os.path.isfile(src):
            sys.exit(f"missing {src}")
        shutil.copy2(src, os.path.join(STAGE, l + ".json"))
    variants = ([] if not kw else [(a.tag, kw)]) + ([] if a.no_off and kw else [("base", {})])
    if not kw and not variants:
        sys.exit("nothing to emit")
    lines = []
    for l in lives:
        for s in (int(x) for x in a.seeds.split(",")):
            for nm, k in variants:
                name = f"_lf_{l}_s{s}_{nm}" + (f"_d{a.max_days}" if a.max_days else "")
                ln = (f"{name} brain.eval.life_long --life ../lives/{l}.json --seed {s} --model ../models/{a.model} "
                      f"--arms {','.join(arms)} --homes ../work/{name}")
                if a.max_days:
                    ln += f" --max-days {a.max_days}"
                if k:
                    ln += " --brain-kw " + json.dumps(k, separators=(",", ":"))
                lines.append(ln)
    out = a.out or os.path.join(HERE, f"aws_jobs_{a.tag}.txt")
    open(out, "w").write("\n".join(lines) + "\n")
    print(f"wrote {out} ({len(lines)} jobs); staged {len(lives)} lives in {STAGE}")
    print(f'launch env: AWS_BRAIN_UPLOAD="{STAGE}/=>lives/" AWS_BRAIN_STATE=research/queue/.aws_brain_lives '
          f'AWS_BRAIN_ENV="BRAIN_CODE_COMMIT=$(git rev-parse HEAD) BRAIN_CODE_CLEAN=1" AWS_BRAIN_AMI_RECORD=1')


if __name__ == "__main__":
    main()
