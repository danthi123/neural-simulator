"""Job-line generator for an EXPLORE round. CPU only.
  python _scratch_ll/mk_jobs.py TAG '{"my_switch": true}' [--seeds 42,102] [--ss seed,1] [--arms intact] [--aws] [--b0]
TAG names the lives (_ll_<TAG>_ss<ss>_s<seed>); outputs _scratch_ll/jobs_<TAG>.txt (gpu_queue add lines) or, with --aws,
_scratch_ll/aws_<TAG>.txt (brain_batch_run format: no spaces inside the JSON). --b0 adds the flag-OFF parity replicates.
Flag-OFF lives for an AWS compare: pass KW '{}' with TAG base (re-live the baseline on the same device)."""
import json, shlex, sys, os
a = sys.argv[1:]
tag, kw = a[0], json.loads(a[1])
opt = {"--seeds": "42,102", "--ss": "seed,1", "--arms": "intact"}
for i, x in enumerate(a):
    if x in opt: opt[x] = a[i + 1]
aws, b0 = "--aws" in a, "--b0" in a
WT = "/home/dant123/Projects/sim/_scratch/wt-mixday"; Q = "/home/dant123/Projects/sim"
M = "rwkv7-g1l-1.5b-20261031-ctx34304.pth"
lines = []
for s in map(int, opt["--seeds"].split(",")):
    for ss in [s if t == "seed" else int(t) for t in opt["--ss"].split(",")]:
        for nm, k in ([(tag, kw)] + ([("b0", {})] if b0 and ss == s else [])):
            name = f"_ll_{nm}_ss{ss}_s{s}"; bk = {"sleep_seed": ss, **k}
            if aws:
                lines.append(f"{name} brain.eval.life_weekly --seed {s} --model ../models/{M} --split dev --arms {opt['--arms']} "
                             f"--homes ../work/{name} --brain-kw {json.dumps(bk, separators=(',', ':'))}")
            else:
                cmd = (f"cd {WT} && bash {Q}/tools/memcap.sh 16 -- {Q}/.venv/bin/python -u -m brain.eval.life_weekly --device cuda "
                       f"--seed {s} --model 1.5b --split dev --arms {opt['--arms']} --homes brain_data/{name} "
                       f"--out _scratch_ll/lives/{name} --brain-kw {shlex.quote(json.dumps(bk))}")
                lines.append(f"bash {Q}/tools/gpu_queue.sh add {shlex.quote(cmd)}")
out = f"{WT}/_scratch_ll/{'aws' if aws else 'jobs'}_{tag}.txt"
open(out, "w").write("\n".join(lines) + "\n"); print(out, len(lines)); print("\n".join(lines))
