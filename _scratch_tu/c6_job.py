# Capability: Lifelong learning
# Record: _scratch_tu/C6_BARS.md (bars committed before any run)
# Expected-fail: none (orchestrator only: trains one reader for seed S, then C1 base and reader arms on the dev lives; same commands as _scratch_tu/d3a_run.sh)
"""C6 per-seed job (one AWS job per seed). Same recipe as d3a_run.sh: train_reader.py --seed S, then run_arms.py --mode c1 --twins --cps 7,14
for base and reader on L-dev-03/04/05, eval seed = S. On AWS it is uploaded as ~/brainv2/code/brain/c6_job.py and run by tools/brain_batch_run.sh
(`python -m brain.c6_job --seed S --device cuda --out <results>/<name>.json`); cwd = ~/brainv2/code. Resumable: finished outputs are skipped.
Local smoke: python _scratch_tu/c6_job.py --seed 43 --model 0.1b --device cpu --smoke --limit 2 --out <dir>/c6_smoke.json
"""
import argparse, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

KW = {"sleep_steps": 480, "sleep_lr": 0.0005, "sleep_kl_weight": 3.0, "adapter_rank": 8}
LIVES = ["L-dev-03", "L-dev-04", "L-dev-05"]

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--model", default="../models/rwkv7-g1l-1.5b-20261031-ctx34304.pth")
ap.add_argument("--device", default="cpu")
ap.add_argument("--par", type=int, default=2, help="concurrent C1 runs after training")
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()

S = a.seed
base_dir = os.path.join(os.path.dirname(os.path.abspath(a.out)), f"c6_s{S}")
os.makedirs(base_dir, exist_ok=True)
env = dict(os.environ, PYTHONPATH=".")
rdir = f"brain_data/_tu_reader_g1l15_s{S}"
t0 = time.time()
print(f"[c6] seed {S} host {os.uname().nodename} start {time.strftime('%F %T')}", flush=True)

if not os.path.exists(f"{rdir}/cortex_adapters.pt"):
    cmd = [sys.executable, "-u", "_scratch_tu/train_reader.py", "--model", a.model, "--device", a.device, "--seed", str(S), "--out", rdir]
    if a.smoke:
        cmd.append("--smoke")
    with open(f"{base_dir}/train_reader_s{S}.log", "w") as lg:
        rc = subprocess.call(cmd, stdout=lg, stderr=subprocess.STDOUT, env=env)
    if rc != 0:
        print(f"[c6] reader training FAILED rc {rc}", flush=True); sys.exit(1)
for fn in ("train_log.json", "cortex_adapters.pt"):
    subprocess.call(["cp", f"{rdir}/{fn}", f"{base_dir}/reader_s{S}_{fn}"])
print(f"[c6] reader trained {time.time()-t0:.0f}s", flush=True)

def run(task):
    life, tag, reader = task
    out = f"{base_dir}/{life}_c1_{tag}_s{S}"
    if os.path.exists(out + ".json"):
        return task, 0
    cmd = [sys.executable, "-u", "_scratch_uc/run_arms.py", "--mode", "c1", "--life", f"_scratch_data/lives/{life}.json", "--model", a.model,
           "--device", a.device, "--seed", str(S), "--cps", "7,14", "--twins", "--brain-kw", json.dumps(KW), "--arm-suffix", f"@{tag}",
           "--out", out]
    if reader:
        cmd += ["--reader", rdir]
    if a.limit:
        cmd += ["--limit", str(a.limit)]
    with open(out + ".log", "w") as lg:
        rc = subprocess.call(cmd, stdout=lg, stderr=subprocess.STDOUT, env=env)
    print(f"[c6] {life} {tag} rc {rc} {time.time()-t0:.0f}s", flush=True)
    return task, rc

tasks = [(l, "g1l_base", False) for l in LIVES] + [(l, f"g1l_r{S}", True) for l in LIVES]
tasks = [t for pair in zip(tasks[:3], tasks[3:]) for t in pair]   # interleave base/reader so concurrent runs are one of each
with ThreadPoolExecutor(max_workers=max(1, a.par)) as ex:
    res = list(ex.map(run, tasks))
bad = [t for t, rc in res if rc != 0]
summary = {"seed": S, "model": a.model, "device": a.device, "smoke": a.smoke, "limit": a.limit, "seconds": time.time() - t0,
           "failed": [list(t) for t in bad], "outputs": sorted(f for f in os.listdir(base_dir) if f.endswith(".json"))}
if bad:
    print(f"[c6] FAILED arms: {bad}", flush=True); sys.exit(2)
json.dump(summary, open(a.out, "w"), indent=1)
print(f"[c6] seed {S} done {time.time()-t0:.0f}s", flush=True)
