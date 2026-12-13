# Capability: Episodic recall
# Record: brain/research/2026-12-13-erm-r-plumbing-0b-prereg.md (Amendment A2 evidence; header lines added after the run, code below unchanged)
"""C4 debug: recompute s200's erm_r calibration twice on this device and compare dreams + per-L R to Step 0a."""
import json, os, shutil, sys, tempfile
sys.path.insert(0, os.getcwd())
from brain import clock
from brain.brain import Brain
from brain.cortex import Cortex, resolve_model
from brain.experiments.erm_s0 import paths_for, matched
from brain.experiments import ermr_gpu_checks as G
cortex = Cortex(model_path=resolve_model("1.5b"), device="cuda")
home = G._s200()
life_p, _ = paths_for(home)
res = json.load(open(life_p))
kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in res["brain_kw"].items()}
meta = json.load(open(os.path.join(home, "meta.json")))
h = json.load(open(f"brain/experiments/results/erm_s0/s{res['seed']}.json"))
out = {"step0a": {"night_seed": h["night_seed"], "q": [d["q"] for d in h["dreams"]],
                  "nL": {L: len(matched(h["dreams"], int(L), key_e="R")[0]) for L in range(1, 20)}}}
for rep in (0, 1):
    work = tempfile.mkdtemp(prefix="calibdbg_", dir=G.WORK); cp = os.path.join(work, "h"); shutil.copytree(home, cp)
    clock.set(lambda: meta["last_sleep"])
    try:
        b = Brain(cp, cortex=cortex, sleep_on_restart=False, lock=False, expression_mode="erm_r", **kw)
        c = b._erm; b.release()
    finally:
        clock.set(None); shutil.rmtree(work, ignore_errors=True)
    q = [d["q"] for d in c["dreams"]]
    same_q = sum(a == b_ for a, b_ in zip(q, out["step0a"]["q"]))
    diffs = {}
    for L, v in c["by_L"].items():
        dR = matched(h["dreams"], int(L), key_e="R")[0]
        diffs[int(L)] = {"calib_n": len(v["R"]), "s0_n": len(dR),
                         "maxdiff": max(abs(x - y) for x, y in zip(dR, v["R"])) if dR and len(dR) == len(v["R"]) else None}
    out[f"rep{rep}"] = {"night_seed": c["night_seed"], "same_q_as_s0": same_q, "n": len(q), "q": q, "drops": c["drops"],
                        "n_usable": c["n_usable"], "by_L": diffs}
    print(rep, "night", c["night_seed"], "same_q", same_q, "/", len(q), {L: (d["calib_n"], d["s0_n"], d["maxdiff"]) for L, d in diffs.items()}, flush=True)
out["rep_q_equal"] = out["rep0"]["q"] == out["rep1"]["q"]
print("reps identical dreams:", out["rep_q_equal"])
json.dump(out, open("_scratch/ermr/calib_debug.json", "w"), indent=1)
