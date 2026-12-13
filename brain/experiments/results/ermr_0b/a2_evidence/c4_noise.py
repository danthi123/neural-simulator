# (copied into the evidence dir; header lines added after the run, code below unchanged)
# Capability: Episodic recall
# Record: brain/research/2026-12-13-erm-r-plumbing-0b-prereg.md (Amendment A2 C4 FAIL on max |dR| 0.0153: noise vs code)
"""Per-entry dR of Step 0a's stored dream texts re-read now, vs the banked Step 0a reads: mode None brain (twice) and
mode erm_r brain; signed-diff distribution, exact-zero share, and the cortex's logit magnitude at the argmax token."""
import json, os, shutil, sys, tempfile
import numpy as np
sys.path.insert(0, os.getcwd())
from brain import clock, erm as ERM
from brain.brain import Brain
from brain.cortex import Cortex, resolve_model
from brain.experiments.erm_s0 import paths_for
from brain.experiments import ermr_gpu_checks as G
from brain.experiments.ermr_0b import s0_lengths
cx = Cortex(model_path=resolve_model("1.5b"), device="cuda")
home = G._s200(); life_p, _ = paths_for(home); res = json.load(open(life_p))
kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in res["brain_kw"].items()}
meta = json.load(open(os.path.join(home, "meta.json")))
h = json.load(open(f"brain/experiments/results/erm_s0/s{res['seed']}.json"))
Ls = s0_lengths(h); qs = [d.get("q") for d in h["dreams"]]
def run(mode):
    w = tempfile.mkdtemp(prefix="c4n_", dir=G.WORK); cp = os.path.join(w, "h"); shutil.copytree(home, cp)
    clock.set(lambda: meta["last_sleep"])
    try:
        extra = {} if mode is None else {"expression_mode": mode}
        b = Brain(cp, cortex=cx, sleep_on_restart=False, lock=False, **kw, **extra)
        r = ERM.read_cuts(b.cortex, b.base, qs, need_e=False, Ls=Ls); b.release(); return r
    finally:
        clock.set(None); shutil.rmtree(w, ignore_errors=True)
def diffs(r):
    out = []
    for L in Ls:
        v = r["by_L"].get(L); idx = r["idx"].get(L)
        if v is None or idx is None:
            continue
        for j, R in zip(idx, v["R"]):
            s0 = h["dreams"][j]["by_L"][str(L)]["R"]; out.append((L, j, R - s0, s0))
    return out
rep = {}
for name, mode in (("none_a", None), ("none_b", None), ("erm_r", "erm_r")):
    d = diffs(run(mode)); a = np.array([x[2] for x in d]); s0 = np.array([x[3] for x in d])
    rep[name] = {"n": len(a), "exact0": float((a == 0).mean()), "le1e-3": float((np.abs(a) <= 1e-3).mean()),
                 "mean_signed": float(a.mean()), "median_abs": float(np.median(np.abs(a))), "p99_abs": float(np.quantile(np.abs(a), .99)),
                 "max_abs": float(np.abs(a).max()), "corr_absdiff_vs_s0R": float(np.corrcoef(np.abs(a), s0)[0, 1]),
                 "worst": sorted(d, key=lambda x: -abs(x[2]))[:8]}
    print(name, {k: v for k, v in rep[name].items() if k != "worst"}, flush=True)
    rep[name + "_raw"] = d
na = np.array([x[2] for x in rep["none_a_raw"]]); nb = np.array([x[2] for x in rep["none_b_raw"]]); ne = np.array([x[2] for x in rep["erm_r_raw"]])
rep["none_a_vs_none_b_max"] = float(np.abs(na - nb).max()); rep["none_a_vs_erm_r_max"] = float(np.abs(na - ne).max())
print("within-today: none_a vs none_b max", rep["none_a_vs_none_b_max"], "| none_a vs erm_r max", rep["none_a_vs_erm_r_max"])
json.dump(rep, open("brain/experiments/results/ermr_0b/a2_evidence/c4_noise.json", "w"), indent=1, default=float)
