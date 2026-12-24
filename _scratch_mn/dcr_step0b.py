"""DCR Step 0b (12-24): the registered matched norms 490/245 are UNREACHABLE for DCR (norm floor 531 when every d>0 component is
removed: _scratch_mn/dcr_step0.json). So the matched-norm control moves to what DCR can reach: kappa = 1 (pre-registered, norm
~593) and kappa = 10 (norm ~541), each against the UNIFORM B-cut at the same norm (gain = norm / 979.15), both on the same
H (hippocampus-off) and V1 ('?' intact) arms, plus the continuous key gain / held-out KL read. Reads tags from dcr_step0.json."""
import json, os, shutil, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
import dcr_step0 as S0
import probe_collapse as PC
from brain import clock
from brain.eval import life, life_long as LL

OUT = "_scratch_mn/dcr_step0b.json"


def main():
    from brain.cortex import Cortex, resolve_model
    A = json.load(open(S0.OUT))
    D = torch.tensor(A["d"]).reshape(-1, 8); R = torch.tensor(A["r"]).reshape(-1, 8); SG = torch.tensor(A["sigma"]).reshape(-1, 8)
    eps = A["separability"]["eps"]
    cortex = Cortex(model_path=resolve_model("1.5b"), device="cuda", cuda_precision="fp16")
    L = LL.load_life(PC.LIFE)
    qs = LL.questions(L, PC.CP, PC.SEED, 0)
    ctx = LL.probe_ctx(L, qs, PC.CP)
    sim = life.SimClock(); clock.set(sim.now)
    res = {"arms": [], "probe": [], "reads": [], "norm_day40": A["norm_day40"]}
    kw = {"sleep_seed": PC.SEED}
    t0 = time.time()
    for tag, kappa in (("k1", 1.0), ("k10", 10.0)):
        g = S0.g_of(D, R, kappa, eps)
        nrm = S0.norm_of(SG, g)
        ugain = nrm / A["norm_day40"]
        res["arms"].append({"tag": tag, "kappa": kappa, "norm": nrm, "uniform_gain": ugain, "n_cut": int((g < 0.999).sum())})
        dt = S0.make_dcr_trunk(tag, g, PC.TRUNK, cortex, sim)
        ut = PC.variant_trunk(f"U_{tag}", gain=ugain)
        for kind, trunk in (("dcr", dt), ("uniform", ut)):
            name = f"{kind}_{tag}"
            res["reads"].append({"kind": kind, "tag": tag, **S0.read_variant(name, trunk, cortex, sim, qs, ctx)})
            for nm, h_off, qm in ((f"H_{name}", True, False), (f"V1_{name}", False, True)):
                res["probe"].append({"kind": kind, "tag": tag, **PC.run_variant(nm, trunk, cortex, qs, ctx, sim, kw, h_off, qmark=qm)})
            S0.save_to(OUT, res)
            shutil.rmtree(trunk, ignore_errors=True)
    res["seconds"] = round(time.time() - t0, 1)
    S0.save_to(OUT, res)
    print("done", flush=True)


if __name__ == "__main__":
    main()
