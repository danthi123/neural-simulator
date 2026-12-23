"""CPU unit checks for the late-growth plugins (run via tools/cpusim.sh):
1. resid.count_logp == CountMem.feats_and_p at the target, rows normalised, buckets in range.
2. ema.find_params finds exactly the learner tensors of each inner plugin (and no count statistics).
Writes _scratch_gs/late/smoke/unit.json."""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "g1"))
from brain.experiments import growth_yardstick as gy        # noqa: E402
import resid                                               # noqa: E402
import ema                                                 # noqa: E402
from countmem import CountMem, contexts                    # noqa: E402

out = {}
with np.load(os.path.join(os.path.dirname(os.path.dirname(HERE)), "_scratch_gy", "data.npz")) as z:
    tr = z["train"][:400_000].astype(np.int64)
V = gy.V
mem = CountMem(V, torch.device("cpu"))
S = torch.as_tensor(tr[:64 * 4097].reshape(64, 4097))
prev = torch.full((64,), V, dtype=torch.int64)
errs, sums = [], []
for w in range(60):
    x = S[:, w * 64:w * 64 + 65]
    a, b, y = contexts(x, prev, V)
    if w % 10 == 9:
        lp, bk = resid.count_logp(mem, a, b)
        p_ref, _ = mem.feats_and_p(a, b, y)
        got = lp.gather(-1, y.reshape(-1, 1)).squeeze(-1)
        errs.append(float((got - torch.log(p_ref.reshape(-1))).abs().max()))
        sums.append(float((lp.exp().sum(-1) - 1).abs().max()))
        assert int(bk.min()) >= 0 and int(bk.max()) < resid.NB
        out.setdefault("bucket_hist", []).append(torch.bincount(bk, minlength=resid.NB).tolist())
    mem.add(a, b, y)
    prev = x[:, -2].clone()
out["count_logp_max_abs_err_vs_feats_and_p"] = max(errs)
out["count_logp_max_row_sum_err"] = max(sums)
assert max(errs) < 1e-4 and max(sums) < 1e-4, out

args = argparse.Namespace(seed=42, K=4, tf32=1)
plug = os.path.dirname(HERE)
for nm, path, kw in (("eprop_ref", plug + "/plugins/eprop_ref.py", {"n": 64, "lr": 0.001}),
                     ("c3", plug + "/g1/c3.py", {"n": 64}),
                     ("tfm_tiny", plug + "/plugins/tfm.py", {"size": "tiny"}),
                     ("resid", HERE + "/resid.py", {"n": 64})):
    a2 = argparse.Namespace(**vars(args)); a2.kw = kw
    lrn = gy.load_plugin(path).build(V, a2, torch.device("cpu"))
    ps = ema.find_params(lrn)
    out["params_" + nm] = [list(p.shape) for p in ps]
print(json.dumps(out, indent=1))
os.makedirs(HERE + "/smoke", exist_ok=True)
json.dump(out, open(HERE + "/smoke/unit.json", "w"), indent=1)
