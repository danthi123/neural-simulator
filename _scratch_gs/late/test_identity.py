"""In-process identity checks (CPU, via tools/cpusim.sh), stronger than the harness smoke (whose preq has one bin at
20k tokens): base and candidate learners are stepped on the SAME first W real stream windows; per-window training CE
and every raw parameter tensor are compared bitwise, then eval_mat on a held-out slice:
  g1c3_usage vs c3      : CE, params and eval all identical (logging only)
  ema(X) vs X           : CE + raw params identical (training untouched); ema eval != raw eval; ema's raw eval
                          (stats raw_heldout) == X eval; probe (raw) == X probe; fork has no EMA.
Writes _scratch_gs/late/smoke/identity.json.
    python _scratch_gs/late/test_identity.py [W]"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from brain.experiments import growth_yardstick as gy        # noqa: E402

W = int(sys.argv[1]) if len(sys.argv) > 1 else 12
G = os.path.dirname(HERE)
data = os.path.join(os.path.dirname(G), "_scratch_gy", "data.npz")
with np.load(data) as z:
    tr = z["train"]
    ho = z["heldout"][:64 * 400].reshape(64, 400).astype(np.int64)
L = (len(tr) - gy.CONTROL_TOKENS) // gy.B_STREAMS
S = torch.as_tensor(tr[:L * gy.B_STREAMS].reshape(gy.B_STREAMS, L)[:, :W * gy.T_WIN + 1].astype(np.int64))
del tr
i2w = [str(w) for w in np.load(data)["i2w"]]
fx = gy.facts(i2w)
P, cols = gy.probe_matrix(fx, ho)
dev = torch.device("cpu")
C3KW = {"n": 1024, "lr": 0.001, "wd": 0.05, "D2": 0.8, "D3": 0.8, "glr": 0.003}


def build(path, kw):
    a = argparse.Namespace(seed=42, K=4, tf32=1, kw=kw, plugin=path)
    return gy.load_plugin(path).build(gy.V, a, dev)


def params_of(lrn):
    import ema
    return ema.find_params(lrn.inner if hasattr(lrn, "emas") else lrn)


def run(lrn):
    ces = []
    for w in range(W):
        ces.append(float(lrn.step(S[:, w * gy.T_WIN:w * gy.T_WIN + gy.T_WIN + 1])))
    return ces


out = {"W": W, "mkl_cbwr": os.environ.get("MKL_CBWR")}
pairs = (("g1c3_usage", G + "/g1/c3.py", C3KW, HERE + "/g1c3_usage.py", C3KW),
         ("ema_g1c3", G + "/g1/c3.py", C3KW, HERE + "/ema.py", {"inner": G + "/g1/c3.py", "inner_kw": C3KW}),
         ("ema_eprop", G + "/plugins/eprop_ref.py", {"n": 1024, "lr": 0.001, "wd": 0.05}, HERE + "/ema.py",
          {"inner": G + "/plugins/eprop_ref.py", "inner_kw": {"n": 1024, "lr": 0.001, "wd": 0.05}}),
         ("ema_tfm_tiny", G + "/plugins/tfm.py", {"size": "tiny", "lr": 0.001}, HERE + "/ema.py",
          {"inner": G + "/plugins/tfm.py", "inner_kw": {"size": "tiny", "lr": 0.001}}))
for name, bp, bkw, cp, ckw in pairs:
    base = build(bp, bkw)
    ce_b = run(base)
    ev_b = base.eval_mat(ho, gy.SKIP)
    pr_b = base.probe(P, cols, fx)
    pb = [p.detach().clone() for p in params_of(base)]
    del base
    import gc; gc.collect()
    cand = build(cp, ckw)
    ce_c = run(cand)
    pc = params_of(cand)
    r = {"ce_identical": ce_b == ce_c, "ce_base": ce_b, "ce_cand": ce_c,
         "params_identical": len(pb) == len(pc) and all(torch.equal(a, b) for a, b in zip(pb, pc)),
         "eval_base": ev_b}
    ev_c = cand.eval_mat(ho, gy.SKIP)
    r["eval_cand"] = ev_c
    r["probe_identical"] = cand.probe(P, cols, fx) == pr_b
    st = cand.stats() if hasattr(cand, "stats") else {}
    r["params_still_identical_after_eval"] = all(torch.equal(a, b) for a, b in zip(pb, params_of(cand)))
    if name == "g1c3_usage":
        r["eval_identical"] = ev_c == ev_b
        r["usage"] = {k: v for k, v in st.items() if k.startswith(("use_", "util_"))}
    else:
        r["raw_heldout"] = st.get("raw_heldout")
        r["raw_equals_base"] = st.get("raw_heldout") == ev_b
        r["ema_differs_from_raw"] = ev_c != st.get("raw_heldout")
        r["side"] = {k: v for k, v in st.items() if k.startswith("heldout_ema_h")}
        r["ema_h_eff_tokens"] = st.get("ema_h_eff_tokens")
        fk = cand.fork()
        r["fork_has_no_ema"] = (not fk.active) and fk.emas == []
        r["ema_tensors"] = len(cand.params)
        del fk
    del cand
    gc.collect()
    out[name] = r
    print(name, json.dumps({k: v for k, v in r.items() if k not in ("ce_base", "ce_cand")}), flush=True)
os.makedirs(HERE + "/smoke", exist_ok=True)
json.dump(out, open(HERE + "/smoke/identity%s.json" % ("_cbwr" if os.environ.get("MKL_CBWR") else ""), "w"), indent=1)
