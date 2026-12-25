# Capability: Lifelong learning
# Record: _scratch_tu/D3_BARS.md section B (gate B0)
# Expected-fail: none (a one-minute equivalence read: reader run as adapters vs the same reader merged into the frozen cortex)
"""B0 gate: on the real 1.5B cortex (fp16 on cuda, the lived runs' precision) the reader merged into the frozen weights speaks like the reader run
as adapters (D2's way): per-position KL(adapters || merged), top-1 agreement, on D2 dev-style dialogues. Writes <out>.json (host-stamped).

  python _scratch_tu/merge_equiv.py --model 1.5b --device cuda --reader brain_data/_tu_reader_g1l15 --out _scratch_tu/res/d3b_merge_equiv_g1l15
"""
import argparse
import json
import os
import socket
import subprocess
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from brain import reader_merge as RM  # noqa: E402
from brain.cortex import Cortex, resolve_model  # noqa: E402
from brain.plastic_cortex import PlasticCortex  # noqa: E402

TEXTS = [
    "User: Hi, I'm training to be a driving instructor, my first student is next week.\n\nAssistant: That sounds exciting.\n\nUser: I keep forgetting to charge my phone.\n\nAssistant:",
    "User: My brother lives in Leeds and has two cats.\n\nAssistant: Good to know.\n\nUser: What should I cook this weekend?\n\nAssistant:",
    "User: I'm allergic to peanuts.\n\nAssistant: Noted.\n\nUser: Can you suggest a snack for the train?\n\nAssistant:",
    "User: What's your name?\n\nAssistant:",
    "User: Tell me something about the history of bridges.\n\nAssistant:",
    "User: I work night shifts at a hospital.\n\nAssistant: I see.\n\nUser: Any tips for sleeping better?\n\nAssistant:",
]

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="1.5b")
ap.add_argument("--device", default="cuda")
ap.add_argument("--cuda-precision", choices=("fp16", "fp32"), default="fp16")
ap.add_argument("--reader", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
cx = Cortex(model_path=resolve_model(a.model), device=a.device, cuda_precision=a.cuda_precision)
blob = RM.load_blob(a.reader)
pl = PlasticCortex(cx, rank=int(blob["rank"]))          # frozen z (fp32 copy of the cortex's own weights) + the reader in the adapter slots
pl.load_state_dict({k: v.to(pl.z["emb.weight"].device) for k, v in blob["adapters"].items()})
rows = []
with torch.no_grad():
    ref = []
    for t in TEXTS:
        ids = cx.pipe.encode(t)
        ref.append(F.log_softmax(pl(ids)[0].float(), -1).cpu())
    pl.enabled = False
    off = [F.log_softmax(pl(cx.pipe.encode(t))[0].float(), -1).cpu() for t in TEXTS]   # pretrained cortex, for scale
    rec = RM.merge(cx, a.reader)
    for t, lp, lo in zip(TEXTS, ref, off):
        lg, _ = cx.model.forward(cx.pipe.encode(t), None, full_output=True)
        lm = F.log_softmax(lg.float(), -1).cpu()
        kl = F.kl_div(lm, lp, log_target=True, reduction="none").sum(-1)      # KL(adapters || merged) per position
        kl0 = F.kl_div(lo, lp, log_target=True, reduction="none").sum(-1)     # KL(adapters || pretrained): the reader's own size
        rows.append({"n": int(kl.numel()), "kl_mean": float(kl.mean()), "kl_max": float(kl.max()), "reader_kl_mean": float(kl0.mean()),
                     "top1": float((lm.argmax(-1) == lp.argmax(-1)).float().mean())})
res = {"rows": rows, "merge": {k: rec[k] for k in ("sha256", "rank", "layers", "lost_max", "lost_mean", "dtype")},
       "kl_mean": sum(r["kl_mean"] * r["n"] for r in rows) / sum(r["n"] for r in rows),
       "reader_kl_mean": sum(r["reader_kl_mean"] * r["n"] for r in rows) / sum(r["n"] for r in rows),
       "top1": sum(r["top1"] * r["n"] for r in rows) / sum(r["n"] for r in rows),
       "host": socket.gethostname(), "commit": subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
       "gpu": torch.cuda.get_device_name(0) if a.device == "cuda" else None, "cortex": getattr(cx, "model_name", None), "strategy": cx.strategy}
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(res, open(a.out + ".json", "w"), indent=1)
print(json.dumps({k: res[k] for k in ("kl_mean", "reader_kl_mean", "top1", "host")}))
