"""cae3 reply-expectation read (brain/act_read.py ActReader.reply_probs). Saves the cortex's next-token distribution after
'User: <turn>\\n\\nAssistant:' (birth base, raw cortex) for the rows cae2 reads TELL (not typed '?', s* < THETA2).
  --split dev : derivation rows (pilot1/2 tellings) + calibration rows (L-dev-03/04/05 no-'?' asks S1c, tellings S3c). NO test rows.
  --split test: S1t, S3t, S4 (generic). Run only after the dev calibration + code are committed.
Output npz (float16, git-ignored dir): brain_data/cae3/<split>.npz ; texts in <split>.json."""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument("--split", required=True, choices=["dev", "test"])
ap.add_argument("--device", default="cuda"); ap.add_argument("--model", default="1.5b"); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "brain_data", "cae3"))
a = ap.parse_args()
import sets as S
from brain.act_read import ActReader, THETA2
S0 = json.load(open(os.path.join(HERE, "step0_cae.json")))["rows"]
SV = {}
for k in S0:
    for r in S0[k]:
        SV.setdefault(r["text"], r["s"])
L = ["L-dev-03", "L-dev-04", "L-dev-05"]; P = ["pilot1", "pilot2"]
gate = lambda xs: [t for t in xs if not t.strip().endswith("?") and SV[t] < THETA2]
if a.split == "dev":
    ders = gate(S.told(P)); s1c = gate(S.noq(L)); s3c = gate(S.told(L))
    SETS = {"DER": ders, "S1c": s1c, "S3c": s3c}
else:
    SETS = {"S1t": gate(S.noq(S.TEST)), "S3t": gate(S.told(S.TEST)), "S4": gate([g["text"] for g in S.generic()])}
if a.limit:
    SETS = {k: v[:a.limit] for k, v in SETS.items()}
from brain.brain import BIRTH
from brain.cortex import Cortex, resolve_model
cx = Cortex(resolve_model(a.model), device=a.device); _, base = cx.read(BIRTH, None)
rd = ActReader(cx, base); t0 = time.time()
os.makedirs(a.out, exist_ok=True); arrs, meta = {}, {}
for k, xs in SETS.items():
    arrs[k] = np.stack([rd.reply_probs(t).numpy().astype(np.float16) for t in xs]) if xs else np.zeros((0, 1), np.float16)
    meta[k] = xs; print(k, len(xs), f"{time.time()-t0:.0f}s", flush=True)
np.savez_compressed(os.path.join(a.out, a.split + ".npz"), **arrs)
json.dump(meta, open(os.path.join(a.out, a.split + ".json"), "w"))
print("done", {k: len(v) for k, v in meta.items()})
