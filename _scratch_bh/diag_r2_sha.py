"""flags-off stream byte-identity vs the cached round-1 stream (CPU)."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, episodes as ep, bh_run
from brain.experiments import growth_yardstick as gy
D, fx, meta = gy.load(argparse.Namespace(data=os.path.join(bh_run.ROOT, "_scratch_gy", "data.npz"), max_tokens=16_000_000))
with np.load(os.path.join(bh_run.ROOT, "_scratch_gy", "data.npz")) as z: i2w = [str(w) for w in z["i2w"]]
voc = ep.build_vocab(i2w)
S, ev = ep.gen_stream(D["S"], voc, 42, bh_run.N_WIN_STREAM)
z = np.load(os.path.join(bh_run.HERE, "streams", "s42_r0.1_n4166.npz"))
print("flags-off == round-1 cache:", np.array_equal(S, z["S"]), all(np.array_equal(ev[k], z["ev_" + k]) for k in ev))
