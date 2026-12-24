"""Count aten ops (a proxy for CUDA kernel launches) of one PlasticCortex sleep-style forward+backward and of one
single-token speaking forward, on the 0.1B cortex on the CPU (device-independent op structure; L=12 -> scale x2 for 1.5B L=24).
Read-only on brain/; run: tools/cpusim.sh 4 -- .venv/bin/python _scratch_speed/count_ops.py"""
import sys, os, collections
sys.path.insert(0, os.getcwd())
import torch, torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity
from brain.cortex import Cortex
from brain.plastic_cortex import PlasticCortex

c = Cortex(device="cpu")
p = PlasticCortex(c, rank=8)
L = p.L
VIEW = {"aten::view", "aten::reshape", "aten::select", "aten::slice", "aten::t", "aten::transpose", "aten::unsqueeze",
        "aten::squeeze", "aten::expand", "aten::as_strided", "aten::permute", "aten::detach", "aten::alias", "aten::_unsafe_view",
        "aten::unbind", "aten::split", "aten::chunk", "aten::to", "aten::_to_copy_noop", "aten::contiguous", "aten::resolve_conj",
        "aten::resolve_neg", "aten::lift_fresh", "aten::empty", "aten::empty_like", "aten::empty_strided", "aten::result_type",
        "aten::is_same_size", "aten::numel", "aten::dim", "aten::size", "aten::stride", "aten::item", "aten::_local_scalar_dense"}
def count(fn):
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        fn()
    cnt = collections.Counter()
    for e in prof.events():
        if e.name.startswith("aten::") and e.name not in VIEW:
            cnt[e.name] += 1
    return cnt
base = [s.float() for s in c.model.forward([0], None)[1]] if False else p.zero_state()
for T in (36, 67):
    ids = list(range(100, 100 + T))
    def fwd():
        with torch.no_grad():
            p(ids, base)
    def fb():
        lg, _ = p(ids, base)
        loss = F.cross_entropy(lg[:-1], torch.tensor(ids[1:]))
        loss.backward()
    cf, cb = count(fwd), count(fb)
    print(f"T={T} L={L}: forward-only compute-aten-ops {sum(cf.values())}  forward+backward {sum(cb.values())}  "
          f"per token per layer (fwd) {sum(cf.values())/T/L:.1f}")
    print("  top fwd ops:", cf.most_common(8))
def one():
    with torch.no_grad():
        p([5], base)
c1 = count(one)
print("single-token plastic forward: ops", sum(c1.values()), "per layer", sum(c1.values())/L, c1.most_common(6))
def raw1():
    c.model.forward([5], None)
c2 = count(raw1)
print("single-token raw rwkv forward (JIT scripted, counted at python level only):", sum(c2.values()))
