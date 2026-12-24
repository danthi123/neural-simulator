import sys, os, time
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "_scratch_speed"))
import torch, torch.nn.functional as F
torch.set_num_threads(3)
from brain.cortex import Cortex
from brain import plastic_cortex as PC
import hoist_tmix as H
c = Cortex(device="cpu"); p = PC.PlasticCortex(c, rank=8); base = p.zero_state()
ids = list(range(100, 136)); tgt = torch.tensor(ids[1:])
def step():
    for q in p.parameters(): q.grad = None
    lg, _ = p(ids, base); F.cross_entropy(lg[:-1], tgt).backward()
for name, inst in (("original", H.uninstall), ("hoisted+unbind", H.install), ("original", H.uninstall), ("hoisted+unbind", H.install)):
    inst(); step(); t = time.perf_counter()
    for _ in range(5): step()
    print(f"{name}: {(time.perf_counter()-t)/5*1e3:.0f} ms per fwd+bwd (CPU, 0.1B, T=36, 3 threads)")
