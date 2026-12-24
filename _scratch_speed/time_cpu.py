"""CPU timing old vs hoisted PlasticCortex forward+backward (0.1B tiny-shaped test cortex), run from the repo root."""
import time, torch, torch.nn.functional as F
from brain.plastic_cortex import PlasticCortex
from brain.tests.test_aew_s0 import _tiny, _base
p = _tiny()
ids = [(7 * i + 3) % 41 for i in range(48)]
def step():
    for q in p.parameters(): q.grad = None
    lg, _ = p(ids, _base()); F.cross_entropy(lg[:-1], torch.tensor(ids[1:])).backward()
for on in (False, True, False, True):
    PlasticCortex.hoist_tmix = on; step()
    t = time.perf_counter()
    for _ in range(30): step()
    print("hoist" if on else "orig ", round((time.perf_counter() - t) / 30 * 1e3, 1), "ms")
