"""GPU proof + timing for S2 (hoisted/unbind _tmix). QUEUE IT (3090, 1.5B, ~3 min, ~12 GB host RAM):
  bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u _scratch_speed/prove_exact_gpu.py > _scratch_speed/prove_exact_gpu.out 2>&1'
Read-only on brain/. Prints: (1) forward logits / state / adapter-grad bit-equality original vs hoisted on one 36-token sequence with
non-zero adapters; (2) ms per sleep step (episode + keep text, fwd+bwd) for both; (3) end to end: brain.sleep.sleep() 24 steps
from identical init, per-step losses equal and sha256 of the adapters equal; (4) peak VRAM. PASS line = EXACT proven on this GPU."""
import sys, os, time, hashlib
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "_scratch_speed"))
import torch, torch.nn.functional as F
from brain.cortex import Cortex, resolve_model
from brain import plastic_cortex as PC
from brain.sleep import sleep
from brain.brain import ORDINARY
import hoist_tmix as H

c = Cortex(model_path=resolve_model("1.5b"), device="cuda")
dev = "cuda"
def fresh(seed=0):
    torch.manual_seed(seed)
    return PC.PlasticCortex(c, rank=8)
def sha(p):
    h = hashlib.sha256()
    for n, q in sorted(p.named_parameters()):
        h.update(q.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()
ids = c.pipe.encode("User: I sold the Volvo last week; now I drive a green Fiat.\n\nAssistant: Nice, a green Fiat.\n\n")
gen = c.pipe.encode(ORDINARY[0])
res = {}
for name, inst in (("original", H.uninstall), ("hoisted", H.install), ("original", H.uninstall), ("hoisted", H.install)):
    inst()
    p = fresh()
    with torch.no_grad():
        for d in (p.B_k, p.B_v):
            for q in d.values():
                q.normal_(0, 0.01)
    base = p.zero_state()
    def step():
        for q in p.parameters(): q.grad = None
        l1, _ = p(ids, base); l2, _ = p(gen, base)
        (F.cross_entropy(l1[:-1], torch.tensor(ids[1:], device=dev)) + F.cross_entropy(l2[:-1], torch.tensor(gen[1:], device=dev))).backward()
        return l1.detach().clone(), l2.detach().clone(), {n: q.grad.clone() for n, q in p.named_parameters() if q.grad is not None}
    out = step(); torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20): step()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t) / 20 * 1e3
    res.setdefault(name, []).append((ms, out))
    print(f"{name}: {ms:.0f} ms per fwd+bwd step (2 sequences, {len(ids)}+{len(gen)} tokens)", flush=True)
    del p; torch.cuda.empty_cache()
a, b = res["original"][0][1], res["hoisted"][0][1]
eq = torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and all(torch.equal(a[2][k], b[2][k]) for k in a[2])
print("logits+grads bit-equal (original vs hoisted):", eq)
# end to end
shas, losses, secs = {}, {}, {}
for name, inst in (("original", H.uninstall), ("hoisted", H.install)):
    inst(); p = fresh(); base = p.zero_state()
    eps = [("User: I sold the Volvo last week; now I drive a green Fiat.\n\nAssistant: Nice.\n\n", 1.0),
           ("User: My sister lives in Lisbon.\n\nAssistant: Lisbon is lovely.\n\n", 1.0)]
    torch.cuda.synchronize(); t = time.perf_counter()
    losses[name] = sleep(p, base, eps, ORDINARY, steps=24, lr=5e-4, kl_weight=3.0, seed=0)
    torch.cuda.synchronize(); secs[name] = time.perf_counter() - t
    shas[name] = sha(p)
    print(f"{name}: sleep() 24 steps {secs[name]:.1f} s, adapters sha {shas[name][:16]}", flush=True)
    del p; torch.cuda.empty_cache()
e2e = losses["original"] == losses["hoisted"] and shas["original"] == shas["hoisted"]
print("sleep() losses equal:", losses["original"] == losses["hoisted"], " adapters sha equal:", shas["original"] == shas["hoisted"])
print("peak VRAM GB:", round(torch.cuda.max_memory_allocated() / 2**30, 1))
print("PASS EXACT" if (eq and e2e) else "NOT EXACT on this GPU: reclassify NUMERIC", f"; speed-up step {res['original'][1][0]/res['hoisted'][1][0]:.2f}x, sleep() {secs['original']/secs['hoisted']:.2f}x")
