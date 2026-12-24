"""GPU equivalence + timing for the claude/speed-exact branch (X1 hoisted _tmix, X4 deferred loss sync). Runs from the
branch worktree (this file's repo root); never touches wt-mixday. 3090, 1.5B, ~4 min, host RAM about 8 GB.
OLD = base commit 516cdf1cb code (PlasticCortex.hoist_tmix False; brain/sleep.py loaded from `git show 516cdf1cb`).
NEW = this tree (hoist_tmix True; the X4 sleep.py).
Checks: (1) logits / state / adapter grads torch.equal, 2 sequences, non-zero adapters; (2) ms per fwd+bwd step both ways;
(3) sleep() 24 steps from identical init: per-step losses equal and adapters sha256 equal (OLD sleep.py + OLD loop vs NEW);
(4) greedy 40-token reply from the slept plastic cortex, old vs new, token-identical; (5) peak VRAM. Final line PASS EXACT or not."""
import sys, os, time, hashlib, subprocess, importlib.util
ROOT = os.getcwd()
sys.path.insert(0, ROOT)
import torch, torch.nn.functional as F
from brain.cortex import Cortex, resolve_model
from brain import plastic_cortex as PC
import brain.sleep as sleep_new
from brain.brain import ORDINARY

BASE = "516cdf1cb"
src = subprocess.run(["git", "-C", ROOT, "show", f"{BASE}:brain/sleep.py"], capture_output=True, text=True, check=True).stdout
os.makedirs(os.path.join(ROOT, "_scratch_speed"), exist_ok=True)
pth = os.path.join(ROOT, "_scratch_speed", "_base_sleep.py"); open(pth, "w").write(src)
spec = importlib.util.spec_from_file_location("brain._base_sleep", pth); sleep_old = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = sleep_old; spec.loader.exec_module(sleep_old)

c = Cortex(model_path=resolve_model("1.5b"), device="cuda")
dev = "cuda"
def fresh(seed=0):
    torch.manual_seed(seed)
    p = PC.PlasticCortex(c, rank=8)
    return p
def sha(p):
    h = hashlib.sha256()
    for n, q in sorted(p.named_parameters()):
        h.update(q.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()
ids = c.pipe.encode("User: I sold the Volvo last week; now I drive a green Fiat.\n\nAssistant: Nice, a green Fiat.\n\n")
gen = c.pipe.encode(ORDINARY[0])
res = {}
for name, on in (("old", False), ("new", True), ("old", False), ("new", True)):
    PC.PlasticCortex.hoist_tmix = on
    p = fresh()
    with torch.no_grad():
        for d in (p.B_k, p.B_v):
            for q in d.values():
                q.normal_(0, 0.01)
    base = p.zero_state()
    def step():
        for q in p.parameters(): q.grad = None
        l1, s1 = p(ids, base); l2, _ = p(gen, base)
        (F.cross_entropy(l1[:-1], torch.tensor(ids[1:], device=dev)) + F.cross_entropy(l2[:-1], torch.tensor(gen[1:], device=dev))).backward()
        return l1.detach().clone(), l2.detach().clone(), [s.detach().clone() for s in s1], {n: q.grad.clone() for n, q in p.named_parameters() if q.grad is not None}
    out = step(); torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20): step()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t) / 20 * 1e3
    res.setdefault(name, []).append((ms, out))
    print(f"{name}: {ms:.0f} ms per fwd+bwd step (2 sequences, {len(ids)}+{len(gen)} tokens)", flush=True)
    del p; torch.cuda.empty_cache()
a, b = res["old"][0][1], res["new"][0][1]
eq = (torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and all(torch.equal(x, y) for x, y in zip(a[2], b[2]))
      and a[3].keys() == b[3].keys() and all(torch.equal(a[3][k], b[3][k]) for k in a[3]))
print("logits+state+grads bit-equal (old vs new):", eq, flush=True)

def greedy(p, n=40):
    st = p.zero_state(); toks = list(ids)
    with torch.no_grad():
        for _ in range(n):
            lg, _ = p(toks, st); toks.append(int(lg[-1].argmax()))
    return toks[len(ids):]
shas, losses, secs, replies = {}, {}, {}, {}
eps = [("User: I sold the Volvo last week; now I drive a green Fiat.\n\nAssistant: Nice.\n\n", 1.0),
       ("User: My sister lives in Lisbon.\n\nAssistant: Lisbon is lovely.\n\n", 1.0)]
for name, on, mod in (("old", False, sleep_old), ("new", True, sleep_new)):
    PC.PlasticCortex.hoist_tmix = on
    p = fresh(); base = p.zero_state()
    torch.cuda.synchronize(); t = time.perf_counter()
    losses[name] = mod.sleep(p, base, eps, ORDINARY, steps=24, lr=5e-4, kl_weight=3.0, seed=0)
    torch.cuda.synchronize(); secs[name] = time.perf_counter() - t
    shas[name] = sha(p); replies[name] = greedy(p)
    print(f"{name}: sleep() 24 steps {secs[name]:.1f} s, adapters sha {shas[name][:16]}, reply {c.pipe.decode(replies[name])[:60]!r}", flush=True)
    del p; torch.cuda.empty_cache()
le, se, re_ = losses["old"] == losses["new"], shas["old"] == shas["new"], replies["old"] == replies["new"]
print("sleep() losses equal:", le, " adapters sha equal:", se, " greedy replies equal:", re_)
print("peak VRAM GB:", round(torch.cuda.max_memory_allocated() / 2**30, 1))
print("PASS EXACT" if (eq and le and se and re_) else "NOT EXACT on this GPU: reclassify NUMERIC",
      f"; step speed-up {res['old'][1][0]/res['new'][1][0]:.2f}x, sleep() {secs['old']/secs['new']:.2f}x")
