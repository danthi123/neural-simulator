"""EXACT-candidate S2: PlasticCortex._tmix default branch with the loop-invariant ops hoisted out of the time loop
(vk, ab, -kk, kk*a as ONE batched bmm each, w/r reshaped once). The recurrence itself (state*w + state@ab + vk, state@r)
is kept op for op. Patch is applied in-process only (brain/ is not edited). Usage as a module: hoist_tmix.install().
CPU run (python hoist_tmix.py): compares original vs hoisted on the 0.1B cortex, T=36: forward logits and adapter grads
bit-equal?, plus aten op counts. GPU proof: prove_exact_gpu.py (queue it)."""
import sys, os
sys.path.insert(0, os.getcwd())
import torch, torch.nn.functional as F
from brain import plastic_cortex as PC


def _tmix_hoisted(self, i, x, x_prev, v_first, state):
    z, H, N = self.z, self.H, self.N
    a_ = f"blocks.{i}.att."
    T = x.shape[0]
    default = (self.A_d is None if hasattr(self, "A_d") else True) and getattr(self, "slept_gate", None) is None
    if not default:
        return _ORIG(self, i, x, x_prev, v_first, state)
    xx = torch.cat((x_prev.unsqueeze(0), x[:-1, :])) - x
    xr, xw, xk = x + xx * z[a_ + "x_r"], x + xx * z[a_ + "x_w"], x + xx * z[a_ + "x_k"]
    xv, xa, xg = x + xx * z[a_ + "x_v"], x + xx * z[a_ + "x_a"], x + xx * z[a_ + "x_g"]
    r = xr @ z[a_ + "receptance.weight"]
    if self.r_tap is not None:
        self.r_tap.append((i, r.detach().view(T, H, N).clone()))
    w = torch.tanh(xw @ z[a_ + "w1"]) @ z[a_ + "w2"]
    k = xk @ z[a_ + "key.weight"]
    v = xv @ z[a_ + "value.weight"]
    a = torch.sigmoid(z[a_ + "a0"] + (xa @ z[a_ + "a1"]) @ z[a_ + "a2"])
    g = torch.sigmoid(xg @ z[a_ + "g1"]) @ z[a_ + "g2"]
    kk = F.normalize((k * z[a_ + "k_k"]).view(T, H, N), dim=-1, p=2.0).view(T, H * N)
    k = k * (1 + (a - 1) * z[a_ + "k_a"])
    if i == 0:
        v_first = v
    else:
        v = v + (v_first - v) * torch.sigmoid(z[a_ + "v0"] + (xv @ z[a_ + "v1"]) @ z[a_ + "v2"])
    w = torch.exp(-0.606531 * torch.sigmoid((z[a_ + "w0"] + w).float()))
    # hoisted: same bmm op, batched over T (K = 1 -> one product per element, no accumulation order to change)
    vk = (v.view(T, H, N, 1) @ k.view(T, H, 1, N)).float()
    ab = ((-kk).view(T, H, N, 1) @ (kk * a).view(T, H, 1, N)).float()
    w4, r4 = w.view(T, H, 1, N).unbind(0), r.view(T, H, N, 1).unbind(0)   # one UnbindBackward, not T SelectBackwards
    ab, vk = ab.unbind(0), vk.unbind(0)
    outs = []
    for t in range(T):
        state = state * w4[t] + state @ ab[t] + vk[t]
        outs.append((state.to(dtype=x.dtype) @ r4[t]).view(H * N))
    y = torch.stack(outs)
    y = F.group_norm(y, num_groups=H, weight=z[a_ + "ln_x.weight"], bias=z[a_ + "ln_x.bias"], eps=64e-5)
    y = y + ((r * k * z[a_ + "r_k"]).view(T, H, N).sum(dim=-1, keepdim=True) * v.view(T, H, N)).view(T, H * N)
    return (y * g) @ z[a_ + "output.weight"], x[-1, :], state, v_first


_ORIG = PC.PlasticCortex._tmix


def install():
    PC.PlasticCortex._tmix = _tmix_hoisted


def uninstall():
    PC.PlasticCortex._tmix = _ORIG


if __name__ == "__main__":
    import collections
    from torch.profiler import profile, ProfilerActivity
    from brain.cortex import Cortex
    torch.manual_seed(0)
    c = Cortex(device="cpu")
    p = PC.PlasticCortex(c, rank=8)
    with torch.no_grad():   # non-zero B so adapters matter
        for d in (p.B_k, p.B_v):
            for prm in d.values():
                prm.normal_(0, 0.02)
    base = p.zero_state()
    ids = list(range(100, 136))
    tgt = torch.tensor(ids[1:])

    def run():
        for prm in p.parameters():
            prm.grad = None
        lg, st = p(ids, base)
        F.cross_entropy(lg[:-1], tgt).backward()
        return lg.detach().clone(), [q.detach().clone() for q in st], {n: q.grad.clone() for n, q in p.named_parameters()}
    a = run()
    install()
    b = run()
    uninstall()
    print("logits bit-equal:", torch.equal(a[0], b[0]), " state bit-equal:", all(torch.equal(x, y) for x, y in zip(a[1], b[1])),
          " grads bit-equal:", all(torch.equal(a[2][n], b[2][n]) for n in a[2]),
          " max|dlogit|:", float((a[0] - b[0]).abs().max()))
    VIEW = ("aten::view", "aten::reshape", "aten::select", "aten::slice", "aten::t", "aten::transpose", "aten::unsqueeze",
            "aten::squeeze", "aten::expand", "aten::as_strided", "aten::permute", "aten::detach", "aten::alias", "aten::_unsafe_view",
            "aten::unbind", "aten::to", "aten::empty", "aten::empty_like", "aten::empty_strided", "aten::matmul",
            "aten::result_type", "aten::numel", "aten::size", "aten::item", "aten::_local_scalar_dense", "aten::contiguous",
            "aten::resolve_conj", "aten::resolve_neg", "aten::is_same_size", "aten::lift_fresh", "aten::dim", "aten::stride")

    def count(fn):
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            fn()
        n = collections.Counter(e.name for e in prof.events() if e.name.startswith("aten::") and e.name not in VIEW)
        return sum(n.values())
    c0 = count(run)
    install()
    c1 = count(run)
    uninstall()
    print(f"compute aten ops, forward+backward, 0.1B (L=12), T=36: original {c0}  hoisted {c1}  ratio {c0 / c1:.2f}")
