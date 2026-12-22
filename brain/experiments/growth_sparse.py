# Capability: Language
# Record: brain/research/2026-12-22-growth-curve-yardstick.md (width/sparsity follow-up, owner question "n much higher?");
#   before_you_build 12-22 "sparse k-winner reservoir wide random recurrent network local learning scaling width"
#   (hits: R3-REFRAME input-embedding-bound note; GC-PF sparse expansion catalog entries; nothing built for this).
# Expected-fail: n/a; EXPLORE-tier arm of the growth yardstick (a measurement of a sparse wide learner, not a mechanism claim).
"""eprop_kp_E_sparse: the yardstick's eprop_kp_E rule on a WIDE, SPARSELY ACTIVE, fixed sparse random recurrent net.

What it is (everything is the dense arm's rule except where marked SPARSE):
  state     h in R^n per stream, leaky: h <- d*h + a*m*tanh(u), a log-uniform in [0.03, 0.6] (as dense).
  SPARSE 1  k-winners-take-all on the pre-activation u = drive + Ein[x] + b. Units are grouped in blocks of `block`
            consecutive units (block=1 is plain unit-level k-WTA). Block score = max u in the block; the kb=k/block
            best blocks are ACTIVE (exactly k active units per step); inactive units output 0, get zero eligibility and
            zero learning signal. Blocks exist so the readout can be dense math on small tiles (see below).
  SPARSE 2  W_rec is FIXED and SPARSE: unit i sends to f random targets with fixed weights ~N(0, n/(f*k)) (so the mean-field
            gain matches the dense net's spectral radius 1). Recurrent drive is a scatter from the k active units of the
            previous step: O(k*f), never an n x n matrix. The message a unit sends is its leaky state h_i (as dense).
  SPARSE 3  readout logits = c + sum over ACTIVE units of h_i * Wout[:, i]. Computed BLOCK-MAJOR: tokens are sorted by
            the block they use, each block does one small dense GEMM (tokens_of_block x block) @ (block x V). Reads each
            weight block once per window (not once per token). Cost ~ O(k*V) per token, independent of n.
  SPARSE 4  learning signal L = delta @ Bkp[:, active] only for active units; e-prop eligibility psi = a(1-th^2) only for
            active units, so Ein[x, i] only moves where unit i was active; the ring trace (K windows) is stored sparsely.
  lazy optimizer (see LazyFactored) - NO weight decay or moment updates on a Wout/Bkp block that no token used in the
            window, and decay on a used block is scaled by its usage; Ein rows decay only when the word was seen.
  per-token cost is independent of n except an O(n) pass per step (decay of h, block max, top-k) and the O(V*n) lazy
  update, amortised over the 4096 tokens of a window.
Matrices are stored as WT (n x V) = Wout^T and BT (n x V) = Bkp^T so a block of units is a contiguous slab.
Storage dtype: float32 when it fits, bfloat16 with stochastic rounding for Ein/WT/BT when the caller asks (n=65536).
"""
from __future__ import annotations

import copy
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

V_DEFAULT = 16384
B2, EPS = 0.999, 1e-12
CLIP = 3.0        # per-element bound on the normalised update (Adam's own bound is ~(1-b1)/sqrt(1-b2)=3.2)


def sr_bf16(x32):
    """Stochastic rounding float32 -> bfloat16 (unbiased): add 16 random low bits, truncate."""
    i = x32.contiguous().view(torch.int32)
    r = torch.randint(0, 65536, i.shape, dtype=torch.int32, device=x32.device)
    return ((i + r) & -65536).view(torch.float32).to(torch.bfloat16)


class SparseNet:
    sparse = True

    def __init__(self, n, V, k, f, block, seed, device, dtype=torch.float32, store=None, logp_uni=None, rho=1.0):
        assert n % block == 0 and k % block == 0 and k <= n
        self.n, self.V, self.k, self.f, self.m = n, V, k, f, block
        self.nb, self.kb = n // block, k // block
        self.dev, self.dt = torch.device(device), dtype
        self.store = dtype if store is None else store
        g = torch.Generator(device=self.dev); g.manual_seed(seed)
        rnd = lambda *s, **kw: torch.rand(*s, generator=g, device=self.dev, dtype=torch.float64, **kw)
        self.a = torch.exp(rnd(n) * (math.log(0.6) - math.log(0.03)) + math.log(0.03)).to(dtype)
        self.d = 1 - self.a
        self.tgt = torch.randint(0, n, (n, f), generator=g, device=self.dev, dtype=torch.int32)
        self.wts = (torch.randn(n, f, generator=g, device=self.dev, dtype=dtype) * math.sqrt(rho * n / (f * k)))
        self._ein_state = g.get_state()                                   # replay to measure |Ein - Ein_init| later
        self.Ein = torch.empty(V, n, device=self.dev, dtype=self.store)
        for r0 in range(0, V, 1024):
            self.Ein[r0:r0 + 1024] = torch.randn(min(1024, V - r0), n, generator=g, device=self.dev, dtype=dtype).to(self.store)
        self.WT = torch.zeros(n, V, device=self.dev, dtype=self.store)
        self.BT = torch.empty(n, V, device=self.dev, dtype=self.store)
        for r0 in range(0, n, 1024):
            self.BT[r0:r0 + 1024] = (torch.randn(min(1024, n - r0), V, generator=g, device=self.dev, dtype=dtype)
                                     / math.sqrt(n)).to(self.store)
        lu = np.full(V, -math.log(V)) if logp_uni is None else logp_uni
        self.b = torch.nn.Parameter(torch.zeros(n, device=self.dev, dtype=dtype))
        self.c = torch.nn.Parameter(torch.as_tensor(lu, device=self.dev, dtype=dtype).clone())
        self.ar_m = torch.arange(block, device=self.dev)

    # ---- helpers
    def new_state(self, B):
        z = lambda *s: torch.zeros(*s, device=self.dev, dtype=self.dt)
        return {"h": z(B, self.n), "bt": z(B, self.n), "ring": [],
                "ab": torch.arange(self.kb, device=self.dev).expand(B, self.kb).contiguous()}

    def units(self, ab):
        return (ab.unsqueeze(-1) * self.m + self.ar_m).flatten(-2)

    def _store(self, x32):
        return sr_bf16(x32) if self.store == torch.bfloat16 else x32.to(self.store)

    def forward_steps(self, ids, st):
        """ids: B x T inputs. Advances st['h'], st['ab']. Returns ab (B,T,kb), vals (B,T,k) = h of the active units after
        the step, th (B,T,k) = tanh(u) of the active units, units (B,T,k)."""
        B, T = ids.shape
        n, k, f, m = self.n, self.k, self.f, self.m
        h, ab = st["h"], st["ab"]
        up = self.units(ab)
        vp = h.gather(1, up)
        off = (torch.arange(B, device=self.dev) * n).view(B, 1, 1)
        ABs, Vs, THs, Us = [], [], [], []
        for t in range(T):
            flat = (self.tgt[up].long() + off).reshape(-1)
            drive = torch.zeros(B * n, device=self.dev, dtype=self.dt)
            drive.index_add_(0, flat, (self.wts[up] * vp.unsqueeze(-1)).reshape(-1))
            u = drive.view(B, n) + self.Ein[ids[:, t]].to(self.dt) + self.b.detach()
            ab = u.view(B, self.nb, m).amax(-1).topk(self.kb, -1).indices.sort(-1).values
            up = self.units(ab)
            th = torch.tanh(u.gather(1, up))
            h = self.d * h
            h.scatter_add_(1, up, self.a[up] * th)
            vp = h.gather(1, up)
            ABs.append(ab); Vs.append(vp); THs.append(th); Us.append(up)
        st["h"], st["ab"] = h, ab
        return torch.stack(ABs, 1), torch.stack(Vs, 1), torch.stack(THs, 1), torch.stack(Us, 1)

    def sort_pairs(self, ab, vals):
        """ab: N x kb block ids, vals: N x k. Pairs (token, slot) sorted by block id."""
        N = ab.shape[0]
        blk = ab.reshape(-1)
        order = torch.argsort(blk, stable=True)
        counts = torch.bincount(blk, minlength=self.nb).cpu().tolist()
        tok = order // self.kb
        Hs = vals.reshape(N * self.kb, self.m)[order]
        return order, tok, Hs, counts

    def logits_blocks(self, N, tok, Hs, counts):
        out = self.c.detach().unsqueeze(0).repeat(N, 1)
        o, m = 0, self.m
        for j, cnt in enumerate(counts):
            if cnt:
                out.index_add_(0, tok[o:o + cnt], Hs[o:o + cnt] @ self.WT[j * m:(j + 1) * m].to(self.dt))
                o += cnt
        return out

    def logits(self, ab, vals):
        order, tok, Hs, counts = self.sort_pairs(ab.reshape(-1, self.kb), vals.reshape(-1, self.k))
        return self.logits_blocks(ab.shape[0] * ab.shape[1] if ab.dim() == 3 else ab.shape[0], tok, Hs, counts)


def _stats(g):
    gsq = g * g
    return gsq.mean(1), gsq.mean(2)                         # per slab: row (C,V) = mean over units, col (C,m)


def _norm_upd(g, vr, vc, mvr):
    s = torch.sqrt(vr.unsqueeze(0).unsqueeze(0) * vc.unsqueeze(2) / mvr) + EPS
    return (g / s).clamp(-CLIP, CLIP)


_FUSED = {}


def fused(name, fn):
    """torch.compile'd (kernel-fused) version of fn when available; eager otherwise or when SPARSE_NO_COMPILE=1."""
    if os.environ.get("SPARSE_NO_COMPILE") == "1":
        return fn
    if name not in _FUSED:
        try:
            _FUSED[name] = torch.compile(fn, dynamic=None)
        except Exception:
            _FUSED[name] = fn
    return _FUSED[name]


class LazyFactored:
    """Lazy factored-RMS optimiser for a V-wide matrix stored as nslabs slabs of `slab` units, updated in CHUNKS of
    slabs (one batched update per chunk instead of one per slab). No first moment. Second moment of g_iv is factored
    (Adafactor): R_v (per word, EMA over windows) x C_i (per unit, EMA over the windows its slab was used),
    v_iv = R_v C_i / mean(R). A slab that got no token in the window is not touched at all (no decay, no moments,
    param bit-identical); decoupled weight decay on a used slab is lr*wd scaled by its usage (fraction of the window's
    tokens that used the slab over the fraction expected under uniform use), capped at 4."""

    def __init__(self, nslabs, slab, V, lr, wd, expect, dev, dt=torch.float32):
        self.lr, self.wd, self.expect, self.slab = lr, wd, expect, slab
        self.vc = torch.zeros(nslabs, slab, device=dev, dtype=dt)
        self.cnt = torch.zeros(nslabs, device=dev, dtype=dt)
        self.vr = torch.zeros(V, device=dev, dtype=dt); self.vr_n = 0
        self.acc = torch.zeros(V, device=dev, dtype=dt); self.acc_n = 0

    def chunk(self, j0, g, act, use):
        """g: C x slab x V float gradient (zeros for unused slabs), act: C bool, use: C usage fractions.
        Returns (update C x slab x V, decay factor C)."""
        C = g.shape[0]
        row, col = fused("stats", _stats)(g)
        a = act.to(g.dtype)
        sl = slice(j0, j0 + C)
        self.cnt[sl] += a
        self.vc[sl] = torch.where(act.unsqueeze(1), B2 * self.vc[sl] + (1 - B2) * col, self.vc[sl])
        vc = self.vc[sl] / (1 - B2 ** self.cnt[sl].clamp(min=1)).unsqueeze(1)
        rs = (row * a.unsqueeze(1)).sum(0)
        self.acc += rs; self.acc_n += int(act.sum())
        vr = self.vr / (1 - B2 ** self.vr_n) if self.vr_n else rs / max(1, int(act.sum()))
        upd = fused("upd", _norm_upd)(g, vr, vc, vr.mean() + EPS)
        dec = torch.where(act, 1.0 - self.lr * self.wd * (use / self.expect).clamp(max=4.0), torch.ones_like(use))
        return upd, dec

    def end_window(self):
        if self.acc_n:
            self.vr = B2 * self.vr + (1 - B2) * self.acc / self.acc_n
            self.vr_n += 1
            self.acc.zero_(); self.acc_n = 0


class SparseLearner:
    """Streaming learner with the same interface the yardstick runner uses (step / fork / eval hooks)."""

    def __init__(self, n, V, k, f, block, lr, wd, seed, device, K=4, dtype=torch.float32, store=None, logp_uni=None):
        self.net = SparseNet(n, V, k, f, block, seed, device, dtype, store, logp_uni)
        net = self.net
        self.lr, self.wd, self.K = lr, wd, K
        exp_use = net.kb / net.nb
        self.optW = LazyFactored(net.nb, net.m, V, lr, wd, exp_use, net.dev, net.dt)
        self.vcE = torch.zeros(n, device=net.dev, dtype=net.dt); self.vcE_n = 0
        self.vrE = torch.zeros(V, device=net.dev, dtype=net.dt); self.vrE_n = torch.zeros(V, device=net.dev, dtype=net.dt)
        self.small = torch.optim.AdamW([net.b, net.c], lr=lr, weight_decay=wd)
        self.tr = net.new_state(64)
        self.capture = None
        self.prof = {}
        self.chunk_slabs = None

    def reset_batch(self, B):
        self.tr = self.net.new_state(B)

    # ---- one window, score-then-learn (same protocol as the dense arm)
    def _tick(self, name):
        if os.environ.get("SPARSE_PROFILE") == "1":
            if self.net.dev.type == "cuda":
                torch.cuda.synchronize()
            now = time.time()
            self.prof[name] = self.prof.get(name, 0.0) + now - self._t
            self._t = now

    def step(self, x, update=True):
        net, tr = self.net, self.tr
        self._t = time.time(); self._tick("_start")
        with torch.no_grad():
            Bsz, T = x.shape[0], x.shape[1] - 1
            n, V, k, kb, m = net.n, net.V, net.k, net.kb, net.m
            d = net.d
            ab, vals, th, units = net.forward_steps(x[:, :T], tr)
            self._tick('forward_steps')
            N = Bsz * T
            order, tok, Hs, counts = net.sort_pairs(ab.reshape(N, kb), vals.reshape(N, k))
            self._tick('sort')
            lg = net.logits_blocks(N, tok, Hs, counts)
            self._tick('logits')
            tgt = x[:, 1:].reshape(-1)
            ce = F.cross_entropy(lg, tgt)
            delta = torch.softmax(lg, -1)
            delta[torch.arange(N, device=net.dev), tgt] -= 1.0
            delta /= N
            del lg
            net.c.grad = delta.sum(0)
            # pass 2 (per block): learning signal on active units + readout/feedback update
            Lp = torch.empty(len(tok), m, device=net.dev, dtype=net.dt)
            cap = self.capture
            nb_ = net.nb
            CH = self.chunk_slabs or max(1, min(nb_, (1 << 27) // (4 * m * V)))
            offs = np.concatenate([[0], np.cumsum(counts)])
            for j0 in range(0, nb_, CH):
                C = min(CH, nb_ - j0)
                G = torch.zeros(C, m, V, device=net.dev, dtype=net.dt)
                for ji in range(C):
                    cnt = counts[j0 + ji]
                    if not cnt:
                        continue
                    o = int(offs[j0 + ji])
                    sl = slice((j0 + ji) * m, (j0 + ji + 1) * m)
                    D = delta[tok[o:o + cnt]]
                    Lp[o:o + cnt] = D @ net.BT[sl].to(net.dt).T           # pre-update feedback weights
                    torch.matmul(Hs[o:o + cnt].T, D, out=G[ji])           # delta rule: the Wout gradient of this block
                if cap is not None:
                    cap["Wout"][j0 * m:(j0 + C) * m] = G.reshape(C * m, V)
                elif update:
                    cc = torch.as_tensor(counts[j0:j0 + C], device=net.dev)
                    act = cc > 0
                    upd, dec = self.optW.chunk(j0, G, act, cc.to(net.dt) / N)   # KP: Bkp gets the same update as Wout^T;
                    for P in (net.WT, net.BT):                          # both share ONE factored state (same gradient)
                        Pc = P[j0 * m:(j0 + C) * m].view(C, m, V)
                        if net.store == net.dt:
                            Pc.mul_(dec.view(C, 1, 1)).add_(upd, alpha=-self.lr)
                        else:
                            Pc.copy_(net._store(Pc.to(net.dt) * dec.view(C, 1, 1) - self.lr * upd))
                del G
            Lflat = torch.empty_like(Lp)
            Lflat[order] = Lp
            L = Lflat.view(Bsz, T, k)
            del Lp, Lflat
            # backward leaky accumulation of the learning signal (dense B x n state, sparse inputs)
            Ps = net.a[units] * (1 - th * th)
            acc = torch.zeros(Bsz, n, device=net.dev, dtype=net.dt)
            PR = torch.empty_like(Ps)
            for s in range(T - 1, -1, -1):
                Ld = torch.zeros(Bsz, n, device=net.dev, dtype=net.dt)
                Ld.scatter_(1, units[:, s], L[:, s])
                acc = Ld + d * acc
                PR[:, s] = Ps[:, s] * acc.gather(1, units[:, s])
            w0 = d * acc
            gb = (w0 * tr["bt"]).sum(0).index_add_(0, units.reshape(-1), PR.reshape(-1))
            net.b.grad = gb
            # Ein gradient entries: this window + the sparse ring of past windows
            self._tick('leak_backward')
            ids = x[:, :T]
            ent_w, ent_u, ent_v = [ids.reshape(-1).repeat_interleave(k)], [units.reshape(-1)], [PR.reshape(-1)]
            for rid, ru, rW in tr["ring"]:
                ent_w.append(rid.reshape(-1).repeat_interleave(k)); ent_u.append(ru.reshape(-1))
                ent_v.append((w0.gather(1, ru.reshape(Bsz, T * k)).view(Bsz, T, k) * rW).reshape(-1))
            ew, eu, ev = torch.cat(ent_w), torch.cat(ent_u), torch.cat(ent_v)
            uw, inv = torch.unique(ew, return_inverse=True)
            del ew
            if cap is not None:
                G = torch.zeros(len(uw), n, device=net.dev, dtype=net.dt)
                G.view(-1).index_add_(0, inv * n + eu, ev)
                cap["Ein"] = torch.zeros(V, n, device=net.dev, dtype=net.dt); cap["Ein"][uw] = G
                cap["uw"] = uw
                del G
            elif update:
                srt = torch.argsort(inv, stable=True)
                self._ein_update(uw, inv[srt], eu[srt], ev[srt])
            del eu, ev, inv
            self._tick('ein')
            # carry the traces to the next window
            Wd = Ps * d[units] ** torch.arange(T - 1, -1, -1, device=net.dev, dtype=net.dt).view(1, T, 1)
            dT = d ** T
            Wsum = torch.zeros(Bsz, n, device=net.dev, dtype=net.dt).scatter_add_(1, units.reshape(Bsz, T * k), Wd.reshape(Bsz, T * k))
            for _, ru, rW in tr["ring"]:
                rW.mul_(dT[ru])
            tr["ring"] = (tr["ring"] + [(ids.clone(), units.clone(), Wd)])[-self.K:]
            tr["bt"] = dT * tr["bt"] + Wsum
            if cap is not None:
                cap["b"], cap["c"] = net.b.grad.clone(), net.c.grad.clone()
                return ce.detach()
            self._tick('carry')
            if update:
                self.optW.end_window()
                self.small.step()
            return ce.detach()

    def _ein_update(self, uw, inv, eu, ev, R=256):
        """Lazy factored-RMS update of the rows of the words seen in the window (entries sorted by row). Two passes over
        row chunks of R rows, so no |uw| x n buffer is ever held (it was ~3.5 GB at n=65536)."""
        net, n = self.net, self.net.n
        bnd = torch.searchsorted(inv, torch.arange(0, len(uw) + R, R, device=net.dev)).tolist()
        row = torch.empty(len(uw), device=net.dev, dtype=net.dt)
        colsum = torch.zeros(n, device=net.dev, dtype=net.dt)

        def chunk(i):
            r0 = i * R
            lo, hi = bnd[i], bnd[i + 1]
            Gc = torch.zeros(min(R, len(uw) - r0), n, device=net.dev, dtype=net.dt)
            Gc.view(-1).index_add_(0, (inv[lo:hi] - r0) * n + eu[lo:hi], ev[lo:hi])
            return r0, Gc
        nch = (len(uw) + R - 1) // R
        for i in range(nch):
            r0, Gc = chunk(i)
            gsq = Gc * Gc
            row[r0:r0 + len(Gc)] = gsq.mean(1); colsum += gsq.sum(0)
        self.vcE = B2 * self.vcE + (1 - B2) * colsum / len(uw); self.vcE_n += 1
        self.vrE_n[uw] += 1
        self.vrE[uw] = B2 * self.vrE[uw] + (1 - B2) * row
        vr = self.vrE[uw] / (1 - B2 ** self.vrE_n[uw])
        vc = self.vcE / (1 - B2 ** self.vcE_n)
        mvr = vr.mean() + EPS
        for i in range(nch):
            r0, Gc = chunk(i)
            ur = uw[r0:r0 + len(Gc)]
            s = torch.sqrt(vr[r0:r0 + len(Gc)].unsqueeze(1) * vc.unsqueeze(0) / mvr) + EPS
            E = net.Ein[ur].to(net.dt) * (1 - self.lr * self.wd) - self.lr * (Gc / s).clamp_(-CLIP, CLIP)
            net.Ein[ur] = net._store(E)

    def fork(self):
        return copy.deepcopy(self)

    # ---- evaluation hooks (the dense eval_mat / net_probe call these)
    def eval_mat(self, M, skip, chunk=64):
        net = self.net
        with torch.no_grad():
            S = torch.as_tensor(M, device=net.dev)
            B, L = S.shape
            st = net.new_state(B)
            tot, cnt = 0.0, 0
            for t0 in range(0, L - 1, chunk):
                t1 = min(t0 + chunk, L - 1)
                ab, vals, _, _ = net.forward_steps(S[:, t0:t1], st)
                lg = net.logits(ab, vals)
                nl = F.cross_entropy(lg, S[:, t0 + 1:t1 + 1].reshape(-1), reduction="none").view(B, t1 - t0)
                keep = torch.arange(t0 + 1, t1 + 1, device=net.dev) >= skip
                tot += nl[:, keep].double().sum().item(); cnt += int(keep.sum()) * B
            return tot / cnt

    def probe(self, P, cols, fx):
        net = self.net
        with torch.no_grad():
            X = torch.as_tensor(P, device=net.dev)
            B = X.shape[0]
            st = net.new_state(B)
            ab, vals, _, _ = net.forward_steps(X[:, :max(cols)], st)
            nl = {}
            for c in cols:
                lg = net.logits(ab[:, c - 1], vals[:, c - 1])
                nl[c] = F.cross_entropy(lg, X[:, c], reduction="none").double().cpu().numpy()
        return {s: {nm: float(nl[c][fx[s]].mean()) for nm, c in zip(("city", "job"), cols)} for s in ("A", "B", "C")}

    def dEin(self):
        """|Ein - Ein_init|_F by replaying the init stream (nothing is kept on the host)."""
        net = self.net
        g = torch.Generator(device=net.dev); g.set_state(net._ein_state)
        tot = 0.0
        for r0 in range(0, net.V, 1024):
            E0 = torch.randn(min(1024, net.V - r0), net.n, generator=g, device=net.dev, dtype=net.dt).to(net.store).to(net.dt)
            tot += float(((net.Ein[r0:r0 + 1024].to(net.dt) - E0) ** 2).sum())
        return math.sqrt(tot)
