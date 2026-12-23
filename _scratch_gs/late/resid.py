"""Lead 1 (late-growth workflow 12-23): RESIDUAL ON COUNTS. Same count memory (g1/countmem.py, exact interpolated
absolute-discount trigram, D2 = D3 = 0.8) and the same eprop_kp_E net as g1c3; ONE variable changes, the combination:

  g1c3:   p(y) = g p_net(y) + (1 - g) p_cnt(y)            probability-space mixture, g = sigmoid(w . f) per position
          (f = 6 count feats + net entropy + net max log-prob + bias; Adam on w); net error scaled by the posterior
  resid:  logits(y) = log p_cnt(y | a, b) + g[k] * z_net(y)   logit-space sum, p = softmax(logits)
          k = context-count bucket (target-free): trigram context seen (c(ab) > 0) -> k = min(floor(log2 c(ab)), 11);
          else k = 12 + min(floor(log2 max(c(b), 1) / 4), 3)   (16 buckets); g[k] init g0 (1.0), plain SGD on the
          per-bucket mean NLL (lr glr), clamped to [0, gmax].
  log p_cnt is FIXED (the online count model's full distribution over V from counts BEFORE the window, never trained
  by gradient). The e-prop output error is softmax(logits) - onehot (the COMBINED distribution) times g[k], i.e. the
  exact gradient of the combined NLL w.r.t. the net's logits: the net learns only what the counts miss.
  The net starts with W_out = 0 and a uniform bias, so the start is exactly the count model.

Lead 3 usage scalars (use_* / util_*, usage.py) are recorded on every training window and reported by stats().

    --arm plugin --plugin _scratch_gs/late/resid.py --plugin-kw '{"n": 1024, "lr": 0.001, "wd": 0.05, "D2": 0.8, "D3": 0.8}'
kw: n, lr, wd, K, D2, D3 as g1c3; glr (0.01), g0 (1.0), gmax (4.0).
"""
import copy
import math
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "g1"))
from countmem import CountMem, contexts, mat_contexts          # noqa: E402
from usage import UnitRec, usage_stats                         # noqa: E402
from brain.experiments import growth_yardstick as gy            # noqa: E402

DEFAULTS = {"n": 1024, "lr": 0.001, "wd": 0.05, "K": 4, "D2": 0.8, "D3": 0.8, "glr": 0.01, "g0": 1.0, "gmax": 4.0}
NB_TRI, NB_BI = 12, 4
NB = NB_TRI + NB_BI


class _Net:
    sparse = True

    def __init__(self, owner):
        self.owner = owner


@torch.no_grad()
def count_logp(mem, a, b):
    """a, b int64 [M] (a may be PAD = V). -> (log p_cnt(. | a, b) [M, V] fp32, bucket [M] int64).
    Same estimator as CountMem.feats_and_p, for every y at once."""
    V, R = mem.V, mem.R
    a, b = a.reshape(-1), b.reshape(-1)
    kab = a * R + b
    uk, inv = torch.unique(kab, return_inverse=True)
    ub = uk % R
    p_uni = (mem.uni + 1.0) / (mem.N + V)                                        # [V]
    cb, nb = mem.cb[ub], mem.nb[ub]
    P = mem.bi.view(V, V)[ub]                                                    # [U, V] gather (copy)
    P.sub_(mem.D2).clamp_(min=0).add_((mem.D2 * nb).unsqueeze(-1) * p_uni.unsqueeze(0))
    P.div_(cb.clamp_min(1e-9).unsqueeze(-1))
    nob = cb <= 0
    if nob.any():
        P[nob] = p_uni
    cv, _, _ = mem.ctx.lookup(uk)
    cab, nab = cv[:, 0], cv[:, 1]
    seen = cab > 0
    coef = torch.where(seen, mem.D3 * nab / cab.clamp_min(1e-9), torch.ones_like(cab))
    P.mul_(coef.unsqueeze(-1))
    keys = mem.tri.keys
    if keys.numel() and seen.any():
        lo = torch.searchsorted(keys, uk * R)
        hi = torch.searchsorted(keys, (uk + 1) * R)
        ln = (hi - lo) * seen
        tot = int(ln.sum())
        if tot:
            row = torch.repeat_interleave(torch.arange(uk.numel(), device=uk.device), ln)
            start = torch.cumsum(ln, 0) - ln
            idx = lo[row] + torch.arange(tot, device=uk.device) - start[row]
            y = keys[idx] - uk[row] * R
            val = (mem.tri.vals[idx, 0] - mem.D3).clamp_min(0) / cab[row]
            P.index_put_((row, y), val, accumulate=True)
    lp = P.clamp_min_(1e-30).log_()[inv]                                         # [M, V]
    cab_m, cb_m = cab[inv], mem.cb[b]
    kt = torch.floor(torch.log2(cab_m.clamp_min(1.0))).clamp_max(NB_TRI - 1)
    kb = NB_TRI + torch.floor(torch.log2(cb_m.clamp_min(1.0)) / 4).clamp_max(NB_BI - 1)
    return lp, torch.where(cab_m > 0, kt, kb).long()


@torch.no_grad()
def eprop_window_d(net, x, tr, K, comb, rec):
    """gy.eprop_E_window with the output error supplied by comb(lg, tgt) -> (ce, delta [B, T, V] already / (B T))."""
    Bsz, T = x.shape[0], x.shape[1] - 1
    d = net.d
    h, Ps, Hs = tr["h"], [], []
    for t in range(T):
        h, th = net.step(h, x[:, t])
        rec.add(h, th)
        Ps.append(net.a * (1 - th * th)); Hs.append(h)
    tr["h"] = h
    Ps, Hs = torch.stack(Ps, 1), torch.stack(Hs, 1)
    lg = net.logits(Hs)
    tgt = x[:, 1:]
    ce, delta = comb(lg, tgt)
    net.Wout.grad = delta.reshape(-1, net.V).T @ Hs.reshape(-1, net.n)
    net.c.grad = delta.sum((0, 1))
    net.Bkp.grad = net.Wout.grad.T.clone()
    L = delta @ net.Bkp.T
    del lg, delta
    R, acc = torch.empty_like(L), torch.zeros_like(L[:, 0])
    for s in range(T - 1, -1, -1):
        acc = L[:, s] + d * acc; R[:, s] = acc
    PR, w0 = Ps * R, d * R[:, 0]
    net.Wrec.grad = None
    gE = torch.zeros_like(net.Ein)
    for ids, Wd in tr["ring"]:
        gE.index_add_(0, ids.reshape(-1), (w0[:, None, :] * Wd).reshape(-1, net.n))
    net.Ein.grad = gE.index_add_(0, x[:, :T].reshape(-1), PR.reshape(-1, net.n))
    net.b.grad = (w0 * tr["b"]).sum(0) + PR.sum((0, 1))
    W = Ps * (d ** torch.arange(T - 1, -1, -1, device=d.device, dtype=d.dtype).unsqueeze(-1))
    dT = d ** T
    for _, Wd in tr["ring"]:
        Wd.mul_(dT)
    tr["ring"] = (tr["ring"] + [(x[:, :T].clone(), W)])[-K:]
    tr["b"] = dT * tr["b"] + W.sum(1)
    return ce


class ResidLearner:
    def __init__(self, V, kw, args, device):
        self.kw = {**DEFAULTS, **kw}
        k = self.kw
        torch.manual_seed(args.seed)
        self.V, self.dev = V, torch.device(device)
        self.inner = gy.Learner("eprop_kp_E", k["n"], k["lr"], k["wd"], args.seed, device, K=k["K"])
        self.mem = CountMem(V, self.dev, k["D2"], k["D3"])
        self.g = torch.full((NB,), float(k["g0"]), device=self.dev)
        self.prev = None
        self.net = _Net(self)
        self.name = "resid_cnt_eprop_n%d" % k["n"]
        self._rec = None
        self._bk = torch.zeros(NB, device=self.dev)                   # bucket counts, last window
        self._ce_cnt = 0.0

    def _combine(self, lg, a, b):
        """lg [.., V] net logits; -> combined logits [M, V] (fp32) and buckets [M]."""
        lp, bk = count_logp(self.mem, a, b)
        z = lp.add_(self.g[bk].unsqueeze(-1) * lg.reshape(-1, self.V).float())
        return z, bk

    def step(self, x):
        inn = self.inner
        if self.prev is None or self.prev.shape[0] != x.shape[0]:
            self.prev = torch.full_like(x[:, 0], self.V)
        a, b, y = contexts(x, self.prev, self.V)
        holder = {}
        rec = UnitRec()

        def comb(lg, tgt):
            Bsz, T = tgt.shape
            z, bk = self._combine(lg, a, b)
            yt = tgt.reshape(-1)
            ce = F.cross_entropy(z, yt)
            dz = torch.softmax(z, -1)
            del z
            dz[torch.arange(yt.numel(), device=yt.device), yt] -= 1.0          # d NLL / d combined logits
            s = (dz * lg.reshape(-1, self.V).float()).sum(-1)                 # d NLL_t / d g[k_t]
            cnt = torch.bincount(bk, minlength=NB).float()
            holder["gg"] = torch.zeros(NB, device=s.device).index_add_(0, bk, s) / cnt.clamp_min(1.0)
            holder["cnt"] = cnt
            dz.mul_((self.g[bk] / (Bsz * T)).unsqueeze(-1))
            return ce, dz.view(Bsz, T, self.V).to(lg.dtype)

        ce = eprop_window_d(inn.net, x, inn.tr, inn.K, comb, rec)
        net = inn.net
        gn = torch.sqrt(sum((p.grad.float() ** 2).sum().double() for p in net.main() if p.grad is not None))
        coef = torch.clamp(1.0 / (gn + 1e-6), max=1.0).to(net.a.dtype)
        for p in net.main() + [net.Bkp]:
            if p.grad is not None:
                p.grad.mul_(coef)
        inn.opt.step(); inn.optB.step()
        self.g.sub_(self.kw["glr"] * holder["gg"]).clamp_(0.0, float(self.kw["gmax"]))
        self.mem.add(a, b, y)
        self.prev = x[:, -2].clone()
        self._rec, self._bk = rec, holder["cnt"]
        return ce

    def fork(self):
        f = copy.copy(self)
        f.inner = self.inner.fork()
        f.mem = copy.deepcopy(self.mem)
        f.g = self.g.clone()
        f.prev = None if self.prev is None else self.prev.clone()
        f._rec = None
        f.net = _Net(f)
        return f

    @torch.no_grad()
    def _score_states(self, S, chunk):
        net = self.inner.net
        h = torch.zeros(S.shape[0], net.n, device=net.a.device, dtype=net.a.dtype)
        for t0 in range(0, S.shape[1] - 1, chunk):
            Hs = []
            for t in range(t0, min(t0 + chunk, S.shape[1] - 1)):
                h, _ = net.step(h, S[:, t]); Hs.append(h)
            yield t0, net.logits(torch.stack(Hs, 1))

    @torch.no_grad()
    def _nll(self, lg, a, b, y):
        z, _ = self._combine(lg, a, b)
        return F.cross_entropy(z, y.reshape(-1), reduction="none").view(y.shape)

    @torch.no_grad()
    def eval_mat(self, M, skip, chunk=64):
        S = torch.as_tensor(M, device=self.dev)
        A, Bm, Y = mat_contexts(S, self.V)
        tot, cnt = 0.0, 0
        for t0, lg in self._score_states(S, chunk):
            t1 = t0 + lg.shape[1]
            nl = self._nll(lg, A[:, t0:t1], Bm[:, t0:t1], Y[:, t0:t1])
            keep = torch.arange(t0 + 1, t1 + 1, device=S.device) >= skip
            tot += float(nl[:, keep].double().sum()); cnt += int(keep.sum()) * S.shape[0]
        return tot / cnt

    @torch.no_grad()
    def probe(self, P, cols, fx):
        X = torch.as_tensor(P, device=self.dev)
        S = X[:, :max(cols) + 1]
        A, Bm, Y = mat_contexts(S, self.V)
        (_, lg), = list(self._score_states(S, S.shape[1]))
        nl = self._nll(lg, A, Bm, Y)
        nlc = {c: nl[:, c - 1].double().cpu().numpy() for c in cols}
        return {s: {nm: float(nlc[c][fx[s]].mean()) for nm, c in zip(("city", "job"), cols)} for s in ("A", "B", "C")}

    def stats(self):
        out = {"g": [round(float(v), 4) for v in self.g.cpu()],
               "bucket_frac": [round(float(v), 4) for v in (self._bk / self._bk.sum().clamp_min(1)).cpu()],
               **self.mem.size()}
        if self._rec is not None:
            out.update(usage_stats(self._rec, self.inner.net.Wout))
        return out

    def info(self):
        n = self.kw["n"]
        return {**self.kw, "learned_params": 3 * self.V * n + self.V + n + NB, "count_mem": "exact trigram, dense bigram",
                "combine": "logits = log p_cnt + g[bucket] * z_net; 16 context-count buckets; SGD on g"}


def build(V, args, device):
    return ResidLearner(V, args.kw, args, device)
