"""A5: kNN-LM (Khandelwal et al. 2020) over the A0 model, with a per-life datastore (final hidden -> next token),
exact L2 top-32. Used on the battery only (no training). The datastore holds every position of PREVIOUS windows of
the life (same visibility rule as the stores). Neighbour weights: softmax(-(d - d_min) / tau) with an adaptive
tau = tau_scale * (d_32 - d_min) (a documented simplification of the paper's fixed temperature).
p = (1 - lam) p_LM + lam p_kNN."""
import copy

import numpy as np
import torch
import torch.nn.functional as F

import bhcommon as bc


class KnnLM:
    def __init__(self, base, lam=0.25, k=32, tau_scale=0.25, windows=700):
        self.base, self.lam, self.k, self.tau_scale, self.windows = base, lam, k, tau_scale, windows
        self.dev, self.V = base.dev, base.V
        self.d = base.arch["d"]
        self.name = "knnlm"
        self.net = bc._Net(self)
        self.new_life(32)

    def new_life(self, B):
        self.base.new_life(B)
        cap = self.windows * 64
        self.Kd = torch.zeros(B, cap, self.d, dtype=torch.float16, device=self.dev)
        self.Vt = torch.zeros(B, cap, dtype=torch.long, device=self.dev)
        self.nrm = torch.zeros(B, cap, dtype=torch.float32, device=self.dev)
        self.n, self.B = 0, B

    def wipe_store(self):
        self.n = 0

    def fork(self, copy_store=False):
        f = KnnLM.__new__(KnnLM)
        f.__dict__.update(self.__dict__)
        f.base = self.base.fork()
        f.net = bc._Net(f)
        f.Kd = f.Vt = f.nrm = None
        f.new_life(self.B)
        return f

    @torch.no_grad()
    def observe(self, x, want, learn=False, tell_slot=None):
        b = self.base
        inp, tgt = x[:, :-1], x[:, 1:]
        ctx, npre = (inp, 0) if b.prev is None or b.prev.shape[0] != inp.shape[0] else (torch.cat([b.prev, inp], 1), b.prev.shape[1])
        h, lg = b.hidden(ctx, npre)
        w = bc._want(want, self.dev)
        out = torch.zeros(len(w), self.V, device=self.dev)
        for j in range(len(w)):
            row, c = int(w[j, 0]), int(w[j, 1])
            plm = torch.softmax(lg[row, c - 1].float(), -1)
            if self.n > 0:
                q = h[row, c - 1].float()
                K = self.Kd[row, :self.n]
                dist = self.nrm[row, :self.n] - 2 * (K @ q.half()).float() + (q * q).sum()
                kk = min(self.k, self.n)
                dv, di = dist.topk(kk, largest=False)
                tau = self.tau_scale * (dv[-1] - dv[0]) + 1e-6
                wgt = torch.softmax(-(dv - dv[0]) / tau, 0)
                pk = torch.zeros(self.V, device=self.dev).scatter_add_(0, self.Vt[row, di], wgt)
                p = (1 - self.lam) * plm + self.lam * pk
            else:
                p = plm
            out[j] = torch.log(p + 1e-12)
        n0 = self.n
        self.Kd[:, n0:n0 + 64] = h.half()
        self.Vt[:, n0:n0 + 64] = tgt
        self.nrm[:, n0:n0 + 64] = (h.float() ** 2).sum(-1)
        self.n += 64
        b.prev = inp[:, -b.P:].detach().clone()
        b.win += 1
        return out
