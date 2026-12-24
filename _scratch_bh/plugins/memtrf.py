"""A4: Memorizing Transformer (Wu et al. 2022), faithful as far as this setting allows (SPEC section 3).
Layer L-2 (kw l_m) keeps a per-row FIFO of its OWN per-head (k, v) for ALL positions, detached; each query does a
top-32 kNN per head over the visible slots (normalised q and k, cosine, learned per-head temperature); a learned
per-head gate mixes local and memory attention. Horizon matched to BH: M = 16384 slots per row.
Details marked (M) in the SPEC (gate init, normalisation, temperature) are from memory of the paper: re-check the
paper before any write-up. Same window/causality convention as BH: a slot written in window w is visible from w+1."""
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bhcommon as bc                                          # noqa: E402
from bhcommon import tfm                                       # noqa: E402

DEF = {"M": 16384, "topk": 32, "l_m": None, "rb": 8, "init": None, "rwarm": 50}


class MStore:
    def __init__(self, B, cap, H, dh, dev):
        self.B, self.cap, self.dev = B, cap, dev
        self.K = torch.zeros(B, H, cap, dh, dtype=torch.float16, device=dev)
        self.V = torch.zeros(B, H, cap, dh, dtype=torch.float16, device=dev)
        self.sw = torch.full((cap,), -1, dtype=torch.int32, device=dev)
        self.ptr = self.count = 0

    def commit(self, pend, win):
        if pend is None:
            return
        n = pend["K"].shape[2]
        idx = (self.ptr + torch.arange(n, device=self.dev)) % self.cap
        self.K[:, :, idx] = pend["K"]; self.V[:, :, idx] = pend["V"]; self.sw[idx] = win
        self.ptr = (self.ptr + n) % self.cap; self.count += n

    def fill_frac(self):
        return min(self.count, self.cap) / self.cap

    def clone(self):
        c = MStore.__new__(MStore); c.__dict__.update(self.__dict__)
        c.K, c.V, c.sw = self.K.clone(), self.V.clone(), self.sw.clone()
        return c


class MemModel(nn.Module):
    def __init__(self, V, arch, kw):
        super().__init__()
        self.kw, self.H, self.d = kw, arch["H"], arch["d"]
        self.gpt = tfm.GPT(V, arch["d"], arch["L"], arch["H"], ctx=2 * int(kw["prefix"]))
        self.l_m = int(kw["l_m"]) if kw["l_m"] is not None else arch["L"] - 2
        self.gate = nn.Parameter(torch.zeros(arch["H"]))
        self.ltemp = nn.Parameter(torch.full((arch["H"],), math.log(10.0)))

    def forward(self, ids, npre, keep_from, wnow, store, learn, store_on=True, want_pos=None, tell_slot=None):
        g = self.gpt
        B, n = ids.shape
        x = g.emb(ids) + g.pos(torch.arange(n, device=ids.device))
        pend = None
        for i, b in enumerate(g.blocks):
            if i == self.l_m:
                x, pend = self._mem_block(b, x, npre, wnow, store, store_on)
            else:
                x = b(x)
        return g.lnf(x[:, keep_from:]) @ g.emb.weight.T + g.c, pend

    def _mem_block(self, b, x, npre, wnow, store, store_on):
        kw = self.kw
        B, n, d = x.shape
        H, dh, dev = self.H, d // self.H, x.device
        q, k, v = b.qkv(b.ln1(x)).view(B, n, 3, H, dh).permute(2, 0, 3, 1, 4)        # [B,H,n,dh]
        loc = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        have = bool(store_on and store.count > 0)
        if have:
            topk = min(int(kw["topk"]), store.cap)
            posw = torch.full((n,), wnow, dtype=torch.int32, device=dev); posw[:npre] = wnow - 1
            qn = F.normalize(q.float(), dim=-1)
            vis = (store.sw >= 0).view(1, -1) & (store.sw.view(1, -1) < posw.view(-1, 1))      # [n, cap]
            idx = torch.zeros(B, H, n, topk, dtype=torch.long, device=dev)
            valid = torch.zeros(B, H, n, topk, dtype=torch.bool, device=dev)
            with torch.no_grad():
                dt = torch.float16 if dev.type == "cuda" else torch.float32
                rb = int(kw["rb"])
                for r0 in range(0, B, rb):
                    sl = slice(r0, min(B, r0 + rb)); nb = sl.stop - sl.start
                    s = torch.bmm(qn[sl].reshape(nb * H, n, dh).to(dt),
                                  store.K[sl].reshape(nb * H, store.cap, dh).to(dt).transpose(1, 2)).float()
                    s = torch.where(vis.unsqueeze(0), s, torch.full_like(s, -2.0))
                    sv, si = s.topk(topk, -1)
                    idx[sl], valid[sl] = si.view(nb, H, n, topk), (sv > -1.5).view(nb, H, n, topk)
                    del s
            gi = idx.reshape(B, H, n * topk, 1).expand(-1, -1, -1, dh)
            Ks = store.K.gather(2, gi).view(B, H, n, topk, dh).float()
            Vs = store.V.gather(2, gi).view(B, H, n, topk, dh).float()
            sc = (qn.unsqueeze(3) * Ks).sum(-1) * self.ltemp.exp().view(1, H, 1, 1)
            a = torch.softmax(sc.masked_fill(~valid, -1e4), -1)
            mem = (a.unsqueeze(-1) * Vs).sum(3).to(loc.dtype)
            gt = torch.sigmoid(self.gate).view(1, H, 1, 1).to(loc.dtype)
            has = valid.any(-1, keepdim=True)
            out = torch.where(has, gt * mem + (1 - gt) * loc, loc)
        else:
            out = loc
        x = x + b.proj(out.transpose(1, 2).reshape(B, n, d))
        x = x + b.out(F.gelu(b.fc(b.ln2(x))))
        pend = None
        if store_on:
            with torch.no_grad():
                pend = {"K": F.normalize(k[:, :, npre:].float(), dim=-1).to(torch.float16),
                        "V": v[:, :, npre:].to(torch.float16)}
        return x, pend


class MemTrfLearner(bc.BHLearner):
    name = "memtrf"

    def __init__(self, V, kw, seed, device):
        self._kw0 = {**DEF, **kw}
        super().__init__(V, self._kw0, seed, device)
        self.kw = {**DEF, **self.kw}
        self.name = "memtrf"
        if self.kw["init"]:                                        # R3 retrofit: cortex weights of an A0 state, fresh optimiser
            sd = torch.load(self.kw["init"], map_location=self.dev, weights_only=False)
            self.model.gpt.load_state_dict(sd["model"])
            self.steps = 0

    def _lr(self):
        if self.kw["init"]:
            s, w = self.steps + 1, max(1, int(self.kw["rwarm"]))
            return self.kw["lr"] * min(1.0, s / w)
        return super()._lr()

    def _make_model(self):
        self.kw = {**self._kw0, **self.kw, "prefix": self.P}
        return MemModel(self.V, self.arch, self.kw)

    def _new_store(self, B, cap):
        H = self.arch["H"]
        return MStore(B, cap, H, self.arch["d"] // H, self.dev)

    def _fwd(self, ids, npre, keep_from, learn, store_on, want_pos=None, tell_slot=None):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            lg, pend = self.model(ids, npre, keep_from, self.win, self.store, learn, store_on)
        self.last = None
        return lg, pend

    def stats(self):
        out = super().stats()
        out["gate_mean"] = float(torch.sigmoid(self.model.gate.detach()).mean())
        return out


def build(V, args, device):
    return MemTrfLearner(V, dict(args.kw), args.seed, device)
