"""Born-with-hippocampus (BH) plugin: tfm_small cortex + a FIXED one-shot hippocampus read through a learned
hippocampal-read (HR) sublayer. SPEC.md section 1. Run with the yardstick-style API:

    kw: hippo on|off|retrofit, sep rand|cos, wq learn|frozen, age 1|0, null 1|0, gate all|nll_q, cortex_freeze 0|1,
        M, N_exp, k, m, l_w, l_r, qd (interface width, 128), sleep_every, sleep_slots, sleep_steps, rekey, init (path),
        size small|medium|tiny or d/L/H, lr, wd, warmup, clip, B (rows of the initial life, 64)

hippo=off is the tfm_small learner byte for byte (inherits tfm.TfmLearner) plus the battery API.
Writes are fixed and one-shot: the code and value come out of the forward pass, detached, and are appended after the
optimiser step (score-then-learn). No gradient flows through any write. The cortex learns only through the read path.
"""
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bhcommon as bc                                          # noqa: E402
from bhcommon import tfm                                       # noqa: E402

DEF = {"hippo": "on", "sep": "rand", "wq": "learn", "age": 1, "null": 1, "gate": "all", "cortex_freeze": 0,
       "M": 16384, "N_exp": 2048, "k": 32, "m": 8, "l_w": 3, "l_r": 4, "qd": 128, "rb": 8, "gate_q": 0.10,
       "gate_cap": 16, "sleep_every": 0, "sleep_slots": 512, "sleep_steps": 200, "rekey": 1, "init": None,
       "rwarm": 50, "hr_scale": 1, "debug": 0, "beta0": 8.0, "onull0": 0.1, "m_warm": 8, "m_warm_until": 0, "shuf_vals": 0,
       # round 3 (R3_DESIGN.md); every knob below acts only with key=conj / read=reinst (defaults = byte-identical)
       "key": "prev", "k_i": 16, "l_i": 1, "trace_L": 8, "nu": "hab", "n0": 1.0, "homeo": 0, "homeo_g": 1.0,
       "homeo_decay": 0.99, "cnt_hl": 244, "read": "attn", "theta": 0.5, "kappa": 20.0, "fam": 1}


# ------------------------------------------------------------------------------------------------ store
class HStore:
    """Per-row FIFO ring of M slots. Every row writes the same number of slots per window, so one scalar pointer."""

    def __init__(self, B, cap, d, k, dev, keep_ctx=False, dense=False):
        self.B, self.cap, self.k, self.d, self.dev = B, cap, k, d, dev
        self.codes = torch.zeros(B, cap, k, dtype=torch.float16 if dense else torch.int16, device=dev)
        self.vals = torch.zeros(B, cap, d, dtype=torch.bfloat16, device=dev)
        self.sw = torch.full((B, cap), -1, dtype=torch.int32, device=dev)          # window written (-1 = empty)
        self.rc = torch.zeros(B, cap, dtype=torch.int32, device=dev)               # read counts
        self.ctxi = torch.zeros(B, cap, 8, dtype=torch.int16, device=dev) if keep_ctx else None
        self.ptr, self.count = 0, 0

    def commit(self, pend, win):
        if pend is None:
            return
        n = pend["codes"].shape[1]
        idx = (self.ptr + torch.arange(n, device=self.dev)) % self.cap
        self.codes[:, idx] = pend["codes"]
        self.vals[:, idx] = pend["vals"]
        self.sw[:, idx] = win
        self.rc[:, idx] = 0
        if self.ctxi is not None and pend.get("ctxi") is not None:
            self.ctxi[:, idx] = pend["ctxi"]
        self.ptr = (self.ptr + n) % self.cap
        self.count += n

    def fill_frac(self):
        return min(self.count, self.cap) / self.cap

    def clone(self):
        c = HStore.__new__(HStore)
        c.__dict__.update(self.__dict__)
        for a in ("codes", "vals", "sw", "rc", "ctxi"):
            v = getattr(self, a)
            setattr(c, a, None if v is None else v.clone())
        return c


def slot_of(win, col, cap, M_total=None):
    """ring slot (write counter % cap) written for the input token at (window win, col) of a life whose first
    window had no prefix (63 writes)."""
    c = (col - 1) if win == 0 else 63 + (win - 1) * 64 + col
    return c % cap


# ------------------------------------------------------------------------------------------------ model
class HModel(nn.Module):
    def __init__(self, V, arch, kw, seed):
        super().__init__()
        d, H = arch["d"], arch["H"]
        self.kw, self.arch, self.H, self.d = kw, arch, H, d
        self.seed = seed
        self.gpt = tfm.GPT(V, d, arch["L"], H, ctx=2 * int(kw["prefix"]))
        self.on = kw["hippo"] in ("on", "retrofit")
        self.conj = self.reinst = False
        if not self.on:
            return
        qd, N = int(kw["qd"]), int(kw["N_exp"])
        self.Wq = nn.Linear(d, qd, bias=False)
        if kw["wq"] == "frozen":
            self.Wq.weight.requires_grad_(False)
        g = torch.Generator().manual_seed(seed * 31 + 7)
        self.register_buffer("R", torch.randn(N, qd, generator=g) / math.sqrt(qd))
        self.ln_r, self.ln_u = nn.LayerNorm(d), nn.LayerNorm(d)
        self.Qr, self.Kr, self.Vr, self.Or = (nn.Linear(d, d) for _ in range(4))
        nn.init.zeros_(self.Or.weight); nn.init.zeros_(self.Or.bias)
        self.age = nn.Embedding(16, d); self.ov = nn.Embedding(8, d)
        nn.init.normal_(self.age.weight, 0, 0.02); nn.init.normal_(self.ov.weight, 0, 0.02)
        if int(kw["age"]) == 0:
            self.age.weight.requires_grad_(False); nn.init.zeros_(self.age.weight)
        self.conj = kw["key"] == "conj"
        self.reinst = kw["read"] == "reinst"
        if not self.reinst:
            self.nk = nn.Parameter(torch.randn(d) * 0.02); self.nv = nn.Parameter(torch.randn(d) * 0.02)
            self.beta = nn.Parameter(torch.full((), float(kw["beta0"])))
            self.onull = nn.Parameter(torch.full((), float(kw["onull0"])))       # NULL's learned overlap threshold
            if int(kw["null"]) == 0:
                self.nk.requires_grad_(False); self.nv.requires_grad_(False)
                nn.init.zeros_(self.nk); nn.init.zeros_(self.nv)
        else:                                                   # no NULL slot anywhere in the graph (R3 F2)
            self.beta = nn.Parameter(torch.full((), float(kw["beta0"])))
            self.fam_emb = nn.Embedding(16, d)                  # familiarity read-out; zero-init so step 0 == plain cortex
            nn.init.zeros_(self.fam_emb.weight)
            if not int(kw["fam"]):
                self.fam_emb.weight.requires_grad_(False)
        if self.conj:
            assert int(kw["sleep_every"]) == 0 and kw["sep"] == "rand"
            g2 = torch.Generator().manual_seed(seed * 31 + 11)       # separate generator: R / Wq draws are unchanged
            self.register_buffer("Ri", torch.randn(N, qd, generator=g2) / math.sqrt(qd))
            self.register_buffer("Wi", torch.randn(qd, d, generator=g2) / math.sqrt(d))
            kc, ki = int(kw["k"]) - int(kw["k_i"]), int(kw["k_i"])
            self.register_buffer("act", torch.stack([torch.full((N,), kc / N), torch.full((N,), ki / N)]))
            self.register_buffer("cnt", torch.zeros(V))
            self.register_buffer("cn", torch.zeros(()))                 # EMA normaliser (bias correction of cnt)

    @torch.no_grad()
    def encode(self, ids):
        """write-side state of short spans (sleep re-key): (hw [B,n,d], z [B,n,N]) with no store."""
        g = self.gpt
        x = g.emb(ids) + g.pos(torch.arange(ids.shape[1], device=ids.device))
        for b in g.blocks[:int(self.kw["l_w"])]:
            x = b(x)
        return x, self._z(x)

    # ---- code
    def _trace(self, hi, ids):
        """item trace e_p = sum_j nu_j LN(h_li[j]) / sum_j nu_j over j in (p-L, p] (causal), nu_j = 1/(1 + n(x_j)/n0)
        (repetition suppression, n = EMA count of the token id over the learner's own input stream)."""
        d = hi.shape[-1]
        L = int(self.kw["trace_L"])
        h = F.layer_norm(hi.float(), (d,))
        if self.kw["nu"] == "hab":
            nu = 1.0 / (1.0 + self.cnt[ids] / self.cn.clamp(min=1e-6) / float(self.kw["n0"]))
        else:
            nu = torch.ones(ids.shape, device=ids.device)
        cs = torch.cumsum(h * nu.unsqueeze(-1), 1)
        cw = torch.cumsum(nu, 1)
        num = cs - F.pad(cs, (0, 0, L, 0))[:, :cs.shape[1]]
        den = cw - F.pad(cw, (L, 0))[:, :cw.shape[1]]
        return num / (den.unsqueeze(-1) + 1e-6)

    def _hom(self, z, row):
        """homeostatic k-WTA: z_n - g log(a_n / a*), the same fixed rule at write and read with the current a."""
        if not int(self.kw["homeo"]):
            return z
        k = (int(self.kw["k"]) - int(self.kw["k_i"]), int(self.kw["k_i"]))[row]
        a = self.act[row].clamp(min=1e-6)
        return z - float(self.kw["homeo_g"]) * torch.log(a / (k / a.shape[0]))

    def _z(self, hw, ids=None, hi=None):
        """soft/hard code logits z = R @ LN(Wq hw). fp32, outside autocast. key=conj: [context half | item half] (2N units)."""
        if self.conj:
            with torch.autocast("cuda", enabled=False):
                q = F.layer_norm(F.linear(hw.float(), self.Wq.weight.float()), (self.Wq.out_features,))
                zc = self._hom(q @ self.R.t(), 0)
                e = F.layer_norm(F.linear(self._trace(hi, ids), self.Wi), (self.Wi.shape[0],))
                zi = self._hom(e @ self.Ri.t(), 1)
                return torch.cat([zc, zi], -1)
        with torch.autocast("cuda", enabled=False):
            if self.kw["sep"] == "cos":
                return F.normalize(F.layer_norm(self.Wq(hw.float()), (self.Wq.out_features,)), dim=-1)
            q = F.layer_norm(F.linear(hw.float(), self.Wq.weight.float()), (self.Wq.out_features,))
            return q @ self.R.t()

    def forward(self, ids, npre, keep_from, wnow, store, learn, store_on=True, want_pos=None, tell_slot=None):
        kw, g = self.kw, self.gpt
        B, n = ids.shape
        x = g.emb(ids) + g.pos(torch.arange(n, device=ids.device))
        L = len(g.blocks)
        lw, lr_ = int(kw["l_w"]), int(kw["l_r"])
        hw, z, last, hi = None, None, None, None
        if self.conj and int(kw["l_i"]) == 0:
            hi = x
        for i, b in enumerate(g.blocks):
            x = b(x)
            if self.conj and i + 1 == int(kw["l_i"]):
                hi = x
            if self.on and i + 1 == lw:
                hw = x
                z = self._z(hw, ids, hi) if self.conj else self._z(hw)
            if self.on and i + 1 == lr_:
                x, last = self._read(x, z, npre, wnow, store, store_on, want_pos, tell_slot)
        self._last = last
        lg = g.lnf(x[:, keep_from:]) @ g.emb.weight.T + g.c
        pend = None
        if self.on and store_on:
            pend = self._pend(ids, hw, z, lg, npre, keep_from)
            if self.conj and learn and self.training:
                self._upd_stats(ids, npre, pend)
        return lg, pend

    @torch.no_grad()
    def _upd_stats(self, ids, npre, pend):
        """learner-owned statistics, updated AFTER the window was scored and only while learning (never in a
        read-only battery life): token-count EMA (repetition suppression) and unit-rate EMA (homeostasis)."""
        new = ids[:, npre:]
        cnt = torch.bincount(new.reshape(-1), minlength=self.cnt.shape[0]).float() * (4096.0 / new.numel())
        dc = 0.5 ** (1.0 / float(self.kw["cnt_hl"]))
        self.cnt.mul_(dc).add_(cnt * (1 - dc))
        self.cn.mul_(dc).add_(1 - dc)
        N = self.act.shape[1]
        kc = int(self.kw["k"]) - int(self.kw["k_i"])
        c = pend["codes"].long()                                           # [B, P, k]
        fc = torch.bincount(c[..., :kc].reshape(-1), minlength=N).float() / c[..., 0].numel()
        fi = torch.bincount((c[..., kc:] - N).reshape(-1), minlength=N).float() / c[..., 0].numel()
        da = float(self.kw["homeo_decay"])
        self.act.mul_(da).add_(torch.stack([fc, fi]) * (1 - da))

    # ---- write payload (detached, fixed rule)
    @torch.no_grad()
    def _pend(self, ids, hw, z, lg, npre, keep_from):
        kw = self.kw
        B, n = ids.shape
        dev = ids.device
        j0 = npre if npre > 0 else 1
        if kw["gate"] == "nll_q":
            cand = torch.arange(npre + 1, n, device=dev)
            nl = F.cross_entropy(lg[:, cand - 1 - keep_from].float().reshape(-1, lg.shape[-1]),
                                 ids[:, cand].reshape(-1), reduction="none").view(B, -1)
            ns = min(int(kw["gate_cap"]), max(1, math.ceil(float(kw["gate_q"]) * len(cand))))
            pos = cand[nl.topk(ns, -1).indices]                                  # [B, ns]
        else:
            pos = torch.arange(j0, n, device=dev).unsqueeze(0).expand(B, -1)    # [B, n-j0]
        ar = torch.arange(B, device=dev)[:, None]
        zk = z.detach()[ar, pos - 1]                                             # key = state at t-1
        if kw["sep"] == "cos":
            codes = zk.to(torch.float16)
        elif self.conj:
            Nn, ki = self.R.shape[0], int(kw["k_i"])
            codes = torch.cat([zk[..., :Nn].topk(int(kw["k"]) - ki, -1).indices,
                               zk[..., Nn:].topk(ki, -1).indices + Nn], -1).to(torch.int16)
        else:
            codes = zk.topk(int(kw["k"]), -1).indices.to(torch.int16)
        vals = hw.detach()[ar, pos].to(torch.bfloat16)
        ctxi = None
        if int(kw["sleep_every"]) > 0:
            offs = torch.arange(-7, 1, device=dev)
            ci = (pos.unsqueeze(-1) + offs).clamp(min=0)
            ctxi = ids[ar.unsqueeze(-1), ci].to(torch.int16)
        return {"codes": codes, "vals": vals, "ctxi": ctxi}

    def _ctil(self, z):
        """soft query code from code logits z [..., N]: top-k units weighted by relu(z - (k+1)-th), normalised to 1
        (key=conj: each half normalised to 0.5, so o in [0, 1] as before)."""
        kw = self.kw
        k = int(kw["k"])
        if kw["sep"] == "cos":
            return z
        if self.conj:
            Nn, ki = self.R.shape[0], int(kw["k_i"])
            parts = []
            for zz_, kh in ((z[..., :Nn], k - ki), (z[..., Nn:], ki)):
                tv, ti = zz_.topk(kh + 1, -1)
                c_ = torch.zeros_like(zz_).scatter(-1, ti[..., :kh], F.relu(tv[..., :kh] - tv[..., kh:kh + 1]))
                parts.append(0.5 * c_ / (c_.sum(-1, keepdim=True) + 1e-6))
            return torch.cat(parts, -1)
        tv, ti = z.topk(k + 1, -1)
        thr = tv[..., k:k + 1]
        ctil = torch.zeros_like(z).scatter(-1, ti[..., :k], F.relu(tv[..., :k] - thr))
        return ctil / (ctil.sum(-1, keepdim=True) + 1e-6)

    # ---- hippocampal read
    def _read(self, x, z, npre, wnow, store, store_on, want_pos, tell_slot):
        kw = self.kw
        B, n, d = x.shape
        dev = x.device
        k, m, N = int(kw["k"]), int(kw["m"]), z.shape[-1]
        H, dh = self.H, d // self.H
        with torch.autocast("cuda", enabled=False):
            ctil = self._ctil(z)
        posw = torch.full((n,), wnow, dtype=torch.int32, device=dev)
        posw[:npre] = wnow - 1
        mm = m
        if int(kw["m_warm_until"]) > 0 and self.training_steps < int(kw["m_warm_until"]):
            mm = int(kw["m_warm"])
        mm = min(mm, store.cap)
        have = bool(store_on and store.count > 0)
        cos = kw["sep"] == "cos"
        sel = torch.zeros(B, n, mm if have else 0, dtype=torch.long, device=dev)
        valid = torch.zeros(B, n, mm if have else 0, dtype=torch.bool, device=dev)
        if have:
            with torch.no_grad():
                dt = torch.float16 if dev.type == "cuda" else torch.float32
                rb = int(kw["rb"])
                for r0 in range(0, B, rb):
                    sl = slice(r0, min(B, r0 + rb))
                    sw = store.sw[sl]
                    vis = (sw >= 0).unsqueeze(1) & (sw.unsqueeze(1) < posw.view(1, n, 1))
                    if cos:
                        o = torch.bmm(ctil[sl].detach().to(dt), store.codes[sl].to(dt).transpose(1, 2)).float()
                    else:
                        cidx = store.codes[sl].long()
                        Dn = torch.zeros(cidx.shape[0], store.cap, N, dtype=dt, device=dev)
                        Dn.scatter_(2, cidx, 1.0)
                        o = torch.bmm(ctil[sl].detach().to(dt), Dn.transpose(1, 2)).float()
                        del Dn
                    rec = (sw.float() / float(max(1, wnow + 1))).unsqueeze(1) * 1e-6
                    o = torch.where(vis, o + rec, torch.full_like(o, -2.0))
                    ov, oi = o.topk(mm, -1)
                    sel[sl], valid[sl] = oi, ov > -1.5
                    del o
            if self._oracle is not None:                       # diagnostic only (addressing.py): force the told slot into the read set
                self._apply_oracle(sel, valid)
            ar = torch.arange(B, device=dev)[:, None, None]
            ksel = store.codes[ar, sel]
            if cos:
                o_top = (ctil.unsqueeze(2) * ksel.float()).sum(-1)
            else:
                o_top = ctil.gather(-1, ksel.long().reshape(B, n, mm * k)).view(B, n, mm, k).sum(-1)
            o_top = torch.where(valid, o_top, torch.zeros_like(o_top))
            if int(kw.get("shuf_vals", 0)):                # control (REMEDY 3): row b reads row pi(b)'s VALUES at the same slots
                vals = store.vals[self._pi(B, dev)[:, None, None], sel]
            else:
                vals = store.vals[ar, sel]
            age = (posw.view(1, n, 1) - store.sw[ar, sel]).clamp(min=1).float()
            ab = torch.floor(torch.log2(age)).clamp(0, 15).long()
            ob = torch.floor(o_top.detach().clamp(min=0).sqrt() * 8).clamp(0, 7).long()
            u = vals.float() + (self.age(ab) if int(kw["age"]) else 0) + self.ov(ob)
            u = self.ln_u(u)
            kk = self.Kr(u).view(B, n, mm, H, dh)
            vv = self.Vr(u).view(B, n, mm, H, dh)
            mm_eff = mm
        else:
            o_top = torch.zeros(B, n, 0, device=dev)
            kk = vv = torch.zeros(B, n, 0, H, dh, device=dev)
            mm_eff = 0
        if self.reinst:
            x, last = self._reinst(x, kk, vv, o_top, valid, sel, have, mm_eff, want_pos, tell_slot)
            return x, last
        nk = self.nk.view(1, 1, 1, H, dh)
        nv = self.nv.view(1, 1, 1, H, dh)
        kk = torch.cat([nk.expand(B, n, 1, H, dh).to(kk.dtype), kk], 2)
        vv = torch.cat([nv.expand(B, n, 1, H, dh).to(vv.dtype), vv], 2)
        q = self.Qr(self.ln_r(x)).view(B, n, H, dh)
        lg = torch.einsum("bnhd,bnmhd->bnhm", q, kk).float() / math.sqrt(dh)
        bias = torch.cat([(self.beta * self.onull).expand(B, n, 1), self.beta * o_top.float()], 2)
        lg = lg + bias.unsqueeze(2)
        msk = torch.cat([torch.ones(B, n, 1, dtype=torch.bool, device=dev), valid], 2).unsqueeze(2)
        a = torch.softmax(lg.masked_fill(~msk, -1e4), -1)
        out = torch.einsum("bnhm,bnmhd->bnhd", a.to(vv.dtype), vv).reshape(B, n, d)
        hr = self.Or(out)
        if int(kw["hr_scale"]):                       # inject at the residual's own RMS scale (scale-free; zero at init)
            hr = hr * x.detach().float().pow(2).mean(-1, keepdim=True).sqrt().to(hr.dtype)
        last_norms = (float(x.detach().norm(dim=-1).mean()), float(hr.detach().norm(dim=-1).mean())) if kw.get("debug") else None
        x = x + hr
        last = None
        with torch.no_grad():
            am = a.float().mean(2)                                        # [B,n,1+mm]
            last = {"null": am[..., 0], "sel": sel, "valid": valid, "o_top": o_top.detach(), "attn": am}
            if kw.get("debug"):
                last["out"] = out.detach(); last["norms"] = last_norms
            if want_pos is not None:
                rows, pos = want_pos
                last["w_null"] = am[rows, pos, 0]
                if tell_slot is not None and mm_eff > 0:
                    ts = torch.as_tensor(tell_slot, device=dev)
                    last["w_hit"] = ((sel[rows, pos] == ts.view(-1, 1)) & valid[rows, pos]).any(-1) & (ts >= 0)
            if int(kw["sleep_every"]) > 0 and have:
                j = am[..., 1:].argmax(-1)
                slot = sel.gather(-1, j.unsqueeze(-1)).squeeze(-1)
                use = (am[..., 1:].max(-1).values > am[..., 0]) & valid.any(-1)
                flat = (torch.arange(B, device=dev).view(B, 1) * store.cap + slot)[use]
                store.rc.view(-1).index_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
        return x, last

    def _reinst(self, x, kk, vv, o_top, valid, sel, have, mm_eff, want_pos, tell_slot):
        """read=reinst (R3 F2): cue-driven reinstatement. No NULL slot. Content selection among the m retrieved slots;
        strength s = sigmoid(kappa (o_1 - theta)) is a fixed gate on the best match; FamEmb[bucket(o_1)] is the
        cortex's only view of 'nothing matched'."""
        kw = self.kw
        B, n, d = x.shape
        dev = x.device
        H, dh = self.H, d // self.H
        if True:
            q = self.Qr(self.ln_r(x)).view(B, n, H, dh)
            if have and mm_eff > 0:
                lg = torch.einsum("bnhd,bnmhd->bnhm", q, kk).float() / math.sqrt(dh) + (self.beta * o_top.float()).unsqueeze(2)
                a = torch.softmax(lg.masked_fill(~valid.unsqueeze(2), -1e4), -1)
                out = torch.einsum("bnhm,bnmhd->bnhd", a.to(vv.dtype), vv).reshape(B, n, d)
                o1 = o_top.float().max(-1).values
                anyv = valid.any(-1)
            else:
                a = torch.zeros(B, n, H, 0, device=dev)
                out = torch.zeros(B, n, d, device=dev, dtype=x.dtype)
                o1 = torch.zeros(B, n, device=dev)
                anyv = torch.zeros(B, n, dtype=torch.bool, device=dev)
            s_ = torch.sigmoid(float(kw["kappa"]) * (o1 - float(kw["theta"]))) * anyv.float()
            hr = self.Or(out) * s_.unsqueeze(-1).to(out.dtype)
            if int(kw["hr_scale"]):
                hr = hr * x.detach().float().pow(2).mean(-1, keepdim=True).sqrt().to(hr.dtype)
        x = x + hr
        if int(kw["fam"]):
            bk = torch.floor(o1.detach().clamp(0, 0.999) * 16).long()
            x = x + self.fam_emb(bk).to(x.dtype)
        with torch.no_grad():
            am = a.float().mean(2)                                        # [B,n,mm]
            last = {"null": 1.0 - s_.detach(), "sel": sel, "valid": valid, "o_top": o_top.detach(),
                    "attn": torch.cat([(1.0 - s_.detach()).unsqueeze(-1), am], -1), "s": s_.detach(), "o1": o1.detach()}
            if want_pos is not None:
                rows, pos = want_pos
                last["w_null"] = 1.0 - s_.detach()[rows, pos]               # mass NOT reinstated (1 - s), the analogue of NULL mass
                if tell_slot is not None and mm_eff > 0:
                    ts = torch.as_tensor(tell_slot, device=dev)
                    last["w_hit"] = ((sel[rows, pos] == ts.view(-1, 1)) & valid[rows, pos]).any(-1) & (ts >= 0)
        return x, last

    training_steps = 0
    _pis = None
    _oracle = None                      # None = off (byte-identical); else (rows, pos, slots) long tensors, set by addressing.py only

    def _apply_oracle(self, sel, valid):
        rows, pos, slots = self._oracle
        cur = sel[rows, pos]                                           # [n, mm]
        has = (cur == slots.view(-1, 1)).any(-1)
        j = torch.nonzero(~has).squeeze(-1)
        if len(j):
            sel[rows[j], pos[j], -1] = slots[j]
            valid[rows[j], pos[j], -1] = True

    def _pi(self, B, dev):
        """fixed derangement of B rows seeded with seed+1000 (shuf_vals control)."""
        if self._pis is None:
            self._pis = {}
        if B not in self._pis:
            rs = np.random.RandomState(int(self.seed) + 1000)
            while True:
                p = rs.permutation(B)
                if not (p == np.arange(B)).any():
                    break
            self._pis[B] = torch.as_tensor(p, device=dev)
        return self._pis[B]


# ------------------------------------------------------------------------------------------------ learners
class HCtxLearner(bc.BHLearner):
    name = "hctx"

    def __init__(self, V, kw, seed, device):
        kw = {**DEF, **kw}
        self._kw0 = kw
        super().__init__(V, kw, seed, device)
        self.kw = {**DEF, **self.kw}
        self.name = "bh_%s" % self.kw["hippo"] + ("" if self.kw["sep"] == "rand" else "_" + self.kw["sep"])
        if self.kw["hippo"] == "retrofit":
            assert self.kw["init"], "hippo=retrofit needs init=<A0 state path>"
            self.load_gpt(self.kw["init"])

    def _make_model(self):
        kw = {**DEF, **self._kw0, **self.kw} if hasattr(self, "_kw0") else self.kw
        kw = {**kw, "prefix": self.P}
        self.kw = kw
        m = HModel(self.V, self.arch, kw, self.seed)
        if int(kw["cortex_freeze"]):
            for p in m.gpt.parameters():
                p.requires_grad_(False)
        return m

    def _new_store(self, B, cap):
        cos = self.kw["sep"] == "cos"
        return HStore(B, cap, self.arch["d"], int(self.kw["qd"]) if cos else int(self.kw["k"]), self.dev,
                      keep_ctx=int(self.kw["sleep_every"]) > 0, dense=cos)

    def _fwd(self, ids, npre, keep_from, learn, store_on, want_pos=None, tell_slot=None):
        self.model.training_steps = self.steps
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            lg, pend = self.model(ids, npre, keep_from, self.win, self.store, learn, store_on, want_pos, tell_slot)
        self.last = self.model._last
        return lg, pend

    def _lr(self):
        if self.kw["hippo"] == "retrofit":                         # fresh optimiser on pretrained weights: short warmup
            s, w = self.steps + 1, max(1, int(self.kw["rwarm"]))
            return self.kw["lr"] * min(1.0, s / w)
        return super()._lr()

    def load_gpt(self, path):
        sd = torch.load(path, map_location=self.dev, weights_only=False)
        self.model.gpt.load_state_dict(sd["model"] if sd.get("kind") != "HCtxLearner" else
                                       {k[4:]: v for k, v in sd["model"].items() if k.startswith("gpt.")})
        self.steps = 0

    def stats(self):
        out = super().stats()
        if self.model.on:
            out.update({"Or_abs": float(self.model.Or.weight.detach().abs().mean()), "beta": float(self.model.beta.detach()),
                        "age_abs": float(self.model.age.weight.detach().abs().mean())})
        return out

    def info(self):
        out = super().info()
        out["n_params_gpt"] = sum(p.numel() for p in self.model.gpt.parameters())
        return out

    def hit_slot(self, win, col):
        return slot_of(win, col, self.store.cap)

    def step(self, x, wt=None):
        ce = super().step(x, wt)
        se = int(self.kw["sleep_every"])
        if se and self.win % se == 0:
            self.sleep()
        return ce

    def sleep(self, steps=None):
        """Tier 2. Replay the `sleep_slots` most-read slots' 8-token contexts into the WEIGHTS (plain next-token loss,
        read path off), then (rekey=1) recompute those slots' codes and values under the new encoder. The cortex never
        sees ctx_i during waking. Replay FLOPs are counted in `replay_tokens`."""
        kw = self.kw
        steps = int(kw["sleep_steps"]) if steps is None else steps
        st = self.store
        if st is None or st.ctxi is None or st.count == 0:
            return
        B, cap = st.rc.shape
        score = st.rc.view(-1).float() + torch.rand(B * cap, device=self.dev) * 0.5
        score = torch.where((st.sw.view(-1) >= 0), score, torch.full_like(score, -1.0))
        n = min(int(kw["sleep_slots"]), int((st.sw >= 0).sum()))
        top = score.topk(n).indices
        rows, slots = top // cap, top % cap
        toks = st.ctxi[rows, slots].long()                                     # [n, 8]
        g = torch.Generator(device="cpu").manual_seed(self.steps)
        for _ in range(steps):
            sel = torch.randint(0, n, (min(64, n),), generator=g).to(self.dev)
            ids = toks[sel]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                lg, _ = self.model(ids, 0, 0, 0, st, True, store_on=False)
            loss = F.cross_entropy(lg[:, :-1].float().reshape(-1, self.V), ids[:, 1:].reshape(-1))
            self._update(loss)
            self.replay_tokens = getattr(self, "replay_tokens", 0) + int(ids.numel())
        if int(kw["rekey"]):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                hw, z = self.model.encode(toks)
            kc = z[:, 6]
            st.codes[rows, slots] = (kc.to(torch.float16) if kw["sep"] == "cos"
                                     else kc.topk(int(kw["k"]), -1).indices.to(torch.int16))
            st.vals[rows, slots] = hw[:, 7].to(torch.bfloat16)


# ------------------------------------------------------------------------------------------------ off arm
class OffLearner(tfm.TfmLearner):
    """hippo=off: the tfm learner itself (byte-identical training) + the battery API (new_life, observe, ...)."""

    def __init__(self, V, kw, seed, device):
        kw2 = {k: v for k, v in kw.items() if k not in DEF and k != "B"}
        super().__init__(V, kw2, seed, device)
        self.name = "bh_off"
        self.last_diag, self.win, self.B = None, 0, 64
        self.store = None

    def new_life(self, B):
        self.prev, self.win, self.B = None, 0, B

    def wipe_store(self):
        pass

    def step(self, x, wt=None):
        """wt=None: the tfm step, byte-identical. wt [B, T]: loss = (ce * wt).mean() (REMEDY C1), returns unweighted CE."""
        if wt is None:
            return super().step(x)
        inp, tgt = x[:, :-1], x[:, 1:]
        ctx = inp if self.prev is None or self.prev.shape[0] != inp.shape[0] else torch.cat([self.prev, inp], 1)
        lg = self._logits(ctx, ctx.shape[1] - inp.shape[1])
        ce = F.cross_entropy(lg.float().reshape(-1, self.V), tgt.reshape(-1), reduction="none").view(tgt.shape)
        loss = (ce * wt).mean()
        self.last_wloss = loss.detach()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.kw["clip"])
        for g in self.opt.param_groups:
            g["lr"] = self._lr()
        self.opt.step()
        self.steps += 1
        self.prev = inp[:, -self.P:].detach().clone()
        return ce.mean().detach()

    def hidden(self, ids, keep_from):
        """final (post-lnf) hidden [B, n-keep, d] and logits, no grad."""
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            m = self.model
            x = m.emb(ids) + m.pos(torch.arange(ids.shape[1], device=ids.device))
            for b in m.blocks:
                x = b(x)
            h = m.lnf(x[:, keep_from:])
            return h, h @ m.emb.weight.T + m.c

    def observe(self, x, want, learn=False, tell_slot=None, return_h=False):
        inp = x[:, :-1]
        ctx = inp if self.prev is None or self.prev.shape[0] != inp.shape[0] else torch.cat([self.prev, inp], 1)
        npre = ctx.shape[1] - inp.shape[1]
        w = bc._want(want, self.dev)
        with torch.no_grad():
            h, lg = self.hidden(ctx, npre)
            logp = F.log_softmax(lg[w[:, 0], w[:, 1] - 1].float(), -1) if len(w) else torch.zeros(0, self.V, device=self.dev)
            self.last_h = h
        if learn:
            self.step(x)                           # sets prev; second forward is fine (A7 only)
        else:
            self.prev = inp[:, -self.P:].detach().clone()
        self.win += 1
        return (logp, h) if return_h else logp

    def eval_pair(self, M, skip):
        v = tfm.TfmLearner.eval_mat(self, M, skip)
        return {"heldout_live": v, "heldout_empty": v}

    def fork(self, copy_store=True):
        return super().fork()

    def save_state(self, path):
        torch.save({"model": self.model.state_dict(), "opt": self.opt.state_dict(), "steps": self.steps,
                    "kind": "OffLearner", "kw": self.kw}, path)

    def load_state(self, path, load_opt=True):
        sd = torch.load(path, map_location=self.dev, weights_only=False)
        self.model.load_state_dict(sd["model"])
        if load_opt:
            self.opt.load_state_dict(sd["opt"])
        self.steps = sd["steps"]

    def mem_stats(self):
        return {}


def build(V, args, device):
    kw = dict(args.kw)
    if kw.get("hippo", "on") == "off":
        return OffLearner(V, kw, args.seed, device)
    return HCtxLearner(V, kw, args.seed, device)
