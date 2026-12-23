"""r1_dyn2: Restoring-force gate (RFG) read-out on tfm_small. Subclass of tfm.TfmLearner; tfm.py untouched.

Training is unchanged (the gate only READS the clipped gradient before opt.step); only the eval/probe weights differ:
    read_l = theta_l - beta_l (theta_l - mu_l),  mu = slow EMA of weights (ema.py ramp, own token count only).
Gate per tensor: c_l = cos(g_l, theta_l - mu_l) (g fresh: score-then-learn); C <- EMA_hc(c); if C>0: Cref <- EMA_hr(C);
beta_l = clip(C / (gamma*Cref + 1e-6), 0, 1). Re-anchor: tensors with beta < reanchor get mu <- theta - beta (theta - mu).
Inputs are only own gradients, weights and own token count (no max_tokens / checkpoint schedule is ever read).
kw (default OFF = byte-identical, no buffers): rfg, rfg_H 1e6, rfg_ramp 0.25, rfg_hc 16, rfg_hr 256, rfg_gamma 0.5,
rfg_reanchor 0.5 (0 = off), raw_too true. DEVIATION (absorbing state found in the CPU test: re-anchoring mu to theta makes theta-mu = 0 so the gate could never recover): the gate
measures d against m2, a plain ramped EMA that is never re-anchored; mu (the read average) is re-anchored and its ramp counts tokens since its
last re-anchor (per tensor). Simplest-faithful choices: Cref starts at 0 (so beta=1 on the first positive C);
mu lerp uses the same beta_ema for every tensor; mu initialised at the init weights (ramp makes the early lag small).
"""
import copy
import os

import torch
import torch.nn.functional as F

from brain.experiments import growth_yardstick as gy

_TFM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plugins", "tfm.py")
tfm = gy.load_plugin(_TFM)
RKEYS = ("rfg", "rfg_H", "rfg_ramp", "rfg_hc", "rfg_hr", "rfg_gamma", "rfg_reanchor", "raw_too", "name_tag")
EVAL_NAMES = ("heldout", "control", "first1M")


class RFGLearner(tfm.TfmLearner):
    def __init__(self, V, kw, seed, device):
        self.r = {"rfg": False, "rfg_H": 1e6, "rfg_ramp": 0.25, "rfg_hc": 16, "rfg_hr": 256, "rfg_gamma": 0.5,
                  "rfg_reanchor": 0.5, "raw_too": True, **{k: kw[k] for k in RKEYS if k in kw}}
        super().__init__(V, {k: v for k, v in kw.items() if k not in RKEYS}, seed, device)
        self.rtokens, self._calls, self._extra = 0, 0, {}
        if self.r["rfg"]:
            self.params = list(self.model.parameters())
            self.pnames = [n for n, _ in self.model.named_parameters()]
            n = len(self.params)
            with torch.no_grad():
                self.mu = [p.detach().clone() for p in self.params]
            z = lambda: torch.zeros(n, device=self.dev)
            self.C, self.Cref, self.beta, self.age = z(), z(), z(), z()
            with torch.no_grad():
                self.m2 = [p.detach().clone() for p in self.params]     # gate reference: plain ramped EMA, never re-anchored
            self.name = "rfg_H%g_hc%d_g%g_%s" % (self.r["rfg_H"] / 1e6 if self.r["rfg_H"] >= 1e5 else self.r["rfg_H"],
                                                 self.r["rfg_hc"], self.r["rfg_gamma"], self.name)

    # ---- training: identical to tfm.TfmLearner.step, plus a read-only gate between clip and opt.step
    def step(self, x):
        if not self.r["rfg"]:
            return super().step(x)
        inp, tgt = x[:, :-1], x[:, 1:]
        ctx = inp if self.prev is None or self.prev.shape[0] != inp.shape[0] else torch.cat([self.prev, inp], 1)
        lg = self._logits(ctx, ctx.shape[1] - inp.shape[1])
        loss = F.cross_entropy(lg.float().reshape(-1, self.V), tgt.reshape(-1))
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.kw["clip"])
        for g in self.opt.param_groups:
            g["lr"] = self._lr()
        self._gate()
        self.opt.step()
        self.steps += 1
        self.prev = inp[:, -self.P:].detach().clone()
        self._mu_update(x.shape[0] * (x.shape[1] - 1))
        return loss.detach()

    @torch.no_grad()
    def _gate(self):
        r = self.r
        gs = [p.grad if p.grad is not None else torch.zeros_like(p) for p in self.params]
        d = torch._foreach_sub([p.detach() for p in self.params], self.m2)
        a = torch.stack([s.sum() for s in torch._foreach_mul(gs, d)]).float()
        gn = torch.stack(torch._foreach_norm(gs)).float()
        dn = torch.stack(torch._foreach_norm(d)).float()
        c = a / (gn * dn + 1e-12)
        self.C += (1 - 0.5 ** (1.0 / r["rfg_hc"])) * (c - self.C)
        self.Cref += (1 - 0.5 ** (1.0 / r["rfg_hr"])) * torch.where(self.C > 0, self.C - self.Cref, torch.zeros_like(c))
        self.beta = (self.C / (r["rfg_gamma"] * self.Cref + 1e-6)).clamp(0, 1)

    @torch.no_grad()
    def _mu_update(self, ntok):
        r = self.r
        self.rtokens += ntok
        h = min(r["rfg_H"], max(float(ntok), r["rfg_ramp"] * self.rtokens))
        be = 0.5 ** (ntok / h)
        theta = [p.detach() for p in self.params]
        torch._foreach_lerp_(self.m2, theta, 1.0 - be)
        self.age += ntok
        h_l = (r["rfg_ramp"] * self.age).clamp(min=float(ntok), max=float(r["rfg_H"]))
        w = 1.0 - 0.5 ** (ntok / h_l)                                   # per-tensor ramp since its last re-anchor
        if r["rfg_reanchor"] > 0:
            m = self.beta < r["rfg_reanchor"]
            w = torch.where(m, 1.0 - self.beta, w)                       # mu <- theta - beta (theta - mu)
            self.age = torch.where(m, torch.zeros_like(self.age), self.age)
        for i, (mu, th) in enumerate(zip(self.mu, theta)):
            mu.lerp_(th, w[i])

    def fork(self):
        f = copy.deepcopy(self)
        f.net = tfm._Net(f)
        return f

    def _read(self):
        return [p.detach() - b * (p.detach() - m) for p, m, b in zip(self.params, self.mu, self.beta)]

    def _swap(self, buf):
        old = [p.data for p in self.params]
        for p, b in zip(self.params, buf):
            p.data = b
        return old

    def _restore(self, old):
        for p, o in zip(self.params, old):
            p.data = o

    @torch.no_grad()
    def eval_mat(self, M, skip, chunk=64):
        if not self.r["rfg"]:
            return super().eval_mat(M, skip, chunk)
        nm = EVAL_NAMES[self._calls] if self._calls < len(EVAL_NAMES) else "eval%d" % self._calls
        self._calls += 1
        if self.r["raw_too"]:
            self._extra["raw_" + nm] = super().eval_mat(M, skip, chunk)
        old = self._swap(self._read())
        try:
            return super().eval_mat(M, skip, chunk)
        finally:
            self._restore(old)

    @torch.no_grad()
    def probe(self, P, cols, fx):
        if not self.r["rfg"]:
            return super().probe(P, cols, fx)
        old = self._swap(self._read())
        try:
            return super().probe(P, cols, fx)
        finally:
            self._restore(old)

    def stats(self):
        s = super().stats()
        self._calls = 0
        if not self.r["rfg"]:
            return s
        b = self.beta.float().cpu()
        q = torch.quantile(b, torch.tensor([0.1, 0.5, 0.9]))
        s.update(self._extra)
        self._extra = {}
        s.update({"rfg_beta_q10": float(q[0]), "rfg_beta_q50": float(q[1]), "rfg_beta_q90": float(q[2]),
                  "rfg_frac_beta_lt_half": float((b < 0.5).float().mean()), "rfg_C_mean": float(self.C.mean())})
        for grp in ("emb", "pos", "blocks", "lnf", "c", "qkv", "fc", "ln"):
            idx = [i for i, n in enumerate(self.pnames) if (n == grp or n.startswith(grp + ".") or ("." + grp) in n)]
            if idx:
                s["rfg_beta_" + grp] = float(b[idx].mean())
        return s

    def info(self):
        return {**super().info(), "rfg": self.r}


def build(V, args, device):
    return RFGLearner(V, args.kw, args.seed, device)
