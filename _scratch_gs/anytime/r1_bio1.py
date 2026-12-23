"""r1_bio1: Synaptic tag-and-capture consolidation (TAC) read-out on tfm_small. KNOWN-family anytime candidate (EMA + a
per-synapse surprise gate). tfm.py is NOT edited; subclass of TfmLearner.

Training is unchanged (AdamW const lr, exactly tfm_small). Per float param, three fp32 buffers: s (consolidated copy, init = w),
m (short drift trace, init 0), u (history of drift power, init 0). After every step (window k, 4096 tokens):
    d = w - s
    m <- b_m m + (1-b_m) d,                 b_m = 0.5^(1/H_m_windows)
    S = m^2 / (u + floor),                  floor = floor_rel * mean_tensor(u) + 1e-30    (S ~ 1 when stationary)
    u <- b_u u + (1-b_u) m^2,               half-life h_u = min(H_u, max(win, ramp*tokens_seen))   (u updated AFTER S)
    g = clamp((S - kappa)/kappa, 0, 1)
    s <- s + (c0 + c_cap*g) * d,            c0 = 1 - 0.5^(win/h_s), h_s = min(H_s, max(win, ramp*tokens_seen))
Read-out (eval_mat and, by default, probe): r = s + g(m,u) * (w - s), g recomputed from stored m,u (floor from current u).
The read is a pointer swap restored in a finally block; training after a read is bit-identical to no read.
Nothing here reads max-tokens, the checkpoint list or the read schedule; the only clock is tokens_seen (the learner's own count).

kw: all tfm kw plus tac = {} / absent -> OFF (byte-identical tfm). tac keys (defaults): H_m_windows 8, H_u_tokens 1e6, H_s_tokens 1e6,
ramp 0.25, kappa 4.0, c_cap 0.25, floor_rel 1e-6, probe_on "read" | "raw", raw_too true (log raw_/s_ held-outs).
Recorded simplification: S/g use the u AFTER the latest update at read time (b_u ~ 1, negligible); the floor at read time uses current u.
"""
import copy
import os

import torch

from brain.experiments import growth_yardstick as gy

_TFM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plugins", "tfm.py")
tfm = gy.load_plugin(_TFM)
EVAL_NAMES = ("heldout", "control", "first1M")
TAC_DEF = {"H_m_windows": 8.0, "H_u_tokens": 1e6, "H_s_tokens": 1e6, "ramp": 0.25, "kappa": 4.0, "c_cap": 0.25,
           "floor_rel": 1e-6, "probe_on": "read", "raw_too": True}


def _group(name):
    if name.startswith(("emb", "pos")):
        return "embedding"
    if ".qkv." in name or ".proj." in name:
        return "attn"
    if ".fc." in name or ".out." in name:
        return "mlp"
    return "ln_bias"


class TACLearner(tfm.TfmLearner):
    def __init__(self, V, kw, seed, device):
        kw = dict(kw)
        tac = kw.pop("tac", None)
        super().__init__(V, kw, seed, device)
        self.tac = None
        if not tac:
            return
        self.tac = {**TAC_DEF, **tac}
        assert self.tac["probe_on"] in ("read", "raw")
        self.params = list(self.model.parameters())
        self.groups = [_group(n) for n, _ in self.model.named_parameters()]
        with torch.no_grad():
            self.s = [p.detach().clone() for p in self.params]
            self.m = [torch.zeros_like(p) for p in self.params]
            self.u = [torch.zeros_like(p) for p in self.params]
        self.tokens = 0
        self._calls, self._extra = 0, {}
        self.name = "tac_k%g_%s" % (self.tac["kappa"], self.name)

    # ---- helpers
    def _g(self, m, u):
        t = self.tac
        if t["kappa"] == float("inf"):
            return torch.zeros_like(m)
        fl = t["floor_rel"] * u.mean() + 1e-30
        S = m * m / (u + fl)
        return ((S - t["kappa"]) / t["kappa"]).clamp_(0.0, 1.0)

    def step(self, x):
        ce = super().step(x)
        if self.tac is None:
            return ce
        self._tac_update(x)
        return ce

    @torch.no_grad()
    def _tac_update(self, x):
        t = self.tac
        win = float(x.shape[0] * (x.shape[1] - 1))
        self.tokens += int(win)
        ramp_h = max(win, t["ramp"] * self.tokens)
        b_m = 0.5 ** (1.0 / t["H_m_windows"])
        b_u = 0.5 ** (win / min(t["H_u_tokens"], ramp_h))
        c0 = 1.0 - 0.5 ** (win / min(t["H_s_tokens"], ramp_h))
        for p, s, m, u in zip(self.params, self.s, self.m, self.u):
            d = p.detach() - s
            m.lerp_(d, 1.0 - b_m)
            msq = m * m
            g = self._g(m, u)                      # S measured against the PAST u
            u.lerp_(msq, 1.0 - b_u)
            s.addcmul_(g.mul_(t["c_cap"]).add_(c0), d)
            del d, msq, g
        self._calls = 0

    def fork(self):
        f = copy.deepcopy(self)
        f.net = tfm._Net(f)
        return f

    @torch.no_grad()
    def _read_buf(self):
        out = []
        for p, s, m, u in zip(self.params, self.s, self.m, self.u):
            g = self._g(m, u)
            out.append(torch.lerp(s, p.detach(), g))   # s + g (w - s)
        return out

    def _swap(self, buf):
        old = [p.data for p in self.params]
        for p, b in zip(self.params, buf):
            p.data = b
        return old

    def _restore(self, old):
        for p, o in zip(self.params, old):
            p.data = o

    def _eval_with(self, buf, M, skip, chunk):
        old = self._swap(buf)
        try:
            return tfm.TfmLearner.eval_mat(self, M, skip, chunk)
        finally:
            self._restore(old)

    def eval_mat(self, M, skip, chunk=64):
        if self.tac is None:
            return super().eval_mat(M, skip, chunk)
        v = self._eval_with(self._read_buf(), M, skip, chunk)
        nm = EVAL_NAMES[self._calls] if self._calls < len(EVAL_NAMES) else "eval%d" % self._calls
        if self.tac["raw_too"]:
            self._extra["raw_" + nm] = tfm.TfmLearner.eval_mat(self, M, skip, chunk)
            self._extra["s_" + nm] = self._eval_with(self.s, M, skip, chunk)
        self._calls += 1
        return v

    def probe(self, P, cols, fx):
        if self.tac is None or self.tac["probe_on"] == "raw":
            return super().probe(P, cols, fx)
        old = self._swap(self._read_buf())
        try:
            return super().probe(P, cols, fx)
        finally:
            self._restore(old)

    @torch.no_grad()
    def stats(self):
        out = super().stats()
        if self.tac is None:
            return out
        acc = {}
        for gname, m, u in zip(self.groups, self.m, self.u):
            g = self._g(m, u)
            a = acc.setdefault(gname, [0.0, 0.0, 0])
            a[0] += float((g > 0).sum()); a[1] += float(g.sum()); a[2] += g.numel()
        for k, (nz, sm, n) in acc.items():
            out["tag_frac_" + k] = nz / n
            out["tag_mean_" + k] = sm / n
        out.update(self._extra)
        self._extra = {}
        return out

    def info(self):
        return {**super().info(), "tac": self.tac}


def build(V, args, device):
    return TACLearner(V, args.kw, args.seed, device)
