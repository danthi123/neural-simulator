"""r1_math1: noise-normalised per-coordinate shrinkage read (empirical-Bayes cooled twin). Wraps tfm.py (NOT edited).

    --arm plugin --plugin _scratch_gs/anytime/r1_math1.py --plugin-kw '{"size": "small", "lr": 0.001}'

Training is raw AdamW at constant lr, byte-identical to tfm_small (state updates only READ the weights after the step).
Per float param: m_s slow EMA (H_s), m_f fast EMA (H_f), r = EMA of (w - m_f)^2 (H_r), bias-corrected by 1/(1 - prod beta_r).
beta_H = 0.5^(4096 / h_eff), h_eff = min(H, max(4096, ramp * tokens_seen)): a function of the learner's own token count only
(ema.py's ramp). Read: e = w - m_s ; g = clamp(1 - lam * r_hat / (e^2 + 1e-30), 0, 1) ; x_read = m_s + g * e.
Used in eval_mat and (probe_on == 'read') probe. Eval = pointer swap of p.data to a temp buffer, restored in finally.
Forks deep-copy (m_s, m_f, r) and keep updating them. Anti-cheat: no access to max_tokens, checkpoint list or read schedule.
Underspecified choices (simplest faithful): window tokens = x.shape[0]*(x.shape[1]-1) taken from the batch (as ema.py);
"float params" = all model.parameters(); groups by name: embed (tok/pos/out-tied), attn, mlp, ln/other.
kw: slow_half_life_tokens 1e6, fast_half_life_tokens 2e4, noise_half_life_tokens 1e6, lam 4.0, ramp 0.25,
    probe_on 'read'|'raw', raw_too true, name_tag ''.   cool_end / sched asserted absent.
"""
import copy
import os

import torch

from brain.experiments import growth_yardstick as gy

_TFM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plugins", "tfm.py")
tfm = gy.load_plugin(_TFM)
OWN = ("slow_half_life_tokens", "fast_half_life_tokens", "noise_half_life_tokens", "lam", "ramp", "probe_on", "raw_too", "name_tag")
EVAL_NAMES = ("heldout", "control", "first1M")


def _group(n):
    if n.startswith(("emb", "pos")) or n == "c":
        return "embed"
    if ".qkv" in n or ".proj" in n:
        return "attn"
    if ".fc" in n or ".out" in n:
        return "mlp"
    return "ln"


class ShrinkLearner(tfm.TfmLearner):
    def __init__(self, V, kw, seed, device):
        assert kw.get("cool_end") is None and kw.get("sched", "const") == "const"
        self.sh = {"slow_half_life_tokens": 1e6, "fast_half_life_tokens": 2e4, "noise_half_life_tokens": 1e6, "lam": 4.0,
                   "ramp": 0.25, "probe_on": "read", "raw_too": True, "name_tag": ""}
        self.sh.update({k: kw[k] for k in OWN if k in kw})
        assert self.sh["probe_on"] in ("read", "raw")
        super().__init__(V, {k: v for k, v in kw.items() if k not in OWN}, seed, device)
        self.kw = {**self.kw, **{k: kw[k] for k in OWN if k in kw}}
        named = [(n, p) for n, p in self.model.named_parameters()]
        self.params = [p for _, p in named]
        self.groups = [_group(n) for n, _ in named]
        with torch.no_grad():
            self.m_s = [p.detach().clone() for p in self.params]
            self.m_f = [p.detach().clone() for p in self.params]
            self.r = [torch.zeros_like(p) for p in self.params]
        self.r_prod = 1.0                                   # prod of beta_r so far (bias correction)
        self.tokens = 0
        self._calls, self._extra = 0, {}
        self.name = "r1m1_shrink_lam%g%s_%s" % (self.sh["lam"], self.sh["name_tag"], self.name)

    # ---- filter state: updated after every training window from the raw weights
    def _beta(self, H, wt):
        h = min(H, max(float(wt), self.sh["ramp"] * self.tokens))
        return 0.5 ** (wt / h)

    def step(self, x):
        ce = super().step(x)
        wt = x.shape[0] * (x.shape[1] - 1)
        self.tokens += wt
        with torch.no_grad():
            raw = [p.detach() for p in self.params]
            bs, bf, br = (self._beta(self.sh[k], wt) for k in ("slow_half_life_tokens", "fast_half_life_tokens", "noise_half_life_tokens"))
            torch._foreach_lerp_(self.m_s, raw, 1.0 - bs)
            torch._foreach_lerp_(self.m_f, raw, 1.0 - bf)
            d = torch._foreach_sub(raw, self.m_f)
            torch._foreach_mul_(self.r, br)
            torch._foreach_addcmul_(self.r, d, d, value=1.0 - br)
            self.r_prod *= br
        self._calls = 0
        return ce

    def _gain(self, w, ms, r):
        e = w - ms
        rh = r / max(1.0 - self.r_prod, 1e-12)
        g = (1.0 - self.sh["lam"] * rh / (e * e + 1e-30)).clamp_(0.0, 1.0)
        return e, g

    @torch.no_grad()
    def _read_bufs(self):
        out = []
        for p, ms, r in zip(self.params, self.m_s, self.r):
            e, g = self._gain(p.data, ms, r)
            out.append(ms + g * e)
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
            return super().eval_mat(M, skip, chunk)
        finally:
            self._restore(old)

    def eval_mat(self, M, skip, chunk=64):
        v = self._eval_with(self._read_bufs(), M, skip, chunk)
        nm = EVAL_NAMES[self._calls] if self._calls < len(EVAL_NAMES) else "eval%d" % self._calls
        if self.sh["raw_too"] and self._calls < len(EVAL_NAMES):
            self._extra["raw_" + nm] = super().eval_mat(M, skip, chunk)
            self._extra["ms_" + nm] = self._eval_with(self.m_s, M, skip, chunk)
        self._calls += 1
        return v

    def probe(self, P, cols, fx):
        if self.sh["probe_on"] == "raw":
            return super().probe(P, cols, fx)
        old = self._swap(self._read_bufs())
        try:
            return super().probe(P, cols, fx)
        finally:
            self._restore(old)

    def fork(self):
        f = copy.deepcopy(self)
        f.net = tfm._Net(f)
        f._extra = {}
        return f

    @torch.no_grad()
    def stats(self):
        s = dict(super().stats())
        s.update(self._extra)
        self._extra = {}
        acc = {}
        for p, ms, r, gname in zip(self.params, self.m_s, self.r, self.groups):
            _, g = self._gain(p.data, ms, r)
            a = acc.setdefault(gname, [0.0, 0.0, 0])
            a[0] += float(g.sum()); a[1] += float((g > 0.5).sum()); a[2] += g.numel()
        for k, (sg, sc, n) in acc.items():
            s["g_mean_" + k] = sg / n
            s["g_frac_gt_half_" + k] = sc / n
        s["h_eff_slow_tokens"] = min(self.sh["slow_half_life_tokens"], max(4096.0, self.sh["ramp"] * self.tokens))
        return s

    def info(self):
        return {**super().info(), "shrink": self.sh}


def build(V, args, device):
    return ShrinkLearner(V, args.kw, args.seed, device)
