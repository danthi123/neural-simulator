"""r1_dyn1: Variogram-Kalman read (VKR). Anytime read-out of tfm.py's constant-lr iterate; training is UNCHANGED.

Per coordinate, from the iterate's own trajectory only (theta history + own token count; no stream end, no schedule):
  every K windows take a snapshot; v1 = (theta - snap[-1])^2, v4 = (theta - snap[-R])^2 (empirical variogram, lags K and RK windows);
  V1, V4 <- EMA of v1, v4 (half-life vkr_rho_half_blocks blocks; rho_i = 0.5 where v1 > attack * V1: fast attack re-heat);
  q = max(0,(V4-V1)/((R-1)K)), s2 = max(0,(V1-Kq)/2), P = (q + sqrt(q^2 + 4 q s2))/2, k = P/(P+s2+1e-30), k = max(k, k_floor),
  k_floor = 1 - 0.5^(4096/h_cap), h_cap = min(hmax, max(4096, ramp * own_tokens)). Until R snapshots exist k = 1.
  every window mu <- mu + k (theta - mu). eval_mat and probe read mu (pointer swap in try/finally), training reads theta.
Simplest-faithful choices (recorded): lag-4 variogram uses the oldest of the R-ring (R=4 -> lag 4K blocks, (R-1)K divisor is 3K as
specified); V1/V4 are initialised to the first v observed (no bias correction); attack applies to both V1 and V4 of that coordinate
(rho_i=0.5), tested against V1 BEFORE the update; params = model.parameters() (all float tensors).
COMPLETION (unit test showed the spec'd formulas alone do NOT re-heat: after a step V1 absorbs the step and the step is read as\noscillation, k stays ~0.1): a coordinate whose attack fired has mu reset to theta at that block (kw vkr_reset, default true; the\nfiring uses only theta history). Attack also biases s2 upward (+57% at attack 4 on stationary data; noise trips the gate 4.6%).
kw: vkr (false: plain TfmLearner, no buffers), vkr_K 32, vkr_R 4, vkr_rho_half_blocks 4, vkr_attack 4.0, vkr_hmax 2e6, vkr_ramp 0.25, raw_too true.
"""
import collections
import copy
import os

import torch

from brain.experiments import growth_yardstick as gy

_TFM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plugins", "tfm.py")
tfm = gy.load_plugin(_TFM)
WIN = gy.B_STREAMS * gy.T_WIN
EVAL_NAMES = ("heldout", "control", "first1M")
_KEYS = ("vkr", "vkr_K", "vkr_R", "vkr_rho_half_blocks", "vkr_attack", "vkr_hmax", "vkr_ramp", "raw_too", "vkr_reset")


def vk_update(theta, snaps, V1, V4, cnt, K, R, rho, attack, tiny=1e-30):
    """One block-boundary update for a single tensor. Returns (k or None, V1, V4, fired mask or None). Pure function (unit-tested)."""
    k, fired = None, None
    v1 = (theta - snaps[-1]) ** 2 if len(snaps) >= 1 else None
    v4 = (theta - snaps[0]) ** 2 if len(snaps) >= R else None
    if v1 is not None:
        if V1 is None:
            V1 = v1.clone()
        else:
            fired = v1 > attack * V1
            r = torch.where(fired, torch.full_like(V1, 0.5), torch.full_like(V1, rho))
            V1 = r * V1 + (1 - r) * v1
            if v4 is not None and V4 is not None:
                V4 = r * V4 + (1 - r) * v4
        if v4 is not None and V4 is None:
            V4 = v4.clone()
    if V4 is not None and v4 is not None:
        q = ((V4 - V1) / ((R - 1) * K)).clamp_(min=0)
        s2 = ((V1 - K * q) / 2).clamp_(min=0)
        P = (q + torch.sqrt(q * q + 4 * q * s2)) / 2
        k = P / (P + s2 + tiny)
    return k, V1, V4, fired


class VKRLearner(tfm.TfmLearner):
    def __init__(self, V, kw, seed, device):
        vk = {"vkr": False, "vkr_K": 32, "vkr_R": 4, "vkr_rho_half_blocks": 4, "vkr_attack": 4.0, "vkr_hmax": 2e6,
              "vkr_ramp": 0.25, "raw_too": True, "vkr_reset": True}
        vk.update({k: kw[k] for k in _KEYS if k in kw})
        super().__init__(V, {k: v for k, v in kw.items() if k not in _KEYS}, seed, device)
        self.vk = vk
        self._calls, self._extra = 0, {}
        if not vk["vkr"]:
            return
        self.params = [p for p in self.model.parameters()]
        with torch.no_grad():
            self.mu = [p.detach().clone() for p in self.params]
            self.kk = [torch.ones_like(p) for p in self.params]
        self.snaps = collections.deque(maxlen=int(vk["vkr_R"]))     # each entry: list of tensors
        self.V1 = [None] * len(self.params)
        self.V4 = [None] * len(self.params)
        self.rho = 0.5 ** (1.0 / float(vk["vkr_rho_half_blocks"]))
        self.vk_tokens, self.nfired = 0, 0
        self.name = "vkr_K%d_hmax%g_%s" % (int(vk["vkr_K"]), float(vk["vkr_hmax"]), self.name)

    def step(self, x):
        ce = super().step(x)                                          # unchanged training path
        self._calls = 0
        if not self.vk["vkr"]:
            return ce
        self._vk_post()
        return ce

    @torch.no_grad()
    def _vk_post(self):
        self.vk_tokens += WIN
        K = int(self.vk["vkr_K"])
        if self.steps % K == 0:
            self._block(K)
        h_cap = min(float(self.vk["vkr_hmax"]), max(float(WIN), float(self.vk["vkr_ramp"]) * self.vk_tokens))
        kfloor = 1.0 - 0.5 ** (WIN / h_cap)
        for p, m, k in zip(self.params, self.mu, self.kk):
            kf = torch.clamp(k, min=kfloor) if kfloor > 0 else k
            m.add_((p.detach() - m) * kf)

    @torch.no_grad()
    def _block(self, K):
        R = int(self.vk["vkr_R"])
        full = len(self.snaps) >= R
        cur = [p.detach() for p in self.params]
        for i, th in enumerate(cur):
            sn = [s[i] for s in self.snaps]
            k, self.V1[i], self.V4[i], fired = vk_update(th, sn, self.V1[i], self.V4[i], 0, K, R, self.rho,
                                                         float(self.vk["vkr_attack"]))
            if fired is not None and self.vk["vkr_reset"]:
                self.mu[i].copy_(torch.where(fired, th, self.mu[i]))   # re-heat: a fired coordinate restarts at the raw value
                self.nfired += int(fired.sum())
            if full and k is not None:
                self.kk[i] = k
        self.snaps.append([t.clone() for t in cur])

    def fork(self):
        f = copy.deepcopy(self)
        f.net = tfm._Net(f)
        return f

    def _swap(self, buf):
        old = [p.data for p in self.params]
        for p, b in zip(self.params, buf):
            p.data = b
        return old

    def _restore(self, old):
        for p, o in zip(self.params, old):
            p.data = o

    def eval_mat(self, M, skip, chunk=64):
        if not self.vk["vkr"]:
            return super().eval_mat(M, skip, chunk)
        old = self._swap(self.mu)
        try:
            v = super().eval_mat(M, skip, chunk)
        finally:
            self._restore(old)
        if self.vk["raw_too"]:
            nm = EVAL_NAMES[self._calls] if self._calls < len(EVAL_NAMES) else "eval%d" % self._calls
            self._extra["raw_" + nm] = super().eval_mat(M, skip, chunk)
        self._calls += 1
        return v

    def probe(self, P, cols, fx):
        if not self.vk["vkr"]:
            return super().probe(P, cols, fx)
        old = self._swap(self.mu)
        try:
            return super().probe(P, cols, fx)
        finally:
            self._restore(old)

    def stats(self):
        s = dict(super().stats())
        if self.vk["vkr"]:
            with torch.no_grad():
                n = sum(k.numel() for k in self.kk)
                if self.steps > 0 and len(self.snaps) >= int(self.vk["vkr_R"]):
                    flat = torch.cat([k.reshape(-1)[::17] for k in self.kk]).float()
                    qs = torch.quantile(flat, torch.tensor([0.1, 0.5, 0.9], device=flat.device)).tolist()
                    s.update({"vkr_k_p10": qs[0], "vkr_k_p50": qs[1], "vkr_k_p90": qs[2],
                              "vkr_frac_k_gt_0.5": float((flat > 0.5).float().mean())})
                s["vkr_params"] = int(n); s["vkr_fired_total"] = self.nfired
            s.update(self._extra)
        self._extra = {}
        return s

    def info(self):
        return {**super().info(), "vkr": self.vk}


def build(V, args, device):
    return VKRLearner(V, args.kw, args.seed, device)
