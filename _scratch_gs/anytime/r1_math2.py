"""r1_math2: in-context posterior over cooling depth (Bayesian read across a ladder of slow means).

    --arm plugin --plugin _scratch_gs/anytime/r1_math2.py --plugin-kw '{"size": "small", "lr": 0.001}'

Training is tfm_small constant-lr AdamW, byte-identical (step = TfmLearner.step + no_grad foreach_lerp of the ladder).
Ladder: member 0 = raw w (uncooled, fully plastic); members 1..K = EMAs of w with half-lives half_lives (tokens), using
ema.py's ramp h_eff = min(H, max(WIN, ramp * tokens_seen)), updated after every training window.

Deployed predictive for token t: causal Bayesian mixture over the ladder with fixed-share switching,
    p(x_t | x_<t) = sum_k pi_{t,k} p_k(x_t | x_<t),
    log pi_{t+1,k} = log[(1 - a) normalise(pi_{t,k} p_k(x_t)) + a pi0_k].
eval_mat: each scored 64-token chunk comes with its 64-token prefix (tfm.py's context). The recursion starts at pi0 at the
window start, takes evidence from every prefix token (targets S[p0+1..t0], all context), then scores S[t0+1..t1]; every
token's weights depend only on EARLIER tokens. Each window is stateless: no eval-to-eval memory, no training-state change
(weights are only pointer-swapped and restored, training RNG/optimiser untouched).
probe(): same recursion along the probe sequence, mixture NLL at the fact columns (probe_mix false = raw weights).
Forks deep-copy the ladder and keep updating it, so the fact probes read the honest deployed mixture.

Anti-cheat: nothing here reads max_tokens, the checkpoint list, the read schedule or the stream end. Only the learner's own step
count / tokens seen (the ramp, as ema.py), its weights and the inputs of the window being scored.

kw (tfm kw pass through; cool_end / sched asserted absent): half_lives [5e5, 1e6, 2e6], ramp 0.25, prior null (uniform over
raw + ladder) | list of K+1, share_alpha 0.02, probe_mix true, diag true, name_tag ''.
Diagnostics (diag): per eval call each member's own scored NLL and mean posterior mass (stats() for the 3 main evals;
printed as 'LADDER_DIAG {json}' for every call incl. the shift-phase evals, which the harness does not pass through stats()).
"""
import copy
import json
import math
import os

import torch
import torch.nn.functional as F

from brain.experiments import growth_yardstick as gy

_TFM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plugins", "tfm.py")
tfm = gy.load_plugin(_TFM)
WIN_TOKENS = gy.B_STREAMS * gy.T_WIN
EVAL_NAMES = ("heldout", "control", "first1M")
OWN = ("half_lives", "ramp", "prior", "share_alpha", "probe_mix", "diag", "name_tag", "row_block")


class LadderPosterior(tfm.TfmLearner):
    def __init__(self, V, kw, seed, device):
        assert kw.get("cool_end") is None and kw.get("sched", "const") == "const"
        own = {"half_lives": [5e5, 1e6, 2e6], "ramp": 0.25, "prior": None, "share_alpha": 0.02, "probe_mix": True,
               "diag": True, "name_tag": "", "row_block": 32}
        own.update({k: kw[k] for k in OWN if k in kw})
        super().__init__(V, {k: v for k, v in kw.items() if k not in OWN}, seed, device)
        self.lad = own
        self.hls = [float(h) for h in own["half_lives"]]
        self.K1 = len(self.hls) + 1
        pr = own["prior"] if own["prior"] is not None else [1.0] * self.K1
        assert len(pr) == self.K1
        s = float(sum(pr))
        self.pi0 = [float(p) / s for p in pr]
        self.alpha = float(own["share_alpha"])
        self.params = list(self.model.parameters())
        with torch.no_grad():
            self.emas = [[p.detach().clone() for p in self.params] for _ in self.hls]
        self.tokens = 0
        self._calls = 0
        self._extra = {}
        self.name = "r1m2_ctxpost%s_%s" % (own["name_tag"], self.name)

    # ---- training: byte-identical to tfm; ladder updated after the step
    def step(self, x):
        ce = super().step(x)
        n = x.shape[0] * (x.shape[1] - 1)
        self.tokens += n
        with torch.no_grad():
            raw = [p.detach() for p in self.params]
            for hl, ema in zip(self.hls, self.emas):
                h_eff = min(hl, max(float(WIN_TOKENS), self.lad["ramp"] * self.tokens))
                torch._foreach_lerp_(ema, raw, 1.0 - 0.5 ** (n / h_eff))
        self._calls = 0
        return ce

    def _swap(self, buf):
        old = [p.data for p in self.params]
        for p, b in zip(self.params, buf):
            p.data = b
        return old

    def _restore(self, old):
        for p, o in zip(self.params, old):
            p.data = o

    # ---- ladder log-probs of the next token at every window position: (K+1, B, n)
    @torch.no_grad()
    def _ladder_lp(self, Swin):
        """Swin B x (n+1): inputs Swin[:, :n], targets Swin[:, 1:]. Rows processed in blocks."""
        B, n = Swin.shape[0], Swin.shape[1] - 1
        out = torch.empty(self.K1, B, n, device=Swin.device, dtype=torch.float32)
        rb = int(self.lad["row_block"])
        for k in range(self.K1):
            old = self._swap(self.emas[k - 1]) if k > 0 else None
            try:
                for b0 in range(0, B, rb):
                    blk = Swin[b0:b0 + rb]
                    lg = self._logits(blk[:, :n], 0)
                    out[k, b0:b0 + rb] = -F.cross_entropy(lg.float().reshape(-1, self.V), blk[:, 1:].reshape(-1),
                                                          reduction="none").view(blk.shape[0], n)
            finally:
                if old is not None:
                    self._restore(old)
        return out

    def _mix(self, LP):
        """Fixed-share recursion over positions. LP (K+1, B, n) -> (mixture lp (B, n), pi used for each position (K+1, B, n))."""
        K1, B, n = LP.shape
        dev = LP.device
        lp0 = torch.log(torch.tensor(self.pi0, device=dev, dtype=torch.float32).clamp_min(1e-30)).view(K1, 1).expand(K1, B)
        lpi = lp0.clone()
        mix = torch.empty(B, n, device=dev, dtype=torch.float32)
        pis = torch.empty(K1, B, n, device=dev, dtype=torch.float32)
        la, l1a = (math.log(self.alpha), math.log1p(-self.alpha)) if self.alpha > 0 else (None, 0.0)
        for j in range(n):
            pis[:, :, j] = lpi.exp()
            m = torch.logsumexp(lpi + LP[:, :, j], 0)                  # (B,)
            mix[:, j] = m
            post = lpi + LP[:, :, j] - m                               # log normalised posterior
            lpi = post if la is None else torch.logaddexp(post + l1a, lp0 + la)
        return mix, pis

    @torch.no_grad()
    def eval_mat(self, M, skip, chunk=64):
        S = torch.as_tensor(M, device=self.dev)
        B, L = S.shape
        tot, cnt, C = 0.0, 0, self.P
        mem_tot = torch.zeros(self.K1, dtype=torch.float64, device=self.dev)
        mass = torch.zeros(self.K1, dtype=torch.float64, device=self.dev)
        for t0 in range(0, L - 1, C):
            t1, p0 = min(t0 + C, L - 1), max(0, t0 - self.P)
            LP = self._ladder_lp(S[:, p0:t1 + 1])                       # inputs S[p0:t1], targets S[p0+1:t1+1]
            mix, pis = self._mix(LP)
            j0 = t0 - p0                                               # first scored position (target index t0+1)
            keep = torch.arange(t0 + 1, t1 + 1, device=S.device) >= skip
            nl = -mix[:, j0:][:, keep].double()
            tot += nl.sum().item(); cnt += int(keep.sum()) * B
            if self.lad["diag"]:
                mem_tot -= LP[:, :, j0:][:, :, keep].double().sum((1, 2))
                mass += pis[:, :, j0:][:, :, keep].double().sum((1, 2))
        res = tot / cnt
        if self.lad["diag"]:
            nm = EVAL_NAMES[self._calls] if self._calls < len(EVAL_NAMES) else "eval%d" % self._calls
            d = {"member_nll": (mem_tot / cnt).tolist(), "post_mass": (mass / cnt).tolist(), "mix_nll": res}
            self._extra["ladder_" + nm] = d
            print("LADDER_DIAG " + json.dumps({"call": nm, "rows": B, "tokens": self.tokens, **d}), flush=True)
        self._calls += 1
        return res

    @torch.no_grad()
    def probe(self, P, cols, fx):
        if not self.lad["probe_mix"]:
            return super().probe(P, cols, fx)
        X = torch.as_tensor(P, device=self.dev)
        n = max(cols)
        LP = self._ladder_lp(X[:, :n + 1])
        mix, _ = self._mix(LP)
        nl = {c: (-mix[:, c - 1]).double().cpu().numpy() for c in cols}
        return {s: {nm: float(nl[c][fx[s]].mean()) for nm, c in zip(("city", "job"), cols)} for s in ("A", "B", "C")}

    def fork(self):
        f = super().fork()                                             # deepcopy: ladder + params alias via shared memo
        f._extra = {}
        return f

    def stats(self):
        s = dict(super().stats())
        s.update(self._extra)
        self._extra = {}
        s["ladder_h_eff"] = [min(h, max(float(WIN_TOKENS), self.lad["ramp"] * self.tokens)) for h in self.hls]
        return s

    def info(self):
        return {**super().info(), "ladder": self.lad, "pi0": self.pi0}


def build(V, args, device):
    return LadderPosterior(V, args.kw, args.seed, device)
