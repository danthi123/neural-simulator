"""r1_bio2: Hippocampal-neocortical arbitration (HNA). Training is EXACTLY tfm_small (raw AdamW, constant lr). The learner keeps
its raw weights (fast, hippocampus-like expert) plus K-1 slow consolidated EMA twins of its own weights (neocortex-like).
The READ-OUT is a per-position Bayesian fixed-share mixture of the experts' next-token distributions, with the posterior over
experts computed from the already-seen tokens of the same context window (restarts each window / probe sequence):

    mixed NLL(j) = -logsumexp_k( log pi_k(j) + ll_k(j) ),  post_k = softmax(log pi_k(j) + ll_k(j)),
    pi_k(j+1) = (1 - alpha) post_k + alpha / K,  pi(0) = prior (uniform).

ll_k(j) = log p_k(x_{j+1} | x_{<=j}) of the TRUE next token, used only to update the posterior AFTER position j is scored, so the
mixture is a proper sequential predictor. No stream-end / schedule knowledge: only own weights, own token count (EMA ramp) and
the input context. Eval is no_grad with pointer swaps restored in finally (training after a read is bit-identical).

kw 'hna' (dict; absent = OFF, all methods are super()): half_lives [5e5, 2e6], ramp 0.25, alpha 1e-3, prior 'uniform' | list,
    probe_on 'mix' | 'raw', row_chunk 32.
"""
import copy
import math
import os

import torch
import torch.nn.functional as F

from brain.experiments import growth_yardstick as gy

_TFM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plugins", "tfm.py")
tfm = gy.load_plugin(_TFM)
HNA_DEF = {"half_lives": [5e5, 2e6], "ramp": 0.25, "alpha": 1e-3, "prior": "uniform", "probe_on": "mix", "row_chunk": 32}


def fixed_share(LL, alpha, logprior):
    """LL: K x B x L log-lik of the true next token. Returns (mixed log-lik B x L, posterior mass before each position K x B x L)."""
    K, B, L = LL.shape
    logpi = logprior.view(K, 1).expand(K, B).clone()
    mix, pm = [], []
    la, l1a = math.log(alpha), math.log1p(-alpha)
    for j in range(L):
        pm.append(logpi.exp())
        lp = logpi + LL[:, :, j]
        lse = torch.logsumexp(lp, 0)
        mix.append(lse)
        post = lp - lse                                              # log posterior
        logpi = torch.logaddexp(post + l1a, torch.full_like(post, la - math.log(K)))
    return torch.stack(mix, 1), torch.stack(pm, 2)


class HNALearner(tfm.TfmLearner):
    def __init__(self, V, kw, seed, device):
        base = {k: v for k, v in kw.items() if k != "hna"}
        super().__init__(V, base, seed, device)
        self.hna = None
        if kw.get("hna") is not None:
            self.hna = {**HNA_DEF, **kw["hna"]}
            self.kw = {**self.kw, "hna": self.hna}
            self.params = list(self.model.parameters())
            self.hls = [float(h) for h in self.hna["half_lives"]]
            with torch.no_grad():
                self.twins = [[p.detach().clone() for p in self.params] for _ in self.hls]
            self.tokens = 0
            self._calls, self._extra = 0, {}
            K = 1 + len(self.hls)
            pr = self.hna["prior"]
            pr = [1.0 / K] * K if pr == "uniform" else [float(v) for v in pr]
            assert len(pr) == K and abs(sum(pr) - 1) < 1e-6
            self.logprior = torch.log(torch.tensor(pr, device=self.dev, dtype=torch.float32))
            self.name = "hna%d_%s" % (K, self.name)

    # ---- training: unchanged; twins follow the raw weights
    def step(self, x):
        ce = super().step(x)
        if self.hna is not None:
            self.tokens += x.shape[0] * (x.shape[1] - 1)
            with torch.no_grad():
                raw = [p.detach() for p in self.params]
                for h, tw in zip(self.hls, self.twins):
                    h_eff = min(h, max(4096.0, self.hna["ramp"] * self.tokens))
                    torch._foreach_lerp_(tw, raw, 1.0 - 0.5 ** (x.shape[0] * (x.shape[1] - 1) / h_eff))
            self._calls = 0
        return ce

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

    @torch.no_grad()
    def _ll(self, win):
        """K x B x (Lw-1)?? -> log p_k(win[:, j+1] | win[:, :j+1]) for j < Lw-1, per expert (stacked)."""
        inp, tgt = win[:, :-1], win[:, 1:]
        outs = []
        for buf in [None] + self.twins:
            old = self._swap(buf) if buf is not None else None
            try:
                rows = []
                for r in range(0, inp.shape[0], self.hna["row_chunk"]):
                    lg = self._logits(inp[r:r + self.hna["row_chunk"]], 0).float()
                    rows.append(-F.cross_entropy(lg.reshape(-1, self.V), tgt[r:r + self.hna["row_chunk"]].reshape(-1),
                                                 reduction="none").view(lg.shape[0], -1))
                    del lg
                outs.append(torch.cat(rows, 0))
            finally:
                if old is not None:
                    self._restore(old)
        return torch.stack(outs, 0)

    @torch.no_grad()
    def eval_mat(self, M, skip, chunk=64):
        if self.hna is None:
            return super().eval_mat(M, skip, chunk)
        S = torch.as_tensor(M, device=self.dev)
        B, L = S.shape
        K = 1 + len(self.hls)
        tot, cnt, C = 0.0, 0, self.P
        ex = torch.zeros(K, dtype=torch.float64, device=self.dev)
        mass = torch.zeros(K, dtype=torch.float64, device=self.dev)
        for t0 in range(0, L - 1, C):
            t1, p0 = min(t0 + C, L - 1), max(0, t0 - self.P)
            win = S[:, p0:t1 + 1]                                    # inputs p0..t1-1, targets p0+1..t1
            LL = self._ll(win)
            mix, pm = fixed_share(LL, self.hna["alpha"], self.logprior)
            j0 = t0 - p0                                             # local index of target t0+1
            keep = torch.arange(t0 + 1, t1 + 1, device=S.device) >= skip
            tot += float(-mix[:, j0:][:, keep].double().sum()); cnt += int(keep.sum()) * B
            ex += -LL[:, :, j0:][:, :, keep].double().sum((1, 2))
            mass += pm[:, :, j0:][:, :, keep].double().sum((1, 2))
        i = self._calls
        if i < 3:
            nm = ("heldout", "control", "first1M")[i]
            names = ["raw"] + ["twin%gM" % (h / 1e6) for h in self.hls]
            for k, n in enumerate(names):
                self._extra["%s_%s" % (n, nm)] = float(ex[k]) / cnt
                self._extra["mass_%s_%s" % (n, nm)] = float(mass[k]) / cnt
        self._calls += 1
        return tot / cnt

    @torch.no_grad()
    def probe(self, P, cols, fx):
        if self.hna is None or self.hna["probe_on"] == "raw":
            return super().probe(P, cols, fx)
        X = torch.as_tensor(P, device=self.dev)
        LL = self._ll(X[:, :max(cols) + 1])                          # position j predicts X[:, j+1]
        mix, _ = fixed_share(LL, self.hna["alpha"], self.logprior)
        nl = {c: (-mix[:, c - 1]).double().cpu().numpy() for c in cols}
        return {s: {nm: float(nl[c][fx[s]].mean()) for nm, c in zip(("city", "job"), cols)} for s in ("A", "B", "C")}

    def stats(self):
        s = super().stats()
        if self.hna is not None:
            s.update(self._extra); self._extra = {}
            s["hna_tokens"] = self.tokens
        return s

    def info(self):
        return {**super().info(), "hna": self.hna}


def build(V, args, device):
    return HNALearner(V, args.kw, args.seed, device)
