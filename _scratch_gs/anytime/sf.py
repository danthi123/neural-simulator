"""Schedule-free AdamW (Defazio et al. 2024, "The Road Less Scheduled") inline, wrapping tfm.py's model. KNOWN anytime
baseline (taken ground, not a novelty claim). tfm.py is NOT edited: this subclasses TfmLearner.

    --arm plugin --plugin _scratch_gs/anytime/sf.py --plugin-kw '{"size": "small", "lr": 0.001}'

State per float param: z (base iterate), x (running average = the EVAL point), v (Adam 2nd moment). The model's own
parameters hold y = (1 - beta) z + beta x, the point where gradients are taken (training forward/backward = y).
Per step k (1-based), grad g at y (after clip):
    v   <- beta2 v + (1 - beta2) g^2
    z   <- z - lr_k * ( g / (sqrt(v / (1 - beta2^k)) + eps) + wd_p * y )        (wd_p = wd for matrices, 0 else)
    c   <- w_k / sum_{i<=k} w_i,   w_k = lr_max_k^2      (lr_k = lr * min(1, k / warmup); lr_max = running max)
    x   <- (1 - c) x + c z ;   y <- (1 - beta) z + beta x
No first-moment buffer (beta interpolation plays that role). Same clip, wd, warmup, bf16 autocast as tfm_small.

Where x / y are used: eval_mat (held-out / control / first1M / shift evals) = x. probe() (fact-uptake) = probe_on
(default "x": the deployed model; "y" = the training point). The harness's prequential loss (score-then-learn) is
the forward at y. Forks (fact injection) run the same SF update and are probed at x.

kw (all tfm.py kw plus): beta (0.9, y interpolation), beta2 (0.95, as tfm_small's AdamW), eps (1e-8),
    probe_on ("x"|"y"), name_tag (optional). The AdamW kw 'sched'/'cool_end' are unsupported (assert).
"""
import copy
import os

import torch
import torch.nn.functional as F

from brain.experiments import growth_yardstick as gy

_TFM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plugins", "tfm.py")
tfm = gy.load_plugin(_TFM)


class SFLearner(tfm.TfmLearner):
    def __init__(self, V, kw, seed, device):
        assert kw.get("cool_end") is None and kw.get("sched", "const") == "const"
        self.sf = {"beta": float(kw.get("beta", 0.9)), "beta2": float(kw.get("beta2", 0.95)),
                   "eps": float(kw.get("eps", 1e-8)), "probe_on": kw.get("probe_on", "x")}
        assert self.sf["probe_on"] in ("x", "y")
        base = {k: v for k, v in kw.items() if k not in ("beta", "beta2", "eps", "probe_on", "name_tag")}
        super().__init__(V, base, seed, device)
        self.kw = {**self.kw, **{k: kw[k] for k in ("beta", "beta2", "eps", "probe_on", "name_tag") if k in kw}}
        self.params = [p for p in self.model.parameters()]
        self.wdp = [self.kw["wd"] if p.dim() >= 2 else 0.0 for p in self.params]
        with torch.no_grad():
            self.z = [p.detach().clone() for p in self.params]
            self.x = [p.detach().clone() for p in self.params]
            self.v = [torch.zeros_like(p) for p in self.params]
        self.lr_max, self.w_sum = 0.0, 0.0
        self.opt = None                                            # AdamW unused (saves nothing, avoids confusion)
        self.name = "sf%s_lr%g_%s" % (self.kw.get("name_tag", ""), self.kw["lr"], self.name)

    def _swap(self, buf):
        old = [p.data for p in self.params]
        for p, b in zip(self.params, buf):
            p.data = b
        return old

    def _restore(self, old):
        for p, o in zip(self.params, old):
            p.data = o

    def step(self, x):
        inp, tgt = x[:, :-1], x[:, 1:]
        ctx = inp if self.prev is None or self.prev.shape[0] != inp.shape[0] else torch.cat([self.prev, inp], 1)
        lg = self._logits(ctx, ctx.shape[1] - inp.shape[1])
        loss = F.cross_entropy(lg.float().reshape(-1, self.V), tgt.reshape(-1))
        for p in self.params:
            p.grad = None
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.kw["clip"])
        self._sf_update()
        self.steps += 1
        self.prev = inp[:, -self.P:].detach().clone()
        return loss.detach()

    @torch.no_grad()
    def _sf_update(self):
        k = self.steps + 1
        w = max(1, int(self.kw["warmup"]))
        lr = self.kw["lr"] * min(1.0, k / w)
        self.lr_max = max(self.lr_max, lr)
        weight = self.lr_max ** 2
        self.w_sum += weight
        c = weight / self.w_sum
        b, b2, eps = self.sf["beta"], self.sf["beta2"], self.sf["eps"]
        bc2 = 1.0 - b2 ** k
        for p, z, xx, v, wd in zip(self.params, self.z, self.x, self.v, self.wdp):
            g = p.grad
            if g is None:
                continue
            v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
            upd = g / ((v / bc2).sqrt_() + eps)
            if wd:
                upd.add_(p.data, alpha=wd)
            z.add_(upd, alpha=-lr)
            xx.lerp_(z, c)
            p.data.copy_(torch.lerp(z, xx, b))                    # y = (1 - b) z + b x
        self._lr_last = lr

    def _lr(self):
        return getattr(self, "_lr_last", 0.0)

    def fork(self):
        f = copy.deepcopy(self)
        f.net = tfm._Net(f)
        return f

    def eval_mat(self, M, skip, chunk=64):
        old = self._swap(self.x)
        try:
            return super().eval_mat(M, skip, chunk)
        finally:
            self._restore(old)

    def probe(self, P, cols, fx):
        if self.sf["probe_on"] == "y":
            return super().probe(P, cols, fx)
        old = self._swap(self.x)
        try:
            return super().probe(P, cols, fx)
        finally:
            self._restore(old)

    def stats(self):
        with torch.no_grad():
            dx = float(torch.sqrt(sum(((a - b) ** 2).sum() for a, b in zip(self.x, [p.data for p in self.params]))))
            dz = float(torch.sqrt(sum(((a - b) ** 2).sum() for a, b in zip(self.x, self.z))))
        return {"steps": self.steps, "lr_now": self._lr(), "sf_dist_x_y": dx, "sf_dist_x_z": dz}

    def info(self):
        return {**super().info(), "schedule_free": self.sf}


def build(V, args, device):
    return SFLearner(V, args.kw, args.seed, device)
