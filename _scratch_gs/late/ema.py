"""Lead 2 (late-growth workflow 12-23): score with EMA-AVERAGED weights. A generic wrapper around any plugin.

    --arm plugin --plugin _scratch_gs/late/ema.py --plugin-kw '{"inner": "<abs plugin .py>", "inner_kw": {...},
        "half_life_tokens": 2000000}'

What is averaged: every float LEAF tensor with requires_grad found by walking the inner learner's object graph
(nn.Parameters of a transformer; Ein / W_out / c / b / Bkp / W_rec of the e-prop net; the g1c3 gate w). Everything
else is NOT averaged: count-model statistics, optimiser moments, carried hidden state / traces (no requires_grad).

Update: after every training window, e <- beta e + (1 - beta) p, beta = 0.5 ** (4096 / h_eff) with
h_eff = min(H, max(4096, ramp * tokens_seen)) (ramp 0.25): the half-life never exceeds a quarter of the stream seen,
so the early checkpoints are not dragged toward the initial weights (init weight left ~ t^-2.8); from 8M tokens on,
h_eff = H.

Where the EMA weights are used: ONLY in eval_mat (held-out / control / first-1M scoring, and the shift-phase
evals). Training (step), fork() and probe() (the R4 fact-uptake probes, pre / inj / later) use the RAW weights, so
uptake measures learning. Forks carry no EMA (the runner only steps and probes them).
The swap is a pointer swap of p.data (no copy), restored in a finally block.

Extra readouts per checkpoint (stats): raw_heldout / raw_control / raw_first1M (the same three evals with the raw
weights; the harness's own heldout/control/first1M fields are the EMA ones) and heldout_ema_h<H'> for each side
half-life in "side_half_lives" (default 0.5M, 1M, 4M tokens; held-out only) so the choice of H is read from the run.
kw: inner, inner_kw, half_life_tokens (2e6), ramp (0.25), side_half_lives ([5e5, 1e6, 4e6]), raw_too (true).
"""
import argparse
import copy
import os
import types

import torch

from brain.experiments import growth_yardstick as gy

WIN_TOKENS = gy.B_STREAMS * gy.T_WIN
EVAL_NAMES = ("heldout", "control", "first1M")            # run_net's call order after each checkpoint's last step


class _Net:
    sparse = True

    def __init__(self, owner):
        self.owner = owner


def find_params(obj):
    """Float leaf tensors with requires_grad reachable from obj (dedup by id; optimisers / modules skipped)."""
    seen, out, stack = set(), [], [obj]
    while stack:
        o = stack.pop()
        if id(o) in seen:
            continue
        seen.add(id(o))
        if isinstance(o, torch.Tensor):
            if o.is_floating_point() and o.requires_grad and o.is_leaf:
                out.append(o)
            continue
        if isinstance(o, (torch.optim.Optimizer, types.ModuleType, types.FunctionType, types.MethodType, type,
                          str, bytes, int, float, bool, argparse.Namespace)) or o is None:
            continue
        if isinstance(o, dict):
            stack.extend(o.values())
        elif isinstance(o, (list, tuple, set)):
            stack.extend(o)
        elif hasattr(o, "__dict__"):
            stack.extend(vars(o).values())
    out.sort(key=lambda t: -t.numel())
    return out


class EMALearner:
    def __init__(self, V, kw, args, device):
        self.kw = {"half_life_tokens": 2_000_000, "ramp": 0.25, "side_half_lives": [500_000, 1_000_000, 4_000_000],
                   "raw_too": True, "inner_kw": {}, **kw}
        ia = copy.copy(args)
        ia.kw = dict(self.kw["inner_kw"])
        ia.plugin = self.kw["inner"]
        self.inner = gy.load_plugin(self.kw["inner"]).build(V, ia, device)
        self.params = find_params(self.inner)
        self.hls = [float(self.kw["half_life_tokens"])] + [float(h) for h in self.kw["side_half_lives"]]
        with torch.no_grad():
            self.emas = [[p.detach().clone() for p in self.params] for _ in self.hls]
        self.tokens = 0
        self.net = _Net(self)
        self.name = "ema%g_%s" % (self.hls[0] / 1e6, getattr(self.inner, "name", os.path.basename(self.kw["inner"])))
        self._calls = 0
        self._extra = {}
        self.active = True

    # ---- training: raw weights; EMA update after the inner step
    def step(self, x):
        ce = self.inner.step(x)
        if self.active:
            self.tokens += x.shape[0] * (x.shape[1] - 1)
            with torch.no_grad():
                raw = [p.detach() for p in self.params]
                for hl, ema in zip(self.hls, self.emas):
                    h_eff = min(hl, max(float(WIN_TOKENS), self.kw["ramp"] * self.tokens))
                    beta = 0.5 ** (x.shape[0] * (x.shape[1] - 1) / h_eff)
                    torch._foreach_lerp_(ema, raw, 1.0 - beta)
        self._calls = 0
        return ce

    def fork(self):
        f = copy.copy(self)
        f.inner = self.inner.fork()
        f.params, f.emas, f.active = [], [], False                     # forks: raw weights only (uptake probes)
        f._extra = {}
        f.net = _Net(f)
        return f

    def _swap(self, ema):
        old = [p.data for p in self.params]
        for p, e in zip(self.params, ema):
            p.data = e
        return old

    def _restore(self, old):
        for p, o in zip(self.params, old):
            p.data = o

    def _eval_with(self, ema, M, skip, chunk):
        old = self._swap(ema)
        try:
            return self.inner.eval_mat(M, skip, chunk)
        finally:
            self._restore(old)

    # ---- scoring: EMA weights
    def eval_mat(self, M, skip, chunk=64):
        if not self.active:
            return self.inner.eval_mat(M, skip, chunk)
        v = self._eval_with(self.emas[0], M, skip, chunk)
        nm = EVAL_NAMES[self._calls] if self._calls < len(EVAL_NAMES) else "eval%d" % self._calls
        if self.kw["raw_too"]:
            self._extra["raw_" + nm] = self.inner.eval_mat(M, skip, chunk)
        if self._calls == 0:
            for hl, ema in zip(self.hls[1:], self.emas[1:]):
                self._extra["heldout_ema_h%g" % (hl / 1e6)] = self._eval_with(ema, M, skip, chunk)
        self._calls += 1
        return v

    # ---- uptake probes: raw weights
    def probe(self, P, cols, fx):
        return self.inner.probe(P, cols, fx)

    def stats(self):
        s = dict(self.inner.stats()) if hasattr(self.inner, "stats") else {}
        s.update(self._extra)
        h_eff = min(self.hls[0], max(float(WIN_TOKENS), self.kw["ramp"] * self.tokens))
        s["ema_h_eff_tokens"] = h_eff
        self._extra = {}
        return s

    def info(self):
        inf = dict(self.inner.info()) if hasattr(self.inner, "info") else {}
        return {"inner_info": inf, "ema": {k: v for k, v in self.kw.items()},
                "ema_tensors": len(self.params), "ema_floats": int(sum(p.numel() for p in self.params))}


def build(V, args, device):
    return EMALearner(V, args.kw, args, device)
