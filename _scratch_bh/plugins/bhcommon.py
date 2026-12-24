"""Shared base for the born-with-hippocampus (BH) plugins (hctx.py, memtrf.py) and the off arm.

Plugin API of _scratch_gs/plugins/README.md (build/step/fork/net/eval_mat/stats/info) plus (SPEC 1.4): new_life,
observe, wipe_store, save_state/load_state, mem_stats, eval_mat2 (live + empty). See _scratch_bh/API.md.
Only the TOP of the learner is generic: a subclass supplies `_make_model`, `_fwd` and a store.
"""
import copy
import importlib.util
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
TFM_PATH = os.path.join(_HERE, "..", "..", "_scratch_gs", "plugins", "tfm.py")


def load_tfm():
    spec = importlib.util.spec_from_file_location("bh_tfm_plugin", TFM_PATH)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


tfm = load_tfm()


class _Net:
    sparse = True

    def __init__(self, owner):
        self.owner = owner


def parse_arch(kw):
    kw = {**tfm.DEFAULTS, **kw}
    arch = {**tfm.SIZES[kw["size"]], **{k: kw[k] for k in ("d", "L", "H") if k in kw}}
    return kw, arch


def group_params(model, wd):
    dec = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() >= 2]
    nod = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() < 2]
    return [{"params": dec, "weight_decay": wd}, {"params": nod, "weight_decay": 0.0}]


def _want(want, dev):
    w = torch.as_tensor(np.asarray(want), dtype=torch.long, device=dev).reshape(-1, 2) if len(want) else \
        torch.zeros(0, 2, dtype=torch.long, device=dev)
    return w


class BHLearner:
    """Streaming learner with a per-row store. Subclass hooks:
         _make_model() -> nn.Module (everything incl. the GPT in `.gpt`)
         _new_store(B, cap) -> store      store.clone(), store.commit(pend), store.fill
         _fwd(ids, npre, keep_from, learn, store_on) -> (logits [B, n-keep, V], pend or None)"""

    name = "bh"

    def __init__(self, V, kw, seed, device):
        self.kw, self.arch = parse_arch(kw)
        self.P = int(self.kw["prefix"])
        self.V, self.dev, self.seed = V, torch.device(device), seed
        self.amp = self.dev.type == "cuda"
        torch.manual_seed(seed)
        self.model = self._make_model().to(self.dev)
        self.opt = torch.optim.AdamW(group_params(self.model, self.kw["wd"]), lr=self.kw["lr"], betas=(0.9, 0.95),
                                     fused=self.dev.type == "cuda")
        self.prev, self.steps, self.win = None, 0, 0
        self.store, self.last, self.last_diag = None, None, None
        self.net = _Net(self)
        self.n_params = sum(p.numel() for p in self.model.parameters())
        self.store_on = True
        self.new_life(int(self.kw.get("B", 64)))

    # -- hooks
    def _make_model(self):
        raise NotImplementedError

    def _new_store(self, B, cap):
        raise NotImplementedError

    def _fwd(self, ids, npre, keep_from, learn, store_on, want_pos=None, tell_slot=None):
        raise NotImplementedError

    # -- life management
    def new_life(self, B):
        """fresh carried prefix and an EMPTY store for B rows; weights untouched."""
        self.store = self._new_store(B, int(self.kw.get("M", 16384)))
        self.win, self.prev, self.B = 0, None, B

    def wipe_store(self):
        self.store = self._new_store(self.B, int(self.kw.get("M", 16384)))

    def _lr(self):
        s, w = self.steps + 1, max(1, int(self.kw["warmup"]))
        return self.kw["lr"] * (s / w if s <= w else 1.0)

    def _ctx(self, inp):
        if self.prev is None or self.prev.shape[0] != inp.shape[0]:
            return inp, 0
        return torch.cat([self.prev, inp], 1), self.prev.shape[1]

    def _update(self, loss):
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], self.kw["clip"])
        for g in self.opt.param_groups:
            g["lr"] = self._lr()
        self.opt.step()
        self.steps += 1

    # -- streaming
    def step(self, x, wt=None):
        """wt [B, T] per-token loss weights (teacher-side curriculum scaffold, REMEDY C1); None = plain loss, byte-identical.
        Returns the UNWEIGHTED mean CE; the weighted loss is in self.last_wloss."""
        inp, tgt = x[:, :-1], x[:, 1:]
        ctx, npre = self._ctx(inp)
        lg, pend = self._fwd(ctx, npre, ctx.shape[1] - inp.shape[1], True, True)
        if wt is None:
            loss = F.cross_entropy(lg.float().reshape(-1, self.V), tgt.reshape(-1))
        else:
            ce = F.cross_entropy(lg.float().reshape(-1, self.V), tgt.reshape(-1), reduction="none").view(tgt.shape)
            loss = (ce * wt).mean()
            self.last_wloss = loss.detach()
        self._update(loss)
        self.store.commit(pend, self.win)
        self.win += 1
        self.prev = inp[:, -self.P:].detach().clone()
        return loss.detach() if wt is None else ce.mean().detach()

    def observe(self, x, want, learn=False, tell_slot=None):
        """x [B, 65]; want = [[row, col]] TARGET positions (col in 1..64 of x). Returns log-probs [n, V] (computed
        BEFORE any update on this window). Store writes happen as in step. learn=True also takes one optimiser step
        (score-then-learn); learn=False leaves the weights untouched."""
        inp, tgt = x[:, :-1], x[:, 1:]
        ctx, npre = self._ctx(inp)
        w = _want(want, self.dev)
        wpos = (npre + w[:, 1] - 1) if len(w) else None
        with torch.set_grad_enabled(learn):
            lg, pend = self._fwd(ctx, npre, ctx.shape[1] - inp.shape[1], learn, True,
                                 want_pos=(w[:, 0], wpos) if len(w) else None, tell_slot=tell_slot)
            logp = F.log_softmax(lg[w[:, 0], w[:, 1] - 1].float(), -1).detach() if len(w) else \
                torch.zeros(0, self.V, device=self.dev)
            self.last_diag = self.last
            if learn:
                self._update(F.cross_entropy(lg.float().reshape(-1, self.V), tgt.reshape(-1)))
        self.store.commit(pend, self.win)
        self.win += 1
        self.prev = inp[:, -self.P:].detach().clone()
        return logp

    @torch.no_grad()
    def eval_mat2(self, M, skip, live=True, chunk=64):
        """mean NLL of M[:, t] (t >= skip), chunks of 64 with the previous 64 as prefix. live=True: a fresh scratch
        store with writes ON; live=False: an empty store, read-only. The learner's own state is untouched."""
        S = torch.as_tensor(M, device=self.dev)
        B, L = S.shape
        st, win, prev = self.store, self.win, self.prev
        self.store = self._new_store(B, min(int(self.kw.get("M", 16384)), (L // self.P + 2) * self.P))
        self.win, self.prev = 0, None
        tot, cnt, C = 0.0, 0, self.P
        try:
            for t0 in range(0, L - 1, C):
                t1, p0 = min(t0 + C, L - 1), max(0, t0 - self.P)
                ctx = S[:, p0:t1]
                lg, pend = self._fwd(ctx, t0 - p0, t0 - p0, False, True)
                nl = F.cross_entropy(lg.float().reshape(-1, self.V), S[:, t0 + 1:t1 + 1].reshape(-1),
                                     reduction="none").view(B, -1)
                keep = torch.arange(t0 + 1, t1 + 1, device=S.device) >= skip
                tot += nl[:, keep].double().sum().item(); cnt += int(keep.sum()) * B
                if live:
                    self.store.commit(pend, self.win)
                self.win += 1
                self.prev = ctx[:, -self.P:]
        finally:
            self.store, self.win, self.prev = st, win, prev
        return tot / cnt

    def eval_mat(self, M, skip, chunk=64):
        return self.eval_mat2(M, skip, live=True)

    def eval_pair(self, M, skip):
        return {"heldout_live": self.eval_mat2(M, skip, live=True), "heldout_empty": self.eval_mat2(M, skip, live=False)}

    def probe(self, P, cols, fx):                     # R4 is off in BH (the reserved ids are name pieces)
        return {s: {"city": float("nan"), "job": float("nan")} for s in "ABC"}

    # -- state
    def fork(self, copy_store=True):
        st, self.store = self.store, None
        try:
            f = copy.deepcopy(self)
        finally:
            self.store = st
        f.net = _Net(f)
        f.store = st.clone() if (copy_store and st is not None) else None
        if f.store is None:
            f.new_life(self.B)
        return f

    def save_state(self, path):
        torch.save({"model": self.model.state_dict(), "opt": self.opt.state_dict(), "steps": self.steps,
                    "kind": type(self).__name__, "kw": self.kw}, path)

    def load_state(self, path, load_opt=True):
        sd = torch.load(path, map_location=self.dev, weights_only=False)
        self.model.load_state_dict(sd["model"])
        if load_opt:
            self.opt.load_state_dict(sd["opt"])
        self.steps = sd["steps"]

    def mem_stats(self):
        return dict(self.stats())

    def stats(self):
        return {"steps": self.steps, "lr_now": self._lr(), "store_fill": float(self.store.fill_frac())}

    def info(self):
        return {**self.kw, **self.arch, "n_params": self.n_params, "context": 2 * self.P, "name": self.name}
