"""g4c4 EXPLOIT of g3c3 (best 16M 4.778, best TS2 2.709) aimed at its weakest columns: the flattest slope (-0.192) and
transformer-like shift forgetting (ret +1.285), the two columns that predict it will be overtaken on the full stream.

g3c3 unchanged (tfm_small GENERALIST on its own CE + eprop n1024 SPECIALIST on its mixture posterior + exact trigram
memory + decaying recent trigram memory, one online gate), plus IN-STREAM REPLAY for the generalist only:
every window the learner keeps its token ids (int32 on the device, ~17 KB per window, 76 MB at 18M tokens), and after
the generalist's normal update it takes `rep` extra AdamW steps on a batch of 64 (window, stream-row) pairs drawn
UNIFORMLY from the whole past, each with its true previous-window prefix (the same 128-token context it is trained
and evaluated with). No offline epochs: every stream token is still scored once, before any learning on it.
Why the advantage should WIDEN with tokens: the 33M-parameter transformer is data-limited in a single pass (each
token is used for one gradient step); uniform replay gives every past token ~rep * ln(T / t) more steps, which keeps
early text (mem16), protects WikiText through the TinyStories shift (ret, replay is mostly WikiText there), and
adds effective data at a constant ratio, so the gap to the plain generalist should hold or grow as the stream grows.
The specialist and the counts are untouched (counts must not double-count; the specialist learns the residual).
kw: g3c3 kw (tsize, tlr, twd, n, lr, wd, K, D2, D3, glr, hl, fk, gh) + rep (1.0 replay steps per window), cap (4608).
"""
import copy
import importlib.util
import os

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


mc = _load("g4b_mixcore", os.path.join(HERE, "..", "g3", "mixcore.py"))

DEFAULTS = {"tsize": "small", "tlr": 1e-3, "twd": 0.1, "n": 1024, "lr": 0.001, "wd": 0.05, "K": 4, "D2": 0.8, "D3": 0.8,
            "glr": 3e-3, "hl": 1_000_000, "fk": 2.0, "gh": 0, "rep": 1.0, "cap": 4608}


class ReplayTfm(mc.TfmComp):
    """TfmComp (own-CE generalist) + uniform in-stream replay of stored windows."""

    def __init__(self, V, kw, seed, device, rep, cap):
        super().__init__(V, kw, seed, device, resid=False)
        self.rep, self.cap = float(rep), int(cap)
        self.buf, self.nbuf, self.credit, self.nrep = None, 0, 0.0, 0
        self.gen = torch.Generator().manual_seed(seed + 4242)
        self._x = None

    def forward(self, x):
        self._x = x
        return super().forward(x)

    def _store(self, x):
        if self.buf is None:
            self.buf = torch.zeros(self.cap, x.shape[0], x.shape[1], dtype=torch.int32, device=x.device)
        if x.shape[0] != self.buf.shape[1] or x.shape[1] != self.buf.shape[2]:
            return
        if self.nbuf >= self.buf.shape[0]:                    # double (a fork that grows gets its own tensor)
            self.buf = torch.cat([self.buf[:self.nbuf], torch.zeros_like(self.buf)], 0)
        self.buf[self.nbuf] = x.to(torch.int32)
        self.nbuf += 1

    def _replay(self):
        T = self.T
        B = self.buf.shape[1]
        j = torch.randint(1, self.nbuf, (B,), generator=self.gen).to(self.buf.device)
        r = torch.randint(0, B, (B,), generator=self.gen).to(self.buf.device)
        cur = self.buf[j, r].long()                            # [B, 65]
        pre = self.buf[j - 1, r, :-1].long()[:, -T.P:]         # previous window's inputs (the training prefix)
        inp, tgt = cur[:, :-1], cur[:, 1:]
        ctx = torch.cat([pre, inp], 1)
        lg = T._logits(ctx, pre.shape[1]).float()
        loss = F.cross_entropy(lg.reshape(-1, self.V), tgt.reshape(-1))
        T.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(T.model.parameters(), T.kw["clip"])
        T.opt.step()
        self.nrep += 1

    def learn(self, r):
        super().learn(r)
        x, self._x = self._x, None
        self._store(x)
        self.credit += self.rep
        while self.credit >= 1.0 and self.nbuf >= 2:
            self._replay()
            self.credit -= 1.0

    def fork(self):
        f = super().fork()
        # the buffer is SHARED: a fork only writes slots >= the main learner's nbuf, which the main learner never reads
        # (it overwrites them with its own windows later); a fork that outgrows it reallocates its own copy.
        f.gen = torch.Generator()
        f.gen.set_state(self.gen.get_state())                  # main's sampler is not advanced by the fork
        f._x = None
        return f

    def stats(self):
        return {**super().stats(), "replay_steps": self.nrep, "buf_windows": self.nbuf}


def build(V, args, device):
    k = {**DEFAULTS, **args.kw}
    dev = torch.device(device)
    tfm = ReplayTfm(V, {"size": k["tsize"], "lr": k["tlr"], "wd": k["twd"]}, args.seed + 1, dev, k["rep"], k["cap"])
    torch.manual_seed(args.seed)
    net = mc.EpropComp(V, k["n"], k["lr"], k["wd"], k["K"], args.seed, dev)
    slow = mc.SlowCount(V, dev, k["D2"], k["D3"])
    fast = mc.FastCount(V, dev, k["hl"], k["fk"])
    name = "g4c4_g3c3_replay%g_tfm_%s_eprop_n%d" % (k["rep"], k["tsize"], k["n"])
    return mc.Mix(V, k, args, dev, [tfm, net], [slow, fast], name, gh=k["gh"], glr=k["glr"])
