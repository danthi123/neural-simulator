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
cool_end / cool_frac (default absent = OFF, byte-identical): linear lr cooldown (_scratch_gs/cooldown.py) on EVERY lr
of the arm: the transformer (passed to tfm.py, so its replay steps too), the e-prop AdamW opt + optB (lr) and the gate
Adam (glr), all on the same window index. The count memories (SlowCount, FastCount) have no learning rate (exact
counts / a fixed half-life decay) and are untouched.
Ablations (default absent = OFF, byte-identical; _scratch_gs/abl/test_abl.py): "nocounts": true drops both count
memories from the mixture (the gate runs over the nets only, nf = 2 * nets + 1); "noeprop": true drops the e-prop
specialist (the gate runs over the transformer + the counts). Both together = the replay transformer alone under a
1-expert gate. noeprop + cool_end is refused. The name gets "_noeprop" / "_nocounts"; plugin_info "components" shows
what is in the gate.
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


class CoolMix(mc.Mix):
    """Mix + the linear cooldown on the e-prop optimisers and the gate (only built when cool_end is set)."""

    def setup_cool(self, cd, cfg, eprop, lr, glr):
        self._cool_scale, self.cool, self._eprop, self._cool_lr, self._cool_glr = cd.scale, cfg, eprop, lr, glr
        self._set_lr = cd.set_lr
        self.cool_k, self.cool_s = 0, 1.0

    def step(self, x):
        s = self._cool_scale(self.cool, self.cool_k)
        L = self._eprop.L
        self._set_lr(L.opt, self._cool_lr, s); self._set_lr(L.optB, self._cool_lr, s)
        self._set_lr(self.gopt, self._cool_glr, s)
        self.cool_k, self.cool_s = self.cool_k + 1, s
        return super().step(x)

    def fork(self):
        f = super().fork()
        f._eprop = f.nets[[c is self._eprop for c in self.nets].index(True)]
        return f

    def stats(self):
        L = self._eprop.L
        return {**super().stats(), "cool_scale": self.cool_s, "cool_k": self.cool_k,
                "lr_eprop": L.opt.param_groups[0]["lr"], "lr_gate": self.gopt.param_groups[0]["lr"]}


def build(V, args, device):
    k = {**DEFAULTS, **args.kw}
    dev = torch.device(device)
    tkw = {"size": k["tsize"], "lr": k["tlr"], "wd": k["twd"]}
    cool = k.get("cool_end") is not None
    if cool:                                                   # default OFF: nothing below changes when absent
        tkw.update({"cool_end": k["cool_end"], "cool_frac": k.get("cool_frac", 0.2)})
    tfm = ReplayTfm(V, tkw, args.seed + 1, dev, k["rep"], k["cap"])
    noeprop, nocounts = bool(k.get("noeprop", False)), bool(k.get("nocounts", False))   # ablations, default OFF
    if noeprop and cool:
        raise ValueError("noeprop with cool_end is not supported (CoolMix drives the e-prop optimisers)")
    torch.manual_seed(args.seed)
    net = None if noeprop else mc.EpropComp(V, k["n"], k["lr"], k["wd"], k["K"], args.seed, dev)
    experts = [] if nocounts else [mc.SlowCount(V, dev, k["D2"], k["D3"]), mc.FastCount(V, dev, k["hl"], k["fk"])]
    nets = [tfm] if noeprop else [tfm, net]
    name = "g4c4_g3c3_replay%g_tfm_%s_eprop_n%d" % (k["rep"], k["tsize"], k["n"])
    name += "_noeprop" if noeprop else ""
    name += "_nocounts" if nocounts else ""
    if not cool:
        return mc.Mix(V, k, args, dev, nets, experts, name, gh=k["gh"], glr=k["glr"])
    cd = _load("g4c4_cooldown", os.path.join(HERE, "..", "cooldown.py"))
    cfg = cd.from_kw(k)
    m = CoolMix(V, k, args, dev, nets, experts, name + cd.tag(cfg), gh=k["gh"], glr=k["glr"])
    m.setup_cool(cd, cfg, net, k["lr"], k["glr"])
    return m
