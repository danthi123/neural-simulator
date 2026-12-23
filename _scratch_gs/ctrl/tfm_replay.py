"""Fairness control for g4c4: the plain streaming transformer (_scratch_gs/plugins/tfm.py, size small, lr 1e-3, wd 0.1,
warmup 100, const lr: exactly the tfm_small baseline) PLUS the SAME in-stream replay as g4c4.

The replay code is NOT copied: this imports _scratch_gs/g4/c4.py and uses its ReplayTfm (buffer, uniform sampling over
(past window, stream row), previous-window prefix, one AdamW step per `rep`, cap) directly, with the c4 defaults
rep=1.0, cap=4608. Only the mixture (eprop specialist, counts, gate) is absent: the transformer is scored on its own
log-probs and trained on its own CE, then takes the replay steps. Differences from tfm_small: replay only. Differences
from g4c4's generalist: none in the transformer arm itself, but the init seed is args.seed (the tfm_small baseline's)
rather than args.seed+1; the replay sampler is re-seeded to c4's value (args.seed+1+4242) so the draws match.
kw: tsize (small), tlr (1e-3), twd (0.1), rep (1.0), cap (4608); cool_end / cool_frac (default absent = OFF,
byte-identical): linear lr cooldown (_scratch_gs/cooldown.py), passed to tfm.py (its replay steps reuse that lr).
"""
import importlib.util
import os

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


c4 = _load("ctrl_g4c4", os.path.join(HERE, "..", "g4", "c4.py"))
DEFAULTS = {"tsize": "small", "tlr": 1e-3, "twd": 0.1, "rep": c4.DEFAULTS["rep"], "cap": c4.DEFAULTS["cap"]}


class _Net:
    sparse = True

    def __init__(self, owner):
        self.owner = owner


class TfmReplay:
    def __init__(self, V, k, seed):
        self.V, self.k = V, k
        dev = torch.device(k["_device"])
        tkw = {"size": k["tsize"], "lr": k["tlr"], "wd": k["twd"]}
        if k.get("cool_end") is not None:                     # default OFF
            tkw.update({"cool_end": k["cool_end"], "cool_frac": k.get("cool_frac", 0.2)})
        self.comp = c4.ReplayTfm(V, tkw, seed, dev, k["rep"], k["cap"])
        self.comp.gen = torch.Generator().manual_seed(seed + 1 + 4242)   # same sampler stream as g4c4 at this seed
        self.T = self.comp.T
        self.net = _Net(self)
        self.name = "ctrl_tfm_%s_replay%g" % (k["tsize"], k["rep"]) + self.T.name[len("tfm_%s" % k["tsize"]):]

    def step(self, x):
        lg = self.comp.forward(x)
        loss = F.cross_entropy(lg.reshape(-1, self.V), x[:, 1:].reshape(-1)).detach()   # scored BEFORE learning
        self.comp.learn(None)
        return loss

    def fork(self):
        f = TfmReplay.__new__(TfmReplay)
        f.V, f.k, f.comp = self.V, self.k, self.comp.fork()
        f.T = f.comp.T
        f.net = _Net(f)
        f.name = self.name
        return f

    def eval_mat(self, M, skip, chunk=64):
        return self.T.eval_mat(M, skip, chunk)

    def probe(self, P, cols, fx):
        return self.T.probe(P, cols, fx)

    def stats(self):
        return {**self.T.stats(), **self.comp.stats()}

    def info(self):
        return {**self.T.info(), "rep": self.comp.rep, "cap": self.comp.cap}


def build(V, args, device):
    k = {**DEFAULTS, **args.kw, "_device": str(device)}
    return TfmReplay(V, k, args.seed)
