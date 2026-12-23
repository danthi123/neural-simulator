"""g1c3 + Lead 3 usage logging (late-growth workflow 12-23). Behaviour is byte-identical to _scratch_gs/g1/c3.py:
the learner IS c3.MixLearner; only during step() is the e-prop net's step method shadowed (instance attribute) by a
recorder that calls the class method unchanged and reads h / tanh(u) into a UnitRec (usage.py). The shadow is
removed before step() returns, so forks and every scoring path use the untouched class method.
stats() adds the use_* / util_* scalars of the LAST training window (see usage.py).

    --arm plugin --plugin _scratch_gs/late/g1c3_usage.py --plugin-kw '{"n": 1024, "lr": 0.001, "wd": 0.05, "D2": 0.8, "D3": 0.8, "glr": 0.003}'
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "g1"))
import c3                                                       # noqa: E402
from usage import UnitRec, usage_stats                          # noqa: E402


class UsageLearner(c3.MixLearner):
    def step(self, x):
        net = self.inner.net
        rec = UnitRec()
        cls_step = type(net).step

        def recording_step(h, xt):
            h2, th = cls_step(net, h, xt)
            rec.add(h2, th)
            return h2, th

        net.step = recording_step
        try:
            ce = super().step(x)
        finally:
            del net.step
        self._rec = rec
        return ce

    def fork(self):
        f = super().fork()
        f._rec = None
        return f

    def stats(self):
        s = super().stats()
        rec = getattr(self, "_rec", None)
        if rec is not None:
            s.update(usage_stats(rec, self.inner.net.Wout))
        return s


def build(V, args, device):
    lrn = UsageLearner(V, args.kw, args, device)
    lrn.name = "g1c3_usage_n%d" % lrn.kw["n"]
    return lrn
