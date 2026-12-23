"""Reference plugin: the yardstick's native bptt arm (dense RNN, W_rec plastic, truncated BPTT per window) through
the plugin API. Default kw = the n1024 baseline at its yardstick lr (0.0003, wd 0.01; 0.003 diverged at V=16k).

    --arm plugin --plugin _scratch_gs/plugins/bptt_ref.py --plugin-kw '{"n": 1024, "lr": 0.0003, "wd": 0.01}'
"""
import copy

from brain.experiments import growth_yardstick as gy

ARM = "bptt"
DEFAULTS = {"n": 1024, "lr": 0.0003, "wd": 0.01}


class _Net:
    """What the runner sees as learner.net: sparse=True routes eval_mat / net_probe to net.owner (this learner)."""
    sparse = True

    def __init__(self, owner):
        self.owner = owner


class RefLearner:
    def __init__(self, kw, args, device):
        self.kw = {**DEFAULTS, **kw}
        self.inner = gy.Learner(ARM, self.kw["n"], self.kw["lr"], self.kw["wd"], args.seed, device,
                                K=self.kw.get("K", args.K))
        self.net = _Net(self)
        self.name = "ref_%s_n%d_lr%g" % (ARM, self.kw["n"], self.kw["lr"])

    # ---- required
    def step(self, x):
        """One window x (B_STREAMS x T_WIN+1 token ids): return the window-mean CE scored BEFORE learning, then learn."""
        return self.inner.step(x)

    def fork(self):
        f = copy.copy(self)
        f.inner = self.inner.fork()
        f.net = _Net(f)
        return f

    def eval_mat(self, M, skip, chunk=64):
        return gy.eval_mat(self.inner.net, M, skip, chunk)

    def probe(self, P, cols, fx):
        return gy.net_probe(self.inner.net, P, cols, fx)

    # ---- optional
    def stats(self):
        net = self.inner.net
        return {"dEin": float((net.Ein.detach().cpu() - self.inner.init_E).norm()),
                "dWrec": float((net.Wrec.detach().cpu() - self.inner.Wrec0).norm())}

    def info(self):
        n, V = self.kw["n"], self.inner.net.V
        return {**self.kw, "learned_params": 2 * V * n + V + n + n * n}     # Ein, Wout, c, b, W_rec


def build(V, args, device):
    assert V == gy.V
    return RefLearner(args.kw, args, device)
