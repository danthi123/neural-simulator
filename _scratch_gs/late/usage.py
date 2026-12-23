"""Lead 3 diagnostic (late-growth workflow 12-23): per-unit usage of the e-prop hidden units.

UnitRec accumulates, over ONE training window, per unit j: mean |h_j| (the leaky state the readout sees) and the
fraction of (stream, step) samples with |tanh(u_j)| > SAT (the nonlinearity's saturation). Read-only: it never
touches the tensors the learner computes with. usage_stats() turns the last window's record (+ W_out) into the
scalars that land in every checkpoint record (prefix use_):
  dead_frac      fraction of units whose mean |h| < 1% of the median unit's
  sat_mean       mean saturated-sample fraction over units; sat_unit_frac = fraction of units saturated > 50% of the time
  gini, ent      Gini coefficient and normalised entropy (H / ln n) of the usage distribution u_j / sum u
  top1_share     share of total usage held by the top 1% of units
  util_*         the same for the contribution utility u_j * ||W_out[:, j]|| (Dohare et al. 2024 style)
"""
import math

import torch

SAT = 0.99


class UnitRec:
    def __init__(self):
        self.abs = None
        self.sat = None
        self.cnt = 0

    def add(self, h, th):
        a = h.detach().abs().float().sum(0)
        s = (th.detach().abs() > SAT).float().sum(0)
        if self.abs is None:
            self.abs, self.sat = a, s
        else:
            self.abs = self.abs + a
            self.sat = self.sat + s
        self.cnt += int(h.shape[0])

    def means(self):
        if self.abs is None:
            return None, None
        return self.abs / self.cnt, self.sat / self.cnt


def _dist_stats(u, pre):
    u = u.double().clamp_min(0)
    n = u.numel()
    tot = float(u.sum())
    med = float(u.median())
    out = {pre + "dead_frac": float((u < 0.01 * med).double().mean()) if med > 0 else float((u <= 0).double().mean())}
    if tot <= 0:
        out.update({pre + "gini": 0.0, pre + "ent": 0.0, pre + "top1_share": 0.0})
        return out
    s, _ = torch.sort(u)
    i = torch.arange(1, n + 1, dtype=torch.float64, device=u.device)
    out[pre + "gini"] = float(((2 * i - n - 1) * s).sum() / (n * s.sum()))
    p = u / tot
    out[pre + "ent"] = float(-(p[p > 0] * p[p > 0].log()).sum() / math.log(n))
    k = max(1, int(math.ceil(0.01 * n)))
    out[pre + "top1_share"] = float(s[-k:].sum() / tot)
    out[pre + "median"] = med
    out[pre + "mean"] = tot / n
    return out


@torch.no_grad()
def usage_stats(rec, Wout=None):
    u, sat = rec.means()
    if u is None:
        return {}
    out = _dist_stats(u, "use_")
    out["use_sat_mean"] = float(sat.double().mean())
    out["use_sat_unit_frac"] = float((sat > 0.5).double().mean())
    if Wout is not None:
        wn = Wout.detach().float().norm(dim=0)                     # ||W_out[:, j]||
        out.update(_dist_stats(u * wn, "util_"))
    return out
