"""Recollection (B*) and the recollection boundary (`Brain(recollection_boundary=...)`, switch default None = off).

B* (brain/research/2026-12-04-bstar-confirm-prereg.md): for a heard question, the raw-S0 top K candidate episodes are each
reinstated (native gain) into the birth state of the PRETRAINED cortex; each candidate's greedy answer is scored by rho, the
per-token log-likelihood gain of that answer with the trace vs the bare birth state (how much the answer depends on THIS
trace). Fire iff the best rho >= the size's bar. Read-only: no episode is changed (no use boost).

The boundary itself lives in Brain.hear (brain/research/2026-12-04-recollection-boundary-confirm-prereg.md).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

K = 8
A_TOKENS = 12
BAR_BY_SIZE = {"1.5b": 0.873}   # fitted 12-04 on the B night-4 dev lives s10-12; confirmed on s200-211 (told-aware read)


def _greedy(cx, state, q):
    """Greedy answer to q from `state`: (token ids, summed log p). Stops at end of text or a blank line."""
    lg, st = cx.read(f"User: {q}\n\nAssistant:", state)
    ids, lp = [], 0.0
    for _ in range(A_TOKENS):
        p = F.log_softmax(lg.float(), -1)
        t = int(torch.argmax(p))
        if t == 0:
            break
        ids.append(t)
        lp += float(p[t])
        if "\n\n" in cx.pipe.decode(ids):
            break
        lg, st = cx.forward([t], st)
    return ids, lp


def _lp(cx, state, prompt, ids):
    """Teacher-forced log p of `ids` after `prompt`, read from `state`."""
    lg, st = cx.read(prompt, state)
    lp = 0.0
    for t in ids:
        lp += float(F.log_softmax(lg.float(), -1)[t])
        lg, st = cx.forward([t], st)
    return lp


@torch.no_grad()
def bstar(hippocampus, live_cortex, raw_cortex, base, cue, bar, exclude=()):
    """B* recall over the raw-S0 top K (similarities read on the live cortex, as today's recall does; rho on the
    pretrained cortex). Returns (episode index or None, best rho, fire)."""
    sims = hippocampus.similarities(live_cortex, base, cue)
    cand = [j for j in torch.argsort(sims, descending=True).tolist() if j not in set(exclude)][:K]
    rs = []
    for j in cand:
        st = raw_cortex.add_delta(base, hippocampus.episodes[j].delta, hippocampus.GAIN)
        ids, lp = _greedy(raw_cortex, st, cue)
        lpq = lp / len(ids) if ids else -math.inf   # the EXPLORE probe's arithmetic, kept exactly
        rho = (lpq * len(ids) - _lp(raw_cortex, base, f"User: {cue}\n\nAssistant:", ids)) / len(ids) if ids else -math.inf
        rs.append((rho, j))
    if not rs:
        return None, -math.inf, False
    best, jbest = max(rs)   # ties: the higher index, as the probe's sort did
    fire = best >= bar
    return (jbest if fire else None), best, fire


@torch.no_grad()
def weighted_winner_permanent(hippocampus, live_cortex, base, cue, exclude=()):
    """The guard: is today's strength-weighted winner (all non-excluded episodes) a permanent episode? Read-only."""
    score = hippocampus.scores(live_cortex, base, cue).clone()
    for i in exclude:
        if 0 <= i < len(score):
            score[i] = -1e9
    return bool(hippocampus.episodes[int(score.argmax())].permanent)
