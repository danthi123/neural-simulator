"""Recollection (B*) and the recollection boundary (`Brain(recollection_boundary=...)`, switch default None = off).

B* (brain/research/2026-12-04-bstar-confirm-prereg.md): for a heard question, the raw-S0 top K candidate episodes are each
reinstated (native gain) into the birth state of the PRETRAINED cortex; each candidate's greedy answer is scored by rho, the
per-token log-likelihood gain of that answer with the trace vs the bare birth state (how much the answer depends on THIS
trace). Fire iff the best rho >= the size's bar. Read-only: no episode is changed (no use boost).

The boundary itself lives in Brain.hear (brain/research/2026-12-04-recollection-boundary-confirm-prereg.md).
"""
from __future__ import annotations

import math
import os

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


# ---- the owner read for recollection_boundary="owner" (brain/research/2026-12-08-owner-matched-recall-prereg.md)
# DECLARED SCAFFOLD (brain/SCAFFOLDS.md): a fixed linear read of the frozen cortex, fitted ONLY on the 12 B* lives
# s200-211 (brain/experiments/fit_owner_probe.py), standing in for the missing abstract self/other tag.
OWNER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recollection_owner.pt")
_OWNER: dict = {}   # "probe" -> the loaded file (once); id(raw_cortex) -> (cortex, birth state, weight on its device)


def owner_probe():
    """The fitted owner probe (loaded once), or None when the file is missing."""
    if "probe" not in _OWNER:
        _OWNER["probe"] = torch.load(OWNER_PATH, map_location="cpu") if os.path.exists(OWNER_PATH) else None
    return _OWNER["probe"]


def owner_check(raw_cortex):
    """Refuse (ValueError) when there is no probe file or the cortex size / state width differs from the fit's."""
    from brain.cortex import model_size
    p = owner_probe()
    if p is None:
        raise ValueError(f"recollection_boundary='owner': no owner probe ({OWNER_PATH}); run brain.experiments.fit_owner_probe")
    name = getattr(raw_cortex, "model_name", None)
    size = model_size(name) if name else None
    if size != p["size"]:
        raise ValueError(f"recollection_boundary='owner': the owner probe was fitted on a {p['size']} cortex, not {size!r}")
    return p


@torch.no_grad()
def owner_score(raw_cortex, text):
    """o(text): the fitted linear read of the FROZEN cortex's end-of-text matrix-state delta (text + blank line read from
    the birth state; layer p["layer"]), exactly as fit_owner_probe computed it. > 0 = brain-owned. A question is read as
    "User: <question>"."""
    p = owner_probe()
    if p is None:
        raise ValueError(f"no owner probe ({OWNER_PATH})")
    key = id(raw_cortex)
    if key not in _OWNER or _OWNER[key][0] is not raw_cortex:
        from brain.brain import BIRTH
        _, base = raw_cortex.read(BIRTH, None)
        _OWNER[key] = (raw_cortex, base, p["weight"].float())
    _, base, w = _OWNER[key]
    _, st = raw_cortex.read(text + "\n\n", base)
    x = raw_cortex.matrix_delta(st, base)[3 * p["layer"] + 1].flatten().float().cpu()
    if x.numel() != w.numel():
        raise ValueError(f"owner probe width {w.numel()} != cortex state width {x.numel()}")
    return float(x @ w + p["bias"])
