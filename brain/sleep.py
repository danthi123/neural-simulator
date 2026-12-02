"""Sleep: replay hippocampal episodes into the cortex's slow synapses (complementary learning systems).

Interleaved replay (record brief: research/findings/2026-08-26-cls-interleaved-consolidation-6seed-GO-...): every
replayed batch mixes stored episodes with ordinary experience, and a KL term holds ordinary behaviour to the
pretrained cortex, so learning new facts does not overwrite what the cortex already does. Episodes replay in
proportion to their strength (use, salience), so often-used memories consolidate most.
"""
from __future__ import annotations

import random

import torch
import torch.nn.functional as F


def _ids(cortex, text):
    return cortex.pipe.encode(text)


def sleep(plastic, base_state, episodes, generic, *, steps=200, lr=5e-4, kl_weight=1.0, seed=0, log=None, guard=(),
          guard_weight=None, trace=None):
    """episodes: list of (text, strength). generic: ordinary conversation texts. guard (default empty = off): extra
    texts held to the pretrained cortex by a SECOND KL term each step (the near-miss guard, brain/near_miss.py), weight
    guard_weight (None = kl_weight). With no guard the loop is unchanged. A guard item may be a (prefix, reply) pair:
    then the KL covers only the positions that predict the reply tokens, so the prefix (a heard turn) stays free to be
    learned by replay (reply-only rehearsal). A (prefix, reply, context) triple (the teacher night): the student reads
    prefix + reply with no context; the target is the pretrained cortex reading context + prefix + reply, on the
    positions that predict the reply. A `generic` item may be a str (unchanged path) or a (text, positions) pair (K-P-U,
    Brain(keep_bank="prior_u")): then the keep KL is indexed by `positions` (logit rows of the text) on both the
    reference and the student, and batchmean runs over the kept positions only. Replay RNG unchanged.
    trace (default None = off, the loop unchanged): (at, fn, out). Before the update of every step k in `at`, and once
    after the last step (k = steps), out["points"] gets {"step": k, **fn()}; fn must be read-only and draw no RNG.
    out["upd"] gets the L2 norm of every step's parameter change (a measurement only: brain/research/2026-12-02-night-trace.md).
    Returns the per-step losses."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    c = plastic.cortex
    opt = torch.optim.Adam([p for p in plastic.parameters() if p.requires_grad], lr=lr)
    weights = [max(s, 1e-3) for _, s in episodes]
    gen_ids = [_ids(c, g if isinstance(g, str) else g[0]) for g in generic]
    gen_pos = [None if isinstance(g, str) else list(g[1]) for g in generic]
    # the pretrained cortex's behaviour on ordinary text, held as the protection target
    plastic.enabled = False
    with torch.no_grad():
        ref = [F.log_softmax(plastic(ids, base_state)[0], -1) for ids in gen_ids]
        for j, pos in enumerate(gen_pos):
            if pos is not None:
                gen_pos[j] = torch.tensor(pos, dtype=torch.long, device=ref[j].device)
                ref[j] = ref[j][gen_pos[j]]
        g_ids, g_from, g_ref = [], [], []
        for g in guard:
            if isinstance(g, str) or len(g) == 2:
                ids = _ids(c, g if isinstance(g, str) else g[0] + g[1])
                k = 0 if isinstance(g, str) else max(len(_ids(c, g[0])) - 1, 0)
                g_ref.append(F.log_softmax(plastic(ids, base_state)[0], -1)[k:])
            else:   # (prefix, reply, context): the teacher reads the context first
                pi, ri, ci = _ids(c, g[0]), _ids(c, g[1]), _ids(c, g[2])
                ids, k = pi + ri, max(len(pi) - 1, 0)
                g_ref.append(F.log_softmax(plastic(ci + ids, base_state)[0], -1)[len(ci) + k:])
            g_ids.append(ids)
            g_from.append(k)
    plastic.enabled = True
    gw = kl_weight if guard_weight is None else guard_weight
    if trace is not None:
        t_at, t_fn, t_out = set(trace[0]), trace[1], trace[2]
        t_out.setdefault("points", [])
        t_out.setdefault("upd", [])
        t_params = [p for p in plastic.parameters() if p.requires_grad]
    grng = random.Random(seed + 7919)
    losses = []
    for step in range(steps):
        if trace is not None and step in t_at:
            with torch.no_grad():
                t_out["points"].append({"step": step, **t_fn()})
            plastic.enabled = True
        text, _ = rng.choices(episodes, weights=weights)[0]
        ids = _ids(c, text)
        logits, _ = plastic(ids, base_state)
        replay = F.cross_entropy(logits[:-1], torch.tensor(ids[1:], device=logits.device))
        j = rng.randrange(len(gen_ids))
        g_logits, _ = plastic(gen_ids[j], base_state)
        if gen_pos[j] is None:
            keep = F.kl_div(F.log_softmax(g_logits, -1), ref[j], log_target=True, reduction="batchmean")
        elif len(gen_pos[j]):
            keep = F.kl_div(F.log_softmax(g_logits, -1)[gen_pos[j]], ref[j], log_target=True, reduction="batchmean")
        else:   # a pair with no kept position adds no keep term
            keep = g_logits.sum() * 0.0
        loss = replay + kl_weight * keep
        if g_ids:
            m = grng.randrange(len(g_ids))   # own RNG: the replay sequence is the same as with no guard
            n_logits, _ = plastic(g_ids[m], base_state)
            near = F.kl_div(F.log_softmax(n_logits[g_from[m]:], -1), g_ref[m], log_target=True, reduction="batchmean")
            loss = loss + gw * near
        opt.zero_grad()
        loss.backward()
        if trace is not None:
            t_before = [q.detach().clone() for q in t_params]
        opt.step()
        if trace is not None:
            with torch.no_grad():
                t_out["upd"].append(float(sum(((q - b0).float() ** 2).sum() for q, b0 in zip(t_params, t_before)) ** 0.5))
        losses.append((float(replay), float(keep)))
        if log and step % 20 == 0:
            log(f"sleep step {step}: replay {float(replay):.3f} keep {float(keep):.4f}")
    if trace is not None:
        with torch.no_grad():
            t_out["points"].append({"step": steps, **t_fn()})
        plastic.enabled = True
    return losses
