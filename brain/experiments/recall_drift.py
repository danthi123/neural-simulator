# Capability: Sleep consolidation
# Record: brain/research/2026-11-29-recall-per-drift-candidates.md
# Expected-fail: at 0.1B with 12 told facts, recall per unit of drift may be set by the cortex's capacity to hold a name
#   behind a question it never heard (the form limit), not by where the update goes; then every switch moves recall and
#   drift together along the reference arms' line. That is a verdict on these three methods, not on consolidation.
"""Recall-per-drift night: brain.sleep.sleep (Adam on the adapters, replay CE + KL to the pretrained cortex) with three
explore switches (EXPLORE explore_recall_drift_01b; candidates 1-3 of the note). All off -> three_factor_sleep calls
brain.sleep.sleep itself, so nothing here is on the registered path; with every switch at its neutral value this loop
reproduces brain.sleep.sleep's losses exactly (tested).

1. adv_power p > 0 (hippocampal advantage). Before the night, per told episode, the pretrained cortex predicts each
   token twice: cold (reading the episode alone: what the cortex knows) and reinstated (reading the episode a second
   time after the first: what the hippocampus' copy makes predictable). gain_t = max(0, lp_reinstated - lp_cold): the
   part of the episode only the hippocampus holds. Replay CE is weighted per token by gain^p (mean 1 per episode), so
   tokens the cortex already predicts (the turn frame, the stock reply) stop driving plasticity.
2. cycles K > 1 (consolidation-gated replay over sleep cycles). The night is K cycles. At each cycle start the cortex
   (hippocampus off, adapters as they are) is scored on each episode by the gain^1-weighted CE (nats on the
   hippocampus-only tokens). Replay draws episodes in proportion to strength x that CE (weakly held first; Schapiro
   2018); with stop_ce > 0 an episode under stop_ce is no longer replayed, and the night ends when none is left.
3. dream_n N > 0 (day-residue dreams as the keep set). N dreams: the cortex free-runs dream_len tokens (T 1.0, top_p
   0.7, seeded) from the first dream_seed_tokens tokens of each episode in turn (the frame the day was heard in); the
   pretrained cortex's reading of each dream joins the keep set. dream_every E > 0: every E steps the dreams are
   re-dreamt by the CURRENT (changed) cortex, so the keep KL lands on what the night's changes make the brain say
   (Crick-Mitchison reverse learning); E = 0 dreams once, pretrained.
The reinstated second reading is a host-arranged code-substitute (brain/PREREQUISITES.md, sleep consolidation)."""
from __future__ import annotations

import random

import torch
import torch.nn.functional as F

DREAM_SEED_OFFSET = 31337
DREAM_TOP_P = 0.7          # as brain/near_miss.py's sampled rewrites
NEUTRAL = {"adv_power": 0.0, "cycles": 1, "stop_ce": 0.0, "dream_n": 0, "dream_len": 32, "dream_every": 0,
           "dream_seed_tokens": 2}


def check(opts):
    """Refuse a switch whose prerequisite is off (it would be silently ignored)."""
    o = {**NEUTRAL, **opts}
    bad = []
    if o["adv_power"] < 0:
        bad.append("adv_power must be >= 0")
    if o["cycles"] < 1:
        bad.append("cycles must be >= 1")
    if o["stop_ce"] and o["cycles"] < 2:
        bad.append("stop_ce needs cycles >= 2")
    if o["dream_n"] < 0 or o["dream_len"] < 1 or o["dream_seed_tokens"] < 1:
        bad.append("dream_n >= 0, dream_len >= 1, dream_seed_tokens >= 1")
    if not o["dream_n"] and (o["dream_every"] or o["dream_len"] != NEUTRAL["dream_len"]
                             or o["dream_seed_tokens"] != NEUTRAL["dream_seed_tokens"]):
        bad.append("dream_every / dream_len / dream_seed_tokens need dream_n > 0")
    if bad:
        raise SystemExit("recall_drift switches: " + "; ".join(bad))
    return o


def token_gain(pc, state, ids):
    """(lp_cold, lp_reinstated, gain) over the T-1 predicted tokens of `ids`, pretrained cortex (adapters off)."""
    T = len(ids)
    was, pc.enabled = pc.enabled, False
    try:
        with torch.no_grad():
            tgt = torch.tensor(ids[1:], device=pc.z["emb.weight"].device)
            cold = F.log_softmax(pc(ids, state)[0][:-1].float(), -1).gather(1, tgt[:, None])[:, 0]
            two = F.log_softmax(pc(list(ids) + list(ids), state)[0].float(), -1)
            rein = two[T:2 * T - 1].gather(1, tgt[:, None])[:, 0]
    finally:
        pc.enabled = was
    return cold, rein, (rein - cold).clamp(min=0.0)


def gain_weights(gain, p):
    """gain^p normalised to mean 1 (all-zero gain -> uniform)."""
    w = gain ** p
    m = float(w.mean())
    return torch.ones_like(gain) if m <= 0 else w / m


def weighted_ce(pc, state, ids, w):
    with torch.no_grad():
        lg = pc(ids, state)[0][:-1]
        ce = F.cross_entropy(lg, torch.tensor(ids[1:], device=lg.device), reduction="none")
    return float((w.to(ce.device) * ce).mean())


def _sample(logits, gen, temperature=1.0, top_p=DREAM_TOP_P):
    probs = torch.softmax(logits.double().cpu() / temperature, -1)
    sp, si = torch.sort(probs, descending=True)
    keep = (sp.cumsum(0) - sp) < top_p          # the smallest prefix reaching top_p (the top token always kept)
    sp = sp * keep
    return int(si[torch.multinomial(sp / sp.sum(), 1, generator=gen)])


def dream(pc, state, seed_ids, n_tokens, gen):
    """The cortex free-runs n_tokens from seed_ids (as it is now: adapters on or off by pc.enabled). Token ids."""
    out = list(seed_ids)
    with torch.no_grad():
        lg, st = pc(seed_ids, state)
        lg = lg[-1]
        for _ in range(n_tokens):
            t = _sample(lg, gen)
            if t == 0:
                break
            out.append(t)
            lg, st = pc([t], st)
            lg = lg[-1]
    return out


def night(plastic, base_state, episodes, generic, *, steps=200, lr=5e-4, kl_weight=1.0, seed=0, log=None, info=None,
          adv_power=0.0, cycles=1, stop_ce=0.0, dream_n=0, dream_len=32, dream_every=0, dream_seed_tokens=2):
    """brain.sleep.sleep's loop (same RNG draws: one episode by weight, one keep text, per step) with the switches.
    episodes: (text, strength); generic: keep texts (str). Returns per-step (replay, keep); `info` gets the record."""
    o = check(dict(adv_power=adv_power, cycles=cycles, stop_ce=stop_ce, dream_n=dream_n, dream_len=dream_len,
                   dream_every=dream_every, dream_seed_tokens=dream_seed_tokens))
    if any(not isinstance(g, str) for g in generic):
        raise NotImplementedError("recall_drift.night: keep texts must be str")
    rng = random.Random(seed)
    torch.manual_seed(seed)
    c = plastic.cortex
    enc = c.pipe.encode
    opt = torch.optim.Adam([p for p in plastic.parameters() if p.requires_grad], lr=lr)
    strength = [max(s, 1e-3) for _, s in episodes]
    ep_ids = [enc(t) for t, _ in episodes]
    gen_ids = [enc(g) for g in generic]

    def ref_of(ids_list):
        was, plastic.enabled = plastic.enabled, False
        try:
            with torch.no_grad():
                return [F.log_softmax(plastic(ids, base_state)[0], -1) for ids in ids_list]
        finally:
            plastic.enabled = was

    ref = ref_of(gen_ids)
    plastic.enabled = True
    use_gain = o["adv_power"] > 0 or o["cycles"] > 1
    gains = [token_gain(plastic, base_state, ids)[2] for ids in ep_ids] if use_gain else None
    w_rep = [gain_weights(g, o["adv_power"]) for g in gains] if o["adv_power"] > 0 else None
    w_pri = [gain_weights(g, 1.0) for g in gains] if o["cycles"] > 1 else None
    dgen = torch.Generator().manual_seed(seed + DREAM_SEED_OFFSET)
    dreams, d_ref, regens, dream_log = [], [], 0, []

    def redream():
        nonlocal dreams, d_ref
        dreams = [dream(plastic, base_state, ep_ids[i % len(ep_ids)][:o["dream_seed_tokens"]], o["dream_len"], dgen)
                  for i in range(o["dream_n"])]
        d_ref = ref_of(dreams)
        dream_log.append([c.pipe.decode(d) for d in dreams[:3]])

    if o["dream_n"]:
        was, plastic.enabled = plastic.enabled, False   # the first dreams: the pretrained cortex
        try:
            redream()
        finally:
            plastic.enabled = was
    bounds = {round(steps * k / o["cycles"]) for k in range(o["cycles"])} if o["cycles"] > 1 else set()
    weights, pri_log, stopped = list(strength), [], None
    losses = []
    for step in range(steps):
        if step in bounds:
            u = [weighted_ce(plastic, base_state, ids, w) for ids, w in zip(ep_ids, w_pri)]
            pri_log.append(u)
            weights = [s * x if x > o["stop_ce"] else 0.0 for s, x in zip(strength, u)]
            if not any(weights):
                stopped = step
                break
        if o["dream_n"] and o["dream_every"] and step and step % o["dream_every"] == 0:
            redream()                                   # the changed cortex dreams now
            regens += 1
        j_ep = rng.choices(range(len(episodes)), weights=weights)[0]
        ids = ep_ids[j_ep]
        logits, _ = plastic(ids, base_state)
        tgt = torch.tensor(ids[1:], device=logits.device)
        if w_rep is None:
            replay = F.cross_entropy(logits[:-1], tgt)
        else:
            replay = (w_rep[j_ep].to(logits.device) * F.cross_entropy(logits[:-1], tgt, reduction="none")).mean()
        pool_ids, pool_ref = gen_ids + dreams, ref + d_ref
        j = rng.randrange(len(pool_ids))
        g_logits, _ = plastic(pool_ids[j], base_state)
        keep = F.kl_div(F.log_softmax(g_logits, -1), pool_ref[j], log_target=True, reduction="batchmean")
        loss = replay + kl_weight * keep
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append((float(replay), float(keep)))
        if log and step % 20 == 0:
            log(f"sleep step {step}: replay {float(replay):.3f} keep {float(keep):.4f}")
    if info is not None:
        rec = {"switches": {k: v for k, v in o.items() if v != NEUTRAL[k]}, "steps_planned": steps,
               "steps_run": len(losses), "stopped_at": stopped}
        if gains is not None:
            # how concentrated the hippocampus-only signal is: share of each episode's gain on its top token
            rec["gain_top_share"] = sum(float(g.max() / g.sum()) if float(g.sum()) > 0 else 0.0 for g in gains) / len(gains)
            rec["gain_mean"] = sum(float(g.mean()) for g in gains) / len(gains)
        if pri_log:
            rec["priority_ce"] = pri_log
            rec["priority_end"] = [weighted_ce(plastic, base_state, ids, w) for ids, w in zip(ep_ids, w_pri)]
        if o["dream_n"]:
            rec.update(n_dreams=len(dreams), dream_regens=regens, dream_tokens=sum(len(d) for d in dreams),
                       dream_samples=dream_log)
        info.update(rec)
    return losses
