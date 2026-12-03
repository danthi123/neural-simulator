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


# UCD sibling-draw RNG offset. 104729 (KEEP_BANK_SEED_OFFSET) is NOT used: Brain draws the keep subset from
# Random(sleep_seed + sleeps + 104729), the same value as this seed + 104729. 15485863 is RELEASE_SEED_OFFSET. This one
# (the 2,000,000th prime) collides with no seed in the sleep RNG space.
UNCOUPLED_SEED_OFFSET = 32452843
UNCOUPLED_ACTIVE_NATS = 0.01   # A1 (12-03, before data): a tail token counts as hinge-active when its excess > 0.01 nats
FOREIGN_PICK_OFFSET = 49979687   # A2 (12-03, before FOREIGN data): own RNG for the foreign-text pick (urng untouched)
# MSH, minimum-snapshot hold (brain/research/2026-12-03-min-snapshot-hold.md; declared scaffolds in SCAFFOLDS.md)
HOLD_EVERY = 4      # meter cadence (steps)
HOLD_UNTIL = 64     # last meter step; no k* found by then = no hold that night
HOLD_BAR = 0.9      # an episode is consolidated at k* when its greedy next token matches on >= 90% of its positions
# HFC, heard-frame consolidation (brain/research/2026-12-03-heard-frame-consolidation.md; declared scaffolds in SCAFFOLDS.md)
FRAME_BIND_MODES = ("mask", "bind", "bind_user")
FRAME_TOKENS = (" My", " I", " my")   # an onset on one of these marks the onset rule as broken (prereg ENGAGEMENT line)
FRAME_BIND_DIAG_EVERY = 32   # with no trace: the gradient diagnostic on the first positive-hinge step of each 32-step block
FRAME_BIND_LATE = 64         # the prereg's "after step 64" engagement read


def _ids(cortex, text):
    return cortex.pipe.encode(text)


def _tail_logp(plastic, base_state, full, first):
    """log p of the tokens full[first:] (each read from the logits one position before it), float32."""
    logits, _ = plastic(full, base_state)
    lp = F.log_softmax(logits[first - 1:-1].float(), -1)
    return lp.gather(1, torch.tensor(full[first:], device=lp.device)[:, None])[:, 0]


def _uncoupled_hinge(plastic, base_state, c, i, ep_ids, ep_on, weights, urng, mode, u_share, u_depr, u_top, u_pairs=None,
                     frng=None, f_ids=None, u_short=None):
    """The UCD hinge (mean over tail tokens of relu(logp_adapters - logp_frozen)) for episode i, or None when skipped
    (appends None to the logs). Draws only from urng. The frozen pass runs adapters off under no_grad and restores
    plastic.enabled even on an exception. "foreign" (A2): j is drawn exactly as in "store" but only its onset length is used;
    the cue is the first ep_on[j] tokens of a foreign text f_ids[k] (the frozen cortex's own "User:" samples, no stored
    memory), k picked by ONE frng.random() per step (skipped steps too) among the texts at least ep_on[j] long (none: all
    texts, the step counted in u_short)."""
    oi = ep_on[i]
    assert oi is None or oi < len(ep_ids[i]) - 1, "onset leaves an empty tail"
    j = None
    if mode in ("store", "foreign"):   # drawn every step, so the stream does not depend on which steps were skipped
        # a sibling whose pre-onset context equals i's own (a duplicate cue) is no wrong cue: weight 0 (SCAFFOLDS)
        w = [0.0 if (k == i or ep_on[k] is None or (oi is not None and ep_ids[k][:ep_on[k]] == ep_ids[i][:oi]))
             else weights[k] for k in range(len(weights))]
        if sum(w) > 0:
            j = urng.choices(range(len(w)), weights=w)[0]
    fk = cue = None
    if mode == "foreign":
        r = frng.random()   # one draw every step, skipped or not
        if j is not None:
            elig = [q for q in range(len(f_ids)) if len(f_ids[q]) >= ep_on[j]]
            if elig:
                fk = elig[int(r * len(elig))]
            else:
                fk = int(r * len(f_ids))
                if oi is not None:   # a shortfall counts only on a step that uses the cue
                    u_short.append(len(u_share))
            cue = f_ids[fk][:ep_on[j]]
    if u_pairs is not None:
        u_pairs.append((i, j) if mode != "foreign" else (i, j, fk, None if cue is None else len(cue), None if j is None else ep_on[j]))
    if oi is None or (mode in ("store", "foreign") and j is None):
        u_share.append(None)
        u_depr.append(None)
        return None
    if mode == "store":
        full, first = ep_ids[j][:ep_on[j]] + ep_ids[i][oi:], ep_on[j]
    elif mode == "foreign":
        full, first = cue + ep_ids[i][oi:], len(cue)
    else:
        sep = _ids(c, "\n\n")[-1]   # one fixed cue-free context token (the turn separator), the same for every episode
        full, first = [sep] + ep_ids[i][oi:], 1   # the same tokens are scored as in "store"
    was = plastic.enabled
    try:
        plastic.enabled = False
        with torch.no_grad():
            lp0 = _tail_logp(plastic, base_state, full, first)
    finally:
        plastic.enabled = was
    lp = _tail_logp(plastic, base_state, full, first)
    ex = lp - lp0
    hinge = F.relu(ex).mean()
    u_share.append(round(float((ex.detach() > UNCOUPLED_ACTIVE_NATS).float().mean()), 5))   # A1: active = excess > 0.01 nats
    u_depr.append(round(float(hinge.detach()), 6))
    k = min(3, len(ex))
    vals, idx = ex.detach().topk(k)
    toks = full[first:]
    u_top.extend((float(v), toks[int(q)]) for v, q in zip(vals, idx) if float(v) > 0)
    u_top.sort(key=lambda x: -x[0])
    del u_top[20:]
    return hinge


def _grad_diag(params, replay, hinge_term):
    """Norm ratio |g_hinge| / |g_replay| and their cosine. torch.autograd.grad with retain_graph: .grad, the adapters and
    every RNG are untouched."""
    def flat(term):
        gs = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
        return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1).float() for g, p in zip(gs, params)])
    gr, gh = flat(replay), flat(hinge_term)
    nr, nh = float(gr.norm()), float(gh.norm())
    return {"ratio": nh / nr if nr > 0 else None, "cos": float(gr @ gh) / (nr * nh) if nr > 0 and nh > 0 else None}


def _frame_hinge(plastic, base_state, prefix, tail):
    """HFC hinge: mean over the tail tokens of relu(logp_adapters - logp_frozen), the tail read after `prefix` (token
    ids). The frozen pass runs adapters off under no_grad and restores plastic.enabled even on an exception. No RNG."""
    full, first = list(prefix) + list(tail), len(prefix)
    was = plastic.enabled
    try:
        plastic.enabled = False
        with torch.no_grad():
            lp0 = _tail_logp(plastic, base_state, full, first)
    finally:
        plastic.enabled = was
    ex = _tail_logp(plastic, base_state, full, first) - lp0
    return F.relu(ex).mean(), ex.detach()


def _meter(plastic, base_state, m_ids, m_from, m_ref):
    """MSH meter: mean over meter texts of KL(frozen || adapted) per predicted position (the keep term's convention),
    on the positions that predict each text's continuation. No grad, no RNG."""
    v = []
    for ids, k, ref in zip(m_ids, m_from, m_ref):
        lg = F.log_softmax(plastic(ids, base_state)[0][k:-1].float(), -1)
        v.append(float(F.kl_div(lg, ref.to(lg.device), log_target=True, reduction="batchmean")))
    return sum(v) / len(v)


def _kstar(reads):
    """First read q (an index into reads) with two later reads both higher; None if there is none."""
    for q in range(len(reads) - 2):
        if reads[q + 1][1] > reads[q][1] and reads[q + 2][1] > reads[q][1]:
            return q
    return None


def sleep(plastic, base_state, episodes, generic, *, steps=200, lr=5e-4, kl_weight=1.0, seed=0, log=None, guard=(),
          guard_weight=None, trace=None, uncoupled=None, uncoupled_weight=1.0, uncoupled_out=None, uncoupled_foreign=None,
          hold=None, hold_out=None, frame_bind=None, frame_bind_weight=1.0, frame_bind_out=None):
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
    uncoupled (default None = off, the loop byte-identical: brain/research/2026-12-03-uncoupled-reactivation.md): "store" or
    "free". Episodes are then (text, strength, onset) triples (onset = the token index of the telling's news onset, or None;
    a 2-tuple = no onset). Each step adds one uncoupled reactivation of the replayed episode i: a hinge
    uncoupled_weight * mean relu(logp_adapters - logp_frozen) over the tail of i (tokens from its onset to its end). "store":
    the tail is read after a sibling j != i drawn by strength (own RNG, seed + UNCOUPLED_SEED_OFFSET) up to j's onset, so the
    memory is called up under a cue that is not its own. "free": the tail is read from the base state with only one
    fixed turn-separator token as context (no cue, the same for every episode; never a piece of i's own cue). A sibling whose
    pre-onset text equals i's is given weight 0 (a duplicate cue is not a wrong cue); the (i, j) draws are logged. The frozen reference is the adapters-off pass under no_grad. No hinge draws
    from the replay/keep/guard RNGs. uncoupled_out (a dict) receives the per-step share/depression, the top-excess tokens
    and, at trace steps, the hinge-vs-replay gradient norm ratio and cosine (autograd.grad, retain_graph; .grad, the adapters
    and every RNG untouched). "foreign" (A2, the lesion that replaced "free"): uncoupled_foreign = the foreign texts; the
    cue is a length-matched piece of one of them (see _uncoupled_hinge); its own pick RNG (seed + FOREIGN_PICK_OFFSET).
    hold (default None = off, the loop byte-identical: brain/research/2026-12-03-min-snapshot-hold.md, MSH): a list of
    (prefix, continuation) meter texts (the frozen cortex's own continuations of heard turns; read only, never trained).
    Before the update of steps 0, HOLD_EVERY, ..., HOLD_UNTIL a no-grad meter reads KL(frozen || adapted) on the positions
    predicting each continuation. k* = the first read followed by two higher reads. When k* is found (two reads later), the
    adapters as they were at k* score every episode (no grad): an episode is consolidated if its greedy next token matches
    the text on >= HOLD_BAR of its positions, and its log-softmax at k* is kept as its snapshot. From then on a consolidated
    episode's replay term is KL(snapshot || adapted) (same draw, same weight); others keep the replay CE. No RNG is drawn.
    hold_out (a dict) receives the meter reads, k*, the step the hold began, the consolidated indices and the held steps.
    frame_bind (default None = off, the loop byte-identical: brain/research/2026-12-03-heard-frame-consolidation.md, HFC):
    "mask", "bind" or "bind_user". Episodes are then (text, strength, onset, end, prefix) tuples; onset None (or a 2-tuple)
    = not eligible (plain replay CE). For an eligible episode the replay CE covers only the positions >= onset (targets
    ids[onset:]). "bind"/"bind_user" add frame_bind_weight * mean relu(logp_adapters - logp_frozen) over the tail
    ids[onset:end] read after `prefix` (token ids: the brain's speaking frame + the pre-onset text for "bind", the unchanged
    "User:" frame + pre-onset text for "bind_user"; built by Brain); frozen = adapters off under no_grad. No RNG is drawn.
    frame_bind_out (a dict) receives the per-step hinge, the engagement shares, the hinge/replay gradient diagnostics
    (trace steps when trace is on, else the first positive-hinge step of every FRAME_BIND_DIAG_EVERY block) and the onset
    facts (token histogram, onsets on FRAME_TOKENS). Not combinable with uncoupled.
    Returns the per-step losses."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    c = plastic.cortex
    opt = torch.optim.Adam([p for p in plastic.parameters() if p.requires_grad], lr=lr)
    weights = [max(e[1], 1e-3) for e in episodes]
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
    if hold is not None:
        if not hold:
            raise ValueError("hold needs at least one meter text")
        h_params = [p for p in plastic.parameters() if p.requires_grad]
        m_ids, m_from = [], []
        for pre, cont in hold:
            ids = _ids(c, pre + cont)
            k = max(len(_ids(c, pre)) - 1, 0)
            if len(ids) - 1 - k <= 0:   # no continuation position to read (review 12-03)
                continue
            m_ids.append(ids)
            m_from.append(k)
        if not m_ids:
            raise ValueError("hold: no meter text has a continuation position")
        plastic.enabled = False
        with torch.no_grad():
            # kept on the CPU (review 12-03: full-vocab rows per text would sit on the GPU all night)
            m_ref = [F.log_softmax(plastic(ids, base_state)[0][k:-1].float(), -1).cpu() for ids, k in zip(m_ids, m_from)]
        plastic.enabled = True
        h_ep_ids = [_ids(c, e[0]) for e in episodes]
        h_reads, h_saved, h_snap, h_cons, h_kstar, h_from, h_held, h_match = [], {}, {}, set(), None, None, [], []
    if uncoupled is not None:
        if uncoupled not in ("store", "free", "foreign"):
            raise ValueError(f"uncoupled must be None, 'store', 'free' or 'foreign', not {uncoupled!r}")
        if (uncoupled == "foreign") != (uncoupled_foreign is not None):
            raise ValueError("uncoupled_foreign must be given with uncoupled='foreign' and only then")
        frng = random.Random(seed + FOREIGN_PICK_OFFSET) if uncoupled == "foreign" else None
        f_ids = [_ids(c, t) for t in uncoupled_foreign] if uncoupled == "foreign" else None
        if f_ids is not None and not any(f_ids):
            raise ValueError("uncoupled_foreign holds no tokens")
        urng = random.Random(seed + UNCOUPLED_SEED_OFFSET)   # own RNG: replay, keep and guard draws are unchanged
        ep_ids = [_ids(c, e[0]) for e in episodes]
        ep_on = [e[2] if len(e) > 2 else None for e in episodes]
        u_params = [p for p in plastic.parameters() if p.requires_grad]
        u_share, u_depr, u_top, u_grad, u_pairs, u_short = [], [], [], [], [], []
    if frame_bind is not None:
        if frame_bind not in FRAME_BIND_MODES:
            raise ValueError(f"frame_bind must be None, 'mask', 'bind' or 'bind_user', not {frame_bind!r}")
        if uncoupled is not None:
            raise ValueError("frame_bind and uncoupled are separate conditions; not both in one night")
        fb_ids = [_ids(c, e[0]) for e in episodes]
        fb_on, fb_end, fb_pre = [], [], []
        for e, eids in zip(episodes, fb_ids):
            o = e[2] if len(e) > 2 else None
            end = (e[3] if len(e) > 3 and e[3] is not None else len(eids)) if o is not None else None
            pre = e[4] if len(e) > 4 else None
            if o is not None:
                if not 1 <= o < end <= len(eids):
                    raise ValueError(f"frame_bind: bad tail [{o}, {end}) for an episode of {len(eids)} tokens")
                if frame_bind != "mask" and not pre:
                    raise ValueError("frame_bind: an eligible episode needs a hinge prefix in 'bind'/'bind_user'")
            fb_on.append(o)
            fb_end.append(end)
            fb_pre.append(list(pre) if pre else None)
        fb_params = [p for p in plastic.parameters() if p.requires_grad]
        fb_hinge, fb_active, fb_masked, fb_grad, fb_blocks = [], [], [], [], set()
    losses = []
    for step in range(steps):
        if trace is not None and step in t_at:
            with torch.no_grad():
                t_out["points"].append({"step": step, **t_fn()})
            plastic.enabled = True
        if hold is not None and h_kstar is None and step % HOLD_EVERY == 0 and step <= HOLD_UNTIL:
            with torch.no_grad():
                h_reads.append((step, _meter(plastic, base_state, m_ids, m_from, m_ref)))
                h_saved[step] = [q.detach().clone() for q in h_params]
                q = _kstar(h_reads)
                if q is not None:
                    h_kstar, h_from = h_reads[q][0], step
                    now_p = [p.detach().clone() for p in h_params]
                    for p, s0 in zip(h_params, h_saved[h_kstar]):
                        p.copy_(s0)
                    for e, eids in enumerate(h_ep_ids):
                        lp = F.log_softmax(plastic(eids, base_state)[0][:-1].float(), -1)
                        hit = (lp.argmax(-1) == torch.tensor(eids[1:], device=lp.device)).float().mean().item()
                        h_match.append(round(hit, 4))
                        if hit >= HOLD_BAR:
                            h_cons.add(e)
                            h_snap[e] = lp.cpu()
                    for p, s1 in zip(h_params, now_p):
                        p.copy_(s1)
                    h_saved.clear()
                else:
                    for k_old in [k for k in h_saved if k < h_reads[-1][0] - 2 * HOLD_EVERY]:
                        del h_saved[k_old]   # only the last three reads can still become k*
        i_ep = rng.choices(range(len(episodes)), weights=weights)[0]   # same draw as choices(episodes, ...)
        text = episodes[i_ep][0]
        ids = _ids(c, text)
        logits, _ = plastic(ids, base_state)
        if hold is not None and i_ep in h_cons:   # MSH: a consolidated episode is held to its k* snapshot
            replay = F.kl_div(F.log_softmax(logits[:-1].float(), -1), h_snap[i_ep].to(logits.device), log_target=True,
                              reduction="batchmean")
            h_held.append(step)
        elif frame_bind is not None and fb_on[i_ep] is not None:   # HFC: learn only from the news onset on
            o = fb_on[i_ep]
            replay = F.cross_entropy(logits[o - 1:-1], torch.tensor(ids[o:], device=logits.device))
            fb_masked.append(step)
        else:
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
        if uncoupled is not None:
            hinge = _uncoupled_hinge(plastic, base_state, c, i_ep, ep_ids, ep_on, weights, urng, uncoupled, u_share,
                                     u_depr, u_top, u_pairs, frng, f_ids, u_short)
            if hinge is not None:
                if trace is not None and step in t_at:
                    u_grad.append({"step": step, **_grad_diag(u_params, replay, uncoupled_weight * hinge)})
                loss = loss + uncoupled_weight * hinge
        if frame_bind is not None and frame_bind != "mask":
            if fb_on[i_ep] is None:
                fb_hinge.append(None)
                fb_active.append(None)
            else:
                fhinge, fex = _frame_hinge(plastic, base_state, fb_pre[i_ep], fb_ids[i_ep][fb_on[i_ep]:fb_end[i_ep]])
                hv = float(fhinge.detach())
                fb_hinge.append(hv)
                fb_active.append(round(float((fex > UNCOUPLED_ACTIVE_NATS).float().mean()), 5))
                if trace is not None:
                    diag = step in t_at
                else:
                    diag = hv > 0 and step // FRAME_BIND_DIAG_EVERY not in fb_blocks
                if diag:
                    fb_blocks.add(step // FRAME_BIND_DIAG_EVERY)
                    fb_grad.append({"step": step, **_grad_diag(fb_params, replay, frame_bind_weight * fhinge)})
                loss = loss + frame_bind_weight * fhinge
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
    if uncoupled is not None and uncoupled_out is not None:
        top = sorted(u_top, key=lambda x: -x[0])[:20]
        uncoupled_out.update({"pairs": u_pairs, "share": u_share, "depression": u_depr, "grad": u_grad,
                              "top_excess": [{"excess": round(x, 4), "token": c.pipe.decode([t])} for x, t in top],
                              "n_skipped_steps": sum(1 for v in u_share if v is None),
                              **({"shortfall_steps": u_short} if uncoupled == "foreign" else {})})
    if hold is not None and hold_out is not None:
        hold_out.update({"reads": [[k, round(v, 6)] for k, v in h_reads], "kstar": h_kstar, "hold_from": h_from,
                         "consolidated": sorted(h_cons), "match": h_match, "held_steps": len(h_held),
                         "held_share": len(h_held) / steps if steps else None, "n_meter": len(m_ids)})
    if frame_bind is not None and frame_bind_out is not None:
        frame_bind_out.update(_frame_bind_record(c, frame_bind, frame_bind_weight, steps, fb_ids, fb_on, fb_end, fb_pre,
                                                 fb_hinge, fb_active, fb_masked, fb_grad))
    return losses


def _frame_bind_record(c, mode, weight, steps, ids, on, end, pre, hinge, active, masked, grad) -> dict:
    """HFC night record (read-only, no RNG)."""
    import statistics
    elig = [k for k, o in enumerate(on) if o is not None]
    toks = [c.pipe.decode([ids[k][on[k]]]) for k in elig]
    hist = {}
    for t in toks:
        hist[t] = hist.get(t, 0) + 1
    n_frame = sum(t in FRAME_TOKENS for t in toks)
    late = range(FRAME_BIND_LATE, steps)
    hv = [h for h in hinge if h is not None]
    hl = [hinge[k] for k in late if k < len(hinge) and hinge[k] is not None]
    pos = lambda ks: sum(1 for k in ks if k < len(hinge) and hinge[k] is not None and hinge[k] > 0)
    act = lambda ks: sum(1 for k in ks if k < len(active) and active[k] is not None and active[k] > 0)
    cos = [g["cos"] for g in grad if g.get("cos") is not None]
    rec = {"mode": mode, "weight": weight, "steps": steps, "n_episodes": len(on), "n_eligible": len(elig),
           "masked_steps": len(masked), "masked_share": round(len(masked) / steps, 5) if steps else None,
           "onset_hist": dict(sorted(hist.items(), key=lambda x: -x[1])), "onsets_on_frame_tokens": n_frame,
           "onsets_on_frame_share": round(n_frame / len(elig), 5) if elig else None,
           "eligible": [{"index": k, "onset": on[k], "end": end[k], "onset_token": t,
                         "tail": c.pipe.decode(ids[k][on[k]:end[k]]),
                         "prefix": None if pre[k] is None else c.pipe.decode(pre[k])} for k, t in zip(elig, toks)]}
    if mode != "mask":
        n_late = len(late)
        rec.update({
            "hinge": hinge, "hinge_steps": len(hv), "active_share_per_step": active,
            # the prereg's ENGAGEMENT read: steps (all night steps, after step 64) whose hinge is > 0
            "share_pos_all": round(pos(range(steps)) / steps, 5) if steps else None,
            "share_pos_ge64": round(pos(late) / n_late, 5) if n_late else None,
            "share_pos_ge64_of_hinge_steps": round(pos(late) / len(hl), 5) if hl else None,
            # A1-style stricter read (a tail token active when its excess > UNCOUPLED_ACTIVE_NATS): reported, no bar
            "share_active_ge64": round(act(late) / n_late, 5) if n_late else None,
            "median_hinge": statistics.median(hv) if hv else None,
            "median_hinge_ge64": statistics.median(hl) if hl else None,
            "grad": grad, "median_cos": statistics.median(cos) if cos else None})
    return rec
