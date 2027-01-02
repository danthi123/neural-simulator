"""Sleep: replay hippocampal episodes into the cortex's slow synapses (complementary learning systems).

Interleaved replay (record brief: research/findings/2026-08-26-cls-interleaved-consolidation-6seed-GO-...): every
replayed batch mixes stored episodes with ordinary experience, and a KL term holds ordinary behaviour to the
pretrained cortex, so learning new facts does not overwrite what the cortex already does. Episodes replay in
proportion to their strength (use, salience), so often-used memories consolidate most.
"""
from __future__ import annotations

import copy
import random
import statistics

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
# SIRH, the self-interview reply hold (brain/research/2026-12-08-blurting-lever-prereg.md sections 2 and 6, Amendment S1;
# declared scaffolds in SCAFFOLDS.md). "sham_onpol" is the 0b-only second sham (fresh skeptic 12-08, required change 7).
REPLY_HOLD_MODES = ("sirh", "sham", "unsel", "sham_onpol")
REPLY_HOLD_OFFSET = 122949823   # prime; collides with no other sleep offset (test_reply_hold)
REPLY_HOLD_N = 128              # Amendment S1 (12-08): dreams per night 64 -> 128
REPLY_HOLD_DREAM_TOKENS = 96    # Amendment S1: the dream length and its cut cap 64 -> 96
REPLY_HOLD_TOKENS = 48          # the on-policy reply cap (and the greedy prefix-reply cap)
REPLY_HOLD_REFRESH = 32         # D(q) is re-read at steps 0, 32, 64, ...
REPLY_HOLD_SAMPLER = {"temperature": 1.0, "top_p": 0.3, "presence": 0.4, "frequency": 0.4}   # Cortex.speak's defaults
REPLY_HOLD_KINDS = ("none", "told", "dream")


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


_EOT = 0   # brain.cortex.END_OF_TEXT (test_reply_hold checks they are equal; not imported, so sleep.py stays rwkv-free)


def _sample_reply(pipe, fwd, logits, state, max_tokens=REPLY_HOLD_TOKENS, temperature=1.0, top_p=0.3, presence=0.4,
                  frequency=0.4):
    """SIRH: a copy of Cortex.speak's loop (block and carry off, the brain's defaults) that also returns the token ids:
    (ids, text, state). fwd(tokens, state) -> (last logits, new state). test_reply_hold checks it against Cortex.speak
    token for token. Draws only through pipe.sample_logits (np on the CPU, torch on CUDA); the caller forks and seeds."""
    stops = getattr(pipe, "turn_stops", ("\nUser:",))   # as Cortex.speak: Brain(turn_labels) adds its user tag
    st = copy.deepcopy(state)
    out = []
    counts = {}
    logits = logits.clone()
    for _ in range(max_tokens):
        for t, c in counts.items():
            logits[t] -= presence + c * frequency
        tok = int(torch.argmax(logits)) if temperature <= 0 else \
            pipe.sample_logits(logits, temperature=temperature, top_p=top_p)
        if tok == _EOT:
            break
        out.append(tok)
        counts[tok] = counts.get(tok, 0) + 1
        text = pipe.decode(out)
        if "\n\n" in text or any(x in text for x in stops):
            break
        logits, st = fwd([tok], st)
    text = pipe.decode(out).split("\n\n")[0]
    for x in stops:
        text = text.split(x)[0]
    return out, text.strip(), st


def _plastic_fwd(plastic, enabled):
    """fwd(tokens, state) -> (last logits, state) through the plastic cortex with the adapters on/off, no grad;
    plastic.enabled is put back even on an exception."""
    def fwd(tokens, state):
        was = plastic.enabled
        try:
            plastic.enabled = enabled
            with torch.no_grad():
                lg, st = plastic(list(tokens), state)
        finally:
            plastic.enabled = was
        return lg[-1], st
    return fwd


def _reply_ctx(plastic, base_state, prefix_ids, delta, gain, prompt_ids):
    """SIRH s_ctx: the prefix read from the base state, the recalled episode's delta added at `gain` (Cortex.add_delta,
    as Hippocampus.reinstate), then the prompt minus its last token read. All by the SLEPT plastic, no grad, detached."""
    fwd = _plastic_fwd(plastic, True)
    st = [s.detach() for s in base_state]
    if prefix_ids:
        st = fwd(prefix_ids, st)[1]
    if delta is not None:
        st = [x.clone() for x in st]
        for k, d in enumerate(delta):
            if d is not None:
                st[k] = st[k] + gain * d.to(st[k].device, st[k].dtype)
    if len(prompt_ids) > 1:
        st = fwd(prompt_ids[:-1], st)[1]
    return [s.detach() for s in st]


def _kl_rows(lp, lq):
    """KL(p || q) per row over the full vocabulary (log-probabilities in, float32)."""
    return (lp.exp() * (lp - lq)).sum(-1)


def _pressure(plastic, base_state, items, gain):
    """SIRH D(q) per item: KL(slept || frozen) at the reply onset after "User: q\\n\\n" + asst (no prefix, the recalled
    episode reinstated), both readouts from the slept-built state. No grad, no RNG."""
    out = []
    for it in items:
        s_ctx = _reply_ctx(plastic, base_state, (), it["delta"], gain, it["ids"])
        last = [it["ids"][-1]]
        ls = F.log_softmax(_plastic_fwd(plastic, True)(last, s_ctx)[0].float(), -1)
        lf = F.log_softmax(_plastic_fwd(plastic, False)(last, s_ctx)[0].float(), -1)
        out.append(max(float(_kl_rows(ls, lf)), 0.0))
    return out


def _pick(u, weights):
    """One index from ONE uniform u: inverse CDF over the weights, uniform when every weight is 0 (so every mode draws
    the same number of uniforms per step)."""
    n, tot = len(weights), float(sum(weights))
    if tot <= 0:
        return min(int(u * n), n - 1)
    acc = 0.0
    for k, w in enumerate(weights):
        acc += w
        if u * tot < acc:
            return k
    return n - 1


def _reply_hold_term(plastic, s_ctx, last_tok, r_ids, mode):
    """SIRH hold over the rows predicting r_ids, read from s_ctx: one grad pass of the plastic over [last asst token] +
    r_ids[:-1] and the same pass adapters off under no_grad. "sirh"/"unsel": mean over rows of the exact full-vocabulary
    reverse KL(slept || frozen); "sham"/"sham_onpol": mean over rows of the forward KL(frozen || slept)."""
    full = [last_tok] + list(r_ids[:-1])
    was = plastic.enabled
    try:
        plastic.enabled = False
        with torch.no_grad():
            lf = F.log_softmax(plastic(full, s_ctx)[0].float(), -1)
        plastic.enabled = True
        ls = F.log_softmax(plastic(full, s_ctx)[0].float(), -1)
    finally:
        plastic.enabled = was
    assert ls.shape[0] == len(r_ids)
    if mode in ("sirh", "unsel"):
        return _kl_rows(ls, lf).mean()
    return _kl_rows(lf, ls).mean()


def _reply_hold_step(plastic, base_state, c, rh, D, hrng, step, rec):
    """One SIRH hold item for this step (prereg section 2, steps 5-7): (hold term or None). Draws exactly three uniforms
    from hrng in every mode; the reply sample forks np and torch (CUDA too) seeded rh["seed"] + step. Appends the step's
    record to rec."""
    import numpy as np
    items, told, dream = rh["_items"], rh["_told"], rh["_dream"]
    u_q, u_k, u_p = hrng.random(), hrng.random(), hrng.random()
    med = statistics.median(D)
    i = _pick(u_q, [d + med for d in D])
    dream_ok = [k for k, (j, _) in enumerate(dream) if j != i]   # "another dream in U"
    kinds = ["none"] + (["told"] if told else []) + (["dream"] if dream_ok else [])
    kind = kinds[min(int(u_k * len(kinds)), len(kinds) - 1)]
    pk, pre = None, ()
    if kind == "told":
        pk = min(int(u_p * len(told)), len(told) - 1)
        pre = told[pk]
    elif kind == "dream":
        pk = dream_ok[min(int(u_p * len(dream_ok)), len(dream_ok) - 1)]
        pre = dream[pk][1]
    it = items[i]
    s_ctx = _reply_ctx(plastic, base_state, pre, it["delta"], rh["gain"], it["ids"])
    fwd = _plastic_fwd(plastic, rh["mode"] != "sham")   # the sample source: slept, or the frozen speaker for "sham"
    seed = rh["seed"] + step
    nps = np.random.get_state()
    devs = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devs):
            torch.manual_seed(seed)
            np.random.seed(seed % (2 ** 32))
            lg0, st0 = fwd([it["ids"][-1]], s_ctx)
            r_ids, r_text, _ = _sample_reply(c.pipe, fwd, lg0, st0, REPLY_HOLD_TOKENS, **REPLY_HOLD_SAMPLER)
    finally:
        np.random.set_state(nps)
    hold = _reply_hold_term(plastic, s_ctx, it["ids"][-1], r_ids, rh["mode"]) if r_ids else None
    rec.append({"step": step, "q": i, "kind": kind, "prefix": pk, "reply": r_text, "n_tokens": len(r_ids),
                "hold": None if hold is None else float(hold.detach())})
    return hold


def _reply_hold_prepare(c, rh):
    """Token ids for the night's items and prefixes (fixed per night). Validates the dict."""
    if rh.get("mode") not in REPLY_HOLD_MODES:
        raise ValueError(f"reply_hold mode must be one of {REPLY_HOLD_MODES}, not {rh.get('mode')!r}")
    rh = dict(rh)
    rh["_items"] = [{"ids": _ids(c, f"User: {q}\n\n{rh['asst']}"), "delta": d} for q, d in rh["items"]]
    rh["_told"] = [_ids(c, t) for t in rh.get("told", ())]
    rh["_dream"] = [(j, _ids(c, t)) for j, t in rh.get("dream", ())]
    return rh


def _frame_donor_override(plastic, base_state, ids, d_ids, grad: bool) -> dict:
    """ACS-2 FRAME: the per-layer gate input of the donor telling d_ids (one forward from base_state under no_grad, so
    nothing reaches the cortex or the adapters), mapped by relative position onto the T_i positions of ids
    (idx_t = min(T_d - 1, floor(t T_d / T_i))). grad=True (the replay positive): u = S_t @ q keeps its graph to q only
    (plastic.gate_u_grad; S_t detached), so q trains through the replay positive exactly as in GATE. No RNG."""
    plastic.gate_u_keep, plastic.gate_u_grad = True, bool(grad)
    try:
        with torch.no_grad():
            plastic(d_ids, base_state)
        d_u = plastic.last_gate_u
    finally:
        plastic.gate_u_keep, plastic.gate_u_grad, plastic.last_gate_u = False, False, None
    Ti, Td = len(ids), len(d_ids)
    idx = torch.tensor([min(Td - 1, (t * Td) // Ti) for t in range(Ti)], dtype=torch.long)
    return {k: u[idx.to(u.device)] for k, u in d_u.items()}


def _gate_positions_mean(plastic, base_state, ids, first=0, donor_ids=None) -> list:
    """ACS-2 engagement read: the per-position gate value (mean over layers and the 2 x rank units) of one no-grad
    forward of `ids` from `base_state` with the adapters on, for positions >= first. donor_ids (FRAME's replay texts):
    the gate input comes from that donor telling, as at training (_frame_donor_override); the override counter is
    restored (a read is not a replay forward). No RNG."""
    was_tap, was_en, was_cnt = plastic.gate_tap, plastic.enabled, plastic.gate_override_count
    plastic.enabled = True
    try:
        if donor_ids is not None:
            plastic.gate_override = _frame_donor_override(plastic, base_state, ids, donor_ids, grad=False)
        plastic.gate_tap = []
        with torch.no_grad():
            plastic(ids, base_state)
        tap = plastic.gate_tap
    finally:
        plastic.gate_tap, plastic.enabled, plastic.gate_override = was_tap, was_en, None
        plastic.gate_override_count = was_cnt
    if not tap:
        return []
    g = torch.stack([torch.cat([gk, gv], -1).float().mean(-1) for _, gk, gv in tap]).mean(0)   # (T,)
    return g[first:].cpu().tolist()


def _gate_engagement_read(plastic, base_state, rep_ids, neg, gen_ids, rep_donor_ids=None) -> dict:
    """ACS-2 engagement read at one step (no grad, no RNG): gate mean and std over the positions of the night's replay
    texts, of the negatives' heard-text (continuation) positions and of `generic`; std over all of them pooled.
    rep_donor_ids (FRAME only; one donor ids list or None per replay text): "replay" is read with the donor gate input
    the replay positive trains on (the training discrimination D), and "replay_own_input" (report only, not pooled into
    all_std) with the text's own input."""
    don = rep_donor_ids if rep_donor_ids is not None else [None] * len(rep_ids)
    sets = {"replay": [v for ids, d in zip(rep_ids, don) for v in _gate_positions_mean(plastic, base_state, ids,
                                                                                        donor_ids=d)],
            "negatives": [v for ids, k in neg for v in _gate_positions_mean(plastic, base_state, ids, k)],
            "ordinary": [v for ids in gen_ids for v in _gate_positions_mean(plastic, base_state, ids)]}
    out = {}
    for name, v in sets.items():
        out[name] = {"n": len(v), "mean": statistics.fmean(v) if v else None,
                     "std": statistics.pstdev(v) if len(v) > 1 else None}
    allv = [x for v in sets.values() for x in v]
    out["all_std"] = statistics.pstdev(allv) if len(allv) > 1 else None
    if rep_donor_ids is not None:
        v = [v for ids in rep_ids for v in _gate_positions_mean(plastic, base_state, ids)]
        out["replay_own_input"] = {"n": len(v), "mean": statistics.fmean(v) if v else None,
                                   "std": statistics.pstdev(v) if len(v) > 1 else None}
    return out


def _grad_norm(params) -> float | None:
    gs = [p.grad.detach().float().reshape(-1) for p in params if p.grad is not None]
    return float(torch.cat(gs).norm()) if gs else None


def sleep(plastic, base_state, episodes, generic, *, steps=200, lr=5e-4, kl_weight=1.0, seed=0, log=None, guard=(),
          guard_weight=None, trace=None, uncoupled=None, uncoupled_weight=1.0, uncoupled_out=None, uncoupled_foreign=None,
          hold=None, hold_out=None, frame_bind=None, frame_bind_weight=1.0, frame_bind_out=None, reply_hold=None,
          reply_hold_out=None, gain_lr=None, slept_gate=None, gate_lr=None, slept_gate_out=None, extra_loss=None, write_stream=None, write_stream_out=None):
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
    If out already holds a "draws" list, every step's replay draw pair (episode index, keep index) is appended to it
    (the SSR-2x2 observed draw record; nothing drawn or updated).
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
    reply_hold (default None = off, the loop byte-identical: brain/research/2026-12-08-blurting-lever-prereg.md, SIRH): a
    dict built by Brain._reply_hold_items: mode ("sirh" | "sham" | "unsel" | "sham_onpol"), seed s, gain, asst, items
    [(q, delta or None)] (U), told [prefix texts], dream [(index into items, prefix text)]. Every REPLY_HOLD_REFRESH steps
    D(q) is re-read (_pressure). Each step, after the guard term: q drawn by D(q) + median(D) (uniform when every D is 0),
    a prefix kind and prefix, s_ctx read by the slept plastic, a reply sampled on-policy (Cortex.speak's loop copied;
    adapters off for "sham"), and kl_weight * the hold (_reply_hold_term) added to the loss. Its own RNG: Random(s) for
    the draws, np and torch forked and seeded s + step for the sample, so the replay, keep and guard draws are unchanged.
    reply_hold_out (a dict) receives the D reads and every step's record. Not combinable with uncoupled, frame_bind or hold.
    gain_lr (Brain(synapse_blocks="night"), brain/SCAFFOLDS.md "gain refill"): with no trainable block gain (always when
    the switch is off) the optimizer is the single-group Adam, unchanged. With trainable gains (a released FrozenBlock)
    Adam has two groups, the adapters at lr and the gains at gain_lr (required then), and every gain is clamped to [0, 1]
    under no_grad after every step. No RNG is drawn.
    slept_gate (default None = off, the loop byte-identical: ACS-2, brain/research/2026-12-16-acs2-step0-prereg.md): a dict
    {"mode", "donors"} built by Brain. With gate parameters present (plastic.slept_gate attached) Adam has two groups,
    the adapters at lr and the gate at gate_lr (required then). "wkv_frame": before the replay forward of episode i with
    donors[i] not None, a no-grad donor forward (gate_u_keep) of episode donors[i]; its per-layer gate input is mapped
    by relative position (idx_t = min(T_d - 1, floor(t T_d / T_i))) into plastic.gate_override for the replay forward
    only, then cleared (u = S_t @ q keeps its graph to q, S_t detached: q trains through the replay positive as in GATE;
    _frame_donor_override). Every guard item must then be a (prefix, heard text) pair, held on the positions that
    predict the heard text's own tokens only (the last logit, which predicts what follows, is not held). Engagement
    reads at steps {0, steps // 2, steps - 1} (no grad, no RNG; _gate_engagement_read) on the replay texts (FRAME: with
    the donor input, as trained; the own-input read is reported), the guard items' continuation positions (the lived
    negatives) and `generic`; the gate gradient
    norms (W, q) at step 0 and the last step, read after backward and before the optimiser step. slept_gate_out
    receives the per-step guard KL, the guard-pair count, the reads, the grad norms and FRAME's override counts. Not
    combinable with reply_hold, uncoupled, frame_bind, hold or trainable block gains.
    extra_loss (default None = off, the loop byte-identical): a HARNESS DIAGNOSTIC hook, never set by Brain itself
    (brain/experiments/update_oracle_night.py, ORACLE arms with host-chosen targets: never a mechanism or a default).
    A callable (plastic, base_state, step) -> a scalar tensor or None, added to the step's loss after every other term
    and before the update. It must draw no RNG (the replay, keep and guard draws are then unchanged).
    Returns the per-step losses."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    c = plastic.cortex
    blocks = getattr(plastic, "blocks", None)
    gains = [g for b in blocks for g in b.gains() if g.requires_grad] if blocks is not None and len(blocks) else []
    sg = getattr(plastic, "slept_gate", None)
    gate_ps = [p for p in sg.parameters() if p.requires_grad] if sg is not None else []
    if slept_gate is not None:
        from brain.plastic_cortex import SLEPT_GATE_MODES
        sg_mode = slept_gate.get("mode")
        if sg_mode not in SLEPT_GATE_MODES:
            raise ValueError(f"slept_gate mode must be one of {SLEPT_GATE_MODES}, not {sg_mode!r}")
        on = {"reply_hold": reply_hold is not None, "uncoupled": uncoupled is not None,
              "frame_bind": frame_bind is not None, "hold": hold is not None, "trainable block gains": bool(gains)}
        if any(on.values()):
            raise ValueError(f"slept_gate is a separate condition: not with {[k for k, v in on.items() if v]}")
        if (sg_mode == "ungated") != (sg is None):
            raise ValueError("slept_gate: mode 'ungated' runs with no gate module, every other mode with one")
        sg_donors = slept_gate.get("donors")
        if sg_mode == "wkv_frame":
            if sg_donors is None or len(sg_donors) != len(episodes):
                raise ValueError("slept_gate 'wkv_frame' needs one donor (or None) per episode")
            if any(d is not None and (d == k or not 0 <= d < len(episodes)) for k, d in enumerate(sg_donors)):
                raise ValueError("slept_gate 'wkv_frame': donors must be other episodes (no fixed point)")
            if plastic.gate_feature != "wkv":
                raise ValueError("slept_gate 'wkv_frame' needs the 'wkv' gate feature")
        elif sg_donors is not None:
            raise ValueError("slept_gate donors are given with mode 'wkv_frame' only")
        if any(isinstance(g, str) or len(g) != 2 for g in guard):
            raise ValueError("slept_gate: every guard item must be a lived negative pair (prefix, heard text)")
    elif gate_ps:
        raise ValueError("a slept gate is attached: sleep needs slept_gate (Brain passes it)")
    if gate_ps:   # ACS-2: adapters at lr, the gate at gate_lr
        if gate_lr is None:
            raise ValueError("slept gate parameters need gate_lr (Brain passes GATE_LR)")
        gid = {id(g) for g in gate_ps}
        opt = torch.optim.Adam([{"params": [p for p in plastic.parameters() if p.requires_grad and id(p) not in gid],
                                 "lr": lr}, {"params": gate_ps, "lr": gate_lr}], lr=lr)
    elif not gains:
        opt = torch.optim.Adam([p for p in plastic.parameters() if p.requires_grad], lr=lr)
    else:   # synapse blocks with a released block: adapters at lr, gains at gain_lr, clamp after every step
        if gain_lr is None:
            raise ValueError("trainable block gains need gain_lr (Brain passes GAIN_LR)")
        gid = {id(g) for g in gains}
        opt = torch.optim.Adam([{"params": [p for p in plastic.parameters() if p.requires_grad and id(p) not in gid],
                                 "lr": lr}, {"params": gains, "lr": gain_lr}], lr=lr)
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
                if slept_gate is not None:   # ACS-2: only the positions that predict the heard text's own tokens
                    g_ref.append(F.log_softmax(plastic(ids, base_state)[0], -1)[k:-1])
                else:
                    g_ref.append(F.log_softmax(plastic(ids, base_state)[0], -1)[k:])
            else:   # (prefix, reply, context): the teacher reads the context first
                pi, ri, ci = _ids(c, g[0]), _ids(c, g[1]), _ids(c, g[2])
                ids, k = pi + ri, max(len(pi) - 1, 0)
                g_ref.append(F.log_softmax(plastic(ci + ids, base_state)[0], -1)[len(ci) + k:])
            g_ids.append(ids)
            g_from.append(k)
    plastic.enabled = True
    gw = kl_weight if guard_weight is None else guard_weight
    if slept_gate is not None:   # ACS-2 records (no RNG)
        sg_near, sg_reads, sg_grad = [], [], {}
        sg_override_before, sg_nonperm = plastic.gate_override_count if sg is not None else 0, 0
        sg_read_at = sorted({0, steps // 2, steps - 1}) if steps > 0 else []
        sg_rep_ids = [_ids(c, t) for t in dict.fromkeys(e[0] for e in episodes)]
        sg_neg = []
        for g in guard:
            if isinstance(g, str):
                sg_neg.append((_ids(c, g), 0))
            else:
                sg_neg.append((_ids(c, g[0] + g[1]), len(_ids(c, g[0]))))
        sg_w = [p for n, p in sg.named_parameters() if n.startswith("W.")] if sg is not None else []
        sg_q = [p for n, p in sg.named_parameters() if n.startswith("q.")] if sg is not None else []
        sg_ep_ids = [_ids(c, e[0]) for e in episodes] if slept_gate["mode"] == "wkv_frame" else None
        sg_rep_donor = None
        if sg_ep_ids is not None:   # FRAME: each replay text's donor (its first episode index), as at training
            first = {}
            for k, e in enumerate(episodes):
                first.setdefault(e[0], k)
            sg_rep_donor = [None if slept_gate["donors"][first[t]] is None else sg_ep_ids[slept_gate["donors"][first[t]]]
                            for t in dict.fromkeys(e[0] for e in episodes)]
    if trace is not None:
        t_at, t_fn, t_out = set(trace[0]), trace[1], trace[2]
        t_out.setdefault("points", [])
        t_out.setdefault("upd", [])
        t_params = [p for p in plastic.parameters() if p.requires_grad]
        t_draws = t_out.get("draws") if isinstance(t_out.get("draws"), list) else None   # opt-in: a "draws" list in out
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
    if reply_hold is not None:
        if uncoupled is not None or frame_bind is not None or hold is not None:
            raise ValueError("reply_hold is a separate condition: not with uncoupled, frame_bind or hold")
        rh = _reply_hold_prepare(c, reply_hold)
        hrng = random.Random(rh["seed"])   # own RNG: replay, keep and guard draws are unchanged
        rh_D, rh_reads, rh_steps = [], [], []
    ws_rng, ws_rec = None, None
    if write_stream is not None:   # HSW: the replay forward's slept terms act on the heard prefix only (own RNG fork)
        on = {"reply_hold": reply_hold is not None, "uncoupled": uncoupled is not None,
              "frame_bind": frame_bind is not None, "hold": hold is not None, "slept_gate": slept_gate is not None,
              "trainable block gains": bool(gains)}
        if any(on.values()):
            raise ValueError(f"write_stream is a separate condition: not with {[k for k, v in on.items() if v]}")
        ws_rng = random.Random(write_stream["seed"])   # the replay / keep / guard draws are unchanged
        ws_rec = {"steps": 0, "masked": 0, "skipped_short": 0, "u_frac": [], "frozen_frac": [], "grad": {}}
        ws_at = {0, steps // 2, steps - 1}
        ws_params = [p for p in plastic.parameters() if p.requires_grad]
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
        if slept_gate is not None and sg is not None and step in sg_read_at:   # ACS-2 engagement read (no RNG)
            sg_reads.append({"step": step, **_gate_engagement_read(plastic, base_state, sg_rep_ids, sg_neg, gen_ids,
                                                                   sg_rep_donor)})
            plastic.enabled = True
        i_ep = rng.choices(range(len(episodes)), weights=weights)[0]   # same draw as choices(episodes, ...)
        text = episodes[i_ep][0]
        ids = _ids(c, text)
        if slept_gate is not None and slept_gate["mode"] == "wkv_frame" and slept_gate["donors"][i_ep] is not None:
            # FRAME: the gate input of this replay forward comes from the donor telling (no-grad read, same base)
            sg_nonperm += 1
            d_ids = sg_ep_ids[slept_gate["donors"][i_ep]]
            plastic.gate_override = _frame_donor_override(plastic, base_state, ids, d_ids, grad=True)
            try:
                logits, _ = plastic(ids, base_state)
            finally:
                plastic.gate_override = None
        elif write_stream is not None:
            n_ = len(ids)
            if n_ >= 3:   # heard prefix ids[:u] (slept terms at heard_gain), frozen suffix ids[u:] (slept terms 0)
                u_ = ws_rng.randint(1, n_ - 2)
                m_ = torch.zeros(n_, 1, device=plastic.z["emb.weight"].device, dtype=plastic.A_k[str(plastic.layers[0])].dtype)
                m_[:u_] = write_stream["heard_gain"]
                plastic.expr_gain = m_
                try:
                    logits, _ = plastic(ids, base_state)
                finally:
                    plastic.expr_gain = None
            else:
                u_ = None
                logits, _ = plastic(ids, base_state)
        else:
            logits, _ = plastic(ids, base_state)
        if write_stream is not None:
            ws_rec["steps"] += 1
        if write_stream is not None and u_ is not None:   # loss only on the frozen stream's positions (predicting ids[u+1:])
            replay = F.cross_entropy(logits[u_:-1], torch.tensor(ids[u_ + 1:], device=logits.device))
            ws_rec["masked"] += 1
            ws_rec["u_frac"].append(u_ / len(ids))
            ws_rec["frozen_frac"].append((len(ids) - 1 - u_) / len(ids))
        elif write_stream is not None:   # too short to split: no replay term (never trains the producing stream)
            replay = logits.sum() * 0.0
            ws_rec["skipped_short"] += 1
        elif hold is not None and i_ep in h_cons:   # MSH: a consolidated episode is held to its k* snapshot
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
        if trace is not None and t_draws is not None:   # the actual draw pair (a measurement: no RNG, no update)
            t_draws.append((i_ep, j))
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
            if slept_gate is None:
                near = F.kl_div(F.log_softmax(n_logits[g_from[m]:], -1), g_ref[m], log_target=True,
                                reduction="batchmean")
            else:   # ACS-2: the last logit predicts what follows the heard text (not held)
                near = F.kl_div(F.log_softmax(n_logits[g_from[m]:-1], -1), g_ref[m], log_target=True,
                                reduction="batchmean")
            loss = loss + gw * near
            if slept_gate is not None:
                sg_near.append(float(near.detach()))
        elif slept_gate is not None:
            sg_near.append(None)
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
        if reply_hold is not None and rh["_items"]:
            if step % REPLY_HOLD_REFRESH == 0:
                rh_D = _pressure(plastic, base_state, rh["_items"], rh["gain"])
                rh_reads.append({"step": step, "D": [round(d, 6) for d in rh_D],
                                 "median": round(statistics.median(rh_D), 6), "mean": round(statistics.fmean(rh_D), 6),
                                 "max": round(max(rh_D), 6)})
            rhold = _reply_hold_step(plastic, base_state, c, rh, rh_D, hrng, step, rh_steps)
            if rhold is not None:
                loss = loss + kl_weight * rhold
        if extra_loss is not None:   # harness diagnostic only (ORACLE arms); None = the step unchanged
            xl = extra_loss(plastic, base_state, step)
            plastic.enabled = True
            if xl is not None:
                loss = loss + xl
        opt.zero_grad()
        loss.backward()
        if write_stream is not None and step in ws_at:   # engagement: grad norm reaching the adapters at this step
            ws_rec["grad"][str(step)] = _grad_norm(ws_params)
        if slept_gate is not None and sg is not None and step in (0, steps - 1):   # ACS-2: gate grad norms (read only)
            sg_grad[step] = {"W": _grad_norm(sg_w), "q": _grad_norm(sg_q) if sg_q else None}
        if trace is not None:
            t_before = [q.detach().clone() for q in t_params]
        opt.step()
        if gains:
            with torch.no_grad():
                for g in gains:
                    g.clamp_(0.0, 1.0)
        if trace is not None:
            with torch.no_grad():
                t_out["upd"].append(float(sum(((q - b0).float() ** 2).sum() for q, b0 in zip(t_params, t_before)) ** 0.5))
        # SPEED-EXACT X4: keep the two scalars on the device (no host sync per step); float() once at the end (same values)
        losses.append(tuple(q.detach() if torch.is_tensor(q) else q for q in (replay, keep)))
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
    if slept_gate is not None and slept_gate_out is not None:
        slept_gate_out.update({
            "mode": slept_gate["mode"], "steps": steps, "guard_pairs": len(g_ids), "guard_kl": sg_near,
            "reads": sg_reads, "grad_norm": {str(k): v for k, v in sorted(sg_grad.items())},
            "gate_lr": gate_lr if gate_ps else None, "n_gate_params": sum(p.numel() for p in gate_ps)})
        if sg is not None:
            slept_gate_out["W_norm"] = float(torch.cat([p.detach().float().reshape(-1) for p in sg_w]).norm())
            if sg_q:
                slept_gate_out["q_norm"] = float(torch.cat([p.detach().float().reshape(-1) for p in sg_q]).norm())
        if slept_gate["mode"] == "wkv_frame":
            slept_gate_out.update({"override_forwards": plastic.gate_override_count - sg_override_before,
                                   "nonpermanent_replay_forwards": sg_nonperm, "donors": list(slept_gate["donors"])})
    if reply_hold is not None and reply_hold_out is not None:
        hv = [r["hold"] for r in rh_steps]
        late = hv[steps // 2:]
        reply_hold_out.update({
            "mode": rh["mode"], "seed": rh["seed"], "kl_weight": kl_weight, "n_items": len(rh["_items"]),
            "n_told": len(rh["_told"]), "n_dream_prefixes": len(rh["_dream"]), "D_reads": rh_reads, "steps": rh_steps,
            "n_empty_replies": sum(v is None for v in hv),
            # fresh skeptic 12-08 change 2: "the hold ran" = a non-zero hold term in the last half of the night
            "hold_nonzero_last_half": sum(1 for v in late if v is not None and v > 0),
            "hold_mean_last_half": (statistics.fmean([v for v in late if v is not None])
                                    if any(v is not None for v in late) else None)})
    if write_stream is not None and write_stream_out is not None:
        n_ = max(len(ws_rec["u_frac"]), 1)
        write_stream_out.update({"split": write_stream["split"], "heard_gain": write_stream["heard_gain"],
                                 "steps": ws_rec["steps"], "masked_steps": ws_rec["masked"],
                                 "skipped_short": ws_rec["skipped_short"],
                                 "u_frac_mean": sum(ws_rec["u_frac"]) / n_, "frozen_frac_mean": sum(ws_rec["frozen_frac"]) / n_,
                                 "grad_norm": ws_rec["grad"]})
    return [(float(a), float(b)) for a, b in losses]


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
