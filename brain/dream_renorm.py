"""DCR: dream-contrast synaptic renormalisation (Brain(sleep_dream_renorm=kappa), default OFF = None).
Record: _scratch_mn/JUDGE.md (eng-1), brain/research/2026-12-24-dcr-step0.md.

Once per night, after replay, in the slot of M-scale-E's end cut but with NO norm budget:
 (1) DREAM. The plastic cortex, adapters ON, free-runs its own Assistant turn (the brain's speaking frame, its own
     sampler) after D stored lived lines "User: <line>" (hippocampus lines, own RNG fork, seed sleep_seed + sleeps +
     DCR_OFFSET). No gradient in the sampling.
 (2) DECOMPOSE. Per layer s and factor f in {k, v}: dW = A B, thin SVD (QR of A and B^T, then an r x r SVD): r rank-1
     components sigma_i u_i v_i^T.
 (3) TWO-SIDED TAG, two backward passes, no optimiser step. G_drift = grad of mean KL(on || frozen) over the dream reply
     positions; G_rec = grad of mean NLL over the ENGRAM tokens (logp_on - logp_frozen > TAU nats) of every stored
     episode (permanent ones included), read at night end. First-order removal effects:
        d_i = sigma_i u_i^T G_drift v_i      r_i = - sigma_i u_i^T G_rec v_i
     u^T G v is read from the factor gradients: with u = A a and v = B^T b, u^T G v = a^T (A^T dL/dA) b.
 (4) SELECTIVE HOMEOSTASIS: sigma_i <- sigma_i / (1 + kappa max(d_i,0) / (max(r_i,0) + eps)), eps = median positive r.
 (5) REWRITE A = Q_A U sqrt(S g), B = sqrt(S g) V^T Q_B^T (rank kept).
Reads only the brain's own KL and NLL. No host text rule, no template. The only host constants: D, DREAM_TOKENS, TAU, kappa.
"""
from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn.functional as F

DCR_OFFSET = 15485863          # the 1,000,000th prime; collides with no other sleep offset
DCR_D = 48                     # dreams per night
DCR_TOKENS = 48                # reply cap
DCR_TAU = 1.0                  # engram token: logp_on - logp_frozen > TAU nats
FACTORS = ("k", "v")


def components(plastic):
    """[(s, f, QA, QB, U, S, V, a, b)] for every layer s and factor f: the thin SVD of dW = A B and the maps a, b with
    u_i = A a_i, v_i = B^T b_i (so u^T G v = a^T (A^T dL/dA) b). Float32, no grad."""
    out = []
    with torch.no_grad():
        for s in sorted(plastic.A_k, key=int):
            for f in FACTORS:
                A = getattr(plastic, f"A_{f}")[s].float()
                B = getattr(plastic, f"B_{f}")[s].float()
                QA, RA = torch.linalg.qr(A)
                QB, RB = torch.linalg.qr(B.T)
                U, S, Vh = torch.linalg.svd(RA @ RB.T)
                Uf, Vf = QA @ U, QB @ Vh.T
                a = torch.linalg.pinv(A) @ Uf          # (r, r): column i = a_i
                b = torch.linalg.pinv(B.T) @ Vf        # (r, r)
                out.append((s, f, QA, QB, U, S, Vf, a, b))
    return out


def _grad_pair(plastic, comp):
    """The r-vector of u_i^T G v_i for one component set, from the stored .grad of A and B (None grad -> zeros)."""
    s, f, _QA, _QB, _U, S, _V, a, b = comp
    A = getattr(plastic, f"A_{f}")[s]
    gA = getattr(plastic, f"A_{f}")[s].grad
    if gA is None:
        return torch.zeros_like(S)
    with torch.no_grad():
        H = A.float().T @ gA.float()                  # = A^T G B^T
        return torch.einsum("ri,rq,qi->i", a, H, b)


def dream_items(brain, plastic, base, lines, night_seed, d=DCR_D, tokens=DCR_TOKENS):
    """Free-run the plastic cortex (adapters ON) after each "User: <line>" + the brain's speaking frame. -> list of
    (frame_ids, reply_ids) with a non-empty reply. np and torch RNG forked and seeded inside; globals untouched."""
    from brain.cortex import END_OF_TEXT
    from brain.sleep import _plastic_fwd, _sample_reply
    pipe = plastic.cortex.pipe
    rnd = random.Random(night_seed)
    picks = [lines[rnd.randrange(len(lines))] for _ in range(d)] if lines else []
    fwd = _plastic_fwd(plastic, True)
    items = []
    nps = np.random.get_state()
    devs = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devs):
            torch.manual_seed(night_seed)
            np.random.seed(night_seed % (2 ** 32))
            for line in picks:
                frame = pipe.encode(f"User: {line}\n\n{brain._asst}")
                lg, st = fwd(frame, [x.clone() for x in base])
                ids, _text, _ = _sample_reply(pipe, fwd, lg, st, max_tokens=tokens)
                if ids:
                    items.append((frame, ids))
    finally:
        np.random.set_state(nps)
    return items


def _on_off_logp(plastic, base, ids, first, grad, off=True):
    """(logits on, logits off under no_grad; None when off=False). The on logits carry grad when grad."""
    was = plastic.enabled
    lg0 = None
    try:
        if off:
            plastic.enabled = False
            with torch.no_grad():
                lg0, _ = plastic(ids, [x.clone() for x in base])
        plastic.enabled = True
        if grad:
            lg1, _ = plastic(ids, [x.clone() for x in base])
        else:
            with torch.no_grad():
                lg1, _ = plastic(ids, [x.clone() for x in base])
    finally:
        plastic.enabled = was
    return lg1, lg0


def dream_kl(plastic, base, dreams):
    """Mean over reply positions of KL(on || frozen) on fixed dreams, no grad (Step 0 read; the rule-2 stop)."""
    tot = n = 0
    with torch.no_grad():
        for frame, reply in dreams:
            lg1, lg0 = _on_off_logp(plastic, base, list(frame) + list(reply), len(frame), False)
            lo = len(frame) - 1
            lp1 = F.log_softmax(lg1[lo:lo + len(reply)].float(), -1)
            lp0 = F.log_softmax(lg0[lo:lo + len(reply)].float(), -1)
            tot += float((lp1.exp() * (lp1 - lp0)).sum())
            n += len(reply)
    return tot / max(n, 1)


def renormalise(plastic, base, dreams, episodes, kappa, tau=DCR_TAU, apply=True):
    """The whole mechanism on a PlasticCortex. dreams: [(frame_ids, reply_ids)]; episodes: [token-id lists] of the stored
    texts. -> record dict. With apply=False nothing is rewritten and the record carries the per-component d, r, sigma
    (Step 0 reads them and applies its own kappa through apply_factors)."""
    params = [p for p in plastic.parameters() if p.requires_grad]
    for p in params:
        p.grad = None
    comps = components(plastic)
    n_pos = sum(len(r) for _, r in dreams)
    kl_sum = 0.0
    # --- G_drift
    for frame, reply in dreams:
        ids = list(frame) + list(reply)
        lg1, lg0 = _on_off_logp(plastic, base, ids, len(frame), True)
        lo = len(frame) - 1
        lp1 = F.log_softmax(lg1[lo:lo + len(reply)].float(), -1)
        lp0 = F.log_softmax(lg0[lo:lo + len(reply)].float(), -1)
        kl = (lp1.exp() * (lp1 - lp0)).sum(-1)
        kl_sum += float(kl.detach().sum())
        (kl.sum() / max(n_pos, 1)).backward()
    drift = [_grad_pair(plastic, c) for c in comps] if n_pos else [torch.zeros_like(c[5]) for c in comps]
    for p in params:
        p.grad = None
    # --- G_rec: engram tokens
    masks = []
    n_tok = n_eng = 0
    eng_counts = []
    for ids in episodes:
        if len(ids) < 2:
            masks.append(None)
            eng_counts.append(0)
            continue
        lg1, lg0 = _on_off_logp(plastic, base, ids, 1, False)
        tgt = torch.tensor(ids[1:], device=lg1.device)[:, None]
        lp1 = F.log_softmax(lg1[:-1].float(), -1).gather(1, tgt)[:, 0]
        lp0 = F.log_softmax(lg0[:-1].float(), -1).gather(1, tgt)[:, 0]
        m = (lp1 - lp0) > tau
        n_tok += len(ids) - 1
        n_eng += int(m.sum())
        eng_counts.append(int(m.sum()))
        masks.append(m if bool(m.any()) else None)
    for ids, m in zip(episodes, masks):
        if m is None:
            continue
        lg1 = _on_off_logp(plastic, base, ids, 1, True, off=False)[0]
        tgt = torch.tensor(ids[1:], device=lg1.device)[:, None]
        lp1 = F.log_softmax(lg1[:-1].float(), -1).gather(1, tgt)[:, 0]
        (-(lp1[m]).sum() / max(n_eng, 1)).backward()
    rec_g = [_grad_pair(plastic, c) for c in comps] if n_eng else [torch.zeros_like(c[5]) for c in comps]
    for p in params:
        p.grad = None
    S = torch.stack([c[5] for c in comps])                 # (n_sets, r)
    dd = S * torch.stack(drift)                            # d_i = sigma u^T G_drift v
    rr = -S * torch.stack(rec_g)                           # r_i = -sigma u^T G_rec v
    pos = rr[rr > 0]
    eps = float(pos.median()) if pos.numel() else 1e-12
    eps = max(eps, 1e-12)
    ratio = kappa * dd.clamp_min(0) / (rr.clamp_min(0) + eps)
    g = 1.0 / (1.0 + ratio)                                # per-component sigma factor
    norm_before = plastic.adapter_norm()
    rec = {"kappa": kappa, "n_dreams": len(dreams), "n_dream_pos": n_pos,
           "dream_kl_mean": (kl_sum / n_pos) if n_pos else None,
           "n_episodes": len(episodes), "engram_counts": eng_counts, "n_tokens": n_tok, "n_engram_tokens": n_eng, "eps": eps,
           "n_components": int(S.numel()), "n_cut": int((g < 0.999).sum()),
           "sum_d": float(dd.sum()), "sum_r": float(rr.sum()), "sum_d_pos": float(dd.clamp_min(0).sum()),
           "sum_r_pos": float(rr.clamp_min(0).sum()), "g_mean": float(g.mean()), "g_min": float(g.min()),
           "norm_before": norm_before, "applied": bool(apply)}
    if apply:
        apply_factors(plastic, comps, g)
        rec["norm_after"] = plastic.adapter_norm()
    else:
        rec["_d"], rec["_r"], rec["_sigma"], rec["_comps"] = dd, rr, S, comps
    return rec


def apply_factors(plastic, comps, g):
    """sigma_i <- sigma_i * g[set, i]; A = Q_A U sqrt(S'), B = sqrt(S') V^T Q_B^T (rank kept)."""
    with torch.no_grad():
        for k, (s, f, QA, QB, U, S, V, _a, _b) in enumerate(comps):
            Sn = (S * g[k]).clamp_min(0).sqrt()
            A = (QA @ U) * Sn[None, :]
            B = Sn[:, None] * V.T
            pa, pb = getattr(plastic, f"A_{f}")[s], getattr(plastic, f"B_{f}")[s]
            pa.copy_(A.to(pa.dtype))
            pb.copy_(B.to(pb.dtype))
