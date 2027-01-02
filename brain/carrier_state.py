# Capability: Lifelong learning / uncued use (carrier line 2: a persistent trained recurrent state)
# Record: brain/research/2027-01-01-new-line-of-thinking.md line 2 (state tuning / Cartridges are the prior art; the
#   analytic state failed: TUB W2, reminding .057, forced reinstatement .115)
# Expected-fail: likely (about 0.3 to beat the analytic arm by the line's own review). A negative is a verdict on this
#   trained state at this size and data, not on state-borne memory.
"""Line 2. A delta over the matrix-memory slots (state[3l+1], every layer) added to the state at each turn start
(turn_start). A night rebuilds it from zero by gradients INTO THE DELTA ONLY (every weight frozen, adapters off):
KL(teacher || student) over the reply positions of the dreamed situations, plus the keep KL on the ORDINARY texts read
from the same state. Rebuild from zero means only the last night over the cumulative items decides the state, so the race
runs one rebuild over all of them."""
from __future__ import annotations

import random

import torch
import torch.nn.functional as F

from brain import carrier_data as CD
from brain import dream_nights as DN

CFG = {"lr": 1e-2, "kl_weight": 3.0}


def turn_start(state: list, delta: list | None) -> list:
    """`state` with the trained delta added to every matrix-memory slot (None: a plain copy). Never mutates `state`."""
    st = [s.clone() for s in state]
    if delta is not None:
        for l, d in enumerate(delta):
            st[3 * l + 1] = st[3 * l + 1] + d.to(st[3 * l + 1].device, st[3 * l + 1].dtype)
    return st


def train(plastic, base, data: dict, steps: int, cfg=CFG, seed: int = 0, log=print) -> tuple:
    """-> (delta: list of (H, N, N) float32 CPU tensors, one per layer; record)."""
    plastic.enabled = False
    dev = plastic.z["emb.weight"].device
    base = [s.detach().float() for s in base]
    refs = CD.keep_refs(plastic, base)
    items = data["dreams"]
    tg = [DN.decompress(it, dev) for it in items]
    delta = [torch.zeros_like(base[3 * l + 1], requires_grad=True) for l in range(plastic.L)]
    opt = torch.optim.Adam(delta, lr=cfg["lr"])
    rng = random.Random(CD.SEED + seed)
    losses = []
    for step in range(steps if items else 0):
        i = rng.randrange(len(items))
        it = items[i]
        st = list(base)
        for l in range(plastic.L):
            st[3 * l + 1] = base[3 * l + 1] + delta[l]
        logits, _ = plastic(it["prompt_ids"] + it["reply_ids"][:-1], st)
        loss_i = DN.item_loss(logits, len(it["prompt_ids"]), len(it["reply_ids"]), *tg[i])
        ids, ref = refs[rng.randrange(len(refs))]
        keep = F.kl_div(F.log_softmax(plastic(ids, st)[0].float(), -1), ref, log_target=True, reduction="batchmean")
        opt.zero_grad()
        (loss_i + cfg["kl_weight"] * keep).backward()
        opt.step()
        losses.append((float(loss_i.detach()), float(keep.detach())))
        if log and step % 100 == 0:
            log(f"state step {step}: item {losses[-1][0]:.4f} keep {losses[-1][1]:.4f}")
    plastic.enabled = True
    out = [d.detach().float().cpu() for d in delta]
    q = max(len(losses) // 10, 1)
    rec = {"steps": len(losses), "n_items": len(items),
           "item_kl_first": sum(a for a, _ in losses[:q]) / q, "item_kl_last": sum(a for a, _ in losses[-q:]) / q,
           "keep_kl_last": sum(b for _, b in losses[-q:]) / q,
           "delta_norm": float(torch.stack([d.norm() for d in out]).norm()),
           "base_norm": float(torch.stack([base[3 * l + 1].norm() for l in range(plastic.L)]).norm())}
    return out, rec
