# Capability: Lifelong learning / uncued use (the CONTROL of the carrier race: layerwise distillation into LoRA adapters)
# Record: brain/research/2027-01-01-new-line-of-thinking.md line 1 "Taken" (Deep Context Distillation, Caccia 2025);
#   brain/sleep.py and brain/dream_nights.py (the adapters, the keep KL)
# Expected-fail: none (a control arm: published method on our adapters)
"""DCD control: the channel-mix LoRA adapters (PlasticCortex A_k/B_k/A_v/B_v, the size's rank 8), re-drawn, then trained
on the SAME dreams, teacher replies, step count, keep KL and learning rate as the night's adapters. Loss per item: every
`stride`-th layer's residual at the reply positions against the teacher's (the facts in context), normalised by how far the
no-context cortex is from it; plus the output KL; plus the keep KL. Teacher residuals are cached once (fp16, CPU)."""
from __future__ import annotations

import random

import torch
import torch.nn.functional as F

from brain import carrier_data as CD
from brain import dream_nights as DN

CFG = {"lr": 5e-4, "kl_weight": 3.0, "stride": 4, "layer_weight": 1.0}


def layers_of(n: int, stride: int) -> list:
    return sorted(set(range(stride - 1, n, stride)) | {n - 1})


def _rows(res, layers, it):
    a = len(it["prompt_ids"]) - 1
    return {l: res[l][a:a + len(it["reply_ids"])] for l in layers}


def train(plastic, base, data: dict, steps: int, cfg=CFG, seed: int = 0, log=print) -> tuple:
    """-> (artifact {"adapters": state of A_k..B_v}, record)."""
    dev = plastic.z["emb.weight"].device
    base = [s.detach() for s in base]
    layers = layers_of(plastic.L, cfg["stride"])
    items = data["dreams"]
    refs = CD.keep_refs(plastic, base)
    cache, ctx = [], {}
    plastic.enabled = False
    with torch.no_grad():
        for it in items:
            if it["t"] not in ctx:
                ctx[it["t"]] = CD.read_text(plastic, data["tellings"][it["t"]]["ctx"], base)
            ids = it["prompt_ids"] + it["reply_ids"][:-1]
            t = _rows(CD.trace(plastic, ids, ctx[it["t"]], layers)[1], layers, it)
            s0 = _rows(CD.trace(plastic, ids, base, layers)[1], layers, it)
            cache.append({l: (t[l].half().cpu(), max(float((t[l] - s0[l]).float().pow(2).sum()),
                                                     1e-2 * float(t[l].float().pow(2).sum()))) for l in layers})
    plastic.enabled = True
    plastic.reinit_adapters(torch.Generator().manual_seed(CD.SEED + seed))
    for p in plastic.parameters():
        p.requires_grad_(True)
    tg = [DN.decompress(it, dev) for it in items]
    opt = torch.optim.Adam([p for p in plastic.parameters() if p.requires_grad], lr=cfg["lr"])
    rng = random.Random(CD.SEED + seed)
    losses = []
    for step in range(steps if items else 0):
        i = rng.randrange(len(items))
        it = items[i]
        logits, res, _ = CD.trace(plastic, it["prompt_ids"] + it["reply_ids"][:-1], base, layers)
        s = _rows(res, layers, it)
        deep = sum((s[l].float() - cache[i][l][0].to(dev).float()).pow(2).sum() / cache[i][l][1] for l in layers) / len(layers)
        out = DN.item_loss(logits, len(it["prompt_ids"]), len(it["reply_ids"]), *tg[i])
        ids, ref = refs[rng.randrange(len(refs))]
        keep = F.kl_div(F.log_softmax(plastic(ids, base)[0].float(), -1), ref, log_target=True, reduction="batchmean")
        opt.zero_grad()
        (cfg["layer_weight"] * deep + out + cfg["kl_weight"] * keep).backward()
        opt.step()
        losses.append((float(deep.detach()), float(out.detach()), float(keep.detach())))
        if log and step % 100 == 0:
            log(f"dcd step {step}: layers {losses[-1][0]:.4f} item {losses[-1][1]:.4f} keep {losses[-1][2]:.4f}")
    for p in plastic.parameters():
        p.grad = None
    q = max(len(losses) // 10, 1)
    rec = {"steps": len(losses), "n_items": len(items), "layers": layers,
           "deep_first": sum(a for a, _, _ in losses[:q]) / q, "deep_last": sum(a for a, _, _ in losses[-q:]) / q,
           "item_kl_last": sum(b for _, b, _ in losses[-q:]) / q, "keep_kl_last": sum(c for _, _, c in losses[-q:]) / q}
    return {"adapters": {k: v.detach().float().cpu() for k, v in plastic.state_dict().items()}}, rec


def install(plastic, art: dict):
    plastic.load_state_dict(art["adapters"])
    plastic.enabled = True
