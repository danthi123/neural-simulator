# Capability: Lifelong learning / uncued use (carrier line 1: closed-form write into the channel-mix key -> value memory)
# Record: brain/research/2027-01-01-new-line-of-thinking.md line 1; brain/experiments/kv_write.py (11-28 write, 2/12 at 0.1B)
# Expected-fail: likely (held-out transfer given a pass 15-20% by the line's own review; single-layer keys did not select a
#   fact at 1.5B, silent-engram 12-03). A negative is a verdict on this write at these keys, not on closed-form storage.
"""Line 1. One night = one closed-form write per carrier layer, no gradient anywhere.

Key: the channel-mix hidden activity h of the CURRENT cortex at the last `window` positions of a dreamed situation's
prompt ("User: <dream>\n\nAssistant:"). Value (the requested change of the block output): residual with the telling's
teacher context read first (frozen cortex) minus the residual of the current cortex, i.e. what is still missing, so a
later write overrides an earlier one at the same key. Error gate: a dream is kept only if the facts change the next-token
distribution (KL(with || current) >= kl_min). Solve: kv_write.kv_solve (ridge, decorrelated by the keep activity on the
ORDINARY texts and the prompts' non-window positions). Writes accumulate as low-rank factors in A_v / B_v; each night's
"current" includes the earlier writes, layers in ascending order with the earlier layer's write on (MEMIT's order).
"""
from __future__ import annotations

import random

import torch
import torch.nn.functional as F

from brain import carrier_data as CD
from brain.experiments.kv_write import clamp_rows, kv_solve

CFG = {"window": 4, "kl_min": 0.05, "eps": 0.1, "shrink": 0.1, "rank": 64, "clamp": 0.5}


def default_layers(n: int) -> list:
    return sorted({n // 3, n // 2, (2 * n) // 3})


def install(plastic, art: dict):
    """The written value factors into A_v / B_v (every other low-rank term zero)."""
    dev = plastic.z["emb.weight"].device
    for s in list(plastic.A_v.keys()):
        if int(s) in art["layers"]:
            a, b = art["A"][int(s)], art["B"][int(s)]
        else:
            a, b = torch.zeros(plastic.hidden, 1), torch.zeros(1, plastic.C)
        plastic.A_v[s] = torch.nn.Parameter(a.to(dev, torch.float32), requires_grad=False)
        plastic.B_v[s] = torch.nn.Parameter(b.to(dev, torch.float32), requires_grad=False)
        with torch.no_grad():
            plastic.B_k[s].zero_()
    plastic.enabled = True


def empty(plastic, layers) -> dict:
    return {"layers": list(layers), "A": {l: torch.zeros(plastic.hidden, 0) for l in layers},
            "B": {l: torch.zeros(0, plastic.C) for l in layers}}


def _rows(ids, window):
    return list(range(max(0, len(ids) - window), len(ids)))


def _ctx_states(plastic, base, data, idx, cache):
    t = data["tellings"][idx]
    if idx not in cache:
        cache[idx] = CD.read_text(plastic, t["ctx"], base)
    return cache[idx]


@torch.no_grad()
def write_night(plastic, base, data: dict, art: dict, dreams: list, cfg=CFG, value_of=None, log=print) -> dict:
    """One night's write over `dreams` (indices into data["dreams"]), accumulated into art (installed on return).
    value_of (the shuffled-key control): {telling index: other telling index whose facts give the value}."""
    layers, win = art["layers"], cfg["window"]
    install(plastic, art)
    cache, with_res, with_lp = {}, {}, {}
    plastic.enabled = False
    for d in dreams:   # the teacher side: frozen cortex, facts in context (independent of the writes)
        it = data["dreams"][d]
        src = it["t"] if value_of is None else value_of[it["t"]]
        lg, res, _ = CD.trace(plastic, it["prompt_ids"], _ctx_states(plastic, base, data, src, cache), layers)
        with_res[d] = {l: res[l][_rows(it["prompt_ids"], win)].float().cpu() for l in layers}
        with_lp[d] = F.log_softmax(lg[-1].float(), -1)
    plastic.enabled = True
    kept, kl_all, info = None, [], {}
    keep_ids = [i for i, _ in CD.keep_refs(plastic, base)]
    for l in layers:
        plastic.enabled = True
        Ks, Rs, Hk, kl = [], [], [], {}
        for d in dreams if kept is None else kept:
            it = data["dreams"][d]
            lg, res, h = CD.trace(plastic, it["prompt_ids"], base, layers, want_h=True)
            rows = _rows(it["prompt_ids"], win)
            kl[d] = float((with_lp[d].exp() * (with_lp[d] - F.log_softmax(lg[-1].float(), -1))).sum())
            cur = res[l][rows].float().cpu()
            cap = cfg["clamp"] * res[layers[-1]][rows].float().cpu().norm(dim=-1)
            Ks.append(h[l][rows].float().cpu())
            Rs.append(clamp_rows(with_res[d][l] - cur, cap))
            Hk.append(h[l][:rows[0]].float().cpu())
        if kept is None:   # the error gate, on the night's starting cortex
            kl_all = [kl[d] for d in dreams]
            kept = [d for d in dreams if kl[d] >= cfg["kl_min"]]
            keep_at = [n for n, d in enumerate(dreams) if kl[d] >= cfg["kl_min"]]
            Ks, Rs = [Ks[n] for n in keep_at], [Rs[n] for n in keep_at]
            if not kept:
                break
        for ids in keep_ids:
            Hk.append(CD.trace(plastic, ids, base, layers, want_h=True)[2][l].float().cpu())
        K, R = torch.cat(Ks), torch.cat(Rs)
        A, B, s = kv_solve(K, R, torch.cat(Hk), eps=cfg["eps"], shrink=cfg["shrink"], rank=min(cfg["rank"], len(K)))
        art["A"][l] = torch.cat((art["A"][l], A), 1)
        art["B"][l] = torch.cat((art["B"][l], B), 0)
        install(plastic, art)
        info[l] = {"keys": s["n_keys"], "fit": round(s["request_fit"], 4), "delta_norm": round(s["delta_norm"], 4)}
    rec = {"dreams": len(dreams), "kept": len(kept or []), "kl_mean": sum(kl_all) / len(kl_all) if kl_all else None,
           "layers": info}
    log(f"write night: {rec}")
    return rec


def derangement_of(nights: dict, seed: int, data: dict | None = None) -> dict:
    """{telling: another telling} for the shuffled-key control: a rotation within the night; a one-telling night takes a
    random other telling of the life."""
    rng = random.Random(seed)
    every = sorted(t for ts in nights.values() for t in ts)
    T = data["tellings"] if data else None
    clean = lambda t, u: u != t and (T is None or T[t]["exchange"] not in T[u]["ctx"])
    out = {}
    for ts in nights.values():
        ts = sorted(ts)
        for n, t in enumerate(ts):
            ring = [ts[(n + j) % len(ts)] for j in range(1, len(ts))]
            pick = next((u for u in ring if clean(t, u)), None)
            if pick is None:
                others = [x for x in every if clean(t, x)]
                pick = rng.choice(others) if others else t
            out[t] = pick
    return out


def consolidate(plastic, base, data: dict, layers=None, cfg=CFG, shuffled=False, seed=0, log=print) -> tuple:
    """Every night of the life in order. -> (art, per-night records)."""
    art = empty(plastic, layers or default_layers(plastic.L))
    nights = {}
    for d in data["dreams"]:
        nights.setdefault(d["night"], set()).add(d["t"])
    value_of = derangement_of(nights, seed, data) if shuffled else None
    recs = []
    for n in sorted(nights):
        ds = [i for i, d in enumerate(data["dreams"]) if d["night"] == n]
        recs.append({"night": n, **write_night(plastic, base, data, art, ds, cfg, value_of, log)})
    install(plastic, art)
    return art, recs


# ---------------------------------------------------------------- near-duplicate separation
NEAR_PAIRS = (("My sister lives in Bergen.", "My brother lives in Oslo."),
              ("My cat is called Pixel.", "My dog is called Bolt."),
              ("I drive a red Volvo.", "My neighbour drives a blue Fiat."),
              ("I start work early on Mondays.", "I go swimming late on Fridays."))
SEPARATE_BAR = 0.8   # share of keys whose written change is nearer its own request than its near-duplicate's


@torch.no_grad()
def near_duplicate_check(plastic, base, data: dict, cfg=CFG, layers=None, log=print) -> dict:
    """data = build_data over the 2 x len(NEAR_PAIRS) sentences of NEAR_PAIRS, in order, with no neighbours. All are
    written in one night; at each dream's own keys, the injected change h @ delta is compared with the dream's own
    requested value and with the values requested by its partner's dreams (cosine of the means)."""
    layers = layers or default_layers(plastic.L)
    art = empty(plastic, layers)
    rec = write_night(plastic, base, data, art, list(range(len(data["dreams"]))), {**cfg, "kl_min": 0.0}, log=log)
    l = layers[0]   # the first carrier layer: its keys and request do not depend on an earlier write
    fresh = empty(plastic, layers)
    reqs, outs = {}, {}
    cache = {}
    for n, it in enumerate(data["dreams"]):
        rows = _rows(it["prompt_ids"], cfg["window"])
        install(plastic, fresh)
        _, res, h = CD.trace(plastic, it["prompt_ids"], base, layers, want_h=True)
        plastic.enabled = False
        wres = CD.trace(plastic, it["prompt_ids"], _ctx_states(plastic, base, data, it["t"], cache), layers)[1]
        dev = h[l].device
        reqs[n] = (wres[l][rows] - res[l][rows]).float()
        outs[n] = (h[l][rows].float() @ art["A"][l].to(dev).float()) @ art["B"][l].to(dev).float()
    install(plastic, art)
    mean_req = {}
    for n, it in enumerate(data["dreams"]):
        mean_req.setdefault(it["t"], []).append(reqs[n].mean(0))
    mean_req = {t: torch.stack(v).mean(0) for t, v in mean_req.items()}
    good, margins = 0, []
    for n, it in enumerate(data["dreams"]):
        t, other = it["t"], it["t"] ^ 1
        if other not in mean_req:
            continue
        o = outs[n].mean(0)
        m = float(F.cosine_similarity(o, mean_req[t], dim=0) - F.cosine_similarity(o, mean_req[other], dim=0))
        margins.append(m)
        good += m > 0
    share = good / len(margins) if margins else None
    out = {"n_keys": len(margins), "share_separate": share, "bar": SEPARATE_BAR,
           "pass": bool(share is not None and share >= SEPARATE_BAR),
           "mean_margin": sum(margins) / len(margins) if margins else None, "write": rec}
    log(f"near-duplicate separation: {share} over {len(margins)} keys (bar {SEPARATE_BAR})")
    return out
