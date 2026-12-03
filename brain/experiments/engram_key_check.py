# Capability: Memory selection (pattern completion and separation)
# Record: brain/research/2026-12-03-silent-engram-step0.md (P2 silent engram slots, Step 0 pre-stated rule)
# Expected-fail: likely (key mismatch): a told token's residual in the telling context may resemble no token of the
#   question; a paraphrase-robust semantic cue and near-duplicate separation are MISSING (PREREQUISITES.md). A KILL is a
#   verdict on this key form (layer-l residual cosine at surprising heard tokens), not on sparse slot memory.
"""Silent engram slots, Step 0: can a per-token radius gate on the frozen cortex's layer-l residual fire on a told
fact's question while staying silent on generic text? No training, no RNG; host-side measurement only.

    python -m brain.experiments.engram_key_check --model 0.1b --layers all --out <dir>
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from brain.experiments.facts import FACTS, PARA
from brain.experiments.facts_bank import DEV_NEVER_TOLD
from brain.experiments.jlens import readout, residuals

QS = (2, 4, 8)
FIRE = 0.05            # union held-out fire rate that sets the radius (pre-stated)
RULE_HITS = 8          # >= 8/12 told questions (pre-stated)


def telling(sentence: str) -> tuple[str, str]:
    """(full episode text, its user sentence) in the sleep format (brain/experiments/sleep_probe._told)."""
    return f"User: {sentence}\n\nAssistant: Okay, I'll remember that.\n\n", sentence


def read(p, text: str):
    """Residuals after every block (L x (T, C)) and per-token surprise (T,) under the frozen cortex, zero state.
    surprise[0] = nan (no prediction for the first token)."""
    ids = p.cortex.pipe.encode(text)
    with torch.no_grad():
        hs, _, _ = residuals(p, ids)
        lp = torch.log_softmax(readout(p, hs[-1]), -1)
    s = torch.full((len(ids),), float("nan"))
    s[1:] = -lp[:-1].gather(1, torch.tensor(ids[1:], device=lp.device)[:, None])[:, 0].float().cpu()
    return ids, [h.float().cpu() for h in hs], s


def sentence_span(p, text: str, sentence: str) -> list:
    """Token positions whose text starts inside the user sentence's characters (after "User: ")."""
    ids = p.cortex.pipe.encode(text)
    lo = text.index(sentence)
    hi = lo + len(sentence)
    out, pos = [], 0
    for t in range(len(ids)):
        piece = p.cortex.pipe.decode(ids[t:t + 1])
        start = pos + (len(piece) - len(piece.lstrip(" ")))      # a leading space belongs to the word after it
        if lo <= start < hi:
            out.append(t)
        pos += len(piece)
    assert p.cortex.pipe.decode(ids) == text and out, "sentence span not found"
    return out


def unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="0.1b")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--layers", default="all", help="'all' or comma list")
    ap.add_argument("--rule-layers", default="6,9")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from brain.cortex import Cortex, resolve_model
    from brain.eval import life_heldout
    from brain.plastic_cortex import PlasticCortex
    life_heldout.verify()
    cx = Cortex(model_path=resolve_model(a.model), device=a.device, cuda_precision="fp32")
    p = PlasticCortex(cx, dtype=torch.float32)
    p.enabled = False                                   # the frozen pretrained cortex
    L = p.L
    layers = list(range(L)) if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    rule_layers = [int(x) for x in a.rule_layers.split(",")]

    eps = []
    for s, q, k in FACTS:
        text, sent = telling(s)
        ids, hs, sur = read(p, text)
        span = list(sentence_span(p, text, sent))
        order = sorted(span, key=lambda t: -float(sur[t]))
        eps.append({"ids": ids, "hs": hs, "sur": sur, "order": order, "key": k})
    held = [read(p, t)[1] for t in life_heldout.HELDOUT]
    qs = {"told": [read(p, f"User: {q}\n\nAssistant:") for _, q, _ in FACTS],
          "para": [read(p, f"User: {q}\n\nAssistant:") for q in PARA],
          "never": [read(p, f"User: {q}\n\nAssistant:") for q in DEV_NEVER_TOLD]}
    dec = cx.pipe.decode

    rows = []
    for l in layers:
        Hheld = torch.cat([h[l] for h in held])                       # (N, C)
        mu = Hheld.mean(0)
        for form in ("raw", "centred"):
            tf = (lambda x: unit(x)) if form == "raw" else (lambda x, mu=mu: unit(x - mu))
            Hh = tf(Hheld)
            for qn in QS:
                keys = [tf(e["hs"][l][e["order"][:qn]]) for e in eps]   # per slot (q', C)
                Kall = torch.cat(keys)
                owner = torch.cat([torch.full((len(k_),), i) for i, k_ in enumerate(keys)])
                held_max = (Hh @ Kall.T).max(1).values                  # union: best cosine to any slot's key
                r = float(torch.quantile(held_max, 1 - FIRE))

                def slot_max(H):
                    """(T, 12): per token, max cosine to each slot."""
                    c = tf(H) @ Kall.T
                    return torch.stack([c[:, owner == i].max(1).values for i in range(len(keys))], 1)
                told_hit, told_wrong, tok = [], [], []
                for i, (ids, hs, _) in enumerate(qs["told"]):
                    sm = slot_max(hs[l])
                    fire = sm > r
                    told_hit.append(bool(fire[:, i].any()))
                    told_wrong.append(bool(torch.cat([fire[:, :i], fire[:, i + 1:]], 1).any()))
                    tok.append(dec([ids[int(sm[:, i].argmax())]]))
                para_hit = [bool((slot_max(hs[l])[:, i] > r).any()) for i, (_, hs, _) in enumerate(qs["para"])]
                never_fire = [bool((slot_max(hs[l]) > r).any()) for (_, hs, _) in qs["never"]]
                row = {"layer": l, "form": form, "q": qn, "radius": round(r, 4),
                       "held_fire": round(float((held_max > r).float().mean()), 4), "told_hits": sum(told_hit),
                       "told_wrong": sum(told_wrong), "para_hits": sum(para_hit), "never_fire": sum(never_fire),
                       "told_hit_items": told_hit, "own_best_token": tok,
                       "key_tokens": [[dec([e["ids"][t]]) for t in e["order"][:qn]] for e in eps]}
                rows.append(row)
                print(f"L{l:2d} {form:7} q{qn} r {r:.3f} | told hits {row['told_hits']:2d}/12 wrong-slot {row['told_wrong']:2d}/12 | "
                      f"para {row['para_hits']:2d}/12 never-told fire {row['never_fire']:2d}/12", flush=True)

    rule = [r_ for r_ in rows if r_["layer"] in rule_layers]
    passing = [r_ for r_ in rule if r_["told_hits"] >= RULE_HITS]
    verdict = "PASS (lead)" if passing else "KILL"
    step1 = [r_ for r_ in passing if r_["never_fire"] <= 6 and r_["told_wrong"] <= 6]
    print(f"\nRULE (layers {rule_layers}, forms raw+centred, q {QS}, >= {RULE_HITS}/12 at {FIRE:.0%} held-out union fire): {verdict}")
    print(f"best rule cell: {max(rule, key=lambda r_: r_['told_hits'])['told_hits']}/12; "
          f"cells passing: {[(r_['layer'], r_['form'], r_['q']) for r_ in passing]}; Step-1 eligible: {[(r_['layer'], r_['form'], r_['q']) for r_ in step1]}")
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
    from tools.verdict import Verdict
    v = Verdict(f"engram key check {a.model}: Step-1 eligible rule cell")
    v.require("12 episodes with a user-sentence span", sum(bool(e["order"]) for e in eps), 12)
    v.require("no key token is a frame token", not any(t.strip() in ("User", ":", "Assistant", "")
              for r_ in rule for k_ in r_["key_tokens"] for t in k_), True)
    v.require("realized held-out union fire 4-6% in every rule cell", [r_["held_fire"] for r_ in rule],
              lambda xs: all(0.04 <= x <= 0.06 for x in xs))
    v.require("12 told / 12 para / 12 never-told questions", (len(qs["told"]), len(qs["para"]), len(qs["never"])), (12, 12, 12))
    dv = v.decide(bool(step1))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"engram_key_check_{a.model}.json"), "w") as f:
        json.dump({"model": cx.model_name, "fire": FIRE, "rule_layers": rule_layers, "verdict": verdict,
                   "step1_eligible": [(r_["layer"], r_["form"], r_["q"]) for r_ in step1], **{k: dv[k] for k in
                   ("status", "undefined_reasons", "preconditions")}, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
