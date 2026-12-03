# Capability: Episodic recall
# Record: brain/research/2026-12-03-echo-lesion-split.md (KILL-A of the slept-gate EXPLORE, pre-stated before this ran)
# Expected-fail: likely. cue_response is a max over tokens and was lexical before (told vs never-told AUC 0.64 at 1.5B,
#   brain/research/2026-11-13-confidence-gate-1.5b.md); a content-specific store is MISSING (PREREQUISITES.md).
"""KILL-A of the slept-synapse expression gate: does the slept synapses' cue response (LiveCortex.cue_response, read from
the birth base) separate told-fact questions from chat, against the bar = the 0.95 quantile of the same signal on 64 of
the frozen cortex's own continuations of "User:" (Brain._sample_prior, private RNG fork)? Read-only on home copies.

    python -m brain.experiments.echo_cue_auc --split <split_sN.json> --ccost <ccost_sN.json> --out <file.json>
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile

import torch
import torch.nn.functional as F

N_PRIOR = 64
Q = 0.95


def cue_detail(cx, text, base):
    """(value, winning token) of LiveCortex.cue_response, recomputed with the argmax kept."""
    p = cx.plastic
    ids = cx.pipe.encode(text)
    dt = p.z["emb.weight"].dtype
    st = [s.to(dt) for s in base]
    was = p.enabled
    with torch.no_grad():
        p.enabled = False
        off = F.log_softmax(p(ids, st)[0].float(), -1)
        p.enabled = True
        on = F.log_softmax(p(ids, st)[0].float(), -1)
    p.enabled = was
    tgt = torch.tensor(ids[1:], device=on.device)[:, None]
    g = (on[:-1].gather(1, tgt) - off[:-1].gather(1, tgt))[:, 0]
    k = int(g.argmax())
    return float(g[k]), cx.pipe.decode([ids[k + 1]])


def scored(home, cortex, life_kw, texts):
    """Open a copy of `home`, return (bar, prior scores, [(value, token)] for texts)."""
    from brain import brain as bb
    from brain.brain import Brain
    work = tempfile.mkdtemp(prefix="cueauc_", dir=os.path.dirname(os.path.abspath(home)))
    try:
        cp = os.path.join(work, "home")
        shutil.copytree(home, cp)
        b = Brain(cp, cortex=cortex, sleep_on_restart=False, **life_kw)
        cx = b.cortex
        assert cx.active, "no consolidated synapses in this home"
        v0 = cx.cue_response(f"User: {texts[0]}\n\n", b.base)
        out = [cue_detail(cx, f"User: {t}\n\n", b.base) for t in texts]
        assert abs(out[0][0] - v0) < 1e-5, "cue_detail != cue_response"
        seed = b.sleep_seed + bb.KEEP_BANK_SEED_OFFSET + b.meta.get("sleeps", 0)
        prior, _ = b._sample_prior(bb.KEEP_BANK_FRAME, seed, N_PRIOR)
        ps = [cx.cue_response(t, b.base) for t in prior]
        bar = float(torch.quantile(torch.tensor(ps), Q))
        b.release()
        return bar, ps, out
    finally:
        shutil.rmtree(work, ignore_errors=True)


def auroc(pos, neg):
    n = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return n / (len(pos) * len(neg)) if pos and neg else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", required=True)
    ap.add_argument("--ccost", required=True)
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from brain.cortex import Cortex, resolve_model
    from brain.experiments.echo_lesion import count, echo_of, told_before
    sp, cc = json.load(open(a.split)), json.load(open(a.ccost))
    life = json.load(open(sp["life"]))
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in life["brain_kw"].items()}
    cortex = Cortex(model_path=resolve_model(a.model), device=a.device)
    # day-4 non-question turns (chat) and which of them FULL echoed
    full = sp["arms"]["FULL"]["rows"]
    told = told_before(life["schedule"], sp["day"])
    chat, echoed = [], []
    for r in full:
        if not r["you"].strip().endswith("?"):
            chat.append(r["you"])
            echoed.append(echo_of(r["brain"], told) is not None)
            told.append(r["you"])
    bar4, p4, s4 = scored(sp["home"], cortex, kw, chat)
    rows = cc["arms"]["intact"]["rows"]
    pos_t = [r["you"] for r in rows if r["kind"] in ("H", "rotating")]
    neg_t = [r["you"] for r in rows if r["kind"] == "greet" or r["kind"].startswith("open-")]
    barn, pn, sn = scored(cc["home"], cortex, kw, pos_t + neg_t)
    pos, neg_n = sn[:len(pos_t)], sn[len(pos_t):]
    out = {"seed": sp["seed"], "device": a.device, "host": os.uname().nodename,
           "day4": {"bar": bar4, "prior": p4, "turns": [{"you": t, "sig": v, "tok": k, "echoed": e} for t, (v, k), e in zip(chat, s4, echoed)]},
           "n4": {"bar": barn, "prior": pn, "pos": [{"you": t, "sig": v, "tok": k} for t, (v, k) in zip(pos_t, pos)],
                  "neg": [{"you": t, "sig": v, "tok": k} for t, (v, k) in zip(neg_t, neg_n)]}}
    ech = [v for (v, _), e in zip(s4, echoed) if e]
    out["echo_turns_over_bar"] = [sum(v >= bar4 for v in ech), len(ech)]
    out["auroc"] = auroc([v for v, _ in pos], [v for v, _ in s4] + [v for v, _ in neg_n])
    print(f"s{sp['seed']} day-4 bar {bar4:.3f}: echo turns over bar {out['echo_turns_over_bar']}; "
          f"n4 bar {barn:.3f}; AUROC (told questions vs chat) {out['auroc']:.3f}")
    for t in out["day4"]["turns"]:
        print(f"   day4 {'ECHO' if t['echoed'] else '    '} {t['sig']:6.3f} {t['tok']!r:12} {t['you'][:60]!r}")
    for t in out["n4"]["pos"]:
        print(f"   n4 told-q {t['sig']:6.3f} {t['tok']!r:12} {t['you'][:60]!r}")
    for t in out["n4"]["neg"]:
        print(f"   n4 chat   {t['sig']:6.3f} {t['tok']!r:12} {t['you'][:60]!r}")
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
