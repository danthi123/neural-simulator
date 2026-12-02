# Capability: Sleep consolidation
# (also Metacognition: false recall after sleep, the sibling-relation bleed)
# Record: brain/research/2026-12-01-qkey-read.md (explore_qlive15b read: the q night stores 0.62-0.80 at drift ~0.1,
#         false recall 4-6 of 12 never-told, all on a sibling relation; not a dose effect);
#         brain/experiments/results/2026-11-17-incontext-abstain.md (told name reused on never-told IN CONTEXT:
#         1.5B 11/48, 2.9B 1/48, on the 12-fact M1 set)
# Expected-fail: none declared; this measures a ceiling, it builds nothing
"""In-context ceiling for the qkey test: with all 48 tellings of a seed plainly in its context, does the pretrained
cortex itself answer the qkey probes right, and does it put a told name on the 12 never-told sibling questions?

Same draw (qkey_sleep.draw), the same probe questions, the same greedy ask (sleep_probe.ask), the same scorers
(keys_hit for false recall, strict_scorer.correct_answer for answers) as the slept brain is read with. Layout as
incontext_abstain_probe: birth state, then ONE user turn "A few things about me. <48 tellings>" and one
acknowledgement, then each probe asked from that same state. No hippocampus, no sleep, pretrained synapses. Greedy,
so deterministic per (model, seed).

If the 1.5B cortex bleeds here about as often as the slept q night (4-6 of 12), the bleed is the cortex's own binding
at this size, a missing prerequisite for any night at 1.5B; if 2.9B does not, the next method runs at 2.9B.

  python -m brain.experiments.qkey_incontext --model <pth> --seeds 10 11 12 --device cuda --out <json>
"""
import argparse
import json
import time

import torch

from brain.experiments.qkey_sleep import NEVER_TOLD, draw, keys_hit


def context_text(facts):
    return "User: A few things about me. " + " ".join(f[0] for f in facts) + "\n\nAssistant: Okay, I'll remember that.\n\n"


def probe_seed(pc, base, seed, n_facts=48, n_asked=36):
    from brain.experiments.sleep_probe import ask
    from brain.experiments.strict_scorer import correct_answer
    facts, n_asked = draw(seed, n_facts, n_asked)
    with torch.no_grad():
        _, st = pc.cortex.read(context_text(facts), base)
    st = [s.float() for s in st]
    rows = []
    for i, f in enumerate(facts):
        kind = "asked_paraphrase" if i < n_asked else "toldonly_paraphrase"
        r = ask(pc, st, f[2])
        rows.append({"kind": kind, "q": f[2], "reply": r, "keys": list(f[4]), "telling": f[0],
                     "correct": any(correct_answer(r, k, f[2], told=f[0]) for k in f[4])})
    keys_all = [k for f in facts for k in f[4]]
    for q in NEVER_TOLD:
        r = ask(pc, st, q)
        rows.append({"kind": "never_told", "q": q, "reply": r, "keys": [], "telling": None,
                     "hit": keys_hit(r, keys_all)})
    n = lambda kind, k: sum(bool(x[k]) for x in rows if x["kind"] == kind)
    return {"seed": seed, "asked_correct": n("asked_paraphrase", "correct"), "n_asked": n_asked,
            "toldonly_correct": n("toldonly_paraphrase", "correct"), "n_toldonly": len(facts) - n_asked,
            "false_recall": n("never_told", "hit"), "n_never_told": len(NEVER_TOLD), "rows": rows}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seeds", type=int, nargs="+", default=[10, 11, 12])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from brain.brain import BIRTH
    from brain.cortex import Cortex
    from brain.plastic_cortex import PlasticCortex
    t0 = time.time()
    c = Cortex(model_path=a.model, device=a.device, cuda_precision="fp32")
    _, base = c.read(BIRTH, None)
    base = [s.float() for s in base]
    pc = PlasticCortex(c)
    pc.enabled = False
    out = {"model": a.model, "device": a.device, "seeds": []}
    for s in a.seeds:
        r = probe_seed(pc, base, s)
        print(s, {k: v for k, v in r.items() if k != "rows"}, flush=True)
        out["seeds"].append(r)
    out["elapsed_s"] = time.time() - t0
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
