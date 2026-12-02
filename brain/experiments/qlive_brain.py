# Capability: Sleep consolidation
# Record: brain/research/2026-12-01-qkey-read.md (the q night, harness only: keyed 0.62-0.80 at drift ~0.1, sibling
#         bleed 4-6 of 12; explore_qlive15b's reference arm was not the live night, so the live comparison is open)
# Expected-fail: none declared; EXPLORE (never claimed): the live Brain day and night, store_answers off vs on
"""The q night on the live path: a live Brain lives the qkey day (48 tellings, then 36 of them asked once, hippocampus
on), with Brain(store_answers=) off (the default: tellings only) or on (each answered question whose recall fetched a
lived episode is stored as the exchange), then restarts (= the night, brain.sleep with SLEEP_DEFAULTS for the size).
Every brain-side choice is the live code; the host only speaks the user's lines and scores.

Read after the night, each probe from a fresh Brain on the home (sleep_on_restart False, seeded), two routes:
  c = hippocampus off (what the night consolidated), h = hippocampus on (what the live brain says).
Probes: the 36 asked facts' reworded question (f[2]), the 12 told-only facts' reworded question, the 12 never-told
questions (qkey NEVER_TOLD). Scored with strict_scorer.correct_answer (right answers) and keys_hit of any told key
(false recall on never-told), as the harness reads. Drift: qkey heldout drift (adapters on vs off, the dev prompts) on
the night's own plastic cortex.

  python -m brain.experiments.qlive_brain --model <1.5B pth> --seed 10 --arm on --device cuda --work <dir> --out <json>
"""
import argparse
import json
import os
import shutil
import time

import numpy as np
import torch

from brain.brain import Brain
from brain.cortex import Cortex
from brain.experiments.qkey_sleep import NEVER_TOLD, draw, keys_hit


def seeded(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def live_day(home, cortex, facts, n_asked, seed, store_answers, layout="block", bkw=None):
    shutil.rmtree(home, ignore_errors=True)
    seeded(seed)
    b = Brain(home, cortex=cortex, store_answers=store_answers, **{"sleep_seed": seed, **(bkw or {})})
    rows = []
    turns = [("tell", f) for f in facts] + [("ask", f) for f in facts[:n_asked]] if layout == "block" else \
        [x for i, f in enumerate(facts) for x in ([("tell", f), ("ask", f)] if i < n_asked else [("tell", f)])]
    for kind, f in turns:
        reply, info = b.hear(f[0] if kind == "tell" else f[1])
        row = {"kind": kind, "you": f[0] if kind == "tell" else f[1], "brain": reply, "stored": info["stored"]}
        if kind == "ask":
            row.update(recalled=info["recalled"], telling=f[0], keys=list(f[4]))
        rows.append(row)
    n_eps = len(b.hippocampus.episodes)
    b.save()
    b.release()
    return rows, n_eps


def night(home, cortex, seed, bkw=None):
    """The restart: Brain() on a home with lived turns since the last sleep sleeps once (brain.py __init__)."""
    from brain.experiments.local_rule_v2 import heldout_drift, split_prompts
    from brain.experiments.mix_night_screen import PROMPTS
    seeded(seed)
    t = time.time()
    b = Brain(home, cortex=cortex, **{"sleep_seed": seed, **(bkw or {})})
    pc = b.cortex.plastic
    dev_p, _ = split_prompts(PROMPTS)
    drift = heldout_drift(pc, [s.float() for s in b.base], dev_p) if pc is not None else None
    rec = {"sleeps": b.meta.get("sleeps"), "sleep_cfg": dict(b.sleep_cfg), "night_s": round(time.time() - t, 1),
           "heldout_kl_dev": drift, "adapter_norm": pc.adapter_norm() if pc is not None else None}
    b.release()
    return rec


def probe(home, cortex, seed, facts, n_asked, hip_off, max_probe=0, bkw=None):
    from brain.experiments.strict_scorer import correct_answer
    m = max_probe or len(facts)
    qs = [("asked_paraphrase", f[2], f) for f in facts[:n_asked][:m]] + \
         [("toldonly_paraphrase", f[2], f) for f in facts[n_asked:][:m]] + [("never_told", q, None) for q in NEVER_TOLD[:m]]
    keys_all = [k for f in facts for k in f[4]]
    out = []
    for kind, q, f in qs:
        seeded(seed)
        b = Brain(home, cortex=cortex, sleep_on_restart=False, **{"sleep_seed": seed, **(bkw or {})})
        b.set_lesions(hippocampus_off=hip_off)
        reply, info = b.hear(q)
        b.release()
        row = {"kind": kind, "q": q, "reply": reply, "recalled": info.get("recalled")}
        if f is None:
            row["hit"] = keys_hit(reply, keys_all)
        else:
            row.update(telling=f[0], keys=list(f[4]),
                       correct=any(correct_answer(reply, k, q, told=f[0]) for k in f[4]),
                       key_named=keys_hit(reply, f[4]))
        out.append(row)
    return out


def summary(day_rows, probes):
    from brain.experiments.strict_scorer import correct_answer
    K = {r["telling"] for r in day_rows if r["kind"] == "ask" and r["brain"].strip()
         and any(correct_answer(r["brain"], k, r["you"], told=r["telling"]) for k in r["keys"])}
    n = lambda pred: sum(1 for p in probes if pred(p))
    return {"n_K": len(K),
            "keyed_correct": n(lambda p: p["kind"] == "asked_paraphrase" and p["telling"] in K and p["correct"]),
            "asked_correct": n(lambda p: p["kind"] == "asked_paraphrase" and p["correct"]),
            "asked_key_named": n(lambda p: p["kind"] == "asked_paraphrase" and p["key_named"]),
            "toldonly_correct": n(lambda p: p["kind"] == "toldonly_paraphrase" and p["correct"]),
            "false_recall": n(lambda p: p["kind"] == "never_told" and p["hit"]),
            "user_voice": n(lambda p: p["kind"] != "never_told" and p["reply"].lower().startswith(("my ", "i "))),
            "stock": n(lambda p: "remember that" in p["reply"].lower())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arm", choices=("off", "on"), required=True, help="Brain(store_answers=) for the day")
    ap.add_argument("--n-facts", type=int, default=48)
    ap.add_argument("--n-asked", type=int, default=36)
    ap.add_argument("--max-probe", type=int, default=0, help="smoke only: first N probes per kind (0 = all)")
    ap.add_argument("--layout", choices=("block", "interleave"), default="block",
                    help="block: all tellings, then the questions; interleave: each asked fact's question right after its telling")
    ap.add_argument("--key", default=None, help="Brain(key=) for every Brain (S_all uses key_bar size); unset = the default")
    ap.add_argument("--sleep-seed", type=int, default=None, help="Brain(sleep_seed=) for every Brain (default = --seed); "
                    "the day's own seeding stays --seed, so only the night's draws change")
    ap.add_argument("--work", required=True, help="the brain home lives here (work/<arm>_s<seed>)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    cortex = Cortex(model_path=a.model, device=a.device)
    facts, n_asked = draw(a.seed, a.n_facts, a.n_asked)
    ss = a.seed if a.sleep_seed is None else a.sleep_seed
    bkw = {**({"key": a.key, "key_bar": "size"} if a.key else {}), "sleep_seed": ss}
    home = os.path.join(a.work, f"{a.arm}_s{a.seed}" + ("" if ss == a.seed else f"_ns{ss}"))
    day_rows, n_eps = live_day(home, cortex, facts, n_asked, a.seed, a.arm == "on", a.layout, bkw)
    print("day", {"episodes": n_eps, "answers_stored": sum(r["stored"] == "answer" for r in day_rows)}, flush=True)
    nrec = night(home, cortex, a.seed, bkw)
    print("night", nrec, flush=True)
    routes = {}
    for route, hip_off in (("c", True), ("h", False)):
        pr = probe(home, cortex, a.seed, facts, n_asked, hip_off, a.max_probe, bkw)
        routes[route] = {"summary": summary(day_rows, pr), "probes": pr}
        print(route, routes[route]["summary"], flush=True)
    out = {"seed": a.seed, "arm": a.arm, "model": a.model, "device": a.device, "n_facts": a.n_facts, "n_asked": n_asked,
           "layout": a.layout, "key": a.key, "sleep_seed": ss, "host": os.uname().nodename, "day": {"episodes": n_eps, "rows": day_rows}, "night": nrec, "routes": routes,
           "elapsed_s": round(time.time() - t0, 1)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
