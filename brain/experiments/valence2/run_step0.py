# Capability: Lifelong learning
# Record: brain/research/2026-12-22-growth-native-architecture-design.md (VALENCE-2 §9.3 + Amendment G; before_you_build.sh "VALENCE incremental link closing entity fact store language growth")
# Expected-fail: Lifelong learning is NOT-READY in brain/PREREQUISITES.md (no consolidation, no schema/transfer measures); at 0.25M-4M tokens the KN3 curve is not yet flat, so a growth-slope win was not expected to be decidable here (Amendment G.0 honest limit). Added at commit time, after the run.
"""VALENCE-2 Step 0 (CPU), Amendment G readouts primary. EXPLORE, seeds 42 and 43.

  prep  --seed S            coarse classes on the 4M prefix + G2 word items for every checkpoint (shared by all arms)
  arm   --seed S --arm A    one single-pass life; at each checkpoint N the life is os.fork()ed: the child scores the test
                            set (no writes), measures bytes, and (full / frozen_growth) runs the G2 word probes, then exits;
                            the parent life continues untouched (Amendment G.1: probes go into a fork)
  base  --seed S            B0 / B1 / B2 fitted on every N-prefix, dev-tuned at each N, + G2 word probes for B0 / B1
  analyze                   bars G1-G5 + secondary, verdict blocks, results JSON

Arms: full | frozen_growth (growth frozen at 0.25M) | no_consume (-consumption, "no link closing") | greedy |
      no_merge (-G1) | shuffled (shuffled-membership merges) | enum (B3 feature induction at full's bytes).
frozen_all is derived: nothing writes after 0.25M, so its curve is full's 0.25M test NLL at every N (same life to 0.25M).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import sys
import time

import numpy as np

from brain.experiments.valence2 import probes
from brain.experiments.valence2.data import SeedData, prefix_articles, articles
from brain.experiments.valence2.engine import Config, Valence2

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "valence2_step0")
OUT = os.path.abspath(OUT)
CACHE = "/home/dant123/Projects/sim/_scratch/valence2_cache"
ARMS = {
    "full": {},
    "frozen_growth": {"freeze_growth_at": 250_000},
    "no_consume": {"consume": "none"},
    "greedy": {"consume": "greedy"},
    "no_merge": {"merges": "none"},
    "shuffled": {"merges": "shuffled"},
    "enum": {"enum": True, "binding": False, "merges": "none"},
}
PROBE_ARMS = ("full", "frozen_growth")


def raw_dir(seed, arm):
    d = os.path.join(OUT, "raw", str(seed), arm)
    os.makedirs(d, exist_ok=True)
    return d


def items_path(seed):
    return os.path.join(CACHE, "items_%d.pkl" % seed)


def cmd_prep(seed):
    from brain.experiments.valence2.baselines import word_classes
    sd = SeedData(seed)
    arts = articles(sd.life, sd.life_starts)
    coarse, K = word_classes(arts, sd.V, min_count=5, k_max=100, seed=seed)
    items = probes.make_items(sd, coarse, seed)
    probes.save({"items": items, "coarse": coarse}, items_path(seed))
    print("prep seed", seed, {k: len(v) for k, v in items.items()})


def eval_test(model, sd):
    nll = []
    for a in articles(sd.test, sd.test_starts):
        nll.extend(-math.log(p) for p in model.read_doc(a, learn=False))
    return np.asarray(nll, dtype=np.float64)


def life_of(sd, seed):
    facts = probes.make_facts(sd, seed)
    toks, starts = probes.life_sequence(sd, facts)
    return facts, toks, starts


def _child(model, sd, seed, arm, N, ck, items, seg_wall, t_life, facts=None):
    t0 = time.time()
    nll = eval_test(model, sd)
    d = raw_dir(seed, arm)
    np.save(os.path.join(d, "nll_%d.npy" % N), nll.astype(np.float32))
    rec = {"N": N, "test_nll": float(nll.mean()), "test_nll_nonunk": float(nll[sd.test != 0].mean()),
           "bytes": model.bytes(), "stats": model.stats(), "life_wall_s": t_life, "segment_wall_s": seg_wall,
           "eval_wall_s": time.time() - t0, "host": socket.gethostname()}
    if facts is not None and N >= 500_000:
        t1 = time.time()
        rec["facts"] = probes.valence_fact_probe(model, facts, sd)
        rec["fact_probe_wall_s"] = time.time() - t1
    if arm in PROBE_ARMS:
        t1 = time.time()
        rec["g2_words"] = probes.valence_word_probe(model, items[ck])
        rec["probe_wall_s"] = time.time() - t1
    with open(os.path.join(d, "ck_%d.json" % N), "w") as f:
        json.dump(rec, f)


def byte_cap_from_full(seed):
    """ENUM's budget: full's measured bytes, linearly interpolated between checkpoints (0 bytes at t = 0)."""
    pts = [(0, 0)]
    for N in probes.CKPTS:
        p = os.path.join(raw_dir(seed, "full"), "ck_%d.json" % N)
        if os.path.exists(p):
            pts.append((N, json.load(open(p))["bytes"]["total"]))
    xs, ys = zip(*pts)
    return lambda t: float(np.interp(t, xs, ys, right=ys[-1] * t / max(xs[-1], 1)))


def cmd_arm(seed, arm, max_n, ckpts):
    sd = SeedData(seed)
    cfg = Config(seed=seed, **ARMS[arm])
    if arm == "enum":
        cfg.byte_cap = byte_cap_from_full(seed)
    model = Valence2(sd.V, cfg)
    items = probes.load(items_path(seed))["items"] if arm in PROBE_ARMS else None
    facts, toks, starts = life_of(sd, seed)
    ckpts = [c for c in ckpts if c <= max_n]
    kids = []
    t_start = time.time()
    seg_t = time.time()
    ci = 0
    for a in prefix_articles(toks, starts, ckpts[-1]):
        model.new_doc(True)
        for w in a:
            model.step(int(w), True)
            if model.t == ckpts[ci]:
                seg = time.time() - seg_t
                pid = os.fork()
                if pid == 0:
                    try:
                        _child(model, sd, seed, arm, ckpts[ci], ci, items, seg, time.time() - t_start, facts)
                    finally:
                        os._exit(0)
                kids.append(pid)
                print("[%s s%d] N=%d life %.0fs (%.0f tok/s seg)" % (arm, seed, model.t, time.time() - t_start,
                                                                     (ckpts[ci] - (ckpts[ci - 1] if ci else 0)) / seg),
                      flush=True)
                ci += 1
                seg_t = time.time()
                if ci == len(ckpts):
                    break
        if ci == len(ckpts):
            break
    for p in kids:
        os.waitpid(p, 0)
    print("[%s s%d] done %.0fs" % (arm, seed, time.time() - t_start), flush=True)


def cmd_base(seed, max_n, ckpts):
    from brain.experiments.valence2.baselines import Baselines
    sd = SeedData(seed)
    items = probes.load(items_path(seed))["items"]
    dev_arts = articles(sd.dev, sd.dev_starts)
    test_arts = articles(sd.test, sd.test_starts)
    d = raw_dir(seed, "baselines")
    facts, toks, starts = life_of(sd, seed)
    Vtot = sd.V + probes.INV0 + facts["n_inv"]
    for ci, N in enumerate([c for c in ckpts if c <= max_n]):
        t0 = time.time()
        pre = prefix_articles(toks, starts, N)
        bl = Baselines(sd, pre, dev_arts, seed, Vtot=Vtot)
        sc = bl.score(test_arts)
        rec = {"N": N, "host": socket.gethostname(), "dev": {"B0": bl.dev0, "B1": bl.dev1, "B2": bl.dev2},
               "tuned": {"kn_scale": bl.s, "D3": list(bl.D3), "D2": list(bl.D2), "cache_lambda": bl.lam,
                         "class_mu": bl.mu, "n_classes": int(bl.K)}, "bytes": bl.bytes}
        nonunk = sd.test != 0
        for k, v in sc.items():
            np.save(os.path.join(d, "nll_%s_%d.npy" % (k, N)), v.astype(np.float32))
            rec[k] = {"test_nll": float(v.mean()), "test_nll_nonunk": float(v[nonunk].mean())}
        rec["g2_words"] = probes.baseline_word_probe(bl, items[ci])
        if N >= 500_000:
            rec["facts_B1"] = probes.baseline_fact_probe(bl.fact_scores, facts, sd)
        rec["wall_s"] = time.time() - t0
        with open(os.path.join(d, "ck_%d.json" % N), "w") as f:
            json.dump(rec, f)
        print("[base s%d] N=%d B0 %.3f B1 %.3f B2 %.3f  (%.0fs)" % (seed, N, rec["B0"]["test_nll"],
              rec["B1"]["test_nll"], rec["B2"]["test_nll"], rec["wall_s"]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arm", default="full")
    ap.add_argument("--max-n", type=int, default=4_000_000)
    a = ap.parse_args()
    if a.cmd == "prep":
        cmd_prep(a.seed)
    elif a.cmd == "arm":
        cmd_arm(a.seed, a.arm, a.max_n, list(probes.CKPTS))
    elif a.cmd == "base":
        cmd_base(a.seed, a.max_n, list(probes.CKPTS))
    else:
        sys.exit("unknown cmd")
