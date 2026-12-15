# Capability: Episodic recall
# Record: brain/research/2026-12-15-rmr-gate-0a-result.md (B* top-8 holds the asked fact on 47/96 reworded questions);
#         S_all key: results/2026-11-03-meaning-selection*.md, commits 569ba67d4, 5fa125156 (right first 168/217 vs S0 90)
"""SB* EXPLORE (12-15, dev homes s200-205 ONLY; exploratory, no bar, no verdict): B*'s licence over S_all candidates.

The two halves exist and were never joined: S_all (all-layer matrix-delta key) ranks the right episode first on
rewordings but its familiarity bar cannot decide WHETHER to recall; B*'s rho decides whether, but over the raw-S0 top K,
which misses the asked fact on half the reworded questions. This read records, per row, the S_all top-K candidates
with their S_all similarity AND B*'s per-candidate rho (recollection's own arithmetic, unchanged), on the own store
and on the partner store (null), for the same rows as rmr_reads (battery, P', Tp, Ta, weekly U). Analysis is offline.

Read-only: the home is copied, the Brain's hippocampus is never changed (a shallow copy is re-classed to
KeyedHippocampus(key="S_all") holding the same episode list); store and RNG hashes are checked as in rmr_reads.
Held-out homes s206-211 are NOT read here (kept for any registered step).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import socket
import tempfile
import time
import traceback

from brain.experiments import rmr_reads as RR

DEV = (200, 201, 202, 203, 204, 205)
RESULTS = os.path.join(RR.ROOT, "brain", "experiments", "results", "sb_explore")


def sall_view(h):
    """A shallow copy of hippocampus h keyed by S_all (same episodes list object, same GAIN); h is untouched."""
    from brain.hippocampus_keys import KeyedHippocampus
    v = copy.copy(h)
    v.__class__ = KeyedHippocampus
    v.key_name, v.plastic, v.learned = "S_all", None, None
    return v


def cands_with_sims(h, live_cortex, raw_cortex, base, cue, exclude=()):
    """recollection.bstar's candidate loop over h's top K by h.similarities, recording (j, sim, rho)."""
    import torch
    from brain import recollection as RC
    if not h.episodes:
        return []
    with torch.no_grad():
        sims = h.similarities(live_cortex, base, cue)
        ex = set(exclude)
        order = [j for j in torch.argsort(sims, descending=True).tolist() if j not in ex][:RC.K]
        out = []
        for j in order:
            st = raw_cortex.add_delta(base, h.episodes[j].delta, h.GAIN)
            ids, lp = RC._greedy(raw_cortex, st, cue)
            lpq = lp / len(ids) if ids else -math.inf
            rho = (lpq * len(ids) - RC._lp(raw_cortex, base, f"User: {cue}\n\nAssistant:", ids)) / len(ids) \
                if ids else -math.inf
            out.append([j, float(sims[j]), rho])
    return out


def read_row(b, text, null_h=None):
    sk = RR.skip_of(b)
    own = sall_view(b.hippocampus)
    r = {"sall": cands_with_sims(own, b.cortex, b.raw_cortex, b.base, text, sk),
         "texts": None}
    r["texts"] = [b.hippocampus.episodes[j].text[:80] for j, _, _ in r["sall"]]
    if null_h is not None:
        nv = sall_view(null_h)
        nsk = tuple(i for i, e in enumerate(null_h.episodes) if e.permanent) if b.recall_skip_permanent else ()
        n = cands_with_sims(nv, b.cortex, b.raw_cortex, b.base, text, nsk)
        r["null"] = {"sall": n, "texts": [null_h.episodes[j].text[:80] for j, _, _ in n]}
    return r


def run(home, partner, cortex, workdir, log=print) -> dict:
    from brain import clock
    from brain.brain import Brain
    from brain.experiments.ermr_0b import free_gpu
    t0 = time.time()
    mat = RR.home_rows(home)
    seed = mat["seed"]
    assert seed in DEV, f"sb_explore reads dev homes only {DEV}, not s{seed}"
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in mat["brain_kw"].items()}
    meta = json.load(open(os.path.join(home, "meta.json")))
    out = {"kind": "sb_explore", "home": os.path.abspath(home), "partner": os.path.abspath(partner), "seed": seed,
           "host": socket.gethostname(), "device": str(getattr(cortex, "device", "")),
           "model": getattr(cortex, "model_name", None), "errors": [], "ok": False}
    os.makedirs(workdir, exist_ok=True)
    work = tempfile.mkdtemp(prefix=f"sb_s{seed}_", dir=workdir)
    cp = os.path.join(work, "h")
    shutil.copytree(home, cp)
    b = None
    try:
        peps = RR.load_store(partner)
        clock.set(lambda: meta["last_sleep"])
        b = Brain(cp, cortex=cortex, sleep_on_restart=False, lock=False, **kw)
        eps = b.hippocampus.episodes
        out["eps_match"] = [e.text for e in eps] == list(mat["ep_text"])
        nh = RR.null_hippocampus(b, peps)
        s0, r0 = RR.store_hash(b), RR.rng_hash()
        cache, recs = {}, []
        for r in mat["rows"]:
            want_null = r["cls"] in RR.NULL_CLASSES or (r["cls"] == "B" and r["kind"] in RR.NULL_BATTERY_KINDS)
            key = (r["text"], want_null)
            if key not in cache:
                cache[key] = read_row(b, r["text"], nh if want_null else None)
            recs.append({**r, **cache[key]})
            x = recs[-1]
            top = x["sall"][0] if x["sall"] else [None, float("nan"), float("nan")]
            log(f"s{seed} {r['cls']:3} {r.get('kind', ''):12} top sim {top[1]:.3f} rho {top[2]:.3f} | {r['text'][:50]!r}")
        out["rows"] = recs
        out["checks"] = {"store_equal": RR.store_hash(b) == s0, "rng_equal": RR.rng_hash() == r0,
                         "eps_match": out["eps_match"]}
        out["ok"] = all(out["checks"].values())
    except Exception:
        out["errors"].append(traceback.format_exc())
    finally:
        out["seconds"] = round(time.time() - t0, 1)
        if b is not None:
            b.release()
        b = None
        free_gpu()
        clock.set(None)
        shutil.rmtree(work, ignore_errors=True)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--model", default="1.5b")
    p.add_argument("--device", default="cuda")
    p.add_argument("--workdir", default=os.path.join(RR.ROOT, "_scratch", "sb_explore"))
    a = p.parse_args(argv)
    home = RR.home_of(a.seed)
    partner = RR.home_of(DEV[(DEV.index(a.seed) + 1) % len(DEV)] if a.seed != 205 else 206)
    assert home and partner, (home, partner)
    cortex = RR._load_cortex(a.model, a.device)
    out = run(home, partner, cortex, a.workdir)
    os.makedirs(RESULTS, exist_ok=True)
    RR._write(out, os.path.join(RESULTS, f"s{a.seed}.json"))
    print(f"wrote s{a.seed} ok {out['ok']} errors {len(out['errors'])} ({out['seconds']}s)")


if __name__ == "__main__":
    main()
