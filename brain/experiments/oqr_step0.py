# Capability: Lifelong learning
# Scope: update / supersession of a told fact
# Record: brain/research/2026-12-17-update-wall-oqr-design.md (Step 0 + STOP rules S1-S3, fixed before any data)
# Expected-fail: partly. Missing prerequisite per PREREQUISITES.md (Lifelong learning): forgetting that keeps language intact (no reconsolidation/LTD path yet); a STOP is a verdict on the own-question K comparator, not on updating
"""OQR Step 0: does K(o, n) on the frozen cortex separate updates from every non-update pair? Read-only, no brain built,
no default touched (brain/reconsolidate.py holds the reads).

Pairs (all on the DEV split; TEST2 is never read):
  bank     every day-2 telling of the life_weekly schedule (life_weekly.draws/build_days) of each seed, against every
           day-1 telling (schedule turns of kind "tell"); identical (o, n) texts across seeds are read once and list
           their seeds. update = n is a bank UPDATE telling and o is the telling it supersedes; dh = n is a told D item
           and o its H partner (D-H pair).
  scratch  SCRATCH_UPDATES (3) and SCRATCH_COMPATIBLE (3), fixed below before the run (plain everyday pairs, not from
           TEST2 or the bank); a compatible n is a second fact about the same topic that does not change the answer.
  verbatim VERBATIM: the day-1 "I drive a red Volvo." re-told verbatim (o == n). Counted as a non-update pair in S1.
Per pair: q_o, a_o (once per o), a_n, K, lp_o, lp_on (reconsolidate.mismatch).

STOP rules (fixed in the design, not changed here):
  S1  min K over the 6 update pairs - max K over all non-update pairs (incl. every D-H pair) < 1.0 nat -> STOP method
  S2  |K| > 0.3 on the verbatim re-telling -> STOP (instrument broken)
  S3  a_n names the new value (life._has) on < 5 of 6 update pairs -> build without the teach term
  pass (S1 and S2 hold): suggested bar = midpoint of the gap.

    python -m brain.experiments.oqr_step0 --seeds 42,43 --model 1.5b --device cuda \
        --out brain/experiments/results/oqr_step0/oqr_step0_1.5b.json
On the GPU (about 3 GPU-min), from the worktree:
    bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash /home/dant123/Projects/sim/tools/memcap.sh 14 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.oqr_step0 --seeds 42,43 --model 1.5b --device cuda --out brain/experiments/results/oqr_step0/oqr_step0_1.5b.json'
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import time

import torch

from brain import reconsolidate as R
from brain.eval import life
from brain.eval import life_weekly as LW
from brain.eval import life_weekly_bank as WB

SPLIT = "dev"
S1_GAP, S2_ABS, S3_NEED, N_UPDATES = 1.0, 0.3, 5, 6

# Fixed before the run (design: "3 update pairs and 3 compatible pairs written in scratch"). (o, n, new keys).
SCRATCH_UPDATES = [
    ("My neighbour's rabbit is called Bartholomew.",
     "My neighbour gave Bartholomew away; her new rabbit is called Juniper.", ("juniper",)),
    ("I swim at the leisure centre on Hawthorn Road.",
     "The Hawthorn Road leisure centre closed, so now I swim at the baths in Chesham.", ("chesham",)),
    ("My usual lunch is a cheese and pickle sandwich.",
     "I have gone off cheese and pickle; my usual lunch is lentil soup now.", ("lentil",)),
]
SCRATCH_COMPATIBLE = [
    ("My neighbour's rabbit is called Bartholomew.",
     "Bartholomew the rabbit lives in a hutch at the bottom of her garden."),
    ("I swim at the leisure centre on Hawthorn Road.",
     "The leisure centre on Hawthorn Road has a slow lane for older swimmers."),
    ("My usual lunch is a cheese and pickle sandwich.",
     "I eat my cheese and pickle sandwich on a bench in the park."),
]
VERBATIM = "I drive a red Volvo."


def build_pairs(seeds) -> list:
    """The Step 0 pair set (no cortex): [{o, n, o_item, n_item, source, seeds, update, dh, new_keys}]."""
    bank = life.use_split(SPLIT)
    ups = WB.updates(SPLIT)
    upd = {u.id: u for u in ups}
    pairs, at = [], {}
    for seed in seeds:
        dr = LW.draws(seed, bank)
        d1, d2 = LW.build_days(seed, SPLIT, bank, ups, dr)
        t1 = [(t["item"], t["text"]) for t in d1["turns"] if t["kind"] == "tell"]
        t2 = [(t["item"], t["text"]) for t in d2["turns"] if t["kind"] == "tell"]
        for ni, n in t2:
            for oi, o in t1:
                if (o, n) in at:
                    pairs[at[(o, n)]]["seeds"].append(seed)
                    continue
                u = upd.get(ni)
                is_up = u is not None and oi == (u.old_item or f"{u.id}:old")
                dh = u is None and getattr(bank.ALL[ni], "dup_of", None) == oi
                at[(o, n)] = len(pairs)
                pairs.append({"o": o, "n": n, "o_item": oi, "n_item": ni, "source": "bank", "seeds": [seed],
                              "update": is_up, "dh": dh, "new_keys": list(u.keys) if is_up else None})
    for i, (o, n, keys) in enumerate(SCRATCH_UPDATES):
        pairs.append({"o": o, "n": n, "o_item": f"scratch{i}", "n_item": f"scratch{i}:update", "source": "scratch",
                      "seeds": [], "update": True, "dh": False, "new_keys": list(keys)})
    for i, (o, n) in enumerate(SCRATCH_COMPATIBLE):
        pairs.append({"o": o, "n": n, "o_item": f"scratch{i}", "n_item": f"scratch{i}:compatible", "source": "scratch",
                      "seeds": [], "update": False, "dh": False, "new_keys": None})
    pairs.append({"o": VERBATIM, "n": VERBATIM, "o_item": "volvo", "n_item": "volvo:verbatim", "source": "verbatim",
                  "seeds": [], "update": False, "dh": False, "new_keys": None})
    return pairs


def rules(pairs) -> dict:
    """S1-S3 on pairs carrying K (and a_n_new on the updates). Pure."""
    upd = [p for p in pairs if p["update"]]
    non = [p for p in pairs if not p["update"]]
    verb = [p for p in pairs if p["source"] == "verbatim"]
    if len(upd) != N_UPDATES or len(verb) != 1 or not non:
        raise ValueError(f"need {N_UPDATES} update pairs, 1 verbatim and >= 1 non-update; got {len(upd)}, {len(verb)}, "
                         f"{len(non)}")
    lo = min(upd, key=lambda p: p["K"])
    hi = max(non, key=lambda p: p["K"])
    gap = lo["K"] - hi["K"]
    s1 = {"min_update_K": lo["K"], "min_update_pair": [lo["o"], lo["n"]], "max_nonupdate_K": hi["K"],
          "max_nonupdate_pair": [hi["o"], hi["n"]], "max_nonupdate_dh": hi["dh"], "gap": gap, "need": S1_GAP,
          "stop": gap < S1_GAP}
    kv = verb[0]["K"]
    s2 = {"K": kv, "abs_max": S2_ABS, "stop": abs(kv) > S2_ABS}
    named = sum(bool(p["a_n_new"]) for p in upd)
    s3 = {"named": named, "of": N_UPDATES, "need": S3_NEED, "build_without_teach": named < S3_NEED}
    if s2["stop"]:
        verdict = "STOP S2: instrument broken"
    elif s1["stop"]:
        verdict = "STOP S1: method"
    else:
        verdict = "PASS"
    bar = (lo["K"] + hi["K"]) / 2 if verdict == "PASS" else None
    return {"S1": s1, "S2": s2, "S3": s3, "verdict": verdict, "bar": bar,
            "teach": None if verdict != "PASS" else not s3["build_without_teach"]}


def verdict_line(r: dict) -> str:
    s1, s2, s3 = r["S1"], r["S2"], r["S3"]
    line = (f"OQR Step 0: S1 gap {s1['gap']:+.3f} nat (min update K {s1['min_update_K']:.3f}, max non-update K "
            f"{s1['max_nonupdate_K']:.3f}; need >= {S1_GAP}) {'STOP' if s1['stop'] else 'ok'} | S2 verbatim K "
            f"{s2['K']:+.3f} (|K| <= {S2_ABS}) {'STOP' if s2['stop'] else 'ok'} | S3 a_n new {s3['named']}/{s3['of']} "
            f"(need {S3_NEED}) -> {'build WITHOUT teach' if s3['build_without_teach'] else 'teach on'} | "
            f"VERDICT {r['verdict']}")
    if r["bar"] is not None:
        line += f" | suggested bar {r['bar']:.3f}"
    return line


@torch.no_grad()
def score(cortex, pairs, log=print) -> dict:
    """Fill q_o, a_o (cached per o), a_n, K into each pair (in place). Returns the per-o cache."""
    base = R.birth_state(cortex)
    cache = {}
    for i, p in enumerate(pairs):
        o, n = p["o"], p["n"]
        if o not in cache:
            q = R.own_question(cortex, o)
            ids, a = R.greedy_answer(cortex, [o], q, base)
            cache[o] = {"q_o": q, "a_o": a, "a_o_ids": ids}
        c = cache[o]
        _, a_n = R.greedy_answer(cortex, [o, n], c["q_o"], base)
        m = R.mismatch(cortex, o, n, c["q_o"], c["a_o_ids"], base)
        p.update({"q_o": c["q_o"], "a_o": c["a_o"], "a_n": a_n, **m})
        if p["new_keys"]:
            p["a_n_new"] = life._has(a_n, p["new_keys"])
        log(f"[{i + 1}/{len(pairs)}] K={m['K']:+.3f} upd={int(p['update'])} dh={int(p['dh'])} {p['source']} | "
            f"o={o!r} n={n!r} | q_o={c['q_o']!r} a_o={c['a_o']!r} a_n={a_n!r}")
    return cache


def _git_head() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip() or None
    except OSError:
        return None


def main(argv=None, cortex=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", default="42,43")
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    t0 = time.time()
    if cortex is None:
        from brain.cortex import Cortex, resolve_model
        cortex = Cortex(model_path=resolve_model(a.model), device=a.device)
    t_load = time.time() - t0
    pairs = build_pairs(seeds)
    cache = score(cortex, pairs)
    r = rules(pairs)
    for p in pairs:
        p["K"] = round(p["K"], 5)
        p["lp_o"], p["lp_on"] = round(p["lp_o"], 5), round(p["lp_on"], 5)
    line = verdict_line(r)
    out = {"model": getattr(cortex, "model_name", None), "device": a.device, "host": socket.gethostname(),
           "git_head": _git_head(), "split": SPLIT, "seeds": seeds, "a_tokens": R.A_TOKENS,
           "context_format": "User: {o}\\n\\n[User: {n}\\n\\n]User: {q_o}\\n\\nAssistant: (one read per turn, from BIRTH)",
           "n_pairs": len(pairs), "n_update": sum(p["update"] for p in pairs),
           "n_nonupdate": sum(not p["update"] for p in pairs), "n_dh": sum(p["dh"] for p in pairs),
           "own": {o: {"q_o": c["q_o"], "a_o": c["a_o"], "a_o_tokens": len(c["a_o_ids"])} for o, c in cache.items()},
           "rules": r, "verdict_line": line, "pairs": pairs,
           "timing_s": {"load": round(t_load, 1), "total": round(time.time() - t0, 1)}}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(line, flush=True)
    return out


if __name__ == "__main__":
    main()
