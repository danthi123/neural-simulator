# Capability: Lifelong learning
# Record: brain/research/2026-12-17-update-wall-research-round.md (r1_math2 co-reference chains, 12-23 EXPLORE round)
# Expected-fail: KILL before any life if G2 fails (a link from a D/H/small-talk telling to a told H or D episode) or G1 fails
#   (an update not linked to its old trace on some seed); a KILL is a verdict on this detector, not on supersession
"""r1_math2 Step 0 (minutes; the cortex reads only, no nights, no replies): does the co-reference detector
(hippocampus.corefer_links) link the life-weekly UPDATE tellings to the trace they supersede, and nothing else?

Same schedule as supersede_step0 (life_weekly day-1 + day-2 tellings in order, a fresh Brain, plain Hippocampus.store).
Before each telling is stored, corefer_links reads it against the stored episodes (z0, q as given). Reported per seed:
  G1: each update (u_car -> volvo, u_job -> admin, u_city -> u_city:old): the links it made and whether the old trace is one;
  G2: every link made by a telling that is NOT an update, and whether its target is a told H or D fact (G2 needs none);
  link rates (updates linked / updates; non-update tellings with any link / non-update tellings), plus the per-update
  candidate tokens (z, runner-up z, cosine) so a miss can be read.
Caveats: the telling is read alone (no assistant reply, unslept cortex), as supersede_step0.

    python -m brain.experiments.corefer_step0 --seeds 42 --model 1.5b --device cuda --out _scratch_ll/step0/s42 [--q 0.5 --z0 2.0]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

import torch

from brain.brain import Brain
from brain.experiments.supersede_step0 import schedule
from brain.hippocampus import corefer_links


@torch.no_grad()
def measure(seed: int, cortex, home: str, split: str, z0: float, q: float) -> dict:
    told, upd, dh = schedule(seed, split)
    upd_new = {n: o for n, o in upd}
    kind_of = {item: kind for _, kind, item, _ in told if item}
    shutil.rmtree(home, ignore_errors=True)
    b = Brain(home, cortex=cortex, **{"sleep_on_restart": False, "sleep_seed": seed, "inquiry": None})
    rows = []
    try:
        h = b.hippocampus
        n0 = len(h.episodes)
        for k, (day, kind, item, text) in enumerate(told):
            links, rec = corefer_links(b.cortex, b.base, f"User: {text}\n\n", h.episodes, z0, q)
            tgt = [{"idx": lk["idx"], "item": told[lk["idx"] - n0][2] or told[lk["idx"] - n0][1],
                    "token": lk["token"], "z": lk["z"], "z2": lk["z2"]} for lk in links if lk["idx"] >= n0]
            rows.append({"k": k, "day": day, "kind": kind, "item": item, "text": text, "n_cand": rec["n_cand"],
                         "n_content": rec["n_content"], "links": tgt, "cands": rec["cands"]})
            h.store(b.cortex, b.base, text, speaker="User")   # plain write: the stored change does not depend on links
    finally:
        b.release()
    ups = [r for r in rows if r["item"] in upd_new]
    non = [r for r in rows if r["item"] not in upd_new]
    g1 = {r["item"]: {"old": upd_new[r["item"]], "linked_old": any(l["item"] == upd_new[r["item"]] for l in r["links"]),
                      "links": r["links"], "cands": r["cands"]} for r in ups}
    g2 = [{"from": r["item"] or r["kind"], "text": r["text"], "links": r["links"]} for r in non if r["links"]]
    return {"seed": seed, "split": split, "z0": z0, "q": q, "n_told": len(told), "G1": g1,
            "G1_pass": all(v["linked_old"] for v in g1.values()),
            "G2_links_from_non_updates": g2, "G2_pass": not g2,
            "rate_updates_linked": f"{sum(bool(r['links']) for r in ups)}/{len(ups)}",
            "rate_non_updates_with_link": f"{sum(bool(r['links']) for r in non)}/{len(non)}", "writes": rows}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m brain.experiments.corefer_step0")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--split", default="dev", choices=("dev", "test2"))
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--z0", type=float, default=2.0)
    ap.add_argument("--q", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--homes", default="brain_data/_corefer_step0")
    a = ap.parse_args(argv)
    from brain.cortex import Cortex, resolve_model
    cortex = Cortex(model_path=resolve_model(a.model), device=a.device)
    per = []
    for s in a.seeds.split(","):
        r = measure(int(s), cortex, os.path.join(a.homes, f"s{s}"), a.split, a.z0, a.q)
        per.append(r)
        print(f"seed {s} {a.split}: G1 {'PASS' if r['G1_pass'] else 'FAIL'} "
              + ", ".join(f"{k}->{v['old']}:{v['linked_old']}" for k, v in r["G1"].items())
              + f" | G2 {'PASS' if r['G2_pass'] else 'FAIL'} ({len(r['G2_links_from_non_updates'])} link-making non-updates)"
              + f" | updates linked {r['rate_updates_linked']}, non-updates with a link {r['rate_non_updates_with_link']}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(f"{a.out}.json", "w") as fh:
        json.dump({"test": "corefer_step0", "z0": a.z0, "q": a.q, "per_seed": per}, fh, indent=1)
    print(f"wrote {a.out}.json")


if __name__ == "__main__":
    main()
