# Capability: Episodic recall
# Record: brain/research/2026-12-03-echo-lesion-split.md (the cost of consolidated_off, measured before any design)
# Expected-fail: none (a measurement). consolidated_off removes what sleep wrote; hippocampus-off recall then falls to
#   the pretrained floor by construction, so only the hippocampus-on arms are read.
"""The night-N morning battery (brain/eval/life.probe, the life's own code) on a finished life's trunk home, arms intact
and consolidated-off (plus the life's banked intact rows for a reproduction check). Host-side measurement only.

    python -m brain.experiments.echo_ccost --life <life .json.json> --home <homes>/trunk --out <file.json>
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--life", required=True)
    ap.add_argument("--home", required=True, help="the trunk home after the last night")
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--arms", default="intact,consolidated-off")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from brain import clock
    from brain.cortex import Cortex, resolve_model
    from brain.eval import life as L
    res = json.load(open(a.life))
    night = max(n["night"] for n in res["nights"] if n.get("line", "trunk") == "trunk")
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in res["brain_kw"].items()}
    cortex = Cortex(model_path=resolve_model(a.model), device=a.device)
    sim = L.SimClock()
    clock.set(sim.now)
    qs = L.battery(res["seed"], night, res["ledger"])
    work = tempfile.mkdtemp(prefix="ccost_", dir=os.path.dirname(os.path.abspath(a.home)))
    out = {"life": a.life, "home": a.home, "night": night, "seed": res["seed"], "device": a.device, "arms": {}}
    for p in L.probe(a.home, cortex, night, tuple(a.arms.split(",")), qs, res["ledger"], sim, res["seed"], kw, work):
        out["arms"][p["arm"]] = {"summary": p["summary"], "rows": p["rows"]}
        print(f"s{res['seed']} n{night} {p['arm']:17} {p['summary']}", flush=True)
    banked = next((p for p in res["probes"] if p["night"] == night and p["arm"] == "intact"
                   and p.get("line", "trunk") == "trunk"), None)
    if banked and "intact" in out["arms"]:
        mine = out["arms"]["intact"]["rows"]
        out["intact_matches_banked"] = [sum(x.get("brain") == y.get("brain") for x, y in zip(mine, banked["rows"])),
                                        len(banked["rows"])]
        print(f"intact rows equal to the banked n{night} intact rows: {out['intact_matches_banked']}")
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
