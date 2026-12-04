# Capability: Memory selection (pattern completion and separation)
# Record: brain/research/2026-12-04-raw-rank-pretrained-speaker.md (pre-stated read)
# Expected-fail: partly: near-duplicate separation and a self/other tag are MISSING (PREREQUISITES.md); a combination
#   of two existing switches, report-only (no default)
"""The life's own night-N battery on a finished life's trunk home in arms INTACT / RAW (Brain(rank="raw")) / A0
(consolidated-off) / RAWA0 (both), scored as RVT Stage A. Host-side measurement.

    python -m brain.experiments.rawrank_probe --life <life .json.json> --home <homes>/trunk --out <file.json>
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile

ARMS = {"INTACT": (None, "intact"), "RAW": ("raw", "intact"), "A0": (None, "consolidated-off"),
        "RAWA0": ("raw", "consolidated-off")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--life", required=True)
    ap.add_argument("--home", required=True)
    ap.add_argument("--banked-c", default=None, help="echo_ccost result whose consolidated-off rows A0 must reproduce")
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from brain import clock
    from brain.cortex import Cortex, resolve_model
    from brain.eval import life as L
    from brain.experiments.frame_op_fetch import score
    res = json.load(open(a.life))
    L.use_split(res.get("split", "dev"))
    night = max(n["night"] for n in res["nights"] if n.get("line", "trunk") == "trunk")
    base_kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in res["brain_kw"].items()}
    cortex = Cortex(model_path=resolve_model(a.model), device=a.device)
    qs = L.battery(res["seed"], night, res["ledger"])
    banked = next(p for p in res["probes"] if p["night"] == night and p["arm"] == "intact" and p.get("line", "trunk") == "trunk")
    bc = None
    if a.banked_c and os.path.exists(a.banked_c):
        bc = json.load(open(a.banked_c))["arms"].get("consolidated-off", {}).get("rows")
    out = {"life": a.life, "home": a.home, "night": night, "seed": res["seed"], "host": os.uname().nodename,
           "device": a.device, "precision": cortex.strategy, "arms": {}}
    for arm, (rank, parm) in ARMS.items():
        kw = {**base_kw, **({"rank": rank} if rank else {})}
        sim = L.SimClock()
        clock.set(sim.now)
        work = tempfile.mkdtemp(prefix=f"rawrank_{arm}_", dir=os.path.dirname(os.path.abspath(a.home)))
        try:
            p = L.probe(a.home, cortex, night, (parm,), qs, res["ledger"], sim, res["seed"], kw, work)[0]
        finally:
            clock.set(None)
        rows = p["rows"]
        rec = {"rank": rank, "probe_arm": parm, "summary": p["summary"], "rows": rows, **score(rows, res["ledger"]),
               "right_episode": sum(bool(r.get("right_episode")) for r in rows if r["kind"] in ("H", "rotating"))}
        ref = banked["rows"] if arm == "INTACT" else bc if arm == "A0" else None
        if ref is not None:
            rec["rows_equal_banked"] = [sum(x.get("brain") == y.get("brain") for x, y in zip(rows, ref)), len(ref)]
        out["arms"][arm] = rec
        s, c = p["summary"], rec["content"]
        print(f"s{res['seed']} {arm:6} content {c['content']}/{c['n']} listener_told {rec['listener_told']}/{rec['n_told']} "
              f"direct {s['direct_right']}/{s['direct_n']} right_ep {rec['right_episode']} open_intr {s['open_intrusions']}/"
              f"{s['open_n']} never_false {s['never_false']} invented {s['never_invented']} collapse {s['collapse']} "
              f"abstain {rec['abstain_direct']}/{rec['abstain_all']} =banked {rec.get('rows_equal_banked', '-')}", flush=True)
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
