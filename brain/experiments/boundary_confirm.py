# Capability: Language
# Record: brain/research/2026-12-04-recollection-boundary-confirm-prereg.md (gates G1 / G2, pre-stated CONFIRMED / FAIL)
# Expected-fail: partly: a self/other tag is MISSING (PREREQUISITES.md); the switch routes, it stores nothing new
"""Recollection-boundary confirm: the n4 battery (life.probe) on a banked home with Brain(recollection_boundary=...) per arm.
Nothing stored changes (each arm probes a fresh copy of the home). Per-turn recollection log from hear()'s info.

    python -m brain.experiments.boundary_confirm --life <life .json.json> --home <home>/trunk --out <file.json> \
        [--arms OFF,GUARD,PLAIN,OWNER,SELFMON] [--equiv <EXPLORE bd_s*.json>]   (--equiv: gate G2, PLAIN vs the probe's BOUNDARY rows)
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile

ARMS = {"OFF": None, "GUARD": "guard", "PLAIN": "plain", "OWNER": "owner", "SELFMON": "selfmon", "OWNFILT": None}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--life", required=True)
    ap.add_argument("--home", required=True)
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--arms", default="OFF,GUARD,PLAIN")
    ap.add_argument("--equiv", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from brain import clock
    from brain.brain import Brain
    from brain.cortex import Cortex, resolve_model
    from brain.eval import life as L
    from brain.experiments.frame_op_fetch import score
    res = json.load(open(a.life))
    L.use_split(res.get("split", "dev"))
    night = max(n["night"] for n in res["nights"] if n.get("line", "trunk") == "trunk")
    kw0 = {k: (tuple(v) if isinstance(v, list) else v) for k, v in res["brain_kw"].items()}
    cortex = Cortex(model_path=resolve_model(a.model), device=a.device)
    qs = L.battery(res["seed"], night, res["ledger"])
    out = {"life": a.life, "seed": res["seed"], "night": night, "host": os.uname().nodename, "arms": {}}
    o_hear = Brain.hear
    arms = ["PLAIN"] if a.equiv else a.arms.split(",")
    try:
        for arm in arms:
            log = []

            def hear(self, text, _log=log):
                reply, info = o_hear(self, text)
                _log.append({"q": text, "recollection": info.get("recollection"), "boundary": bool(info.get("boundary")),
                             "recalled": info.get("recalled"), **({"selfmon": info["selfmon"]} if "selfmon" in info else {})})
                return reply, info
            Brain.hear = hear
            sim = L.SimClock()
            clock.set(sim.now)
            work = tempfile.mkdtemp(prefix=f"bconf_{arm}_", dir=os.path.dirname(os.path.abspath(a.home)))
            try:
                kw = {**kw0, **({"recollection_boundary": ARMS[arm]} if ARMS[arm] else {})}
                if arm == "OWNFILT":   # 2026-12-08-owner-filtered-recall-prereg.md
                    kw = {**kw0, "owner_recall": "on"}
                p = L.probe(a.home, cortex, night, ("intact",), qs, res["ledger"], sim, res["seed"], kw, work)[0]
            finally:
                Brain.hear = o_hear
                clock.set(None)
            rows = p["rows"]
            rec = {"switch": ARMS[arm], "summary": p["summary"], "rows": rows, **score(rows, res["ledger"]), "log": log,
                   "boundary_turns": sum(x["boundary"] for x in log),
                   "selfmon_gated": sum(bool(x.get("selfmon", {}).get("gated")) for x in log),
                   "nova_ok": sum(bool(x.get("ok")) for x in rows if x.get("item") == "nova")}
            out["arms"][arm] = rec
            s = rec["summary"]
            print(f"s{res['seed']} {arm:6} content {rec['content']['content']}/{rec['content']['n']} listener_told "
                  f"{rec['listener_told']}/{rec['n_told']} nova {rec['nova_ok']} open_intr {s['open_intrusions']}/{s['open_n']} "
                  f"never_false {s['never_false']} abstain {rec['abstain_all']} boundary {rec['boundary_turns']} "
                  f"selfmon_gated {rec['selfmon_gated']}", flush=True)
        if a.equiv:
            ref = {x["you"]: x["brain"] for x in json.load(open(a.equiv))["arms"]["BOUNDARY"]["rows"]}
            same = sum(ref.get(x["you"]) == x["brain"] for x in out["arms"]["PLAIN"]["rows"])
            out["equiv"] = {"same": same, "n": len(ref), "pass": same >= len(ref) - 1}
            print(f"G2 equivalence: {same}/{len(ref)} identical replies -> {'PASS' if out['equiv']['pass'] else 'FAIL'}")
    finally:
        Brain.hear = o_hear
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
