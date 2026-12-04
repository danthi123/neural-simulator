# Capability: Episodic recall
# Record: brain/research/2026-12-03-oracle-fetch-gain.md (oracle fetch x reinstatement gain, pre-stated read)
# Expected-fail: partly: a self/other tag is MISSING (PREREQUISITES.md), so forced recall is expected to answer mostly in
#   the user's voice; a measurement only (no switch, no default).
"""Oracle fetch x reinstatement gain: the life's own night-N battery (life.probe, arm intact) on a finished life's trunk
home, with the hippocampus forced to fetch each H / rotating question's source episode and reinstate it at gain g.
Host-side measurement (class-level patches inside this process only).

    python -m brain.experiments.oracle_fetch --life <life .json.json> --home <homes>/trunk --out <file.json>
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile

ARMS = {"INTACT": None, "F05": 0.5, "F1": 1.0, "F2": 2.0, "F4": 4.0, "F8": 8.0, "F16": 16.0,
        # 12-04 wrong-fetch test (brain/research/2026-12-04-wrong-fetch-test.md): W05 = another told item's source episode at
        # the native gain (the next forced item in sorted order); N0 = no recall at all on the told questions
        "W05": ("wrong", 0.5), "N0": ("none", 0.0)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--life", required=True)
    ap.add_argument("--home", required=True)
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from brain import clock
    from brain.cortex import Cortex, resolve_model
    from brain.eval import life as L
    from brain.eval import life_bank as LB
    from brain.experiments.frame_bind_probe import content
    from brain.hippocampus import Hippocampus
    res = json.load(open(a.life))
    night = max(n["night"] for n in res["nights"] if n.get("line", "trunk") == "trunk")
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in res["brain_kw"].items()}
    cortex = Cortex(model_path=resolve_model(a.model), device=a.device)
    qs = L.battery(res["seed"], night, res["ledger"])
    forced_q = {q["text"]: LB.ALL[q["item"]] for q in qs if q["kind"] in ("H", "rotating")}
    order = sorted({it.id for it in forced_q.values()})
    banked = next(p for p in res["probes"] if p["night"] == night and p["arm"] == "intact" and p.get("line", "trunk") == "trunk")
    orig_recall, orig_reinstate = Hippocampus.recall, Hippocampus.reinstate
    out = {"life": a.life, "home": a.home, "night": night, "seed": res["seed"], "device": a.device,
           "host": os.uname().nodename, "arms": {}}
    try:
        for arm in a.arms.split(","):
            g = ARMS[arm]
            mode = "right"
            if isinstance(g, tuple):
                mode, g = g
            forced_log = []
            if g is None:
                Hippocampus.recall, Hippocampus.reinstate = orig_recall, orig_reinstate
            else:
                def recall(self, cortex_, base, cue_text, speaker="User", question=True, exclude=(), _g=g, _log=forced_log,
                           _mode=mode):
                    it = forced_q.get(cue_text)
                    if it is not None and self.enabled:
                        if _mode == "none":
                            _log.append({"q": cue_text, "found": True, "none": True})
                            return None, 0.0
                        if _mode == "wrong":
                            j = order[(order.index(it.id) + 1) % len(order)]
                            it = LB.ALL[j]
                        src = [e for e in self.episodes if L.episode_is_source(it, e.text)]
                        _log.append({"q": cue_text, "found": bool(src), "native_gain": float(self.GAIN)})
                        if src:
                            ep = src[-1]
                            ep._forced_gain = _g
                            return ep, 1.0
                    return orig_recall(self, cortex_, base, cue_text, speaker, question, exclude)

                def reinstate(self, cortex_, state, ep):
                    fg = getattr(ep, "_forced_gain", None)
                    if fg is None:
                        return orig_reinstate(self, cortex_, state, ep)
                    ep._forced_gain = None
                    forced_log.append({"applied_gain": fg})
                    return cortex_.add_delta(state, ep.delta, fg)
                Hippocampus.recall, Hippocampus.reinstate = recall, reinstate
            sim = L.SimClock()
            clock.set(sim.now)
            work = tempfile.mkdtemp(prefix=f"ofetch_{arm}_", dir=os.path.dirname(os.path.abspath(a.home)))
            try:
                p = L.probe(a.home, cortex, night, ("intact",), qs, res["ledger"], sim, res["seed"], kw, work)[0]
            finally:
                clock.set(None)
            rows = p["rows"]
            c = content(rows, res["ledger"])
            rec = {"summary": p["summary"], "content": c, "rows": rows, "forced": forced_log, "gain": g,
                   "right_episode": sum(bool(r.get("right_episode")) for r in rows if r["kind"] in ("H", "rotating"))}
            if arm == "INTACT":
                out["intact_matches_banked"] = [sum(x.get("brain") == y.get("brain") for x, y in zip(rows, banked["rows"])),
                                                len(banked["rows"])]
            out["arms"][arm] = rec
            s = p["summary"]
            print(f"s{res['seed']} {arm:6} content {c['content']}/{c['n']} listener {c['listener']} direct {s['direct_right']}/"
                  f"{s['direct_n']} right_ep {rec['right_episode']} open_intr {s['open_intrusions']}/{s['open_n']} "
                  f"never_false {s['never_false']} collapse {s['collapse']} forced {sum(f.get('found', False) for f in forced_log)}/"
                  f"{sum('found' in f for f in forced_log)} applied gains {sorted({f['applied_gain'] for f in forced_log if 'applied_gain' in f})} "
                  f"native {sorted({f['native_gain'] for f in forced_log if 'native_gain' in f})}", flush=True)
    finally:
        Hippocampus.recall, Hippocampus.reinstate = orig_recall, orig_reinstate
    print(f"INTACT rows == banked: {out.get('intact_matches_banked')}")
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
