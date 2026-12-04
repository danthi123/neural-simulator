# Capability: Memory selection (pattern completion and separation)
# Record: brain/research/2026-12-04-raw-rank-pretrained-speaker.md (skeptic: native right fetches gave no answer with
#   the slept synapses off, forced ones did)
# Expected-fail: none (a diagnostic; no switch, no default)
"""Native vs forced fetch, sequential vs fresh conversation, slept synapses off: the life's night-N battery on a trunk
home copy (life.probe, arm consolidated-off) in four arms: NAT (rank raw, native fetch), NATF (the same, each H / rotating
question asked from a fresh conversation state), FOR (each H / rotating question's source episode forced, gain 0.5, as
oracle_fetch F05), FORF (forced + fresh). Host-side measurement (class-level patches, this process).

    python -m brain.experiments.native_forced_diag --life <life .json.json> --home <homes>/trunk --out <file.json>
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile

ARMS = {"NAT": (False, False), "NATF": (False, True), "FOR": (True, False), "FORF": (True, True)}
GAIN = 0.5


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--life", required=True)
    ap.add_argument("--home", required=True)
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from brain import clock
    from brain.brain import Brain
    from brain.cortex import Cortex, resolve_model
    from brain.eval import life as L
    from brain.experiments.frame_op_fetch import score
    from brain.hippocampus import Hippocampus
    res = json.load(open(a.life))
    LB = L.use_split(res.get("split", "dev"))
    night = max(n["night"] for n in res["nights"] if n.get("line", "trunk") == "trunk")
    kw0 = {k: (tuple(v) if isinstance(v, list) else v) for k, v in res["brain_kw"].items()}
    cortex = Cortex(model_path=resolve_model(a.model), device=a.device)
    qs = L.battery(res["seed"], night, res["ledger"])
    forced_q = {q["text"]: LB.ALL[q["item"]] for q in qs if q["kind"] in ("H", "rotating")}
    o_recall, o_reinstate, o_hear = Hippocampus.recall, Hippocampus.reinstate, Brain.hear
    out = {"life": a.life, "seed": res["seed"], "night": night, "host": os.uname().nodename, "arms": {}}
    try:
        for arm, (forced, fresh) in ARMS.items():
            log = []
            Hippocampus.recall, Hippocampus.reinstate, Brain.hear = o_recall, o_reinstate, o_hear
            if forced:
                def recall(self, c_, base, cue, speaker="User", question=True, exclude=(), _log=log):
                    it = forced_q.get(cue)
                    if it is not None and self.enabled:
                        src = [e for e in self.episodes if L.episode_is_source(it, e.text)]
                        if src:
                            src[-1]._forced = True
                            _log.append({"q": cue, "forced": True})
                            return src[-1], 1.0
                    return o_recall(self, c_, base, cue, speaker, question, exclude)

                def reinstate(self, c_, state, ep):
                    if getattr(ep, "_forced", False):
                        ep._forced = False
                        return c_.add_delta(state, ep.delta, GAIN)
                    return o_reinstate(self, c_, state, ep)
                Hippocampus.recall, Hippocampus.reinstate = recall, reinstate
            if fresh:
                def hear(self, text, *args, **kwargs):
                    if text in forced_q:          # each told-fact question from a fresh conversation state
                        self.state = [x.clone() for x in self.base]
                        self._recent_replies = []
                    return o_hear(self, text, *args, **kwargs)
                Brain.hear = hear
            kw = {**kw0, **({} if forced else {"rank": "raw"})}
            sim = L.SimClock()
            clock.set(sim.now)
            work = tempfile.mkdtemp(prefix=f"nfd_{arm}_", dir=os.path.dirname(os.path.abspath(a.home)))
            try:
                p = L.probe(a.home, cortex, night, ("consolidated-off",), qs, res["ledger"], sim, res["seed"], kw, work)[0]
            finally:
                clock.set(None)
            rows = p["rows"]
            rec = {"forced": forced, "fresh": fresh, "summary": p["summary"], "rows": rows, **score(rows, res["ledger"]),
                   "right_episode": sum(bool(r.get("right_episode")) for r in rows if r["kind"] in ("H", "rotating")),
                   "n_forced": len(log)}
            out["arms"][arm] = rec
            s, c = p["summary"], rec["content"]
            print(f"s{res['seed']} {arm:5} content {c['content']}/{c['n']} listener_told {rec['listener_told']}/{rec['n_told']} "
                  f"right_ep {rec['right_episode']} abstain {rec['abstain_direct']} open_intr {s['open_intrusions']} "
                  f"forced {len(log)}", flush=True)
            for r in rows:
                if r["kind"] in ("H", "rotating"):
                    print(f"     {r['item']:10} {'R' if r.get('right_episode') else '-'} {(r.get('brain') or '')[:70]!r}", flush=True)
    finally:
        Hippocampus.recall, Hippocampus.reinstate, Brain.hear = o_recall, o_reinstate, o_hear
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
