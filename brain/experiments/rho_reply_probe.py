# Capability: Memory selection (pattern completion and separation)
# Record: brain/research/2026-12-04-rho-confirm-prereg.md (reply-level step, pre-stated)
# Expected-fail: partly: a self/other tag and near-duplicate separation are MISSING (PREREQUISITES.md); report-only
"""Reply-level rho selection: the life's own night-N battery with the hippocampus's question recall replaced by rho
selection (brain/experiments/qcr_diag.py): raw-S0 top-K candidates, each reinstated at the native gain into the birth
base of the PRETRAINED cortex, rho = per-token log-likelihood gain of its own greedy answer from the trace; the winner is
recalled if it clears the frozen bars, else nothing is recalled. Host-side class-level patch in this process only.

    python -m brain.experiments.rho_reply_probe --life <life .json.json> --home <homes>/trunk --out <file.json>
"""
from __future__ import annotations

import argparse
import json
import math
import os
import tempfile

BAR, MARGIN, K = 0.873, 0.0, 8   # B* (2026-12-04-bstar-confirm-prereg.md): rho >= 0.873, no margin
ARMS = {"INTACT": (False, "intact", False), "RHO": (True, "intact", False), "RHOA0": (True, "consolidated-off", False),
        "RHOA0F": (True, "consolidated-off", True), "A0": (False, "consolidated-off", False),
        # 12-04 speaker switch (2026-12-04-speaker-switch-prereg.md): B* recall; a turn where B* fires is spoken with the
        # slept synapses OFF (read, reply and the exchange committed to state); every other turn as today
        "SWITCH": (True, "intact", "switch"),
        # 12-04 recollection boundary (2026-12-04-recollection-boundary-prereg.md): a B* fire speaks THAT reply from the birth
        # state + episode, slept off, no recent replies; the exchange is then read into the carried state, slept on
        "BOUNDARY": (True, "intact", "boundary"),
        # Amendment S: the same boundary with NO episode reinstated for the boundary reply (sham control)
        "BSHAM": (True, "intact", "boundary_sham")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--life", required=True)
    ap.add_argument("--home", required=True)
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import torch
    from brain import clock
    from brain.brain import Brain
    from brain.cortex import Cortex, resolve_model
    from brain.eval import life as L
    from brain.experiments.frame_op_fetch import score
    from brain.experiments.qcr_diag import answer_and_kappa, lp_answer
    from brain.hippocampus import Hippocampus
    res = json.load(open(a.life))
    L.use_split(res.get("split", "dev"))
    night = max(n["night"] for n in res["nights"] if n.get("line", "trunk") == "trunk")
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in res["brain_kw"].items()}
    cortex = Cortex(model_path=resolve_model(a.model), device=a.device)   # the pretrained cortex (scores rho)
    qs = L.battery(res["seed"], night, res["ledger"])
    banked = next(p for p in res["probes"] if p["night"] == night and p["arm"] == "intact" and p.get("line", "trunk") == "trunk")
    o_recall, o_hear = Hippocampus.recall, Brain.hear
    questions = {q["text"] for q in qs if q["kind"] in ("H", "rotating")}
    out = {"life": a.life, "seed": res["seed"], "night": night, "host": os.uname().nodename, "bars": [BAR, MARGIN, K], "arms": {}}
    try:
        for arm in a.arms.split(","):
            rho_on, parm, fresh = ARMS[arm]
            boundary = fresh in ("boundary", "boundary_sham")
            sham = fresh == "boundary_sham"
            switch = fresh in ("switch", "boundary", "boundary_sham")
            fresh = fresh is True
            _switch = [switch, []]; _bnd = [None, None]
            log = []
            Hippocampus.recall, Brain.hear = o_recall, o_hear
            if rho_on:
                def recall(self, c_, base, cue, speaker="User", question=True, exclude=(), _log=log, _switch=_switch, _bnd=_bnd, _sham=sham):
                    if not self.enabled or not self.episodes or not question:
                        return o_recall(self, c_, base, cue, speaker, question, exclude)
                    with torch.no_grad():
                        sims = self.similarities(c_, base, cue, speaker)
                        cand = [j for j in torch.argsort(sims, descending=True).tolist() if j not in exclude][:K]
                        rs = []
                        for j in cand:
                            st = cortex.add_delta(base, self.episodes[j].delta, self.GAIN)
                            _, _, lpq, ids = answer_and_kappa(cortex, st, cue)
                            rho = (lpq * len(ids) - lp_answer(cortex, base, f"User: {cue}\n\nAssistant:", ids)) / len(ids) \
                                if ids else -math.inf
                            rs.append((rho, j))
                    rs.sort(reverse=True)
                    best, j = rs[0]
                    mg = best - (rs[1][0] if len(rs) > 1 else -1.0)
                    fire = best >= BAR and mg >= MARGIN
                    _log.append({"q": cue, "winner": j, "rho": round(best, 4), "margin": round(mg, 4), "fire": fire})
                    if fire and _switch[0]:
                        _switch[1].append(c_)          # route this turn to the pretrained speaker
                        c_.consolidated_on = False
                        if _bnd[0] is not None:        # recollection boundary: this reply is spoken in a new event
                            b_ = _bnd[0]
                            _bnd[1] = ([x.clone() for x in b_.state], list(b_._recent_replies))
                            b_.state = [x.clone() for x in b_.base]
                            b_._recent_replies = []
                    return (self.episodes[j], best) if fire and not _sham else (None, best)
                Hippocampus.recall = recall
            if switch:
                def hear(self, text, *args, _sw=_switch, _b=_bnd, _on=boundary, **kwargs):
                    _b[0], _b[1] = (self if _on else None), None
                    try:
                        out_ = o_hear(self, text, *args, **kwargs)
                    finally:
                        while _sw[1]:                   # the routed turn is over: the slept synapses speak again
                            _sw[1].pop().consolidated_on = True
                    if _b[1] is not None:               # back to the carried conversation: the exchange read in, slept on
                        st_, rr_ = _b[1]
                        self.state = self.commit_exchange(text.strip(), out_[0], st_)
                        self._recent_replies = rr_ + [out_[0]]
                        _b[1] = None
                    _b[0] = None
                    return out_
                Brain.hear = hear
            if fresh:
                def hear(self, text, *args, **kwargs):
                    if text in questions:
                        self.state = [x.clone() for x in self.base]
                        self._recent_replies = []
                    return o_hear(self, text, *args, **kwargs)
                Brain.hear = hear
            sim = L.SimClock()
            clock.set(sim.now)
            work = tempfile.mkdtemp(prefix=f"rhoreply_{arm}_", dir=os.path.dirname(os.path.abspath(a.home)))
            try:
                p = L.probe(a.home, cortex, night, (parm,), qs, res["ledger"], sim, res["seed"], kw, work)[0]
            finally:
                clock.set(None)
            rows = p["rows"]
            rec = {"rho": rho_on, "probe_arm": parm, "fresh": fresh, "switch": switch, "boundary": boundary, "sham": sham, "routed": sum(f["fire"] for f in log) if switch else 0, "summary": p["summary"], "rows": rows,
                   **score(rows, res["ledger"]), "rho_log": log,
                   "right_episode": sum(bool(r.get("right_episode")) for r in rows if r["kind"] in ("H", "rotating"))}
            if arm == "INTACT":
                rec["rows_equal_banked"] = [sum(x.get("brain") == y.get("brain") for x, y in zip(rows, banked["rows"])),
                                            len(banked["rows"])]
            out["arms"][arm] = rec
            s, c = p["summary"], rec["content"]
            print(f"s{res['seed']} {arm:6} content {c['content']}/{c['n']} listener_told {rec['listener_told']}/{rec['n_told']} "
                  f"right_ep {rec['right_episode']} open_intr {s['open_intrusions']}/{s['open_n']} never_false {s['never_false']} "
                  f"invented {s['never_invented']} abstain {rec['abstain_direct']} fires {sum(f['fire'] for f in log)}/{len(log)} "
                  f"=banked {rec.get('rows_equal_banked', '-')}", flush=True)
            with open(a.out, "w") as f:
                json.dump(out, f, indent=1)
    finally:
        Hippocampus.recall, Brain.hear = o_recall, o_hear


if __name__ == "__main__":
    main()
