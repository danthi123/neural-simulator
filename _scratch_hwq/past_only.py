# Non-transductive check of the S1 winner: cue history = the lived question turns only (no day-3 bench cues).
import json, os, sys, torch
sys.path.insert(0, os.getcwd())
from brain.experiments import rbench as RB
D = "brain/experiments/results/rbench"
for name in ("s42", "s102", "ss1_s42", "ss1_s102", "s43", "s44", "s100", "s101"):
    lab = json.load(open(f"{D}/{name}.labels.json"))["labels"]
    tb = RB.TB(RB.load_dump(f"{D}/{name}.pt"))
    res = {}
    for mode in ("trans", "past", "none"):
        if mode == "past":
            tb.cue_history = (lambda self=tb: [(x["you"].strip(), f"lv:{k}", x["n_h"]) for k, x in enumerate(self.d["lived"]) if x["question"]])
        if mode == "none":
            tb.cue_history = (lambda: [])
        tb._cache = {}
        sp = RB.S1Space(tb, "off", "res", 8, "hf", "none")
        Eh = [sp.Ehat[i] for i in tb.cand]
        ch = []
        for n, t in enumerate(tb.qtext):
            Qraw, Qhat = sp.cue_vec(tb.rows("off", "res", 8, f"q:{n}"), t)
            s = RB.pool_scores(Qraw, Qhat, Eh, "sal")[0]
            ch.append(RB._ep(tb, RB.rule_D(s, tb.created, 2.0, 1.0)))
        m = RB.metrics(RB.VR(ch, True), lab)
        res[mode] = {k: m.get(k) for k in ("TOP1", "U_NEW", "SIB_ERR", "NEVER_FETCH", "OLD_ERR") if k in m} or m
        ncue = len(tb.cue_history()) if mode != "trans" else None
        res[mode]["n_cue"] = ncue
    print(name, json.dumps(res))
    del tb
