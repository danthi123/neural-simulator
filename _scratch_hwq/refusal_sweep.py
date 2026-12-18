# Never-told refusal screen for the hwq chooser on the rbench dumps (past-only history). Rules fixed before running:
# choose z0 on DEV trunks = the largest-TOP1 z0 among those with dev NEVER-FETCH <= 1/3; judge on JUDGE trunks:
# TOP1 >= 0.85, U-NEW >= 4/6 per trunk, NEVER-FETCH <= 0.5 per trunk.
import json, os, sys, statistics as st
sys.path.insert(0, os.getcwd())
from brain.experiments import rbench as RB
D = "brain/experiments/results/rbench"
DEV, JUDGE = ("s43", "s44", "s100", "s101"), ("s42", "s102", "ss1_s42", "ss1_s102")
Z0S = (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0)
res = {}
for name in DEV + JUDGE:
    lab = json.load(open(f"{D}/{name}.labels.json"))["labels"]
    tb = RB.TB(RB.load_dump(f"{D}/{name}.pt"))
    tb.cue_history = (lambda tb=tb: [(x["you"].strip(), f"lv:{k}", x["n_h"]) for k, x in enumerate(tb.d["lived"]) if x["question"]])
    sp = RB.S1Space(tb, "off", "res", 8, "hf", "none")
    Eh = [sp.Ehat[i] for i in tb.cand]
    S = []
    for n, t in enumerate(tb.qtext):
        Qraw, Qhat = sp.cue_vec(tb.rows("off", "res", 8, f"q:{n}"), t)
        S.append(RB.pool_scores(Qraw, Qhat, Eh, "sal")[0])
    for z0 in Z0S:
        ch = [RB._ep(tb, RB.rule_D(s, tb.created, z0, 1.0)) for s in S]
        m = RB.metrics(RB.VR(ch, True), lab)
        res.setdefault(z0, {})[name] = {k: m.get(k) for k in ("TOP1", "U_NEW", "SIB_ERR", "NEVER_FETCH")}
    del tb
for z0 in Z0S:
    dv = [res[z0][n] for n in DEV]; jg = [res[z0][n] for n in JUDGE]
    print(f"z0 {z0}: dev TOP1 {st.mean(x['TOP1'] for x in dv):.2f} NF {st.mean(x['NEVER_FETCH'] for x in dv):.2f} U {sum(x['U_NEW'] for x in dv)}/24 | "
          f"judge TOP1 {[round(x['TOP1'],2) for x in jg]} U {[x['U_NEW'] for x in jg]} NF {[round(x['NEVER_FETCH'],2) for x in jg]}")
ok = [z for z in Z0S if st.mean(res[z][n]["NEVER_FETCH"] for n in DEV) <= 1/3 + 1e-9]
if ok:
    z = max(ok, key=lambda z: (st.mean(res[z][n]["TOP1"] for n in DEV), -z))
    jg = [res[z][n] for n in JUDGE]
    p = all(x["TOP1"] >= 0.85 and x["U_NEW"] >= 4 and x["NEVER_FETCH"] <= 0.5 for x in jg)
    print("chosen z0", z, "judge PASS" if p else "judge FAIL", jg)
else:
    print("no z0 reaches dev NEVER-FETCH <= 1/3: STOP (the robust-z abstention cannot separate never-told questions)")
