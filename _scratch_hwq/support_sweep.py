# Never-told refusal by SALIENT-TOKEN SUPPORT (CA1-mismatch-like): for the cue's top-k salient tokens, the best cosine
# any stored episode token reaches; refuse (no fetch) when the salience-weighted support of the top-k tokens < theta.
# Rules fixed before running: theta (and k in {1,2,3}) chosen on DEV for max TOP1 with dev NEVER-FETCH <= 1/3;
# judge on JUDGE: TOP1 >= 0.85, U-NEW >= 4/6, NEVER-FETCH <= 0.5 per trunk.
import json, os, sys, statistics as st, torch
sys.path.insert(0, os.getcwd())
from brain.experiments import rbench as RB
D = "brain/experiments/results/rbench"
DEV, JUDGE = ("s43", "s44", "s100", "s101"), ("s42", "s102", "ss1_s42", "ss1_s102")
THS = [x / 100 for x in range(30, 96, 5)]
res = {}
for name in DEV + JUDGE:
    lab = json.load(open(f"{D}/{name}.labels.json"))["labels"]
    tb = RB.TB(RB.load_dump(f"{D}/{name}.pt"))
    tb.cue_history = (lambda tb=tb: [(x["you"].strip(), f"lv:{k}", x["n_h"]) for k, x in enumerate(tb.d["lived"]) if x["question"]])
    sp = RB.S1Space(tb, "off", "res", 8, "hf", "none")
    Eh = [sp.Ehat[i] for i in tb.cand]
    base, sup = [], {k: [] for k in (1, 2, 3)}
    for n, t in enumerate(tb.qtext):
        Qraw, Qhat = sp.cue_vec(tb.rows("off", "res", 8, f"q:{n}"), t)
        s, B, pi, uni = RB.pool_scores(Qraw, Qhat, Eh, "sal")
        base.append(RB._ep(tb, RB.rule_D(s, tb.created, 2.0, 1.0)))
        tokmax = B.max(0).values                     # (T,) best support of each cue token over episodes
        order = torch.argsort(pi, descending=True)
        for k in sup:
            idx = order[:k]; w = pi[idx] / pi[idx].sum()
            sup[k].append(float((w * tokmax[idx]).sum()))
    for k in sup:
        for th in THS:
            ch = [c if sv >= th else None for c, sv in zip(base, sup[k])]
            m = RB.metrics(RB.VR(ch, True), lab)
            res.setdefault((k, th), {})[name] = {x: m.get(x) for x in ("TOP1", "U_NEW", "NEVER_FETCH")}
    del tb
best = None
for key, r in res.items():
    nf = st.mean(r[n]["NEVER_FETCH"] for n in DEV); t1 = st.mean(r[n]["TOP1"] for n in DEV)
    if nf <= 1/3 + 1e-9 and (best is None or t1 > best[1] or (t1 == best[1] and key < best[0])):
        best = (key, t1, nf)
for k in (1, 2, 3):
    row = [(th, round(st.mean(res[(k, th)][n]["TOP1"] for n in DEV), 2), round(st.mean(res[(k, th)][n]["NEVER_FETCH"] for n in DEV), 2)) for th in THS]
    print("k", k, "dev (theta, TOP1, NF):", row)
if best:
    jg = [res[best[0]][n] for n in JUDGE]
    p = all(x["TOP1"] >= 0.85 and x["U_NEW"] >= 4 and x["NEVER_FETCH"] <= 0.5 for x in jg)
    print("chosen (k, theta)", best[0], "dev TOP1/NF", round(best[1], 2), round(best[2], 2), "judge", "PASS" if p else "FAIL", jg)
else:
    print("no setting reaches dev NF <= 1/3: STOP")
