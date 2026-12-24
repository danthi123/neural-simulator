"""cae3 DEV calibration (rule fixed before the dev read): reply-expectation score r on the rows cae2 reads TELL.
Derivation rows (DER, pilot tellings) give the acknowledgement distribution q = mean reply-start distribution after a telling.
Variants (declared in advance): ack{8,16,32}: r = 1 - P(top-K tokens of q); tv: r = TV(p, q). Calibration rows: S1c (L-dev no-'?' asks),
S3c (L-dev tellings), full-set denominators below. Rule: thresholds = distinct r over the calibration rows; combined TELL rate on
the 327 L-dev tellings (cae2 FP already counted) >= 0.97; maximise balanced accuracy (ASK rate on the 222 L-dev asks + TELL rate)/2;
ties: largest theta; across variants: best balanced accuracy, ties: fewest ack tokens. Writes brain/act_ack.json."""
import json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(H); sys.path.insert(0, R); sys.path.insert(0, H)
import sets as S
D = np.load(os.path.join(R, "brain_data/cae3/dev.npz")); M = json.load(open(os.path.join(R, "brain_data/cae3/dev.json")))
L = ["L-dev-03", "L-dev-04", "L-dev-05"]
N1, N3 = len(S.noq(L)), len(S.told(L))
S0 = {r["text"]: r["s"] for k in ("S1", "S3") for r in json.load(open(os.path.join(H, "step0_cae.json")))["rows"][k]}
TH2 = 0.2315
a2 = sum(S0[t] >= TH2 for t in S.noq(L)); fp2 = sum(S0[t] >= TH2 for t in S.told(L))
q = D["DER"].astype(np.float64).mean(0); q /= q.sum()
order = np.argsort(-q)
def score(P, v):
    P = P.astype(np.float64); P /= P.sum(1, keepdims=True)
    if v == "tv": return 0.5 * np.abs(P - q).sum(1)
    K = int(v[3:]); return 1 - P[:, order[:K]].sum(1)
best = None; rep = {}
for v in ("ack8", "ack16", "ack32", "tv"):
    a = score(D["S1c"], v); t = score(D["S3c"], v); cand = None
    for th in sorted(set(a) | set(t)) + [float("inf")]:
        ask = (a2 + (a >= th).sum()) / N1; tell = 1 - (fp2 + (t >= th).sum()) / N3
        if tell < 0.97: continue
        ba = (ask + tell) / 2
        if cand is None or ba >= cand[0]: cand = (ba, th, ask, tell)
    rep[v] = {"theta": cand[1], "bal_acc": cand[0], "ask_rate_L-dev": cand[2], "tell_rate_L-dev": cand[3]}
    if best is None or cand[0] > best[1][0]: best = (v, cand)
base_ask, base_tell = a2 / N1, 1 - fp2 / N3
v, c = best
out = {"cae2_baseline_L-dev": {"ask": base_ask, "tell": base_tell, "bal_acc": (base_ask + base_tell) / 2, "n_ask": N1, "n_tell": N3},
       "variants": rep, "chosen": v, "theta3": None if c[1] == float("inf") else float(c[1]),
       "n_gated": {k: len(M[k]) for k in M}, "ack_top_tokens": [int(i) for i in order[:32]],
       "ack_top_mass": [float(q[i]) for i in order[:8]]}
json.dump(out, open(os.path.join(H, "calib_cae3.json"), "w"), indent=1); print(json.dumps(out, indent=1))
if v == "tv": np.save(os.path.join(R, "brain/act_ack_q.npy"), q.astype(np.float32))
else: json.dump({"variant": v, "ack_ids": [int(i) for i in order[:int(v[3:])]], "theta3": out["theta3"]}, open(os.path.join(R, "brain/act_ack.json"), "w"))
