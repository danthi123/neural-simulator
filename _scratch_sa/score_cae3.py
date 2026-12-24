"""cae3 Step 0 TEST scoring at the committed THETA2/THETA3/ack set (8211b41ca). Bars T1-T4 as cae2."""
import json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(H); sys.path.insert(0, R); sys.path.insert(0, H)
import sets as S
from brain.act_read import decide2, decide3, ack
from brain.brain import _is_telling
A = ack(); D = np.load(os.path.join(R, "brain_data/cae3/test.npz")); M = json.load(open(os.path.join(R, "brain_data/cae3/test.json")))
r3 = {}
for k in M:
    P = D[k].astype(np.float64); P /= P.sum(1, keepdims=True)
    for t, p in zip(M[k], P): r3[(k, t)] = float(1 - p[A["ack_ids"]].sum())
C = json.load(open(os.path.join(H, "step0_cae.json")))["rows"]
def dec(k, row): return decide3(row["text"], row["s"], r3.get((k, row["text"])), A["theta3"]) == "ask"
s1 = [dec("S1t", r) for r in C["S1t"]]; s3 = [not dec("S3t", r) for r in C["S3t"]]
t3 = [decide2(t, 0.0) == "ask" for t in S.qmark(S.TEST)]
G = {g["text"]: g for g in S.generic()}; cat = {}
for r in C["S4"]:
    g = G[r["text"]]; c = cat.setdefault(g["category"], [0, 0, 0, 0]); ok = dec("S4", r)
    c[0] += 1; c[1] += ok == (g["label"] == "ask"); c[2] += (decide2(r["text"], r["s"]) == "ask") == (g["label"] == "ask"); c[3] += (not _is_telling(r["text"])) == (g["label"] == "ask")
acc = sum(c[1] for c in cat.values()) / len(C["S4"])
out = {"theta3": A["theta3"], "T1": [sum(s1) / len(s1), sum(s1), len(s1)], "T2": [sum(s3) / len(s3), sum(s3), len(s3)],
       "T3": [sum(t3) / len(t3), len(t3)], "T4": [acc, len(C["S4"])], "by_category_(n,cae3_ok,cae2_ok,host_ok)": cat,
       "r3_S1t_gated": sorted(round(r3[("S1t", t)], 3) for t in M["S1t"]),
       "r3_S3t_gated_top5": sorted((round(r3[("S3t", t)], 3) for t in M["S3t"]), reverse=True)[:5],
       "flips": {"S1t": sum(dec("S1t", r) and not decide2(r["text"], r["s"]) == "ask" for r in C["S1t"]),
                 "S3t_new_false_asks": sum(dec("S3t", r) and decide2(r["text"], r["s"]) != "ask" for r in C["S3t"]),
                 "S4_gained": [(r["text"][:50], G[r["text"]]["label"]) for r in C["S4"] if dec("S4", r) and decide2(r["text"], r["s"]) != "ask"]}}
T = {"T1": out["T1"][0] >= 0.93, "T2": out["T2"][0] >= 0.97, "T3": out["T3"][0] >= 0.99, "T4": acc >= 0.75}
out["bars_pass"] = T; out["verdict"] = "PASS" if all(T.values()) else "KILL"
json.dump(out, open(os.path.join(H, "step0_cae3.json"), "w"), indent=1); print(json.dumps(out, indent=1))
