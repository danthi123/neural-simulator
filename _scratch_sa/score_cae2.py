"""cae2 Step 0: score TEST sets at the committed THETA2 (a13927283). T1-T4 of brain/research/2026-12-24-cae2.md."""
import json, os, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(H)); sys.path.insert(0, H)
import sets as S
from brain.act_read import decide2
from brain.brain import _is_telling
D = json.load(open(os.path.join(H, "step0_cae.json"))); R = D["rows"]
ask = lambda t, s: decide2(t, s) == "ask"
s1t = [ask(r["text"], r["s"]) for r in R["S1t"]]
s3t = [not ask(r["text"], r["s"]) for r in R["S3t"]]
q2t = S.qmark(S.TEST)
t3 = [decide2(t, 0.0) == "ask" for t in q2t]          # the read is irrelevant for a typed '?'
G = {g["text"]: g for g in S.generic()}
cat = {}
for r in R["S4"]:
    g = G[r["text"]]; c = cat.setdefault(g["category"], [0, 0, 0])
    c[0] += 1; c[1] += ask(r["text"], r["s"]) == (g["label"] == "ask"); c[2] += (not _is_telling(r["text"])) == (g["label"] == "ask")
n4 = len(R["S4"]); acc4 = sum(c[1] for c in cat.values()) / n4
out = {"theta": 0.2315, "T1_ask_S1t": [sum(s1t) / len(s1t), len(s1t)], "T2_tell_S3t": [sum(s3t) / len(s3t), len(s3t)],
       "T3_ask_typed_q_test": [sum(t3) / max(1, len(t3)), len(t3)], "T4_generic_acc": [acc4, n4],
       "generic_by_category_(n,cae2_ok,host_ok)": cat,
       "generic_misses": [(r["text"][:60], G[r["text"]]["category"], G[r["text"]]["label"], r["s"]) for r in R["S4"] if ask(r["text"], r["s"]) != (G[r["text"]]["label"] == "ask")],
       "dev_S2_typed_ask": None}
T = {"T1": out["T1_ask_S1t"][0] >= 0.93, "T2": out["T2_tell_S3t"][0] >= 0.97, "T3": out["T3_ask_typed_q_test"][0] >= 0.99, "T4": acc4 >= 0.75}
out["bars_pass"] = T; out["verdict"] = "PASS" if all(T.values()) else "KILL"
json.dump(out, open(os.path.join(H, "step0_cae2.json"), "w"), indent=1); print(json.dumps(out, indent=1))
