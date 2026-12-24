"""Step 0 of CAE (DESIGN.md section 5): read-only; the exact read and decision of brain/act_read.py on the raw 1.5B
cortex from the birth base. No Brain change needed. Kill bars K1-K5 as committed in 9b23bd2d5.
  python _scratch_sa/step0_cae.py --device cuda --model 1.5b --out _scratch_sa/step0_cae
  --limit N: first N texts of every set (smoke)."""
import argparse
import json
import os
import random
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import sets as S
import brain.act_read as AR
from brain.brain import BIRTH, _is_telling
from brain.cortex import Cortex, resolve_model

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cuda")
ap.add_argument("--model", default="1.5b")
ap.add_argument("--out", default=os.path.join(HERE, "step0_cae"))
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()

t0 = time.time()
cx = Cortex(resolve_model(a.model), device=a.device)
_, base = cx.read(BIRTH, None)
rd = AR.ActReader(cx, base)


def lim(xs):
    return xs[:a.limit] if a.limit else xs


G = S.generic()
s1, s1t, s2, s3, s3t = S.noq(S.DEV), S.noq(S.TEST), S.qmark(S.DEV), S.told(S.DEV), S.told(S.TEST)
s5 = S.other(S.DEV, s1 + s2 + s3)
s5t = S.other(S.TEST, s1 + s1t + s2 + s3 + s3t + s5)
SETS = {"S1": (lim(s1), "ask"), "S1t": (lim(s1t), "ask"), "S2": (lim(s2), "ask"), "S3": (lim(s3), "tell"),
        "S3t": (lim(s3t), "tell"), "S4": (lim([g["text"] for g in G]), None), "S5": (lim(s5), None), "S5t": (lim(s5t), None)}
LAB4 = {g["text"]: g for g in G}


def variants(P):
    r = AR.read_from_probs(P)
    q = P[:, 0] / (P[:, :3].sum(1) + 1e-12)
    return {"s": r["s"], "pos": r["pos"], "last": float(q[-1]), "prod": r["prod"], "n": int(P.shape[0]),
            "decision": r["decision"], "d_last": AR.decide(float(q[-1])), "d_prod": AR.decide(r["prod"])}


def host_ask(t):
    return not _is_telling(t)


def final(rec, key="decision", text=""):   # decision with the host-rule fallback on an abstain
    d = rec[key]
    return (d == "ask") if d != "abstain" else host_ask(text)


def auroc(pos, neg):
    if not pos or not neg:
        return None
    n = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return n / (len(pos) * len(neg))


R = {}
for name, (texts, lab) in SETS.items():
    R[name] = []
    for t in texts:
        _, P = rd.probs(t)
        R[name].append({"text": t, **variants(P)})
    print(name, len(texts), f"{time.time() - t0:.0f}s", flush=True)


def counts(rows, key="decision"):
    c = {"ask": 0, "tell": 0, "abstain": 0}
    for r in rows:
        c[r[key]] += 1
    return c


def acc_fb(rows, label, key="decision"):
    ok = sum(final(r, key, r["text"]) == (label == "ask") for r in rows)
    return ok / max(1, len(rows))


def hist(rows):
    h = [0] * 10
    for r in rows:
        h[min(9, int(r["s"] * 10))] += 1
    return h


out = {"model": a.model, "limit": a.limit, "constants": {"close": AR.CLOSE, "ask": AR.ASK_BAR, "tell": AR.TELL_BAR},
       "sets": {}, "host_ask_rate": {}}
for name, (texts, lab) in SETS.items():
    rows = R[name]
    o = {"n": len(rows), "counts": counts(rows), "counts_last": counts(rows, "d_last"), "counts_prod": counts(rows, "d_prod"),
         "hist_s": hist(rows), "host_ask_rate": sum(host_ask(r["text"]) for r in rows) / max(1, len(rows))}
    if lab:
        o["label"] = lab
        o["acc_with_fallback"] = acc_fb(rows, lab)
        o["acc_with_fallback_last"] = acc_fb(rows, lab, "d_last")
        o["acc_with_fallback_prod"] = acc_fb(rows, lab, "d_prod")
        o["ask_rate"] = o["counts"]["ask"] / max(1, len(rows))
        o["tell_rate"] = o["counts"]["tell"] / max(1, len(rows))
        o["abstain_rate"] = o["counts"]["abstain"] / max(1, len(rows))
    out["sets"][name] = o
# S4 per category
cat = {}
for r in R["S4"]:
    g = LAB4[r["text"]]
    c = cat.setdefault(g["category"], {"n": 0, "ok": 0, "ok_cae_only": 0, "ok_host": 0, "abstain": 0, "ask_reads": 0})
    c["n"] += 1
    c["ok"] += final(r, "decision", r["text"]) == (g["label"] == "ask")
    c["ok_cae_only"] += r["decision"] == g["label"]
    c["ok_host"] += host_ask(r["text"]) == (g["label"] == "ask")
    c["abstain"] += r["decision"] == "abstain"
    c["ask_reads"] += r["decision"] == "ask"
out["S4_by_category"] = cat
n4 = len(R["S4"])
out["S4"] = {"n": n4, "acc_with_fallback": sum(c["ok"] for c in cat.values()) / n4,
             "acc_host": sum(c["ok_host"] for c in cat.values()) / n4,
             "acc_last": sum(final(r, "d_last", r["text"]) == (LAB4[r["text"]]["label"] == "ask") for r in R["S4"]) / n4,
             "acc_prod": sum(final(r, "d_prod", r["text"]) == (LAB4[r["text"]]["label"] == "ask") for r in R["S4"]) / n4,
             "auroc_s": auroc([r["s"] for r in R["S4"] if LAB4[r["text"]]["label"] == "ask"],
                              [r["s"] for r in R["S4"] if LAB4[r["text"]]["label"] == "tell"])}
sv = lambda n: [r["s"] for r in R[n]]
out["auroc"] = {"S1_vs_S3": auroc(sv("S1"), sv("S3")), "S2_vs_S3": auroc(sv("S2"), sv("S3")),
                "S1t_vs_S3t": auroc(sv("S1t"), sv("S3t")),
                "S1_vs_S3_last": auroc([r["last"] for r in R["S1"]], [r["last"] for r in R["S3"]]),
                "S1_vs_S3_prod": auroc([r["prod"] for r in R["S1"]], [r["prod"] for r in R["S3"]])}
ab = sum(out["sets"][n]["counts"]["abstain"] for n in ("S1", "S3", "S5"))
tot = sum(out["sets"][n]["n"] for n in ("S1", "S3", "S5"))
out["abstain_rate_S1_S3_S5"] = ab / max(1, tot)
S5ask = [r for r in R["S5"] if r["decision"] == "ask"]
random.seed(0)
out["S5_ask_share"] = len(S5ask) / max(1, len(R["S5"]))
out["S5_ask_sample20"] = [{"text": r["text"], "s": r["s"]} for r in random.sample(S5ask, min(20, len(S5ask)))]
imp = cat.get("imperative", {})
kills = {
    "K1": out["sets"]["S1"]["ask_rate"] < 0.95, "K2": out["sets"]["S3"]["tell_rate"] < 0.97,
    "K3": out["sets"]["S2"]["ask_rate"] < 0.97, "K4": out["S4"]["acc_with_fallback"] < 0.80,
    "K5": out["abstain_rate_S1_S3_S5"] > 0.10}
out["bars"] = {"values": {"K1_ask_rate_S1": out["sets"]["S1"]["ask_rate"], "K2_tell_rate_S3": out["sets"]["S3"]["tell_rate"],
                          "K3_ask_rate_S2": out["sets"]["S2"]["ask_rate"], "K4_acc_S4": out["S4"]["acc_with_fallback"],
                          "K5_abstain": out["abstain_rate_S1_S3_S5"]}, "failed": kills,
               "verdict": "KILL" if any(kills.values()) else "PASS",
               "imperative_ask_rate": (imp.get("ask_reads", 0) / imp["n"]) if imp.get("n") else None}
out["secs"] = round(time.time() - t0, 1)
json.dump({"summary": out, "rows": R}, open(a.out + ".json", "w"), indent=1)
print(json.dumps(out["bars"], indent=1))
print(json.dumps({k: out[k] for k in ("S4", "S4_by_category", "auroc", "S5_ask_share")}, indent=1))
