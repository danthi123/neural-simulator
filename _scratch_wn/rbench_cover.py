#!/usr/bin/env python3
"""Why rbench TOP1 ~0.95 and LL-R ~0.4: compare the bench's R rows with the LL-R rows (venv python, CPU)."""
import json, os, statistics as st, torch
from classify_words import words, heard
WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = f"{WT}/brain/experiments/results/rbench"
rows = []
for n in ("s42", "s102", "ss1_s42", "ss1_s102", "s43", "s44", "s100", "s101"):
    d = torch.load(f"{B}/{n}.pt", weights_only=False, mmap=True)
    L = json.load(open(f"{B}/{n}.labels.json"))["labels"]
    eps = [e["text"] for e in d["episodes"]]
    for l in L:
        if l["told"] and l["kind"].startswith("R"):
            qw = words(l["text"])
            rows.append({"n_eps": len(eps), "ov": len(qw & words(heard(eps[l["src"]]))), "n_share": sum(bool(qw & words(heard(t))) for t in eps), "upd": l["wall"] == "update"})
def s(rs, ov):
    return (f"rows {len(rs)}; episodes median {st.median(r['n_eps'] for r in rs)}; zero shared content word with the right telling "
            f"{sum(ov(r) == 0 for r in rs)/len(rs):.2f}; episodes sharing a content word with the cue: median {st.median(r['n_share'] for r in rs)}")
print("rbench R :", s(rows, lambda r: r["ov"]))
R = [r for r in json.load(open(f"{WT}/_scratch_wn/rows.json")) if r["set"] == "primary" and r["best_right"]]
for name, f in (("LL-R all", lambda r: True), ("LL-R cp<=14", lambda r: r["cp"] <= 14), ("LL-R cp>14", lambda r: r["cp"] > 14)):
    X = [{"n_eps": r["n_eps"], "n_share": r["n_share"], "ov": len(r["best_right"]["overlap"]), "r": r} for r in R if f(r)]
    print(f"{name:11s}:", s(X, lambda r: r["ov"]))
for lab, f in (("shares>=1 word", lambda r: r["best_right"]["overlap"]), ("shares none", lambda r: not r["best_right"]["overlap"])):
    X = [r for r in R if f(r)]
    print(f"LL-R winner good when right telling {lab}: {sum(r['winner_kind'] in ('R','T','V') for r in X)}/{len(X)}")
for k in sorted({r["ptype"] for r in R}):
    X = [r for r in R if r["ptype"] == k]
    print(f"LL-R ptype {k:10s} good {sum(r['winner_kind'] in ('R','T','V') for r in X)}/{len(X)}")
b = [r for r in R if r["winner_kind"] not in ("R", "T", "V", "OLD", "none") and r["best_right"]["near"] and r["winner"]["created_day"] >= r["best_right"]["created_day"]]
print("(b) rows", len(b), "; best right telling is the argmax (pure rule-D loss)", sum(r["best_right"]["rank"] == 1 for r in b),
      "; median score gap argmax-to-winner relative:", round(st.median(r["winner"]["score"] - r["best_right"]["score"] for r in b), 4),
      "; argmax variant good", sum(r["variants"]["argmax"]["kind"] in ("R", "T", "V") for r in b), "; kap0.25 good", sum(r["variants"]["kap0.25"]["kind"] in ("R","T","V") for r in b))
