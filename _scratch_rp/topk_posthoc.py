"""POST-HOC (after the pre-registered table was read): duel against the ACTUAL HWQ rule-D winner (r2 'winner'), and
paired gold-minus-winner medians. Descriptive; not covered by the bars."""
import json, statistics as st, sys
sys.argv = ["x"]; exec(open("_scratch_rp/topk_analyze.py").read().split("SIG = ")[0])
SIG = ["pooled", "a", "a2", "b1", "b2", "b3", "c1", "c2", "c3"]
rows = [r for r in d["rows"] if any(c["idx"] in r["gold_idx"] for c in r["cands"]) and r["prev_winner"] not in r["gold_idx"]]
rows = [r for r in rows if any(c["idx"] == r["prev_winner"] for c in r["cands"])]
print("rows gold in top10, actual winner wrong and in top10:", len(rows))
for s in SIG:
    sc, diffs = 0, []
    for r in rows:
        g = max((c for c in r["cands"] if c["idx"] in r["gold_idx"]), key=lambda c: c[s] if c[s] is not None else -1e9)
        w = [c for c in r["cands"] if c["idx"] == r["prev_winner"]][0]
        gv, wv = (g[s] if g[s] is not None else -1e9), (w[s] if w[s] is not None else -1e9)
        sc += 1 if gv > wv else .5 if gv == wv else 0; diffs.append(gv - wv)
    print(f"{s:7} duel_vs_actual_winner {sc/len(rows):.2f}  median(gold-winner) {st.median(diffs):.3f}")
