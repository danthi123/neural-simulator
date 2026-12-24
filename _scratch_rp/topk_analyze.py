"""Applies _scratch_rp/TOPK.md unchanged."""
import json, re, sys, collections, statistics as st
f = sys.argv[1] if len(sys.argv) > 1 else "_scratch_rp/topk.json"
d = json.load(open(f)); T = d["ep_text"]; N = len(T)
toks = lambda t: re.findall(r"[A-Za-z']+", t)
dep = lambda w: re.sub(r"'s$", "", w.lower())
low = lambda t: {dep(w) for w in toks(t) if len(dep(w)) >= 3}
df = collections.Counter(w for t in T for w in low(t)); FRAME = {w for w, c in df.items() if c >= 0.10 * N}
def ents(t): return {dep(w) for i, w in enumerate(toks(t)) if i > 0 and w[0].isupper()}
for r in d["rows"]:
    q = r["text"]; qc = low(q) - FRAME; qe = ents(q)
    for c in r["cands"]:
        cc = low(T[c["idx"]]) - FRAME
        c["a"] = len(qc - qe & cc); c["a2"] = len(qc & cc)
SIG = ["pooled", "a", "a2", "b1", "b2", "b3", "c1", "c2", "c3"]
R = d["rows"]; n = len(R)
def pick(r, sig, k):
    cs = r["cands"][:k]
    return max(cs, key=lambda c: ((c[sig] if c[sig] is not None else -1e9), c["pooled"]))
ceil = {k: sum(any(c["idx"] in r["gold_idx"] for c in r["cands"][:k]) for r in R) for k in (3, 5, 10)}
print("rows", n, "ceiling gold-in-top-k", ceil)
G10 = [r for r in R if any(c["idx"] in r["gold_idx"] for c in r["cands"])]
D = [r for r in G10 if r["cands"][0]["idx"] not in r["gold_idx"]]
print("G10", len(G10), "duel rows n_D", len(D))
print(f"{'sig':7}{'top1@5':>8}{'top1@10':>9}{'duel':>7}{'meanGoldRank':>14}  verdict")
for s in SIG:
    t5 = sum(pick(r, s, 5)["idx"] in r["gold_idx"] for r in R); t10 = sum(pick(r, s, 10)["idx"] in r["gold_idx"] for r in R)
    sc = 0
    for r in D:
        g = max((c for c in r["cands"] if c["idx"] in r["gold_idx"]), key=lambda c: c[s] if c[s] is not None else -1e9); w = r["cands"][0]
        gv, wv = (g[s] if g[s] is not None else -1e9), (w[s] if w[s] is not None else -1e9)
        sc += 1 if gv > wv else 0.5 if gv == wv else 0
    duel = sc / len(D) if D else float("nan")
    ranks = []
    for r in G10:
        o = sorted(r["cands"], key=lambda c: (-(c[s] if c[s] is not None else -1e9), -c["pooled"]))
        ranks.append(min(i + 1 for i, c in enumerate(o) if c["idx"] in r["gold_idx"]))
    v = "USEFUL" if (t10 >= 14 and duel >= 0.70 and len(D) >= 12) else "NULL" if (t10 <= 9 or duel <= 0.58) else "partial"
    print(f"{s:7}{t5:>8}{t10:>9}{duel:>7.2f}{(st.mean(ranks) if ranks else float("nan")):>14.2f}  {v}")
# descriptive combination of USEFUL signals + pooled
import statistics
def z(v):
    m = statistics.mean(v); sd = statistics.pstdev(v) or 1.0
    return [(x - m) / sd for x in v]
if len(sys.argv) > 2:
    use = sys.argv[2].split(",")
    for k in (5, 10):
        ok = 0
        for r in R:
            cs = r["cands"][:k]; tot = [0.0] * len(cs)
            for s in use:
                zz = z([c[s] if c[s] is not None else 0 for c in cs])
                tot = [a + b for a, b in zip(tot, zz)]
            ok += cs[max(range(len(cs)), key=lambda i: tot[i])]["idx"] in r["gold_idx"]
        print("combo", use, "top1@", k, ok)
print("winner==prev_winner", sum(r["cands"][0]["idx"] == r["prev_winner"] for r in R), "/", n)
