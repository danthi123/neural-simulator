"""Classify r2_retrieval.json per the definitions in R2_RETRIEVAL.md section 0 (applied unchanged)."""
import json, re, statistics as st, sys, collections
d = json.load(open("_scratch_mn/r2_retrieval.json"))
T = d["ep_text"]; PERM = d["ep_permanent"]; DAY = d["ep_days"]; N = len(T)
strip = lambda t: re.sub(r"^User:\s*", "", t).strip()
toks = lambda t: re.findall(r"[A-Za-z']+", t)
dep = lambda w: re.sub(r"'s$", "", w.lower())
low = lambda t: {dep(w) for w in toks(t) if len(dep(w)) >= 3}
df = collections.Counter(w for t in T for w in low(t))
FRAME = {w for w, c in df.items() if c >= 0.10 * N}
content = lambda t: low(t) - FRAME
def entities(t):
    out = set()
    for i, w in enumerate(toks(t)):
        if i > 0 and w[0].isupper():
            w = re.sub(r"'s$", "", w).lower()
            if w not in FRAME and len(w) >= 3: out.add(w)
    return out
cnt = collections.Counter(strip(t) for t in T)
is_hub = lambda i: (not PERM[i]) and (cnt[strip(T[i])] >= 3 or len(strip(T[i]).split()) <= 4)

def classify(r, G):
    w = r["winner"]
    if r["kind"] == "never" or r["kind"].startswith("open"): return "NA"
    if not G: return "NOT_STORED"
    if PERM[w]: return "PERMANENT"
    if is_hub(w): return "HUB"
    q = r["text"]
    qt = {dep(x) for x in toks(q)}
    if any((entities(T[g]) & entities(T[w]) & qt) for g in G): return "SIBLING"
    if all(not (content(T[g]) & content(q)) for g in G): return "GOLD_UNRELATED"
    if any(g in r["near"] and d_c[w] > d_c[g] for g in G): return "TIE_NEWEST"
    return "SCORE_OTHER"
# created order: episode index order is store order (created ascending)
d_c = list(range(N))
out = {"frame_words": len(FRAME)}
V = d["variants"]["D40"]["rows"]
wrong = [r for r in V if r["winner"] is not None and r["winner"] not in r["gold_idx"]]
rows_R = [r for r in V if not (r["kind"] == "never" or r["kind"].startswith("open"))]
print("parity:", d.get("parity", {}).get("match"), "/", d.get("parity", {}).get("n"))
print(f"D40: n={len(V)} R rows={len(rows_R)} fetched={sum(r['winner'] is not None for r in V)} wrong_fetch={len(wrong)} "
      f"top1(R)={sum(r['winner'] in r['gold_idx'] for r in rows_R if r['winner'] is not None)} gold_stored(R)={sum(bool(r['gold_idx']) for r in rows_R)} abstain={sum(r['winner'] is None for r in V)}")
cls = collections.defaultdict(list)
for r in wrong: cls[classify(r, r["gold_idx"])].append(r)
print("CLASSES of wrong fetches:", {k: len(v) for k, v in sorted(cls.items(), key=lambda x: -len(x[1]))})
for k, v in cls.items():
    print(f"\n## {k} ({len(v)})")
    for r in v[:4]:
        g = r["gold_idx"][:1]
        print(f"- {r['qid']} Q: {r['text']} | win#{r['winner']}(d{DAY[r['winner']]}): {strip(T[r['winner']])[:70]} | gold {g}: {strip(T[g[0]])[:70] if g else None} | rank {r['gold_rank']} z={r['z'] and round(r['z'],1)} near={len(r['near'])}")
# flags
fl = lambda f: sum(1 for r in wrong if f(r))
print("\nflags among wrong: winner newer than gold", fl(lambda r: r["gold_idx"] and r["winner"] > max(r["gold_idx"])),
      "| gold in near", fl(lambda r: set(r["gold_idx"]) & set(r["near"])), "| gold rank<=5", fl(lambda r: r["gold_rank"] and r["gold_rank"] <= 5))
gr = [r["gold_rank"] for r in rows_R if r["gold_rank"]]
print("gold rank (R, stored):", "n", len(gr), "median", st.median(gr) if gr else None, "top1", sum(x == 1 for x in gr), "<=3", sum(x <= 3 for x in gr), "<=5", sum(x <= 5 for x in gr), "<=10", sum(x <= 10 for x in gr))
print("\nTRUNCATION (R rows whose gold lies in the store):")
S7 = {r["qid"] for r in rows_R if any(DAY[g] <= 7 for g in r["gold_idx"])}
print("|S7| =", len(S7))
for D in (7, 14, 21, 28, 40):
    rs = d["variants"][f"D{D}"]["rows"]
    inn = [r for r in rs if r["kind"] in ("R-direct", "R-reworded") and r["gold_idx"]]
    s7 = [r for r in rs if r["qid"] in S7]
    t1 = lambda L: sum(r["winner"] in r["gold_idx"] for r in L if r["winner"] is not None)
    ab = lambda L: sum(r["winner"] is None for r in L)
    gm = [r["gold_rank"] for r in inn if r["gold_rank"]]
    print(f"D{D}: n_ep={d['variants'][f'D{D}']['n_ep']} | gold-in-store rows {len(inn)} top1 {t1(inn)} abstain {ab(inn)} median gold rank {st.median(gm) if gm else None} | S7 rows {len(s7)} top1 {t1(s7)} abstain {ab(s7)}")
if S7:
    p7 = sum(r["winner"] in r["gold_idx"] for r in d["variants"]["D7"]["rows"] if r["qid"] in S7 and r["winner"] is not None) / len(S7)
    pf = sum(r["winner"] in r["gold_idx"] for r in d["variants"]["D40"]["rows"] if r["qid"] in S7 and r["winner"] is not None) / len(S7)
    print(f"P7={p7:.2f} Pfull={pf:.2f} diff={p7-pf:+.2f}")
# gold age vs top1 at D40
ages = collections.defaultdict(lambda: [0, 0])
for r in rows_R:
    if r["gold_idx"]:
        b = "d1-7" if min(DAY[g] for g in r["gold_idx"]) <= 7 else ("d8-20" if min(DAY[g] for g in r["gold_idx"]) <= 20 else "d21-40")
        ages[b][1] += 1; ages[b][0] += r["winner"] in r["gold_idx"]
print("top1 by gold age:", dict(ages))
