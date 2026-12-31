import json, collections as C
D = json.load(open("_scratch_wg/s0/dev.json"))
st = {(s["run"], s["cp"]): s for s in D["stores"]}
GOOD = ("R", "T", "V")
seen = {}
for r in D["rows"]:
    k = (r["life"], r["cp"], r["qid"])
    seen.setdefault(k, r)
print("distinct", len(seen))
cnt = C.Counter()
ex = []
for k, r in seen.items():
    s = st[(r["run"], r["cp"])]; react = s["react"]
    for col in ("prod", "argmax"):
        j = r["j"][col]
        g = r["kind"][col] in GOOD
        br = r["best_right"]["i"] if r["best_right"] else None
        par = react[j] if j is not None else None
        gp = par is not None and br is not None and par == br
        # children of j
        ch = [n for n, p in enumerate(react) if p == j and n != j] if j is not None else []
        gc = br is not None and br in ch
        cnt[(col, "win_good")] += g
        cnt[(col, "win_or_parent_bestright")] += g or gp
        cnt[(col, "parent_rescue")] += (not g) and gp
        cnt[(col, "child_rescue")] += (not g) and gc and not gp
        cnt[(col, "has_parent")] += par is not None
        cnt[(col, "nchildren")] += len(ch)
        if col == "prod" and not g and gp and len(ex) < 6:
            ex.append((r["q"], r["text"]["prod"][:90], s["texts"][par][:90]))
print(dict(cnt))
for e in ex: print(e)
# share of edges per store
print(sum(sum(x is not None for x in s["react"]) for s in D["stores"]), sum(len(s["react"]) for s in D["stores"]))
