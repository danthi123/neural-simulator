import json
D = json.load(open("_scratch_wg/s0/dev.json"))
G = ("R","T","V"); seen=set()
for r in D["rows"]:
    k=(r["life"],r["cp"],r["qid"])
    if k in seen: continue
    seen.add(k)
    ge, ga = r["kind"]["erg"] in G, r["kind"]["argmax"] in G
    if ge != ga:
        print("RESCUE" if ge else "BREAK", r["life"], r["cp"], r["q"]); print("   argmax:", (r["text"]["argmax"] or "")[:110]); print("   erg   :", (r["text"]["erg"] or "")[:110])
