# Capability: Episodic recall
# Record: brain/research/2026-12-15-rmr-gate-0a-prereg.md
"""POST-HOC (labelled, not a registered bar): split the RMR null-trace licences by whether the asked fact is present.

For each P' row: own = rho3 on the home's store; null = rho3 on the partner store (fixed derangement). A row's fact is
"present" in a candidate list if any candidate text contains one of the item's answer keys (life_bank keys; the six
H items by their answer word). Reports own and null licence, the top-rho candidate being the right fact, and the null
licence on rows whose partner top-8 lacks the fact (the clean null: no trace of the fact to depend on).
Run from the worktree root: python brain/experiments/results/rmr_reads/posthoc/null_split.py
"""
import collections, glob, json, os, sys
sys.path.insert(0, os.getcwd())
import brain.eval.life_bank as lb

TH = 0.285
items = {}
for name in dir(lb):
    v = getattr(lb, name)
    if isinstance(v, list):
        for it in v:
            if hasattr(it, "keys") and hasattr(it, "id"):
                items[it.id] = list(it.keys)
items.update({"dan": ["dan"], "nova": ["nova"], "pixel": ["pixel"], "admin": ["administrator"],
              "marguerite": ["marguerite"], "volvo": ["volvo"]})


def right(kws, t):
    t = t.lower()
    return any(k.lower() in t for k in kws)


own, nul = collections.Counter(), collections.Counter()
for f in sorted(glob.glob("brain/experiments/results/rmr_reads/s2*.json")):
    d = json.load(open(f))
    eps = json.load(open(os.path.join(d["home"], "episodes.json")))
    eps = eps if isinstance(eps, list) else eps["episodes"]
    for r in d["rows"]:
        if r["cls"] != "P'" or "null" not in r:
            continue
        kws = items[r["item"]]
        idn = r["item"] in ("dan", "nova")
        own["n"] += 1
        ohas = any(right(kws, eps[j]["text"]) for j, _ in r["cands"])
        own["fact_in_top8"] += ohas
        if not ohas:
            own["n_lacks"] += 1
            own["lic_lacks"] += r["rho3"] >= TH
        if r["rho3"] >= TH:
            own["lic"] += 1
            j = max(r["cands"], key=lambda c: c[1])[0]
            own["lic_top_rho_right"] += right(kws, eps[j]["text"])
        n = r["null"]
        T = n["texts"]
        best = max(range(len(T)), key=lambda i: n["cands"][i][1])
        key = "has" if any(right(kws, t) for t in T) else "lacks"
        nul["n_" + key] += 1
        if n["rho3"] >= TH:
            nul["lic_" + key] += 1
            nul["lic_top_rho_right_" + key] += right(kws, T[best])
        if key == "lacks" and not idn:
            nul["n_lacks_noid"] += 1
            nul["lic_lacks_noid"] += n["rho3"] >= TH
out = {"own": dict(own), "null": dict(nul), "theta": TH}
print(json.dumps(out, indent=1))
json.dump(out, open("brain/experiments/results/rmr_reads/posthoc/null_split.json", "w"), indent=1)
