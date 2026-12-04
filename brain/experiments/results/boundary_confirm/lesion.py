# Capability: Language
# Record: brain/research/2026-12-04-recollection-boundary-confirm-prereg.md (lesion = OFF; per boundary turn)
# Expected-fail: none (a reader)
"""On GUARD's boundary turns: does OFF (the lesion) change the reply, and which arm is right (ok)?"""
import glob, json, os
H = os.path.dirname(os.path.abspath(__file__))
n = changed = ok_g = ok_o = 0
for p in sorted(glob.glob(f"{H}/bc_s*.json")):
    r = json.load(open(p))
    G = {x["you"]: x for x in r["arms"]["GUARD"]["rows"]}; O = {x["you"]: x for x in r["arms"]["OFF"]["rows"]}
    for t in r["arms"]["GUARD"]["log"]:
        if t["boundary"]:
            q = t["q"]; n += 1; changed += G[q]["brain"] != O[q]["brain"]
            ok_g += bool(G[q].get("ok")); ok_o += bool(O[q].get("ok"))
    guards = sum(1 for t in r["arms"]["GUARD"]["log"] if t["recollection"] == "native (permanent winner)")
    print(f"s{r['seed']}: boundary turns {sum(t['boundary'] for t in r['arms']['GUARD']['log'])}, guarded (native) turns {guards}")
print(f"boundary turns {n}: reply changed by the lesion (OFF) on {changed}; right GUARD {ok_g} vs OFF {ok_o}")
