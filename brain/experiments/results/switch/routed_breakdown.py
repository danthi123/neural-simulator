# Capability: Language
# Record: brain/research/2026-12-04-speaker-switch-prereg.md (diagnostic breakdown, post-hoc)
# Expected-fail: none (a reader)
import json, glob, re, collections
AB = re.compile(r"\b(i don't know|i'm not sure|i do not know|not sure)\b", re.I)
c = collections.Counter(); ex = []
for p in sorted(glob.glob("brain/experiments/results/switch/sw_s2*.json")):
    r = json.load(open(p)); s = r["seed"]
    I = {x["you"]: x for x in r["arms"]["INTACT"]["rows"]}
    S = {x["you"]: x for x in r["arms"]["SWITCH"]["rows"]}
    B = {x["you"]: x for x in json.load(open(f"brain/experiments/results/bstar_reply/rr_s{s}.json"))["arms"]["RHOA0F"]["rows"]}
    fired = {f["q"] for f in r["arms"]["SWITCH"]["rho_log"] if f["fire"]}
    seen_ab = False
    for q in S:  # asking order
        routed = q in fired
        ab = bool(AB.search(S[q]["brain"]))
        key = ("routed" if routed else "slept") + ("/after-abstain" if seen_ab else "")
        c[key, "abstain" if ab else "answer"] += 1
        c[key, "ok_S"] += bool(S[q].get("ok")); c[key, "ok_I"] += bool(I[q].get("ok")); c[key, "ok_F"] += bool(B.get(q, {}).get("ok"))
        if routed and len(ex) < 14:
            ex.append(f"s{s} {q[:32]!r}\n   S: {S[q]['brain'][:60]!r}\n   F: {B.get(q,{}).get('brain','')[:60]!r}\n   I: {I[q]['brain'][:60]!r}")
        seen_ab |= ab
for k in sorted(c): print(k, c[k])
print("\n".join(ex))
