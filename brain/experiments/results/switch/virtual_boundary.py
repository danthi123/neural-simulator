# Capability: Language
# Record: brain/research/2026-12-04-recollection-boundary-prereg.md (labelled post-hoc splice that set the bars)
# Expected-fail: none (a reader)
"""Post-hoc upper bound (labelled): INTACT conversation with each B*-routed turn's reply taken from the banked RHOA0F arm
(fresh state per told question, slept synapses off, B* episode). Ignores downstream effects of the spliced reply."""
import json, glob, re, sys
sys.path.insert(0, ".")
from brain.eval import life as L
from brain.experiments.frame_op_fetch import score
AB = re.compile(r"\b(i don't know|i'm not sure|i do not know)\b", re.I)
T = {"I": [0, 0, 0], "V": [0, 0, 0], "F": [0, 0, 0]}
for p in sorted(glob.glob("brain/experiments/results/switch/sw_s2*.json")):
    r = json.load(open(p)); s = r["seed"]
    res = json.load(open(r["life"])); L.use_split(res.get("split", "dev"))
    I = r["arms"]["INTACT"]["rows"]
    F = {x["you"]: x for x in json.load(open(f"brain/experiments/results/bstar_reply/rr_s{s}.json"))["arms"]["RHOA0F"]["rows"]}
    fired = {f["q"] for f in r["arms"]["SWITCH"]["rho_log"] if f["fire"]}
    V = [F[x["you"]] if x["you"] in fired else x for x in I]
    out = []
    for k, rows in (("I", I), ("V", V), ("F", list(F.values()))):
        sc = score(rows, res["ledger"])
        ab = sum(bool(AB.search(x["brain"])) for x in rows)
        T[k][0] += sc["content"]["content"]; T[k][1] += sc["listener_told"]; T[k][2] += ab
        out.append(f"{k}: content {sc['content']['content']}/8 listener {sc['listener_told']}/{sc['n_told']} abst {ab}")
    print(f"s{s} " + " | ".join(out))
print("POOLED content / listener / abstentions:", {k: v for k, v in T.items()})
