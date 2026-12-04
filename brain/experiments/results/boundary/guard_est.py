# Capability: Language
# Record: brain/research/2026-12-04-recollection-boundary-prereg.md (POST-HOC guard estimate, labelled; not a test)
# Expected-fail: none (a reader)
import json, sys
sys.path.insert(0, ".")
from brain.eval import life as L
from brain.experiments.frame_op_fetch import score
T = {"I": [0, 0], "B": [0, 0], "G": [0, 0]}; nova = {"I": 0, "B": 0, "G": 0}; guarded = []
for s in range(200, 212):
    q12 = json.load(open(f"brain/experiments/results/bstar12/qcr_s{s}.json"))
    perm = {x["q"] for x in q12["rows"] if x.get("weighted_winner") in (0, 1, 2)}
    bd = json.load(open(f"brain/experiments/results/boundary/bd_s{s}.json")); res = json.load(open(bd["life"])); L.use_split(res.get("split", "dev"))
    B = bd["arms"]["BOUNDARY"]["rows"]
    I = {x["you"]: x for x in json.load(open(f"brain/experiments/results/switch/sw_s{s}.json"))["arms"]["INTACT"]["rows"]}
    fired = {f["q"] for f in bd["arms"]["BOUNDARY"]["rho_log"] if f["fire"]}
    G = [I[x["you"]] if (x["you"] in fired and x["you"] in perm) else x for x in B]
    guarded += [f"s{s} {x['item']}" for x in B if x["you"] in fired and x["you"] in perm]
    for k, rows in (("I", list(I.values())), ("B", B), ("G", G)):
        sc = score(rows, res["ledger"]); T[k][0] += sc["content"]["content"]; T[k][1] += sc["listener_told"]
        nova[k] += sum(bool(x.get("ok")) for x in rows if x.get("item") == "nova")
print("content/listener", T, "nova ok", nova); print("guarded turns:", len(guarded), guarded)
