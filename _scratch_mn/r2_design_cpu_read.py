"""Exploratory CPU read for R2_DESIGN.md (12-24). POST-HOC and descriptive only: it motivates the design; it judges nothing.
Inputs: probe_collapse.json V1 rows (d1 day-40 trunk, '?' appended), the trunk's episodes.json, the life ledger.
Gold here is BROAD (any telling of the probed fact on or before day 40, matched by its first 40 characters), not the
R2_RETRIEVAL.md section-0 gold (last telling only); the counts are therefore not comparable to right_episode."""
import json, collections, socket
L = json.load(open("_scratch_data/lives/L-dev-04.json"))
F = {x["id"]: x for x in L["ledger"]["facts"]}; P = {x["id"]: x for x in L["ledger"]["probes"]}
turns = {t["id"]: t["text"] for s in L["sessions"] for t in s["turns"]}
E = json.load(open("brain_data/_d1_L-dev-04_on_s42/trunk/episodes.json")); E = E["episodes"] if isinstance(E, dict) else E
txt = [e["text"] for e in E]
V1 = [x for x in json.load(open("_scratch_mn/probe_collapse.json"))["variants"] if x["name"] == "V1"][0]
names = {c["id"]: c["name"] for c in L["cast"]}
out = {"host": socket.gethostname(), "rows": []}
for r in V1["rows"]:
    rc = r["recall_choice"]
    row = {"qid": r["qid"], "kind": r["kind"], "near": rc["near"], "chosen": rc["chosen"], "argmax": rc["argmax"],
           "moved_by_tie": rc["chosen"] != rc["argmax"]}
    if r["kind"].startswith("R"):
        fa = F[P[r["qid"]]["fact"]]
        gold = sorted({i for t in fa["told"] if t["day"] <= 40 for i, x in enumerate(txt) if turns[t["turn"]].strip()[:40] in x})
        nm = names.get(fa["entity"], fa["entity"])
        row.update(gold=gold, entity=nm, n_entity_eps=sum(nm.lower() in x.lower() for x in txt),
                   chosen_gold=rc["chosen"] in gold, argmax_gold=rc["argmax"] in gold)
    out["rows"].append(row)
R = [x for x in out["rows"] if "gold" in x]
s = {"rows": len(out["rows"]), "moved_by_tie_all": sum(x["moved_by_tie"] for x in out["rows"]),
     "near_ge3_all": sum(x["near"] >= 3 for x in out["rows"]), "R_rows": len(R),
     "R_chosen_gold": sum(x["chosen_gold"] for x in R), "R_argmax_gold": sum(x["argmax_gold"] for x in R),
     "R_argmax_gold_lost_to_tie": sum(x["argmax_gold"] and not x["chosen_gold"] for x in R),
     "R_no_gold_found": sum(not x["gold"] for x in R)}
for lo, hi, k in ((0, 4, "entity_in_<=4_eps"), (5, 999, "entity_in_>=5_eps")):
    g = [x for x in R if lo <= x["n_entity_eps"] <= hi]
    s[k] = {"n": len(g), "chosen_gold": sum(x["chosen_gold"] for x in g), "argmax_gold": sum(x["argmax_gold"] for x in g)}
out["summary"] = s
json.dump(out, open("_scratch_mn/r2_design_cpu_read.json", "w"), indent=1)
print(json.dumps(s, indent=1))
