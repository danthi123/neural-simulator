# Attach a tools.verdict preconditions block to the asm CONFIRM evaluation (the verdict must carry what earned it).
import json, sys
sys.path.insert(0, ".")
from tools.verdict import Verdict
P = sys.argv[1]
R = json.load(open(P))
e1 = json.load(open("_scratch_cf/confirm/e1_gate.json"))
v = Verdict("asm CONFIRM (Brain recall_assembly_tie, 24 lives, dev + test2)")
v.require("B0 baseline reproduction (4 lives, +-1 R/E/U, >= 28/30 replies)", R["B0"]["pass"])
v.require("E1 night table used and equal to a lazy rebuild (amended tolerance)", e1["pass"])
v.require("no VOID condition", not R["void"])
for sp, S in R["splits"].items():
    v.require(f"{sp}: engagement, >= 6 fires on update rows", S["engagement"]["fires_update"] >= 6)
    v.require(f"{sp}: lesion rows carry no asm record (L2)", S["rules"]["L2"])
    v.control(f"{sp}: reply lesion (switch off on the same trunk)", treatment=S["pooled"]["U"], control=S["pooled"]["U"] - S["lesion"]["lost_update_gain"])
    v.require(f"{sp}: every rule P,S1,G1-G8,A4,L1-L3", all(S["rules"].values()))
v.require("W1 weekly correct recalls asm >= off", R["W1"]["pass"])
v.require("W2 blind read does not prefer the baseline on both", R["W2"]["pass"])
v.decide(go=R["verdict"] == "PASS")
R["verdict_record"] = v.to_dict()
R["preconditions"] = R["verdict_record"]["preconditions"]
json.dump(R, open(P, "w"), indent=1)
print(R["verdict_record"].get("verdict"), R["verdict"])
