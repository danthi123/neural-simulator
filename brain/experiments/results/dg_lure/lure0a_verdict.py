# Capability: Episodic recall
# Record: brain/research/2026-12-20-dg-separation-design.md (Design 1, Step 0a; record check there: dg-ca3-sparse-index, PREREQUISITES D.12)
# Attach a tools.verdict preconditions block to the lure Step 0a result (pattern: _scratch_cf/s0/confirm_verdict.py).
import json, os, sys, hashlib, datetime
sys.path.insert(0, ".")
from tools.verdict import Verdict
P = sys.argv[1]
R = json.load(open(P))
K = json.load(open("_scratch_cf/dg/lure_consts.json"))
bank_sha = hashlib.sha256(open("_scratch_cf/dg/lure_bank.json", "rb").read()).hexdigest()
frozen_sha, frozen_line = open("_scratch_cf/dg/lure_bank.sha256").read().split("\n")[:2]
t_frozen = datetime.datetime.fromisoformat(frozen_line.split()[1]).timestamp()
t_rows = os.path.getmtime("_scratch_cf/dg/rows_lure.pt")
recs = [r for r in R["records"] if r["fmt"] == "plain"]
v = Verdict("DG lure-gated assembly link, Design 1 Step 0a (fresh frozen bank, 6 dev stores)")
v.require("bank sha256 equals the frozen sha256", bank_sha == frozen_sha.split()[0])
v.require("bank frozen before the bank's rows were read", t_frozen < t_rows, note=f"frozen {frozen_line.split()[1]}, rows mtime {datetime.datetime.fromtimestamp(t_rows).isoformat()}")
v.reads("TAU", K, R["consts"]["TAU"]); v.reads("LAM", K, R["consts"]["LAM"]); v.reads("Z0", K, R["consts"]["Z0"])
v.require("trace_matrix recompute matches the asm0b reads' M (max |dM| < 1e-5 on all 6 stores)",
          max(R["trace_parity_max_abs_dM"].values()) < 1e-5)
v.require("G1 population exists: same-frame sibling assemblies (n > 0)",
          R["G1"]["same_frame_sibling_assemblies"], expect=lambda n: n > 0)
v.require("G2 population exists: new-frame update assemblies (n > 0)", R["G2"]["new_frame_update_assemblies"], expect=lambda n: n > 0)
v.require("G3 engagement: the 5 dev d2 fires are found on the committed code", R["G3"]["n"], expect=5)
v.control("gate reaches the link: same-frame sibling links, gated vs baseline",
          treatment=sum(r["gated_link"] for r in recs if r["cls"] == "sibling" and r["frame"] == "same"),
          control=sum(r["assembly"] for r in recs if r["cls"] == "sibling" and r["frame"] == "same"))
v.disabled("lived-exchange episodes in the gated bars",
           "G1/G2 read the plain stored form ('User: ...'), as the dev c6 stores hold it; in the lived-exchange form the "
           "frozen read blocks every lived assembly (report_only.lived_format), so this GO does not cover living-phase episodes")
v.disabled("entity identity", "row duplication reads schema; new-frame siblings pass the gate (report_only.new_frame_siblings)")
for g in ("G1", "G2", "G3"):
    v.require(f"{g} bar", R[g]["pass"])
R["verdict_record"] = v.decide(go=R["verdict"] == "GO")
R["preconditions"] = R["verdict_record"]["preconditions"]
json.dump(R, open(P, "w"), indent=1)
print(R["verdict_record"]["status"], R["verdict"])
