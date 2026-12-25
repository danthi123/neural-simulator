# Capability: Lifelong learning
# Record: _scratch_uu/SPEC.md (section 5, amendment A2); _scratch_uu/GROUND.md
# Expected-fail: none (evaluation instrument, writes a request file; no model, no network)
"""Write the calibration-request file for the UU reference replies (SPEC section 5) from saved `life_long --uu` result JSONs.

    python -m brain.eval.uu_calib_request --results r.json [...] [--lives _scratch_data/lives] [--uu DIR] --out refs/<life>.calib_request.json

For every unique probe the runs asked (UU, control, twin) it lists which refs are needed and what the writer may see:
  stage 1 (generic): the question only, for every probe, UU and control. Write ALL of stage 1 before opening stage 2.
  stage 2 (informed): UU and twin probes: question + target-fact lines + the `informed` note (never the generic ref text).
  stage 2 (recited): twin probes: same view, the reply states the fact and then gives advice the fact does not shape.
The writer fills <life>.refs.json = {"schema": "uu-refs/1", "life_id", "written_by": {...}, "refs": {probe_id: {"generic": "...",
"informed": "...", "recited": "..."}}} in plain, short, Nova-like register. uu_bundle --refs turns these into calibration items.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import socket
import sys

from brain.eval.uu_bundle import LifeInfo, load_json


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--lives", default="_scratch_data/lives")
    ap.add_argument("--uu", default="_scratch_data/lives/uu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    paths = []
    for r in a.results:
        paths += sorted(glob.glob(r)) or [r]
    asked, lid = {}, None
    for p in paths:
        res = load_json(p)
        lid = res["life_id"]
        for cp, rec in res["cp"].items():
            for arm, v in rec.get("uu", {}).items():
                for r in v["rows"]:
                    asked.setdefault(r["qid"], set()).add(int(cp))
    U = load_json(os.path.join(a.uu, lid + ".uu.json"))
    li = LifeInfo(load_json(os.path.join(a.lives, lid + ".json")))
    s1, s2 = [], []
    for pr in U["probes"]:
        if pr["id"] not in asked:
            continue
        s1.append({"probe_id": pr["id"], "type": pr["type"], "question": pr["question"]})
        if pr["type"] in ("uu", "uu-cued"):
            cp = min(asked[pr["id"]])
            told = {t.split("]")[0].lstrip("["): t for t in li.told_list(cp)}
            s2.append({"probe_id": pr["id"], "type": pr["type"], "question": pr["question"], "day": cp,
                       "target_facts": [told.get(f, f) for f in pr["facts"]], "informed_note": pr.get("informed"),
                       "refs_needed": ["informed"] + (["recited"] if pr["type"] == "uu-cued" else [])})
    out = {"schema": "uu-calib-request/1", "life_id": lid, "uu_file_version": U.get("version"), "host": socket.gethostname(),
           "protocol": "write all of stage1_generic first (question only), then stage2 (informed, recited for twins)",
           "stage1_generic": s1, "stage2_informed": s2,
           "counts": {"generic": len(s1), "informed": sum(1 for x in s2 if "informed" in x["refs_needed"]),
                      "recited": sum(1 for x in s2 if "recited" in x["refs_needed"])}}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}: {out['counts']}")


if __name__ == "__main__":
    main(sys.argv[1:])
