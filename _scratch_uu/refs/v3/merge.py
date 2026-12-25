"""Merge v3 dev refs (generic/informed/recited json) into <life>.refs.json (uu-refs/1) for uu_bundle --refs."""
import json, os, sys
V = "_scratch_uu/refs/v3"
g = json.load(open(f"{V}/generic_dev.json"))
inf = json.load(open(f"{V}/informed_dev.json")); rec = json.load(open(f"{V}/recited_dev.json"))
meta = {"model": "claude-sonnet-5-5 (single agent; sibling v3 writer, not isolated per probe)", "date": "2026-12-24",
        "protocol": "generic from question text only (generic_dev.json); informed/recited from target facts as told at the first checkpoint (informed_dev.json, recited_dev.json)",
        "caveat": "one author wrote generic, informed and recited (isolation by discipline). Replaces the single-author pilot refs for L-dev-04; the pilot refs (UU v1) are kept in refs/pilot/. Informed refs may contain details taken from the probe's informed note that are not in a target fact (e.g. Ffion's dad in work shorts); V3 judges may flag them as invention.",
        "sources": ["generic_dev.json", "informed_dev.json", "recited_dev.json"]}
for lid in ["L-dev-03", "L-dev-04", "L-dev-05"]:
    U = json.load(open(f"_scratch_data/lives/uu/{lid}.uu.json"))
    refs, miss = {}, []
    for p in U["probes"]:
        k = f"{lid}:{p['id']}"; r = {}
        if k in g: r["generic"] = g[k]
        else: miss.append(("generic", p["id"]))
        if p["type"] in ("uu", "uu-cued"):
            t = inf["refs"][lid].get(p["id"]);
            if t: r["informed"] = t
            else: miss.append(("informed", p["id"]))
        if p["type"] == "uu-cued":
            t = rec["refs"][lid].get(p["id"])
            if t: r["recited"] = t
            else: miss.append(("recited", p["id"]))
        refs[p["id"]] = r
    out = {"schema": "uu-refs/1", "life_id": lid, "uu_file_version": U.get("version"), "written_by": meta, "refs": refs}
    for d in (f"{V}/merged", "_scratch_data/lives/uu/refs"):
        json.dump(out, open(f"{d}/{lid}.refs.json", "w"), indent=1)
    from collections import Counter
    print(lid, len(refs), Counter(k for r in refs.values() for k in r), "missing", miss)
