#!/usr/bin/env bash
# Blind bundle for the DR mixed-night EXPLORE (DR_BARS.md, B-a / B-h / B-v): MX = rebuild_mix (all four arms; its both-off arm is
# written unprefixed as both-off so V5 runs without a derived key), DD and D (intact and hippocampus-off), same judges. Arm names
# hidden by uu_bundle; prefixes only in a copy. usage: mx_bundle.sh [name=mx] [outdir=_scratch_dn/judge_mx]
set -eu
cd /home/dant123/Projects/sim/_scratch/wt-mixday
NAME=${1:-mx}; OUT=${2:-_scratch_dn/judge_mx}; TMP=_scratch_dn/res_arm_$NAME
rm -rf $TMP; mkdir -p $TMP
python3 - "$TMP" <<'PY'
import glob, json, os, sys
tmp = sys.argv[1]
srcs = [("MX", "_scratch_dn/res_dr/MX_L-dev-0[345]_s42.json", None),
        ("DD", "_scratch_dn/res_dd/DV_L-dev-0[345]_s42.json", ("intact", "hippocampus-off")),
        ("D", "_scratch_tu/res_d3b/D_L-dev-0[345]_s42.json", ("intact", "hippocampus-off"))]
for pre, pat, keep in srcs:
    for f in sorted(glob.glob(pat)):
        d = json.load(open(f))
        if 14 not in [int(c) for c in d["cp"]]:
            print("skip (no cp14, unfinished):", f); continue
        for cp, rec in d["cp"].items():
            rec["uu"] = {("both-off" if pre == "MX" and a == "both-off" else f"{pre}:{a}"): v for a, v in rec.get("uu", {}).items() if keep is None or a in keep}
        json.dump(d, open(os.path.join(tmp, pre + "_" + os.path.basename(f)), "w"))
PY
PYTHONPATH=. /home/dant123/Projects/sim/.venv/bin/python -m brain.eval.uu_bundle --results $TMP/*.json --name $NAME \
  --refs _scratch_data/lives/uu/refs --out $OUT
