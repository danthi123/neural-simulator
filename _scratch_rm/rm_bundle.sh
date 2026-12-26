#!/usr/bin/env bash
# Blind bundle for the reminding round (bars _scratch_rm/BARS.md): RN, RO (3090), R2 (reused, 3090), D (reused, 3090), and the AWS pair
# DN + D@aws (_scratch_rm/res_aws). Arm names hidden by uu_bundle; prefixes only in a copy. usage: rm_bundle.sh [name=rm] [outdir=_scratch_rm/judge]
set -eu
cd /home/dant123/Projects/sim/_scratch/wt-mixday
NAME=${1:-rm}; OUT=${2:-_scratch_rm/judge}; TMP=_scratch_rm/res_arm_$NAME
rm -rf $TMP; mkdir -p $TMP
python3 - "$TMP" <<'PY'
import glob, json, os, sys
tmp = sys.argv[1]
srcs = [("RN", "_scratch_rm/res/RN_L-dev-0[345]_s42.json"), ("RO", "_scratch_rm/res/RO_L-dev-0[345]_s42.json"),
        ("R2", "_scratch_cs/res/R2_L-dev-0[345]_s42.json"), ("D", "_scratch_tu/res_d3b/D_L-dev-0[345]_s42.json"),
        ("DN", "_scratch_rm/res_aws/DN_L-dev-0[345]_s42.json"), ("Daws", "_scratch_rm/res_aws/D_L-dev-0[345]_s42.json")]
for pre, pat in srcs:
    for f in sorted(glob.glob(pat)):
        d = json.load(open(f))
        if 14 not in [int(c) for c in d["cp"]]:
            print("skip (no cp14, unfinished):", f); continue
        for cp, rec in d["cp"].items():
            rec["uu"] = {f"{pre}:{a}": v for a, v in rec.get("uu", {}).items()}
        json.dump(d, open(os.path.join(tmp, pre + "_" + os.path.basename(f)), "w"))
PY
PYTHONPATH=. /home/dant123/Projects/sim/.venv/bin/python -m brain.eval.uu_bundle --results $TMP/*.json --name $NAME \
  --refs _scratch_data/lives/uu/refs --out $OUT
