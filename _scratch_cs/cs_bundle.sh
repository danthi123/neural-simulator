#!/usr/bin/env bash
# Blind bundle for the carried-state round: RC (reader+carry), DC (default+carry), R2 (reader reset, new), D (default reset, reused D3-B s42).
# usage: cs_bundle.sh [name=cs] [outdir=_scratch_cs/judge]
set -eu
cd /home/dant123/Projects/sim/_scratch/wt-mixday
NAME=${1:-cs}; OUT=${2:-_scratch_cs/judge}; TMP=_scratch_cs/res_arm_$NAME
rm -rf $TMP; mkdir -p $TMP
python3 - "$TMP" <<'PY'
import glob, json, os, sys
tmp = sys.argv[1]
srcs = [("RC","_scratch_cs/res/RC_L-dev-0[345]_s42.json"),("DC","_scratch_cs/res/DC_L-dev-0[345]_s42.json"),
        ("R2","_scratch_cs/res/R2_L-dev-0[345]_s42.json"),("D","_scratch_tu/res_d3b/D_L-dev-0[345]_s42.json")]
for pre, pat in srcs:
    for f in sorted(glob.glob(pat)):
        d = json.load(open(f))
        if 14 not in [int(c) for c in d["cp"]]:
            print("skip (no cp14, unfinished):", f); continue
        for cp, rec in d["cp"].items():
            rec["uu"] = {f"{pre}:{a}": v for a, v in rec.get("uu", {}).items()}
        p = os.path.join(tmp, pre + "_" + os.path.basename(f))
        json.dump(d, open(p, "w"))
PY
PYTHONPATH=. /home/dant123/Projects/sim/.venv/bin/python -m brain.eval.uu_bundle --results $TMP/*.json --name $NAME \
  --refs _scratch_data/lives/uu/refs --out $OUT
