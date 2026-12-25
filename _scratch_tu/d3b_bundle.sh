#!/usr/bin/env bash
# Build the D3-B lived-UU blind bundle: R (reader brain) and D (default brain) result files per (life, seed) share one item, so arm names are
# prefixed R:/D: in a copy (res_d3b_arm/), then brain.eval.uu_bundle builds the bundle (arm names hidden from judges). Key: _scratch_data/lives/uu/keys/<name>.key.json
# usage: d3b_bundle.sh [name=d3b] [outdir=_scratch_tu/judge_d3b]
set -eu
cd /home/dant123/Projects/sim/_scratch/wt-mixday
NAME=${1:-d3b}; OUT=${2:-_scratch_tu/judge_d3b}; TMP=_scratch_tu/res_d3b_arm_$NAME
rm -rf $TMP; mkdir -p $TMP
python3 - "$TMP" <<'PY'
import glob, json, os, sys
tmp = sys.argv[1]
for f in sorted(glob.glob("_scratch_tu/res_d3b/[RD]_L-dev-*_s*.json")):
    b = os.path.basename(f); pre = b[0]
    d = json.load(open(f))
    if d.get("max_day") is not None and 14 not in [int(c) for c in d["cp"]]:
        print("skip (no cp14, unfinished):", f); continue
    for cp, rec in d["cp"].items():
        rec["uu"] = {f"{pre}:{a}": v for a, v in rec.get("uu", {}).items()}
    json.dump(d, open(os.path.join(tmp, b), "w"))
PY
PYTHONPATH=. /home/dant123/Projects/sim/.venv/bin/python -m brain.eval.uu_bundle --results $TMP/*.json --name $NAME \
  --refs _scratch_data/lives/uu/refs --out $OUT
# scoring (after judges write judge1/2/3.json into $OUT):
#   PYTHONPATH=. python -m brain.eval.uu_score --key _scratch_data/lives/uu/keys/$NAME.key.json --j1 $OUT/judge1.json --j2 $OUT/judge2.json --j3 $OUT/judge3.json --v2 _scratch_uu/v2_cue_audit_dev.json --json _scratch_tu/${NAME}_score.json
