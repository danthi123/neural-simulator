#!/usr/bin/env bash
# Build the reader-v2 C1 blind bundle (bars: _scratch_tu/V2_BARS.md section C): g1l base, v1 r42 and v1 r102 rows from D3-A (same harness) plus the
# v2 rows (res_v2), eval seeds 42 and 102, dev lives 03/04/05. Arm names hidden from judges; key: _scratch_data/lives/uu/keys/v2.key.json
set -eu
cd /home/dant123/Projects/sim/_scratch/wt-mixday
F=$(ls _scratch_tu/res_d3a/L-dev-0[345]_c1_g1l_{base,r42,r102}_s{42,102}.json _scratch_tu/res_v2/L-dev-0[345]_c1_g1l_v2r*_s*.json)
echo "$F" | wc -l
PYTHONPATH=. /home/dant123/Projects/sim/.venv/bin/python -m brain.eval.uu_bundle --results $F --name v2 --refs _scratch_data/lives/uu/refs --out _scratch_tu/judge_v2
# scoring (after judges write judge1/2/3.json into _scratch_tu/judge_v2/):
#   PYTHONPATH=. python -m brain.eval.uu_score --key _scratch_data/lives/uu/keys/v2.key.json --j1 _scratch_tu/judge_v2/judge1.json \
#     --j2 _scratch_tu/judge_v2/judge2.json --j3 _scratch_tu/judge_v2/judge3.json --v2 _scratch_uu/v2_cue_audit_dev.json --json _scratch_tu/v2_score.json
