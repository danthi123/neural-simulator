#!/usr/bin/env bash
# Build the D3-A blind bundle from every res_d3a result (evaluation only). Key goes to _scratch_data/lives/uu/keys/d3a.key.json (judges never see it).
set -eu
cd /home/dant123/Projects/sim/_scratch/wt-mixday
PYTHONPATH=. /home/dant123/Projects/sim/.venv/bin/python -m brain.eval.uu_bundle --results _scratch_tu/res_d3a/*_c1_*.json --name d3a \
  --refs _scratch_data/lives/uu/refs --out _scratch_tu/judge_d3a
# scoring (after judges write judge1/2/3.json into _scratch_tu/judge_d3a/):
#   PYTHONPATH=. python -m brain.eval.uu_score --key _scratch_data/lives/uu/keys/d3a.key.json --j1 _scratch_tu/judge_d3a/judge1.json \
#     --j2 _scratch_tu/judge_d3a/judge2.json --j3 _scratch_tu/judge_d3a/judge3.json --v2 _scratch_uu/v2_cue_audit_dev.json --json _scratch_tu/d3a_score.json
