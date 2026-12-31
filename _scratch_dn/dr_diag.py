#!/usr/bin/env python3
"""DR recall-loss diagnosis (CPU, reads result JSONs only). Run from the worktree root: python3 -I _scratch_dn/dr_diag.py [dump|tables]."""
import json, os, re, sys, glob
sys.path.insert(0, os.getcwd())
from brain.eval import life_long as LL

ARMS = ["intact", "hippocampus-off", "consolidated-off", "both-off"]
RUNS = {("DD", 42): "_scratch_dn/res_dd/DV_{l}_s42.json", ("DV", 42): "_scratch_dn/res/DV_{l}_s42.json",
        ("D", 42): "_scratch_tu/res_d3b/D_{l}_s42.json", ("DV", 43): "_scratch_dn/six/res_aws/DV_{l}_s43.json",
        ("D", 43): "_scratch_dn/six/res_aws/D_{l}_s43.json"}
LIVES = {42: ["L-dev-03", "L-dev-04", "L-dev-05"], 43: ["L-dev-03"]}
RKINDS = set(LL.LW.R_KINDS)

def load():
    out = {}
    for (name, seed), pat in RUNS.items():
        for l in LIVES[seed]:
            out[(name, seed, l)] = json.load(open(pat.format(l=l)))
    return out

def life_file(l):
    return LL.load_life(f"_scratch_data/lives/{l}.json")

def llr_rows(d, cp, arm):
    return {r["qid"]: r for r in d["cp"][cp]["arms"][arm]["rows"] if r["kind"] in RKINDS}
