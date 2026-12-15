# Capability: Episodic recall
# Record: brain/research/2026-12-13-hil-0b-prereg.md (Result: oracle toldlic ci 35 vs qlic 24; the gap is B* missing told
#         rows); brain/experiments/sb_explore.py (S_all-candidate licence, dev homes)
"""SB* reply EXPLORE (12-15, dev homes s200-205 ONLY; exploratory, no bar, no verdict).

Does a licence that finds told questions better than B* close the HIL gap to the oracle? HIL 0b's own harness
(hil_0b.run_home, unchanged code path) with two extra licence controls run as Brain(expression_mode="hilfix:0.75:0.0")
on flags given per heard turn:
  sblic   S_all top-1 candidate with S_all similarity >= 0.1 AND its B* rho >= 0.3 (read in sb_explore/sNNN.json)
  sbulic  sblic OR B* (max rho over the raw-S0 top 8 >= 0.873, the size bar; rmr_reads/sNNN.json), "?" rows only
Thresholds were chosen on these same homes (sb_explore_read), so nothing here is held-out.
Arms: unset (first Brain), hil:0.75:0.0 (source for qlic), qlic, toldlic (oracle), sblic, sbulic, damp:0.5.
hil_0b's fix_parts / fix_flags are wrapped in-process for the two new kinds only; hil_0b.py is not edited.
"""
from __future__ import annotations

import argparse
import json
import os
import re

from brain.experiments import hil_0b as H

ROOT = H.ROOT
DEV = (200, 201, 202, 203, 204, 205)
ARMS = ("unset", "hil:0.75:0.0", "qlic:0.75:0.0", "toldlic:0.75:0.0", "sblic:0.75:0.0", "sbulic:0.75:0.0",
        "damp:0.5")
SIM, RHO, BAR = 0.1, 0.3, 0.873
OUT = os.path.join(ROOT, "brain", "experiments", "results", "sb_reply_explore")

_orig_parts, _orig_flags = H.fix_parts, H.fix_flags
FLAGS: dict = {}   # seed -> [flag per battery turn] for "sblic" / "sbulic"


def licences(seed: int) -> dict:
    """{text: (sblic, sbulic)} from the dev reads of this home."""
    sb = json.load(open(os.path.join(ROOT, f"brain/experiments/results/sb_explore/s{seed}.json")))
    rr = json.load(open(os.path.join(ROOT, f"brain/experiments/results/rmr_reads/s{seed}.json")))
    bs = {r["text"]: (r["rho"] >= BAR and r["text"].endswith("?")) for r in rr["rows"]}
    out = {}
    for r in sb["rows"]:
        s = bool(r["sall"]) and r["sall"][0][1] >= SIM and r["sall"][0][2] >= RHO
        out[r["text"]] = (int(s), int(s or bs.get(r["text"], False)))
    return out


def fix_parts(arm):
    m = re.fullmatch(r"(sblic|sbulic):([0-9.]+):([0-9.]+)", arm)
    if m:
        return m.group(1), None, m.group(2), m.group(3)
    return _orig_parts(arm)


def fix_flags(arm, src_erm, seed):
    p = fix_parts(arm)
    if p and p[0] in ("sblic", "sbulic"):
        f = FLAGS[seed][p[0]]
        assert len(f) == len(src_erm), (len(f), len(src_erm))
        return list(f)
    return _orig_flags(arm, src_erm, seed)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    assert a.seed in DEV
    from brain.eval import life as L
    from brain.experiments.erm_s0 import paths_for
    from brain.experiments import rmr_reads as RR
    home = RR.home_of(a.seed)
    life_p, _ = paths_for(home)
    res = json.load(open(life_p))
    L.use_split(res.get("split", "dev"))
    night = max(n["night"] for n in res["nights"] if n.get("line", "trunk") == "trunk")
    qs = L.battery(a.seed, night, res["ledger"])
    lic = licences(a.seed)
    missing = [q["text"] for q in qs if q["text"] not in lic]
    assert not missing, f"battery rows without an SB* read: {missing}"
    FLAGS[a.seed] = {"sblic": [lic[q["text"]][0] for q in qs], "sbulic": [lic[q["text"]][1] for q in qs]}
    H.fix_parts, H.fix_flags = fix_parts, fix_flags
    H.check_arms = lambda arms: None   # the two new kinds are not in hil_0b's registered arm list
    cortex = RR._load_cortex(a.model, a.device)
    out = H.run_home(home, cortex, os.path.join(ROOT, "_scratch", "sb_reply"), arms=ARMS, stop_early=False)
    out["explore"] = {"sim": SIM, "rho": RHO, "bar": BAR, "flags": FLAGS[a.seed],
                      "kinds": [q["kind"] for q in qs]}
    os.makedirs(OUT, exist_ok=True)
    RR._write(out, os.path.join(OUT, f"s{a.seed}.json"))
    print(f"wrote s{a.seed} ({out['seconds']}s)")


if __name__ == "__main__":
    main()
