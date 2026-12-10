# Capability: Lifelong learning
# Record: brain/research/2026-12-09-silent-synapse-refill-step0-prereg.md (Result 12-10)
# Expected-fail: same as the runner (prerequisite (c) stable block inputs, and a refill strong enough to express the block, may be missing); a non-GO is a verdict on the method
"""POST-HOC, LABELLED, REPORT-ONLY (written 12-10 after the registered read printed VOID; never the registered verdict).

The registered read is VOID for one reason: item ab17 (set C, seed 7) has no log-odds in any read, because its slot
"job" is the only item of that slot in the v1 test bank, so `silent_step0._logodds` has no same-slot foils. Set C's
log-odds enters no STOP / KILL / GO line (only report values). This read drops that one None from the C mean and
keeps every other VOID check. Run from the repo root:
    .venv/bin/python brain/experiments/results/silent_blocks_step0/posthoc_diagnostic.py
"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())
from brain.experiments import silent_blocks_step0 as M  # noqa: E402

D = os.path.dirname(os.path.abspath(__file__))
_orig_lo, _orig_check = M._lo, M.check_seed


def _lo(rows, s):
    if s == "C":
        rows = [r for r in rows if not (r["set"] == "C" and r["item"] == "ab17" and r.get("logodds") is None)]
    return _orig_lo(rows, s)


def _check(d, seed, stopped, problems):
    mine: list = []
    f = _orig_check(d, seed, stopped, mine)
    problems.extend(p for p in mine if "lacks an item" not in p)
    return f


M._lo, M.check_seed = _lo, _check
o = M.read(D)
print("POST-HOC DIAGNOSTIC (not the registered verdict)")
print("problems:", o["problems"])
print("verdict:", o.get("verdict"), "kills:", o.get("kills"), "gos:", o.get("gos"), "alt:", o.get("alt_verdicts"))
for s, v in (o.get("seeds") or {}).items():
    print(f"seed {s}: kill {v['kill']} go {v['go']}")
    print("  values:", json.dumps({k: x for k, x in v["values"].items() if k != "lo"}, default=str))
    print("  lo:", json.dumps(v["values"].get("lo")))
    print("  g0:", v["g0"])
    print("  report T-X A1:", v["report"].get("A1_T_minus_X"), "savings_in_steps:", v["report"].get("savings_in_steps"))
