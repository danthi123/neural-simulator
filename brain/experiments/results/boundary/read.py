# Capability: Language
# Record: brain/research/2026-12-04-recollection-boundary-prereg.md (pre-stated ENGAGEMENT / LEAD / KILL lines)
# Expected-fail: none (a reader)
"""Recollection-boundary read: pooled INTACT (banked in results/switch, = the B* reply rows) vs BOUNDARY over the 12 B*
lives, against the prereg lines (no refit).

Usage: python brain/experiments/results/boundary/read.py <bd_s*.json> ...
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ("content", "listener", "intr", "never_false", "abstain", "routed")


def m(a):
    s = a["summary"]
    return {"content": a["content"]["content"], "listener": a["listener_told"], "intr": s["open_intrusions"],
            "never_false": s["never_false"], "abstain": a["abstain_all"], "routed": a.get("routed", 0)}


def main(paths):
    I_, B_ = {k: 0 for k in KEYS}, {k: 0 for k in KEYS}
    eng = lis_ok = n = 0
    for p in paths:
        r = json.load(open(p))
        a = r["arms"]["BOUNDARY"]
        assert a.get("boundary"), "not a BOUNDARY arm"
        i = m(json.load(open(os.path.join(HERE, "..", "switch", f"sw_s{r['seed']}.json")))["arms"]["INTACT"])
        b = m(a)
        for k in KEYS:
            I_[k] += i[k]
            B_[k] += b[k]
        eng += b["routed"] >= 1
        lis_ok += b["listener"] >= i["listener"]
        n += 1
        print(f"s{r['seed']}: INTACT {i} | BOUNDARY {b}")
    print(f"\nPOOLED ({n} lives) INTACT   {I_}\n                 BOUNDARY {B_}")
    print(f"engagement: lives with >= 1 boundary turn {eng}/{n}; lives with listener >= INTACT {lis_ok}/{n}")
    if eng < 10:
        print("OUTCOME: UNDEFINED (engagement)")
        return
    lead = (B_["listener"] >= I_["listener"] + 8 and B_["content"] >= I_["content"] and B_["abstain"] <= I_["abstain"] + 3
            and B_["never_false"] <= I_["never_false"] and B_["intr"] <= I_["intr"] + 2 and lis_ok >= 8)
    kill = (B_["content"] <= I_["content"] - 6 or B_["listener"] <= I_["listener"] + 2
            or B_["abstain"] >= I_["abstain"] + 6)
    print(f"OUTCOME: {'KILL' if kill else 'LEAD' if lead else 'ANYTHING ELSE (report only)'}")


if __name__ == "__main__":
    main(sys.argv[1:])
