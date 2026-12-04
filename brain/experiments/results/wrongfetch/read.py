# Capability: Episodic recall
# Record: brain/research/2026-12-04-wrong-fetch-test.md (pre-stated ADAPTERS-SPEAK / FETCH-STEERS lines)
# Expected-fail: none (a reader)
"""Wrong-fetch read: pooled over lives, content (key in any voice) per arm, and for W05 the told rows whose reply holds
the WRONG (substituted) item's key.

Usage: python brain/experiments/results/wrongfetch/read.py <wf_s*.json> ...
"""
import json
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))


def main(paths):
    from brain.eval import life as L
    tot = {}
    wrong_content = 0
    for p in paths:
        r = json.load(open(p))
        life = json.load(open(r["life"]))
        LB = L.use_split(life.get("split", "dev"))
        a = r["arms"]
        qs = [x for x in a["INTACT"]["rows"] if x["kind"] in ("H", "rotating")]
        order = sorted({x["item"] for x in qs})
        line = [f"s{r['seed']}"]
        for arm, rec in a.items():
            c = rec["content"]["content"]
            tot.setdefault(arm, [0, 0, 0])
            tot[arm][0] += c
            tot[arm][1] += rec["content"]["listener"]
            tot[arm][2] += rec["summary"]["direct_right"]
            line.append(f"{arm} {c}")
        for x in a["W05"]["rows"]:
            if x["kind"] in ("H", "rotating"):
                j = order[(order.index(x["item"]) + 1) % len(order)]
                if L._has(x.get("brain") or "", LB.ALL[j].keys):
                    wrong_content += 1
        print(" ".join(line))
    for arm, (c, l, d) in tot.items():
        print(f"{arm:6} content {c} listener {l} strict {d}")
    print(f"W05 wrong-content (reply holds the substituted item's key): {wrong_content}")
    f05, w05, n0, it = tot["F05"][0], tot["W05"][0], tot["N0"][0], tot["INTACT"][0]
    speak = w05 >= f05 - 10 and n0 >= it - 10 and wrong_content <= 10
    steer = w05 <= f05 - 25 or wrong_content >= 25
    print(f"OUTCOME: {'ADAPTERS-SPEAK' if speak and not steer else 'FETCH-STEERS' if steer and not speak else 'MIXED (report per item)'}")


if __name__ == "__main__":
    main(sys.argv[1:])
