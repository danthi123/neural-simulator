# Capability: Language
# Record: brain/research/2026-12-04-speaker-switch-prereg.md (pre-stated ENGAGEMENT / LEAD / KILL lines)
# Expected-fail: none (a reader)
"""Speaker-switch read: pooled INTACT vs SWITCH over the 12 B* lives, against the prereg lines (no refit).

Usage: python brain/experiments/results/switch/read.py <sw_s*.json> ...
"""
import json
import sys


def m(a):
    s = a["summary"]
    return {"content": a["content"]["content"], "listener": a["listener_told"], "intr": s["open_intrusions"],
            "never_false": s["never_false"], "abstain": a["abstain_all"], "routed": a.get("routed", 0)}


def main(paths):
    R = [json.load(open(p)) for p in paths]
    tot = {k: {"content": 0, "listener": 0, "intr": 0, "never_false": 0, "abstain": 0, "routed": 0} for k in ("I", "S")}
    eng = lis_ok = 0
    for r in R:
        i, s = m(r["arms"]["INTACT"]), m(r["arms"]["SWITCH"])
        for k in tot["I"]:
            tot["I"][k] += i[k]
            tot["S"][k] += s[k]
        eng += s["routed"] >= 1
        lis_ok += s["listener"] >= i["listener"]
        print(f"s{r['seed']}: INTACT {i} | SWITCH {s}")
    I, S = tot["I"], tot["S"]
    print(f"\nPOOLED ({len(R)} lives) INTACT {I}\n                 SWITCH {S}")
    print(f"engagement: lives with >= 1 routed turn {eng}/{len(R)}; lives with listener >= INTACT {lis_ok}/{len(R)}")
    if eng < 10:
        print("OUTCOME: UNDEFINED (engagement)")
        return
    lead = (S["listener"] >= I["listener"] + 6 and S["content"] >= I["content"] - 6 and S["intr"] <= I["intr"] - 10
            and S["never_false"] <= I["never_false"] and S["abstain"] <= I["abstain"] + 3 and lis_ok >= 8)
    kill = S["content"] <= I["content"] - 15 or S["abstain"] >= I["abstain"] + 10
    print(f"OUTCOME: {'KILL' if kill else 'LEAD' if lead else 'ANYTHING ELSE (report only)'}")


if __name__ == "__main__":
    main(sys.argv[1:])
