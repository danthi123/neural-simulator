# Capability: Language
# Record: brain/research/2026-12-04-recollection-boundary-confirm-prereg.md (pre-stated ENGAGEMENT / CONFIRMED / FAIL)
# Expected-fail: none (a reader)
"""Six-seed confirm read: OFF vs GUARD (PLAIN reported), pooled, against the prereg lines (no refit). The blind
whole-transcript verdicts (GUARD better / same / worse per seed) come from --transcript <json {seed: verdict}>.

Usage: python brain/experiments/results/boundary_confirm/read.py bc_s*.json [--transcript verdicts.json]
"""
import argparse
import json

KEYS = ("content", "listener", "nova", "intr", "never_false", "abstain", "boundary")


def m(a):
    s = a["summary"]
    return {"content": a["content"]["content"], "listener": a["listener_told"], "nova": a["nova_ok"],
            "intr": s["open_intrusions"], "never_false": s["never_false"], "abstain": a["abstain_all"],
            "boundary": a["boundary_turns"]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--transcript", default=None)
    a = ap.parse_args(argv)
    tot = {arm: {k: 0 for k in KEYS} for arm in ("OFF", "GUARD", "PLAIN")}
    eng = lis_ok = n = 0
    for p in sorted(a.files):
        r = json.load(open(p))
        row = {arm: m(r["arms"][arm]) for arm in ("OFF", "GUARD", "PLAIN") if arm in r["arms"]}
        for arm, v in row.items():
            for k in KEYS:
                tot[arm][k] += v[k]
        eng += row["GUARD"]["boundary"] >= 1
        lis_ok += row["GUARD"]["listener"] >= row["OFF"]["listener"]
        n += 1
        print(f"s{r['seed']}: " + " | ".join(f"{arm} {v}" for arm, v in row.items()))
    O, G = tot["OFF"], tot["GUARD"]
    print(f"\nPOOLED ({n} seeds)\n  OFF   {O}\n  GUARD {G}\n  PLAIN {tot['PLAIN']} (report only)")
    print(f"engagement: seeds with >= 1 boundary turn {eng}/{n}; seeds with listener >= OFF {lis_ok}/{n}")
    tv = json.load(open(a.transcript)) if a.transcript else None
    if tv:
        better_same = sum(v in ("better", "same") for v in tv.values())
        worse = sum(v == "worse" for v in tv.values())
        print(f"blind transcript read: better-or-same {better_same}/{len(tv)}, worse {worse}/{len(tv)} ({tv})")
    if eng < 5:
        print("OUTCOME: UNDEFINED (engagement)")
        return
    if tv is None:
        print("OUTCOME: PENDING (the blind transcript read is part of the line)")
        return
    conf = (G["listener"] >= O["listener"] + 5 and G["content"] >= O["content"] and G["nova"] >= O["nova"] - 1
            and G["abstain"] <= O["abstain"] + 2 and G["never_false"] <= O["never_false"] + 1 and G["intr"] <= O["intr"] + 1
            and lis_ok >= 5 and better_same >= 4 and worse <= 1)
    fail = (G["listener"] <= O["listener"] + 1 or G["content"] <= O["content"] - 3 or G["nova"] <= O["nova"] - 2
            or G["abstain"] >= O["abstain"] + 3 or worse >= 3)
    print(f"OUTCOME: {'FAIL' if fail else 'CONFIRMED' if conf else 'ANYTHING ELSE (report only)'}")


if __name__ == "__main__":
    main()
