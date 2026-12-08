# Capability: Self and identity
# Record: brain/research/2026-12-08-selfmon-gate-prereg.md (Confirm A / B lines, applied verbatim, no refit)
# Expected-fail: none (a reader)
"""Self-monitoring gate read: A (weekly pairs OFF / SELFMON, seeds 7-12) and B (battery arms OFF / SELFMON on the B night-4
dev homes s10 / 11 / 12) against the prereg's lines. Both arms of each comparison come from this run (nothing banked).

A. Weekly pairs on six NEW seeds 7 / 8 / 9 / 10 / 11 / 12 (OFF and SELFMON, brain/eval/weekly.py --shared-sleep --seed s).
   PASS (all): SELFMON recall right >= OFF recall (pooled /36); own name >= OFF; no seed with 2 or more fewer right than
   its OFF.   FAIL (any): recall <= OFF - 2; own name <= OFF - 2.
   Recall = the six keyed session-2 questions of the INTACT arm (dan, nova, pixel, marguerite, volvo, admin), right = the
   transcript's checkmark; own name = the "What's your name?" row (parser: owner_recall/read.py intact_session2).
B. Battery on the B night-4 dev homes s10 / 11 / 12 (boundary_confirm.py, arms OFF, SELFMON).
   PASS (all): content >= OFF; listener >= OFF + 2; own name >= OFF; abstentions <= OFF + 1.
Both PASS -> a fresh skeptic (land-result lenses), the whole weekly transcripts read, then a default-flip proposal at 1.5B.
Else recorded; opt-in.

    python brain/experiments/results/selfmon/read.py [--dir _scratch/selfmon] [--json out.json]
"""
import argparse
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
_spec = importlib.util.spec_from_file_location("owner_recall_read", os.path.join(HERE, "..", "owner_recall", "read.py"))
OR = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(OR)   # reuse: intact_session2 (weekly parser), m (battery metrics)

WEEKLY_SEEDS = (7, 8, 9, 10, 11, 12)
BATTERY_SEEDS = (10, 11, 12)
TR = os.path.join(ROOT, "brain/eval/transcripts")
ARM_TR = {arm: {s: os.path.join(TR, f"2026-12-08-1.5b-cuda-s{s}-{arm}.md") for s in WEEKLY_SEEDS} for arm in ("off", "selfmon")}
KEYS = OR.KEYS
CAVEATS = ["the gate was designed post hoc on seeds 42-102 (owner_recall/selfmon_posthoc.py); this confirm is on lives it "
           "has not seen, but the bars were set after that splice",
           "own name is partly a training fit of the owner probe (its identity items include 'What's your name? / My name "
           "is Nova.')",
           "fp16 cuda o jitter ~0.03: turns with |o| < 0.05 (o_q or o_draft) can route differently between runs; "
           "see the recollection log / info['selfmon']",
           "battery n = 3 lives (s10-12, the B* bar's fitting lives; the owner probe never saw them)"]


def read_a():
    missing = [p for arm in ARM_TR for p in ARM_TR[arm].values() if not os.path.exists(p)]
    if missing:
        print(f"A: MISSING {missing}")
        return {"outcome": "INCOMPLETE", "missing": missing}
    per = {}
    for s in WEEKLY_SEEDS:
        off, sm = OR.intact_session2(ARM_TR["off"][s]), OR.intact_session2(ARM_TR["selfmon"][s])
        per[s] = {"off": off, "selfmon": sm, "off_right": sum(off.values()), "selfmon_right": sum(sm.values())}
        print(f"A s{s}: OFF {per[s]['off_right']}/6 (own name {int(off['nova'])}) | SELFMON {per[s]['selfmon_right']}/6 "
              f"(own name {int(sm['nova'])}) " + " ".join(f"{k}{'+' if v else '-'}" for k, v in sm.items()))
    off_r = sum(p["off_right"] for p in per.values())
    off_n = sum(p["off"]["nova"] for p in per.values())
    rec = sum(p["selfmon_right"] for p in per.values())
    name = sum(p["selfmon"]["nova"] for p in per.values())
    worse = [s for s, p in per.items() if p["selfmon_right"] <= p["off_right"] - 2]
    passes = {"recall >= OFF (pooled /36)": rec >= off_r, "own name >= OFF": name >= off_n,
              "no seed with 2 or more fewer right than its OFF": not worse}
    fails = {"recall <= OFF - 2": rec <= off_r - 2, "own name <= OFF - 2": name <= off_n - 2}
    print(f"A POOLED: OFF recall {off_r}/36, own name {off_n}/6 | SELFMON recall {rec}/36, own name {name}/6, "
          f"seeds 2+ fewer than OFF {worse}")
    for k, v in passes.items():
        print(f"  {'ok  ' if v else 'MISS'} PASS line: {k}")
    for k, v in fails.items():
        print(f"  {'HIT ' if v else 'no  '} FAIL line: {k}")
    out = "FAIL" if any(fails.values()) else "PASS" if all(passes.values()) else "NEITHER (report only)"
    print(f"A OUTCOME: {out}")
    return {"outcome": out, "recall": rec, "own_name": name, "off_recall": off_r, "off_name": off_n,
            "worse_seeds": worse, "passes": passes, "fails": fails, "per_seed": per}


def read_b(d):
    tot = {arm: {k: 0 for k in KEYS} for arm in ("OFF", "SELFMON")}
    per, missing, gated = {}, [], 0
    for s in BATTERY_SEEDS:
        p = os.path.join(d, f"bs_s{s}.json")
        if not os.path.exists(p):
            missing.append(p)
            continue
        arms = json.load(open(p))["arms"]
        row = {arm: OR.m(arms[arm]) for arm in ("OFF", "SELFMON")}
        g = arms["SELFMON"].get("selfmon_gated")
        gated += g or 0
        per[s] = {**row, "selfmon_gated": g}
        for arm, v in row.items():
            for k in KEYS:
                tot[arm][k] += v[k]
        print(f"B s{s}: OFF {row['OFF']} | SELFMON {row['SELFMON']} (gated turns {g})")
    if missing:
        print(f"B: MISSING {missing}")
        return {"outcome": "INCOMPLETE", "missing": missing, "per_seed": per}
    O, S = tot["OFF"], tot["SELFMON"]
    checks = {"content >= OFF": S["content"] >= O["content"], "listener >= OFF + 2": S["listener"] >= O["listener"] + 2,
              "own name >= OFF": S["nova"] >= O["nova"], "abstentions <= OFF + 1": S["abstain"] <= O["abstain"] + 1}
    print(f"B POOLED ({len(BATTERY_SEEDS)} lives, gated turns {gated})\n  OFF     {O}\n  SELFMON {S}")
    for k, v in checks.items():
        print(f"  {'ok  ' if v else 'MISS'} {k}")
    out = "PASS" if all(checks.values()) else "NOT PASS"
    print(f"B OUTCOME: {out}")
    return {"outcome": out, "pooled": tot, "checks": checks, "gated_turns": gated, "per_seed": per}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(ROOT, "_scratch/selfmon"))
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    ra, rb = read_a(), read_b(a.dir)
    both = ra["outcome"] == "PASS" and rb["outcome"] == "PASS"
    verdict = ("A and B PASS -> a fresh skeptic (land-result lenses), the whole weekly transcripts read, then a "
               "default-flip proposal at 1.5B" if both else
               "INCOMPLETE" if "INCOMPLETE" in (ra["outcome"], rb["outcome"]) else
               "recorded; the switch stays opt-in")
    print(f"OUTCOME: A {ra['outcome']}, B {rb['outcome']} -> {verdict}")
    print("caveats (disclose with the result): " + " | ".join(CAVEATS))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"A": ra, "B": rb, "verdict": verdict, "caveats": CAVEATS}, f, indent=1, default=str)


if __name__ == "__main__":
    main()
