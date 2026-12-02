# Capability: Sleep consolidation
# Record: brain/research/2026-12-01-qkey-read.md (explore_qlive15b section: the read pre-stated before launch)
# Expected-fail: none for the read itself (a mechanical application of the pre-stated rules to keyed_read's cells)
"""The pre-stated explore_qlive15b read (Q1 dominates, Q2 dose) over a directory of qkey_sleep units.
python brain/experiments/results/explore_qlive15b/read_qlive.py <dir with *.json units>"""
import glob, json, os, sys
sys.path.insert(0, os.getcwd())
from brain.experiments.qkey_sleep import keyed_read

SEEDS = (10, 11, 12)


def main(d):
    units = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(d, "*.json")))]
    units = [u for u in units if isinstance(u, dict) and "probes" in u]
    cells, verdict, reasons = keyed_read(units, crit="keyed_correct", key_by="correct")
    for k in sorted(cells, key=str):
        print(k, {x: (round(y, 3) if isinstance(y, float) else y) for x, y in cells[k].items()})
    print("\n".join(r for r in reasons if "UNDEFINED" in r or "INSTRUMENT" in r))
    c = lambda arm, lr, s: cells.get((arm, lr, s))
    guard = [s for s in SEEDS if (c("q_own", 3e-5, s) or {}).get("n_keyed", 0) < 12]
    sham_missing = [s for s in SEEDS if c("q_sham", 3e-5, s) is None]
    sham_hi = [s for s in SEEDS if s not in sham_missing and c("q_sham", 3e-5, s)["keyed_correct"] > 0.15]
    if guard or len(sham_hi) >= 2 or len(sham_missing) >= 2:
        print(f"GUARD: K<12 seeds {guard}; sham>0.15 seeds {sham_hi}; sham missing {sham_missing} -> "
              "UNDEFINED/INSTRUMENT, nothing else read")
        return
    for arm in ("q_own", "tell_plus_q"):
        ok, why = True, []
        for s in SEEDS:
            q, L = c(arm, 3e-5, s), c("tell_ref", 5e-4, s)
            if q is None or L is None:
                ok = False; why.append(f"s{s} missing"); continue
            conds = {"keyed+0.25": q["keyed_correct"] >= L["keyed_correct"] + 0.25,
                     "false_recall": q["false_recall"] <= L["false_recall"],
                     "user_voice": q["user_voice"] <= L["user_voice"], "refusal": q["refusal"] <= L["refusal"]}
            if arm == "tell_plus_q":
                conds["toldonly>=live-1"] = q["toldonly_correct"] >= L["toldonly_correct"] - 1
            bad = [k for k, v in conds.items() if not v]
            ok &= not bad
            why.append(f"s{s} keyed {q['keyed_correct']:.2f} vs live {L['keyed_correct']:.2f}; fr {q['false_recall']} vs "
                       f"{L['false_recall']}; uv {q['user_voice']:.2f} vs {L['user_voice']:.2f}; ref {q['refusal']:.2f} vs "
                       f"{L['refusal']:.2f}; told-only {q['toldonly_correct']} vs {L['toldonly_correct']}; fails {bad}")
        print(f"Q1 {arm}: {'DOMINATES' if ok else 'not dominant'}\n  " + "\n  ".join(why))
    dose = [c("q_own", 1e-5, s) for s in SEEDS]
    q2 = all(x and x["keyed_correct"] >= 0.6 and x["false_recall"] <= 2 for x in dose)
    print("Q2 dose (q_own 1e-5):", "DOSE EFFECT" if q2 else "bleed comes with the storage",
          [(round(x["keyed_correct"], 2), x["false_recall"]) if x else None for x in dose])


if __name__ == "__main__":
    main(sys.argv[1])
