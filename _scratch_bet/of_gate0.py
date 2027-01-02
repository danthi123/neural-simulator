"""BET-0102 gate 0 of Brain(own_fatigue): read arm R (meter) against arm B (chat6) free-running. Prints numbers only
(the replay JSONs hold owner text and stay under brain_data/). Writes nothing.

  .venv/bin/python _scratch_bet/of_gate0.py [--r brain_data/_bet/chat6d_R] [--b brain_data/_bet/chat6]

Rule (set before the run): R's replies equal B's byte for byte (else rerun B under the same harness first); mean pi over
B's repeat turns > mean pi over turns 1-4 in at least 4 of the looping seeds (B's D3), and the gate a > 0 on at least half
of the locked (= repeat) turns of the looping seeds, pooled. Otherwise KILL: do not run J or N.
"""
import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from brain.eval.chat_replay import repeat_turns  # noqa: E402

SEEDS = (42, 43, 44, 100, 101, 102)


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--r", default="brain_data/_bet/chat6d_R")
    ap.add_argument("--b", default="brain_data/_bet/chat6")
    a = ap.parse_args()
    same, higher, looping, locked, locked_on = True, 0, 0, 0, 0
    for s in SEEDS:
        with open(os.path.join(a.r, f"R_free_s{s}.json")) as fh:
            r = json.load(fh)
        with open(os.path.join(a.b, f"B_free_s{s}.json")) as fh:
            b = json.load(fh)
        differ = [t["turn"] for t, u in zip(r["turns"], b["turns"]) if t["reply"].encode() != u["reply"].encode()]
        identical = not differ and len(r["turns"]) == len(b["turns"])
        same &= identical
        of = {t["turn"]: t["own_fatigue"] for t in r["turns"]}
        rep = repeat_turns(b["turns"])
        early = mean([of[n]["pi"] for n in range(1, 5) if n in of and of[n]["pi"] is not None])
        late = mean([of[n]["pi"] for n in rep if of[n]["pi"] is not None])
        on = sum(of[n]["gate"] > 0 for n in rep)
        loop = bool(b["scores"]["D3"])
        other = [n for n in of if n not in rep and of[n]["pi"] is not None]   # printed only, not part of the rule
        gate_rep = mean([of[n]["gate"] for n in rep])
        on_other = sum(of[n]["gate"] > 0 for n in other)
        if loop:
            looping += 1
            higher += late > early
            locked += len(rep)
            locked_on += on
        print(f"seed {s:3d}: identical={identical} first_differing_turn={differ[0] if differ else None} B_D3={loop} "
              f"repeat_turns={len(rep)} pi_turns1-4={early:+.3f} pi_repeat={late:+.3f} gate_on={on}/{len(rep)} "
              f"mean_gate_repeat={gate_rep:.3f} gate_on_other={on_other}/{len(other)}")
    if not same:
        print("NOT READ: R's replies differ from B's. Rerun arm B under this harness and check determinism first.")
        return 2
    ok = higher >= 4 and locked > 0 and 2 * locked_on >= locked
    print(f"looping seeds {looping}; pi higher on repeat turns in {higher}; gate on {locked_on}/{locked} locked turns")
    print("GATE 0 PASS: queue J and N" if ok else "GATE 0 FAIL: KILL, do not run J or N")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
