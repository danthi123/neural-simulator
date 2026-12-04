# Capability: Memory selection (pattern completion and separation)
# Record: brain/research/2026-12-04-bstar-confirm-prereg.md (frozen rule B*, pre-stated LEAD-CONFIRMED / FAIL lines)
# Expected-fail: none (a reader)
"""B* confirm read: rank the raw-S0 top 8 by pretrained rho, fire iff the winner's rho >= 0.873 (frozen), against today's
real competition (native weighted winner over all episodes + FAMILIARITY / MARGIN, logged by qcr_diag) on the same homes.
Told rows split into rotating (primary), rotating items unseen in DEV / SIX (secondary), fixed items (reported only).

Usage: python brain/experiments/results/qcr/read_bstar.py <qcr json per life> ...
"""
import collections
import json
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))

BAR = 0.873
FIXED = {"pixel", "marguerite", "volvo", "admin"}
# rotating items already seen on the DEV (s10-12) and SIX (s42-102) homes: a new life's rotating item outside this set is
# "unseen" (secondary read); filled from the seen JSONs at run time
SEEN_FILES = [f"brain/experiments/results/qcr/qcr2_s{s}.json" for s in (10, 11, 12)] + \
             [f"brain/experiments/results/rho6/qcr_s{s}.json" for s in (42, 43, 44, 100, 101, 102)]


TOLD_AWARE = "--told-aware" in sys.argv   # post-hoc reader fix (12-04, skeptic): a near-dup row whose fact the life
#   told by the probe night is a TOLD row (life.run_battery marks it told=True), not a false-fire row; default off = as registered


def _told_neardup(x, ledger_told):
    return x["kind"] == "neardup" and x["item"] in ledger_told


def kind(x):
    k = x["kind"]
    if k == "neardup_told":
        return None
    if k in ("H", "rotating"):
        return None if x["no_telling"] else "told"
    return "open" if k.startswith("open") else k


def bstar(x):
    c = max(x["cands"], key=lambda c: c["pre_rho"])
    return c, c["pre_rho"] >= BAR


def native(x):
    return x["native_fires"], bool(x["native_fires"] and x["native_winner"] in x["sources"])


def main(paths):
    seen = set()
    for f in SEEN_FILES:
        for x in json.load(open(f))["rows"]:
            if kind(x) == "told":
                seen.add(x["item"])
    paths = [p for p in paths if not p.startswith("--")]
    R = [json.load(open(p)) for p in paths]
    if TOLD_AWARE:
        from brain.eval import life as L
        for r in R:
            life = json.load(open(r["life"])) if os.path.exists(r["life"]) else None
            told = set()
            if life is not None:
                for k, v in life["ledger"].items():
                    td = v.get("told_days") or []
                    if td and min(td) <= r["night"]:
                        told.add(k)
            for x in r["rows"]:
                if x["kind"] == "neardup" and x["item"] in told:
                    x["kind"] = "neardup_told"     # excluded from false fires; reported
                    x["no_telling"] = True
    T = collections.Counter()
    ff = {"B": collections.Counter(), "N": collections.Counter()}
    nk = collections.Counter()
    lives_ok = 0
    for r in R:
        per = collections.Counter()
        for x in r["rows"]:
            k = kind(x)
            if k is None:
                continue
            c, fire = bstar(x)
            nf, nhit = native(x)
            if k == "told":
                grp = "fixed" if x["item"] in FIXED else "rot"
                groups = [grp] + (["unseen"] if grp == "rot" and x["item"] not in seen else [])
                b_out = "SILENT" if not fire else ("HIT" if c["source"] else "WRONG")
                n_out = "SILENT" if not nf else ("HIT" if nhit else "WRONG")
                for g in groups:
                    T[(g, "B", b_out)] += 1
                    T[(g, "N", n_out)] += 1
                    T[(g, "n")] += 1
                if grp == "rot":
                    per[("B", b_out)] += 1
                    per[("N", n_out)] += 1
            else:
                nk[k] += 1
                ff["B"][k] += fire
                ff["N"][k] += nf
        lives_ok += per[("B", "HIT")] >= per[("N", "HIT")]
        print(f"s{r['seed']}: rotating B* HIT {per[('B', 'HIT')]} WRONG {per[('B', 'WRONG')]} | today HIT {per[('N', 'HIT')]} "
              f"WRONG {per[('N', 'WRONG')]}")
    for g in ("rot", "unseen", "fixed"):
        print(f"{g:7} n {T[(g, 'n')]} | B* HIT {T[(g, 'B', 'HIT')]} WRONG {T[(g, 'B', 'WRONG')]} SILENT {T[(g, 'B', 'SILENT')]} | "
              f"today HIT {T[(g, 'N', 'HIT')]} WRONG {T[(g, 'N', 'WRONG')]} SILENT {T[(g, 'N', 'SILENT')]}")
    print("false fires B* / today:", {k: f"{ff['B'][k]}/{nk[k]} vs {ff['N'][k]}/{nk[k]}" for k in nk})
    rb, rn = T[("rot", "B", "HIT")], T[("rot", "N", "HIT")]
    rbw, rnw = T[("rot", "B", "WRONG")], T[("rot", "N", "WRONG")]
    ub, un, ubw = T[("unseen", "B", "HIT")], T[("unseen", "N", "HIT")], T[("unseen", "B", "WRONG")]
    og_b = ff["B"]["open"] + ff["B"]["greet"]
    n_og = nk["open"] + nk["greet"]
    each_le = all(ff["B"][k] <= ff["N"][k] for k in nk)
    lead = (rb >= rn + 4 and rb >= T[("rot", "n")] / 2 and rbw <= 2 and rbw <= rnw - 3 and ub >= un + 2 and ubw <= 1
            and ff["B"]["never"] <= 4 * len(R) / 12 and ff["B"]["neardup"] <= 3 * len(R) / 12 and og_b <= max(1, n_og / 84)
            and each_le and lives_ok >= 0.75 * len(R))
    fail = rb <= rn + 1 or rbw >= 4 or ff["B"]["never"] >= 7 or ff["B"]["neardup"] >= 5 or og_b >= 3
    print(f"lives with rotating B* HIT >= today: {lives_ok}/{len(R)}")
    print(f"OUTCOME: {'FAIL' if fail else 'LEAD-CONFIRMED' if lead else 'ANYTHING ELSE (report only)'}")


if __name__ == "__main__":
    main(sys.argv[1:])
