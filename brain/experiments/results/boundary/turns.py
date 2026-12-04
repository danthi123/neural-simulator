# Capability: Language
# Record: brain/research/2026-12-04-recollection-boundary-prereg.md (post-hoc turn-level breakdown, labelled)
# Expected-fail: none (a reader)
"""Per routed turn: right (ok) in INTACT vs BOUNDARY vs banked RHO (B* recall, slept on, no boundary) and RHOA0F (fresh);
gains / losses; whole-row changes on non-routed turns."""
import glob, json, os, sys
H = os.path.dirname(os.path.abspath(__file__))
g = l = same_ok = same_bad = nonrouted_changed = nonrouted_n = 0
tot = {"I": 0, "B": 0, "RHO": 0, "F": 0}
loss_ex, gain_ex = [], []
for p in sorted(sys.argv[1:]):
    r = json.load(open(p)); s = r["seed"]
    B = {x["you"]: x for x in r["arms"]["BOUNDARY"]["rows"]}
    I = {x["you"]: x for x in json.load(open(f"{H}/../switch/sw_s{s}.json"))["arms"]["INTACT"]["rows"]}
    bk = json.load(open(f"{H}/../bstar_reply/rr_s{s}.json"))["arms"]
    R = {x["you"]: x for x in bk["RHO"]["rows"]}; F = {x["you"]: x for x in bk["RHOA0F"]["rows"]}
    fired = {f["q"] for f in r["arms"]["BOUNDARY"]["rho_log"] if f["fire"]}
    for q in B:
        if q in fired:
            oi, ob = bool(I[q].get("ok")), bool(B[q].get("ok"))
            tot["I"] += oi; tot["B"] += ob; tot["RHO"] += bool(R[q].get("ok")); tot["F"] += bool(F[q].get("ok"))
            g += ob and not oi; l += oi and not ob; same_ok += oi and ob; same_bad += not oi and not ob
            if oi and not ob: loss_ex.append(f"s{s} {q[:30]!r}: I {I[q]['brain'][:45]!r} -> B {B[q]['brain'][:45]!r}")
            if ob and not oi and len(gain_ex) < 8: gain_ex.append(f"s{s} {q[:30]!r}: I {I[q]['brain'][:45]!r} -> B {B[q]['brain'][:45]!r}")
        else:
            nonrouted_n += 1; nonrouted_changed += B[q]["brain"] != I[q]["brain"]
print(f"routed turns right: INTACT {tot['I']} BOUNDARY {tot['B']} RHO(slept on) {tot['RHO']} fresh RHOA0F {tot['F']}")
print(f"gains {g} losses {l} both-right {same_ok} both-wrong {same_bad}; non-routed rows changed {nonrouted_changed}/{nonrouted_n}")
print("LOSSES:\n  " + "\n  ".join(loss_ex)); print("GAINS (first 8):\n  " + "\n  ".join(gain_ex))
