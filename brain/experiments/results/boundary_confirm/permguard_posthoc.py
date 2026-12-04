# Capability: Language
# Record: brain/research/2026-12-04-recollection-boundary-confirm-prereg.md (POST-HOC, labelled: weekly diagnosis)
# Expected-fail: none (a diagnostic)
import json, glob, collections
BAR = 0.873
files = sorted(glob.glob("brain/experiments/results/bstar12/qcr_s*.json")) + sorted(glob.glob("brain/experiments/results/rho6/qcr_s*.json"))
for m in (None, 0.0, 0.1, 0.2, 0.3):
    c = collections.Counter()
    for p in files:
        r = json.load(open(p))
        for x in r["rows"]:
            cs = x["cands"]; best = max(cs, key=lambda c_: c_["pre_rho"])
            fire = best["pre_rho"] >= BAR
            if not fire: continue
            perm = [c_["pre_rho"] for c_ in cs if c_["permanent"]]
            pb = max(perm) if perm else -9
            divert = pb >= BAR if m is None else (pb >= BAR and pb >= best["pre_rho"] - m)
            kind = "nova" if x.get("item") == "nova" else "dan" if x.get("item") == "dan" else x["kind"] if x["kind"] in ("H", "rotating", "never", "neardup") else "open/greet"
            good = best["source"] if kind not in ("never",) else False
            c[(kind, "divert" if divert else "boundary", "src-win" if best["source"] else "perm-win" if best["permanent"] else "other-win")] += 1
    print(f"\n== rule: divert iff a permanent candidate rho >= BAR" + ("" if m is None else f" and >= best - {m}"))
    for k in sorted(c): print("  ", k, c[k])
