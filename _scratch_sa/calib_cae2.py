"""cae2 theta calibration: DEV rows only (S1, S3 of step0_cae.json). Writes calib_cae2.json. Rule: DESIGN in
brain/research/2026-12-24-cae2.md section 2.3."""
import json, os
H = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(H, "step0_cae.json")))["rows"]
a = [r["s"] for r in R["S1"]]; t = [r["s"] for r in R["S3"]]
best = None
for th in sorted(set(a + t)):
    ar = sum(x >= th for x in a) / len(a); tr = sum(x < th for x in t) / len(t)
    if tr < 0.97: continue
    ba = (ar + tr) / 2
    if best is None or ba >= best[0]:
        best = (ba, th, ar, tr)
ba, th, ar, tr = best
out = {"theta": th, "balanced_acc": ba, "ask_rate_S1dev": ar, "tell_rate_S3dev": tr, "n_S1": len(a), "n_S3": len(t)}
json.dump(out, open(os.path.join(H, "calib_cae2.json"), "w"), indent=1); print(out)
