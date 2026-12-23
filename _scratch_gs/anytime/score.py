"""Anytime-cooldown gate scorer.

    python _scratch_gs/anytime/score.py CAND.json [CAND2.json ...] [--baseline B.json] [--oracle4 .. --oracle8 .. --oracle16 ..]
    (run from /home/dant123/Projects/sim/_scratch/wt-mixday with PYTHONPATH=. ; defaults point at the round's files)

Per candidate (a 16M + 2M-shift screen result, seed 42): held-out at 4/8/16M, capture fraction
    CF(N) = (const(N) - x(N)) / (const(N) - oracle(N)),  N = 4, 8, 16 M
(const = constant-lr tfm_small screen run's held-out at N, oracle = the cool_end=N run's held-out at N), plasticity columns
with the leaderboard's own definitions (brain/experiments/growth_score.metrics), s/Mtok, VRAM, and GATE PASS/FAIL.

GATE PASS = CF >= 0.6 at 4, 8 and 16M AND rec1x_16 and gain16 not worse than const by > 0.02 AND ts0.5, ts2 not worse
than const by > 0.02 AND ret not worse by > 0.02 AND 16M held-out beats the EMA baseline's 16M by >= 0.02.
Directions: rec1x_16 / ts0.5 / ts2 / ret lower is better, gain16 higher is better. (rec1x_16 is in recall-NLL nats,
the baseline's ~10 nats means the 0.02 band is tight; reported as is.)
"""
import argparse
import json
import os
import sys

sys.path.insert(0, "/home/dant123/Projects/sim/_scratch/wt-mixday")
from brain.experiments.growth_score import metrics, ckpt  # noqa: E402

A = "/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs"
BASE = A + "/baselines/tfm_small.json"
ORACLE = {4: A + "/anytime/res/oracle4M.json", 8: A + "/anytime/res/oracle8M.json", 16: A + "/cool/tfm_small_cool16M_s42.json"}
EMA = A + "/anytime/res/ema.json"
TOL = 0.02
CF_MIN = 0.6
EMA_MARGIN = 0.02
PLAST = [("rec1x_16", -1), ("gain16", +1), ("ts0.5", -1), ("ts2", -1), ("ret", -1)]


def load(p):
    return json.load(open(p)) if p and os.path.exists(p) else None


def h(r, n):
    c = ckpt(r, n) if r else None
    return c["heldout"] if c else None


def cf(const, orc, x):
    if None in (const, orc, x) or const - orc == 0:
        return None
    return (const - x) / (const - orc)


def evaluate(cand, base, oracles, ema):
    out = {"name": cand.get("name"), "h": {n: h(cand, n) for n in (4, 8, 16)}}
    out["const"] = {n: h(base, n) for n in (4, 8, 16)}
    out["oracle"] = {n: h(oracles.get(n), n) for n in (4, 8, 16)}
    out["CF"] = {n: cf(out["const"][n], out["oracle"][n], out["h"][n]) for n in (4, 8, 16)}
    mc, mb = metrics(cand), metrics(base)
    out["plast"] = {k: (mc[k], mb[k]) for k, _ in PLAST}
    out["s/Mtok"], out["VRAM"] = mc["s/Mtok"], mc["VRAM"]
    out["ema16"] = h(ema, 16)
    why = []
    for n in (4, 8, 16):
        if out["CF"][n] is None:
            why.append("CF(%dM) unavailable" % n)
        elif out["CF"][n] < CF_MIN:
            why.append("CF(%dM)=%.2f < %.1f" % (n, out["CF"][n], CF_MIN))
    for k, sign in PLAST:
        c, b = out["plast"][k]
        if c is None or b is None:
            why.append("%s missing" % k)
        elif (b - c) * sign > TOL:      # sign=-1 (lower better): fails when c - b > TOL
            why.append("%s worse than const by %.3f > %.2f" % (k, abs(b - c), TOL))
    if out["h"][16] is None or out["ema16"] is None:
        why.append("EMA 16M missing")
    elif out["ema16"] - out["h"][16] < EMA_MARGIN:
        why.append("16M held-out %.3f does not beat EMA %.3f by >= %.2f" % (out["h"][16], out["ema16"], EMA_MARGIN))
    out["pass"], out["why"] = (not why), why
    return out


def fmt(v, f="%.3f"):
    return "-" if v is None else f % v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--baseline", default=BASE)
    ap.add_argument("--ema", default=EMA)
    ap.add_argument("--oracle4", default=ORACLE[4]); ap.add_argument("--oracle8", default=ORACLE[8]); ap.add_argument("--oracle16", default=ORACLE[16])
    ap.add_argument("--json", help="also write results here")
    a = ap.parse_args()
    base = load(a.baseline)
    oracles = {4: load(a.oracle4), 8: load(a.oracle8), 16: load(a.oracle16)}
    ema = load(a.ema)
    files = a.files or [a.baseline] + [p for p in (a.ema,) if os.path.exists(p)]
    print("const  h4/8/16 = %s | oracle h4/8/16 = %s | EMA h16 = %s" % (
        "/".join(fmt(h(base, n)) for n in (4, 8, 16)), "/".join(fmt(h(oracles[n], n)) for n in (4, 8, 16)), fmt(h(ema, 16))))
    allres = []
    for f in files:
        r = evaluate(json.load(open(f)), base, oracles, ema)
        allres.append(r)
        print("\n== %s  (%s)" % (r["name"], f))
        print("  held-out  4M %s  8M %s  16M %s" % tuple(fmt(r["h"][n]) for n in (4, 8, 16)))
        print("  CF        4M %s  8M %s  16M %s   (gate >= %.1f each)" % tuple([fmt(r["CF"][n], "%.2f") for n in (4, 8, 16)] + [CF_MIN]))
        print("  plasticity (cand | const): " + "  ".join("%s %s|%s" % (k, fmt(c, "%+.3f"), fmt(b, "%+.3f")) for k, (c, b) in r["plast"].items()))
        print("  s/Mtok %s  VRAM %s GB  | vs EMA16: %s" % (fmt(r["s/Mtok"], "%.1f"), fmt(r["VRAM"], "%.1f"),
              "-" if r["ema16"] is None or r["h"][16] is None else "%+.3f nats" % (r["ema16"] - r["h"][16])))
        print("  GATE %s%s" % ("PASS" if r["pass"] else "FAIL", "" if r["pass"] else ": " + "; ".join(r["why"])))
    if a.json:
        json.dump(allres, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
