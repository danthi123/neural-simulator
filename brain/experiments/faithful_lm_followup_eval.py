# Capability: Language
# Record: brain/research/2026-12-22-faithful-language-sameday-experiment.md (Fresh skeptic NARROWED + Amendment B)
# Expected-fail: plausible. The skeptic found the 12-22 PASS rests on a weak trigram and an untuned BPTT, and the
#   gain was never split between recurrent credit and embedding learning. This file only scores; it trains nothing.
"""Score the Amendment B follow-up bars B1-B4, each reported SEPARATELY (no overall PASS). Every number is read from the
artifacts; the floor is the stronger (Kneser-Ney-family) trigram copied into each run file.

    python -m brain.experiments.faithful_lm_followup_eval _scratch_flb/final1024.json _scratch_flb/final2048.json \
        --out _scratch_flb/bars.json
"""
from __future__ import annotations

import argparse
import json
import math
import socket

from tools.verdict import Verdict

SEEDS_1024, SEEDS_2048 = (42, 43, 44), (42, 43)
FULL_TOKENS = 3_700_000
B1_MARGIN, RATIO = 0.05, 0.5


def _best(run):
    v = [c["test"] for c in run.get("curve", []) if c.get("test") is not None and math.isfinite(c["test"])]
    return min(v) if v else None


def _shared(v, files_data, runs, tri):
    v.require("one trigram floor across all files", len({json.dumps(d["trigram"], sort_keys=True) for d in files_data}),
              expect=1)
    v.require("floor is the stronger trigram (beats the old interp on dev)",
              tri.get("dev") is not None and "old_interp" in tri and tri["dev"] < tri["old_interp"]["dev"], expect=True)
    v.require("host recorded in every run file", all(bool(d["meta"].get("host")) for d in files_data), expect=True)
    for (n, a, s), r in sorted(runs.items()):
        v.knob("train tokens n%d %s s%d" % (n, a, s), FULL_TOKENS, r["train_tokens_applied"], tol=64 * 64)
        v.require("finite n%d %s s%d" % (n, a, s), r.get("test") is not None and not r.get("nan"), expect=True)


def score(files_data):
    tri = files_data[0]["trigram"]
    T = tri["test"]
    runs = {(r["n"], r["arm"], r["seed"]): r for d in files_data for r in d["runs"]}
    R = lambda n, a, s: runs.get((n, a, s))
    test = lambda n, a, s: R(n, a, s)["test"] if R(n, a, s) and R(n, a, s).get("test") is not None else None

    rows = []
    for s in SEEDS_1024:
        b, kp, e = test(1024, "bptt", s), test(1024, "eprop_kp", s), R(1024, "eprop_kp_E", s)
        e_best = _best(e) if e else None
        G = T - b if b is not None else None
        F = T - kp if kp is not None else None
        kp_run = R(1024, "eprop_kp", s)
        kp_stable = kp is not None and _best(kp_run) is not None and kp <= _best(kp_run) + 0.02
        rows.append({"seed": s, "bptt": b, "eprop_kp": kp, "eprop_kp_E_final": test(1024, "eprop_kp_E", s),
                     "eprop_kp_E_best": e_best, "fixed": test(1024, "fixed", s),
                     "B1_margin": (e_best - kp) if (e_best is not None and kp is not None) else None,
                     "kp_stable": kp_stable, "G": G, "F": F,
                     "F_over_G": F / G if (F is not None and G is not None and G > 0) else None,
                     "dWrec_E": e.get("dWrec") if e else None, "dEin_E": e.get("dEin") if e else None,
                     "dWrec_kp": kp_run.get("dWrec") if kp_run else None})
    rows2 = []
    for s in SEEDS_2048:
        b2, kp2, kp1 = test(2048, "bptt", s), test(2048, "eprop_kp", s), test(1024, "eprop_kp", s)
        G2 = T - b2 if b2 is not None else None
        F2 = T - kp2 if kp2 is not None else None
        rows2.append({"seed": s, "bptt_2048": b2, "eprop_kp_2048": kp2, "eprop_kp_1024": kp1, "G": G2, "F": F2,
                      "F_over_G": F2 / G2 if (F2 is not None and G2 is not None and G2 > 0) else None,
                      "kp2048_minus_kp1024": (kp2 - kp1) if (kp2 is not None and kp1 is not None) else None})

    met = {
        "B1": all(r["B1_margin"] is not None and r["B1_margin"] >= B1_MARGIN and r["kp_stable"] for r in rows),
        "B2": all(r["F_over_G"] is not None and r["F_over_G"] >= RATIO for r in rows),
        "B3": all(r["F"] is not None and r["F"] > 0 for r in rows),
        "B4": all(r["F_over_G"] is not None and r["F_over_G"] >= RATIO and r["kp2048_minus_kp1024"] is not None and
                  r["kp2048_minus_kp1024"] < 0 for r in rows2),
    }
    text = {"B1": "recurrent credit real: best(eprop_kp_E) - eprop_kp >= 0.05 nats on 3/3 (kp stable)",
            "B2": "F/G >= 0.5 on 3/3 (stronger trigram, tuned BPTT)",
            "B3": "eprop_kp beats the stronger trigram on 3/3",
            "B4": "n=2048 tuned: F/G >= 0.5 on 2/2 AND eprop_kp(2048) < eprop_kp(1024) on 42/43"}
    bars, shared = {}, None
    for k in ("B1", "B2", "B3", "B4"):
        v = Verdict("faithful LM follow-up %s: %s" % (k, text[k]))
        n_req = 2048 if k == "B4" else 1024
        sub = {key: r for key, r in runs.items() if key[0] == n_req or (k == "B4" and key[0] == 1024 and
                                                                         key[1] == "eprop_kp" and key[2] in SEEDS_2048)}
        _shared(v, files_data, sub, tri)
        if k == "B1":
            for r in rows:
                s = r["seed"]
                v.require("E-only arm froze W_rec exactly s%d" % s, r["dWrec_E"], expect=0.0)
                v.reaches("E-only arm moves E s%d" % s, 0.0, r["dEin_E"])
                v.reaches("eprop_kp moves W_rec s%d" % s, 0.0, r["dWrec_kp"])
        for s in (SEEDS_2048 if k == "B4" else SEEDS_1024):
            for a in (("bptt", "eprop_kp") + (("eprop_kp_E",) if k == "B1" else ())):
                v.require("present n%d %s s%d" % (n_req, a, s), R(n_req, a, s) is not None, expect=True)
        dec = v.decide(go=met[k], verbose=False)
        shared = shared or dec["preconditions"]
        bars[k] = {"bar": text[k], "met": met[k], "verdict": dec}
    return {"trigram": {k: tri.get(k) for k in ("variant", "form", "test", "dev", "D3", "D2")},
            "old_trigram_test": tri.get("old_interp", {}).get("test"), "per_seed_1024": rows, "per_seed_2048": rows2,
            "bars": bars, "met": met, "host_scored": socket.gethostname(),
            "run_hosts": sorted({d["meta"].get("host") for d in files_data}), "preconditions": shared}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+"); ap.add_argument("--out")
    a = ap.parse_args()
    res = score([json.load(open(f)) for f in a.files])
    print("floor: %s %s test=%.4f (old interp %.4f)" % (res["trigram"]["variant"], res["trigram"]["form"],
                                                       res["trigram"]["test"], res["old_trigram_test"]))
    for r in res["per_seed_1024"]:
        print("  n1024 s%d bptt=%.4f kp=%.4f kp_E(final/best)=%s/%s fixed=%s B1=%s F/G=%s F=%s" % (
            r["seed"], r["bptt"] or float("nan"), r["eprop_kp"] or float("nan"), r["eprop_kp_E_final"],
            r["eprop_kp_E_best"], r["fixed"], r["B1_margin"], r["F_over_G"], r["F"]))
    for r in res["per_seed_2048"]:
        print("  n2048 s%d bptt=%s kp=%s F/G=%s kp2048-kp1024=%s" % (r["seed"], r["bptt_2048"], r["eprop_kp_2048"],
                                                                   r["F_over_G"], r["kp2048_minus_kp1024"]))
    for k, b in res["bars"].items():
        print("%s %-4s status=%s  %s  %s" % (k, "MET" if b["met"] else "NOT", b["verdict"]["status"], b["bar"],
                                            b["verdict"]["undefined_reasons"][:3]))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
