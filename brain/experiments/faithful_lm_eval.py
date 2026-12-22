# Capability: Language
# Record: brain/research/2026-12-22-faithful-language-sameday-experiment.md (§6 pass bar + Amendment A1/A2/A8)
# Expected-fail: plausible (see brain/experiments/faithful_lm_sameday.py); this file only scores, it trains nothing.
"""Apply the pre-registered bar (design §6 + Amendment A) to faithful_lm_sameday outputs. Prints PASS / FAIL / PARTIAL /
VOID and a tools.verdict preconditions block. Every number is read from the artifacts, including the trigram floor.

    python -m brain.experiments.faithful_lm_eval _scratch_fl/stage1.json _scratch_fl/stage2.json [--out v.json]
"""
from __future__ import annotations

import argparse
import json
import math

from tools.verdict import Verdict

SEEDS = (42, 43, 44, 100, 101, 102)
CONTROLS = ("eprop_kp_flip", "fixed", "eprop_rand")
MAIN_N, FULL_TOKENS = 1024, 3_700_000


def _best(run):
    v = [c["test"] for c in run.get("curve", []) if c.get("test") is not None and math.isfinite(c["test"])]
    return min(v) if v else None


def _at(run, frac, key="test50k"):
    for c in run.get("curve", []):
        if abs(c["frac"] - frac) < 1e-9:
            return c.get(key)
    return None


def score(files_data):
    tris = {json.dumps(d["trigram"], sort_keys=True) for d in files_data}
    tri = files_data[0]["trigram"]
    runs = {}
    for d in files_data:
        for r in d["runs"]:
            runs[(r["n"], r["arm"], r["seed"])] = r
    seeds = sorted({s for (n, a, s) in runs if n == MAIN_N and a == "eprop_kp" and s in SEEDS})
    k = len(seeds)
    if not k:
        raise SystemExit("no n=%d eprop_kp runs on seeds %s in these files" % (MAIN_N, SEEDS))
    need5, need4 = math.ceil(5 * k / 6), math.ceil(4 * k / 6)
    R = lambda arm, s: runs.get((MAIN_N, arm, s))
    rows, G, Fs = [], [], []
    for s in seeds:
        b, kp = R("bptt", s), R("eprop_kp", s)
        g = tri["test"] - b["test"] if b and b.get("test") is not None else -math.inf
        f = tri["test"] - kp["test"] if kp.get("test") is not None else -math.inf
        ctrl = {}
        for c in CONTROLS:
            best = _best(R(c, s)) if R(c, s) else None
            ctrl[c] = (best - kp["test"]) if (best is not None and kp.get("test") is not None) else None
        kp_best = _best(kp)
        kp_stable = kp.get("test") is not None and kp_best is not None and kp["test"] <= kp_best + 0.02
        drop = lambda r: (_at(r, 0.5) - _at(r, 1.0)) if r and _at(r, 0.5) is not None and _at(r, 1.0) is not None else None
        rows.append({"seed": s, "G": g, "F": f, "ratio": f / g if g > 0 else None, "ctrl_margin": ctrl,
                     "kp_stable": kp_stable, "drop_kp": drop(kp), "drop_bptt": drop(b),
                     "sym_ratio": ((tri["test"] - R("eprop_sym", s)["test"]) / g) if R("eprop_sym", s) and
                     R("eprop_sym", s).get("test") is not None and g > 0 else None,
                     "rf_ratio": ((tri["test"] - R("eprop_rf", s)["test"]) / g) if R("eprop_rf", s) and
                     R("eprop_rf", s).get("test") is not None and g > 0 else None,
                     "cos_Bkp_WoutT": kp.get("cos_Bkp_WoutT"), "dWrec": kp.get("dWrec"), "dEin": kp.get("dEin")})
        G.append(g); Fs.append(f)
    mG, mF = sum(G) / k, sum(Fs) / k
    void = not (mG >= 0.15 and all(g >= 0.10 for g in G))
    c1 = sum(f >= 0.5 * g for f, g in zip(Fs, G)) >= need5 and mF / mG >= 0.5 if mG > 0 else False
    c2 = all(f > 0 for f in Fs)
    c3 = all(r["kp_stable"] and all(m is not None and m >= 0.05 for m in r["ctrl_margin"].values()) for r in rows)
    dk = [r["drop_kp"] for r in rows]; db = [r["drop_bptt"] for r in rows]
    c4 = None not in dk and None not in db and sum(dk) / k >= 0.02 and sum(dk) / k >= 0.5 * sum(db) / k
    fail = sum(f < 0.25 * g for f, g in zip(Fs, G)) >= need5 or sum(f <= 0 for f in Fs) >= need4
    label = "VOID" if void else "PASS" if (c1 and c2 and c3 and c4) else "FAIL" if fail else "PARTIAL"
    if k < 6:
        label += " (PROVISIONAL, %d seeds)" % k
    stage3 = {}
    for (n, a, s), r in runs.items():
        if n != MAIN_N and a == "eprop_kp" and (n, "bptt", s) in runs and r.get("test") is not None:
            g3 = tri["test"] - runs[(n, "bptt", s)]["test"]
            stage3["n%d_s%d" % (n, s)] = (tri["test"] - r["test"]) / g3 if g3 > 0 else None
    v = Verdict("faithful LM same-day: eprop_kp vs BPTT over the trigram")
    v.require("one trigram floor across all files", len(tris), expect=1)
    v.require("six seeds 42/43/44/100/101/102", k, expect=6, note="fewer = provisional")
    for s in seeds:
        v.require("all 7 arms present s%d" % s, all(R(a, s) for a in
                  ("bptt", "eprop_kp", "eprop_rf", "eprop_sym", "eprop_kp_flip", "eprop_rand", "fixed")), expect=True)
        v.knob("train tokens s%d" % s, FULL_TOKENS, R("eprop_kp", s)["train_tokens_applied"], tol=64 * 64)
        v.reaches("kp moves W_rec s%d" % s, 0.0, R("eprop_kp", s)["dWrec"])
        v.reaches("kp moves E s%d" % s, 0.0, R("eprop_kp", s)["dEin"])
        for c in CONTROLS:
            if R(c, s) and R(c, s).get("test") is not None:
                v.control("%s differs from kp s%d" % (c, s), R("eprop_kp", s)["test"], R(c, s)["test"])
    v.require("ceiling valid: mean G>=0.15 and every G>=0.10", not void, expect=True, note="else VOID")
    v.disabled("backprop through W_rec in e-prop", "the e-prop approximation (Bellec 2020) drops dh/dh")
    v.disabled("spiking, multi-layer cortex", "rate units, one recurrent layer (design §10)")
    dec = v.decide(go=label.startswith("PASS"))
    return {"label": label, "trigram_test": tri["test"], "mean_G": mG, "mean_F": mF, "ratio_of_means": mF / mG if mG
            else None, "criteria": {"c1_half_gain": c1, "c2_beats_trigram": c2, "c3_credit_real_stable": c3,
                                    "c4_still_falling": c4, "fail_rule": fail, "void": void},
            "per_seed": rows, "stage3_ratio": stage3, "verdict": dec}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+"); ap.add_argument("--out")
    a = ap.parse_args()
    res = score([json.load(open(f)) for f in a.files])
    for r in res["per_seed"]:
        print("  s%-4d G=%.4f F=%.4f F/G=%s ctrl=%s stable=%s drop kp/bptt=%s/%s sym=%s rf=%s cosB=%s" % (
            r["seed"], r["G"], r["F"], r["ratio"], {c: None if m is None else round(m, 4) for c, m in
                                                    r["ctrl_margin"].items()}, r["kp_stable"], r["drop_kp"],
            r["drop_bptt"], r["sym_ratio"], r["rf_ratio"], r["cos_Bkp_WoutT"]))
    print("criteria", json.dumps(res["criteria"]), "stage3 F/G", json.dumps(res["stage3_ratio"]))
    print("RESULT: %s   (mean G=%.4f, mean F=%.4f, verdict=%s)" % (res["label"], res["mean_G"], res["mean_F"],
                                                                    res["verdict"]["status"]))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
