# Capability: Language
# Record: brain/research/2026-12-22-growth-curve-yardstick.md (follow-up section) and brain/research/2026-12-22-reservoir-width-scaling.md
"""Analysis of the reservoir-width follow-up. Numbers read from run JSONs only.
usage: python -m brain.experiments.reservoir_width_analyze <outdir> run1.json run2.json ..."""
import json, sys, os, math
import numpy as np
V = 16000


def load(f):
    r = json.load(open(f)); r["_f"] = f; return r


def label(r):
    s = r["arm"] + "_n%d" % r["n"]
    if "k" in r: s += "_k%d" % r["k"]
    return s + "_lr%g_s%d" % (r["lr"], r["seed"]) + ("_PARTIAL" + r["run_tag"] if r.get("partial") else "")


def summ(r):
    c = r["checkpoints"]
    h = [x["heldout"] for x in c]; t = [x["tokens_exact"] for x in c]
    x = np.log2(t[-3:]); sl = float(np.polyfit(x, h[-3:], 1)[0])
    last = c[-1]
    up = lambda ph, s, a: last["probes"][ph]["C"][a] - last["probes"][ph][s][a]
    n = r["n"]; k = r.get("k")
    act = k if k else n
    return {"label": label(r), "arm": r["arm"], "n": n, "k": k, "lr": r["lr"], "seed": r["seed"],
            "heldout_by_ckpt": dict(zip([int(a) for a in t], h)), "final": h[-1], "slope_last3": sl,
            "first1M_after": c[0]["first1M"], "first1M_end": last["first1M"], "first1M_change": last["first1M"] - c[0]["first1M"],
            "specific_mem_end": last["control"] - last["first1M"],
            "city_1x_imm": up("inj", "A", "city"), "city_3x_imm": up("inj", "B", "city"),
            "city_1x_1M": up("later", "A", "city"), "city_3x_1M": up("later", "B", "city"),
            "job_1x_1M": up("later", "A", "job"), "job_3x_1M": up("later", "B", "job"),
            "secs_per_Mtok": (last["secs"] - sum(x["eval_secs"] for x in c)) / (last["tokens_exact"] / 1e6),
            "total_secs": r["secs"], "partial": bool(r.get("partial")), "last_tokens": last["tokens_exact"],
            "heldout_at_8M_16M_32M": [x["heldout"] for x in c if x["tokens_exact"] in (7999488, 15998976, 31997952)],
            "slope_8M_to_32M": float(np.polyfit(np.log2([x["tokens_exact"] for x in c if 7e6 < x["tokens_exact"] < 33e6]), [x["heldout"] for x in c if 7e6 < x["tokens_exact"] < 33e6], 1)[0]), "peak_vram_gb": r.get("peak_vram_gb"),
            "learned_params_M": (2 * V * n) / 1e6, "active_units": act,
            "flops_per_token_M": 6 * 2 * V * act / 1e6,  # fwd readout + update ~ 3 passes x 2 x V x active (readout+Ein-grad dominated)
            "nan": r.get("nan")}


def bars(f):
    """Score one run against the yardstick bars (final-checkpoint numbers; partial runs flagged)."""
    r = load(f); c = r["checkpoints"]; l = c[-1]; s = summ(r)
    pr = l["probes"]
    up = lambda ph, ss, a: pr[ph]["C"][a] - pr[ph][ss][a]
    first = c[0]; f1 = [x["first1M"] for x in c]
    return {"label": s["label"], "partial": s["partial"], "tokens_M": s["last_tokens"] / 1e6,
            "B1_final_lt_4.71": s["final"] < 4.71, "B1_slope_le_-0.13": s["slope_last3"] <= -0.13, "final": s["final"], "slope_last3": s["slope_last3"],
            "B2_first1M_change_le_+0.17": s["first1M_change"] <= 0.17, "first1M_change": s["first1M_change"],
            "first1M_from_best_ckpt": f1[-1] - min(f1),
            "B2_specific_mem_gt_0.5": s["specific_mem_end"] > 0.5, "specific_mem": s["specific_mem_end"],
            "B3_city_abs_nll_1x_imm": pr["inj"]["A"]["city"], "B3_city_abs_nll_3x_imm": pr["inj"]["B"]["city"],
            "B3_city_1x_le_1.9": pr["inj"]["A"]["city"] <= 1.9, "B3_city_3x_le_0.65": pr["inj"]["B"]["city"] <= 0.65,
            "job_gain_3x_1M": up("later", "B", "job"), "B3_job_gt_1.9": up("later", "B", "job") > 1.9,
            "city_gain_3x_1M_first_ckpt": c[0]["probes"]["C"] if False else (c[0]["probes"]["later"]["C"]["city"] - c[0]["probes"]["later"]["B"]["city"]),
            "city_gain_3x_1M_last_ckpt": up("later", "B", "city"),
            "B3_uptake_rises": (up("later", "B", "city") - (c[0]["probes"]["later"]["C"]["city"] - c[0]["probes"]["later"]["B"]["city"])) > 0.5}


def fit(ns, ys):
    from scipy.optimize import curve_fit
    f = lambda n, a, b, c: a + b * n ** (-c)
    try:
        p, _ = curve_fit(f, ns, ys, p0=[4.5, 3, 0.5], maxfev=20000)
        return [float(v) for v in p]
    except Exception as e:
        return str(e)


def main():
    out = sys.argv[1]; fs = sys.argv[2:]
    S = [summ(load(f)) for f in fs]
    res = {"runs": S}
    res["width_fit"] = "not fitted: lr-matched dense points are only n=1024 and n=8192 at lr 0.001 (2 points); n=2048/4096 used lr 0.003 (different lr, non-monotone), so a + b*n^-c is not identifiable."
    d8 = [s["final"] for s in S if s["arm"] == "eprop_kp_E" and s["n"] == 8192]
    if d8: res["n8192_seed_final"] = {"values": d8, "mean": float(np.mean(d8)), "range": [min(d8), max(d8)]}
    res["bars"] = [bars(f) for f in fs]
    json.dump(res, open(os.path.join(out, "analysis.json"), "w"), indent=1)
    L = ["| run | last ckpt tok M | final NLL | slope/dbl last3 | slope 8-32M | 1M->end | spec.mem | city1x+1M | city3x+1M | job3x+1M | s/Mtok | VRAM GB | params M | active | MFLOP/tok |", "|" + "---|" * 15]
    for s in S:
        L.append("| %s | %.1f | %.3f | %+.3f | %+.3f | %+.2f (%.2f->%.2f) | %+.2f | %+.2f | %+.2f | %+.2f | %s | %s | %.0f | %d | %.0f |" % (
            s["label"], s["last_tokens"] / 1e6, s["final"], s["slope_last3"], s["slope_8M_to_32M"], s["first1M_change"], s["first1M_after"], s["first1M_end"], s["specific_mem_end"],
            s["city_1x_1M"], s["city_3x_1M"], s["job_3x_1M"], "%.0f" % s["secs_per_Mtok"] if s["secs_per_Mtok"] else "-",
            "%.1f" % s["peak_vram_gb"] if s["peak_vram_gb"] else "-", s["learned_params_M"], s["active_units"], s["flops_per_token_M"]))
    toks = sorted({t for s in S for t in s["heldout_by_ckpt"]})
    L += ["", "| run | " + " | ".join("%.1fM" % (t / 1e6) for t in toks) + " |", "|" + "---|" * (len(toks) + 1)]
    for s in S:
        L.append("| %s | %s |" % (s["label"], " | ".join("%.3f" % s["heldout_by_ckpt"].get(t, float("nan")) for t in toks)))
    open(os.path.join(out, "analysis.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L)); print(json.dumps({k: v for k, v in res.items() if k != "runs"}))


main()
