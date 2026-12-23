"""Turns results/<arm>_s<seed>.json into the SPEC section 5 bar table (JSON + markdown). Numbers come only from the
result files. Usage: python _scratch_bh/report.py [--results _scratch_bh/results] [--seeds 42,102] [--out O.json]"""
import argparse
import glob
import json
import os

BASE_GUARD = 4.998 + 0.06


def last(d):
    return d["checkpoints"][-1] if d and d.get("checkpoints") else None


def load(res_dir, arm, seed):
    p = os.path.join(res_dir, "%s_s%d.json" % (arm, seed))
    return json.load(open(p)) if os.path.exists(p) else None


def m(d, key):
    c = last(d)
    if not c or "battery" not in c:
        return None
    return c["battery"]["main"].get(key)


def top(d, key):
    c = last(d)
    return None if not c else c.get(key)


def ok(x):
    return None if x is None else bool(x)


def bars_for_seed(res, seed):
    R = {a: load(res, a, seed) for a in ("A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A1-sleep")}
    b = {}
    a0, a1, a2, a3, a4, a6 = R["A0"], R["A1"], R["A2"], R["A3"], R["A4"], R["A6"]
    g = lambda d, k: m(d, k)
    try:
        b0 = {"a_recall0>=0.40": g(a0, "recall_acc_0"), "b_recall_g>=2<=0.10": {k: g(a0, "recall_acc_%d" % k) for k in (2, 16, 128, 384)},
              "c_A6_recall16,128>=0.60": [g(a6, "recall_acc_16"), g(a6, "recall_acc_128")],
              "d_A0_auroc_in_[.40,.65]": g(a0, "abstain_auroc"), "e_A0_heldout<=%.3f" % BASE_GUARD: top(a0, "heldout_live")}
        b0["pass"] = ok(all(x is not None for x in (g(a0, "recall_acc_0"), g(a6, "recall_acc_16"))) and
                        g(a0, "recall_acc_0") >= 0.40 and all(v <= 0.10 for v in b0["b_recall_g>=2<=0.10"].values()) and
                        min(b0["c_A6_recall16,128>=0.60"]) >= 0.60 and 0.40 <= g(a0, "abstain_auroc") <= 0.65 and
                        top(a0, "heldout_live") <= BASE_GUARD)
    except TypeError:
        b0 = {"pass": None, "note": "A0/A6 results missing"}
    b["B0_curriculum_valid"] = b0
    try:
        b["B1_works"] = {"A1_recall128": g(a1, "recall_acc_128"), "A0_recall128": g(a0, "recall_acc_128"),
                         "A1_recall384": g(a1, "recall_acc_384"),
                         "pass": ok(g(a1, "recall_acc_128") >= 0.50 and g(a1, "recall_acc_128") >= g(a0, "recall_acc_128") + 0.30
                                    and g(a1, "recall_acc_384") <= 0.10)}
    except TypeError:
        b["B1_works"] = {"pass": None}
    try:
        b["B2_language_intact"] = {"A1": top(a1, "heldout_live"), "A0": top(a0, "heldout_live"),
                                   "pass": ok(top(a1, "heldout_live") <= top(a0, "heldout_live") + 0.03)}
    except TypeError:
        b["B2_language_intact"] = {"pass": None}
    try:
        C = {k: g(d, "composite_C") for k, d in (("A1", a1), ("A2", a2), ("A3", a3))}
        full = C["A1"] - C["A2"] >= 0.15 and C["A1"] - C["A3"] >= 0.05
        narrow = C["A1"] - C["A2"] >= 0.15 and not full
        b["B3_interface_language"] = {"C": C, "verdict": "FULL" if full else "NARROW" if narrow else "FAIL", "pass": ok(full or narrow)}
    except TypeError:
        b["B3_interface_language"] = {"pass": None}
    try:
        w = {"recall128_ok": g(a1, "recall_acc_128") >= g(a4, "recall_acc_128") - 0.05,
             "sibling_confusion_gain": g(a4, "sibling_confusion") - g(a1, "sibling_confusion"),
             "new_rate_gain": g(a1, "new_rate") - g(a4, "new_rate"),
             "abstain_bal_gain": g(a1, "abstain_bal") - g(a4, "abstain_bal")}
        w["pass"] = ok(w["recall128_ok"] and max(w["sibling_confusion_gain"], w["new_rate_gain"], w["abstain_bal_gain"]) >= 0.15)
        b["B4_not_a_memtrf_redo_HARD_STOP"] = w
    except TypeError:
        b["B4_not_a_memtrf_redo_HARD_STOP"] = {"pass": None}
    try:
        b["B5_abstention"] = {"unknown_rate_never": g(a1, "unknown_rate_never"), "false_unknown": g(a1, "false_unknown"),
                              "abstain_auroc": g(a1, "abstain_auroc"),
                              "pass": ok(g(a1, "unknown_rate_never") >= 0.60 and g(a1, "false_unknown") <= 0.20 and g(a1, "abstain_auroc") >= 0.80)}
    except TypeError:
        b["B5_abstention"] = {"pass": None}
    sl = last(R["A1-sleep"]).get("sleep") if R["A1-sleep"] and last(R["A1-sleep"]) else None
    if sl:
        b["B6_sleep_exploratory"] = {**sl, "pass": ok(sl["sleep_hot_post"] >= 0.30 and sl["sleep_cold_post"] <= 0.10 and
                                                     sl["lesion_hot_post"] <= 0.10 and sl["heldout_change"] <= 0.02)}
    san = {}
    if R["A7"]:
        san["A7_recall16<0.15"] = m(R["A7"], "recall_acc_16")
    if R["A5"]:
        san["A5_recall_g>=16<=0.15"] = [m(R["A5"], "recall_acc_16"), m(R["A5"], "recall_acc_128")]
    san["every_arm_recall0>chance"] = {a: m(d, "recall_acc_0") for a, d in R.items() if d}
    b["sanity"] = san
    cells = {a: {k: m(d, k) for k in ("recall_acc_0", "recall_acc_2", "recall_acc_16", "recall_acc_128", "recall_acc_384",
                                      "reword_acc_16", "reword_acc_128", "twin_both_16", "twin_both_128", "sibling_confusion",
                                      "new_rate", "abstain_bal", "abstain_auroc", "composite_C", "hit_at_m")}
             | {"heldout_live": top(d, "heldout_live"), "heldout_empty": top(d, "heldout_empty"),
                "params": d.get("params"), "secs_per_Mtok": d.get("secs_per_Mtok"), "peak_vram_gb": d.get("peak_vram_gb")}
             for a, d in R.items() if d}
    return {"bars": b, "arms": cells}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    ap.add_argument("--seeds", default="42,102"); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = {int(s): bars_for_seed(a.results, int(s)) for s in a.seeds.split(",")}
    gate = {}
    for name in ("B0_curriculum_valid", "B1_works", "B2_language_intact", "B3_interface_language",
                 "B4_not_a_memtrf_redo_HARD_STOP"):
        vals = [out[s]["bars"][name]["pass"] for s in out]
        gate[name] = None if any(v is None for v in vals) else all(vals)
    gate["EXPLORE_GO"] = None if any(v is None for v in gate.values()) else all(gate.values())
    out["gate"] = gate
    txt = json.dumps(out, indent=1, default=str)
    if a.out:
        open(a.out, "w").write(txt)
        md = ["# BH bar table", "", "| bar | " + " | ".join("s%s" % s for s in a.seeds.split(",")) + " | both |", "|---|" + "---|" * (len(a.seeds.split(",")) + 1)]
        for name in ("B0_curriculum_valid", "B1_works", "B2_language_intact", "B3_interface_language",
                     "B4_not_a_memtrf_redo_HARD_STOP", "B5_abstention"):
            md.append("| %s | %s | %s |" % (name, " | ".join(str(out[int(s)]["bars"][name].get("pass")) for s in a.seeds.split(",")), gate.get(name, "")))
        md.append("| EXPLORE_GO | | %s |" % gate["EXPLORE_GO"])
        open(a.out.replace(".json", ".md"), "w").write("\n".join(md) + "\n")
    print(txt if not a.out else json.dumps(gate))


if __name__ == "__main__":
    main()
