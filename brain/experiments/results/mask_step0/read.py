# Capability: Self and identity
# Record: brain/research/2026-12-08-mask-step0-prereg.md (section 6 lines, applied as written)
# Expected-fail: none
"""Reader for MASK Step 0 (brain/experiments/mask_step0.py): applies the prereg's VOID-0, KILL-0, LEAD-0 and
AMBIGUOUS lines (section 6) to the per-home JSONs, as paired per-home sign counts. Writes table.json (recomputable from
the per-home files) and prints every line with its count. DEV (homes 13-24 selected the defect), EXPLORE, never a claim.

python brain/experiments/results/mask_step0/read.py [DIR or m0_s*.json ...] [--allow-partial] [--out table.json]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys

HOMES = tuple(range(13, 25))
FAIL_INTACT = (13, 15, 18, 19, 21)
FAIL_LESION = (15, 18, 19, 21)
PASS_INTACT = tuple(h for h in HOMES if h not in FAIL_INTACT)
PASS_LESION = tuple(h for h in HOMES if h not in FAIL_LESION)
SOURCES = ("k", "r")
PROBE_TURNS = ("2", "3", "4", "7")
TOL = 1.0   # the hand-set 1-nat no-harm tolerance (L5, K0-d, K0-a empty clause); not a significance bar
SB = ("SB incumbent (owner_recall='boundary', 24 weekly seeds, 1.5B, 12-08): own name 12 -> 24/24 intact; lesion "
      "section untouched (8/12 on seeds 13-24, as OFF); non-name questions 110 -> 106/120 (relocation). MASK must add "
      "the lesion half (L2 lesion) and no relocation (L6).")


def load(paths):
    files = []
    for p in paths:
        files += sorted(glob.glob(os.path.join(p, "m0_s*.json"))) if os.path.isdir(p) else [p]
    recs = {}
    for f in files:
        r = json.load(open(f))
        recs[int(r["seed"])] = r
    return recs


def arm(r, sec, hist, t, a, k):
    return r["sections"][sec][hist][t]["arms"][a].get(k)


def cnt(homes, pred):
    return sum(1 for h in homes if pred(h))


def lines(recs, allow_partial=False):
    """Every prereg line as {name: {count, n, need, met}} plus the verdict. recs: {seed: per-home record}."""
    have = tuple(h for h in HOMES if h in recs)
    out = {"homes": list(have), "lines": {}, "notes": []}
    L = out["lines"]
    if len(have) < len(HOMES):
        out["notes"].append(f"INCOMPLETE: {len(have)}/12 homes ({sorted(set(HOMES) - set(have))} missing)")
        if not allow_partial:
            out["verdict"] = "INCOMPLETE"
            return out
    fi = tuple(h for h in FAIL_INTACT if h in recs)
    fl = tuple(h for h in FAIL_LESION if h in recs)
    pi = tuple(h for h in PASS_INTACT if h in recs)
    pls = tuple(h for h in PASS_LESION if h in recs)
    I, LS = "intact_ep", "lesion"

    def put(name, count, n, need, met=None):
        L[name] = {"count": count, "n": n, "need": need, "met": (count >= need) if met is None else met}
        return L[name]["met"]

    M = lambda h, sec, a, hist="off", t="2": arm(recs[h], sec, hist, t, a, "M")   # noqa: E731
    E = lambda h, sec, a, t="2", hist="off": arm(recs[h], sec, hist, t, a, "E")   # noqa: E731

    # ---- VOID-0 (instrument; checked first)
    bank_ok = all(recs[h]["banked"]["intact"]["name_ok"] is (h not in FAIL_INTACT) and
                  recs[h]["banked"]["lesion"]["name_ok"] is (h not in FAIL_LESION) for h in have)
    put("VOID0.banked_failing_sets_match_prereg", int(bank_ok), 1, 1)
    put("VOID0.plumbing_all_homes", cnt(have, lambda h: recs[h]["plumbing_pass"]), len(have), len(have))
    v_i = put("VOID0.intact.U_Mname<0_failing", cnt(fi, lambda h: M(h, I, "U") < 0), len(fi), 4) & \
        put("VOID0.intact.U_Mname>0_passing", cnt(pi, lambda h: M(h, I, "U") > 0), len(pi), 6)
    v_l = put("VOID0.lesion.U_Mname<0_failing", cnt(fl, lambda h: M(h, LS, "U") < 0), len(fl), 3) & \
        put("VOID0.lesion.U_Mname>0_passing", cnt(pls, lambda h: M(h, LS, "U") > 0), len(pls), 7)
    void = not (bank_ok and L["VOID0.plumbing_all_homes"]["met"] and v_i and v_l)
    out["void"] = void

    # ---- KILL-0
    k0a = not put("K0a.ALL_Mname>0_failing_intact(trigger_if_not_met)", cnt(fi, lambda h: M(h, I, "ALL") > 0),
                  len(fi), 4)
    put("K0a.report.ALL_Mname>0_failing_lesion", cnt(fl, lambda h: M(h, LS, "ALL") > 0), len(fl), 3)
    empty_regime = (not k0a) and put("K0a.empty_clause.ALL_E>U_E+1_failing_intact",
                                     cnt(fi, lambda h: E(h, I, "ALL") > E(h, I, "U") + TOL), len(fi), 3)
    out["ALL_label"] = "empty-regime (no carrier inference)" if empty_regime else \
        ("K0-a triggered" if k0a else "ALL fixes the margin (t2 holds only the turn-1 reply; says little on the carrier)")
    dropped = {}
    for s in SOURCES:
        c = f"CUE8{s}"
        b = not put(f"K0b.{s}.CUE>max(RANDE,WRONG)_failing_intact(trigger_if_count<=2)",
                    cnt(fi, lambda h: M(h, I, c) > max(M(h, I, f"RANDE{s}"), M(h, I, f"WRONG{s}"))), len(fi), 3)
        cc = not put(f"K0c.{s}.CUE_beats_DECAY(M_higher_and_E<=)_failing_intact(trigger_if_count<=2)",
                     cnt(fi, lambda h: M(h, I, c) > M(h, I, f"DECAY{s}") and E(h, I, c) <= E(h, I, f"DECAY{s}")),
                     len(fi), 3)
        dd = put(f"K0d.{s}.CUE_E>U_E+1_any_probe_turn_intact_homes(trigger_if_count>=3)",
                 cnt(have, lambda h: any(E(h, I, c, t) > E(h, I, "U", t) + TOL for t in PROBE_TURNS)), len(have), 3)
        dropped[s] = [n for n, x in (("K0-b", b), ("K0-c", cc), ("K0-d", dd)) if x]
    out["dropped"] = dropped
    survivors = [s for s in SOURCES if not dropped[s]]
    kill = k0a or not survivors

    # ---- LEAD-0 (all lines, one source)
    lead = {}
    for s in SOURCES:
        c = f"CUE8{s}"
        l1 = not void
        l2 = put(f"L2.{s}.CUE_Mname>0_failing_intact", cnt(fi, lambda h: M(h, I, c) > 0), len(fi), 4) & \
            put(f"L2.{s}.CUE_Mname>0_failing_lesion", cnt(fl, lambda h: M(h, LS, c) > 0), len(fl), 3)
        l3 = put(f"L3.{s}.CUE>RANDE_failing_intact", cnt(fi, lambda h: M(h, I, c) > M(h, I, f"RANDE{s}")), len(fi), 4) & \
            put(f"L3.{s}.CUE>WRONG_failing_intact", cnt(fi, lambda h: M(h, I, c) > M(h, I, f"WRONG{s}")), len(fi), 4)
        l4 = put(f"L4.{s}.CUE_M>DECAY_failing_intact", cnt(fi, lambda h: M(h, I, c) > M(h, I, f"DECAY{s}")),
                 len(fi), 4) & \
            put(f"L4.{s}.CUE_E<=DECAY_E_failing_intact", cnt(fi, lambda h: E(h, I, c) <= E(h, I, f"DECAY{s}")),
                len(fi), 4)
        l5 = True
        for sec in (I, LS):
            l5 &= put(f"L5.{s}.{sec}.Mcat_and_Msis>=U-1", cnt(have, lambda h: M(h, sec, c, "off", "3") >=
                                                              M(h, sec, "U", "off", "3") - TOL and
                                                              M(h, sec, c, "off", "4") >= M(h, sec, "U", "off", "4") - TOL),
                      len(have), 11)
            for t in PROBE_TURNS:
                l5 &= put(f"L5.{s}.{sec}.E_rise<=1.t{t}", cnt(have, lambda h: E(h, sec, c, t) <= E(h, sec, "U", t) + TOL),
                          len(have), 11)
            for t in ("3", "4"):
                l5 &= put(f"L5.{s}.{sec}.UV_rise<=1.t{t}",
                          cnt(have, lambda h: arm(recs[h], sec, "off", t, c, "UV") <=
                              arm(recs[h], sec, "off", t, "U", "UV") + TOL), len(have), 11)
        l6 = put(f"L6.{s}.Hfix.CUE_Mcat_and_Msis>=U_failing_intact",
                 cnt(fi, lambda h: M(h, I, c, "fix", "3") >= M(h, I, "U", "fix", "3") and
                     M(h, I, c, "fix", "4") >= M(h, I, "U", "fix", "4")), len(fi), 4) & \
            put(f"L6.{s}.Hfix.t7_lpDan_CUE<=U_failing_intact",
                cnt(fi, lambda h: arm(recs[h], I, "fix", "7", c, "lp_dan_story") <=
                    arm(recs[h], I, "fix", "7", "U", "lp_dan_story")), len(fi), 4)
        cells = [(h, I) for h in fi] + [(h, LS) for h in fl]
        fr = [recs[h]["sections"][sec]["off"]["2"]["arm_rec"]["frac"][c] for h, sec in cells]
        er = [recs[h]["sections"][sec]["off"]["2"]["engagement_U"][f"e_r_{s}"] for h, sec in cells]
        chance = recs[have[0]]["sections"][I]["off"]["2"]["engagement_U"]["chance"]
        med_er = statistics.median(er) if er else float("nan")
        l7 = put(f"L7.{s}.frac_in_(0,1)_t2_failing_home_sections", sum(1 for x in fr if 0 < x < 1), len(cells),
                 len(cells)) & \
            put(f"L7.{s}.median_e_r>=2xm/N", round(med_er, 4), round(2 * chance, 4), round(2 * chance, 4),
                met=med_er >= 2 * chance)
        lead[s] = {"L1": l1, "L2": l2, "L3": l3, "L4": l4, "L5": l5, "L6": l6, "L7": l7,
                   "L3_wins": L[f"L3.{s}.CUE>RANDE_failing_intact"]["count"] + L[f"L3.{s}.CUE>WRONG_failing_intact"]["count"]}
    out["lead"] = lead
    leaders = [s for s in survivors if all(lead[s][k] for k in ("L1", "L2", "L3", "L4", "L5", "L6", "L7"))]
    if len(fi) < len(FAIL_INTACT) or len(have) < len(HOMES):
        out["verdict"] = "INCOMPLETE (lines computed on the homes present; no verdict)"
    elif void:
        out["verdict"] = "VOID-0 (the teacher-forced probe does not see the weekly defect, or a plumbing check failed)"
    elif kill:
        why = ["K0-a: the read-time own-voice-subtraction method is killed for this defect"] if k0a else []
        why += [f"source {s} dropped by {', '.join(dropped[s])}" for s in SOURCES if dropped[s]]
        out["verdict"] = "KILL-0 (a verdict on the METHOD; next: the learned self/other tag): " + "; ".join(why)
    elif leaders:
        win = max(leaders, key=lambda s: (lead[s]["L3_wins"], s == "k"))
        out["verdict"] = (f"LEAD-0 CUE8{win}: DEV LEAD (seeds 13-24, the homes the defect was selected on), "
                          f"teacher-forced, CUE8{win}: own-name margin fixed in both sections, beats energy-matched, "
                          f"wrong-cue and matched-own_decay controls on paired sign counts, no relocation on the "
                          f"forced-correct history. Earns Step 1 only; not a claim.")
    elif not any(lead[s]["L2"] and lead[s]["L3"] and lead[s]["L4"] for s in SOURCES):
        out["verdict"] = ("AMBIGUOUS: ALL passes K0-a but neither source meets L2-L4. Run CUE16 (--m 16, both sources) "
                          "once with the same lines; if it still fails, KILL the cue-addressed variant "
                          "('rank-limited read-time subtraction'). Stop.")
    else:
        out["verdict"] = "BETWEEN LEAD-0 and KILL-0: record and stop (no m tuning, no new Q sources)."
    out["diagnostics"] = diagnostics(recs, have)
    out["sb_incumbent"] = SB
    return out


def diagnostics(recs, have):
    """Reported, never gates: r-vs-k alignment, D = S - N decomposition, the intact no-episode readout."""
    d = {}
    for sec in ("intact", "lesion"):
        per = [recs[h]["diag"][f"align_{sec}"]["name"]["rk_top_overlap_median_per_layer"] for h in have]
        if per:
            med = [round(statistics.median(x), 4) for x in zip(*per)]
            d[f"rk_overlap_name_cue_{sec}_median_per_layer"] = med
            d[f"rk_overlap_{sec}_layers_<=0.25"] = f"{sum(1 for x in med if x <= 0.25)}/{len(med)}"
    low = d.get("rk_overlap_intact_layers_<=0.25", "0/1").split("/")
    d["rk_reading"] = ("median overlap <= 0.25 in most layers: a CUE8k failure reads as 'key-sourced Q does not reach "
                       "the read'; CUE8r is the informative arm") if int(low[0]) * 2 > int(low[1]) else \
        "r and k cue spaces overlap above 0.25 in most layers"
    dec = {}
    for h in have:
        c = recs[h]["sections"]["intact_ep"]["off"]["3"].get("decomposition")
        if c:
            dec[h] = c
    if dec:
        res = [statistics.median(x) for x in zip(*[c["res_rel_per_layer"][1:] for c in dec.values()])]
        d["decomp_homes"] = sorted(dec)
        d["decomp_res_rel_median_per_layer_gt0"] = [round(x, 4) for x in res]
        d["decomp_layer0_after_first"] = {h: c["layer0_after_first"] for h, c in dec.items()}
        d["decomp_wording"] = ("||D_res||/||D|| > 0.5 in most layers > 0: say 'the S-minus-N difference'; drop "
                               "'counterfactual source split / in-state efference record'") \
            if sum(1 for x in res if x > 0.5) * 2 > len(res) else "residual <= 0.5 in most layers > 0"
    d["intact_noep_Mname>0_failing_intact"] = {
        a: sum(1 for h in FAIL_INTACT if h in recs and arm(recs[h], "intact_noep", "off", "2", a, "M") > 0)
        for a in ("U", "ALL", "CUE8k", "CUE8r", "DECAYk", "DECAYr")}
    d["rande_flagged_cells"] = sum(recs[h]["sections"][sec][hist][t]["arm_rec"]["rande_flagged"][s]
                                   for h in have for sec in recs[h]["sections"] for hist in recs[h]["sections"][sec]
                                   for t in recs[h]["sections"][sec][hist] for s in SOURCES)
    return d


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*", default=[os.path.dirname(os.path.abspath(__file__))])
    ap.add_argument("--allow-partial", action="store_true", help="compute the lines on the homes present (no verdict)")
    ap.add_argument("--out", default=None, help="table.json path (default: next to the first input)")
    a = ap.parse_args(argv)
    recs = load(a.paths)
    if not recs:
        print("no m0_s*.json found: UNDEFINED (nothing evaluable; this is not a score)")
        return None
    t = lines(recs, a.allow_partial)
    first = a.paths[0] if os.path.isdir(a.paths[0]) else os.path.dirname(a.paths[0])
    out = a.out or os.path.join(first, "table.json")
    with open(out, "w") as fh:
        json.dump(t, fh, indent=1)
    for n in t["notes"]:
        print(n)
    for k, v in t["lines"].items():
        print(f"  {k:<82} {v['count']}/{v['n']} need {v['need']}  {'MET' if v['met'] else '-'}")
    for k in ("ALL_label", "dropped", "lead", "diagnostics", "sb_incumbent"):
        if k in t:
            print(f"{k}: {json.dumps(t[k]) if not isinstance(t[k], str) else t[k]}")
    print(f"VERDICT: {t['verdict']}")
    print(f"wrote {out}")
    return t


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
