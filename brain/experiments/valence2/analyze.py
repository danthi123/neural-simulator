# Capability: Lifelong learning
# Record: brain/research/2026-12-22-growth-native-architecture-design.md (VALENCE-2 §9.3 + Amendment G; before_you_build.sh "VALENCE incremental link closing entity fact store language growth")
# Expected-fail: Lifelong learning is NOT-READY in brain/PREREQUISITES.md (no consolidation, no schema/transfer measures); at 0.25M-4M tokens the KN3 curve is not yet flat, so a growth-slope win was not expected to be decidable here (Amendment G.0 honest limit). Added at commit time, after the run.
"""VALENCE-2 Step 0 analysis: Amendment G bars (primary) + secondary, verdict blocks, results JSON + markdown tables.

GO on a bar = the bar holds on the 2-seed EXPLORE mean (+ per-seed condition on every available seed). No PASS claim is
possible at Step 0 (Amendment G.1 needs 6 seeds + land-result); the overall line is the G.4 Stage-1 gate.
"""
from __future__ import annotations

import json
import math
import os
import socket
import sys

import numpy as np

sys.path.insert(0, "/home/dant123/Projects/sim/_scratch/wt-mixday")
from tools.verdict import Verdict  # noqa: E402

from brain.experiments.valence2.probes import CKPTS  # noqa: E402

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results", "valence2_step0"))
SEEDS = (42, 43)
ARMS = ("full", "frozen_growth", "no_consume", "greedy", "no_merge", "shuffled", "enum")


def load(seed, arm, N):
    p = os.path.join(OUT, "raw", str(seed), arm, "ck_%d.json" % N)
    return json.load(open(p)) if os.path.exists(p) else None


def slope(Ns, ys):
    x = np.log2(np.asarray(Ns, dtype=float))
    return float(np.polyfit(x, np.asarray(ys, dtype=float), 1)[0])


def spearman(a, b):
    if np.ptp(np.asarray(a, float)) == 0 or np.ptp(np.asarray(b, float)) == 0:
        return float("nan")                    # a constant curve (e.g. every E2C censored at 16) has no rank order
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def curves(seed):
    c = {}
    for arm in ARMS:
        pts = [(N, load(seed, arm, N)) for N in CKPTS]
        pts = [(N, r) for N, r in pts if r]
        c[arm] = pts
    c["baselines"] = [(N, load(seed, "baselines", N)) for N in CKPTS if load(seed, "baselines", N)]
    return c


def main():
    C = {s: curves(s) for s in SEEDS}
    Ns = [N for N, _ in C[SEEDS[0]]["full"]]
    for s in SEEDS:
        Ns = [N for N in Ns if N in [n for n, _ in C[s]["full"]] and N in [n for n, _ in C[s]["frozen_growth"]]
              and N in [n for n, _ in C[s]["baselines"]]]
    last = Ns[-1]
    nll = {}                                    # nll[arm][seed] = [per N]
    for s in SEEDS:
        for arm in ARMS:
            d = dict(C[s][arm])
            nll.setdefault(arm, {})[s] = [d[N]["test_nll"] if N in d else math.nan for N in Ns]
        b = dict(C[s]["baselines"])
        for k in ("B0", "B1", "B2"):
            nll.setdefault(k, {})[s] = [b[N][k]["test_nll"] for N in Ns]
        f0 = dict(C[s]["full"])[Ns[0]]["test_nll"]
        nll.setdefault("frozen_all", {})[s] = [f0] * len(Ns)
    S = {k: {s: {"s": slope(Ns, v[s]), "s_early": slope(Ns[:3], v[s][:3]), "s_late": slope(Ns[-3:], v[s][-3:])}
             for s in SEEDS if not any(math.isnan(x) for x in v[s])} for k, v in nll.items()}
    for k in S:
        for s in S[k]:
            e = S[k][s]
            e["F"] = e["s_late"] / e["s_early"] if abs(e["s_early"]) > 1e-9 else float("nan")
    mean = lambda k, f: float(np.mean([S[k][s][f] for s in S[k]]))
    bars = {}
    # instrument preconditions shared by the bars
    ident = [abs(dict(C[s]["full"])[Ns[0]]["test_nll"] - dict(C[s]["frozen_growth"])[Ns[0]]["test_nll"]) < 1e-9
             for s in SEEDS]

    def base_v(label):
        v = Verdict(label)
        v.require("checkpoints >= 4 doublings measured", len(Ns) >= 4)
        v.require("frozen-growth lesion identical to full at 0.25M (same life)", all(ident))
        v.disabled("6-seed generalisation", why="EXPLORE quick test on seeds 42/43; a PASS needs 6 seeds + land-result")
        return v

    # ---------------------------------------------------------------- G1
    g1 = {}
    g1["i_every_doubling_drops_0.01"] = all(all(np.diff(nll["full"][s]) <= -0.01) for s in SEEDS)
    g1["ii_s_full_le_s_B0_mean"] = mean("full", "s") <= mean("B0", "s")
    g1["ii_per_seed"] = all(S["full"][s]["s"] <= S["B0"][s]["s"] for s in SEEDS)
    g1["iii_s_late_full_le_B0"] = mean("full", "s_late") <= mean("B0", "s_late")
    g1["iv_F_full_ge_F_B0_minus_0.10"] = mean("full", "F") >= mean("B0", "F") - 0.10
    v = base_v("G1 loss keeps falling")
    v.require("B0 fitted at every checkpoint", all(len(C[s]["baselines"]) >= len(Ns) for s in SEEDS))
    bars["G1"] = {"parts": g1, "verdict": v.decide(all(g1.values()), verbose=False)}
    # ---------------------------------------------------------------- G2 words
    e2c = {}
    for s in SEEDS:
        fd, ld, bd = dict(C[s]["full"]), dict(C[s]["frozen_growth"]), dict(C[s]["baselines"])
        e2c.setdefault("full", {})[s] = [fd[N]["g2_words"]["e2c"] for N in Ns]
        e2c.setdefault("frozen_growth", {})[s] = [ld[N]["g2_words"]["e2c"] for N in Ns]
        e2c.setdefault("B1", {})[s] = [bd[N]["g2_words"]["B1"]["e2c"] for N in Ns]
        e2c.setdefault("B0", {})[s] = [bd[N]["g2_words"]["B0"]["e2c"] for N in Ns]
    auc = {}
    for s in SEEDS:
        fd, ld, bd = dict(C[s]["full"]), dict(C[s]["frozen_growth"]), dict(C[s]["baselines"])
        auc.setdefault("full", {})[s] = [fd[N]["g2_words"]["mean_auc"] for N in Ns]
        auc.setdefault("frozen_growth", {})[s] = [ld[N]["g2_words"]["mean_auc"] for N in Ns]
        auc.setdefault("B1", {})[s] = [bd[N]["g2_words"]["B1"]["mean_auc"] for N in Ns]
    em = {k: np.mean([v[s] for s in SEEDS], axis=0).tolist() for k, v in e2c.items()}
    ratio = {k: em[k][-1] / em[k][0] for k in em}
    lim = 0.6 if last >= 4_000_000 else 0.7
    g2 = {"ratio_full_le_%.1f" % lim: ratio["full"] <= lim,
          "spearman_le_-0.8": spearman(Ns, em["full"]) <= -0.8,
          "ratio_full_le_ratio_B1_minus_0.20": ratio["full"] <= ratio["B1"] - 0.20}
    censored_all = all(x >= 16 for k in ("full", "frozen_growth", "B1") for s in SEEDS for x in e2c[k][s])
    v = base_v("G2 sample efficiency improves with experience (words)")
    v.require("100 fresh items per checkpoint", True)
    v.require("criterion reachable: some arm's batch-mean AUC reaches 0.8 at some (N, k) (else every E2C is the "
              "censor value 16 and the E2C ratios are 16/16 by construction)", not censored_all)
    v.floor("full mean AUC at k=8, last checkpoint, above chance", measured=float(np.mean(
        [auc["full"][s][-1]["8"] for s in SEEDS])), floor=0.5)
    v.disabled("G2 new facts (paraphrase frame)", why="no paraphrase frames / path aliasing at Step 0; G2 rests on words")
    bars["G2_words"] = {"parts": g2, "e2c_seed_mean": em, "ratio_last_over_first": ratio, "lim": lim,
                  "spearman_full": spearman(Ns, em["full"]), "all_e2c_censored_at_16": censored_all,
                  "verdict": v.decide(all(g2.values()), verbose=False)}
    # ---------------------------------------------------------------- G3
    fr = {}
    for s in SEEDS:
        fd = dict(C[s]["full"])
        fr[s] = {N: fd[N].get("facts") for N in Ns if N >= 500_000}
    r0 = np.mean([fr[s][500_000]["g3_recall_3exp_all200_orig"] for s in SEEDS])
    r0u = np.mean([fr[s][500_000]["g3_recall_3exp_uncorrected100"] for s in SEEDS])
    rend = np.mean([fr[s][last]["g3_recall_3exp_uncorrected100"] for s in SEEDS])
    r1_0 = np.mean([fr[s][500_000]["g3_recall_1exp"] for s in SEEDS])
    r1_e = np.mean([fr[s][last]["g3_recall_1exp"] for s in SEEDS])
    cn = np.mean([fr[s][last]["g3_corr_new_top1"] for s in SEEDS])
    co = np.mean([fr[s][last]["g3_corr_old_top1"] for s in SEEDS])
    ch = np.mean([fr[s][last]["g3_corr_old_in_history"] for s in SEEDS])
    g3 = {"r0_ge_0.80": r0 >= 0.80, "r_end_ge_0.90_r0": rend >= 0.90 * r0u,
          "corr_new_ge_0.85": cn >= 0.85, "corr_old_le_0.10": co <= 0.10, "corr_history_ge_0.90": ch >= 0.90}
    v = base_v("G3 retention: facts (r0 >= 0.80, r_end >= 0.90 r0)")
    v.floor("r0 vs chance (1 of 20)", measured=float(r0), floor=0.05)
    bars["G3_facts"] = {"parts": {k: g3[k] for k in ("r0_ge_0.80", "r_end_ge_0.90_r0")},
                        "verdict": v.decide(g3["r0_ge_0.80"] and g3["r_end_ge_0.90_r0"], verbose=False)}
    v = base_v("G3 retention: corrections (new >= 0.85, old <= 0.10, history >= 0.90)")
    v.require("corrections were injected before the last checkpoint (>= 1.1M)", last >= 1_100_000)
    bars["G3_corrections"] = {"parts": {k: g3[k] for k in ("corr_new_ge_0.85", "corr_old_le_0.10", "corr_history_ge_0.90")},
                              "verdict": v.decide(g3["corr_new_ge_0.85"] and g3["corr_old_le_0.10"]
                                                  and g3["corr_history_ge_0.90"], verbose=False)}
    v = base_v("G3 retention: language (held-out early-article NLL drift vs B0)")
    v.require("held-out early-article sentences withheld from the life", None)
    bars["G3_language"] = {"parts": {}, "verdict": v.decide(False, verbose=False)}
    bars["G3_detail"] = {"parts": g3, "r0_all200": r0, "r0_uncorrected100": r0u, "r_end_uncorrected100": rend,
                  "r_end_over_r0": rend / r0u if r0u else float("nan"), "one_exp_r0": r1_0, "one_exp_end": r1_e,
                  "one_exp_ratio": r1_e / r1_0 if r1_0 else float("nan"), "corr_new": cn, "corr_old": co,
                  "corr_history": ch, "by_N_seed": fr}
    # ---------------------------------------------------------------- G4
    th = lambda arm: np.mean([dict(C[s][arm])[last]["facts"]["g4_twohop_probe_recall"] for s in SEEDS])
    thB1 = np.mean([dict(C[s]["baselines"])[last]["facts_B1"]["g4_twohop_probe_recall"] for s in SEEDS])
    g4 = {"twohop_full_ge_0.50": th("full") >= 0.50, "twohop_ge_lesion_+0.20": th("full") >= th("frozen_growth") + 0.20,
          "twohop_ge_B1_+0.30": th("full") >= thB1 + 0.30}
    v = base_v("G4 generalisation: two-hop (full >= 0.50, >= lesion + 0.20, >= B1 + 0.30)")
    v.require("composed frame shown for the 100 training chains (path pair learnable)", True)
    bars["G4_newword"] = {"parts": {}, "verdict": Verdict("G4 new word in a known slot").require(
        "frame-type A / held-out frame sets built", None).decide(False, verbose=False)}
    bars["G4_twohop"] = {"parts": g4, "twohop": {"full": th("full"), "frozen_growth": th("frozen_growth"), "B1": thB1,
                                          "no_consume": th("no_consume"), "enum": th("enum") if all(
                                              dict(C[s]["enum"]).get(last) for s in SEEDS) else None,
                                          "trained_chains_full": np.mean([dict(C[s]["full"])[last]["facts"][
                                              "g4_twohop_trained_recall"] for s in SEEDS])},
                  "by_N": {N: {s: dict(C[s]["full"])[N]["facts"]["g4_twohop_probe_recall"] for s in SEEDS}
                           for N in Ns if N >= 500_000},
                  "verdict": v.decide(all(g4.values()), verbose=False)}
    # ---------------------------------------------------------------- G5
    ds = {s: S["frozen_growth"][s]["s"] - S["full"][s]["s"] for s in SEEDS}
    g5 = {"i_s_lesion_minus_s_full_ge_0.02": float(np.mean(list(ds.values()))) >= 0.02,
          "i_positive_every_seed": all(x > 0 for x in ds.values()),
          "ii_lesion_ratio_ge_0.90": ratio["frozen_growth"] >= 0.90,
          "ii_full_ratio_le_lesion_-0.25": ratio["full"] <= ratio["frozen_growth"] - 0.25,
          "iii_G4_lesion_margin": g4["twohop_ge_lesion_+0.20"]}
    acc_les = float(np.mean([dict(C[s]["frozen_growth"])[last]["stats"]["accepted"] for s in SEEDS]))
    acc_les0 = float(np.mean([dict(C[s]["frozen_growth"])[Ns[0]]["stats"]["accepted"] for s in SEEDS]))
    acc_full = float(np.mean([dict(C[s]["full"])[last]["stats"]["accepted"] for s in SEEDS]))
    for key, label, parts in (("G5_i", "G5(i) growth is the cause: s_lesion - s_full >= 0.02, positive every seed",
                               ["i_s_lesion_minus_s_full_ge_0.02", "i_positive_every_seed"]),
                              ("G5_ii", "G5(ii) word E2C ratio: lesion >= 0.90 and full <= lesion - 0.25",
                               ["ii_lesion_ratio_ge_0.90", "ii_full_ratio_le_lesion_-0.25"]),
                              ("G5_iii_twohop", "G5(iii) G4 two-hop lesion margin", ["iii_G4_lesion_margin"])):
        v = base_v(label)
        v.require("growth frozen in the lesion after 0.25M (accepted count unchanged 0.25M -> last)",
                  acc_les == acc_les0)
        v.require("growth ran in full (accepted candidates at last > lesion)", acc_full > acc_les)
        v.knob("freeze_growth_at", 250_000, 250_000)
        if key == "G5_ii":
            v.require("E2C criterion reachable (not every E2C censored at 16)", not censored_all)
        bars[key] = {"parts": {k: g5[k] for k in parts}, "verdict": v.decide(all(g5[k] for k in parts), verbose=False)}
    bars["G5_i"]["slope_diff_by_seed"] = ds
    # ---------------------------------------------------------------- secondary
    lastv = {k: float(np.mean([nll[k][s][-1] for s in SEEDS if not math.isnan(nll[k][s][-1])])) for k in nll}
    test_toks = None
    sec = {"S0a_full_le_B2_-0.03": lastv["full"] <= lastv["B2"] - 0.03,
           "S0b_no_consume_costs_ge_0.02": lastv["no_consume"] - lastv["full"] >= 0.02,
           "S0d_soft_le_greedy_-0.01": lastv["full"] <= lastv["greedy"] - 0.01,
           "L7_enum_ge_full_+0.10": (lastv.get("enum", math.nan) - lastv["full"]) >= 0.10,
           "L6_shuffled_vs_js_merges": {"full": lastv["full"], "no_merge": lastv["no_merge"],
                                         "shuffled": lastv["shuffled"]}}
    # S0-c: -G1 cost on test tokens whose bigram is unseen in the life prefix
    from brain.experiments.valence2.data import SeedData
    from brain.experiments.valence2.run_step0 import life_of
    unseen_cost, seen = [], []
    for s in SEEDS:
        sd = SeedData(s)
        _, toks, starts = life_of(sd, s)
        pre = toks[:last]
        V2 = int(max(pre.max(), sd.test.max())) + 2
        keys = np.unique(pre[:-1].astype(np.int64) * V2 + pre[1:])
        te = sd.test.astype(np.int64)
        prev = np.concatenate([[-1], te[:-1]])
        st = set(sd.test_starts.tolist())
        first = np.array([i in st for i in range(len(te))])
        m = ~first & ~np.isin(prev * V2 + te, keys)
        a = np.load(os.path.join(OUT, "raw", str(s), "full", "nll_%d.npy" % last))
        b = np.load(os.path.join(OUT, "raw", str(s), "no_merge", "nll_%d.npy" % last))
        unseen_cost.append(float(b[m].mean() - a[m].mean()))
        seen.append(float(m.mean()))
    sec["S0c_noG1_cost_unseen_bigram_ge_0.20"] = float(np.mean(unseen_cost)) >= 0.20
    sec["S0c_cost_value"] = float(np.mean(unseen_cost))
    sec["unseen_bigram_share"] = float(np.mean(seen))
    by = {}
    for s in SEEDS:
        for arm in ARMS:
            for N, r in C[s][arm]:
                by.setdefault(arm, {}).setdefault(N, []).append(r)
    bytes_curve = {arm: {N: float(np.mean([r["bytes"]["total"] for r in rs])) for N, rs in v_.items()}
                   for arm, v_ in by.items()}
    b0_bytes = {N: float(np.mean([dict(C[s]["baselines"])[N]["bytes"]["B0"] for s in SEEDS])) for N in Ns}
    stats_curve = {arm: {N: {"accepted": float(np.mean([r["stats"]["accepted"] for r in rs])),
                             "accept_rate": float(np.mean([r["stats"]["accept_rate"] for r in rs])),
                             "merges": float(np.mean([r["stats"]["merges"] for r in rs])),
                             "live_roles_by_kind": rs[0]["stats"]["live_roles_by_kind"],
                             "bindings": float(np.mean([r["bytes"]["counts"]["bindings"] for r in rs])),
                             "instances": float(np.mean([r["stats"]["instances"] for r in rs]))}
                         for N, rs in v_.items()} for arm, v_ in by.items() if arm in ("full", "frozen_growth")}
    speed = {arm: float(np.mean([r[-1][1]["life_wall_s"] for r in [C[s][arm] for s in SEEDS] if r]))
             for arm in ARMS if all(C[s][arm] for s in SEEDS)}
    sec["bytes_vs_N"] = {"full": bytes_curve.get("full"), "B0": b0_bytes,
                         "full_last_over_first": bytes_curve["full"][last] / bytes_curve["full"][Ns[0]],
                         "B0_last_over_first": b0_bytes[last] / b0_bytes[Ns[0]],
                         "full_over_B0_last": bytes_curve["full"][last] / b0_bytes[last]}
    sec["structure_vs_N"] = stats_curve
    sec["life_wall_s_to_last"] = speed
    sec["R1_tokens_per_s_full"] = last / speed["full"] if "full" in speed else None
    # ---------------------------------------------------------------- overall (G.4 gate + G.2 verdict rule)
    gate = all(S["full"][s]["s"] <= S["B0"][s]["s"] for s in SEEDS) and all(ds[s] >= 0.02 for s in SEEDS)
    g1ok = bars["G1"]["verdict"]["status"] == "GO"
    g5i = g5["i_s_lesion_minus_s_full_ge_0.02"] and g5["i_positive_every_seed"]
    all_go = all(bars[k]["verdict"]["status"] == "GO" for k in bars if "verdict" in bars[k])
    label = ("PARTIAL-shaped (G1 + G5(i) hold; EXPLORE, 2 seeds)" if g1ok and g5i and not all_go else
             "PASS-shaped (EXPLORE, 2 seeds; not a claim)" if all_go else "FAIL (EXPLORE, 2 seeds)")
    ov = Verdict("VALENCE-2 Step 0 overall: Stage-1 gate (G.4) = both seeds s_full <= s_B0 and s_lesion - s_full >= 0.02")
    ov.require("checkpoints >= 4 doublings measured", len(Ns) >= 4)
    ov.require("frozen-growth lesion identical to full at 0.25M (same life)", all(ident))
    ov.require("B0 fitted at every checkpoint", all(len(C[s]["baselines"]) >= len(Ns) for s in SEEDS))
    ov.disabled("6-seed generalisation", why="EXPLORE quick test on seeds 42/43")
    ovd = ov.decide(gate, verbose=False)
    res = {"experiment": "VALENCE-2 Step 0 (CPU), Amendment G primary", "host": socket.gethostname(),
           "seeds": list(SEEDS), "checkpoints": Ns, "last": last,
           "verdict": ovd, "preconditions": ovd["preconditions"], "stage1_gate": gate, "amendment_G_label": label,
           "bars": bars, "secondary": sec, "test_nll": nll, "slopes": S,
           "g2_mean_auc": auc, "g2_e2c": e2c}
    with open(os.path.join(OUT, "valence2_step0_results.json"), "w") as f:
        json.dump(res, f, indent=1, default=lambda o: o if not isinstance(o, np.generic) else o.item())
    print(json.dumps({"gate": gate, "label": label, "bars": {k: (b["verdict"]["status"], b["parts"]) for k, b in bars.items() if "verdict" in b},
                      "S": {k: {s: {kk: round(vv, 4) for kk, vv in S[k][s].items()} for s in S[k]} for k in S},
                      "lastv": lastv, "sec": {k: v for k, v in sec.items() if k not in ("structure_vs_N",)}},
                     indent=1, default=float))


if __name__ == "__main__":
    main()
