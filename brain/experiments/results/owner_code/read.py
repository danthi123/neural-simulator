# Capability: Self and identity
# Record: brain/research/2026-12-08-self-other-tag-research-round.md (D1 / D2 / D3 lines fixed there, quoted below)
# Expected-fail: none (a reader)
"""Owner-code reader: applies the research round's pre-stated PASS/FAIL lines to owner_code_probe.py outputs.

Usage: python brain/experiments/results/owner_code/read.py _scratch/owner_code/oc_s*.json   (one file per seed)
"""
import json
import sys


def auroc(pos, neg):
    if not pos or not neg:
        return None
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def f(x):
    return "  -  " if x is None else f"{x:.3f}"


def read_d1(R):
    d1 = [r["d1"] for r in R]
    dev = d1[0]["dev"]
    L = dev["chosen_layer"]
    print(f"D1 ROC  dev T1 per layer {[None if x is None else round(x, 3) for x in dev['per_layer_T1']]} -> layer {L}")
    # "Kill fast. If T1 on the dev fold is < 0.70 at every layer, stop before the 80% read."
    if any(d["dev"]["kill"] for d in d1):
        print("D1 OUTCOME: KILL-FAST (dev T1 < 0.70 at every layer; stopped before the 80% read)")
        return
    pool = d1[0]["pool"]
    for d, r in zip(d1[1:], R[1:]):   # the frozen cortex is the same in every seed's run: D1 T1/T2 must agree
        dif = max(abs((x[k] or 0) - (y[k] or 0)) for x, y in zip(d["pool"]["per_layer"], pool["per_layer"])
                  for k in ("T1", "T2a", "T2b"))
        if dif > 1e-3:
            print(f"   WARNING s{r['seed']}: D1 pool AUROCs differ from s{R[0]['seed']} by {dif:.4f} (nondeterminism)")
    print("   AUROC = pooled out-of-fold decision values (PRIMARY, read by the lines); fold-mean = mean per-fold AUROC")
    print("   layer   T1    T2a   T2b   src   per   shuf  | fold-mean T1  T2a   T2b   shuf")
    for t in pool["per_layer"]:
        print(f"   L{t['layer']:2d}{'*' if t['layer'] == L else ' '}  {f(t['T1'])} {f(t['T2a'])} {f(t['T2b'])} "
              f"{f(t['source'])} {f(t['person'])} {f(t['shuffled'])} |        {f(t.get('T1_foldmean'))} "
              f"{f(t.get('T2a_foldmean'))} {f(t.get('T2b_foldmean'))} {f(t.get('shuffled_foldmean'))}")
    at = pool["at_chosen"]
    # FAIL: "T1 < 0.75 at every layer on the primary features."
    fail = all((t["T1"] or 0) < 0.75 for t in pool["per_layer"])
    # PASS-STRONG: "On the primary features, T2a and T2b test-cell AUROC are both >= 0.80 at the dev-chosen layer."
    #              "The shuffled control is <= 0.60."
    def prim(sfx):
        g = lambda k: at.get(k + sfx)
        return (g("T2a") or 0) >= 0.80 and (g("T2b") or 0) >= 0.80 and (g("shuffled") if g("shuffled") is not None
                                                                           else 1) <= 0.60
    primary = prim("")
    fail_fm = all((t.get("T1_foldmean") or 0) < 0.75 for t in pool["per_layer"])
    if "T1_foldmean" in at and (prim("_foldmean") != primary or fail_fm != all((t["T1"] or 0) < 0.75
                                                                               for t in pool["per_layer"])):
        print("   NOTE: the fold-mean AUROCs would flip the primary / FAIL line (pooled is the stated primary; "
              "report this disagreement)")
    # "T4: the banked-delta T1 is >= 0.80 on >= 5/6 seeds."
    t4 = {r["seed"]: d["T4"]["at_chosen"] for r, d in zip(R, d1)}
    t4_ok = sum((v["auroc"] or 0) >= 0.80 for v in t4.values())
    print("   T4/T5 are CROSS-FIT: each banked episode / winner / question is scored by the probe whose training folds "
          "exclude its fact group")
    if any(v["n_brain"] <= 2 for v in t4.values()):
        print("   NOTE: T4 has n_brain <= 2 per seed, so its AUROC is coarse; >= 0.80 then reads 'both identity items "
              "outrank most tellings'")
    for s, v in t4.items():
        print(f"   T4 s{s}: banked AUROC {f(v['auroc'])} (brain {v['n_brain']} / user {v['n_user']}, "
              f"{v.get('n_crossfit', '?')} cross-fit; user-sign "
              f"{f(v['user_sign_frac'])}; T2a-probe {f(v.get('auroc_T2a_probe'))} T2b-probe {f(v.get('auroc_T2b_probe'))})")
    # "T5: o(q) and o(winner) have opposite signs on >= 5/6 "My name is Pixel" rows, and on <= 2 of the rho6 told HIT
    #  rows in total (the cost to right fetches)."
    pix = [x for d in d1 for x in d["T5"]["pixel_rows"]]
    hit = [x for d in d1 for x in d["T5"]["hit_rows"] if x["bstar_hit"]]
    rc = [x for d in d1 for x in d["T5"]["hit_rows"] if x["rc_hit"]]
    pix_opp, hit_opp = sum(x["opposite"] for x in pix), sum(x["opposite"] for x in hit)
    print(f"   T5 Pixel rows opposite {pix_opp}/{len(pix)}; B* told HIT rows opposite {hit_opp}/{len(hit)} "
          f"(read_confirm 0.937/0.2 set: {sum(x['opposite'] for x in rc)}/{len(rc)})")
    for x in pix:
        print(f"      pixel o(q) {x['o_q']:+.2f} o(w) {x['o_w']:+.2f} banked {x['o_w_banked']}  [{x['transcript']}]")
    old = [x["transcript"] for x in pix if "2026-12-08" not in x["transcript"]]
    if old:
        print(f"   DISCLOSED DEVIATION: {len(old)} Pixel row(s) read from a non-12-08 transcript (spec: 12-08 weekly): {old}")
    for d, r in zip(d1, R):
        for x in d["heldout"]:
            print(f"   held-out s{r['seed']} o {x['o']:+.2f} {x['text'][:60]!r}")
        break
    if len(pix) != 6 or len(R) != 6:
        print(f"   NOTE: {len(R)} seed files, {len(pix)} Pixel rows (the lines are stated on 6)")
    t5 = pix_opp >= 5 and hit_opp <= 2
    print(f"   @L{L}: T1 {f(at['T1'])} T2a {f(at['T2a'])} T2b {f(at['T2b'])} shuffled {f(at['shuffled'])} | primary "
          f"{'pass' if primary else 'fail'} | T4 {t4_ok}/{len(t4)} seeds >= 0.80 | T5 {'pass' if t5 else 'fail'}")
    if fail:
        # "FAIL: T1 < 0.75 at every layer on the primary features. The frozen 1.5B cortex has no linear owner code."
        out = "FAIL (T1 < 0.75 at every layer)"
    elif primary and t4_ok >= 5 and t5:
        out = "PASS-STRONG"
    elif primary and len(t4) - t4_ok >= 2:
        # "SPLIT: the primary passes and T4 fails on >= 2 seeds."
        out = "SPLIT"
    elif (at["T1"] or 0) >= 0.90 and not ((at["T2a"] or 0) >= 0.80 and (at["T2b"] or 0) >= 0.80):
        # "PASS-WEAK (report-only; does not meet the prerequisite): T1 >= 0.90 but T2 fails."
        out = "PASS-WEAK (report-only; does not meet the prerequisite)"
    else:
        out = "NONE OF THE STATED LINES (report only)"
    print(f"D1 OUTCOME: {out}")


def read_d2(R):
    d2 = [r["d2"] for r in R]
    a = [x["flr"] for d in d2 for x in d["a"]]
    b = [x["flr"] for d in d2 for x in d["b"]]
    dd = [x["flr"] for d in d2 for x in d["d"]]
    # "PASS: AUROC((b) vs (a)) >= 0.85 pooled."
    au = auroc(b, a)
    # "Owner consistency on (d): FLR sign follows owner, not surface person, on >= 0.75 of items." ((d) is user-owned:
    #  the sign that follows owner is FLR < 0, tau = 0)
    cons = sum(x < 0 for x in dd) / len(dd) if dd else None
    # "(e): Nova > Pixel on 6/6 seeds' cue states."
    e = [(r["seed"], d["e"][d["e_primary"]]) for r, d in zip(R, d2) if d.get("e_primary")]
    e_ok = sum(v["nova_gt_pixel"] for _, v in e)
    print(f"D2 FLR  AUROC(b vs a) pooled {f(au)} (n_b {len(b)}, n_a {len(a)}); (d) FLR<0 {f(cons)} (n {len(dd)}); "
          f"(e) Nova > Pixel {e_ok}/{len(e)} seeds")
    for s, v in e:
        rep = {k: round(x["nova"] - x["pixel"], 3) for k, x in R[[r["seed"] for r in R].index(s)]["d2"]["e"].items()}
        print(f"   (e) s{s}: Nova {v['nova']:+.3f} Pixel {v['pixel']:+.3f}  (Nova - Pixel by cue state: {rep})")
    c = [x["flr"] for d in d2 for x in d["c"] if x["flr"] is not None]
    if c:
        print(f"   (c) report-only: own greedy answers mean FLR {sum(c) / len(c):+.3f}, FLR > 0 on "
              f"{sum(x > 0 for x in c)}/{len(c)}")
    # "FAIL: AUROC < 0.70, or (d) consistency < 0.5."
    if (au is not None and au < 0.70) or (cons is not None and cons < 0.5):
        out = "FAIL"
    elif au is not None and au >= 0.85 and cons is not None and cons >= 0.75 and len(e) == 6 and e_ok == 6:
        out = "PASS"
    else:
        out = "NEITHER PASS NOR FAIL (report only)"
    print(f"D2 OUTCOME: {out}")


def read_d3(R):
    S = [(r["seed"], r["d3"]["summary"]) for r in R]
    fix = sum(s["FIX"] for _, s in S)
    n_on = sum(s["own_name_rows"] for _, s in S)
    costs = {k: s["COST"] for k, s in S}
    intr = sum(s["INTRUSION_removed"] for _, s in S)
    print(f"D3 AIB  FIX {fix}/{n_on} own-name rows; COST per seed {costs}; INTRUSION removed {intr} "
          f"(base {sum(s['INTRUSION_base'] for _, s in S)}); own-name OK at baseline "
          f"{sum(s['own_name_ok_base'] for _, s in S)}/{n_on}")
    print("   DISCLOSED DEVIATION: D3 ran on the six rho6 homes only; spec section 5 also names the six weekly 12-08 "
          "homes (not on this disk)")
    for note in R[0]["d3"]["summary"].get("notes", []):
        print(f"   NOTE: {note}")
    dan = [(r["seed"], x) for r in R for x in r["d3"]["summary"].get("dan_row", [])]
    if dan:
        print(f"   dan row (oracle artefact, not a cost): base->own hit {[(s, int(x['base_hit']), int(x['own_hit'])) for s, x in dan]}")
    lg = [r["d3_logged"] for r in R if r.get("d3_logged")]
    if lg:
        print(f"   logged-candidate variant (report-only): FIX {sum(x['FIX'] for x in lg)}/"
              f"{sum(x['own_name_rows'] for x in lg)} COST {[x['COST'] for x in lg]}")
    # "Recall use is WORTH building only if FIX >= 4/6 own-name rows and COST <= 1 per seed."
    # "If FIX < 2/6, recall is not where a tag pays. The tag's whole payoff is then in sleep, which is the barred
    #  perspective lever. The amendment must say that plainly rather than present a recall switch as the use."
    if n_on != 6:
        print(f"   NOTE: {n_on} own-name rows (the lines are stated on 6)")
    if fix >= 4 and all(c <= 1 for c in costs.values()):
        out = "WORTH (recall use)"
    elif fix < 2:
        out = "FIX < 2/6: recall is not where a tag pays (payoff in sleep, the barred perspective lever)"
    else:
        out = "NOT WORTH (between the lines; report only)"
    print(f"D3 OUTCOME: {out}")


def main(paths):
    R = sorted((json.load(open(p)) for p in paths), key=lambda r: r["seed"])
    if any(r.get("smoke") for r in R):
        print(f"SMOKE FILES ({R[0]['model']}): instrument check only, NOT a result")
    print(f"seeds {[r['seed'] for r in R]} model {R[0]['model']}")
    read_d1(R)
    read_d2(R)
    read_d3(R)


if __name__ == "__main__":
    main(sys.argv[1:])
