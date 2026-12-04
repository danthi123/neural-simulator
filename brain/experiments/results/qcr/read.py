# Capability: Memory selection (pattern completion and separation)
# Record: brain/research/2026-12-04-qcr-selection-diag.md (pre-stated LEAD / KILL lines)
# Expected-fail: none (a reader)
"""QCR read: bars fitted on s10 only (maximize told HIT - never-told fires), frozen, applied to s10-12; classes per told
row (H / rotating with a telling; dan and nova excluded): HIT / GATE / R-LOSS / KEY; the pre-stated LEAD and KILL lines.

Usage: python brain/experiments/results/qcr/read.py <qcr_s10.json> <qcr_s11.json> <qcr_s12.json> [--cortex pre|live]
"""
import argparse
import json

NONTOLD = ("never", "greet")
NAME_PET = ("pixel", "marguerite")


def told_rows(r):
    return [x for x in r["rows"] if x["kind"] in ("H", "rotating") and not x["no_telling"]]


def nontold_rows(r):
    return [x for x in r["rows"] if x["kind"] in NONTOLD or x["kind"].startswith("open-")]


def fires(x, cx, bar, m):
    return x[f"{cx}_best_kappa"] >= bar and x[f"{cx}_margin"] >= m


def klass(x, cx, bar, m):
    if not x["in_set"]:
        return "KEY"
    if not x[f"{cx}_win_source"]:
        return "R-LOSS"
    return "HIT" if fires(x, cx, bar, m) else "GATE"


def fit(r, cx):
    best = None
    ks = sorted({round(x[f"{cx}_best_kappa"], 3) for x in r["rows"]})
    for bar in [-1e9] + ks:
        for m in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0):
            hit = sum(klass(x, cx, bar, m) == "HIT" for x in told_rows(r))
            nf = sum(fires(x, cx, bar, m) for x in r["rows"] if x["kind"] == "never")
            obj = (hit - nf, -nf, bar, m)
            if best is None or obj > best[0]:
                best = (obj, bar, m)
    return best[1], best[2]


def auroc(pos, neg):
    if not pos or not neg:
        return float("nan")
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs=3)
    ap.add_argument("--cortex", default="pre", choices=("pre", "live"))
    ap.add_argument("--signal", default="kappa", choices=("kappa", "rho"), help="rho: amendment R (trace-dependence)")
    a = ap.parse_args(argv)
    cx = a.cortex
    R = [json.load(open(f)) for f in a.files]
    if a.signal == "rho":   # amendment R: read the rho columns under the kappa-style names (same lines, same classes)
        for r in R:
            for x in r["rows"]:
                for k_rho, k in (("best_rho", "best_kappa"), ("rho_margin", "margin"), ("rho_win_source", "win_source"),
                                 ("rho_win_permanent", "win_permanent"), ("rho_win_answer", "win_answer")):
                    x[f"{cx}_{k}"] = x[f"{cx}_{k_rho}"]
    assert [r["seed"] for r in R] == [10, 11, 12], "files must be s10, s11, s12 in order"
    bar, m = fit(R[0], cx)
    print(f"# QCR read ({cx} cortex, signal {a.signal}); bars fitted on s10: KAPPA_BAR {bar}, KAPPA_MARGIN {m}")
    tot = {"HIT": 0, "GATE": 0, "R-LOSS": 0, "KEY": 0}
    insrc = inset = keep = cur_hit = perm = same_class = 0
    s1112 = 0
    pos, neg = [], []
    for r in R:
        cl = {k: 0 for k in tot}
        w_hits = 0
        for x in told_rows(r):
            k = klass(x, cx, bar, m)
            cl[k] += 1
            tot[k] += 1
            inset += x["in_set"]
            insrc += bool(x["in_set"] and x[f"{cx}_win_source"])
            w_hits += x["weighted_hit"]
            if x["weighted_hit"]:
                cur_hit += 1
                keep += k == "HIT"
            perm += bool(x[f"{cx}_win_permanent"])
            if x["item"] in NAME_PET and not x[f"{cx}_win_source"] and not x[f"{cx}_win_permanent"]:
                same_class += 1
            if r["seed"] in (11, 12):
                s1112 += k == "HIT"
            pos.append(x[f"{cx}_best_kappa"])
        neg += [x[f"{cx}_best_kappa"] for x in nontold_rows(r)]
        print(f"s{r['seed']}: {cl} | weighted winner is a source (instrument: weighted HIT+GATE) {w_hits}")
        for x in told_rows(r):
            print(f"   {x['item']:10} {klass(x, cx, bar, m):6} k {x[f'{cx}_best_kappa']:.2f} m {x[f'{cx}_margin']:.2f} "
                  f"{'PERM ' if x[f'{cx}_win_permanent'] else ''}{x[f'{cx}_win_answer'][:55]!r}")
    au = auroc(pos, neg)
    print(f"\nPOOLED told rows: {tot}; source wins kappa on {insrc}/{inset} in-set rows; current weighted hits kept "
          f"{keep}/{cur_hit}; s11+s12 HIT {s1112}/12; permanent-episode winners on told rows {perm}; same-class wrong "
          f"winners on name/pet rows {same_class}/6; AUROC best kappa told vs non-told {au:.3f}")
    lead = (tot["HIT"] >= 9 and insrc >= 10 and keep >= min(3, cur_hit) and s1112 >= 5 and perm <= 1 and au >= 0.75)
    kill = tot["HIT"] <= 5 or insrc <= 6 or perm >= 3 or au <= 0.60 or same_class >= 4
    print(f"LEAD {lead} | KILL {kill} -> OUTCOME {'KILL' if kill else 'LEAD' if lead else 'ANYTHING ELSE (report only)'}")
    print("(note: 'permanent-episode winners' counts any permanent episode, the Nova line's proxy; the prereg's instrument "
          "check is read from the weighted-winner column: it should be HIT + GATE = 5 pooled)")


if __name__ == "__main__":
    main()
