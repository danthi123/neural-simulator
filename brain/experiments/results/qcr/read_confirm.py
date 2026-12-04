# Capability: Memory selection (pattern completion and separation)
# Record: brain/research/2026-12-04-rho-confirm-prereg.md (frozen bars, pre-stated LEAD-CONFIRMED / FAIL lines)
# Expected-fail: none (a reader)
"""rho out-of-sample read on the six fresh lives: frozen bars (BAR 0.937, MARGIN 0.2, pretrained rho), no refit.

Usage: python brain/experiments/results/qcr/read_confirm.py <qcr json> ... (one per seed)
"""
import json
import re
import sys

BAR, MARGIN = 0.937, 0.2
STOP = set("what is my the a an of to in do i did who where when how which was are your you me for on at name called".split())


def told(r):
    return [x for x in r["rows"] if x["kind"] in ("H", "rotating") and not x["no_telling"]]


def fires(x):
    return x["pre_best_rho"] >= BAR and x["pre_rho_margin"] >= MARGIN


def hit(x):
    return x["in_set"] and x["pre_rho_win_source"] and fires(x)


def auroc(pos, neg):
    if not pos or not neg:
        return float("nan")
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def words(t):
    return {w for w in re.findall(r"[a-z']+", t.lower()) if w not in STOP and len(w) > 2}


def main(paths):
    R = [json.load(open(p)) for p in paths]
    tot = {"rho_hit": 0, "w_hit": 0, "in_set": 0, "src_win": 0, "never_fire": 0, "never_n": 0}
    pos, neg_never, neg_dup = [], [], []
    seeds_better = 0
    items = {}
    lex = []
    for r in R:
        T = told(r)
        rh = sum(hit(x) for x in T)
        wh = sum(x["weighted_hit"] for x in T)
        seeds_better += rh > wh
        tot["rho_hit"] += rh
        tot["w_hit"] += wh
        tot["in_set"] += sum(x["in_set"] for x in T)
        tot["src_win"] += sum(bool(x["in_set"] and x["pre_rho_win_source"]) for x in T)
        pos += [x["pre_best_rho"] for x in T]
        nv = [x for x in r["rows"] if x["kind"] == "never"]
        nd = [x for x in r["rows"] if x["kind"] == "neardup"]
        neg_never += [x["pre_best_rho"] for x in nv]
        neg_dup += [x["pre_best_rho"] for x in nd]
        tot["never_fire"] += sum(fires(x) for x in nv)
        tot["never_n"] += len(nv)
        for x in T:
            items.setdefault(x["item"], []).append(hit(x))
            src = [c for c in x["cands"] if c["source"]]
            share = [c for c in x["cands"] if not c["source"] and words(c["text"]) & words(x["q"])]
            if src and share:
                lex.append((x["item"], max(c["pre_rho"] for c in src), max(c["pre_rho"] for c in share)))
        print(f"s{r['seed']}: told {len(T)} | rho HIT {rh} vs weighted HIT {wh} | in-set {sum(x['in_set'] for x in T)} "
              f"src wins {sum(bool(x['in_set'] and x['pre_rho_win_source']) for x in T)} | never fires "
              f"{sum(fires(x) for x in nv)}/{len(nv)}")
        for x in T:
            print(f"   {x['item']:10} {'HIT ' if hit(x) else 'w-HIT' if x['weighted_hit'] else '    '} in_set {int(x['in_set'])} "
                  f"rho {x['pre_best_rho']:.2f} m {x['pre_rho_margin']:.2f} {x['pre_rho_win_answer'][:55]!r}")
    a_nv, a_nd = auroc(pos, neg_never), auroc(pos, neg_dup)
    sw = tot["src_win"] / max(tot["in_set"], 1)
    print(f"\nPOOLED: rho HIT {tot['rho_hit']} vs weighted HIT {tot['w_hit']}; source wins {tot['src_win']}/{tot['in_set']} "
          f"in-set ({sw:.0%}); AUROC told vs never {a_nv:.3f}, told vs near-dup {a_nd:.3f}; never-told fires "
          f"{tot['never_fire']}/{tot['never_n']}; seeds with rho HIT > weighted {seeds_better}/{len(R)}")
    print(f"distinct told items {len(items)}; items with any rho HIT {sum(any(v) for v in items.values())}")
    if lex:
        print(f"lexical-copy control (rows with a non-source candidate sharing a content word with the question): {len(lex)}; "
              f"source rho > best word-sharing non-source rho on {sum(s > n for _, s, n in lex)}/{len(lex)}")
    ok = (tot["rho_hit"] >= 2 * tot["w_hit"] and tot["rho_hit"] >= tot["w_hit"] + 8 and sw >= 0.70 and a_nv >= 0.80
          and a_nd >= 0.80 and tot["never_fire"] <= 3 and seeds_better >= 4)
    fail = tot["rho_hit"] <= tot["w_hit"] + 3 or sw <= 0.50 or a_nv <= 0.65
    print(f"OUTCOME: {'FAIL' if fail else 'LEAD-CONFIRMED' if ok else 'ANYTHING ELSE (report only)'}")


if __name__ == "__main__":
    main(sys.argv[1:])
