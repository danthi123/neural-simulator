#!/usr/bin/env python3
"""Prints WN_BARS.md's O0-O6 and the offline label from wn_offline.py's two outputs (stdlib only; python -I).
usage: wn_bars.py offline llr.json rbench.json"""
import json, os, sys, collections as C

HERE = os.path.dirname(os.path.abspath(__file__))
GOOD = ("R", "T", "V")
LIVES = ("L-dev-03", "L-dev-04", "L-dev-05")


def key(r):
    return (r["run"], r["cp"], r["qid"], r["q"])


def main(llr_path, rb_path):
    D = json.load(open(llr_path)); R = D["rows"]
    B = json.load(open(rb_path))
    ref = {key(r): r for r in json.load(open(os.path.join(HERE, "rows.json"))) if r["set"] == "primary"}
    g = lambda r, v: r["kind"][v] in GOOD                                                      # noqa: E731
    res = []
    par = sum(r["ref"] is not None and r["ref"]["j"] == r["j"]["prod"]
              and (r["ref"]["kind"] or "none") == r["kind"]["prod"] for r in R)
    P = B["pooled"]["prod"]
    rbpar = (round(P["TOP1"], 2) == .96 and P["U_NEW"] == 45 and P["U_n"] == 48 and round(P["SIB_ERR"], 2) == .03
             and P["OLD_ERR"] == 0)
    saved = sum(t["prod_equals_saved"] for t in B["trunks"].values())
    o0 = len(R) == 406 and len(ref) == 406 and len({key(r) for r in R}) == 406 and par == 406 and rbpar
    res.append(("O0", o0, f"LL-R prod == rows.json {par}/{len(R)}; rbench prod TOP1 {P['TOP1']:.4f}, U-NEW {P['U_NEW']}/{P['U_n']}, "
                          f"SIB-ERR {P['SIB_ERR']:.4f}, OLD-ERR {P['OLD_ERR']}; choices equal to rbench_score.json on {saved}/{len(B['trunks'])} trunks"))

    n = {v: sum(g(r, v) for r in R) for v in ("prod", "rgr", "argmax", "kap0.25")}
    fix = [r for r in R if g(r, "rgr") and not g(r, "prod")]
    brk = [r for r in R if g(r, "prod") and not g(r, "rgr")]
    res.append(("O1", n["rgr"] >= 186, f"good {n['rgr']}/406 ({n['rgr']/406:.1%}) vs production {n['prod']} (net {n['rgr']-n['prod']:+d}; fixes {len(fix)}, breaks {len(brk)}); bar >= 186"))

    U = C.defaultdict(list)
    for r in R:
        U[(r["life"], r["qid"])].append(g(r, "rgr") - g(r, "prod"))
    per = {l: sum(sum(v) / len(v) for k, v in U.items() if k[0] == l) for l in LIVES}
    net = sum(per.values())
    res.append(("O2", net >= 5 and all(x >= -1e-9 for x in per.values()) and sum(x > 1e-9 for x in per.values()) >= 2,
                f"unique-probe net {net:+.2f} over {len(U)} probes; " + ", ".join(f"{l} {per[l]:+.2f}" for l in LIVES)
                + "; bar >= +5.0, every life >= 0, >= 2 lives > 0"))

    dr = [r for r in R if r["run"].startswith("D_") and r["seed"] == 42 and r["cp"] == 14]
    dg = sum(g(r, "rgr") for r in dr); dl = sum(g(r, "prod") and not g(r, "rgr") for r in dr)
    res.append(("O3", len(dr) == 24 and dg >= 11 and dl <= 1,
                f"DR set ({len(dr)} rows) good {dg} vs {sum(g(r, 'prod') for r in dr)}; lost {dl}; bar good >= 11 and lost <= 1"))

    upd = [r for r in R if r["ptype"] == "update"]
    old = {v: sum(r["kind"][v] == "OLD" for r in R) for v in n}
    last = {v: sum(r["kind"][v] == "R" for r in upd) for v in n}
    res.append(("O4", old["rgr"] <= 9 and last["rgr"] >= 7,
                f"superseded picks {old['rgr']} (production {old['prod']}); update probes picking the last telling {last['rgr']}/{len(upd)} "
                f"(production {last['prod']}); bar <= 9 and >= 7"))

    Q = B["pooled"]["rgr"]
    res.append(("O5", Q["TOP1"] >= P["TOP1"] - .02 and Q["U_NEW"] >= 44 and Q["SIB_ERR"] <= P["SIB_ERR"] + .02 and Q["OLD_ERR"] <= 1,
                f"rbench pooled TOP1 {Q['TOP1']:.4f} (production {P['TOP1']:.4f}), U-NEW {Q['U_NEW']}/{Q['U_n']}, "
                f"SIB-ERR {Q['SIB_ERR']:.4f}, OLD-ERR {Q['OLD_ERR']}; bar TOP1 >= prod-.02, U-NEW >= 44, SIB-ERR <= prod+.02, OLD-ERR <= 1"))

    def is_b(m):
        br, w = m["best_right"], m["winner"]
        return (m["winner_kind"] not in GOOD + ("OLD", "none") and br is not None and br["near"]
                and w.get("created_day", 0) >= br["created_day"])
    b1 = [r for r in R if is_b(ref[key(r)]) and ref[key(r)]["best_right"]["rank"] == 1]
    link = [r for r in b1 if r["partner"] is not None and r["j"]["prod"] == r["partner"]]
    ab = [r for r in R if g(r, "prod") and not g(r, "argmax")]
    kept = sum(r["j"]["rgr"] == r["j"]["prod"] for r in ab)
    keptg = sum(g(r, "rgr") for r in ab)
    share = len(link) / len(b1) if b1 else 1.0
    res.append(("O6", share < .5 and kept >= 10,
                f"(a) rule D's newest is b's partner on {len(link)}/{len(b1)} ({share:.0%}; bar < 50%) of the (b) rank-1 rows; "
                f"(b) argmax breaks {len(ab)} rows, RGR keeps the production pick on {kept} (good under RGR {keptg}); bar >= 10"))

    for name, ok, txt in res:
        print(f"{name} {'PASS' if ok else 'FAIL'}: {txt}")
    label = "VOID" if not res[0][1] else ("GO" if all(x[1] for x in res) else "NULL")
    print(f"LABEL: {label}")
    if label == "VOID":
        return

    print("\n-- report only --")
    print("columns (good / superseded / update-last):", {v: (n[v], old[v], last[v]) for v in n})
    print("argmax fixes/breaks:", sum(g(r, "argmax") and not g(r, "prod") for r in R), len(ab),
          "; kap0.25:", sum(g(r, "kap0.25") and not g(r, "prod") for r in R), sum(g(r, "prod") and not g(r, "kap0.25") for r in R))
    sets = [("D s42+s102 cp7/14", lambda r: r["run"].startswith("D_")), ("D s42 cp14", lambda r: r in dr),
            ("d1s s43/44/100/101", lambda r: r["run"].startswith("d1s")), ("d1b s42", lambda r: r["run"].startswith("d1b")),
            ("cp<=14", lambda r: r["cp"] <= 14), ("cp>14", lambda r: r["cp"] > 14)]
    sets += [(l, (lambda l: lambda r: r["life"] == l)(l)) for l in LIVES]
    sets += [(f"cp{c}", (lambda c: lambda r: r["cp"] == c)(c)) for c in sorted({r["cp"] for r in R})]
    for name, f in sets:
        S = [r for r in R if f(r)]
        print(f"  {name:20s} rows {len(S):3d} prod {sum(g(r,'prod') for r in S):3d} rgr {sum(g(r,'rgr') for r in S):3d} "
              f"argmax {sum(g(r,'argmax') for r in S):3d} kap0.25 {sum(g(r,'kap0.25') for r in S):3d} "
              f"moved {sum(r['moved'] for r in S):3d} fix {sum(g(r,'rgr') and not g(r,'prod') for r in S):3d} "
              f"lost {sum(g(r,'prod') and not g(r,'rgr') for r in S):3d}")
    st = D["stores"]
    print(f"tables: {len(st)} stores (all lazy); pairs {min(s['pairs'] for s in st)}-{max(s['pairs'] for s in st)}; "
          f"assemblies {min(s['assemblies'] for s in st)}-{max(s['assemblies'] for s in st)}; share of lived traces in an assembly "
          f"{min(s['share_lived_in_assembly'] for s in st):.2f}-{max(s['share_lived_in_assembly'] for s in st):.2f} "
          f"(mean {sum(s['share_lived_in_assembly'] for s in st)/len(st):.2f})")
    mv = [r for r in R if r["moved"]]
    zs = sorted(r["pair_z"] for r in mv if r["j"]["rgr"] == r["partner"])
    print(f"moved rows {len(mv)}: to b {sum(r['j']['rgr'] == r['b'] for r in mv)}, to p {sum(r['j']['rgr'] == r['partner'] for r in mv)}; "
          f"link z of moved-to-p rows: {[round(z, 2) for z in zs]}")
    print("has partner / partner in G (all rows):", sum(r["partner"] is not None for r in R), sum(bool(r["partner_in_G"]) for r in R),
          "; permanent winners prod/rgr/argmax:", [sum(r["permanent"][v] for r in R) for v in ("prod", "rgr", "argmax")])
    for t, x in B["trunks"].items():
        print(f"  rbench {t:9s} " + " | ".join(f"{v} TOP1 {x['metrics'][v]['TOP1']:.3f} U {x['metrics'][v]['U_NEW']} "
              f"SIB {x['metrics'][v]['SIB_ERR']:.2f} OLD {x['metrics'][v]['OLD_ERR']}" for v in ("prod", "rgr"))
              + f" | moved {len(x['moved'])} assemblies {x['table']['assemblies']}")
    print("rbench pooled argmax/kap0.25:", {v: (round(B['pooled'][v]['TOP1'], 4), B['pooled'][v]['U_NEW']) for v in ("argmax", "kap0.25")},
          "; judge-trunk mean TOP1:", {k: round(v, 4) for k, v in B["judge_mean_TOP1"].items()})


if __name__ == "__main__":
    main(sys.argv[2], sys.argv[3])
