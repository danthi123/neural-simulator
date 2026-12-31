#!/usr/bin/env python3
"""Applies WG_BARS.md Stage 0 literally to wg_offline.py's two outputs and prints the label (stdlib only; python -I).
usage: wg_bars.py s0 dev.json rbench.json"""
import json, os, sys, collections as C

HERE = os.path.dirname(os.path.abspath(__file__)); WN = os.path.join(os.path.dirname(HERE), "_scratch_wn")
GOOD = ("R", "T", "V")
LIVES = ("L-dev-03", "L-dev-04", "L-dev-05")
COLS = ("prod", "erg", "argmax", "kap0.25", "rgr")


def key(r):
    return (r["run"], r["cp"], r["qid"], r["q"])


def main(dev_path, rb_path):
    D = json.load(open(dev_path)); R = D["rows"]
    B = json.load(open(rb_path)); P = B["pooled"]["prod"]; E = B["pooled"]["erg"]
    ref = {key(r): r for r in json.load(open(os.path.join(WN, "rows.json"))) if r["set"] == "primary"}
    g = lambda r, v: r["kind"][v] in GOOD                                                      # noqa: E731
    res = []
    par = sum(r["ref"] is not None and r["ref"]["j"] == r["j"]["prod"]
              and (r["ref"]["kind"] or "none") == r["kind"]["prod"] for r in R)
    rbpar = (round(P["TOP1"], 3) == .958 and P["U_NEW"] == 45 and P["U_n"] == 48 and round(P["SIB_ERR"], 3) == .035
             and P["OLD_ERR"] == 0)
    saved = sum(t["prod_equals_saved"] for t in B["trunks"].values())
    s00 = (len(R) == 406 and len(ref) == 406 and len({key(r) for r in R}) == 406 and par == 406 and rbpar
           and D["uncached"] == 0 and len(B["trunks"]) == 8)
    res.append(("S0-0", s00, f"LL-R prod == rows.json {par}/{len(R)}; rbench prod TOP1 {P['TOP1']:.4f}, U-NEW {P['U_NEW']}/{P['U_n']}, "
                             f"SIB-ERR {P['SIB_ERR']:.4f}, OLD-ERR {P['OLD_ERR']} (equal to rbench_score.json on {saved}/8 trunks); uncached reads {D['uncached']}"))
    n = {v: sum(g(r, v) for r in R) for v in COLS}
    fix = [r for r in R if g(r, "erg") and not g(r, "prod")]
    brk = [r for r in R if g(r, "prod") and not g(r, "erg")]
    res.append(("S0-1", n["erg"] >= 186, f"good {n['erg']}/406 vs production {n['prod']} (net {n['erg']-n['prod']:+d}; fixes {len(fix)}, breaks {len(brk)}); bar >= 186"))
    U = C.defaultdict(list)
    for r in R:
        U[(r["life"], r["qid"])].append(g(r, "erg") - g(r, "prod"))
    per = {l: sum(sum(v) / len(v) for k, v in U.items() if k[0] == l) for l in LIVES}
    net = sum(per.values())
    res.append(("S0-2", net >= 5 and all(x >= -1e-9 for x in per.values()) and sum(x > 1e-9 for x in per.values()) >= 2,
                f"unique-probe net {net:+.2f} over {len(U)} probes; " + ", ".join(f"{l} {per[l]:+.2f}" for l in LIVES)
                + "; bar >= +5.0, every life >= 0, >= 2 lives > 0"))
    upd = [r for r in R if r["ptype"] == "update"]
    old = {v: sum(r["kind"][v] == "OLD" for r in R) for v in COLS}
    last = {v: sum(r["kind"][v] == "R" for r in upd) for v in COLS}
    res.append(("S0-3", old["erg"] <= 9 and last["erg"] >= 7,
                f"superseded picks {old['erg']} (production {old['prod']}); update-last {last['erg']}/{len(upd)} "
                f"(production {last['prod']}); bar <= 9 and >= 7"))
    res.append(("S0-4", E["TOP1"] >= .938 and E["U_NEW"] >= 44 and E["SIB_ERR"] <= .055 and E["OLD_ERR"] <= 1,
                f"rbench pooled TOP1 {E['TOP1']:.4f}, U-NEW {E['U_NEW']}/{E['U_n']}, SIB-ERR {E['SIB_ERR']:.4f}, OLD-ERR {E['OLD_ERR']}; "
                f"bar >= .938, >= 44, <= .055, <= 1"))

    def is_b(m):
        br, w = m["best_right"], m["winner"]
        return (m["winner_kind"] not in GOOD + ("OLD", "none") and br is not None and br["near"]
                and w.get("created_day", 0) >= br["created_day"])
    bb = [r for r in R if is_b(ref[key(r)])]
    b1 = [r for r in bb if ref[key(r)]["best_right"]["rank"] == 1]
    keepw = sum(r["j"]["erg"] == r["j"]["prod"] for r in b1)
    ab = [r for r in R if g(r, "prod") and not g(r, "argmax")]
    keepg = sum(r["j"]["erg"] == r["j"]["prod"] for r in ab)
    share = keepw / len(b1) if b1 else 1.0
    res.append(("S0-5", share < .5 and keepg >= 10,
                f"(a) ERG keeps production's wrong pick on {keepw}/{len(b1)} ({share:.0%}; bar < 50%) of the class-(b) rank-1 rows "
                f"(class (b) {len(bb)}); (b) argmax breaks {len(ab)} rows, ERG keeps production's good pick on {keepg}; bar >= 10"))
    abst = sum((r["j"]["erg"] is None) != (r["j"]["prod"] is None) for r in R)
    cues = sum(len(t["choices"]["prod"]) for t in B["trunks"].values())
    abrb = sum((a is None) != (b is None) for t in B["trunks"].values() for a, b in zip(t["choices"]["prod"], t["choices"]["erg"]))
    res.append(("S0-6", abst == 0 and abrb == 0, f"abstention mismatches {abst}/{len(R)} LL-R rows, {abrb}/{cues} rbench cues"))

    for name, ok, txt in res:
        print(f"{name} {'PASS' if ok else 'FAIL'}: {txt}")
    d = {x[0]: x[1] for x in res}
    label = "VOID" if not (d["S0-0"] and d["S0-6"]) else ("PASS-TO-HELD-OUT" if all(d.values()) else "NULL")
    print(f"LABEL: {label}")
    if label == "VOID":
        return

    print("\n-- report only --")
    print("columns (good / superseded / update-last):", {v: (n[v], old[v], last[v]) for v in COLS})
    for v in COLS[1:]:
        print(f"  {v} vs prod: fixes {sum(g(r, v) and not g(r, 'prod') for r in R)}, breaks {sum(g(r, 'prod') and not g(r, v) for r in R)}")
    sets = [("D s42+s102 cp7/14", lambda r: r["run"].startswith("D_")),
            ("DR set D s42 cp14", lambda r: r["run"].startswith("D_") and r["seed"] == 42 and r["cp"] == 14),
            ("d1s s43/44/100/101", lambda r: r["run"].startswith("d1s")), ("d1b s42", lambda r: r["run"].startswith("d1b")),
            ("cp<=14", lambda r: r["cp"] <= 14), ("cp>14", lambda r: r["cp"] > 14)]
    sets += [(l, (lambda l: lambda r: r["life"] == l)(l)) for l in LIVES]
    sets += [(f"cp{c}", (lambda c: lambda r: r["cp"] == c)(c)) for c in sorted({r["cp"] for r in R})]
    for name, f in sets:
        S = [r for r in R if f(r)]
        print(f"  {name:20s} rows {len(S):3d} " + " ".join(f"{v} {sum(g(r, v) for r in S):3d}" for v in COLS)
              + f" | moved {sum(r['moved'] for r in S):3d} fix {sum(g(r,'erg') and not g(r,'prod') for r in S):3d} "
              f"lost {sum(g(r,'prod') and not g(r,'erg') for r in S):3d}")
    st = D["stores"]
    print(f"edges: {len(st)} stores, lived episodes with an edge {sum(s['with_edge'] for s in st)}/{sum(s['lived'] for s in st)} "
          f"(per store {min(s['share'] for s in st):.2f}-{max(s['share'] for s in st):.2f}); created sorted on all: {all(s['created_sorted'] for s in st)}")
    fired = [r for r in R if r["j"]["prod"] is not None]
    print(f"fired rows {len(fired)}: with any edge inside G {sum(bool(r['edges_into_G']) for r in fired)}, with an edge into b "
          f"{sum(bool(r['edges_into_b']) for r in fired)}; chain path lengths {dict(sorted(C.Counter(len(r['path']) for r in fired).items()))}")
    mv = [r for r in R if r["moved"]]
    print(f"ERG moved from production on {len(mv)} rows: to argmax b {sum(r['j']['erg'] == r['b'] for r in mv)}, "
          f"further along a chain {sum(r['j']['erg'] != r['b'] for r in mv)}; ERG == argmax on {sum(r['j']['erg'] == r['j']['argmax'] for r in fired)}/{len(fired)} fired")
    print("class (b) rank-1: ERG good", sum(g(r, "erg") for r in b1), f"/{len(b1)}; argmax breaks: ERG good {sum(g(r,'erg') for r in ab)}/{len(ab)}")

    def cases(rs, title):
        seen = C.OrderedDict()
        for r in rs:
            k = (r["life"], r["qid"], r["text"]["prod"], r["text"]["erg"])
            seen.setdefault(k, []).append(r)
        print(f"\n{title}: {len(rs)} rows, {len(seen)} distinct (probe, winner pair) cases")
        for (l, q, a, b), v in seen.items():
            x = v[0]
            print(f"  [{l} {q} x{len(v)} {x['kind']['prod']}->{x['kind']['erg']}] Q: {x['q']!r}\n      prod: {a!r}\n      erg:  {b!r}")
    cases(fix, "FIXES"); cases(brk, "BREAKS")
    for t, x in B["trunks"].items():
        print(f"  rbench {t:9s} " + " | ".join(f"{v} TOP1 {x['metrics'][v]['TOP1']:.3f} U {x['metrics'][v]['U_NEW']} "
              f"SIB {x['metrics'][v]['SIB_ERR']:.2f} OLD {x['metrics'][v]['OLD_ERR']}" for v in ("prod", "erg"))
              + f" | edges {x['table']['with_edge']}/{x['table']['lived']} moved {len(x['moved'])}")
    print("rbench pooled:", {v: (round(B["pooled"][v]["TOP1"], 4), B["pooled"][v]["U_NEW"], round(B["pooled"][v]["SIB_ERR"], 4),
                                 B["pooled"][v]["OLD_ERR"]) for v in COLS})
    print("\nrbench moved rows:")
    for t, x in B["trunks"].items():
        for m in x["moved"]:
            print(f"  [{t} {m['wall']}] {m['q']!r} src={m['src']} prod {m['prod_i']}{'*' if m['prod_i']==m['src'] else ''} {m['prod']!r} -> erg {m['erg_i']}{'*' if m['erg_i']==m['src'] else ''} {m['erg']!r}")


if __name__ == "__main__":
    main(sys.argv[2], sys.argv[3])
