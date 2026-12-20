# asm Step 0b gate (plan 5.2; readings fixed in asm0b_readings.md before the read). Applies design 2 (assembly override)
# and design 3 (assembly + collapsed z) to every abstaining row of the live reads; logs every row; tallies the bars.
# usage: asm0b_gate.py <test2_reads.json> <dev_reads.json> <out.json>
import json, sys, collections
Z0 = 2.0


def med(x):
    x = sorted(x); n = len(x)
    return x[n // 2] if n % 2 else 0.5 * (x[n // 2 - 1] + x[n // 2])


def stats(v):
    m = med(v); return m, med([abs(a - m) for a in v])


def pair_table(t):
    """pairz.py / rules.py asm(): lived episodes, symmetric strength, robust z over all lived pairs, mutual NN."""
    M, perm = t["M"], [e["permanent"] for e in t["eps"]]
    L = [i for i in range(len(M)) if not perm[i]]
    sym = {(a, b): 0.5 * (M[a][b] + M[b][a]) for a in L for b in L if a < b}
    m, mad = stats(list(sym.values()))
    nn = {i: max((j for j in L if j != i), key=lambda j: M[i][j]) for i in L}
    tab = {}
    for (a, b), x in sym.items():
        tab[frozenset((a, b))] = {"a": a, "b": b, "strength": x, "z": (x - m) / (1.4826 * mad),
                                  "mnn": nn[a] == b and nn[b] == a}
    asm = {k for k, v in tab.items() if v["mnn"] and v["z"] >= Z0}
    return tab, asm, nn


def cls(row):
    lab = row["lab"]
    if row["kind"].startswith("open"):
        return "open"
    if lab is None:
        return "other:" + row["kind"]
    if lab["kind"] == "identity":
        return "identity"
    if lab["told"]:
        return "upd" if lab["wall"] == "update" else "told"
    return lab["kind"]          # never / dup-untold


def gate_trunk(life, t):
    tab, asm, nn = pair_table(t)
    perm = [e["permanent"] for e in t["eps"]]
    cr = [e["created"] for e in t["eps"]]
    out = []
    for r in t["rows"]:
        s, G, z = r["s"], r["near_idx"], r["z"]
        abst = z < Z0
        assert abst == (r["chosen"] is None), (life, r["qid"])
        Gl = [g for g in G if not perm[g]]
        key = frozenset(G) if len(G) == 2 else None
        p = tab.get(key) if key is not None and len(Gl) == 2 else None
        d2 = bool(abst and len(G) == 2 and len(Gl) == 2 and key in asm)
        rest = [s[k] for k in range(len(s)) if k not in G]
        mr, madr = stats(rest)
        b = max(range(len(s)), key=lambda k: s[k])
        zc = (s[b] - mr) / (1.4826 * madr + 1e-6)
        d3 = bool(d2 and zc >= Z0)
        win = max(G, key=lambda g: (cr[g], s[g]))
        lab = r["lab"] or {}
        c = cls(r)
        out.append({"life": life, "qid": r["qid"], "q": r["q"], "cls": c, "item": r["item"], "z": round(z, 3),
                    "zc": round(zc, 3), "abstain": abst, "G": G, "G_lived": len(Gl),
                    "pair": None if p is None else {"z": round(p["z"], 3), "mnn": p["mnn"],
                                                    "strength": round(p["strength"], 4)},
                    "nn_of_G": {g: nn.get(g) for g in G} if len(G) <= 3 else None,
                    "d2": d2, "d3": d3, "winner": win if d2 else None,
                    "winner_text": t["eps"][win]["text"] if d2 else None,
                    "winner_perm": perm[win] if d2 else None,
                    "src": lab.get("src"), "old": lab.get("old"),
                    "winner_is_src": (win == lab.get("src")) if d2 and lab.get("told") else None,
                    "G_text": [t["eps"][g]["text"][:90] for g in G] if abst else None})
    return out, sorted([sorted(k) for k in asm]), {f"{v['a']}-{v['b']}": round(v["z"], 2) for k, v in tab.items()
                                                    if v["mnn"]}


def tally(rows, col):
    F = [r for r in rows if r[col]]
    upd = [r for r in F if r["cls"] == "upd"]
    told = [r for r in F if r["cls"] in ("upd", "told")]
    safe = [r for r in F if r["cls"] in ("never", "dup-untold", "open")]
    idl = [r for r in F if r["cls"] == "identity"]
    return {"fires": len(F), "update_fires": len(upd), "update_fires_src": sum(r["winner_is_src"] for r in upd),
            "told_fires": len(told), "told_fires_src": sum(r["winner_is_src"] for r in told),
            "never_dup_open_fires": len(safe), "identity_fires": len(idl),
            "identity_fires_lived": sum(not r["winner_perm"] for r in idl),
            "by_cls": dict(collections.Counter(r["cls"] for r in F))}


def main(t2p, dvp, outp):
    T2, DV = json.load(open(t2p)), json.load(open(dvp))
    res = {"reads": {"test2": t2p, "dev": dvp, "device": [T2["device"], DV["device"]]}, "Z0": Z0, "lives": {}}
    rows_t2, rows_dv = [], []
    for split, D, acc in (("test2", T2, rows_t2), ("dev", DV, rows_dv)):
        for life, t in D["trunks"].items():
            assert t["hash_before"] == t["hash_after"], life
            rr, asm, mnn = gate_trunk(life, t)
            acc.extend(rr)
            res["lives"][life] = {"split": split, "assemblies": asm, "mnn_pair_z": mnn, "E": len(t["eps"]),
                                  "abstain": sum(r["abstain"] for r in rr)}
    dev_open = [r for r in rows_dv if r["cls"] == "open"]
    bars = {"d2": {"update": 6, "src_frac": 0.90, "safety": 2}, "d3": {"update": 4, "src_frac": 0.90, "safety": 1}}
    summ = {}
    for col in ("d2", "d3"):
        a, dv, do = tally(rows_t2, col), tally(rows_dv, col), tally(dev_open, col)
        safety = a["never_dup_open_fires"] + a["identity_fires_lived"] + do["fires"]
        frac_all = a["told_fires_src"] / a["told_fires"] if a["told_fires"] else None
        frac_upd = a["update_fires_src"] / a["update_fires"] if a["update_fires"] else None
        B = bars[col]
        g1 = a["update_fires"] >= B["update"]
        g2 = (frac_all is not None and frac_all >= B["src_frac"]) and (frac_upd is not None and frac_upd >= B["src_frac"])
        g3 = safety <= B["safety"]
        summ[col] = {"test2": a, "dev_all": dv, "dev_open": do, "safety_pooled": safety,
                     "src_frac_all_told": frac_all, "src_frac_update": frac_upd,
                     "bar_update": [a["update_fires"], ">=", B["update"], g1],
                     "bar_newest_src": [frac_all, frac_upd, ">=", B["src_frac"], g2],
                     "bar_safety": [safety, "<=", B["safety"], g3], "pass": g1 and g2 and g3,
                     "safety_fail": not g3 or not g2}
    d2, d3 = summ["d2"], summ["d3"]
    if d2["pass"]:
        verdict, pick = "GO-to-0c", "design 2 (assembly override)"
    elif d3["pass"]:
        verdict, pick = "GO-to-0c", "design 3 (assembly + collapsed z) replaces design 2"
    else:
        verdict, pick = "STOP", None
    res.update(summary=summ, verdict=verdict, asm_arm=pick,
               firing_rows=[r for r in rows_t2 + rows_dv if r["d2"]],
               abstain_rows_test2=[r for r in rows_t2 if r["abstain"]],
               abstain_rows_dev_open=[r for r in dev_open if r["abstain"]],
               kinds_test2=dict(collections.Counter(r["cls"] for r in rows_t2)),
               abstain_by_cls_test2=dict(collections.Counter(r["cls"] for r in rows_t2 if r["abstain"])))
    json.dump(res, open(outp, "w"), indent=1)
    print("kinds test2:", res["kinds_test2"])
    print("abstain by cls test2:", res["abstain_by_cls_test2"])
    for col in ("d2", "d3"):
        S = summ[col]
        print(col, "test2", S["test2"], "| dev_open", S["dev_open"]["fires"], "| dev_all", S["dev_all"]["by_cls"])
        print("   bars:", S["bar_update"], S["bar_newest_src"], S["bar_safety"], "PASS" if S["pass"] else "FAIL")
    print("VERDICT", verdict, pick)
    print("--- firing rows (d2; d3 marked)")
    for r in res["firing_rows"]:
        print(f"{r['life']:22s} {r['cls']:10s} {r['q'][:44]:44s} z={r['z']:.2f} zc={r['zc']:.2f} G={r['G']} "
              f"pairz={r['pair']['z']} d3={r['d3']} win={r['winner']} src={r['src']} ok={r['winner_is_src']} "
              f"| {r['winner_text'][:60]!r}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
