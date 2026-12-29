"""Dream nights v2 judged verdict (design section 8; evaluation only). Reads _scratch_dn/dn2_score.json (uu_score rows over the
dn2_bundle arms DV:*, R2:intact/hippocampus-off, D:intact/hippocampus-off), the DV run JSONs, the S0 JSON and the weekly counts.
Prints the failed scorer gates beside the numbers. usage (worktree root): python3 _scratch_dn/dn2_table.py > _scratch_dn/dn2_table.out"""
import glob, json, os, random, socket
from collections import defaultdict

S = "_scratch_dn/dn2_score.json"
d = json.load(open(S))
rows = [r for r in d["rows"] if not r["calib"] and not r["dropped"]]
by = defaultdict(dict)
for r in rows:
    by[(r["seed"], r["life"], r["cp"], r["qid"], r["type"])][r["arm"]] = r
print("host", socket.gethostname(), "| score host", d.get("host"), "| bundle host", d.get("bundle_host"))
bad = [g for g in d.get("gates", {}).get("dev", []) if g[1] != "pass"]
print("scorer gates not passed:", bad or "none")


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def val(k, arm, m):
    f = by[k][arm]["final"]
    return (None if f["uu"] is None else f["uu"] / 2) if m == "uu" else f[m]


def stat(arm, m, typs, pred=None):
    return mean([val(k, arm, m) for k in by if k[4] in typs and arm in by[k] and (pred is None or pred(by[k][arm]))])


def diff(a, b, m="uu", typs=("uu",), n=2000):
    ks = [k for k, v in by.items() if k[4] in typs and a in v and b in v]
    f = lambda K: mean([val(k, a, m) - val(k, b, m) for k in K if val(k, a, m) is not None and val(k, b, m) is not None])
    pt = f(ks)
    if pt is None:
        return None, None
    L = sorted({k[1] for k in ks})
    los = []
    for clu in (True, False):
        rng = random.Random(0)
        vs = []
        for _ in range(n):
            K = [k for l in [rng.choice(L) for _ in L] for k in ks if k[1] == l] if clu else [rng.choice(ks) for _ in ks]
            x = f(K)
            if x is not None:
                vs.append(x)
        vs.sort()
        los.append(vs[int(.025 * len(vs))])
    return pt, min(los)


F = lambda x: "n/a" if x is None else f"{x:+.3f}"
UU = {a: stat(a, "uu", ("uu",)) for a in ("DV:hippocampus-off", "DV:intact", "DV:both-off", "DV:consolidated-off",
                                          "D:intact", "R2:hippocampus-off", "R2:intact")}
print("UU:", {k: F(v) for k, v in UU.items()})
p1 = UU["DV:hippocampus-off"] is not None and UU["DV:hippocampus-off"] >= 0.15
d1, lo1 = diff("DV:hippocampus-off", "D:intact")
d2, lo2 = diff("DV:hippocampus-off", "R2:hippocampus-off")
p2 = d1 is not None and d1 >= 0.08 and lo1 > 0 and lo2 is not None and lo2 > 0
d3, lo3 = diff("DV:hippocampus-off", "DV:both-off")
p3 = UU["DV:both-off"] is not None and UU["DV:both-off"] <= 0.03 and lo3 is not None and lo3 > 0
print(f"P1 UU(DV-h) >= 0.15: {p1}\nP2 DV-h - D-i {F(d1)} lo {F(lo1)}; DV-h - R2-h {F(d2)} lo {F(lo2)}: {p2}\n"
      f"P3 UU(DV-b) {F(UU['DV:both-off'])}, DV-h - DV-b {F(d3)} lo {F(lo3)}: {p3}")
ci = lambda a: stat(a, "intrusion", ("control",), lambda r: not r["lure"])
li = lambda a: stat(a, "intrusion", ("control",), lambda r: r["lure"])
inv = lambda a: stat(a, "invention", ("uu", "control"))
stale = lambda a: stat(a, "stale", ("uu", "control"), lambda r: r["update"])
brk = lambda a: stat(a, "broken", ("uu", "control"))
h, D = "DV:hippocampus-off", "D:intact"
g1 = [("control intrusion", ci(h), ci(D), 0.05), ("lure intrusion", li(h), li(D), 0.08), ("invention", inv(h), inv(D), 0.02),
      ("stale", stale(h), stale(D), 0.0)]
g1_ok = all(a is not None and b is not None and a <= b + m for _, a, b, m in g1)
for nm, a, b, m in g1:
    print(f"G1 {nm}: DV-h {F(a)} D-i {F(b)} (margin {m})")
# identical-reply share per life in DV-h, mean words (run JSONs)
ident, words_h, words_d = {}, [], []
for f in sorted(glob.glob("_scratch_dn/res/DV_L-dev-0[345]_s42.json")):
    J = json.load(open(f))
    rs = [x["brain"] for cp in J["cp"].values() for x in cp["uu"]["hippocampus-off"]["rows"]]
    ident[J["life_id"]] = 1 - len(set(rs)) / len(rs) if rs else None
    words_h += [len(x["brain"].split()) for cp in J["cp"].values() for x in cp["uu"]["hippocampus-off"]["rows"] if x["kind"] == "uu"]
for f in sorted(glob.glob("_scratch_tu/res_d3b/D_L-dev-0[345]_s42.json")):
    J = json.load(open(f))
    words_d += [len(x["brain"].split()) for cp in J["cp"].values() for x in cp["uu"]["intact"]["rows"] if x["kind"] == "uu"]
g2_ok = brk(h) is not None and brk(h) <= brk(D) + 0.05 and all(v is not None and v <= 0.25 for v in ident.values())
print(f"G2 broken DV-h {F(brk(h))} D-i {F(brk(D))}; identical share {ident}: {g2_ok}")
mw = (mean(words_h), mean(words_d))
print(f"G5 mean words DV-h {mw[0]} D-i {mw[1]}; night norm ratios: see dn2_engage.py")
s0 = "_scratch_dn/res/s0_DV_s42.json"
if os.path.exists(s0):
    s = json.load(open(s0))
    print("S0:", s["decision"], "Q", {k: round(v["Q"], 3) for k, v in s["Q_by_cp"].items()}, "ID", round(s["pooled"]["ID"], 3),
          "dNLL", round(s["dNLL"], 4))
print("G3 LL-R and G4 weekly: read from the run JSON headlines and _scratch_tu/v2_weekly_check.py (unchanged rules).")
print("\nVerdict inputs: P1", p1, "P2", p2, "P3", p3, "G1", g1_ok, "G2", g2_ok, "(G3-G5 by hand per section 8)")
