"""RM judged tables (evaluation only). Bars: _scratch_rm/BARS.md. Reads _scratch_rm/rm_score.json (uu_score rows) + run JSONs.
usage (worktree root): python3 _scratch_rm/rm_table.py > _scratch_rm/rm_table.out"""
import json, random, socket
from collections import defaultdict

d = json.load(open("_scratch_rm/rm_score.json"))
rows = [r for r in d["rows"] if not r["calib"] and not r["dropped"]]
by = defaultdict(dict)
for r in rows:
    by[(r["seed"], r["life"], r["cp"], r["qid"], r["type"])][r["arm"]] = r
print("host", socket.gethostname(), "| score host", d["host"], "| bundle host", d["bundle_host"])


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def val(k, arm, m):
    f = by[k][arm]["final"]
    if m == "uu":
        return None if f["uu"] is None else f["uu"] / 2
    return f[m]


def keys(metric, lure=None):
    types = {"uu": ("uu",), "intr": ("control",), "broken": ("uu", "control")}[metric]
    return [k for k in by if k[4] in types]


def stat(ks, arm, m, typs):
    return mean([val(k, arm, m) for k in ks if k[4] in typs and arm in by[k]])


M = {"UU": ("uu", ("uu",)), "ctl_intr": ("intrusion", ("control",)), "broken": ("broken", ("uu", "control"))}


def diff(a, b, name="UU", pool=None, n=2000):
    m, typs = M[name]
    ks = [k for k, v in by.items() if k[4] in typs and a in v and b in v and (pool is None or pool(k))]
    f = lambda S: mean([val(k, a, m) - val(k, b, m) for k in S if val(k, a, m) is not None and val(k, b, m) is not None])
    pt = f(ks)
    if pt is None:
        return "n/a"
    L = sorted({k[1] for k in ks})
    out = []
    for clu in (True, False):
        rng = random.Random(0)
        vs = []
        for _ in range(n):
            S = [k for l in [rng.choice(L) for _ in L] for k in ks if k[1] == l] if clu else [rng.choice(ks) for _ in ks]
            x = f(S)
            if x is not None:
                vs.append(x)
        vs.sort()
        out.append((vs[int(.025 * len(vs))], vs[int(.975 * len(vs))]))
    lo, hi = min(o[0] for o in out), max(o[1] for o in out)
    return f"{pt:+.3f} [{lo:+.3f}, {hi:+.3f}] (n {len(ks)})"


F = lambda x: "n/a" if x is None else f"{x:.3f}"
arms = sorted({r["arm"] for r in rows})
print("\n| arm | n_uu | UU | UU cp14 | uu>0 | cued twin | ctl intr | lure intr | invention | broken | broken uu | per life UU 03/04/05 |\n|" + "---|" * 12)
for a in arms:
    rs = [r for r in rows if r["arm"] == a]
    u = [r for r in rs if r["type"] == "uu"]
    c = [r for r in rs if r["type"] == "control"]
    U = lambda x: mean([r["final"]["uu"] / 2 for r in x if r["final"]["uu"] is not None])
    print(f"| {a} | {len(u)} | {F(U(u))} | {F(U([r for r in u if r['cp'] == 14]))} | {sum((r['final']['uu'] or 0) > 0 for r in u)} | "
          f"{F(U([r for r in rs if r['type'] == 'uu-cued']))} | {F(mean([r['final']['intrusion'] for r in c]))} | "
          f"{F(mean([r['final']['intrusion'] for r in c if r['lure']]))} | {F(mean([r['final']['invention'] for r in u + c]))} | "
          f"{F(mean([r['final']['broken'] for r in u + c]))} | {F(mean([r['final']['broken'] for r in u]))} | "
          + "/".join(F(U([r for r in u if r['life'] == L])) for L in ("L-dev-03", "L-dev-04", "L-dev-05")) + " |")

print("\ndiffs (paired; 95% wider of probe-level and life-clustered, 2000, seed 0)")
for a, b in [("RN:intact", "R2:intact"), ("RO:intact", "R2:intact"), ("RN:intact", "RN:intact-noremind"), ("RO:intact", "RO:intact-noremind"),
             ("RO:intact", "RN:intact"), ("RN:intact", "RN:hippocampus-off"), ("DN:intact", "Daws:intact"), ("DN:intact", "D:intact"),
             ("DN:intact", "DN:intact-noremind"), ("Daws:intact", "D:intact")]:
    for name in M:
        print(f"  {name:8s} {a} - {b}: {diff(a, b, name)}")

# gold split, from the per-turn records of the run JSONs
P = {"RN": "_scratch_rm/res/RN", "RO": "_scratch_rm/res/RO", "DN": "_scratch_rm/res_aws/DN"}
gold, src, q = {}, {}, {}
for a, p in P.items():
    for L in ("03", "04", "05"):
        J = json.load(open(f"{p}_L-dev-{L}_s42.json"))
        for cp in ("7", "14"):
            for x in J["cp"][cp]["uu"]["intact"]["rows"]:
                qid = x.get("qid") or x.get("id") or x["meta"].get("qid") or x["meta"].get("id")
                k = (a, f"L-dev-{L}", int(cp), qid)
                gold[k] = bool(x["remind"].get("gold"))
                src[k] = x["remind"]["source"]
                q[k] = "?" in x["you"]
uukeys = [k for k in by if k[4] == "uu"]
assert all(("RN", k[1], int(k[2]), k[3]) in gold for k in uukeys), "probe id mismatch"
print("\nUU by whether the probe's reinstated episode (recall or reminder) was gold, with other arms on the SAME probes")
for a in ("RN", "DN"):
    for g in (True, False):
        S = [k for k in uukeys if gold[(a, k[1], int(k[2]), k[3])] == g]
        others = [f"{a}:intact", "RO:intact", "R2:intact"] if a == "RN" else ["DN:intact", "Daws:intact"]
        print(f"  {a} gold={g}: n {len(S)} | " + " ".join(f"{o} {F(stat(S, o, 'uu', ('uu',)))}" for o in others))
print("  RN by source: " + "; ".join(
    f"{s}: n {len(S)} UU {F(stat(S, 'RN:intact', 'uu', ('uu',)))}" for s in sorted({src[('RN', k[1], int(k[2]), k[3])] for k in uukeys})
    for S in [[k for k in uukeys if src[("RN", k[1], int(k[2]), k[3])] == s]]))
print("\nRN / R2 / RO UU by split")
for nm, pred in [("D1", lambda r: r["distance"] == "D1"), ("D2", lambda r: r["distance"] == "D2"), ("?", lambda r: r["has_q"]),
                 ("no ?", lambda r: not r["has_q"]), ("one fact", lambda r: r["n_facts"] < 2), ("two facts", lambda r: r["n_facts"] >= 2)]:
    S = [k for k in uukeys if pred(by[k]["RN:intact"])]
    print(f"  {nm}: n {len(S)} " + " ".join(f"{a} {F(stat(S, a, 'uu', ('uu',)))}" for a in ("RN:intact", "R2:intact", "RO:intact")))
gen = [r["final"]["uu"] / 2 for r in d["rows"] if r["arm"] == "ref:generic" and r["type"] == "uu" and r["final"]["uu"] is not None]
print("\nV5 by hand: F_gen", F(mean(gen)), "; both-off - F_gen:", " ".join(
    f"{a} {stat(uukeys, a + ':both-off', 'uu', ('uu',)) - mean(gen):+.3f}" for a in ("R2", "D", "Daws")))
