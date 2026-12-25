"""UC verdict table: judged verdicts + key -> per-arm rates and the PLAN.md section 4 verdict. Evaluation only.
python -m _scratch_uc.uc_table --key K --j1 f --j2 f [--j3 f] [--results r1.json ...] [--json out]"""
import argparse, json, random, sys
from collections import defaultdict
from brain.eval import uu_score as S

def boot(rows, a, b, metric, n=2000, seed=0):
    by = defaultdict(dict)
    for r in rows:
        if r["arm"] in (a, b): by[(r["life"], r["cp"], r["qid"])][r["arm"]] = r
    ks = [k for k, v in by.items() if a in v and b in v]
    if not ks: return None, None, None
    f = lambda kk: (lambda x, y: None if x is None or y is None else x - y)(metric([by[k][a] for k in kk]), metric([by[k][b] for k in kk]))
    rng = random.Random(seed); vs = sorted(v for v in (f([rng.choice(ks) for _ in ks]) for _ in range(n)) if v is not None)
    return f(ks), (vs[int(.025 * len(vs))] if vs else None), (vs[min(len(vs) - 1, int(.975 * len(vs)))] if vs else None)

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--j1", required=True)
    ap.add_argument("--j2", required=True); ap.add_argument("--j3"); ap.add_argument("--results", nargs="*", default=[]); ap.add_argument("--json")
    a = ap.parse_args(argv)
    key = json.load(open(a.key))
    rows, need, miss, bad = S.collect(key, S.read_verdicts(a.j1), S.read_verdicts(a.j2), S.read_verdicts(a.j3) if a.j3 else None)
    rows = [r for r in rows if not r["calib"] and not r["dropped"]]
    arms = sorted({r["arm"] for r in rows}); R = {x: S.rates([r for r in rows if r["arm"] == x]) for x in arms}
    print(f"{'arm':14s} {'n_uu':>4s} {'UU':>6s} {'ctl-intr':>8s} {'lure-int':>8s} {'broken':>6s}")
    for x in arms: print(f"{x:14s} {R[x]['n_uu']:4d} {S.f3(R[x]['UU'])} {S.f3(R[x]['ctrl_intrusion']):>8s} {S.f3(R[x]['lure_intrusion']):>8s} {S.f3(R[x]['broken'])}")
    UU = lambda x: (R.get(x) or {}).get("UU")
    uu_m = lambda rs: S.mean([r["final"]["uu"] / 2 for r in rs if r["type"] == "uu" and r["final"]["uu"] is not None])
    out = {"rates": R, "missing": miss, "bad_schema": bad, "provisional_items": len(need)}
    def capable(c1, c0):
        u1, u0 = UU(c1), UU(c0)
        if u1 is None or u0 is None: return None, {}
        pt, lo, hi = boot(rows, c1, c0, uu_m)
        cells = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if r["type"] == "uu" and r["arm"] in (c1, c0): cells[(r["life"], r["cp"])][r["arm"]].append(r["final"]["uu"] / 2)
        wins = sum(1 for v in cells.values() if S.mean(v[c1]) is not None and S.mean(v[c0]) is not None and S.mean(v[c1]) > S.mean(v[c0]))
        ok = u1 >= .40 and u1 - u0 >= .25 and lo is not None and lo > .10 and wins >= 4
        return ok, {"U": u1, "Uctrl": u0, "diff": pt, "ci": [lo, hi], "cells_won": f"{wins}/{len(cells)}"}
    for tag in ("", "@2.9b"):
        ok, d = capable("C1" + tag, "C1ctrl" + tag); out["capable" + (tag or "@1.5b")] = {"ok": ok, **d}
        print("CORTEX-CAPABLE", tag or "@1.5b", ok, d)
    u1, u2, u2l, u3 = UU("C1"), UU("C2"), UU("C2latest"), UU("C3")
    v = []
    if (R.get("C1") or {}).get("broken", 0) is not None and (R.get("C1") or {}).get("broken", 0) > .5: v.append("INCONCLUSIVE: C1 broken > 0.50")
    elif out["capable@1.5b"]["ok"] is None: v.append("no C1 rows")
    elif not out["capable@1.5b"]["ok"]:
        v.append("(a) CORTEX-LIMITED at 1.5B" if (u1 is not None and (u1 < .2 or out["capable@1.5b"].get("diff", 1) < .1)) else "WEAK (no verdict)")
        v.append("scale: capable at 2.9B" if out["capable@2.9b"]["ok"] else "cortex wall holds at 2.9B" if out["capable@2.9b"]["ok"] is False else "2.9B not run")
    else:
        if u2 is not None and u2 <= u1 - .25: v.append("(b) READ-LIMITED" + ("" if u2l is not None and u2l <= u1 - .25 else " (partly: C2latest not)"))
        if u2 is not None and u2 >= u1 - .10 and u3 is not None and u3 <= .10: v.append("(c) TRIGGER-LIMITED")
        if not v: v.append("partial/mixed (see numbers)")
    out["verdict"] = v
    for ra in a.results:
        ad = json.load(open(ra)).get("addressing")
        if ad: print("addressing", ra, ad)
    print("U1,U2,U2latest,U3 =", u1, u2, u2l, u3, "| verdict:", v)
    if a.json: json.dump(out, open(a.json, "w"), indent=1, default=str)
main()
