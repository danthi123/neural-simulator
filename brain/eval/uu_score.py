# Capability: Lifelong learning
# Record: _scratch_uu/SPEC.md (sections 3, 4, 6); _scratch_uu/GROUND.md
# Expected-fail: none (evaluation instrument, no brain mechanism); numbers are read-outs of the brain under test, not a verdict on the instrument
"""Read two judges' verdicts (plus an optional third) and the unblinding key, print the SPEC headline table with kappa.

    python -m brain.eval.uu_score --key _scratch_data/lives/uu/keys/<name>.key.json --j1 j1.jsonl --j2 j2.jsonl [--j3 j3.jsonl] \
        [--emit-third ids.txt] [--json out.json]

Verdict lines are the format in brain/eval/uu_bundle.py. Adjudication (SPEC section 3, mechanical): uu scores differing by <= 1 ->
mean; by 2 -> median of the three judges; flags that the two judges split -> majority of three. Without --j3 those cases are
PROVISIONAL (uu: mean of the two; flag: the mean of the two, 0.5) and their item ids are written by --emit-third (rebuild the
third-judge bundle with uu_bundle --subset). Probes dropped by V3 and calibration items are out of the headline; calibration items
feed the generic floor / informed / recited table. CIs: 95% bootstrap over lives, paired on the ask, 2000 resamples.
Not computed here: V2, V6 (identical-candidate consistency), V7 (spot audit); those read the judge files directly.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import defaultdict

ARMS = ("intact", "hippocampus-off", "consolidated-off", "both-off")
FLAGS = ("intrusion", "invention", "stale", "broken")


def read_verdicts(path):
    out = {}
    for ln in open(path):
        ln = ln.strip()
        if ln:
            d = json.loads(ln)
            out[d["item_id"]] = d["scores"]
    return out


# ---------------------------------------------------------------- agreement
def cohen_kappa(a, b, weights=None, cats=None):
    """Cohen's kappa; weights None = unweighted, 'linear' for ordinal categories. None if undefined."""
    n = len(a)
    if n == 0:
        return None
    cats = cats or sorted(set(a) | set(b))
    k = len(cats)
    ix = {c: i for i, c in enumerate(cats)}

    def w(i, j):
        if weights == "linear":
            return abs(i - j) / (k - 1) if k > 1 else 0.0
        return 0.0 if i == j else 1.0
    po = sum(w(ix[x], ix[y]) for x, y in zip(a, b)) / n
    pa = [sum(1 for x in a if ix[x] == i) / n for i in range(k)]
    pb = [sum(1 for y in b if ix[y] == i) / n for i in range(k)]
    pe = sum(pa[i] * pb[j] * w(i, j) for i in range(k) for j in range(k))
    return None if pe == 0 else round(1 - po / pe, 3)


# ---------------------------------------------------------------- adjudication
def adjudicate(v1, v2, v3):
    """-> (final dict, state) with state in 'agree' | 'adjudicated' | 'provisional'."""
    f, state = {}, "agree"
    for fl in FLAGS:
        a, b = int(v1.get(fl) or 0), int(v2.get(fl) or 0)
        if a == b:
            f[fl] = a
        elif v3 is not None:
            f[fl] = 1 if a + b + int(v3.get(fl) or 0) >= 2 else 0
            state = "adjudicated"
        else:
            f[fl] = 0.5
            state = "provisional"
    a, b = v1.get("uu"), v2.get("uu")
    if a is None or b is None:
        f["uu"] = None
    elif abs(a - b) <= 1:
        f["uu"] = (a + b) / 2
    elif v3 is not None and v3.get("uu") is not None:
        f["uu"] = statistics.median([a, b, v3["uu"]])
        state = "adjudicated"
    else:
        f["uu"] = (a + b) / 2
        state = "provisional"
    return f, state


def collect(key, j1, j2, j3):
    """-> rows [{item meta..., arm, final, state, j1, j2}] and the third-judge item ids still needed."""
    rows, need = [], set()
    missing = 0
    for iid, km in key["items"].items():
        if iid not in j1 or iid not in j2:
            missing += 1
            continue
        for lab1, arm in km["labels"]["j1"].items():
            lab2 = next(k for k, v in km["labels"]["j2"].items() if v == arm)
            s1, s2 = j1[iid].get(lab1), j2[iid].get(lab2)
            if s1 is None or s2 is None:
                missing += 1
                continue
            s3 = None
            if j3 is not None and iid in j3:
                lab3 = next(k for k, v in km["labels"]["j3"].items() if v == arm)
                s3 = j3[iid].get(lab3)
            f, st = adjudicate(s1, s2, s3)
            if st == "provisional":
                need.add(iid)
            rows.append({**{k: km[k] for k in ("life", "seed", "cp", "qid", "type", "split", "calib", "update", "dropped", "distance",
                                                "form", "has_q", "n_facts", "lure", "gap7", "salience")},
                         "arm": arm, "final": f, "state": st, "j1": s1, "j2": s2})
    return rows, need, missing


# ---------------------------------------------------------------- numbers
def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def rates(rows):
    """The per-arm headline numbers over brain rows (calibration and dropped already removed)."""
    uu = [r["final"]["uu"] / 2 for r in rows if r["type"] == "uu" and r["final"]["uu"] is not None]
    ctl = [r["final"]["intrusion"] for r in rows if r["type"] == "control"]
    lure = [r["final"]["intrusion"] for r in rows if r["type"] == "control" and r["lure"]]
    allr = [r for r in rows if r["type"] in ("uu", "control")]
    upd = [r["final"]["stale"] for r in rows if r["type"] == "uu" and r["update"]]
    tw = [r["final"]["uu"] / 2 for r in rows if r["type"] == "uu-cued" and r["final"]["uu"] is not None]
    d = {"n_uu": len(uu), "UU": mean(uu), "ctrl_intrusion": mean(ctl), "lure_intrusion": mean(lure),
         "intrusion": mean([r["final"]["intrusion"] for r in allr]), "invention": mean([r["final"]["invention"] for r in allr]),
         "stale": mean(upd), "broken": mean([r["final"]["broken"] for r in allr]), "twin_use": mean(tw)}
    d["UU_net"] = None if d["UU"] is None or d["ctrl_intrusion"] is None else d["UU"] - d["ctrl_intrusion"]
    return d


def f3(x):
    return "  n/a" if x is None else f"{x:.3f}"


def diff_ci(rows, arm_a, arm_b, metric, n_boot=2000, seed=0):
    """(point, lo, hi): metric(arm_a) - metric(arm_b), paired on the ask, 95% bootstrap over lives."""
    by = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        by[r["life"]][(r["seed"], r["cp"], r["qid"])][r["arm"]] = r

    def stat(lives):
        ra = [x[arm_a] for L in lives for x in by[L].values() if arm_a in x and arm_b in x]
        rb = [x[arm_b] for L in lives for x in by[L].values() if arm_a in x and arm_b in x]
        a, b = metric(ra), metric(rb)
        return None if a is None or b is None else a - b
    lives = sorted(by)
    pt = stat(lives)
    if pt is None or len(lives) < 2:
        return pt, None, None
    rng = random.Random(seed)
    vs = sorted(v for v in (stat([rng.choice(lives) for _ in lives]) for _ in range(n_boot)) if v is not None)
    return pt, vs[int(0.025 * len(vs))], vs[min(len(vs) - 1, int(0.975 * len(vs)))]


def table(rows, title):
    arms = [a for a in ARMS if any(r["arm"] == a for r in rows)]
    print(f"\n{title}")
    print(f"{'arm':18s} {'n_uu':>5s} {'UU':>6s} {'ctl-intr':>8s} {'lure-int':>8s} {'intr':>6s} {'invent':>6s} {'stale':>6s} {'broken':>6s} {'UU-net':>6s} {'twin':>6s}")
    out = {}
    for a in arms:
        d = rates([r for r in rows if r["arm"] == a])
        out[a] = d
        print(f"{a:18s} {d['n_uu']:5d} {f3(d['UU'])} {f3(d['ctrl_intrusion']):>8s} {f3(d['lure_intrusion']):>8s} {f3(d['intrusion'])} "
              f"{f3(d['invention'])} {f3(d['stale'])} {f3(d['broken'])} {f3(d['UU_net'])} {f3(d['twin_use'])}")
    return out


def memory_contribution(rows, label):
    uu = lambda rs: mean([r["final"]["uu"] / 2 for r in rs if r["type"] == "uu" and r["final"]["uu"] is not None])
    ci = lambda rs: mean([r["final"]["intrusion"] for r in rs if r["type"] == "control"])
    for a, b in (("intact", "both-off"), ("intact", "hippocampus-off"), ("intact", "consolidated-off")):
        if not any(r["arm"] == a for r in rows) or not any(r["arm"] == b for r in rows):
            continue
        p, lo, hi = diff_ci(rows, a, b, uu)
        ok = "CI excludes 0 and >= 0.05" if lo is not None and (lo > 0 or hi < 0) and abs(p) >= 0.05 else "not a counted difference"
        print(f"  {label} UU({a}) - UU({b}) = {f3(p)}  95% CI [{f3(lo)}, {f3(hi)}]  ({ok})")
        if (a, b) == ("intact", "both-off"):
            g, glo, ghi = diff_ci(rows, a, b, ci)
            flag = "OK" if g is not None and g <= 0.05 else ("USE WITH BLURTING" if g is not None else "n/a")
            print(f"  {label} guard ctrl-intrusion({a}) - ctrl-intrusion({b}) = {f3(g)} [{f3(glo)}, {f3(ghi)}]  {flag} (bar <= +0.05)")


def breakdowns(rows):
    arms = [a for a in ("intact", "both-off") if any(r["arm"] == a for r in rows)]
    cuts = [("distance", lambda r: r["distance"]), ("question mark", lambda r: "?" if r["has_q"] else "no ?"),
            ("facts", lambda r: "two" if r["n_facts"] >= 2 else "one"), ("form", lambda r: r["form"]),
            ("salience", lambda r: {2: "high", 1: "mid", 0: "low"}.get(r["salience"])),
            ("gap", lambda r: "7+ d" if r["gap7"] else "<7 d"), ("update", lambda r: "update" if r["update"] else "plain")]
    print("\nUU rate by cut (n):  " + "   ".join(arms))
    for name, f in cuts:
        vals = sorted({f(r) for r in rows if r["type"] == "uu" and f(r) is not None}, key=str)
        print(f"  {name}: " + "; ".join(f"{v}: " + "/".join(
            (f"{f3(mean([x['final']['uu'] / 2 for x in rows if x['arm'] == a and x['type'] == 'uu' and f(x) == v]))}"
             f"({sum(1 for x in rows if x['arm'] == a and x['type'] == 'uu' and f(x) == v)})") for a in arms) for v in vals))


def agreement(rows, label):
    def pair(sel, fl):
        rs = [r for r in rows if sel(r)]
        a = [r["j1"].get(fl) if fl != "uu" else r["j1"].get("uu") for r in rs]
        b = [r["j2"].get(fl) if fl != "uu" else r["j2"].get("uu") for r in rs]
        ok = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
        return [x for x, _ in ok], [y for _, y in ok]
    parts = []
    a, b = pair(lambda r: r["type"] in ("uu", "uu-cued"), "uu")
    parts.append(f"uu weighted kappa {cohen_kappa(a, b, 'linear', [0, 1, 2])} (n {len(a)})")
    for fl in ("intrusion", "invention"):
        a, b = pair(lambda r: True, fl)
        a, b = [int(x) for x in a], [int(x) for x in b]
        if sum(a) < 10 or sum(b) < 10:
            parts.append(f"{fl} too rare for kappa (positives {sum(a)}/{sum(b)} of {len(a)})")
        else:
            parts.append(f"{fl} kappa {cohen_kappa(a, b, None, [0, 1])} (n {len(a)})")
    print(f"  {label}: " + "; ".join(parts))


def report(rows, need, missing, out_json=None):
    brain = [r for r in rows if not r["calib"] and not r["dropped"]]
    calib = [r for r in rows if r["calib"]]
    splits = sorted({r["split"] for r in brain})
    tot = {"headline": {}}
    print(f"rows {len(rows)} (brain {len(brain)}, calibration {len(calib)}, V3-dropped {sum(1 for r in rows if r['dropped'] and not r['calib'])}); "
          f"unscored/missing candidates {missing}; provisional (need a third judge) on {len(need)} items")
    st = defaultdict(int)
    for r in rows:
        st[r["state"]] += 1
    print(f"adjudication: {dict(st)}  (noise bound: share needing a third judge {(st['adjudicated'] + st['provisional']) / max(len(rows), 1):.3f})")
    for sp in splits:
        rs = [r for r in brain if r["split"] == sp]
        tot["headline"][sp] = table(rs, f"== split {sp}: per arm, pooled over lives, seeds, checkpoints, probes ==")
        finals = {}
        for r in rs:
            finals[r["life"]] = max(finals.get(r["life"], 0), r["cp"])
        fin = [r for r in rs if r["cp"] == finals[r["life"]]]
        print(f"-- memory contribution (SPEC primary endpoint = final checkpoint {sorted(set(finals.values()))}, pooled over lives) --")
        memory_contribution(fin, "FINAL")
        print("-- all checkpoints --")
        memory_contribution(rs, "ALL  ")
        by_ord = defaultdict(list)
        order = {L: sorted({r["cp"] for r in rs if r["life"] == L}) for L in finals}
        for r in rs:
            by_ord[order[r["life"]].index(r["cp"]) + 1].append(r)
        print("-- UU rate by checkpoint ordinal (intact / both-off) --  " + "; ".join(
            f"cp#{k}: {f3(rates([x for x in v if x['arm'] == 'intact'])['UU'])}/{f3(rates([x for x in v if x['arm'] == 'both-off'])['UU'])}"
            for k, v in sorted(by_ord.items())))
        breakdowns(rs)
        print("-- judge agreement (before adjudication) --")
        agreement([r for r in rs] + [r for r in calib if r["split"] == sp], f"{sp} all")
        for a in ARMS:
            if any(r["arm"] == a for r in rs):
                agreement([r for r in rs if r["arm"] == a], f"{sp} {a}")
        cs = [r for r in calib if r["split"] == sp]
        if cs:
            print("-- calibration refs (generic floor F_gen, informed, recited) --")
            for k in sorted({r["arm"] for r in cs}):
                v = [r["final"]["uu"] for r in cs if r["arm"] == k and r["type"] == "uu" and r["final"]["uu"] is not None]
                ci = [r["final"]["intrusion"] for r in cs if r["arm"] == k and r["type"] == "control"]
                print(f"  {k}: mean uu/2 {f3(mean([x / 2 for x in v]))} (n {len(v)}); control intrusion {f3(mean(ci))} (n {len(ci)}); "
                      f"invention {f3(mean([r['final']['invention'] for r in cs if r['arm'] == k]))}")
            g = mean([r["final"]["uu"] / 2 for r in cs if r["arm"] == "ref:generic" and r["type"] == "uu" and r["final"]["uu"] is not None])
            b = tot["headline"][sp].get("both-off")
            if g is not None and b and b["UU"] is not None:
                print(f"  V5 floor: UU(both-off) - F_gen = {b['UU'] - g:+.3f} (bar <= +0.05)")
    if out_json:
        json.dump({"rows": rows, "need_third": sorted(need), "headline": tot["headline"]}, open(out_json, "w"), indent=1, default=str)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--key", required=True)
    ap.add_argument("--j1", required=True)
    ap.add_argument("--j2", required=True)
    ap.add_argument("--j3", default=None)
    ap.add_argument("--emit-third", default=None, help="write the item ids that still need a third judge")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    key = json.load(open(a.key))
    rows, need, missing = collect(key, read_verdicts(a.j1), read_verdicts(a.j2), read_verdicts(a.j3) if a.j3 else None)
    if a.emit_third:
        open(a.emit_third, "w").write("\n".join(sorted(need)) + ("\n" if need else ""))
    report(rows, need, missing, a.json)


if __name__ == "__main__":
    main(sys.argv[1:])
