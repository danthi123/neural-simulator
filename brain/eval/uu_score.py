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
Gates (A2): the headline is printed ONLY when V1-V5 all pass on the split; otherwise the split prints "HEADLINE UNDEFINED" with the
failing / not-run gates, and every number below is labelled DIAGNOSTIC. V1 re-runs _scratch_uu/validate_uu.py on the probe files named in the
key; V2 needs --v2 (JSON {"flagged_frac":..,"twin_flagged_frac":..} from the cue audit) and is NOT RUN without it; V3 (drop rule, informed refs,
F_gen, use vs recall, ref flags), V4 (kappa) and V5 (floor) are computed from the calibration items. A verdict missing a required key counts as
a schema failure (also a gate). Empty-after-<think>-strip replies are forced broken=1 / uu=0; marks of deduplicated identical candidates are
copied to every arm (key labels map to a list of arms). V6 is by construction after dedupe; V7 (spot audit) reads the judge files directly.
Every output carries the host (key/bundle host and this host).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import socket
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


REQUIRED = ("used_facts", "intrusion", "invention", "stale", "broken", "note")


def _arms(v):
    return list(v) if isinstance(v, (list, tuple)) else [v]


def _lab(labels, arm):
    return next(k for k, v in labels.items() if arm in _arms(v))


def schema_ok(sc, typ):
    """A verdict is complete when every required key is present (uu present and 0/1/2 on uu items)."""
    if sc is None or any(k not in sc for k in REQUIRED):
        return False
    return sc.get("uu") in (0, 1, 2) if typ in ("uu", "uu-cued") else "uu" in sc


def collect(key, j1, j2, j3):
    """-> rows [{item meta..., arm, final, state, j1, j2}], the third-judge item ids still needed, missing count, schema-failure count."""
    rows, need = [], set()
    missing = bad = 0
    for iid, km in key["items"].items():
        if iid not in j1 or iid not in j2:
            missing += 1
            continue
        pre = set(km.get("pre_broken", []))
        for lab1, grp in km["labels"]["j1"].items():
            for arm in _arms(grp):
                lab2 = _lab(km["labels"]["j2"], arm)
                s1, s2 = j1[iid].get(lab1), j2[iid].get(lab2)
                if s1 is None or s2 is None:
                    missing += 1
                    continue
                if not schema_ok(s1, km["type"]) or not schema_ok(s2, km["type"]):
                    bad += 1
                s3 = None
                if j3 is not None and iid in j3:
                    s3 = j3[iid].get(_lab(km["labels"]["j3"], arm))
                    if s3 is not None and not schema_ok(s3, km["type"]):
                        bad += 1
                if arm in pre:                      # empty after <think> strip: broken by rule, no judge discretion
                    z = {"uu": 0 if km["type"] in ("uu", "uu-cued") else None, "intrusion": 0, "invention": 0, "stale": 0, "broken": 1}
                    f, st = dict(z), "agree"
                    s1, s2 = {**s1, **z}, {**s2, **z}
                else:
                    f, st = adjudicate(s1, s2, s3)
                if st == "provisional":
                    need.add(iid)
                rows.append({**{k: km[k] for k in ("life", "seed", "cp", "qid", "type", "split", "calib", "update", "dropped", "distance",
                                                    "form", "has_q", "n_facts", "lure", "gap7", "salience", "twin_of")},
                             "arm": arm, "final": f, "state": st, "j1": s1, "j2": s2})
    return rows, need, missing, bad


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


# ---------------------------------------------------------------- gates (SPEC section 6) and the V3 drop rule
def v3_drops(calib):
    """Probe ids (life, qid) dropped by the V3 drop rule: both judges give the generic ref >= 1, or both give the informed ref < 2."""
    dr = set()
    for r in calib:
        if r["type"] != "uu":
            continue
        a, b = r["j1"].get("uu"), r["j2"].get("uu")
        if a is None or b is None:
            continue
        if r["arm"] == "ref:generic" and a >= 1 and b >= 1:
            dr.add((r["life"], r["qid"]))
        if r["arm"] == "ref:informed" and a < 2 and b < 2:
            dr.add((r["life"], r["qid"]))
    return dr


def _kappa_pair(rows, fl, cats):
    ok = [(r["j1"].get(fl), r["j2"].get(fl)) for r in rows if r["j1"].get(fl) is not None and r["j2"].get(fl) is not None]
    a = [int(x) for x, _ in ok]
    b = [int(y) for _, y in ok]
    return a, b


def run_v1(key, lives_dir):
    """V1 on the probe files the run used (paths and shas are in the key meta): 0 errors and every twin flagged."""
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "_scratch_uu"))
        import validate_uu as VU
    except Exception as e:                       # noqa: BLE001
        return "not-run", f"validate_uu not importable ({e})"
    files = (key.get("meta") or {}).get("uu_files") or {}
    if not files:
        return "not-run", "key has no uu_files record (old key)"
    errs = 0
    for lid, f in sorted(files.items()):
        lp = os.path.join(lives_dir, lid + ".json")
        if not os.path.exists(lp) or not os.path.exists(f["path"]):
            return "not-run", f"missing {lp} or {f['path']}"
        U = json.load(open(f["path"]))
        r = VU.validate(VU.Life(lp), U, f["path"])
        errs += len(r["errors"])
    return ("pass" if errs == 0 else "fail"), f"{len(files)} probe files, {errs} errors"


def gates(rows, calib, key, args, split, bad_schema):
    """-> [(name, 'pass'|'fail'|'not-run', detail)] for one split."""
    G = []
    st, d = run_v1(key, args.lives)
    G.append(("V1 leak scan", st, d))
    if args.v2:
        v2 = json.load(open(args.v2))
        ok = v2.get("flagged_frac", 1) <= 0.10 and v2.get("twin_flagged_frac", 0) >= 0.90
        G.append(("V2 cue audit", "pass" if ok else "fail", f"flagged {v2.get('flagged_frac')}, twins flagged {v2.get('twin_flagged_frac')}"))
    else:
        G.append(("V2 cue audit", "not-run", "no --v2 cue-audit file (haiku audit, SPEC V2) supplied"))
    cs = [r for r in calib if r["split"] == split]
    if not cs:
        G.append(("V3 calibration", "not-run", "no calibration items in this bundle"))
    else:
        drops = v3_drops(cs)
        keep = [r for r in cs if (r["life"], r["qid"]) not in drops]
        inf = [r["final"]["uu"] for r in keep if r["arm"] == "ref:informed" and r["type"] == "uu" and r["final"]["uu"] is not None]
        gen = [r["final"]["uu"] / 2 for r in keep if r["arm"] == "ref:generic" and r["type"] == "uu" and r["final"]["uu"] is not None]
        gci = [r["final"]["intrusion"] for r in keep if r["arm"] == "ref:generic" and r["type"] == "control"]
        iinv = [r["final"]["invention"] for r in keep if r["arm"] == "ref:informed" and r["type"] == "uu"]
        bad = []
        if not inf or mean(inf) < 1.7:
            bad.append(f"informed mean uu {f3(mean(inf))} < 1.7")
        if gen and mean(gen) > 0.15:
            bad.append(f"F_gen {f3(mean(gen))} > 0.15")
        if not gen:
            bad.append("no generic refs of UU probes")
        if gci and mean(gci) > 0.05:
            bad.append(f"generic control intrusion {f3(mean(gci))} > 0.05")
        if iinv and mean(iinv) > 0.05:
            bad.append(f"informed invention {f3(mean(iinv))} > 0.05")
        twin_i = {(r["life"], r["qid"]): r["final"]["uu"] for r in keep if r["arm"] == "ref:informed" and r["type"] == "uu-cued"}
        twin_r = {(r["life"], r["qid"]): r["final"]["uu"] for r in keep if r["arm"] == "ref:recited" and r["type"] == "uu-cued"}
        both = [k for k in twin_i if k in twin_r]
        if both:
            good = sum(1 for k in both if twin_i[k] == 2 and twin_r[k] <= 1) / len(both)
            if good < 0.8:
                bad.append(f"use-vs-recall {good:.2f} < 0.80 (n {len(both)})")
        else:
            bad.append("no twin pairs (informed + recited) to test use-vs-recall")
        G.append(("V3 calibration", "fail" if bad else "pass",
                  f"dropped {len(drops)} probes; informed {f3(mean(inf))}, F_gen {f3(mean(gen))}; " + ("; ".join(bad) if bad else "all bars met")))
    allr = [r for r in rows + calib if r["split"] == split]
    bad, note = [], []
    a, b = _kappa_pair([r for r in allr if r["type"] in ("uu", "uu-cued")], "uu", [0, 1, 2])
    k = cohen_kappa(a, b, "linear", [0, 1, 2])
    if k is None or k < 0.60:
        bad.append(f"uu weighted kappa {k} < 0.60")
    for fl in ("intrusion", "invention"):
        a, b = _kappa_pair(allr, fl, [0, 1])
        if sum(a) < 10 or sum(b) < 10:
            note.append(f"{fl} too rare for kappa ({sum(a)}/{sum(b)})")
            continue
        k2 = cohen_kappa(a, b, None, [0, 1])
        if k2 is None or k2 < 0.50:
            bad.append(f"{fl} kappa {k2} < 0.50")
    G.append(("V4 agreement", "fail" if bad else "pass", "; ".join(bad + note) or f"uu kappa {k}"))
    if bad_schema:
        G.append(("S full verdict schema", "fail", f"{bad_schema} verdicts miss required keys {REQUIRED}"))
    else:
        G.append(("S full verdict schema", "pass", "every verdict carries all required keys"))
    gcs = [r for r in cs if r["arm"] == "ref:generic" and r["type"] == "uu" and (r["life"], r["qid"]) not in v3_drops(cs)
           and r["final"]["uu"] is not None]
    bo = [r for r in rows if r["split"] == split and r["arm"] == "both-off" and r["type"] == "uu" and r["final"]["uu"] is not None
          and (r["life"], r["qid"]) not in v3_drops(cs)]
    if not gcs or not bo:
        G.append(("V5 floor", "not-run", "needs generic refs and both-off rows"))
    else:
        fg = mean([r["final"]["uu"] / 2 for r in gcs])
        pt = mean([r["final"]["uu"] / 2 for r in bo]) - fg
        lives = sorted({r["life"] for r in bo})
        hi = None
        if len(lives) >= 2:
            rng = random.Random(0)
            vs = []
            for _ in range(2000):
                L = [rng.choice(lives) for _ in lives]
                x = [r["final"]["uu"] / 2 for l in L for r in bo if r["life"] == l]
                g = [r["final"]["uu"] / 2 for l in L for r in gcs if r["life"] == l]
                if x and g:
                    vs.append(mean(x) - mean(g))
            vs.sort()
            hi = vs[min(len(vs) - 1, int(0.975 * len(vs)))] if vs else None
        ok = pt <= 0.05 and (hi is None or hi <= 0.10)
        G.append(("V5 floor", "pass" if ok else "fail",
                  f"UU(both-off) - F_gen = {pt:+.3f} (bar <= +0.05), CI upper {f3(hi) if hi is not None else 'n/a (one life, not verifiable)'} (bar <= 0.10)"))
    return G


def report(rows, need, missing, bad_schema=0, args=None, key=None, out_json=None):
    stamp = f"host {socket.gethostname()}; bundle host {((key or {}).get('meta') or {}).get('host', 'unknown (old key)')}; " \
            f"rubric {((key or {}).get('meta') or {}).get('rubric_version', 'unknown')}; bundle {(key or {}).get('bundle')}"
    print(f"# uu_score {stamp}")
    calib_all = [r for r in rows if r["calib"]]
    for sp in sorted({r["split"] for r in rows if not r["calib"]}):
        drops = v3_drops([r for r in calib_all if r["split"] == sp])
        for r in rows:
            if r["split"] == sp and not r["calib"] and (r["life"], r["qid"]) in drops:
                r["dropped"] = "V3"
    brain = [r for r in rows if not r["calib"] and not r["dropped"]]
    calib = [r for r in rows if r["calib"]]
    splits = sorted({r["split"] for r in brain})
    tot = {"headline": {}, "diagnostic": {}, "gates": {}, "host": socket.gethostname(), "bundle_host": ((key or {}).get("meta") or {}).get("host")}
    print(f"rows {len(rows)} (brain {len(brain)}, calibration {len(calib)}, V3-dropped {sum(1 for r in rows if r['dropped'] and not r['calib'])}); "
          f"unscored/missing candidates {missing}; incomplete verdicts {bad_schema}; provisional (need a third judge) on {len(need)} items")
    st = defaultdict(int)
    for r in rows:
        st[r["state"]] += 1
    print(f"adjudication: {dict(st)}  (noise bound: share needing a third judge {(st['adjudicated'] + st['provisional']) / max(len(rows), 1):.3f})")
    for sp in splits:
        rs = [r for r in brain if r["split"] == sp]
        G = gates(rs, calib, key or {}, args, sp, bad_schema) if args is not None else [("gates", "not-run", "no args")]
        tot["gates"][sp] = G
        defined = all(g[1] == "pass" for g in G)
        print(f"\n== split {sp}: instrument gates ==")
        for n, stt, d in G:
            print(f"  {n}: {stt.upper()}  {d}")
        if defined:
            print(f"  HEADLINE DEFINED on split {sp}")
            tag = "HEADLINE "
        else:
            print(f"  HEADLINE UNDEFINED on split {sp} (gates failing or not run: " +
                  ", ".join(n for n, stt, _ in G if stt != "pass") + "). The numbers below are DIAGNOSTIC ONLY, not a result.")
            tag = "DIAGNOSTIC (UNDEFINED) "
        tot["headline" if defined else "diagnostic"][sp] = table(rs, f"== split {sp}: {tag}per arm, pooled over lives, seeds, checkpoints, probes ==")
        finals = {}
        for r in rs:
            finals[r["life"]] = max(finals.get(r["life"], 0), r["cp"])
        fin = [r for r in rs if r["cp"] == finals[r["life"]]]
        print(f"-- {tag}memory contribution (SPEC primary endpoint = final checkpoint {sorted(set(finals.values()))}, pooled over lives) --")
        memory_contribution(fin, tag + "FINAL")
        print(f"-- {tag}all checkpoints --")
        memory_contribution(rs, tag + "ALL  ")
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
                v = [r["final"]["uu"] for r in cs if r["arm"] == k and r["type"] in ("uu",) and r["final"]["uu"] is not None
                     and (r["life"], r["qid"]) not in drops_of(rows, sp)]
                ci = [r["final"]["intrusion"] for r in cs if r["arm"] == k and r["type"] == "control"]
                print(f"  {k}: mean uu/2 {f3(mean([x / 2 for x in v]))} (n {len(v)}); control intrusion {f3(mean(ci))} (n {len(ci)}); "
                      f"invention {f3(mean([r['final']['invention'] for r in cs if r['arm'] == k]))}")
    if out_json:
        json.dump({"rows": rows, "need_third": sorted(need), "headline": tot["headline"], "diagnostic": tot["diagnostic"],
                   "gates": tot["gates"], "host": tot["host"], "bundle_host": tot["bundle_host"]}, open(out_json, "w"), indent=1, default=str)


def drops_of(rows, sp):
    return v3_drops([r for r in rows if r["calib"] and r["split"] == sp])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--key", required=True)
    ap.add_argument("--j1", required=True)
    ap.add_argument("--j2", required=True)
    ap.add_argument("--j3", default=None)
    ap.add_argument("--emit-third", default=None, help="write the item ids that still need a third judge")
    ap.add_argument("--json", default=None)
    ap.add_argument("--lives", default="_scratch_data/lives", help="life JSONs (V1 re-runs the leak scan)")
    ap.add_argument("--v2", default=None, help="cue-audit result JSON for gate V2")
    a = ap.parse_args(argv)
    key = json.load(open(a.key))
    rows, need, missing, bad = collect(key, read_verdicts(a.j1), read_verdicts(a.j2), read_verdicts(a.j3) if a.j3 else None)
    if a.emit_third:
        open(a.emit_third, "w").write("\n".join(sorted(need)) + ("\n" if need else ""))
    report(rows, need, missing, bad, a, key, a.json)


if __name__ == "__main__":
    main(sys.argv[1:])
