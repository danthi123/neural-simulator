# Capability: Episodic recall
# Record: brain/experiments/sb_explore.py (EXPLORE, dev homes s200-205; no bar, no verdict)
"""Offline read of the SB* explore files: which licence over S_all candidates addresses the asked FACT.

Per row class the read reports, for several licence rules, (a) licence rate, (b) right-addressed licence (licensed AND
the chosen candidate is the asked fact, by life_bank answer keys), (c) on P' rows: licence when the fact is absent from
the candidates (own and null store). S0 comparison from the RMR reads of the same homes (rmr_reads/sNNN.json).
Rules: rho3 over S_all top-8 >= 0.285 (B*-family on S_all candidates); top-1 rule: S_all top-1 sim >= s AND its own
rho >= r (chosen = S_all top-1); maxrho rule: max rho over S_all top-8 >= r (chosen = argmax rho).
EXPLORATORY: thresholds below are swept on these dev homes and say nothing held-out.
"""
from __future__ import annotations

import collections
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def item_keys():
    import brain.eval.life_bank as lb
    items = {}
    for name in dir(lb):
        v = getattr(lb, name)
        if isinstance(v, list):
            for it in v:
                if hasattr(it, "keys") and hasattr(it, "id"):
                    items[it.id] = list(it.keys)
    items.update({"dan": ["dan"], "nova": ["nova"], "pixel": ["pixel"], "admin": ["administrator"],
                  "marguerite": ["marguerite"], "volvo": ["volvo"]})
    return items


def right(kws, t):
    t = (t or "").lower()
    return bool(kws) and any(k.lower() in t for k in kws)


def rho3(rs):
    rs = sorted([r for r in rs if r == r and r > -1e30], reverse=True)[:3]
    return sum(rs) / len(rs) if rs else 0.0


def rules():
    R = {"rho3>=0.285": ("rho3", 0.285)}
    for r in (0.3, 0.5, 0.873):
        R[f"maxrho>={r}"] = ("maxrho", r)
    for s in (0.10, 0.165, 0.22, 0.30):
        for r in (0.0, 0.3, 0.5):
            R[f"top1 sim>={s} rho>={r}"] = ("top1", s, r)
    return R


def decide(rule, cands):
    """-> (licensed, chosen index into cands or None)."""
    if not cands:
        return False, None
    if rule[0] == "rho3":
        lic = rho3([c[2] for c in cands]) >= rule[1]
        return lic, max(range(len(cands)), key=lambda i: cands[i][2]) if lic else None
    if rule[0] == "maxrho":
        i = max(range(len(cands)), key=lambda i: cands[i][2])
        return cands[i][2] >= rule[1], i
    s, r = rule[1], rule[2]
    return (cands[0][1] >= s and cands[0][2] >= r), 0


def main():
    items = item_keys()
    files = sorted(glob.glob(os.path.join(ROOT, "brain/experiments/results/sb_explore/s2*.json")))
    data = [json.load(open(f)) for f in files]
    print(f"homes {[d['seed'] for d in data]} ok {[d['ok'] for d in data]}")
    # S0 comparison: is the fact in the top-8, right at top-1 by rho
    cov = collections.Counter()
    for d in data:
        rr = json.load(open(os.path.join(ROOT, f"brain/experiments/results/rmr_reads/s{d['seed']}.json")))
        eps = json.load(open(os.path.join(d["home"], "episodes.json")))
        eps = eps if isinstance(eps, list) else eps["episodes"]
        s0 = {r["text"]: r for r in rr["rows"]}
        for r in d["rows"]:
            if r["cls"] != "P'" and not (r["cls"] == "B" and r["kind"] in ("H", "rotating")):
                continue
            kws = items.get(r["item"]) if r.get("item") else None
            if not kws:
                continue
            tag = "P'" if r["cls"] == "P'" else "Btold"
            cov[tag + " n"] += 1
            cov[tag + " S_all top8 has"] += any(right(kws, t) for t in r["texts"])
            cov[tag + " S_all top1 right"] += right(kws, r["texts"][0]) if r["texts"] else 0
            x = s0.get(r["text"])
            if x:
                cov[tag + " S0 top8 has"] += any(right(kws, eps[j]["text"]) for j, _ in x["cands"])
    print("coverage", dict(cov))
    out = {"coverage": dict(cov), "rules": {}}
    for name, rule in rules().items():
        c = collections.Counter()
        for d in data:
            for r in d["rows"]:
                cls, kind = r["cls"], r.get("kind", "")
                kws = items.get(r["item"]) if r.get("item") else None
                lic, i = decide(rule, r["sall"])
                if cls == "B":
                    grp = {"H": "Btold", "rotating": "Btold", "greet": "Bopen"}.get(
                        kind, "Bopen" if kind.startswith("open") else "B" + kind)
                else:
                    grp = cls
                c[grp + " n"] += 1
                c[grp + " lic"] += lic
                if lic and kws and i is not None:
                    c[grp + " lic_right"] += right(kws, r["texts"][i])
                if cls == "P'" and kws:
                    has = any(right(kws, t) for t in r["texts"])
                    if not has:
                        c["P' absent n"] += 1
                        c["P' absent lic"] += lic
                    if "null" in r:
                        nl, ni = decide(rule, r["null"]["sall"])
                        nhas = any(right(kws, t) for t in r["null"]["texts"])
                        c["null n"] += 1
                        c["null lic"] += nl
                        if not nhas:
                            c["null absent n"] += 1
                            c["null absent lic"] += nl
        out["rules"][name] = dict(c)
    keys = ["P' lic_right", "P' lic", "P' n", "P' absent lic", "P' absent n", "null lic", "null absent lic",
            "null absent n", "Btold lic_right", "Btold n", "Bopen lic", "Bopen n", "Bnever lic", "Bnever n",
            "Bneardup lic", "Bneardup n", "Tp lic", "Ta lic", "Tp n", "U lic", "U n"]
    print("| rule | " + " | ".join(keys) + " |")
    for name, c in out["rules"].items():
        print(f"| {name} | " + " | ".join(str(c.get(k, 0)) for k in keys) + " |")
    json.dump(out, open(os.path.join(ROOT, "brain/experiments/results/sb_explore/READ.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
