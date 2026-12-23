"""A2 scorer for life_weekly EXPLORE rounds (CPU, no model, no GPU). Reads numbers only from result JSONs.

  python _scratch_ll/a2_score.py band  [--split dev|test2]
        prints the ON-stack null band per seed (R and E) with the source file of every cell.
  python _scratch_ll/a2_score.py score LIFE.json [LIFE.json ...] [--split dev]
        scores each flag-on life against its seed's band and against the paired c6 life (same seed, same sleep seed);
        then applies the A2 rule per seed and across seeds 42 and 102.
  python _scratch_ll/a2_score.py parity LIFE.json [LIFE.json ...]
        B0 parity of a flag-OFF replicate against its c6 life: R, E within +-1 and the count of identical intact replies.

Band source (ON stack = the 12-19 default, dev split, 1.5B): c6 (sleep_seed = seed, and 1) plus c8 (sleep_seed 2). Spec:
brain/research/2026-12-17-life-weekly-spec.md "Six-seed null band ... Amendment A2". The spec's own table is the
PRE-flip (OFF) band (kept in the spec; it is not this band).
"""
import glob
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
TR = os.path.join(ROOT, "brain/eval/transcripts")
EXPLORE_SEEDS = (42, 102)


def load(p):
    with open(p) as fh:
        return json.load(fh)


def rec(j):
    h = j["headline"]
    ss = (j.get("brain_kw") or {}).get("sleep_seed")
    return {"seed": j["seed"], "ss": ss, "split": j["split"], "R": h["LW_R"], "E": h["LW_E"], "R_n": h["LW_R_n"],
            "E_max": h["LW_E_max"], "sub": h["sub"]}


def band_sources(split):
    """(seed, sleep_seed) -> path of the ON-stack null life."""
    out = {}
    pat6 = "_lw4_on_ss*_s*.json" if split == "dev" else "_lw4_t2on_ss*_s*.json"
    for p in sorted(glob.glob(os.path.join(TR, "c6", pat6))):
        r = rec(load(p))
        out[(r["seed"], r["ss"])] = p
    if split == "dev":                      # c8 = the default stack, sleep_seed 2 (no test2 ss2 exists)
        for p in sorted(glob.glob(os.path.join(TR, "c8", "_lw6_def_ss2_s*.json"))):
            r = rec(load(p))
            out[(r["seed"], r["ss"])] = p
    return out


def band(split="dev"):
    src = band_sources(split)
    res = {}
    for s in sorted({k[0] for k in src}):
        cells = {ss: rec(load(p)) for (sd, ss), p in src.items() if sd == s}
        R = [c["R"] for c in cells.values()]
        E = [c["E"] for c in cells.values()]
        res[s] = {"R": R, "E": E, "R_min": min(R), "R_max": max(R), "E_min": min(E), "E_max": max(E),
                  "cells": {ss: (c["R"], c["E"], os.path.relpath(src[(s, ss)], ROOT)) for ss, c in cells.items()}}
    return res


def a2_life(r, b):
    """One life against its seed's band: R_up / E_down and whether the other metric is inside the band."""
    r_up, e_dn = r["R"] > b["R_max"], r["E"] < b["E_min"]
    r_in = b["R_min"] <= r["R"] <= b["R_max"]
    e_in = b["E_min"] <= r["E"] <= b["E_max"]
    strict = (r_up and e_in) or (e_dn and r_in)
    # no-harm reading (reported separately, NOT the adopted text): R_up with E not above the band max, or E_down with R
    # not below the band min. It also accepts R_up AND E_down together, which the literal text does not.
    noharm = (r_up and r["E"] <= b["E_max"]) or (e_dn and r["R"] >= b["R_min"])
    return {"R_up": r_up, "E_down": e_dn, "R_in": r_in, "E_in": e_in, "strict": strict, "noharm": noharm}


def cmd_band(a):
    split = a.get("split", "dev")
    B = band(split)
    print(f"ON-stack null band, split {split} (R out of {15}, E out of 30); sleep_seed cells: seed, 1" + (", 2" if split == "dev" else ""))
    for s, b in B.items():
        star = "  <- EXPLORE seed" if s in EXPLORE_SEEDS else ""
        print(f"seed {s}: R {b['R']} band {b['R_min']}-{b['R_max']}; E {b['E']} band {b['E_min']}-{b['E_max']}{star}")
        for ss, (R, E, p) in sorted(b["cells"].items()):
            print(f"    ss{ss}: R {R} E {E}  {p}")
    for s in EXPLORE_SEEDS:
        b = B[s]
        print(f"A2 bar seed {s}: R >= {b['R_max'] + 1} (strictly above {b['R_max']}) with E in {b['E_min']}-{b['E_max']}; "
              f"or E <= {b['E_min'] - 1} (strictly below {b['E_min']}) with R in {b['R_min']}-{b['R_max']}")


def cmd_score(paths, a):
    split = a.get("split", "dev")
    B = band(split)
    src = band_sources(split)
    per_seed = {}
    for p in paths:
        r = rec(load(p))
        if r["split"] != split:
            print(f"WARNING {p}: split {r['split']} != {split}")
        b = B[r["seed"]]
        v = a2_life(r, b)
        pair = src.get((r["seed"], r["ss"]))
        pr = rec(load(pair)) if pair else None
        d = f"dR {r['R'] - pr['R']:+d} dE {r['E'] - pr['E']:+d} (vs {os.path.basename(pair)})" if pr else "no paired c6 life"
        kw = (load(p).get("brain_kw") or {})
        print(f"seed {r['seed']} ss{r['ss']}: R {r['R']} E {r['E']}  band R {b['R_min']}-{b['R_max']} E {b['E_min']}-{b['E_max']}  "
              f"R_up {v['R_up']} E_down {v['E_down']} other_in_band {v['E_in'] if v['R_up'] else v['R_in']}  {d}")
        print(f"      sub {r['sub']}  kw {kw}")
        per_seed.setdefault(r["seed"], []).append(v)
    ok_strict, ok_nh = [], []
    for s in EXPLORE_SEEDS:
        vs = per_seed.get(s, [])
        if not vs:
            print(f"seed {s}: NO LIVES -> cannot decide")
            ok_strict.append(False)
            ok_nh.append(False)
            continue
        ok_strict.append(all(x["strict"] for x in vs))
        ok_nh.append(all(x["noharm"] for x in vs))
        print(f"seed {s}: {len(vs)} life(s); every life clears (strict A2) = {ok_strict[-1]}; (no-harm reading) = {ok_nh[-1]}")
    verdict = "PASS" if all(ok_strict) else ("PASS only under the no-harm reading (say so)" if all(ok_nh) else "KILL")
    print(f"A2 EXPLORE verdict: {verdict}   (a pass promotes to CONFIRM under CONFIRM-4 rules; every claim quotes the band)")
    return verdict


def cmd_parity(paths):
    """B0 (asm-confirm prereg 12-19): R, E within +-1 of the c6 life AND >= 28/30 intact replies identical."""
    for p in paths:
        j = load(p)
        r = rec(j)
        src = band_sources(r["split"]).get((r["seed"], r["ss"]))
        if not src:
            print(f"{p}: no c6 life for seed {r['seed']} ss {r['ss']}")
            continue
        c = load(src)
        ra = {x["qid"]: x["brain"] for x in j["arms"]["intact"]["rows"]}
        rb = {x["qid"]: x["brain"] for x in c["arms"]["intact"]["rows"]}
        same = sum(ra[q] == rb.get(q) for q in ra)
        cr = rec(c)
        ok = abs(r["R"] - cr["R"]) <= 1 and abs(r["E"] - cr["E"]) <= 1 and same >= 28
        print(f"seed {r['seed']} ss{r['ss']}: R {r['R']} vs {cr['R']}, E {r['E']} vs {cr['E']}, identical intact replies "
              f"{same}/{len(ra)} -> {'B0 PASS' if ok else 'B0 FAIL'}  ({os.path.relpath(src, ROOT)})")


def main():
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    cmd, rest = args[0], args[1:]
    opts, paths = {}, []
    i = 0
    while i < len(rest):
        if rest[i] == "--split":
            opts["split"] = rest[i + 1]
            i += 2
        else:
            paths.append(rest[i])
            i += 1
    if cmd == "band":
        cmd_band(opts)
    elif cmd == "score":
        cmd_score(paths, opts)
    elif cmd == "parity":
        cmd_parity(paths)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
