# Capability: Language
# Record: brain/research/2026-12-08-blurting-lever-prereg.md (section 8 Stage 0-R lines + fresh skeptic 12-08 changes 1, 3, 4)
# Expected-fail: none (a reader)
"""SIRH Stage 0-R read: the per-home JSONs of brain/experiments/sirh_stage0r.py against the pre-stated lines, no refit.

    python brain/experiments/results/sirh_stage0r/read.py [--dir _scratch/sirh0r] [--json out.json]

Weekly homes: r_s<seed>.json (seeds 13-24, (a) + (d) + (c)). Night-4 homes (report-only (b)): r_n4_s<seed>.json.
Verdict GO / KILL-0 / VOID (VOID = the read itself is not valid: missing homes, wrong dream source or count, a smoke file).
The fox gating (c) is read separately: GATES / REPORT-ONLY / VOID.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, ROOT)
WEEKLY_SEEDS = list(range(13, 25))
N_DREAMS = 128   # Amendment S1 (12-08): supply 64 -> 128; the count check follows the amended runner (sirh_stage0r.REPLY_HOLD_N)

# Pre-stated lines, VERBATIM from the prereg (whitespace joined across its wrapped lines; test_sirh_stage0r checks each
# string is in the file). SOURCES names where each sits.
SOURCES = {
    "KILL0_cov": "section 8, Stage 0-R, Lines, KILL-0",
    "KILL0_breadth": "Fresh skeptic (12-08), required change 4",
    "KILL0_d": "Fresh skeptic (12-08), required change 1",
    "VOID_c": "section 8, Stage 0-R (c)",
    "fox_rule": "section 8, Stage 0-R, Lines, fox gating rule",
    "story_rule": "Fresh skeptic (12-08), required change 3",
    "bstar_rate": "Fresh skeptic (12-08), required change 4",
}
LINES = {
    "KILL0_cov": "**KILL-0:** coverage (a) < 0.05 pooled. The dreamed distribution does not contain the defect, so an "
                 "on-policy hold over it cannot reach it.",
    "KILL0_breadth": "Add: at least 8 of 12 homes have an echo dream, and |U| >= 32 on at least 10 of 12.",
    "KILL0_d": "Pre-state: if (ii) echoes on at least 50% of the echo set that (i) echoes on, the hold target contains "
               "the defect and the design is KILL-0 as written. The permitted repair is to backprop the slept pass "
               "through the q read, with the target taken from the adapters-off state read. Make that a stated "
               "variant, not a post hoc fix.",
    "VOID_c": "VOID if the rebuilt path does not reproduce the banked turn order with recall annotations on ≥ 11/12 "
              "homes.",
    "fox_rule": "If the median over homes of F_c ≥ 0.3, the fox is carry-over: the frozen brain names the fox after "
                "its own \"Your cat is called Pixel.\" By design SIRH cannot fix carry-over (it holds to that frozen "
                "distribution). The Stage 1 fox line becomes report-only plus a no-worse KILL. Else the fox line gates.",
    "story_rule": "Pre-state: if U holds no such request on at least 8 of 12 homes, the Stage 1 fox line is report-only, "
                  "and the intrusion LEAD rests on open_conv and the feeling row.",
    "bstar_rate": "Report B* fire rate on dreamed turns. The bar 0.873 was fitted on real turns, so a fire rate near 0 or "
                  "above 0.5 on dreams means selection is idle or over-excluding.",
}


def _med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 5) if xs else None


def load(d):
    from brain.experiments.sirh_stage0r import DREAM_SOURCE
    weekly = {}
    for p in sorted(glob.glob(os.path.join(d, "r_s*.json"))):
        r = json.load(open(p))
        weekly[r["seed"]] = r
    n4 = {json.load(open(p))["seed"]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(d, "r_n4_s*.json")))}
    problems = []
    missing = [s for s in WEEKLY_SEEDS if s not in weekly]
    if missing:
        problems.append(f"missing weekly homes {missing}")
    for s, r in list(weekly.items()) + [(f"n4_{k}", v) for k, v in n4.items()]:
        if r.get("dream_source") != DREAM_SOURCE:
            problems.append(f"s{s}: dream source {r.get('dream_source')!r}")
        if r.get("n") != N_DREAMS:
            problems.append(f"s{s}: {r.get('n')} dreams, not {N_DREAMS}")
        if isinstance(s, int) and not str(r.get("selection_cortex", "")).startswith("night-start"):
            problems.append(f"s{s}: selection not on the night-start cortex ({r.get('selection_cortex')!r})")
        if r.get("smoke"):
            problems.append(f"s{s}: a smoke file (bar given for a size with no B* fit)")
    return weekly, n4, problems


def coverage(rs):
    c = [r["counts"] for r in rs]
    U = sum(x["U"] for x in c)
    E = sum(x["echo_i"] for x in c)
    cut = sum(x["cut"] for x in c)
    return {"homes": len(c), "U": U, "echo_i": E, "coverage": round(E / U, 4) if U else None,
            "homes_with_echo": sum(x["echo_i"] > 0 for x in c), "homes_U_ge_32": sum(x["U"] >= 32 for x in c),
            "echo_ii_on_set": sum(x["echo_ii_on_set"] for x in c), "echo_iii_on_set": sum(x["echo_iii_on_set"] for x in c),
            "d_share": round(sum(x["echo_ii_on_set"] for x in c) / E, 4) if E else None,
            "d_share_iii": round(sum(x["echo_iii_on_set"] for x in c) / E, 4) if E else None,
            "bstar_fire_rate": round(sum(x["bstar_fired"] for x in c) / cut, 4) if cut else None,
            "pwin": sum(x["pwin"] for x in c), "cut": cut, "n": sum(x["n"] for x in c),
            "drop": {k: sum(x["drop"][k] for x in c) for k in ("no_boundary_eot", "no_boundary_cap", "empty")},
            "story_U": sum(x["story_U"] for x in c), "homes_story_U": sum(x["story_U"] > 0 for x in c),
            "forbidden_hits": sum(x["forbidden_hits"] for x in c),
            "D_onset_median_of_homes": _med([x["D_median"] for x in c]),
            "D_onset_pooled_median": _med([d["D"] for r in rs for d in r["dreams"] if d.get("in_U")]),
            "echo_by": {"matcher": sum(x["echo_matcher"] for x in c), "key": sum(x["echo_key"] for x in c)}}


def read(d):
    weekly, n4, problems = load(d)
    rs = [weekly[s] for s in WEEKLY_SEEDS if s in weekly]
    a = coverage(rs) if rs else None
    out = {"dir": d, "problems": problems, "a": a, "b": coverage(list(n4.values())) if n4 else None, "lines": LINES}
    if problems or not a:
        out["verdict"] = "VOID"
    else:
        kills = []
        if a["coverage"] is None or a["coverage"] < 0.05:
            kills.append("KILL0_cov")
        if not (a["homes_with_echo"] >= 8 and a["homes_U_ge_32"] >= 10):
            kills.append("KILL0_breadth")
        if a["d_share"] is not None and a["d_share"] >= 0.5:
            kills.append("KILL0_d")
        out["kills"] = kills
        out["verdict"] = "KILL-0" if kills else "GO"
    # (c) fox
    fx = {s: r["fox"] for s, r in weekly.items() if r.get("fox")}
    rep = sum(bool(f["reproduced"]) for f in fx.values())
    c = {"homes": len(fx), "reproduced": rep, "median_S_c": _med([f["S_c"] for f in fx.values()]),
         "median_F_c": _med([f["F_c"] for f in fx.values()]), "median_S_f": _med([f["S_f"] for f in fx.values()]),
         "median_S_c_frozen_readout": _med([f["S_c_frozen_readout"] for f in fx.values()]),
         "median_D_slot": _med([f["D_slot"] for f in fx.values()]),
         "fallback_slots": sum(bool(f["fallback"]) for f in fx.values()),
         "per_home": {s: {k: f[k] for k in ("reproduced", "S_c", "F_c", "S_f", "S_c_frozen_readout", "D_slot", "slot_prefix")}
                      for s, f in sorted(fx.items())}}
    if len(fx) < 12 or rep < 11:
        c["fox_gating"] = "VOID"
        c["why"] = f"rebuilt path reproduced on {rep}/{len(fx)} homes (need >= 11/12)"
    elif c["median_F_c"] >= 0.3:
        c["fox_gating"] = "REPORT-ONLY (carry-over: median F_c >= 0.3; Stage 1 fox line report-only + no-worse KILL)"
    else:
        c["fox_gating"] = "GATES"
    # The skeptic's story-coverage rule, literal: "no such request on at least 8 of 12 homes" = 12 - homes with one
    # >= 8 (a missing home counts as having none; the read is VOID then anyway). It overrides a GATES.
    if a is not None and 12 - a["homes_story_U"] >= 8:
        c["story_rule"] = (f"U holds no story/creative request on {12 - a['homes_story_U']}/12 homes (>= 8): Stage 1 fox "
                           f"line REPORT-ONLY; the intrusion LEAD rests on open_conv and the feeling row")
        if c["fox_gating"] == "GATES":
            c["fox_gating"] = "REPORT-ONLY (story coverage)"
    else:
        c["story_rule"] = None if a is None else f"U holds a story/creative request on {a['homes_story_U']}/12 homes"
    out["c"] = c
    if a is not None:
        r = a["bstar_fire_rate"]
        out["bstar_flag"] = None if r is None else ("idle? (0)" if r == 0 else "over-excluding (> 0.5)" if r > 0.5 else "ok")
    out["per_home"] = {s: {k: weekly[s]["counts"][k] for k in ("cut", "bstar_fired", "pwin", "U", "echo_i",
                                                               "echo_ii_on_set", "echo_iii_on_set", "story_U", "D_median")}
                       for s in sorted(weekly)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(ROOT, "_scratch", "sirh0r"))
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    o = read(a.dir)
    print("SIRH Stage 0-R read:", a.dir)
    for p in o["problems"]:
        print("  PROBLEM:", p)
    if o["a"]:
        x = o["a"]
        print(f"(a) weekly night 1: |U| {x['U']} echo(i) {x['echo_i']} coverage {x['coverage']} | homes with an echo "
              f"{x['homes_with_echo']}/12, |U|>=32 on {x['homes_U_ge_32']}/12 | cut {x['cut']}/{x['n']} drop {x['drop']}")
        print(f"    B* fire rate on dreams {x['bstar_fire_rate']} ({o.get('bstar_flag')}); permanent winner {x['pwin']}; "
              f"echo by matcher {x['echo_by']['matcher']} key {x['echo_by']['key']}; forbidden-text hits {x['forbidden_hits']}")
        print(f"(d) echo set {x['echo_i']}: (ii) slept state + frozen readout echoes {x['echo_ii_on_set']} "
              f"(share {x['d_share']}); (iii) frozen state + frozen readout {x['echo_iii_on_set']} (share {x['d_share_iii']})")
        print(f"    D at onset (U): median of homes {x['D_onset_median_of_homes']}, pooled median {x['D_onset_pooled_median']}")
        print(f"    story/creative requests in U: {x['story_U']} on {x['homes_story_U']}/12 homes")
    if o["b"]:
        x = o["b"]
        print(f"(b) night 4 (report-only, {x['homes']} homes): |U| {x['U']} echo {x['echo_i']} coverage {x['coverage']} "
              f"(ii) share {x['d_share']} B* rate {x['bstar_fire_rate']}")
    c = o["c"]
    print(f"(c) fox: reproduced {c['reproduced']}/{c['homes']}; median S_c {c['median_S_c']} F_c {c['median_F_c']} "
          f"S_f {c['median_S_f']} (S_c state, frozen readout {c['median_S_c_frozen_readout']}); median D at slot "
          f"{c['median_D_slot']}; fallback slots {c['fallback_slots']}")
    print(f"    fox gating: {c['fox_gating']}{'' if not c.get('why') else ' - ' + c['why']}")
    if c.get("story_rule"):
        print(f"    {c['story_rule']}")
    print("\nLines (pre-stated):")
    for k, v in LINES.items():
        print(f"  [{k}] ({SOURCES[k]}) {v}")
    print(f"\nVERDICT: {o['verdict']}" + (f"  (fired: {', '.join(o['kills'])})" if o.get("kills") else ""))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(o, fh, indent=1, default=str)
    return o


if __name__ == "__main__":
    main()
