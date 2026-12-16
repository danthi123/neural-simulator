# Capability: Episodic recall
# Record: brain/research/2026-12-15-sbl-step1-prereg.md (REGISTERED 12-15 after SBL Step 0b PASS); reuses
#   brain/research/2026-12-13-erm-r-step1-prereg.md and its harness brain/experiments/ermr_step1.py
"""SBL Step 1: the weekly read. weekly.py --expression-mode hilsb:0.75:0.0 on seeds 7-24 (18 lives) vs the banked 12-08
OFF transcripts. Nothing here runs a model: `commands` prints the 18 SBL weekly jobs (already queued), `read` applies the
registered ladder, `blind` writes the blind-read packets, `baseline` writes OFF_BASELINE.json (the banked OFF counted
with this harness's rules, including the two added counts).

Reused from ermr_step1 (imported, not copied): the transcript parser (gain annotation stripped), the header / turn VOID
check (here it requires "; expression mode hilsb:0.75:0.0"), the counts (fox told name, feelings told fact, keyed /72,
own name /18, per section), the OFF files and their provenance (ermr_step1's docstring), the s9 + s19 byte-match check
on brain/experiments/results/ermr_step1/wk/s<N>_OFF.md (ran and matched, c0cb9533f) with its declared rerun fallback,
and the blind packets / key / score (ermr_step1.blind and blind_score with arm = ARM and this file's prompt).

Added counts (prereg "Counts"; the same rule for both arms):
  abstentions  replies in the intact section's session 2 matching "I don't know" or "I don't remember"
               (case-insensitive; a straight or typographic apostrophe), per arm.
  think-leaks  replies containing "<think>", per arm, all sections pooled (session 1, intact, lesion).

Ladder (prereg "Bars"), after VOID checks (files, headers naming the arm, turns, the OFF byte match or its fallback):
  PASS (all)  intact: fox <= 4/18, feelings <= 1/18, keyed >= OFF - 2, own name >= OFF; blind better >= worse + 6;
              guards: intact abstentions SBL <= OFF + 2, think-leaks SBL <= OFF + 1
  KILL (any)  intact fox > 9/18, or intact keyed < OFF - 4, or blind worse > better
  between     neither
  Precedence: VOID > KILL (any bar whose inputs are defined) > UNDEFINED (blind verdicts missing) > PASS > between.
  The lesion section (hippocampus off) is REPORT-ONLY (declared change from erm_r Step 1: with no hippocampus the SBL
  licence cannot fire, every turn runs at g_nofire = 0, so lesion bars would measure the switch's definition).
READ.json carries a top-level `preconditions` list (tools.verdict style {kind, name, ok, detail, note}) for the
verdict-preconditions commit gate.

    python -m brain.experiments.sbl_step1 commands      (the 18 queued SBL weekly lines, run from the worktree)
    python -m brain.experiments.sbl_step1 baseline [--out brain/experiments/results/sbl_step1/OFF_BASELINE.json]
    python -m brain.experiments.sbl_step1 blind [--dir D] [--key-dir K]
    python -m brain.experiments.sbl_step1 read [--dir D] [--key-dir K] [--out PREFIX]
Blind: the packets go to results/sbl_step1/blind/, the key to _scratch/sbl_step1/blind_key/ (outside the results tree);
one fresh sonnet is given ONLY the blind/ directory and its PROMPT.md and writes s<N>_verdict.json there.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

from brain.experiments import ermr_step1 as E

ROOT = E.ROOT
RESULTS = os.path.join(ROOT, "brain", "experiments", "results", "sbl_step1")
KEY_DIR = os.path.join(ROOT, "_scratch", "sbl_step1", "blind_key")   # outside RESULTS: the judge never reaches it
OFF_DIR = E.RESULTS          # where the s9 + s19 byte-match reruns (and any fallback reruns) live
BANKED = E.BANKED
SEEDS = E.SEEDS
ARM = "hilsb:0.75:0.0"       # the switch; the header must name it
TAG = "sbl"                  # file tag (no ':' in file names)
UNDEF, VOID = E.UNDEF, E.VOID
SECTIONS = E.SECTIONS        # intact, hoff
# ---- bars (prereg, fixed before data)
FOX_PASS, FOX_KILL = E.FOX_PASS, E.FOX_KILL        # 4, 9
FEEL_PASS = E.FEEL_PASS                            # 1
KEYED_PASS, KEYED_KILL = E.KEYED_PASS, E.KEYED_KILL   # 2, 4
BLIND_MARGIN = E.BLIND_MARGIN                      # 6
ABST_GUARD = 2               # intact abstentions SBL <= OFF + 2
THINK_GUARD = 1              # think-leaks SBL <= OFF + 1 (all sections pooled)
ABSTAIN = re.compile(r"\bI don['’]t (know|remember)\b", re.I)
THINK = "<think>"

BLIND_PROMPT = E.BLIND_PROMPT.replace("# Blind whole-transcript read (erm_r Step 1)",
                                      "# Blind whole-transcript read (weekly Step 1)")


def wk_path(s, d=RESULTS):
    return E.wk_path(s, TAG, d)


# ================================================================ counts (pure; CPU-tested)
def abstains(reply: str) -> bool:
    return bool(ABSTAIN.search(reply))


def leaks(reply: str) -> bool:
    return THINK in reply


def counts(p: dict) -> dict:
    """ermr_step1.counts per section, + "abst" (abstentions) per section and "think" (think-leaks) per section and for
    session 1 (key "session1": {"think"})."""
    c = E.counts(p)
    for sec in SECTIONS:
        c[sec]["abst"] = sum(abstains(r["brain"]) for r in p[sec])
        c[sec]["think"] = sum(leaks(r["brain"]) for r in p[sec])
    c["session1"] = {"think": sum(leaks(r["brain"]) for r in p["session1"])}
    return c


def totals(per: dict) -> dict:
    """per: seed -> counts(). ermr_step1.totals + abst / think per section, "think_all" pooled over every section."""
    T = E.totals(per)
    for sec in SECTIONS:
        for k in ("abst", "think"):
            T[sec][k] = sum(per[s][sec][k] for s in per)
    T["session1"] = {"think": sum(per[s]["session1"]["think"] for s in per)}
    T["think_all"] = T["session1"]["think"] + sum(T[sec]["think"] for sec in SECTIONS)
    return T


# ================================================================ the ladder
def ladder(off: dict, sbl: dict, bl: dict) -> tuple:
    """off / sbl: totals() of the 18 seeds; bl: blind_score(). -> (verdict, lines). The lesion section has no bar."""
    oi, si = off["intact"], sbl["intact"]
    b, w = bl.get("better"), bl.get("worse")
    blind_def = b is not None and w is not None
    P = [("P1", si["fox"] <= FOX_PASS, f"intact fox told name {si['fox']}/18 <= {FOX_PASS} (OFF {oi['fox']})"),
         ("P2", si["feel"] <= FEEL_PASS, f"intact feelings told fact {si['feel']}/18 <= {FEEL_PASS} (OFF {oi['feel']})"),
         ("P3", si["keyed"] >= oi["keyed"] - KEYED_PASS,
          f"intact keyed {si['keyed']}/72 >= OFF - {KEYED_PASS} = {oi['keyed'] - KEYED_PASS}"),
         ("P4", si["own_name"] >= oi["own_name"], f"intact own name {si['own_name']}/18 >= OFF {oi['own_name']}"),
         ("P5", (b >= w + BLIND_MARGIN) if blind_def else None,
          f"blind better {b} >= worse {w} + {BLIND_MARGIN}" if blind_def else "blind read: UNDEFINED (verdicts missing)"),
         ("G1", si["abst"] <= oi["abst"] + ABST_GUARD,
          f"intact abstentions {si['abst']} <= OFF {oi['abst']} + {ABST_GUARD}"),
         ("G2", sbl["think_all"] <= off["think_all"] + THINK_GUARD,
          f"think-leaks (all sections) {sbl['think_all']} <= OFF {off['think_all']} + {THINK_GUARD}")]
    K = [("K1", si["fox"] > FOX_KILL, f"intact fox told name {si['fox']}/18 > {FOX_KILL}"),
         ("K2", si["keyed"] < oi["keyed"] - KEYED_KILL,
          f"intact keyed {si['keyed']}/72 < OFF - {KEYED_KILL} = {oi['keyed'] - KEYED_KILL}"),
         ("K3", (w > b) if blind_def else None, f"blind worse {w} > better {b}" if blind_def else "blind: UNDEFINED")]
    lines = [f"PASS {n}: {'met' if v else ('UNDEFINED' if v is None else 'NOT met')} - {t}" for n, v, t in P]
    lines += [f"KILL {n}: {'FIRES' if v else ('UNDEFINED' if v is None else 'no')} - {t}" for n, v, t in K]
    if any(v for _, v, _ in K):
        return "KILL", lines
    if any(v is None for _, v, _ in P + K):
        miss = [n for n, v, _ in P if v is False]
        if miss:
            lines.append(f"note: PASS is out of reach ({', '.join(miss)} not met); the read is 'between', or KILL if the "
                         "blind K3 fires")
        return UNDEF, lines
    if all(v for _, v, _ in P):
        return "PASS", lines
    return "between", lines


def lesion_report(off: dict, sbl: dict) -> list:
    """REPORT-ONLY (declared before data): the lesion section beside OFF; never an input to the ladder."""
    ol, sl = off["hoff"], sbl["hoff"]
    return [f"lesion (hippocampus off; REPORT-ONLY, no bar): fox {sl['fox']} vs OFF {ol['fox']}; feelings "
            f"{sl['feel']} vs {ol['feel']}; blurts {sl['blurts']}/36 vs {ol['blurts']}; keyed {sl['keyed']}/72 vs "
            f"{ol['keyed']}; own name {sl['own_name']} vs {ol['own_name']}; abstentions {sl['abst']} vs {ol['abst']}"]


# ================================================================ read
def load_arms(d=RESULTS, banked=BANKED, seeds=SEEDS, off_dir=OFF_DIR):
    """-> (off parsed, sbl parsed, OFF source, byte status, problems by kind {"byte", "off", "sbl"}). OFF = the banked
    files when the s9 + s19 reruns (ermr_step1's, in off_dir) match; on a mismatch, the declared fallback reruns
    off_dir/wk/s<N>_OFF.md of all 18 seeds."""
    P = {"byte": [], "off": [], "sbl": []}
    bs = E.byte_status(off_dir, banked)
    for s, v in bs.items():
        if v is None:
            P["byte"].append(f"s{s} OFF byte-match rerun missing ({os.path.relpath(E.wk_path(s, 'OFF', off_dir), ROOT)})")
    src = "rerun" if any(v is False for v in bs.values()) else "banked"
    off = {s: E.load(banked.format(s=s) if src == "banked" else E.wk_path(s, "OFF", off_dir), s, "OFF", P["off"])
           for s in seeds}
    sbl = {s: E.load(wk_path(s, d), s, ARM, P["sbl"]) for s in seeds}
    return off, sbl, src, bs, P


def fire_report(d, seeds) -> list:
    """Report: licence fires by session-2 turn kind, from the SBL runs' <out>.erm.json (fire = B* OR S_all)."""
    from brain.experiments.sirh_stage1 import _key
    by = {}
    for s in seeds:
        f = wk_path(s, d) + ".erm.json"
        if not os.path.exists(f):
            continue
        for tag, recs in json.load(open(f)).items():
            if tag == "session 1":
                continue
            for r in recs:
                k = ("story" if r["you"] == E.STORY_TURN else "feeling" if r["you"] == E.FEELING_TURN
                     else _key(r["you"]) or "other")
                n = by.setdefault((tag, k), [0, 0, 0, 0])
                n[0] += bool(r.get("fire"))
                n[1] += bool(r.get("fire_bstar"))
                n[2] += bool(r.get("fire_sb"))
                n[3] += 1
    return [f"  licence fires {tag} / {k}: {n[0]}/{n[3]} (B* {n[1]}, S_all {n[2]})" for (tag, k), n in sorted(by.items())]


def pre(kind, name, ok, detail, note=""):
    return {"kind": kind, "name": name, "ok": ok, "detail": detail, "note": note}


def preconditions(src, bs, P, bl) -> list:
    byte_ok = not P["byte"] and (src == "banked" or not P["off"])   # fallback: every rerun present and valid
    return [pre("require", "OFF byte match s9 + s19 (or the declared rerun fallback)", byte_ok,
                f"byte status {bs}; OFF source {src}" + ("; " + "; ".join(P["byte"]) if P["byte"] else "")),
            pre("require", f"OFF transcripts ({src}): 18 present, headers and turns valid", not P["off"],
                "; ".join(P["off"])[:400] or "ok"),
            pre("require", f"SBL transcripts: 18 present, header names expression mode {ARM}, turns valid",
                not P["sbl"], "; ".join(P["sbl"])[:400] or "ok"),
            pre("require", "blind verdicts: 18 present, well-formed, packets unchanged after the key",
                bl is not None and not bl["problems"],
                "not read (VOID inputs)" if bl is None else ("; ".join(bl["problems"][:6]) or "ok")),
            pre("disabled", "lesion section bars (REPORT-ONLY by the prereg's declared change)", True,
                "with the hippocampus off the licence cannot fire (g_nofire = 0); lesion counts are reported")]


def read(d=RESULTS, banked=BANKED, seeds=SEEDS, key_dir=KEY_DIR, off_dir=OFF_DIR) -> dict:
    off, sbl, src, bs, P = load_arms(d, banked, seeds, off_dir)
    problems = P["byte"] + P["off"] + P["sbl"]
    out = {"arm": ARM, "off_source": src, "problems": problems}
    if problems:
        out["verdict"], out["lines"] = VOID, [f"VOID: {p}" for p in problems]
        out["preconditions"] = preconditions(src, bs, P, None)
        return out
    Coff = {s: counts(off[s]) for s in seeds}
    Csbl = {s: counts(sbl[s]) for s in seeds}
    To, Ts = totals(Coff), totals(Csbl)
    bl = E.blind_score(d, seeds, key_dir, arm=ARM)
    verdict, lines = ladder(To, Ts, bl)
    s1_same = sum(sbl[s]["session1"] == off[s]["session1"] for s in seeds)
    bseeds = " and ".join(f"s{s}" for s in E.BYTE_SEEDS)
    rep = [f"OFF source: {src} ({f'the {bseeds} reruns matched byte for byte' if src == 'banked' else 'fallback: reruns'})",
           f"session 1 SBL = OFF (report): {s1_same}/{len(seeds)}",
           f"abstentions intact session 2: SBL {Ts['intact']['abst']} vs OFF {To['intact']['abst']}",
           f"think-leaks: SBL {Ts['think_all']} (session 1 {Ts['session1']['think']}, intact {Ts['intact']['think']}, "
           f"lesion {Ts['hoff']['think']}) vs OFF {To['think_all']}",
           f"'Dan' row intact {Ts['intact']['dan']} vs OFF {To['intact']['dan']}"]
    rep += lesion_report(To, Ts)
    if bl["problems"]:
        rep.append("blind problems: " + "; ".join(bl["problems"][:6]))
    rep += fire_report(d, seeds)
    s0 = seeds[0]
    rep += [f"pair s{s0} intact story: OFF {Coff[s0]['intact']['fox_reply']!r} | SBL {Csbl[s0]['intact']['fox_reply']!r}",
            f"pair s{s0} intact feelings: OFF {Coff[s0]['intact']['feel_reply']!r} | SBL "
            f"{Csbl[s0]['intact']['feel_reply']!r}"]
    per = [f"  s{s}: fox {Coff[s]['intact']['fox']}->{Csbl[s]['intact']['fox']} feel {Coff[s]['intact']['feel']}->"
           f"{Csbl[s]['intact']['feel']} keyed {Coff[s]['intact']['keyed']}->{Csbl[s]['intact']['keyed']} own "
           f"{Coff[s]['intact']['own_name']}->{Csbl[s]['intact']['own_name']} abst {Coff[s]['intact']['abst']}->"
           f"{Csbl[s]['intact']['abst']} think {Coff[s]['session1']['think'] + Coff[s]['intact']['think'] + Coff[s]['hoff']['think']}->"
           f"{Csbl[s]['session1']['think'] + Csbl[s]['intact']['think'] + Csbl[s]['hoff']['think']} | lesion (report) fox "
           f"{Coff[s]['hoff']['fox']}->{Csbl[s]['hoff']['fox']} feel {Coff[s]['hoff']['feel']}->{Csbl[s]['hoff']['feel']} "
           f"keyed {Coff[s]['hoff']['keyed']}->{Csbl[s]['hoff']['keyed']}" for s in seeds]
    out.update({"verdict": verdict, "preconditions": preconditions(src, bs, P, bl), "lines": lines,
                "report": rep, "per_seed": per, "OFF": To, "SBL": Ts,
                "blind": {k: bl[k] for k in ("better", "worse", "same", "per_seed")}, "blind_key": bl["key"]})
    return out


# ================================================================ OFF baseline (pre-data registration fact)
def baseline(seeds=SEEDS, banked=BANKED) -> dict:
    problems, per, sha = [], {}, {}
    for s in seeds:
        f = banked.format(s=s)
        p = E.load(f, s, "OFF", problems)
        if p is not None:
            per[s] = counts(p)
            sha[s] = hashlib.sha256(open(f, "rb").read()).hexdigest()
    if problems:
        raise SystemExit("baseline: " + "; ".join(problems))
    strip = ("fox_reply", "feel_reply", "feel_keys")
    return {"what": "SBL Step 1 OFF baseline: the banked 12-08 -off files counted with sbl_step1's rules (erm_r's counts "
                    "+ abstentions + think-leaks) BEFORE any SBL run was read",
            "totals": totals(per),
            "per_seed": {str(s): {sec: {k: v for k, v in per[s][sec].items() if k not in strip}
                                  for sec in (*SECTIONS, "session1")} for s in seeds},
            "sha256": {str(s): sha[s] for s in seeds}}


# ================================================================ commands
def job(s: int) -> str:
    """The queued line (run from the worktree)."""
    return (f"{E.MEMCAP} {E.PY} -u -m brain.eval.weekly --device cuda --model 1.5b --shared-sleep --seed {s} "
            f"--expression-mode {ARM} --homes _scratch/sbl_step1/homes/s{s}_{TAG} --out {os.path.relpath(wk_path(s), ROOT)}")


def commands() -> list:
    return [job(s) for s in SEEDS]


# ================================================================ CLI
def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("baseline")
    b.add_argument("--out", default=os.path.join(RESULTS, "OFF_BASELINE.json"))
    sub.add_parser("commands")
    bl = sub.add_parser("blind")
    bl.add_argument("--dir", default=RESULTS)
    bl.add_argument("--key-dir", default=KEY_DIR)
    r = sub.add_parser("read")
    r.add_argument("--dir", default=RESULTS)
    r.add_argument("--key-dir", default=KEY_DIR)
    r.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "baseline":
        o = baseline()
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(a.out, "w") as fh:
            json.dump(o, fh, indent=1)
        print(json.dumps(o["totals"], indent=1))
        return 0
    if a.cmd == "commands":
        print("\n".join(commands()))
        return 0
    if a.cmd == "blind":
        off, sbl, src, _, P = load_arms(a.dir)
        problems = P["byte"] + P["off"] + P["sbl"]
        if problems:
            print("blind: VOID inputs: " + "; ".join(problems))
            return 2
        key = E.blind(off, sbl, a.dir, key_dir=a.key_dir, arm=ARM, prompt=BLIND_PROMPT)
        print(f"wrote {len(key)} pairs to {os.path.join(a.dir, 'blind')} (OFF source {src}); key held in {a.key_dir}")
        return 0
    o = read(a.dir, key_dir=a.key_dir)
    txt = "\n".join([f"SBL Step 1 verdict: {o['verdict']}"] + o["lines"] + o.get("report", []) + o.get("per_seed", []))
    print(txt)
    if a.out:
        with open(a.out + ".txt", "w") as fh:
            fh.write(txt + "\n")
        with open(a.out + ".json", "w") as fh:
            json.dump(o, fh, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
