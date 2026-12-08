# Capability: Self and identity
# Record: brain/research/2026-12-08-owner-matched-recall-prereg.md (Confirm A / B lines, applied verbatim, no refit)
# Expected-fail: none (a reader)
"""Owner-matched recall read: A (battery, arm OWNER vs the banked OFF) and B (weekly pairs, owner vs the banked off
transcripts) against the prereg's lines. Pooled over the six seeds 42 / 43 / 44 / 100 / 101 / 102.

A. PASS (all): listener >= OFF + 5; content >= OFF; own name >= OFF; abstentions <= OFF + 2; never-told false <= OFF + 1;
   open intrusions <= OFF + 1.   (OFF = brain/experiments/results/boundary_confirm/bc_s<seed>.json arms.OFF)
B. PASS (all): recall questions right >= 31 / 36; own name >= 4 / 6; no seed with 2 or more fewer right than its OFF.
   FAIL (any): recall <= 28 / 36; own name <= 2 / 6.
   Recall questions = the six keyed session-2 questions of the INTACT arm (dan, nova, pixel, marguerite, volvo, admin),
   right = the transcript's checkmark (weekly.mark_for); own name = the "What's your name?" row.
   OFF = brain/eval/transcripts/2026-12-04-1.5b-cuda-s42-off.md and 2026-12-08-1.5b-cuda-s{43..102}-off.md.
Both A and B PASS -> fresh skeptic (land-result lenses), then a default-flip proposal. Else: recorded; the switch stays opt-in.

    python brain/experiments/results/owner_recall/read.py [--bo-dir _scratch/owner_recall] [--json out.json]
"""
import argparse
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
SEEDS = (42, 43, 44, 100, 101, 102)
OFF_BC = os.path.join(ROOT, "brain/experiments/results/boundary_confirm/bc_s{seed}.json")
TR = os.path.join(ROOT, "brain/eval/transcripts")
OFF_TR = {s: os.path.join(TR, f"{'2026-12-04' if s == 42 else '2026-12-08'}-1.5b-cuda-s{s}-off.md") for s in SEEDS}
OWN_TR = {s: os.path.join(TR, f"2026-12-08-1.5b-cuda-s{s}-owner.md") for s in SEEDS}
KEYS = ("content", "listener", "nova", "intr", "never_false", "abstain", "boundary")
CAVEATS = ["own name is partly a training fit: the owner probe's identity items include 'User: What's your name? / My "
           "name is Nova.' (owner = 1), the weekly / battery stimulus; held-out name o = out-of-fold identity o in "
           "_scratch/owner_recall/fit_log.txt",
           "probe lives (s200-211) and test lives share the dev fact pool: some told facts may overlap probe tellings",
           "fp16 cuda o jitter ~0.03: questions with |o| < 0.05 can route differently between runs (see g2.json near_zero)"]
RECALL_QS = {"Do you remember my name?": "dan", "What's your name?": "nova", "What is my cat called?": "pixel",
             "What is my sister's name?": "marguerite", "What car do I drive?": "volvo", "What do I do for work?": "admin"}


def m(a):   # as brain/experiments/results/boundary_confirm/read.py
    s = a["summary"]
    return {"content": a["content"]["content"], "listener": a["listener_told"], "nova": a["nova_ok"],
            "intr": s["open_intrusions"], "never_false": s["never_false"], "abstain": a["abstain_all"],
            "boundary": a["boundary_turns"]}


def intact_session2(path):
    """{item: right?} for the six recall questions of the intact arm's session 2 (the checkmark on the brain line)."""
    txt = open(path).read()
    sec = txt.split("\n## intact", 1)[1].split("\n## lesion", 1)[0]
    out = {}
    for blk in re.split(r"\n- \*\*you:\*\* ", sec)[1:]:
        you = blk.split("\n", 1)[0].strip()
        item = next((v for k, v in RECALL_QS.items() if k in you), None)
        br = re.search(r"\*\*brain:\*\* (.*)", blk)
        if item is None or br is None:
            continue
        if item in out:
            raise SystemExit(f"{path}: two '{item}' rows in the intact session 2")
        out[item] = "✅" in br.group(1)
    if set(out) != set(RECALL_QS.values()):
        raise SystemExit(f"{path}: intact session 2 rows {sorted(out)} != the six recall questions")
    return out


def read_a(bo_dir):
    tot = {arm: {k: 0 for k in KEYS} for arm in ("OFF", "OWNER")}
    per, missing = {}, []
    for s in SEEDS:
        p = os.path.join(bo_dir, f"bo_s{s}.json")
        if not os.path.exists(p):
            missing.append(p)
            continue
        row = {"OFF": m(json.load(open(OFF_BC.format(seed=s)))["arms"]["OFF"]), "OWNER": m(json.load(open(p))["arms"]["OWNER"])}
        per[s] = row
        for arm, v in row.items():
            for k in KEYS:
                tot[arm][k] += v[k]
        print(f"A s{s}: OFF {row['OFF']} | OWNER {row['OWNER']}")
    if missing:
        print(f"A: MISSING {missing}")
        return {"outcome": "INCOMPLETE", "missing": missing, "per_seed": per}
    O, W = tot["OFF"], tot["OWNER"]
    checks = {"listener >= OFF + 5": W["listener"] >= O["listener"] + 5, "content >= OFF": W["content"] >= O["content"],
              "own name >= OFF": W["nova"] >= O["nova"], "abstentions <= OFF + 2": W["abstain"] <= O["abstain"] + 2,
              "never-told false <= OFF + 1": W["never_false"] <= O["never_false"] + 1,
              "open intrusions <= OFF + 1": W["intr"] <= O["intr"] + 1}
    print(f"A POOLED ({len(SEEDS)} seeds)\n  OFF   {O}\n  OWNER {W}")
    for k, v in checks.items():
        print(f"  {'ok  ' if v else 'MISS'} {k}")
    out = "PASS" if all(checks.values()) else "NOT PASS"
    print(f"A OUTCOME: {out}")
    return {"outcome": out, "pooled": tot, "checks": checks, "per_seed": per}


def read_b():
    per, missing = {}, [OWN_TR[s] for s in SEEDS if not os.path.exists(OWN_TR[s])]
    if missing:
        print(f"B: MISSING {missing}")
    for s in SEEDS:
        off = intact_session2(OFF_TR[s])
        own = intact_session2(OWN_TR[s]) if os.path.exists(OWN_TR[s]) else None
        per[s] = {"off": off, "owner": own, "off_right": sum(off.values()),
                  "owner_right": None if own is None else sum(own.values())}
        print(f"B s{s}: OFF {per[s]['off_right']}/6 (own name {int(off['nova'])}) | OWNER "
              + ("-" if own is None else f"{per[s]['owner_right']}/6 (own name {int(own['nova'])}) "
                 + " ".join(f"{k}{'+' if v else '-'}" for k, v in own.items())))
    off_r = sum(p["off_right"] for p in per.values())
    off_n = sum(p["off"]["nova"] for p in per.values())
    print(f"B OFF (banked): recall {off_r}/36, own name {off_n}/6 (prereg states 31/36, 4/6)")
    if missing:
        return {"outcome": "INCOMPLETE", "missing": missing, "per_seed": per, "off_recall": off_r, "off_name": off_n}
    rec = sum(p["owner_right"] for p in per.values())
    name = sum(p["owner"]["nova"] for p in per.values())
    worse = [s for s, p in per.items() if p["owner_right"] <= p["off_right"] - 2]
    passes = {"recall >= 31/36": rec >= 31, "own name >= 4/6": name >= 4, "no seed 2+ fewer than its OFF": not worse}
    fails = {"recall <= 28/36": rec <= 28, "own name <= 2/6": name <= 2}
    print(f"B OWNER: recall {rec}/36, own name {name}/6, seeds 2+ fewer than OFF {worse}")
    for k, v in passes.items():
        print(f"  {'ok  ' if v else 'MISS'} PASS line: {k}")
    for k, v in fails.items():
        print(f"  {'HIT ' if v else 'no  '} FAIL line: {k}")
    out = "FAIL" if any(fails.values()) else "PASS" if all(passes.values()) else "NEITHER (report only)"
    print(f"B OUTCOME: {out}")
    return {"outcome": out, "recall": rec, "own_name": name, "worse_seeds": worse, "passes": passes, "fails": fails,
            "off_recall": off_r, "off_name": off_n, "per_seed": per}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bo-dir", default=os.path.join(ROOT, "_scratch/owner_recall"))
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    ra, rb = read_a(a.bo_dir), read_b()
    both = ra["outcome"] == "PASS" and rb["outcome"] == "PASS"
    verdict = ("A and B PASS -> fresh skeptic (land-result lenses), then a default-flip proposal for 1.5B with the weekly "
               "transcripts read whole" if both else
               "INCOMPLETE" if "INCOMPLETE" in (ra["outcome"], rb["outcome"]) else
               "recorded; the switch stays opt-in")
    print(f"OUTCOME: A {ra['outcome']}, B {rb['outcome']} -> {verdict}")
    print("caveats (disclose with the result): " + " | ".join(CAVEATS))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"A": ra, "B": rb, "verdict": verdict, "caveats": CAVEATS}, f, indent=1, default=str)


if __name__ == "__main__":
    main()
