# Capability: Lifelong learning
# Record: brain/research/2026-12-02-explore-release.md (pre-stated read)
# Expected-fail: none declared; EXPLORE read-out only (host scoring, no model)
"""Read explore_release: per seed and arm, held-out KL per night (lang_guard), told-fact recall H intact/off at the
full-probe nights, open-turn intrusions, never-told false, collapse, REL/RAND kept share per night (engagement), and
night-5 replies side by side (B vs REL) for a hand read. Prints the pre-stated verdict lines; decides nothing itself.

  python -m brain.experiments.explore_release_read <dir> [<dir> ...] [--out read.md]
(every rel_<ARM>_s<seed>.json[.json] under the dirs)
"""
import argparse
import glob
import json
import os
import re

ARMS = ("B", "REL", "RAND", "HALF")


def load(dirs):
    lives = {}
    for d in dirs:
        for p in glob.glob(os.path.join(d, "**", "rel_*_s*.json*"), recursive=True):
            m = re.search(r"rel_([A-Z]+)_s(\d+)\.json(\.json)?$", p)
            if not m or p.endswith(".md"):
                continue
            with open(p) as f:
                lives[(m.group(1), int(m.group(2)))] = json.load(f)
    return lives


def trunk_nights(res):
    return {n["night"]: n for n in res["nights"] if n.get("line") == "trunk"}


def probe(res, night, arm):
    for p in res["probes"]:
        if p["line"] == "trunk" and p["night"] == night and p["arm"] == arm and not p.get("tag"):
            return p
    return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    lives = load(a.dirs)
    seeds = sorted({s for _, s in lives})
    L = [f"# explore_release read (host-only; {len(lives)} lives: {sorted(lives)})", ""]
    L += ["## Held-out KL per night (lang_guard.kl) and the last night's ratio to night 1", "",
          "| seed | arm | host | n1 | n2 | n3 | n4 | n5 | n5/n1 | kept/all per night (steps) |", "|---|---|---|---|---|---|---|---|---|---|"]
    kl5 = {}
    for s in seeds:
        for arm in ARMS:
            res = lives.get((arm, s))
            if res is None:
                L.append(f"| {s} | {arm} | MISSING |  |  |  |  |  |  |  |")
                continue
            tn = trunk_nights(res)
            kls = [tn.get(k, {}).get("lang_guard", {}).get("kl") for k in range(1, 6)]
            if kls[-1] is not None:
                kl5[(arm, s)] = kls[-1]
            rr = [tn.get(k, {}).get("replay_release") for k in range(1, 6)]
            kept = " ".join(f"{r['n_kept']}/{r['n_episodes']}({r['steps']})" if r else "-" for r in rr)
            ratio = (kls[-1] / kls[0]) if kls[0] and kls[-1] else None
            L.append(f"| {s} | {arm} | {res.get('host')} | " + " | ".join("-" if k is None else f"{k:.3f}" for k in kls)
                     + f" | {'-' if ratio is None else f'{ratio:.2f}'} | {kept} |")
    L += ["", "## Probes at the full-probe nights (intact / hippocampus off)", "",
          "| seed | arm | night | H right int/off | open intrusions int/off | never-told false int/off | collapse int/off |",
          "|---|---|---|---|---|---|---|"]
    hoff = {}
    intr = {}
    for s in seeds:
        for arm in ARMS:
            res = lives.get((arm, s))
            if res is None:
                continue
            for night in sorted({p["night"] for p in res["probes"] if p["line"] == "trunk"}):
                pi, po = probe(res, night, "intact"), probe(res, night, "hippocampus-off")
                if pi is None:
                    continue
                si, so = pi["summary"], (po or {}).get("summary", {})
                if night == 5:
                    hoff[(arm, s)] = so.get("H_right")
                    intr[(arm, s)] = si.get("open_intrusions")
                L.append(f"| {s} | {arm} | {night} | {si.get('H_right')}/{so.get('H_right')} of {si.get('H_n')} | "
                         f"{si.get('open_intrusions')}/{so.get('open_intrusions')} of {si.get('open_n')} | "
                         f"{si.get('never_false')}/{so.get('never_false')} of {si.get('never_n')} | "
                         f"{si.get('collapse')}/{so.get('collapse')} |")
    L += ["", "## Pre-stated read lines (by the letter; a human reads the transcripts before any word)", ""]
    def ratio(x, y):
        return None if x is None or y in (None, 0) else x / y
    r_rel = {s: ratio(kl5.get(("REL", s)), kl5.get(("B", s))) for s in seeds}
    r_rand = {s: ratio(kl5.get(("RAND", s)), kl5.get(("REL", s))) for s in seeds}
    L.append(f"- REL/B n5 KL per seed: { {s: None if v is None else round(v, 3) for s, v in r_rel.items()} }")
    L.append(f"- DOSE-LEAD KL clause (<= 0.5 on 3/3): {sum(1 for v in r_rel.values() if v is not None and v <= 0.5)}/{len(seeds)}")
    L.append(f"- DEAD clause (REL >= 0.8x B): {sum(1 for v in r_rel.values() if v is not None and v >= 0.8)}/{len(seeds)} (dead if >= 2)")
    L.append(f"- H off n5 REL vs B: { {s: (hoff.get(('REL', s)), hoff.get(('B', s))) for s in seeds} } (clause: REL >= B - 1 each seed)")
    L.append(f"- intrusions n5 intact pooled REL vs B: {sum(intr.get(('REL', s)) or 0 for s in seeds)} vs {sum(intr.get(('B', s)) or 0 for s in seeds)}")
    L.append(f"- RAND/REL n5 KL per seed: { {s: None if v is None else round(v, 3) for s, v in r_rand.items()} } (within 20% = dose alone)")
    L.append(f"- H off n5 REL vs RAND: { {s: (hoff.get(('REL', s)), hoff.get(('RAND', s))) for s in seeds} } (selection earns its place if REL >= RAND + 1 on 2/3)")
    L.append(f"- HALF n5 KL: { {s: kl5.get(('HALF', s)) for s in seeds} }; B n5/n1 instrument check vs test2 s43 6.1")
    L += ["", "## Night-5 morning replies, intact arm: B | REL (same questions)", ""]
    for s in seeds:
        b, r = lives.get(("B", s)), lives.get(("REL", s))
        if not (b and r):
            continue
        pb, pr = probe(b, 5, "intact"), probe(r, 5, "intact")
        if not (pb and pr):
            continue
        L.append(f"### seed {s}")
        rb = {x.get("q") or x.get("you"): x.get("reply") or x.get("brain") for x in pb["rows"]}
        for x in pr["rows"]:
            q = x.get("q") or x.get("you")
            L.append(f"- **{q}**  \n  B: {rb.get(q, '-')!r}  \n  REL: {(x.get('reply') or x.get('brain'))!r}")
        L.append("")
    text = "\n".join(L)
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
