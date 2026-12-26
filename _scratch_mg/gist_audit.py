"""MG gist audit (rules: _scratch_mg/BARS.md "Gist audit"; written before any read). Reads life_long JSONs run with --morning-gist.

    python -m _scratch_mg.gist_audit _scratch_mg/res/RG_L-dev-0{3,4,5}_s42.json [--out _scratch_mg/gist_audit.json]

Per night: coverage (told facts with a key in the gist), invented strings (capitalised non-initial words or digits absent from every
told text up to that night, the frames and the names), tokens, changed vs the previous night. Per checkpoint: target coverage over the
cp's uu probes (their meta.facts) against the gist of night cp, and per-probe in_gist flags (to split judged UU later).
Mechanical only; the by-hand read of the cp gists is separate.
"""
from __future__ import annotations

import argparse
import json
import re
import sys

from brain.brain import GIST_READ, GIST_WRITE, BIRTH
from brain.eval.life_long import load_life

WORD = re.compile(r"[A-Za-z][A-Za-z'\-]*|\d+")


def has_key(text: str, keys) -> bool:
    return any(re.search(rf"\b{re.escape(k)}", text, re.I) for k in keys)


def invented(gist: str, told_text: str, allow: set) -> list:
    low = told_text.lower()
    out = []
    for sent in re.split(r"(?<=[.!?])\s+", gist):
        toks = WORD.findall(sent)
        for i, t in enumerate(toks):
            cand = t.isdigit() or (i > 0 and t[0].isupper() and t != "I" and not t.startswith("I'"))
            if cand and t.lower() not in allow and not re.search(rf"\b{re.escape(t.lower())}\b", low):
                out.append(t)
    return sorted(set(out))


def audit(path: str) -> dict:
    res = json.load(open(path))
    L = load_life(f"_scratch_data/lives/{res['life_id']}.json")
    facts = {f["id"]: f for f in L["ledger"]["facts"]}
    frames = " ".join([GIST_READ, GIST_WRITE, BIRTH]).lower()
    allow = set(WORD.findall(frames)) | {"nova", "dan", "assistant", "user", "system"}
    told_by_day = {}
    for d in res["lived"]:
        told_by_day[d["day"]] = " ".join(r["you"] for r in d["rows"])
    nights, prev = [], None
    gist_of = {}
    for n in res["nights"]:
        g = n.get("morning_gist")
        if g is None:
            continue
        day = n["day"]
        told = [f for f in facts.values() if any(t["day"] <= day for t in f.get("told", []))]
        cov = [f["id"] for f in told if has_key(g["text"], f["keys"])]
        told_text = " ".join(v for k, v in told_by_day.items() if k <= day)
        inv = invented(g["text"], told_text, allow)
        nights.append({"day": day, "night": g["night"], "tokens": g["tokens"], "read_tokens": g.get("read_tokens"),
                       "episodes_read": g.get("episodes_read"), "episodes_total": g.get("episodes_total"), "sha": g["sha"],
                       "told_facts": len(told), "covered": cov, "coverage": round(len(cov) / len(told), 3) if told else None,
                       "invented": inv, "changed": prev is None or g["text"] != prev, "text": g["text"]})
        prev = g["text"]
        gist_of[day] = g
    cps = {}
    for c, rec in res.get("cp", {}).items():
        g = gist_of.get(int(c))
        rows = (rec.get("uu") or {}).get("intact", {}).get("rows", [])
        pr, hit, n = [], 0, 0
        for r in rows:
            if r["meta"]["ptype"] != "uu":
                continue
            fs = [f for f in r["meta"]["facts"] if f in facts]
            ing = [f for f in fs if g is not None and has_key(g["text"], facts[f]["keys"])]
            n += len(fs)
            hit += len(ing)
            pr.append({"qid": r["qid"], "facts": fs, "in_gist": ing, "any_in_gist": bool(ing)})
        cps[c] = {"gist_sha": g["sha"] if g else None, "target_coverage": round(hit / n, 3) if n else None,
                  "n_target_facts": n, "probes": pr}
    ch = [x["changed"] for x in nights[1:]]
    return {"file": path, "life_id": res["life_id"], "brain_kw": res.get("brain_kw"), "nights": nights, "cp": cps,
            "changed_share": round(sum(ch) / len(ch), 3) if ch else None,
            "with_invented": sum(1 for x in nights if x["invented"]), "n_gists": len(nights)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    out = [audit(p) for p in a.runs]
    for r in out:
        print(f"## {r['file']}  gists {r['n_gists']}, with invented strings {r['with_invented']}, changed share {r['changed_share']}")
        for x in r["nights"]:
            print(f"night day {x['day']}: {x['tokens']} tok, read {x['read_tokens']} tok ({x['episodes_read']}/{x['episodes_total']} eps), "
                  f"coverage {x['coverage']} ({len(x['covered'])}/{x['told_facts']}), invented {x['invented']}")
            print(f"   {x['text']}")
        for c, v in r["cp"].items():
            print(f"cp {c}: target coverage {v['target_coverage']} over {v['n_target_facts']} target facts")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
