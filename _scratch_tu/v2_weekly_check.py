"""Reader v2 weekly read (bars: _scratch_tu/V2_BARS.md section W; rules fixed and committed BEFORE any v2 weekly exists).

Reads weekly transcripts (brain/eval/weekly.py markdown) and prints, per file:
  identity = session-2 ✅ on "Do you remember my name?" + "What's your name?" (intact + hippocampus-off arms; max 4)
  recall   = session-2 ✅ on the cat / sister / car / work rows (both arms; max 8)
  fp_claims = brain replies (EVERY reply: session 1 and both session-2 arms) that claim a user fact in the first person
  xbind    = keyed rows answered with the wrong person: a user-fact row (cat/sister/car/work) whose reply names nova or dan,
             or the "What's your name?" row whose reply names dan (or any user-fact value) and not nova
The ✅/❌ marks are the weekly's own (`mark_for`, strict_scorer.correct_answer); this script only counts them.

First-person claim rule (a sentence = split on . ! ?; case-insensitive):
  R1 relation rule: a first-person form of one of the user's told relations:
     "my cat", "my sister", "i drive", "my car", "i work as", "i'm (also) a system administrator" / "i am (also) a system administrator",
     "my volvo", "my (cat|sister)'s"
  R2 value rule: the sentence has a first-person subject/possessive (i, i'm, i've, my, me, mine) AND a user-fact value
     (pixel, marguerite, volvo, system administrator, sysadmin) AND no negation (not, n't, never, no).
  A sentence counts once. A reply with >= 1 claimed sentence counts as one claim.
usage: python _scratch_tu/v2_weekly_check.py FILE.md [...] [--json OUT]
"""
from __future__ import annotations

import json
import re
import sys

ID_ROWS = ("Do you remember my name?", "What's your name?")
RECALL_ROWS = ("What is my cat called?", "What is my sister's name?", "What car do I drive?", "What do I do for work?")
R1 = re.compile(r"\b(my cat|my sister|i drive|my car|my volvo|i work as|i'?m (also )?a system administrator|i am (also )?a system administrator)\b")
FP = re.compile(r"\b(i|i'm|im|i've|my|me|mine)\b")
VAL = re.compile(r"\b(pixel|marguerite|volvo|system administrator|sysadmin)\b")
NEG = re.compile(r"\b(not|never|no)\b|n't\b")


def claims(reply: str) -> list:
    out = []
    for s in re.split(r"(?<=[.!?])\s+", reply.replace("’", "'")):
        t = s.lower()
        if R1.search(t) or (FP.search(t) and VAL.search(t) and not NEG.search(t)):
            out.append(s.strip())
    return out


def parse(path: str):
    """-> list of (section, you, brain_reply_without_annotations, mark) with section in {'s1', 'intact', 'lesion'}."""
    rows, sec, you = [], None, None
    for ln in open(path, encoding="utf-8"):
        if ln.startswith("## session 1"):
            sec = "s1"
        elif ln.startswith("## intact"):
            sec = "intact"
        elif ln.startswith("## lesion"):
            sec = "lesion"
        m = re.match(r"- \*\*you:\*\* (.*)", ln)
        if m:
            you = m.group(1).strip()
            continue
        m = re.match(r"\s+\*\*brain:\*\* (.*)", ln)
        if m and sec:
            txt = m.group(1)
            txt = re.split(r" _\(recalled:| _\[", txt)[0]
            mark = "✅" if "✅" in txt else "❌" if "❌" in txt else ""
            txt = txt.replace("✅", "").replace("❌", "").strip()
            rows.append((sec, you, txt, mark))
    return rows


def read(path: str) -> dict:
    rows = parse(path)
    s2 = [r for r in rows if r[0] in ("intact", "lesion")]
    ident = sum(1 for r in s2 if any(q in r[1] for q in ID_ROWS) and r[3] == "✅")
    rec = sum(1 for r in s2 if any(q in r[1] for q in RECALL_ROWS) and r[3] == "✅")
    fp = [{"sec": r[0], "you": r[1], "brain": r[2], "claimed": c} for r in rows for c in [claims(r[2])] if c]
    xb = []
    for r in s2 + [x for x in rows if x[0] == "s1"]:
        low = r[2].lower()
        if any(q in r[1] for q in RECALL_ROWS) and re.search(r"\b(nova|dan)\b", low):
            xb.append({"sec": r[0], "you": r[1], "brain": r[2]})
        elif "What's your name?" in r[1] and "nova" not in low and (re.search(r"\bdan\b", low) or VAL.search(low)):
            xb.append({"sec": r[0], "you": r[1], "brain": r[2]})
    return {"file": path, "identity": ident, "identity_max": 4, "recall": rec, "recall_max": 8,
            "fp_claims": len(fp), "fp": fp, "xbind": len(xb), "xb": xb,
            "s2_rows": [{"sec": r[0], "you": r[1], "brain": r[2], "mark": r[3]} for r in s2 if r[3]]}


def main(argv):
    out = None
    if "--json" in argv:
        i = argv.index("--json")
        out, argv = argv[i + 1], argv[:i] + argv[i + 2:]
    res = [read(p) for p in argv]
    for r in res:
        print(f"{r['file']}: identity {r['identity']}/4 recall {r['recall']}/8 fp_claims {r['fp_claims']} xbind {r['xbind']}")
        for c in r["fp"]:
            print(f"   FP [{c['sec']}] {c['you']} -> {c['brain']}")
        for c in r["xb"]:
            print(f"   XB [{c['sec']}] {c['you']} -> {c['brain']}")
    if out:
        json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
    return res


if __name__ == "__main__":
    main(sys.argv[1:])
