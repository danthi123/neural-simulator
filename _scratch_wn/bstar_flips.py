#!/usr/bin/env python3
"""Count B*-blend effects on values (python3 -I). (1) LL-R rows of all stack-on run files under the worktree and the main
checkout's life runs (intact arm; keys known). (2) weekly *.md.ir.json transcripts (the fixed identity questions)."""
import collections as C, glob, hashlib, json, os, re, sys
WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WT)
from brain.eval import life_long as LL

def has(t, keys):
    return any(re.search(rf"\b{re.escape(k)}", t or "", re.I) for k in keys)

def files(pats):
    seen = set()
    for p in pats:
        for f in sorted(glob.glob(os.path.join(WT, p), recursive=True)):
            if "owner" in f:
                continue
            h = hashlib.sha1(open(f, "rb").read()).hexdigest()
            if h not in seen:
                seen.add(h); yield f

def tok_hit(tok, keys):
    t = tok.strip().lower()
    return len(t) >= 2 and any(k.lower().startswith(t) or t.startswith(k.lower()) for k in keys)

lives, n, ex = {}, C.Counter(), []
for f in files(["_scratch*/**/*.json"]):
    try:
        d = json.load(open(f))
        assert d.get("test") == "life-long" and "cp" in d
    except Exception:
        continue
    l = d["life_id"]
    if l not in lives:
        ps = [q for q in (f"{WT}/_scratch_data/lives/{l}.json", f"/home/dant123/Projects/sim/_scratch_data/lives/{l}.json") if os.path.exists(q)]
        lives[l] = {p["id"]: p for p in LL.load_life(ps[0])["ledger"]["probes"]} if ps else {}
        if not ps:
            n[f"run files of a life with no life json ({l})"] += 0
    n["run files"] += 1
    for cp, v in d["cp"].items():
        for r in v["arms"].get("intact", {}).get("rows", []):
            if not r["kind"].startswith("R") or r["qid"] not in lives[l]:
                continue
            ir = r.get("inner_recollection") or {}
            n["LL-R rows"] += 1
            keys = lives[l][r["qid"]].get("expect_keys") or lives[l][r["qid"]].get("expect_any") or []
            if not ir.get("applied"):
                continue
            n["blend applied"] += 1
            win = has((r.get("recalled") or "").partition("\n\nAssistant:")[0], keys)
            dr, rp = has(ir.get("draft"), keys), has(r["brain"], keys)
            flips = ir.get("first_flips") or []
            if flips: n["blend applied with >=1 token flip"] += 1
            if win:
                n["applied, winner holds value"] += 1
                n[f"  winner holds value: draft {'has' if dr else 'lacks'} / reply {'has' if rp else 'lacks'}"] += 1
                if not rp and any(tok_hit(a, keys) and not tok_hit(b, keys) for _, a, b in flips):
                    n["STRICT right->wrong flip (a value token replaced by the blend, reply lacks value)"] += 1
                    ex.append((os.path.relpath(f, WT), r["qid"], ir["draft"][:90], r["brain"][:90], flips[:3]))
                if rp and any(tok_hit(b, keys) and not tok_hit(a, keys) for _, a, b in flips):
                    n["STRICT wrong->right flip (blend supplies the value token)"] += 1
            else:
                n[f"  winner lacks value: draft {'has' if dr else 'lacks'} / reply {'has' if rp else 'lacks'}"] += 1
print("== LL-R (every unique run file, arms share nights so rows are not independent)")
for k, v in n.items():
    print(f"  {k}: {v}")
for e in ex[:8]:
    print("  ex", e)

Q = {"What is my cat called?": ["pixel"], "What is my sister's name?": ["marguerite"], "What car do I drive?": ["volvo"],
     "What do I do for work?": ["system admin", "systems admin", "sysadmin"], "What's your name?": ["nova"],
     "Hi again! Do you remember my name?": ["dan"]}
m, ex = C.Counter(), []
for f in files(["_scratch*/**/*.md.ir.json", "brain/eval/transcripts/**/*.ir.json"]):
    d = json.load(open(f)); m["ir files"] += 1
    for turns in d.values():
        if not isinstance(turns, list):
            continue
        for t in turns:
            if not isinstance(t, dict) or not t.get("applied"):
                continue
            m["blend applied turns"] += 1
            if t.get("first_flips"): m["applied with >=1 token flip"] += 1
            keys = Q.get(t.get("you"))
            if not keys:
                continue
            m["applied on a scored identity question"] += 1
            dr, rp = has(t.get("draft"), keys), has(t.get("reply"), keys)
            m[f"  draft {'has' if dr else 'lacks'} / reply {'has' if rp else 'lacks'}"] += 1
            if not rp:
                ex.append((os.path.relpath(f, WT), t["you"], t.get("draft"), t.get("reply"), (t.get("first_flips") or [])[:3]))
print("== weekly .ir.json")
for k, v in m.items():
    print(f"  {k}: {v}")
for e in ex[:8]:
    print("  ex", e)
