# Capability: Lifelong learning
# Record: _scratch_tu/D2_BARS.md (reader training data); _scratch_tu/pilot/CHECK.md (81 weak items)
# Expected-fail: none (data filter; no brain/ change)
"""pilot_v1 -> pilot_v2_train.jsonl + pilot_v2_dev.jsonl.
1. The 81 CHECK.md 'weak' items (informed shares no content word with the facts) were each read by Claude (12-25): kept when the fact
   clearly shapes the reply in substance (72 kept, flagged weak_kept=true), dropped when it does not or when the 'informed' field is a
   third-person description of a reply ('Suggests ...') instead of a reply (9, listed in DROP below).
2. All of sheet 02 is dropped (its informed/generic fields are third-person summaries, not replies) and a regex drops any other description.
3. 10% of PERSONAS (not items; sha256 of persona_id, seed 'tu-d2') -> pilot-dev for early stopping; the rest -> train.
   python3 -I _scratch_tu/pilot/filter_v2.py"""
import hashlib, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
WEAK = set(re.findall(r's\d\d_\d\d', open(os.path.join(HERE, "CHECK.md")).read().split("Known weakness")[1].split("These need")[0]))
# read by Claude 2026-12-25; reason in brackets
DROP = {"s01_53": "informed is a generic small-business reply", "s03_24": "fact (PE teacher) unused", "s03_48": "roommate names unused, generic",
        "s02_00": "informed is a description", "s02_10": "informed is a description", "s02_48": "informed is a description",
        "s10_00": "informed is a description", "s10_25": "balcony garden unused, generic", "s10_55": "beach-walk fact unused"}
DESC = re.compile(r"^(Suggests|Gives|Mentions|Recommends|Advises|Offers|Explains|Points|Acknowledges|Recognises|Lists|Proposes|Notes|Says|Warns|Reminds|Encourages)\b")

items = [json.loads(l) for l in open(os.path.join(HERE, "pilot_v1.jsonl"))]
assert len(WEAK) == 81 and set(DROP) <= WEAK | {i["item_id"] for i in items}
keep, dropped = [], {}
for d in items:
    if d["item_id"] in DROP:
        dropped[d["item_id"]] = DROP[d["item_id"]]
    elif d["item_id"].startswith("s02_") or DESC.match(d["informed"]) or DESC.match(d["generic"]) or DESC.match(d["lure_reply"]):
        # sheet 02's informed/generic fields are third-person summaries of a reply ('Suggests ...', 'Starts with ...'), not replies
        dropped[d["item_id"]] = "description instead of reply (sheet 02 or regex)"
    else:
        d["weak_kept"] = d["item_id"] in WEAK
        keep.append(d)
pers = sorted({d["persona_id"] for d in keep})
key = lambda p: hashlib.sha256(("tu-d2|" + p).encode()).hexdigest()
dev_p = set(sorted(pers, key=key)[:max(1, round(0.1 * len(pers)))])
tr = [d for d in keep if d["persona_id"] not in dev_p]
dv = [d for d in keep if d["persona_id"] in dev_p]
for name, rows in (("pilot_v2_train.jsonl", tr), ("pilot_v2_dev.jsonl", dv)):
    with open(os.path.join(HERE, name), "w") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in rows))
print(f"v1 {len(items)} -> kept {len(keep)} (weak_kept {sum(d['weak_kept'] for d in keep)}), dropped {len(dropped)}: {dropped}")
print(f"personas {len(pers)}: dev {len(dev_p)} ({len(dv)} items), train {len(pers) - len(dev_p)} ({len(tr)} items)")
print("dev personas:", sorted(dev_p))
