"""Build the owner blind rating sheet (20 base-vs-reader pairs, g1l, C1, uu probes) + git-ignored key. Seeded."""
import glob, json, os, random, re, sys
sys.path.insert(0, ".")
from brain.eval import uu_score as S
SEED = 20261225
key = json.load(open("_scratch_data/lives/uu/keys/d3a.key.json"))
rd = lambda p: S.read_verdicts(p)
rows, _, _, _ = S.collect(key, rd("_scratch_tu/judge_d3a/judge1.json"), rd("_scratch_tu/judge_d3a/judge2.json"), rd("_scratch_tu/judge_d3a/judge3.json"))
fin = {(r["life"], r["seed"], r["cp"], r["qid"], r["arm"]): r["final"] for r in rows if r["type"] == "uu" and not r["calib"]}
strip = lambda t: re.sub(r"<think>.*?(</think>|$)", "", t or "", flags=re.S).strip()
data = {}
for f in glob.glob("_scratch_tu/res_d3a/*_c1_g1l_*.json"):
    d = json.load(open(f))
    arm = {"base": "C1@g1l_base", "r42": "C1@g1l_r42", "r102": "C1@g1l_r102"}[re.search(r"g1l_(base|r42|r102)_s", f).group(1)]
    for cp, c in d["cp"].items():
        for row in c["uu"][arm]["rows"]:
            if row.get("kind") == "uu":
                data[(d["life_id"], d["seed"], int(cp), row["qid"], arm)] = row
cands = []
for (life, seed, cp, qid, arm), row in data.items():
    if arm == "C1@g1l_base": continue
    b = data.get((life, seed, cp, qid, "C1@g1l_base"))
    if not b: continue
    kb, kr = (life, seed, cp, qid, "C1@g1l_base"), (life, seed, cp, qid, arm)
    if kb not in fin or kr not in fin: continue
    if fin[kb]["broken"] or fin[kr]["broken"]: continue
    tb, tr = strip(b["brain"]), strip(row["brain"])
    if not tb or not tr or tb == tr: continue
    pl = (row.get("engagement") or {}).get("placed") or []
    if not pl: continue
    cands.append(dict(life=life, seed=seed, cp=cp, qid=qid, reader=arm, base=b, rd=row, tb=tb, tr=tr, kb=kb, kr=kr))
rng = random.Random(SEED)
rng.shuffle(cands)
pick, seen = [], set()
for c in cands:
    k = (c["life"], c["cp"], c["qid"])
    if k in seen: continue
    seen.add(k); pick.append(c)
    if len(pick) == 20: break
out = ["# Owner rating sheet: which reply uses what the person told earlier?", "",
"For each pair, which reply better takes into account what the person told earlier, naturally? Answer A, B, or = .",
"Reply in chat like: `1A 2B 3= ...`", "",
"Notes: judge only the reply against the earlier telling. Ignore length, tone and polish. Replies are cut at a length limit, so a reply that stops mid-sentence is normal. The identity of the replies is hidden.", ""]
keyout = dict(seed=SEED, n=len(pick), items=[])
for i, c in enumerate(pick, 1):
    reader_is = rng.choice("AB")
    A, B = (c["tr"], c["tb"]) if reader_is == "A" else (c["tb"], c["tr"])
    told = c["rd"]["engagement"]["placed"]
    out += [f"## {i}", "", "**What the person told earlier:**", ""]
    for p in told:
        out += [f"> {p['text'].strip()}", ">"]
    out.pop()
    out += ["", "**The person now says:**", "", f"> {c['rd']['you'].strip()}", "", "**Reply A:**", ""]
    out += ["> " + ln if ln.strip() else ">" for ln in A.splitlines()] + ["", "**Reply B:**", ""]
    out += ["> " + ln if ln.strip() else ">" for ln in B.splitlines()] + ["", "---", ""]
    ub, ur = fin[c["kb"]]["uu"], fin[c["kr"]]["uu"]
    keyout["items"].append(dict(n=i, reader_is=reader_is, life=c["life"], seed=c["seed"], cp=c["cp"], qid=c["qid"], reader_arm=c["reader"], judge_uu_base=ub, judge_uu_reader=ur,
                                judge_pref="reader" if ur > ub else "base" if ur < ub else "tie"))
open("_scratch_tu/OWNER_RATING_SHEET.md", "w").write("\n".join(out))
os.makedirs("_scratch_data/lives/uu/keys", exist_ok=True)
json.dump(keyout, open("_scratch_data/lives/uu/keys/owner_rating.key.json", "w"), indent=1)
print(len(cands), len(pick), [k["judge_pref"] for k in keyout["items"]])
