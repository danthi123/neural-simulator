"""Score the owner's blind ratings. Usage: python _scratch_tu/score_owner_rating.py "1A 2B 3= ..." [--key path]
Prints reader-preferred rate (ties excluded and as half), two-sided sign-test p, and agreement with the Claude judges on the same items."""
import json, re, sys
from math import comb
args = sys.argv[1:]
keyp = "_scratch_data/lives/uu/keys/owner_rating.key.json"
if "--key" in args:
    i = args.index("--key"); keyp = args[i + 1]; del args[i:i + 2]
ans = {int(n): a for n, a in re.findall(r"(\d+)\s*([ABab=])", " ".join(args))}
key = json.load(open(keyp))
by = {it["n"]: it for it in key["items"]}
own = {}
for n, a in ans.items():
    if n not in by: continue
    a = a.upper()
    own[n] = "tie" if a == "=" else ("reader" if a == by[n]["reader_is"] else "base")
r = sum(v == "reader" for v in own.values()); b = sum(v == "base" for v in own.values()); t = sum(v == "tie" for v in own.values())
n = r + b
p = min(1.0, 2 * sum(comb(n, k) for k in range(0, min(r, b) + 1)) / 2 ** n) if n else float("nan")
print(f"rated {len(own)}/{len(by)}: reader {r}, base {b}, tie {t}")
if n: print(f"reader-preferred rate (ties excluded): {r}/{n} = {r/n:.2f}; with ties as half: {(r+t/2)/len(own):.2f}; sign test two-sided p = {p:.4f}")
jd = [by[k]["judge_pref"] for k in own]
jr = sum(x == "reader" for x in jd); jb = sum(x == "base" for x in jd)
print(f"Claude judges on the same items: reader {jr}, base {jb}, tie {len(jd)-jr-jb}")
both = [k for k in own if own[k] != "tie" and by[k]["judge_pref"] != "tie"]
ag = sum(own[k] == by[k]["judge_pref"] for k in both)
print(f"agreement where both decided: {ag}/{len(both)}" + (f" = {ag/len(both):.2f}" if both else ""))
allag = sum(own[k] == by[k]["judge_pref"] for k in own)
print(f"exact agreement incl. ties: {allag}/{len(own)}")
print("disagreements (item: owner vs judges):", [(k, own[k], by[k]["judge_pref"]) for k in own if own[k] != by[k]["judge_pref"]])
