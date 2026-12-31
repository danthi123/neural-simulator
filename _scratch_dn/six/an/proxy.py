"""Judge-free broken-reply proxy (definitions copied from _scratch_br/build.py feats). Usage: proxy.py <result.json>..."""
import json, re, sys, collections
FP = {"i","i'm","i've","i'd","i'll","im","my","me","we","we're","we've","our","mine"}
UV = re.compile(r"^(my |me and\b|we\b|we'(re|ve)\b|(i|i'm|i am|i've|i have|i was|i just|i got|i work|i start|i booked|i need|i want)\b)")
STANCE = re.compile(r"^(i'm (sorry|glad|sure|not sure|here|happy)|i am (sorry|not sure|here))\b")
def strip(t):
    t = t or ""; t2 = re.sub(r"<think>.*?(</think>|$)", "", t, flags=re.S).strip(); return t2
def feats(t):
    s = strip(t); low = s.replace("’","'").strip().lower().lstrip("\"'*( "); w = s.split()
    return dict(empty=not s, short=1 <= len(w) <= 2, uv=bool(UV.match(low) and not STANCE.match(low)), norm=" ".join(low.split()))
for f in sys.argv[1:]:
    d = json.load(open(f)); print("==", f.split("/")[-1], d.get("host"), "LL_R", d["headline"]["LL_R"])
    for cpk, c in d["cp"].items():
        for arm, a in (c.get("uu") or {}).items():
            rows = [r for r in a["rows"] if not r.get("report_only")]
            F = [feats(r["brain"]) for r in rows]; n = len(F)
            cnt = collections.Counter(x["norm"] for x in F)
            ident = sum(1 for x in F if cnt[x["norm"]] > 1) / max(n,1)
            br = sum(1 for x in F if x["empty"] or x["short"] or x["uv"]) / max(n,1)
            print(f"  cp{cpk:>2} {arm:17s} n={n:3d} proxy={br:.2f} empty={sum(x['empty'] for x in F)/n:.2f} uv={sum(x['uv'] for x in F)/n:.2f} ident={ident:.2f} top={cnt.most_common(1)[0]}")
