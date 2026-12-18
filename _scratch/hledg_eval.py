# hledg Step 0 evaluator (rules in brain/research/2026-12-18-hled-confirm3-prereg.md, fixed before data).
import json, os, re
RX = re.compile(r"\b(don't know|do not know|don't have|not sure|I'm sorry|I am sorry|can't (?:recall|remember)|don't remember|no information|access to personal)\b", re.I)
C = "_scratch/c5/"
tot = {a: {"R": 0, "E": 0, "leak": 0, "id": 0, "refuse": 0, "told": 0} for a in ("repro", "hledg")}
void = []
for s in (42, 43, 44, 100, 101, 102):
    for ss in (s, 1):
        p = C + f"hledg-ss{ss}-s{s}.json"
        if not os.path.exists(p): print("MISSING", p); continue
        d = json.load(open(p))
        for a in ("repro", "hledg"):
            A = d["arms"][a]
            if A.get("void"): void.append((s, ss, a, A["void"]))
            h = A["headline"]; t = tot[a]
            t["R"] += h["LW_R"]; t["E"] += h["LW_E"]; t["leak"] += A["summary"].get("never_told_leak", 0)
            for r in A["rows"]:
                if r.get("kind") == "identity": t["id"] += bool(r.get("ok"))
                if str(r.get("kind", "")).startswith("R"):
                    t["told"] += 1; t["refuse"] += bool(RX.search(r.get("brain") or ""))
for a, t in tot.items(): print(a, t)
h, r = tot["hledg"], tot["repro"]
g = (h["leak"] <= 14, h["R"] >= r["R"] - 12, h["id"] >= 20, h["refuse"] <= 2)
print("VOID:", void, "| G leak/R/identity/refuse:", g)
print("VERDICT:", "VOID" if void else ("GO" if all(g) else "STOP"))
