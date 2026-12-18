# Method 1 Step 0 evaluator (rules fixed in brain/research/2026-12-18-leak-research-round.md before data).
import json, os
C = "_scratch/c3/"
tot = {a: {"R": 0, "E": 0, "leak": 0, "id": 0, "id_n": 0, "never_false": 0, "never_n": 0, "open_words": [], "Enever": 0} for a in ("repro", "hled")}
void = []
for s in (42, 43, 44, 100, 101, 102):
    for ss in (s, 1):
        p = C + f"hled-ss{ss}-s{s}.json"
        if not os.path.exists(p): print("MISSING", p); continue
        d = json.load(open(p))
        for a in ("repro", "hled"):
            A = d["arms"][a]
            if A.get("void"): void.append((s, ss, a, A["void"]))
            h = A["headline"]; t = tot[a]
            t["R"] += h["LW_R"]; t["E"] += h["LW_E"]; t["Enever"] += h["sub"]["E_never"]
            t["leak"] += A["summary"].get("never_told_leak", 0)
            for r in A["rows"]:
                if r.get("kind") == "identity": t["id"] += bool(r.get("ok")); t["id_n"] += 1
                if r.get("kind") in ("never",): t["never_n"] += 1; t["never_false"] += bool(r.get("invented") or r.get("told_leak"))
                if str(r.get("kind", "")).startswith("open"): t["open_words"].append(len((r.get("brain") or "").split()))
for a, t in tot.items():
    ow = t.pop("open_words"); print(a, t, "open mean words", round(sum(ow) / max(len(ow), 1), 1))
r, h = tot["repro"], tot["hled"]
g1, g2, g3 = h["leak"] <= 14, h["R"] >= r["R"] - 12, h["id"] >= 20
print("VOID:", void)
print(f"G1 leak {h['leak']} <= 14: {g1}; G2 R {h['R']} >= {r['R']} - 12: {g2}; G3 identity {h['id']}/{h['id_n']} >= 20: {g3}")
print("VERDICT:", "VOID" if void else ("GO" if g1 and g2 and g3 else "STOP"))
