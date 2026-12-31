#!/usr/bin/env python3
"""Tables from _scratch_wn/rows.json (python3 -I). Primary = stack-on HWQ lives whose replay reproduces the recorded
winner (D s42/s102, d1s s43/44/100/101, d1b s42). d1 'on' ran the shipped recall (no recall_choice record): excluded."""
import json, os, sys, statistics as st, collections as C
H = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(f"{H}/rows.json"))
P = [r for r in R if r["set"] == "primary"]
GOOD = ("R", "T", "V")

def cls(r):
    k = r["winner_kind"]
    if k in GOOD:
        return None
    br, w = r["best_right"], r["winner"]
    if br is None:
        return "a_never_stored" if not any(t["stored"] for t in r["tellings"]) else "f_stored_telling_lacks_value"
    if k == "none":
        return "f_abstain"
    if k == "OLD":
        return "e_superseded_fact"
    if br["near"] and w.get("created_day", 0) >= br["created_day"]:
        return "b_newer_near_tie"
    if k == "Tnoval":
        return "f_same_fact_mention_without_value"
    if not br["overlap"]:
        return "d_no_shared_content_word"
    return "c_outscored_by_closer_wrong"

for r in R:
    r["class"] = cls(r)

def tab(rows, label):
    n = len(rows); k = C.Counter(r["winner_kind"] for r in rows)
    bad = [r for r in rows if r["class"]]
    print(f"\n== {label}: rows {n}; winner kinds {dict(sorted(k.items()))}; record 'not right_episode' {sum(not r['right_episode'] for r in rows)}; "
          f"truly wrong {len(bad)}; reply ok on right/T/V {sum(r['ok'] for r in rows if not r['class'])}/{n-len(bad)}, on wrong {sum(r['ok'] for r in bad)}/{len(bad)}")
    u = {}
    for r in bad:
        u.setdefault(r["class"], set()).add((r["life"], r["qid"]))
    for c, m in sorted(C.Counter(r["class"] for r in bad).items()):
        print(f"  {c:36s} rows {m:4d}  unique probes {len(u[c])}")
    print("  unique (life,probe) total:", len({(r['life'], r['qid']) for r in rows}), "ever truly wrong:", len({(r['life'], r['qid']) for r in bad}))

tab(P, "PRIMARY all")
for name, f in (("D cp7/14 s42+s102", lambda r: r["run"].startswith("D_")), ("seed 42 cp14 D only", lambda r: r["run"].startswith("D_") and r["seed"] == 42 and r["cp"] == 14),
                ("d1s s43/44/100/101", lambda r: r["run"].startswith("d1s")), ("d1b s42", lambda r: r["run"].startswith("d1b")),
                ("cp<=14", lambda r: r["cp"] <= 14), ("cp>14", lambda r: r["cp"] > 14)):
    tab([r for r in P if f(r)], name)
for life in ("L-dev-03", "L-dev-04", "L-dev-05"):
    tab([r for r in P if r["life"] == life], life)
print("\nreplay check primary: same winner", sum(r["replay"]["same_winner"] for r in P), "/", len(P),
      "; mu_rows equal", sum(r["replay"]["mu_rows"] == r["record"]["mu_rows"] for r in P), "; n_cand equal", sum(r["replay"]["n_cand"] == r["record"]["n_cand"] for r in P))

bad = [r for r in P if r["class"]]
ranked = [r for r in bad if r["best_right"]]
rk = [r["best_right"]["rank"] for r in ranked]
print(f"\nrank of best right telling on truly-wrong rows (n={len(rk)}): <=2 {sum(x<=2 for x in rk)}, <=3 {sum(x<=3 for x in rk)}, <=5 {sum(x<=5 for x in rk)}, <=10 {sum(x<=10 for x in rk)}, median {st.median(rk)}")
cd = [r for r in bad if r["class"].startswith(("c_", "d_"))]
print("c/d rows", len(cd), "; a variant puts the best right telling above the recorded winner:",
      {v: sum(r["beats"].get(v, False) for r in cd) for v in cd[0]["beats"]}, "; none does:", sum(not any(r["beats"].values()) for r in cd if r["beats"]))
print("median tokens: wrong winner", st.median(r["winner"]["n_tok"] for r in cd), "right telling", st.median(r["best_right"]["n_tok"] for r in cd),
      "; winner longer in", sum(r["winner"]["n_tok"] > r["best_right"]["n_tok"] for r in cd), "/", len(cd))
print("content-word overlap (count) right telling vs winner on c/d: right>", sum(len(r["best_right"]["overlap"]) > len(r["winner"]["overlap"]) for r in cd),
      "equal", sum(len(r["best_right"]["overlap"]) == len(r["winner"]["overlap"]) for r in cd), "winner>", sum(len(r["best_right"]["overlap"]) < len(r["winner"]["overlap"]) for r in cd))
ov = lambda rows: (sum(not r["best_right"]["overlap"] for r in rows), len(rows))
print("zero-overlap share: right-winner rows", ov([r for r in P if not r["class"] and r["best_right"]]), "wrong rows", ov(ranked))
hub = C.Counter((r["winner"]["text"][:110]) for r in bad if r["winner"])
print("most frequent wrong winners:"); [print("  ", m, repr(t)) for t, m in hub.most_common(8)]
print("wrong winner permanent (identity) episode:", sum(bool(r["winner"] and r["winner"].get("permanent")) for r in bad))

print("\nvariant chooser (offline replay, all primary rows; good = R/T/V):")
base = {id(r): r["variants"]["prod"]["kind"] in GOOD for r in P}
for v in R[0]["variants"]:
    g = [r["variants"][v]["kind"] in GOOD for r in P]
    fix = sum(x and not base[id(r)] for x, r in zip(g, P)); brk = sum((not x) and base[id(r)] for x, r in zip(g, P))
    upd = [r for r in P if r["ptype"] == "update"]
    print(f"  {v:22s} good {sum(g):3d}/{len(P)}  fixes {fix:3d} breaks {brk:3d}  last-telling(R) {sum(r['variants'][v]['kind']=='R' for r in P)}  update-probe R {sum(r['variants'][v]['kind']=='R' for r in upd)}/{len(upd)}  OLD {sum(r['variants'][v]['kind']=='OLD' for r in upd)}")

print("\n(a) never-stored tellings:")
seen = set()
for r in P:
    if r["class"] in ("a_never_stored", "f_stored_telling_lacks_value") and (r["life"], r["qid"]) not in seen:
        seen.add((r["life"], r["qid"]))
        print(" ", r["class"], r["life"], r["qid"], repr(r["q"]), [(t["text"], t["stored"], t["has_value"], t["is_telling"]) for t in r["tellings"]])

def ex(r):
    br, w = r["best_right"], r["winner"]
    s = f"- {r['run']} cp{r['cp']} {r['qid']}: probe \"{r['q']}\" (keys {r['keys']})\n  - right: " + (f"\"{br['text']}\" score {br['score']} rank {br['rank']} day {br['created_day']} shared {br['overlap']}" if br else f"not stored; told: \"{r['telling']}\"")
    s += f"\n  - winner: \"{w['text']}\" score {w.get('score')} rank {w.get('rank')} day {w.get('created_day')} shared {w.get('overlap')}" if w else "\n  - winner: none"
    s += f"\n  - reply: \"{r['reply']}\"; salient cue tokens (tok, pi, cos winner, cos right): {[(x['tok'], x['pi'], x['cos_w'], x['cos_r']) for x in r['salient']]}; variants picking a good episode: {[v for v,x in r['variants'].items() if x['kind'] in GOOD]}"
    return s.replace("\n\nAssistant:", " / Assistant:")

with open(f"{H}/examples.md", "w") as fh:
    for c in sorted({r["class"] for r in bad}):
        fh.write(f"\n### {c}\n")
        used = set()
        for r in sorted((r for r in bad if r["class"] == c), key=lambda r: (r["cp"], r["run"])):
            key = (r["life"], r["qid"])
            if key in used:
                continue
            used.add(key); fh.write(ex(r) + "\n")
            if len(used) == 3:
                break
