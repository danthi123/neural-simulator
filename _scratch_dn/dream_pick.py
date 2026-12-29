"""Pick 20 bank dreams for the hand read (risk R2), deterministically: 12 G1 (spread evenly over the night's G1 items), 4 self,
4 G2 (evenly). usage: python3 _scratch_dn/dream_pick.py <home>/dream_night<N>.json [more records ...]"""
import json, sys

items = []
for p in sys.argv[1:]:
    r = json.load(open(p))
    for d in r["dreams"]:
        items.append({**d, "night": r["night"]})


def spread(xs, k):
    if len(xs) <= k:
        return xs
    return [xs[round(i * (len(xs) - 1) / (k - 1))] for i in range(k)]


pick = spread([d for d in items if d["kind"] == "g1"], 12) + spread([d for d in items if d["kind"] == "self"], 4) + \
    spread([d for d in items if d["kind"] == "g2"], 4)
for i, d in enumerate(pick, 1):
    print(f"### {i}. night {d['night']} {d['kind']}" + (f" (uncued {d['uncued']})" if d.get("uncued") is not None else "")
          + f" KL_tf {d['kl_tf']}")
    if d.get("src_text"):
        print(f"- source: {d['src_text']}")
    if d.get("nb_text"):
        print(f"- neighbour: {d['nb_text']}")
    print(f"- dream (user turn): {d['dream']}")
    print(f"- teacher reply: {d['reply']}\n")
