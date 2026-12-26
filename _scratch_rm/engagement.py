"""RM engagement / mechanical read-outs from run JSONs (no judge; no reply text is read). Usage: python engagement.py <run.json>..."""
import collections, json, sys


def summ(rows):
    c = collections.Counter()
    for r in rows:
        m = r.get("remind")
        if m is None:
            c["no_key"] += 1
            continue
        c[f"src_{m['source']}"] += 1
        c["fired"] += bool(m["fired"])
        if "gold" in m:
            c["gold_known"] += 1
            c["gold_hit"] += bool(m["gold"])
            c["gold_missing_any"] += m.get("gold_missing", 0) > 0
    return dict(c)


for p in sys.argv[1:]:
    r = json.load(open(p))
    print(f"== {p}  host {r.get('host')} gpu {r['provenance'].get('gpu_name')} commit {str(r['provenance'].get('code_commit'))[:9]}"
          f"  remind {r.get('remind_every_turn')}")
    lived = [x for d in r["lived"] for x in d["rows"]]
    print("  lived:", summ(lived))
    for cp, rec in r["cp"].items():
        for a, v in rec["arms"].items():
            print(f"  cp {cp} {a:16s} LL-pass:", summ(v["rows"]))
        for a, v in rec.get("uu", {}).items():
            by = collections.defaultdict(list)
            for x in v["rows"]:
                by[x["kind"]].append(x)
            print(f"  cp {cp} {a:16s} UU-pass:", {k: summ(rs) for k, rs in by.items()})
        idx = collections.Counter(x["remind"]["idx"] for v in rec.get("uu", {}).values() for x in v["rows"]
                                  if x.get("remind") and x["remind"]["fired"])
        if idx:
            print(f"  cp {cp} hub check (UU reminders by episode idx, top 3):", idx.most_common(3))
