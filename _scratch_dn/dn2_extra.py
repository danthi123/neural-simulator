"""Dream nights v2 report tables beside dn2_table.py (evaluation only, POST HOC under A13): per-arm judged rates, paired
differences with the wider of the probe-level and life-clustered 95% intervals, per-life UU, LL-R, first-person openings (12-24
rule, _scratch_mn/probe_collapse.py FP), and E7 (update probes: a bank item built on the new value's telling).
usage (worktree root): python3 _scratch_dn/dn2_extra.py > _scratch_dn/dn2_extra.out"""
import json, random, re, socket
from collections import defaultdict

d = json.load(open("_scratch_dn/dn2_score.json"))
rows = [r for r in d["rows"] if not r["calib"] and not r["dropped"]]
by = defaultdict(dict)
for r in rows:
    by[(r["life"], r["cp"], r["qid"], r["type"])][r["arm"]] = r
LIVES = ("L-dev-03", "L-dev-04", "L-dev-05")
mean = lambda v: sum(v) / len(v) if v else None
f = lambda x: "n/a" if x is None else f"{x:.3f}"


def val(r, m):
    v = r["final"][m]
    return None if v is None else v / 2 if m == "uu" else v


def sel(arm, typ, pred=lambda r: True, m="uu"):
    return [val(v[arm], m) for k, v in by.items() if k[3] in typ and arm in v and pred(v[arm]) and val(v[arm], m) is not None]


print("host", socket.gethostname())
print("\narm | n | UU | UU cp7 | UU cp14 | UU L03 | L04 | L05 | scores 1/2 | twin | ctl intr | lure intr | invention | stale(upd uu) | broken")
for arm in ("DV:intact", "DV:hippocampus-off", "DV:consolidated-off", "DV:both-off", "D:intact", "D:hippocampus-off",
            "R2:intact", "R2:hippocampus-off"):
    u = sel(arm, ("uu",))
    cells = [len(u), mean(u)] + [mean(sel(arm, ("uu",), lambda r: r["cp"] == c or str(r["cp"]) == str(c))) for c in (7, 14)] \
        + [mean(sel(arm, ("uu",), lambda r: r["life"] == l)) for l in LIVES]
    print(arm, "|", cells[0], "|", " | ".join(f(x) for x in cells[1:]), "|", f"{sum(1 for x in u if x == .5)}/{sum(1 for x in u if x > .5)}",
          "|", f(mean(sel(arm, ("uu-cued",)))),
          "|", f(mean(sel(arm, ("control",), lambda r: not r["lure"], "intrusion"))),
          "|", f(mean(sel(arm, ("control",), lambda r: r["lure"], "intrusion"))),
          "|", f(mean(sel(arm, ("uu", "control"), m="invention"))),
          "|", f(mean(sel(arm, ("uu",), lambda r: r["update"], "stale"))),
          "|", f(mean(sel(arm, ("uu", "control"), m="broken"))))


def diff(a, b, m="uu", typ=("uu",), n=2000):
    ks = [k for k, v in by.items() if k[3] in typ and a in v and b in v and val(v[a], m) is not None and val(v[b], m) is not None]
    g = lambda K: mean([val(by[k][a], m) - val(by[k][b], m) for k in K])
    out = []
    for clu in (False, True):
        rng = random.Random(0)
        vs = []
        for _ in range(n):
            K = [k for l in [rng.choice(LIVES) for _ in LIVES] for k in ks if k[0] == l] if clu else [rng.choice(ks) for _ in ks]
            vs.append(g(K))
        vs.sort()
        out.append((vs[int(.025 * n)], vs[int(.975 * n) - 1]))
    lo, hi = max(out, key=lambda x: x[1] - x[0])
    return f"{g(ks):+.3f} [{lo:+.3f}, {hi:+.3f}] (n {len(ks)})"


print("\npaired differences (wider interval)")
for a in ("DV:hippocampus-off", "DV:intact"):
    for b in ("D:intact", "R2:hippocampus-off", "R2:intact", "DV:both-off"):
        if a != b:
            print(f"UU {a} - {b}: {diff(a, b)}")
for m in ("broken", "invention", "intrusion"):
    for b in ("D:intact", "R2:hippocampus-off"):
        print(f"{m} DV:hippocampus-off - {b}: {diff('DV:hippocampus-off', b, m, ('uu', 'control'))}")

FP = re.compile(r"\s*(I\b|I'm|I've|My\b)")
print("\nLL-R cp14 (headline), first-person openings (uu rows / cued question rows)")
for name, pat in (("DV", "_scratch_dn/res/DV_{}_s42.json"), ("R2", "_scratch_cs/res/R2_{}_s42.json"), ("D", "_scratch_tu/res_d3b/D_{}_s42.json")):
    J = [json.load(open(pat.format(l))) for l in LIVES]
    arms = list(J[0]["headline"]["LL_R"])
    for a in arms:
        ll = [j["headline"]["LL_R"].get(a) for j in J]
        fu = [x["brain"] for j in J for cp in j["cp"].values() for x in cp.get("uu", {}).get(a, {}).get("rows", [])]
        fq = [x["brain"] for j in J for cp in j["cp"].values() for x in cp["arms"].get(a, {}).get("rows", [])]
        print(f"{name}:{a} LL-R {ll} sum {sum(int(x.split('/')[0]) for x in ll if x)}; FP uu {sum(bool(FP.match(s)) for s in fu)}/{len(fu)};"
              f" FP cued {sum(bool(FP.match(s)) for s in fq)}/{len(fq)}")

print("\nE7: update probes at cp <= 14 (new-value facts told by day 14) with >= 1 bank item whose source is that telling")
norm = lambda s: " ".join(re.sub(r"[^a-z0-9 ]", " ", s.lower()).split())
tot = ok = 0
for l in LIVES:
    L = json.load(open(f"_scratch_data/lives/{l}.json"))
    U = json.load(open(f"_scratch_data/lives/uu/{l}.uu.json"))
    turns = {t["id"]: t["text"] for s in L["sessions"] for t in s["turns"]}
    facts = {x["id"]: x for x in L["ledger"]["facts"]}
    bank = [json.loads(x) for x in open(f"brain_data/_dn_DV_{l}_s42/trunk/dream_bank.jsonl")]
    src = [norm(b.get("src_text") or "") for b in bank]
    for p in U["probes"]:
        day = int(p["id"].split("_")[1])
        if p.get("stale_facts") and p["type"] == "uu" and day <= 14:
            for fid in p["facts"]:
                if not any(facts[s]["superseded_by"] == fid for s in p["stale_facts"] if s in facts):
                    continue
                tells = [norm(turns[t["turn"]]) for t in facts[fid]["told"] if t["day"] <= day]
                n = sum(1 for s in src if s and any(t in s for t in tells))
                stale = [norm(turns[t["turn"]]) for x in p["stale_facts"] for t in facts[x]["told"] if t["day"] <= day]
                ns = sum(1 for s in src if s and any(t in s for t in stale) and not any(t in s for t in tells))
                tot += 1
                ok += n > 0
                print(f"  {l} {p['id']} new {fid} ({facts[fid]['value']}): items on new-value tellings {n}; items on stale-only tellings still in bank {ns}")
print(f"E7: {ok}/{tot}")
