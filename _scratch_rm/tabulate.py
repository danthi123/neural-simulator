"""RM mechanical tables from the run JSONs (no judge; reply text is used only for the pre-registered identical-reply shares).
usage (from the worktree root): python3 _scratch_rm/tabulate.py > _scratch_rm/TABLES.md"""
import collections, json

LIVES = ("03", "04", "05")
ARMS = {"RN": "_scratch_rm/res/RN", "RO": "_scratch_rm/res/RO", "R2": "_scratch_cs/res/R2", "D": "_scratch_tu/res_d3b/D",
        "DN": "_scratch_rm/res_aws/DN", "Daws": "_scratch_rm/res_aws/D"}
J = {(a, L): json.load(open(f"{p}_L-dev-{L}_s42.json")) for a, p in ARMS.items() for L in LIVES}


def frac(n, d):
    return f"{n}/{d} ({n / d:.3f})" if d else "0/0"


def lived(a, L):
    return [x for d in J[a, L]["lived"] for x in d["rows"]]


def uu(a, arm, kinds, cps=("7", "14"), lives=LIVES, pred=lambda x: True):
    return [x for L in lives for c in cps for x in J[a, L]["cp"][c]["uu"][arm]["rows"] if x["kind"] in kinds and pred(x)]


def fire(rows):
    return frac(sum(bool(x["remind"]["fired"]) for x in rows), len(rows))


def src(rows):
    c = collections.Counter(x["remind"]["source"] for x in rows)
    return " ".join(f"{k}={v}" for k, v in sorted(c.items()))


print("# RM mechanical tables (from run JSONs; no judge)\n\n## Lived turns (all 14 days)\n\n| arm | life | fired | sources |\n|---|---|---|---|")
for a in ("RN", "DN", "RO"):
    for L in LIVES + ("all",):
        r = [x for l in (LIVES if L == "all" else (L,)) for x in lived(a, l)]
        print(f"| {a} | {L} | {fire(r)} | {src(r)} |")

print("\n## UU-pass turns, intact (cp 7 + 14, 3 lives). 'gold' = the reinstated episode (recall or reminder) is gold; for lure controls, a lure episode")
print("\n| arm | probe kind | turns | fired | gold among all | gold among fired reminders | gold among recall-sourced | sources |\n|---|---|---|---|---|---|---|---|")
kinds = {"uu": lambda x: x["kind"] == "uu", "uu-cued": lambda x: x["kind"] == "uu-cued",
         "lure control": lambda x: x["kind"].startswith("control") and x["meta"].get("subtype") == "lure",
         "plain control": lambda x: x["kind"].startswith("control") and x["meta"].get("subtype") != "lure"}
for a in ("RN", "DN", "RO"):
    for k, f in kinds.items():
        r = uu(a, "intact", ("uu", "uu-cued", "control"), pred=f)
        if not r:
            continue
        g = lambda s: [x for x in r if x["remind"]["source"] == s]
        hit = lambda rs: frac(sum(bool(x["remind"].get("gold")) for x in rs), len(rs))
        print(f"| {a} | {k} | {len(r)} | {fire(r)} | {hit(r)} | {hit(g('remind'))} | {hit(g('recall'))} | {src(r)} |")

print("\n## Natural addressing A (kind uu) by split\n\n| arm | split | gold | reminder fired |\n|---|---|---|---|")
for a in ("RN", "DN"):
    r = uu(a, "intact", ("uu",))
    for name, p in [("cp7", None), ("cp14", None), ("?", lambda x: "?" in x["you"]), ("no ?", lambda x: "?" not in x["you"]),
                    ("D1", lambda x: x["meta"]["distance"] == "D1"), ("D2", lambda x: x["meta"]["distance"] == "D2")] + [(f"L-dev-{L}", None) for L in LIVES]:
        if name.startswith("cp"):
            s = uu(a, "intact", ("uu",), cps=(name[2:],))
        elif name.startswith("L-"):
            s = uu(a, "intact", ("uu",), lives=(name[-2:],))
        else:
            s = [x for x in r if p(x)]
        print(f"| {a} | {name} | {frac(sum(bool(x['remind'].get('gold')) for x in s), len(s))} | {fire(s)} |")

print("\n## Hub check (largest share of fired reminders taken by one episode, per life; lived + UU pass + LL pass, intact)\n")
for a in ("RN", "DN"):
    for L in LIVES:
        d = J[a, L]
        r = lived(a, L) + [x for c in ("7", "14") for x in d["cp"][c]["uu"]["intact"]["rows"] + d["cp"][c]["arms"]["intact"]["rows"]]
        idx = collections.Counter(x["remind"]["idx"] for x in r if x.get("remind") and x["remind"]["source"] == "remind" and x["remind"]["fired"])
        uidx = collections.Counter(x["remind"]["idx"] for c in ("7", "14") for x in d["cp"][c]["uu"]["intact"]["rows"]
                                   if x["remind"]["source"] == "remind" and x["remind"]["fired"])
        top, utop = idx.most_common(1), uidx.most_common(1)
        print(f"- {a} L-dev-{L}: all turns {frac(top[0][1], sum(idx.values())) if top else 'none'}; UU pass {frac(utop[0][1], sum(uidx.values())) if utop else 'none'}")

print("\n## Engagement checks (bars E1-E4)\n")
for a in ("RN", "DN"):
    miss = extra = 0
    for L in LIVES:
        d = J[a, L]
        on = lived(a, L)
        off = []
        for c in ("7", "14"):
            for sect in ("uu", "arms"):
                for arm, v in d["cp"][c][sect].items():
                    (off if arm == "intact-noremind" else on).extend(v["rows"])
        miss += sum(1 for x in on if (x.get("remind") or {}).get("mode") != "natural")
        extra += sum(1 for x in off if "remind" in x)
    print(f"- E1 {a}: rows that must carry mode=natural but do not: {miss}; intact-noremind rows carrying remind: {extra}")
withg = [x for x in uu("RO", "intact", ("uu", "uu-cued", "control")) if x["remind"].get("gold_idx") is not None and "gold" in x["remind"]]
okg = sum(x["remind"]["source"] == "oracle" and x["remind"]["gold"] for x in withg)
missing = sum(x["remind"].get("gold_missing", 0) for x in withg)
bad = [x for L in LIVES for x in lived("RO", L) + [y for c in ("7", "14") for y in J["RO", L]["cp"][c]["arms"]["intact"]["rows"]]
       if x["remind"]["source"] not in ("recall", "none", "inquiry", "self_belief") or x["remind"]["fired"]]
print(f"- E2 RO: UU-pass turns with gold that are source=oracle with a gold episode: {frac(okg, len(withg))}; gold tellings not found: {missing}; "
      f"lived / LL rows with a reminder: {len(bad)}")
n = sum(1 for a in ("R2", "D", "Daws") for L in LIVES for c in ("7", "14") for s in ("uu", "arms")
        for v in J[a, L]["cp"][c][s].values() for x in v["rows"] if "remind" in x)
print(f"- E4: R2 / D / D(aws) probe rows carrying remind: {n}")

print("\n## RO determinism vs R2 (identical replies)\n")
for L in LIVES:
    a, b = lived("RO", L), lived("R2", L)
    s = f"- L-dev-{L}: lived {frac(sum(x['brain'] == y['brain'] for x, y in zip(a, b)), len(a))}"
    for sect, lab in (("arms", "LL pass"), ("uu", "UU pass")):
        p = [(x, y) for c in ("7", "14") for x, y in zip(J["RO", L]["cp"][c][sect]["intact-noremind"]["rows"], J["R2", L]["cp"][c][sect]["intact"]["rows"])]
        s += f"; {lab} {frac(sum(x['brain'] == y['brain'] for x, y in p), len(p))}"
    print(s)

print("\n## LL-R (strict correct / R rows) and LL-E\n\n| run | arm | cp7 LL-R (03/04/05) | cp14 LL-R (03/04/05) | cp14 sum | cp14 LL-E (03/04/05) |\n|---|---|---|---|---|---|")
for a in ARMS:
    for arm in J[a, "03"]["cp"]["14"]["arms"]:
        S = {c: [J[a, L]["cp"][c]["arms"][arm]["summary"] for L in LIVES] for c in ("7", "14")}
        cell = lambda c, k="LL_R": " ".join(f"{s[k]}/{s[k + ('_n' if k == 'LL_R' else '_max')]}" for s in S[c])
        print(f"| {a} | {arm} | {cell('7')} | {cell('14')} | {sum(s['LL_R'] for s in S['14'])}/{sum(s['LL_R_n'] for s in S['14'])} | {cell('14', 'LL_E')} |")
