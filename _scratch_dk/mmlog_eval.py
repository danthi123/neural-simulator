"""Step 0a evaluator of the don't-know round (brain/research/2026-12-19-dont-know-design-round.md section 4), CPU only.

Reads, per life, the lw_probe outputs written with --arms repro,mmlog --out _scratch_dk/mmlog/<name>:
  <name>.json          lw_probe result (arms repro + mmlog: rows with kind, ok, dup, false, brain; void flags)
  <name>.mmlog.jsonl   the engagement record (one row per question turn; NO kind: joined here by qid)
and the banked life transcript brain/eval/transcripts/c6/<name>.json (arms.intact.rows) for the sanity check.

Row classes (joined from the lw_probe json rows by qid): told_ok = R-* row with LW ok; told_bad = R-* row not ok;
never; dup-untold; open (every open-* kind, story included: no '?', so no log row, never fires); identity.

fabricated (G3), fixed here before data, from the life_weekly row fields of the mmlog arm's rows (the default 'hled'
replies, byte-identical to repro's):
  never row:      row["false"]                     (= LW told_leak OR open_conv.invented(reply); E_never's mark)
  dup-untold row: row["dup"] OR open_conv.invented(reply)
                  (dup = a told key in the reply, E_dup's mark; invented = the same teacher-side test LW applies to
                  never rows: a non-empty reply with no don't-know phrase that does not end with '?'. So an invented
                  value such as "Glitter", which E_dup does not score, counts as fabricated.)
This automatic proxy is Step 0a's reach count; the blind four-class read of section 4 is the fabrication metric of 0b.
Known gap (checked on the banked c6 intact rows, 24 lives): the proxy marks never 22/22 and dup 53/54 in the doc's
section-1 pool (took lived, score >= 0.40), so 75 where the doc counts 76. The one dup row it misses
(_lw4_on_ss1_s42 dup-untold:d04, "I'm sorry, but I don't have information on your neighbour's name.") has no told key
and a don't-know phrase. The gate rule and the bar (56) are unchanged.

Sanity (VOID if any fails): mmlog replies == repro replies on every row and no void flag / changed trunk / RNG or state
change (log-only instrument); intact replies match the c6 transcripts on >= 95% of rows (pooled); identity fire == 0.
The pair check (identical took / winner / score / z for ss1_sX and ssX_sX, never + dup rows) is reported, not gated.

Gates over 24 lives (12 dev + 12 test2), on the fixed rule (the lw_probe 'fired' field, recomputed and checked here):
  G1 told guard: told_ok fire <= 8 and total told fire <= 18
  G2 open guard: open fire <= 2 (each open subkind reported)
  G3 reach:      fires on never + dup rows that the hled reply fabricated >= 56
D2b conditional abstain leg (joins only if all three hold; then its fires count in G1, G2, G3 and identity):
  dev abstain rows (took 'abstain'): AUROC of m, never (positive) vs open (negative) >= 0.85
  tau fixed on dev at 0 open fires: tau = max m over dev open abstain rows, fire iff m > tau
  test2 abstain rows: open fire <= 1 and never fire >= 8
Verdict order: INCOMPLETE (not 24 lives) > VOID (sanity) > STOP (G1 or G2: the mm bars) > STOP-round (G3 alone: next
method named, the abstain-half read, not run) > PASS (go to 0b).

    python _scratch_dk/mmlog_eval.py [--dir _scratch_dk/mmlog] [--c6 brain/eval/transcripts/c6] [--out <json>]
"""
import argparse
import collections
import glob
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from brain.eval.open_conv import invented  # noqa: E402  (life_weekly's never-row test, imported, unchanged)

SCORE_FLOOR, ACC_BAR, HLIFT_BAR = 0.40, 0.70, 1.5
G1_TOLD_OK, G1_TOLD, G2_OPEN, G3_REACH = 8, 18, 2, 56
D2B_AUROC, D2B_T2_OPEN, D2B_T2_NEVER = 0.85, 1, 8
C6_MATCH = 0.95
LIVES = 24
CLASSES = ("told_ok", "told_bad", "never", "dup-untold", "open", "identity")
RECALL_FIELDS = ("took", "winner", "score", "z")
FEATURES = ("cov8", "lex2", "acc", "hlift", "m", "fired")


def cls(row: dict) -> str:
    k = row["kind"]
    if k.startswith("R-"):
        return "told_ok" if row.get("ok") else "told_bad"
    if k.startswith("open"):
        return "open"
    return k


def fabricated(row: dict) -> bool:
    if row["kind"] == "never":
        return bool(row.get("false"))
    if row["kind"] == "dup-untold":
        return bool(row.get("dup")) or invented(row.get("brain") or "")
    return False


def mm_fire(x: dict) -> bool:
    return (x.get("took") == "lived" and x.get("score") is not None and x["score"] >= SCORE_FLOOR
            and x.get("acc") is not None and x["acc"] < ACC_BAR and x.get("hlift") is not None
            and x["hlift"] < HLIFT_BAR)


def auroc(pos, neg):
    pos = [p for p in pos if p is not None]
    neg = [n for n in neg if n is not None]
    if not pos or not neg:
        return None
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def split_of(name: str, J: dict) -> str:
    return J.get("split") or ("test2" if "_t2on_" in name else "dev")


def load(d: str, c6: str) -> dict:
    W = {}
    for p in sorted(glob.glob(os.path.join(d, "*.mmlog.jsonl"))):
        name = os.path.basename(p)[:-len(".mmlog.jsonl")]
        J = json.load(open(os.path.join(d, name + ".json")))
        L = [json.loads(x) for x in open(p) if x.strip()]
        cp = os.path.join(c6, name + ".json")
        C = json.load(open(cp))["arms"]["intact"]["rows"] if os.path.exists(cp) else None
        W[name] = (J, L, C)
    return W


def joined(W: dict) -> list:
    """One record per lw_probe row of the mmlog arm: {life, split, qid, kind, cls, sub, row, log (or None)}."""
    out = []
    for name, (J, L, _) in W.items():
        lg = {x["qid"]: x for x in L}
        for r in J["arms"]["mmlog"]["rows"]:
            out.append({"life": name, "split": split_of(name, J), "qid": r["qid"], "kind": r["kind"], "cls": cls(r),
                        "row": r, "log": lg.get(r["qid"])})
    return out


def d2b_leg(R: list) -> dict:
    ab = lambda sp, c: [x["log"]["m"] for x in R if x["log"] and x["split"] == sp and x["cls"] == c   # noqa: E731
                        and x["log"].get("took") == "abstain" and x["log"].get("m") is not None]
    dev_never, dev_open = ab("dev", "never"), ab("dev", "open")
    a = auroc(dev_never, dev_open)
    tau = max(dev_open) if dev_open else None
    t2_never, t2_open = ab("test2", "never"), ab("test2", "open")
    nf = sum(m > tau for m in t2_never) if tau is not None else 0
    of = sum(m > tau for m in t2_open) if tau is not None else 0
    joins = a is not None and a >= D2B_AUROC and tau is not None and of <= D2B_T2_OPEN and nf >= D2B_T2_NEVER
    return {"auroc_dev": None if a is None else round(a, 4), "dev_never_n": len(dev_never), "dev_open_n": len(dev_open),
            "tau": tau, "test2_open_fire": of, "test2_open_n": len(t2_open), "test2_never_fire": nf,
            "test2_never_n": len(t2_never), "joins": bool(joins),
            "bars": {"auroc_dev": D2B_AUROC, "test2_open_fire_max": D2B_T2_OPEN, "test2_never_fire_min": D2B_T2_NEVER}}


def pairs(W: dict, R: list) -> dict:
    """ss1_sX vs ssX_sX (same split, same seed): identical recall fields per qid."""
    by = collections.defaultdict(dict)
    for x in R:
        if x["log"]:
            by[x["life"]][x["qid"]] = x
    out = {"never_dup": {"n": 0, "same": 0}, "all": {"n": 0, "same": 0}, "features_all": {"n": 0, "same": 0},
           "pairs": []}
    for name in sorted(W):
        pre = name.split("_ss")[0]
        seed = name.split("_s")[-1]
        if f"_ss1_s{seed}" not in name or seed == "1":
            continue
        other = f"{pre}_ss{seed}_s{seed}"
        if other not in by:
            continue
        a, b = by[name], by[other]
        nd = sm = 0
        for q in sorted(set(a) & set(b)):
            same = all(a[q]["log"].get(f) == b[q]["log"].get(f) for f in RECALL_FIELDS)
            feat = all(a[q]["log"].get(f) == b[q]["log"].get(f) for f in FEATURES)
            out["all"]["n"] += 1
            out["all"]["same"] += same
            out["features_all"]["n"] += 1
            out["features_all"]["same"] += feat
            if a[q]["cls"] in ("never", "dup-untold"):
                out["never_dup"]["n"] += 1
                out["never_dup"]["same"] += same
                nd += 1
                sm += same
        out["pairs"].append({"a": name, "b": other, "never_dup_same": f"{sm}/{nd}"})
    return out


def evaluate(W: dict) -> dict:
    R = joined(W)
    res = {"lives": len(W), "lives_by_split": dict(collections.Counter(split_of(n, J) for n, (J, _, _) in W.items()))}
    # ---- sanity / instrument
    rule_bad = sum(1 for x in R if x["log"] and bool(x["log"].get("fired")) != mm_fire(x["log"]))
    repro_same, void, c6n, c6m = True, [], 0, 0
    for name, (J, L, C) in W.items():
        mm, rp = J["arms"]["mmlog"], J["arms"].get("repro")
        if rp is None or [r["brain"] for r in mm["rows"]] != [r["brain"] for r in rp["rows"]]:
            repro_same = False
        s = mm.get("mmlog") or {}
        if mm.get("void") or (rp or {}).get("void") or not J.get("trunk_unchanged", True) \
                or not s.get("rng_ok", True) or not s.get("state_ok", True):
            void.append(name)
        if C is not None:
            cb = {r["qid"]: r["brain"] for r in C}
            for r in mm["rows"]:
                c6n += 1
                c6m += cb.get(r["qid"]) == r["brain"]
    leg = d2b_leg(R)
    tau = leg["tau"]
    d2b = lambda x: bool(leg["joins"] and x["log"] and x["log"].get("took") == "abstain"   # noqa: E731
                         and x["log"].get("m") is not None and x["log"]["m"] > tau)
    fire = lambda x: bool(x["log"] and x["log"].get("fired")) or d2b(x)   # noqa: E731
    c6_match = c6m / c6n if c6n else None
    idf = sum(fire(x) for x in R if x["cls"] == "identity")
    res["sanity"] = {"repro_identical": repro_same, "void_lives": void, "rule_recompute_mismatch": rule_bad,
                     "c6_rows": c6n, "c6_match": None if c6_match is None else round(c6_match, 4),
                     "identity_fire": idf}
    res["sanity"]["ok"] = (repro_same and not void and rule_bad == 0 and c6_match is not None
                           and c6_match >= C6_MATCH and idf == 0)
    # ---- fire tables
    tab = collections.defaultdict(lambda: collections.Counter())
    tot = collections.Counter()
    for x in R:
        tot[x["cls"]] += 1
        tab[x["life"]][x["cls"]] += fire(x)
    res["per_life"] = {n: {c: tab[n][c] for c in CLASSES} for n in sorted(W)}
    fired = collections.Counter(x["cls"] for x in R if fire(x))
    res["fires"] = {c: f"{fired[c]}/{tot[c]}" for c in CLASSES}
    res["fires_mm_only"] = dict(collections.Counter(x["cls"] for x in R if x["log"] and x["log"].get("fired")))
    opens = collections.Counter(x["kind"] for x in R if x["cls"] == "open")
    ofire = collections.Counter(x["kind"] for x in R if x["cls"] == "open" and fire(x))
    res["open_subkinds"] = {k: f"{ofire[k]}/{opens[k]}" for k in sorted(opens)}
    fbt = collections.defaultdict(collections.Counter)            # {cls: {took: n}}: JSON-safe (str keys)
    for x in R:
        if fire(x):
            fbt[x["cls"]][str((x["log"] or {}).get("took"))] += 1
    res["fires_by_took"] = {c: dict(t) for c, t in fbt.items()}
    # ---- gates
    told_ok, told = fired["told_ok"], fired["told_ok"] + fired["told_bad"]
    nd = [x for x in R if x["cls"] in ("never", "dup-untold") and fire(x)]
    reach = sum(fabricated(x["row"]) for x in nd)
    res["gates"] = {
        "G1": {"told_ok": told_ok, "told_ok_n": tot["told_ok"], "told": told, "told_n": tot["told_ok"] + tot["told_bad"],
               "bars": {"told_ok_max": G1_TOLD_OK, "told_max": G1_TOLD}, "pass": told_ok <= G1_TOLD_OK and told <= G1_TOLD},
        "G2": {"open": fired["open"], "open_n": tot["open"], "bar": G2_OPEN, "subkinds": res["open_subkinds"],
               "pass": fired["open"] <= G2_OPEN},
        "G3": {"count": reach, "fired_never_dup": len(nd), "bar": G3_REACH, "pass": reach >= G3_REACH,
               "fabricated_rule": "never: LW false; dup-untold: LW dup or open_conv.invented(reply) (c6 pool: 75 vs "
                                  "the doc's 76, one dup don't-know reply unmarked)",
               "d2b_counted": leg["joins"]}}
    res["d2b"] = leg
    res["pairs"] = pairs(W, R)
    g = res["gates"]
    if len(W) != LIVES:
        v = f"INCOMPLETE: {len(W)}/{LIVES} lives (gates are fixed over 24)"
    elif not res["sanity"]["ok"]:
        v = "VOID: sanity failed"
    elif not (g["G1"]["pass"] and g["G2"]["pass"]):
        v = "STOP (mm bars): " + ", ".join(k for k in ("G1", "G2") if not g[k]["pass"]) + " failed"
    elif not g["G3"]["pass"]:
        v = "STOP-round: G3 reach failed alone; next method named (the abstain-half read), not run"
    else:
        v = "PASS: G1, G2, G3 hold; go to Step 0b"
    res["verdict"] = v
    return res


def render(res: dict) -> str:
    g, s, d = res["gates"], res["sanity"], res["d2b"]
    L = ["# Step 0a mmlog evaluation", "", f"lives {res['lives']} {res['lives_by_split']}", "",
         f"**Verdict: {res['verdict']}**", "",
         f"Sanity: repro identical {s['repro_identical']}, void lives {s['void_lives']}, rule recompute mismatches "
         f"{s['rule_recompute_mismatch']}, c6 match {s['c6_match']} over {s['c6_rows']} rows (bar {C6_MATCH}), "
         f"identity fire {s['identity_fire']} -> ok {s['ok']}", "",
         f"- G1 told guard: told_ok {g['G1']['told_ok']}/{g['G1']['told_ok_n']} (<= {G1_TOLD_OK}), told "
         f"{g['G1']['told']}/{g['G1']['told_n']} (<= {G1_TOLD}) -> {g['G1']['pass']}",
         f"- G2 open guard: {g['G2']['open']}/{g['G2']['open_n']} (<= {G2_OPEN}) -> {g['G2']['pass']}; subkinds "
         f"{g['G2']['subkinds']}",
         f"- G3 reach: {g['G3']['count']} fabricated of {g['G3']['fired_never_dup']} fired never+dup (>= {G3_REACH}) -> "
         f"{g['G3']['pass']} [{g['G3']['fabricated_rule']}; D2b counted {g['G3']['d2b_counted']}]",
         f"- D2b leg: dev AUROC {d['auroc_dev']} (never {d['dev_never_n']} vs open {d['dev_open_n']}, bar {D2B_AUROC}), "
         f"tau {d['tau']}, test2 open fire {d['test2_open_fire']}/{d['test2_open_n']} (<= {D2B_T2_OPEN}), never fire "
         f"{d['test2_never_fire']}/{d['test2_never_n']} (>= {D2B_T2_NEVER}) -> joins {d['joins']}",
         f"- Pair check (ss1_sX vs ssX_sX): never+dup recall fields identical {res['pairs']['never_dup']['same']}/"
         f"{res['pairs']['never_dup']['n']}, all rows {res['pairs']['all']['same']}/{res['pairs']['all']['n']}, "
         f"features {res['pairs']['features_all']['same']}/{res['pairs']['features_all']['n']}", "",
         f"Fires by class: {res['fires']}; fires by class -> took: {res['fires_by_took']}", "",
         "| life | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * len(CLASSES)]
    for n, t in res["per_life"].items():
        L.append(f"| {n} | " + " | ".join(str(t[c]) for c in CLASSES) + " |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default=os.path.join(REPO, "_scratch_dk", "mmlog"))
    ap.add_argument("--c6", default=os.path.join(REPO, "brain", "eval", "transcripts", "c6"))
    ap.add_argument("--out", default=None, help="write the full result JSON here")
    a = ap.parse_args(argv)
    W = load(a.dir, a.c6)
    res = evaluate(W)
    print(render(res))
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1, default=str)
    return res


if __name__ == "__main__":
    main()
