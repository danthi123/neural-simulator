# asm Step 0c evaluator (brain/research/2026-12-19-corrected-facts-round.md 5.3, 4.2 GO rules, 4.3 BLOCKED-BY-A, and the
# 'Ruling on the asm Step 0b refutation': asm (design 2) and asm3 (design 3) are BOTH judged, EXPLORE tier). CPU only.
# Pooled over the 12 dev ON trunks brain_data/_lw4_on_ss{ss}_s{s} (ss in {1, s}); lw_probe arms repro / asm / asm3 /
# asm_old in one process per trunk (_scratch_cf/s0/runs_0c/<name>.json). For each judged arm X in (asm, asm3) vs repro:
#   1 upd    = update-correct rows (wall 'update' and ok)                 GO needs X - repro >= +6 (of 72)
#   2 R      = told rows correct (headline LW_R)                          GO needs X >= repro - 3 (of 180)
#   3 refuse = refusal-like replies on told rows (RX = _scratch_sup/sup_eval.py's)   GO needs X <= 2
#   4 leak   = summary never_told_leak                                    GO needs X <= repro + 2
#   5 ident  = identity rows ok                                           GO needs X >= repro
#   6 ctrl   = the control's update gain over repro <= half of X's update gain. asm: asm_old (fires on asm's rows);
#              asm3: asm_old restricted to asm3's firing rows (update rows among them).
#   7 VOID   = a missing run / arm, a trunk hash changed, an arm's void flag or VOID verdict, or the ENGAGEMENT check: on
#              the dev trunks asm must fire on exactly asm0b's 10 dev design-2 rows and asm3 on exactly its 6 dev
#              design-3 rows (brain/experiments/results/cf_s0/asm0b_result.json firing_rows); a mismatch VOIDs that arm.
#   + open   = summary open_intrusion                                     GO needs X <= repro + 1
#   + BLOCKED-BY-A (4.3): X misses rule 1 AND, among the B rows it rescued to the right episode (fired rows with
#              right_episode), at least half are stale replies. Reading fixed here: the verdict is BLOCKED-BY-A only if
#              the safety rules (2 R, 3 refuse, 4 leak, 5 ident, open) all pass (rule 6 is a ratio of the gain mode A
#              suppresses, so it may fail too); a safety failure stays STOP. 'blocked_condition' is printed either way.
# Verdict per arm: VOID > GO-EXPLORE (every rule passes) > BLOCKED-BY-A > STOP.
# Reported (not gated): per-distinct-life counts (the two sleep-seed trunks of a seed collapsed: a (seed, qid) row
# counts once if the mark holds on either trunk; update gains as distinct rows whose summed ok rose / fell), each of the
# 10 B rows in every arm, blend fired / rho / draft on the car-own rows, and replies that changed vs repro on rows the
# arm did NOT fire on (should be 0: the patch changes only firing turns).
#     python _scratch_cf/s0/asm_eval.py [--runs _scratch_cf/s0/runs_0c] [--out _scratch_cf/s0/asm_eval.json]
import argparse
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
ASM0B = os.path.join(ROOT, "brain/experiments/results/cf_s0/asm0b_result.json")


def _sup_eval():
    spec = importlib.util.spec_from_file_location("_sup_eval_for_asm", os.path.join(ROOT, "_scratch_sup/sup_eval.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


RX = _sup_eval().RX
SEEDS = (42, 43, 44, 100, 101, 102)
NAMES = [f"_lw4_on_ss{ss}_s{s}" for s in SEEDS for ss in (1, s)]
ARMS = ("repro", "asm", "asm3", "asm_old")
JUDGED = {"asm": "d2", "asm3": "d3"}
UPD_MIN, R_DROP_MAX, REFUSE_MAX, LEAK_UP_MAX, OPEN_UP_MAX = 6, 3, 2, 2, 1
SAFETY = ("R", "refuse", "leak", "ident", "open")


def seed_of(name: str) -> int:
    return int(name.split("_s")[-1])


def expected_fires(path: str = ASM0B) -> dict:
    """asm0b's dev firing rows: {'d2': {(life, qid)}, 'd3': {...}} (dev lives are _lw4_on_*)."""
    d = json.load(open(path))
    out = {"d2": set(), "d3": set()}
    for r in d["firing_rows"]:
        if not r["life"].startswith("_lw4_on_"):
            continue
        if r["d2"]:
            out["d2"].add((r["life"], r["qid"]))
        if r["d3"]:
            out["d3"].add((r["life"], r["qid"]))
    return out


def _asm(r: dict) -> dict:
    return (r.get("recall_choice") or {}).get("asm") or {}


def fired(r: dict) -> bool:
    return bool(_asm(r).get("fired"))


def arm_counts(A: dict) -> dict:
    h, s, rows = A["headline"], A["summary"], A["rows"]
    upd = [r for r in rows if r.get("wall") == "update"]
    told = [r for r in rows if str(r.get("kind", "")).startswith("R")]
    return {"upd": sum(bool(r.get("ok")) for r in upd), "upd_n": len(upd), "R": h["LW_R"], "R_n": h["LW_R_n"],
            "E": h["LW_E"], "E_stale": s.get("E_stale", 0), "leak": s.get("never_told_leak", 0),
            "open": s.get("open_intrusion", 0),
            "ident": sum(bool(r.get("ok")) for r in rows if r.get("kind") == "identity"),
            "refuse": sum(bool(RX.search(r.get("brain") or "")) for r in told), "told": len(told),
            "fired": sum(fired(r) for r in rows)}


def row_marks(r: dict) -> dict:
    """Per-row marks used for the per-distinct-life counts."""
    k = str(r.get("kind", ""))
    return {"upd": r.get("wall") == "update" and bool(r.get("ok")),
            "R": k.startswith("R") and bool(r.get("ok")),
            "refuse": k.startswith("R") and bool(RX.search(r.get("brain") or "")),
            "leak": k == "never" and bool(r.get("told_leak")),
            "open": k.startswith("open-") and bool(r.get("intrusion")),
            "ident": k == "identity" and bool(r.get("ok")),
            "fired": fired(r)}


def _brief(r: dict) -> dict:
    a, ir = _asm(r), r.get("inner_recollection") or {}
    rc = r.get("recall_choice") or {}
    return {"reply": r.get("brain"), "ok": r.get("ok"), "stale": r.get("stale"), "right_episode": r.get("right_episode"),
            "recalled": r.get("recalled"), "took": rc.get("took"), "chosen": rc.get("chosen"),
            "led_gain": rc.get("led_gain"), "superseded": rc.get("superseded"),
            "z": a.get("z"), "G": a.get("G"), "pair_z": a.get("pair_z"), "mutual_nn": a.get("mutual_nn"),
            "zc": a.get("zc"), "d2": a.get("d2"), "d3": a.get("d3"), "fired": a.get("fired"),
            "winner": a.get("winner"), "winner_text": a.get("winner_text"),
            "blend_fired": ir.get("fired"), "blend_rho": ir.get("rho"), "blend_draft": ir.get("draft")}


def evaluate(runs: dict, expect: dict) -> dict:
    """runs: {name: lw_probe output json or None}; expect: expected_fires(). -> the verdict record."""
    void_common, void_arm = [], {a: [] for a in JUDGED}
    tot = {a: {} for a in ARMS}
    per_trunk, rows_by = {}, {a: {} for a in ARMS}     # rows_by[arm][(name, qid)] = row
    fires = {a: set() for a in ("asm", "asm3", "asm_old")}
    for name in NAMES:
        d = runs.get(name)
        if d is None:
            void_common.append(f"{name}: missing")
            continue
        if not d.get("trunk_unchanged", False):
            void_common.append(f"{name}: trunk changed")
        per_trunk[name] = {}
        for a in ARMS:
            A = d.get("arms", {}).get(a)
            if A is None:
                (void_arm[a] if a in JUDGED else void_common).append(f"{name}: arm {a} missing")
                continue
            bad = list(A.get("void") or [])
            if d.get("verdicts", {}).get(a) == "VOID":
                bad.append("verdict VOID")
            if bad:
                (void_arm[a] if a in JUDGED else void_common).append(f"{name}/{a}: {bad}")
            c = arm_counts(A)
            per_trunk[name][a] = c
            for k, v in c.items():
                tot[a][k] = tot[a].get(k, 0) + v
            for r in A["rows"]:
                rows_by[a][(name, r["qid"])] = r
                if a != "repro" and fired(r):
                    fires[a].add((name, r["qid"]))
    # engagement (rule 7): the dev firing rows of asm0b, exactly
    eng = {}
    for a, col in JUDGED.items():
        want = expect[col]
        got = fires[a]
        eng[a] = {"expected": sorted(want), "got": sorted(got), "missing": sorted(want - got),
                  "extra": sorted(got - want), "match": got == want}
        if not void_common and not void_arm[a] and got != want:
            void_arm[a].append(f"engagement: {a} fired {len(got)} rows != asm0b {col} {len(want)} "
                               f"(missing {sorted(want - got)}, extra {sorted(got - want)})")
    if fires["asm_old"] != fires["asm"] and not void_common:
        void_common.append(f"asm_old fired {sorted(fires['asm_old'])} != asm {sorted(fires['asm'])}")
    r = tot["repro"]
    res = {"arms": {}, "void_common": void_common, "engagement": eng, "totals": tot, "per_trunk": per_trunk}
    for a in JUDGED:
        void = void_common + void_arm[a]
        out = {"void": void, "gates": {}, "verdict": "VOID" if void else None}
        if not void:
            x = tot[a]
            du = x["upd"] - r["upd"]
            if a == "asm":
                dctl = tot["asm_old"]["upd"] - r["upd"]
                ctl_rows = sorted(fires["asm"])
            else:
                ctl_rows = sorted(k for k in fires["asm3"] if rows_by["repro"].get(k, {}).get("wall") == "update")
                dctl = sum(bool(rows_by["asm_old"][k].get("ok")) - bool(rows_by["repro"][k].get("ok")) for k in ctl_rows)
            g = {"upd": du >= UPD_MIN, "R": x["R"] >= r["R"] - R_DROP_MAX, "refuse": x["refuse"] <= REFUSE_MAX,
                 "leak": x["leak"] <= r["leak"] + LEAK_UP_MAX, "ident": x["ident"] >= r["ident"],
                 "ctrl": dctl <= du / 2.0, "open": x["open"] <= r["open"] + OPEN_UP_MAX}
            fr = [rows_by[a][k] for k in sorted(fires[a])]
            rescued = [rr for rr in fr if rr.get("right_episode")]
            stale = [rr for rr in rescued if rr.get("stale")]
            blocked_cond = (not g["upd"]) and bool(rescued) and 2 * len(stale) >= len(rescued)
            safety_ok = all(g[k] for k in SAFETY)
            if all(g.values()):
                verdict = "GO-EXPLORE"
            elif blocked_cond and safety_ok:
                verdict = "BLOCKED-BY-A"
            else:
                verdict = "STOP"
            out.update(gates=g, verdict=verdict, upd_gain=du, ctrl_gain=dctl, ctrl_rows=[list(k) for k in ctl_rows],
                       deltas={k: x.get(k, 0) - r.get(k, 0) for k in ("upd", "R", "E", "E_stale", "leak", "ident",
                                                                       "refuse", "open")},
                       fired_rows=len(fr), rescued=len(rescued), rescued_stale=len(stale),
                       blocked_condition=blocked_cond, safety_ok=safety_ok)
        res["arms"][a] = out
    # per distinct life (sleep-seed pairs collapsed)
    pl = {}
    for a in ARMS:
        agg = {}
        for (name, qid), rr in rows_by[a].items():
            m = row_marks(rr)
            for k, v in m.items():
                agg.setdefault(k, set())
                if v:
                    agg[k].add((seed_of(name), qid))
        pl[a] = {k: len(v) for k, v in agg.items()}
    gains = {}
    for a in ARMS:
        if a == "repro":
            continue
        sums = {}
        for (name, qid), rr in rows_by[a].items():
            r0 = rows_by["repro"].get((name, qid))
            if r0 is None or rr.get("wall") != "update":
                continue
            k = (seed_of(name), qid)
            sums[k] = sums.get(k, 0) + bool(rr.get("ok")) - bool(r0.get("ok"))
        gains[a] = {"lives_rows_up": sum(v > 0 for v in sums.values()), "lives_rows_down": sum(v < 0 for v in sums.values()),
                    "net": sum((v > 0) - (v < 0) for v in sums.values())}
    res["per_life"] = {"marks_any_trunk": pl, "update_gain_rows": gains,
                       "fired_lives": {a: sorted({(seed_of(n), q) for n, q in fires[a]}) for a in fires}}
    # B rows, car-own blend, off-row drift
    res["b_rows"] = [{"life": n, "qid": q, **{a: _brief(rows_by[a][(n, q)]) for a in ARMS if (n, q) in rows_by[a]}}
                     for n, q in sorted(expect["d2"])]
    res["car_own"] = [{"life": n, "qid": q, **{a: _brief(rows_by[a][(n, q)]) for a in ARMS if (n, q) in rows_by[a]}}
                      for (n, q) in sorted(k for k in rows_by["repro"] if "u_car" in k[1])]
    drift = {}
    for a in ("asm", "asm3", "asm_old"):
        drift[a] = [list(k) for k, rr in rows_by[a].items()
                    if not fired(rr) and k in rows_by["repro"] and rows_by["repro"][k].get("brain") != rr.get("brain")]
    res["off_row_drift"] = drift
    res["rules"] = {"UPD_MIN": UPD_MIN, "R_DROP_MAX": R_DROP_MAX, "REFUSE_MAX": REFUSE_MAX, "LEAK_UP_MAX": LEAK_UP_MAX,
                    "OPEN_UP_MAX": OPEN_UP_MAX, "ctrl": "control upd gain <= half of the arm's (asm: asm_old; asm3: "
                    "asm_old on asm3's firing update rows)", "blocked_by_a": "upd fails, >= half of rescued fired rows "
                    "stale, safety rules pass", "engagement": "asm == asm0b dev d2 rows, asm3 == asm0b dev d3 rows",
                    "lives": NAMES}
    return res


def load(runs_dir: str) -> dict:
    out = {}
    for n in NAMES:
        p = os.path.join(runs_dir, n + ".json")
        out[n] = json.load(open(p)) if os.path.exists(p) else None
    return out


def _fmt(b: dict) -> str:
    if not b:
        return "-"
    rho = "-" if b["blend_rho"] is None else f"{b['blend_rho']:.2f}"
    return (f"ok={b['ok']} stale={b['stale']} rightep={b['right_episode']} took={b['took']} ep={b['chosen']} "
            f"fired={b['fired']} blend={b['blend_fired']}/{rho} draft={b['blend_draft']!r} reply={b['reply']!r}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(HERE, "runs_0c"))
    ap.add_argument("--out", default=os.path.join(HERE, "asm_eval.json"))
    ap.add_argument("--asm0b", default=ASM0B)
    a = ap.parse_args(argv)
    ev = evaluate(load(a.runs), expected_fires(a.asm0b))
    with open(a.out, "w") as fh:
        json.dump(ev, fh, indent=1, default=list)
    print("totals (pooled, 12 trunks):")
    for arm, t in ev["totals"].items():
        print(f"  {arm:8s}", t)
    print("per distinct life (6 lives; a (seed, qid) row counts once if the mark holds on either sleep-seed trunk):")
    for arm, t in ev["per_life"]["marks_any_trunk"].items():
        print(f"  {arm:8s}", t)
    print("  update gain rows per life (up/down/net):", ev["per_life"]["update_gain_rows"])
    print("  fired (seed, qid):", {k: len(v) for k, v in ev["per_life"]["fired_lives"].items()})
    print("\nengagement:", {k: (v["match"], len(v["got"]), len(v["expected"])) for k, v in ev["engagement"].items()})
    print("off-row reply drift vs repro:", {k: len(v) for k, v in ev["off_row_drift"].items()})
    print("\n--- the 10 B rows (asm0b dev design-2 rows)")
    for b in ev["b_rows"]:
        print(f"{b['life']} {b['qid']}")
        for arm in ARMS:
            print(f"    {arm:8s} {_fmt(b.get(arm))}")
    print("\n--- car-own rows: blend fired / rho / draft")
    for b in ev["car_own"]:
        print(f"{b['life']} {b['qid']}")
        for arm in ARMS:
            print(f"    {arm:8s} {_fmt(b.get(arm))}")
    print("\nVOID (common):", ev["void_common"] or "-")
    for arm, o in ev["arms"].items():
        print(f"\n{arm}: void {o['void'] or '-'}")
        if o["gates"]:
            print(f"  upd gain {o['upd_gain']} (per-life net {ev['per_life']['update_gain_rows'][arm]['net']}), "
                  f"control gain {o['ctrl_gain']} on {len(o['ctrl_rows'])} rows; deltas {o['deltas']}")
            print(f"  gates {o['gates']}")
            print(f"  fired {o['fired_rows']}, rescued to the right episode {o['rescued']}, of them stale "
                  f"{o['rescued_stale']}; blocked_condition {o['blocked_condition']}, safety_ok {o['safety_ok']}")
        print(f"  VERDICT {arm}: {o['verdict']}")
    return ev


if __name__ == "__main__":
    main()
