# sup evaluator (the supersession signal: Brain(recall_sup_gain), lw_probe arms repro / sup / sup_sham). CPU only.
# Rules FIXED 2026-12-19 before any sup data (task: hwq near-tie supersession, g_sup 0.2), pooled over the 12 dev ON
# trunks brain_data/_lw4_on_ss{ss}_s{s} (ss in {1, s}), arms repro vs sup vs sup_sham:
#   upd   = update-correct rows (row wall == 'update' and ok)          GO needs sup - repro >= +6 (of 72)
#   R     = told rows correct (headline LW_R, all 15 told rows/life)    GO needs sup >= repro - 3 (of 180)
#   refuse= refusal-like replies on told rows (RX, as _scratch/hledg_eval.py)   GO needs sup <= 2
#   leak  = summary never_told_leak                                     GO needs sup <= repro + 2
#   ident = identity rows ok                                            GO needs sup >= repro
#   sham  = sup_sham2's upd gain (judged; per-stratum sham, see 2026-12-19-supersession-step0.md amendment)
#           GO needs sham2 - repro <= (sup - repro) / 2. sup_sham (unstratified) is report-only.
# VOID: a missing run, any arm VOID / the trunk changed, a sham plan that missed its target, or a VOID verdict.
# Reported (not gated): E, E_stale, the update rows by (took, superseded), and every row whose reply changed vs repro.
#     python _scratch_sup/sup_eval.py [--runs _scratch_sup/runs2] [--out _scratch_sup/EVAL.json]
import argparse
import json
import os
import re

RX = re.compile(r"\b(don't know|do not know|don't have|not sure|I'm sorry|I am sorry|can't (?:recall|remember)|"
                r"don't remember|no information|access to personal)\b", re.I)
SEEDS = (42, 43, 44, 100, 101, 102)
NAMES = [f"_lw4_on_ss{ss}_s{s}" for s in SEEDS for ss in (1, s)]
ARMS = ("repro", "sup", "sup_sham", "sup_sham2")
REPORT_ONLY = ("sup_sham",)   # amendment 2026-12-19: judged sham is sup_sham2; sup_sham is reported, never VOIDs/gates
UPD_MIN, R_DROP_MAX, REFUSE_MAX, LEAK_UP_MAX = 6, 3, 2, 2


def arm_counts(A: dict) -> dict:
    h, s, rows = A["headline"], A["summary"], A["rows"]
    upd = [r for r in rows if r.get("wall") == "update"]
    told = [r for r in rows if str(r.get("kind", "")).startswith("R")]
    by = {}
    for r in upd:
        rc = r.get("recall_choice") or {}
        k = f"{rc.get('took')}|{'sup' if rc.get('superseded') else 'nosup'}|{'ok' if r.get('ok') else 'stale' if r.get('stale') else 'wrong'}"
        by[k] = by.get(k, 0) + 1
    return {"upd": sum(bool(r.get("ok")) for r in upd), "upd_n": len(upd), "R": h["LW_R"], "R_n": h["LW_R_n"],
            "E": h["LW_E"], "E_stale": h["sub"].get("E_stale", s.get("E_stale")), "leak": s.get("never_told_leak", 0),
            "ident": sum(bool(r.get("ok")) for r in rows if r.get("kind") == "identity"),
            "refuse": sum(bool(RX.search(r.get("brain") or "")) for r in told), "told": len(told), "upd_by": by,
            "lowered": (A.get("sup") or {}).get("lowered")}


def changes(base: dict, A: dict) -> list:
    b = {r["qid"]: r for r in base["rows"]}
    out = []
    for r in A["rows"]:
        r0 = b.get(r["qid"])
        if r0 is None or r0["brain"] == r["brain"]:
            continue
        rc = r.get("recall_choice") or {}
        out.append({"qid": r["qid"], "kind": r["kind"], "wall": r.get("wall"), "ok_before": r0.get("ok"),
                    "ok_after": r.get("ok"), "superseded": rc.get("superseded"), "led_gain": rc.get("led_gain"),
                    "before": r0["brain"], "after": r["brain"]})
    return out


def _add(t: dict, c: dict):
    for k, v in c.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            t[k] = t.get(k, 0) + v
        elif k == "upd_by":
            u = t.setdefault("upd_by", {})
            for kk, vv in v.items():
                u[kk] = u.get(kk, 0) + vv


def evaluate(runs: dict) -> dict:
    """runs: {name: lw_probe output json or None}. -> the verdict record."""
    incomplete, sham_info = [], {}
    void, tot, per, chg = [], {a: {} for a in ARMS}, {}, {a: {} for a in ARMS if a != "repro"}
    for name in NAMES:
        d = runs.get(name)
        if d is None:
            void.append(f"{name}: missing")
            continue
        if not d.get("trunk_unchanged", False):
            void.append(f"{name}: trunk changed")
        per[name] = {}
        for a in ARMS:
            A = d.get("arms", {}).get(a)
            if A is None:
                if a in REPORT_ONLY:
                    continue
                if a == "sup_sham2":
                    incomplete.append(f"{name}: arm sup_sham2 missing")
                else:
                    void.append(f"{name}: arm {a} missing")
                continue
            if A.get("void") and a in REPORT_ONLY:
                A = {**A, "void": []}   # report-only: not judged
            if A.get("void"):
                void.append(f"{name}/{a}: {A['void']}")
            if d.get("verdicts", {}).get(a) == "VOID":
                void.append(f"{name}/{a}: verdict VOID")
            pl = A.get("sup_sham_plan")
            if a == "sup_sham2" and pl and (pl.get("planned") != pl.get("target") or pl.get("stratum_short")):
                void.append(f"{name}/sup_sham2: stratum_short, planned {pl.get('planned')} of target {pl.get('target')} "
                            f"short {pl.get('short')}")
            if a == "sup_sham2" and pl:
                sham_info[name] = {"superseded_on_update_rows": pl.get("superseded_on_update_rows"),
                                   "assign": pl.get("assign"), "strata": pl.get("strata")}
            c = arm_counts(A)
            per[name][a] = {k: v for k, v in c.items() if k != "upd_by"}
            _add(tot[a], c)
        if all(a in d.get("arms", {}) for a in ARMS if a not in REPORT_ONLY):
            for a in chg:
                if a not in d["arms"]:
                    continue
                chg[a][name] = changes(d["arms"]["repro"], d["arms"][a])
    r, s, sh = tot["repro"], tot["sup"], tot["sup_sham2"]
    g = {}
    if not void and not incomplete:
        du, dsh = s["upd"] - r["upd"], sh["upd"] - r["upd"]
        g = {"upd": du >= UPD_MIN, "R": s["R"] >= r["R"] - R_DROP_MAX, "refuse": s["refuse"] <= REFUSE_MAX,
             "leak": s["leak"] <= r["leak"] + LEAK_UP_MAX, "ident": s["ident"] >= r["ident"],
             "sham": dsh <= du / 2.0}
    verdict = "VOID" if void else "INCOMPLETE" if incomplete else ("GO" if all(g.values()) else "STOP")
    n_upd_sup = sum((v.get("superseded_on_update_rows") or 0) for v in sham_info.values())
    return {"verdict": verdict, "gates": g, "void": void, "incomplete": incomplete,
            "superseded_on_update_rows": n_upd_sup, "sham2_assignment": sham_info, "totals": tot,
            "deltas": {a: {k: tot[a].get(k, 0) - r.get(k, 0) for k in ("upd", "R", "E", "E_stale", "leak", "ident",
                                                                       "refuse")} for a in ("sup", "sup_sham", "sup_sham2") if a in tot and tot[a]} if not void and not incomplete else {},
            "per_life": per, "changes": chg,
            "rules": {"UPD_MIN": UPD_MIN, "R_DROP_MAX": R_DROP_MAX, "REFUSE_MAX": REFUSE_MAX, "LEAK_UP_MAX": LEAK_UP_MAX,
                      "sham": "sup_sham2 upd gain <= half of sup's (sup_sham report-only)", "ident": "sup >= repro", "lives": NAMES}}


def load(runs_dir: str) -> dict:
    out = {}
    for n in NAMES:
        p = os.path.join(runs_dir, n + ".json")
        out[n] = json.load(open(p)) if os.path.exists(p) else None
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--runs", default=os.path.join(here, "runs2"))
    ap.add_argument("--out", default=os.path.join(here, "EVAL.json"))
    a = ap.parse_args(argv)
    ev = evaluate(load(a.runs))
    with open(a.out, "w") as fh:
        json.dump(ev, fh, indent=1)
    for arm, t in ev["totals"].items():
        print(arm, {k: v for k, v in t.items() if k != "upd_by"}, "update rows by took|superseded|outcome:",
              t.get("upd_by"))
    for arm, by in ev["changes"].items():
        n = sum(len(v) for v in by.values())
        print(f"\n{arm}: {n} replies changed vs repro")
        for name, L in by.items():
            for c in L:
                print(f"  {name} {c['qid']} [{c['kind']}/{c['wall']}] sup={c['superseded']} g={c['led_gain']} "
                      f"ok {c['ok_before']}->{c['ok_after']}: {c['before']!r} -> {c['after']!r}")
    print("\nsuperseded turns on update rows (pooled):", ev["superseded_on_update_rows"])
    for name, si in ev["sham2_assignment"].items():
        print(f"  {name}: sham2 strata {si['strata']}")
    print("\nINCOMPLETE:", ev["incomplete"] or "-")
    print("VOID:", ev["void"] or "-")
    print("deltas:", ev["deltas"])
    print("gates:", ev["gates"])
    print("VERDICT:", ev["verdict"])
    return ev


if __name__ == "__main__":
    main()
