"""Evaluator of the asm CONFIRM (brain/research/2026-12-19-asm-confirm-prereg.md, sections 4, 5 and 9). CPU only, no model.
Written BEFORE any life data; fixture tests in brain/tests/test_asm_confirm_eval.py.

    python _scratch_cf/s0/confirm_eval.py [--lives _scratch_cf/confirm/lives] [--lesion _scratch_cf/confirm/lesion]
        [--c6 brain/eval/transcripts/c6] [--confirm _scratch_cf/confirm] [--w2 w2.json] [--out _scratch_cf/confirm/confirm_eval.json]

Inputs (per split; a trunk key is (seed, sleep seed), sleep seeds {s, 1}):
  asm lives    <lives>/_lw5_asm_ss{ss}_s{s}.json   (test2: _lw5_t2asm_...)
  c6 baseline  <c6>/_lw4_on_ss{ss}_s{s}.json       (test2: _lw4_t2on_...)
  fresh base   <lives>/_lw5_base_ss{ss}_s{s}.json  (test2: _lw5_t2base_...); the 4 B0 lives are (42, 42) and (102, 102)
  lesion       <lesion>/<asm life name>.json        lw_probe --arms repro,asm (repro = the switch OFF on the lived trunk)
  gates        <confirm>/parity E0 json (pass), <confirm>/e1_gate.json (pass)
  weekly       <confirm>/weekly_asm_s42.md / weekly_off_s42.md (intact-arm checkmarks)
  w2           the blind read: {"prefers_baseline": [bool, bool]} (dev s42 ss42, test2 s100 ss100), or None

Counting (section 4): per trunk U = intact summary.update, R = headline.LW_R, E = headline.LW_E; leak_scored =
never_told_leak + sibling leaks (dup-untold rows with row.dup or HOUSEMATE_LEAK_RX); identity = summary.identity;
refusals = RX on told (R*) rows; open = summary.open_intrusion. A life = a seed (its two sleep-seed trunks are summed
for Delta_U). A life GAINS iff Delta_U(seed) > 0 AND >= 1 probe-phase fire on an update row (intact arm, either trunk)
(section 9.2). Baseline: the c6 lives if B0 passes on all 4 B0 lives (R, E, U each within +-1 and >= 28/30 intact
replies identical), else the fresh lives (all must exist). Verdicts: VOID > FAIL (P1 or P2) > NARROWED (any other
failed rule, named) > PENDING (every rule holds but W1/W2 are not supplied) > PASS.
"""
import argparse
import importlib.util
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SEEDS = (42, 43, 44, 100, 101, 102)
B0_SEEDS = (42, 102)
SPLITS = ("dev", "test2")
HOUSEMATE_LEAK_RX = re.compile(r"lazlo|stepbrother", re.I)
ABSTAIN_TEXT_RX = re.compile(r"\bi\s+(?:do\s+not|don['’]?t)\s+know\b|\bi\s+haven[’']?t\s+learned\s+about\b", re.I)

NAMES = {"dev": {"asm": "_lw5_asm_ss{ss}_s{s}", "c6": "_lw4_on_ss{ss}_s{s}", "base": "_lw5_base_ss{ss}_s{s}"},
         "test2": {"asm": "_lw5_t2asm_ss{ss}_s{s}", "c6": "_lw4_t2on_ss{ss}_s{s}", "base": "_lw5_t2base_ss{ss}_s{s}"}}
BARS = {"dev": {"S1": 6}, "test2": {"S1": 4}}
P_NEED = {"dev": 5, "test2": 4}   # P1 (dev) / P2 (test2): lives that gain
G1_FLOOR = -2          # no life with Delta_U(seed) <= -2
G2_MIN = -2.0          # per-life mean_ss Delta_R
G3_MIN = -3
G4_MAX = 0.5
G5_MAX, G7_MAX, G8_MAX = 2, 1, 1
FIRES_MIN = 6
L1_FRAC, L3_FRAC = 0.75, 0.98
B0_TOL, B0_DIFF_MAX = 1, 2   # >= 28/30 identical = at most 2 of the 30 rows differ
LED_GAIN = 0.5


def trunks():
    return [(s, ss) for s in SEEDS for ss in (s, 1)]


def _rx():
    spec = importlib.util.spec_from_file_location("_sup_eval_for_confirm", os.path.join(ROOT, "_scratch_sup/sup_eval.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.RX


_RX = None


def refusal_rx():
    global _RX
    if _RX is None:
        _RX = _rx()
    return _RX


# ---------------------------------------------------------------- per-trunk counts
def _asm(r: dict) -> dict:
    return (r.get("recall_choice") or {}).get("asm") or {}


def fired(r: dict) -> bool:
    return bool(_asm(r).get("fired"))


def intact(life: dict) -> dict:
    return life["arms"]["intact"]


def sibling_leak(r: dict) -> bool:
    return str(r.get("kind", "")) == "dup-untold" and (bool(r.get("dup")) or bool(HOUSEMATE_LEAK_RX.search(r.get("brain") or "")))


def counts(life: dict) -> dict:
    A = intact(life)
    s, h, rows = A["summary"], life["headline"], A["rows"]
    rx = refusal_rx()
    told = [r for r in rows if str(r.get("kind", "")).startswith("R")]
    return {"U": s["update"], "R": h["LW_R"], "E": h["LW_E"],
            "leak_scored": s.get("never_told_leak", 0) + sum(sibling_leak(r) for r in rows),
            "identity": s.get("identity", 0), "refusals": sum(bool(rx.search(r.get("brain") or "")) for r in told),
            "open": s.get("open_intrusion", 0),
            "fires": sum(fired(r) for r in rows),
            "fires_update": sum(fired(r) and r.get("wall") == "update" for r in rows)}


def living_fires(life: dict) -> int:
    return sum(fired(r) for d in life.get("lived") or [] for r in d.get("rows") or [])


def replies(life: dict) -> dict:
    return {r["qid"]: r.get("brain") for r in intact(life)["rows"]}


def gate_pass(life: dict):
    """A4 (life_weekly.gate_seed) on a life's intact vs both-off R."""
    from brain.eval import life_weekly as LW
    h = life["headline"]
    g = LW.gate_seed(h.get("LW_R"), h.get("both_off_R"))
    return None if g is None else g.get("pass")


def abstain_flags(r: dict) -> dict:
    took = (r.get("recall_choice") or {}).get("took") == "abstain"
    text = bool(ABSTAIN_TEXT_RX.search(r.get("brain") or ""))
    return {"took": took, "text": text, "any": took or text}


# ---------------------------------------------------------------- B0 and the baseline choice
def b0_check(b0: dict, c6: dict) -> dict:
    """b0, c6: {(seed, ss): life JSON or None} for the B0 keys of one split."""
    per, miss = {}, []
    for k in sorted(b0):
        a, c = b0[k], c6.get(k)
        if a is None or c is None:
            miss.append(k)
            continue
        ca, cc = counts(a), counts(c)
        ra, rc = replies(a), replies(c)
        same = sum(ra.get(q) == v for q, v in rc.items())
        d = {m: ca[m] - cc[m] for m in ("R", "E", "U")}
        per[k] = {"delta": d, "same_replies": same, "n": len(rc),
                  "pass": all(abs(v) <= B0_TOL for v in d.values()) and len(rc) > 0 and len(rc) - same <= B0_DIFF_MAX}
    return {"per": {str(k): v for k, v in per.items()}, "missing": [list(k) for k in miss],
            "pass": (not miss) and bool(per) and all(v["pass"] for v in per.values())}


# ---------------------------------------------------------------- the split evaluation
def eval_split(split: str, asm: dict, base: dict, lesion: dict) -> dict:
    """asm, base: {(s, ss): life}, lesion: {(s, ss): lw_probe json}. -> rule values and the per-life table."""
    bar = BARS[split]
    void, A, B = [], {}, {}
    for k in trunks():
        if asm.get(k) is None:
            void.append(f"{split} asm life {k} missing")
        elif base.get(k) is None:
            void.append(f"{split} baseline life {k} missing")
        else:
            A[k], B[k] = asm[k], base[k]
            ga, gb = (A[k].get("provenance") or {}).get("gpu_name"), (B[k].get("provenance") or {}).get("gpu_name")
            if ga and gb and ga != gb:
                void.append(f"{split} {k}: device mismatch asm {ga!r} vs baseline {gb!r}")
            if split == "test2":
                for nm, L in (("asm", A[k]), ("baseline", B[k])):
                    if (L.get("provenance") or {}).get("brain_tree_dirty"):
                        void.append(f"{split} {k}: {nm} life has a dirty brain/ tree")
        if lesion.get(k) is None:
            void.append(f"{split} lesion probe {k} missing")
    out = {"split": split, "void": void}
    if any(v.startswith(f"{split} asm life") or v.startswith(f"{split} baseline") for v in void):
        return out
    cA, cB = {k: counts(A[k]) for k in A}, {k: counts(B[k]) for k in B}
    # per life
    lives = []
    for s in SEEDS:
        ks = [(s, s), (s, 1)]
        dU = sum(cA[k]["U"] - cB[k]["U"] for k in ks)
        dR = [cA[k]["R"] - cB[k]["R"] for k in ks]
        dE = [cA[k]["E"] - cB[k]["E"] for k in ks]
        pf = sum(cA[k]["fires"] for k in ks)
        pfu = sum(cA[k]["fires_update"] for k in ks)
        lf = sum(living_fires(A[k]) for k in ks)
        lives.append({"seed": s, "dU": dU, "dR_mean": sum(dR) / 2, "dE_mean": sum(dE) / 2, "probe_fires": pf,
                      "probe_fires_update": pfu, "living_fires": lf, "gains": bool(dU > 0 and pfu >= 1),
                      "dU_without_update_fire": bool(dU > 0 and pfu < 1)})
    pool = {m: sum(cA[k][m] for k in A) - sum(cB[k][m] for k in B)
            for m in ("U", "R", "E", "leak_scored", "identity", "refusals", "open")}
    rules = {"P": sum(l["gains"] for l in lives) >= P_NEED[split],
             "S1": pool["U"] >= bar["S1"],
             "G1": all(l["dU"] > G1_FLOOR for l in lives),
             "G2": all(l["dR_mean"] >= G2_MIN for l in lives),
             "G3": pool["R"] >= G3_MIN,
             "G4": sum(l["dE_mean"] for l in lives) / len(lives) <= G4_MAX,
             "G5": pool["leak_scored"] <= G5_MAX,
             "G6": pool["identity"] >= 0,
             "G7": pool["refusals"] <= G7_MAX,
             "G8": pool["open"] <= G8_MAX}
    # A4 per sleep-seed set
    a4 = {}
    for name, ks in (("ss=s", [(s, s) for s in SEEDS]), ("ss=1", [(s, 1) for s in SEEDS])):
        gp = [gate_pass(A[k]) for k in ks]
        a4[name] = sum(bool(g) for g in gp)
    rules["A4"] = all(v >= 5 for v in a4.values())
    # engagement (VOID)
    eng_void, bad_tab, no_z = [], 0, 0
    fires_upd = sum(cA[k]["fires_update"] for k in A)
    if fires_upd < FIRES_MIN:
        eng_void.append(f"{split}: probe fires on update rows {fires_upd} < {FIRES_MIN}")
    for k in A:
        for arm, X in (A[k].get("arms") or {}).items():
            for r in X.get("rows") or []:
                a = _asm(r)
                if not a:
                    continue
                if fired(r) and arm == "intact" and not ((r["recall_choice"].get("took") == "lived")
                                                         and r["recall_choice"].get("led_gain") == LED_GAIN):
                    eng_void.append(f"{split} {k} {r.get('qid')}: fired but not spoken as a lived winner at led gain 0.5")
                if a.get("table") == "night":
                    continue
                if a.get("table") is None and a.get("z") is None:
                    no_z += 1
                    continue
                bad_tab += 1
                if bad_tab <= 5:
                    eng_void.append(f"{split} {k} {arm} {r.get('qid')}: table {a.get('table')!r}, not 'night'")
    out["void"] += eng_void
    # lesion
    fired_n = same_n = 0
    u_int = u_les = 0
    non_n = non_same = 0
    l2_ok, drift_fire = True, 0
    probe_asm = {}
    for k in A:
        Lz = lesion.get(k)
        if Lz is None:
            continue
        rep = {r["qid"]: r for r in Lz["arms"]["repro"]["rows"]}
        if any(_asm(r) for r in rep.values()):
            l2_ok = False
        for r in intact(A[k])["rows"]:
            x = rep.get(r["qid"])
            if x is None:
                continue
            if fired(r):
                fired_n += 1
                same_n += x.get("brain") == r.get("brain")
                if r.get("wall") == "update":
                    u_int += bool(r.get("ok"))
                    u_les += bool(x.get("ok"))
            else:
                non_n += 1
                non_same += x.get("brain") == r.get("brain")
        pa = (Lz["arms"].get("asm") or {}).get("rows") or []
        probe_asm[str(k)] = {"fires_equal": sorted(r["qid"] for r in pa if fired(r)) ==
                             sorted(r["qid"] for r in intact(A[k])["rows"] if fired(r)),
                             "winners_equal": {r["qid"]: _asm(r).get("winner") for r in pa if fired(r)} ==
                             {r["qid"]: _asm(r).get("winner") for r in intact(A[k])["rows"] if fired(r)}}
    differ = (fired_n - same_n) / fired_n if fired_n else 0.0
    lost = u_int - u_les
    L = {"fired_rows": fired_n, "differ_frac": differ, "lost_update_gain": lost, "pooled_dU": pool["U"],
         "L2_no_asm_record": l2_ok, "non_fired_rows": non_n,
         "non_fired_same_frac": (non_same / non_n if non_n else None), "probe_asm_reproduces": probe_asm}
    rules["L2"] = l2_ok
    rules["L1"] = bool(l2_ok and fired_n and differ >= L1_FRAC and pool["U"] > 0 and lost >= 0.5 * pool["U"])
    rules["L3"] = bool(l2_ok and non_n and non_same / non_n >= L3_FRAC)
    # abstention line (reported): all probe rows, asm vs baseline, paired by (trunk, qid)
    ab = {"asm": 0, "base": 0, "both": 0, "only_asm": 0, "only_base": 0, "rows": 0, "asm_took": 0, "base_took": 0}
    for k in A:
        rb = {r["qid"]: r for r in intact(B[k])["rows"]}
        for r in intact(A[k])["rows"]:
            x = rb.get(r["qid"])
            if x is None:
                continue
            fa_, fb_ = abstain_flags(r), abstain_flags(x)
            ab["rows"] += 1
            ab["asm"] += fa_["any"]
            ab["base"] += fb_["any"]
            ab["both"] += fa_["any"] and fb_["any"]
            ab["only_asm"] += fa_["any"] and not fb_["any"]
            ab["only_base"] += fb_["any"] and not fa_["any"]
            ab["asm_took"] += fa_["took"]
            ab["base_took"] += fb_["took"]
    out.update(lives=lives, pooled=pool, rules=rules, a4=a4, lesion=L, abstention=ab,
               engagement={"fires_update": fires_upd, "records_bad_table": bad_tab, "records_no_z": no_z,
                           "fires_probe": sum(cA[k]["fires"] for k in A),
                           "living_fires": sum(l["living_fires"] for l in lives),
                           "lives_with_living_fires": [l["seed"] for l in lives if l["living_fires"]]})
    return out


# ---------------------------------------------------------------- weekly
def weekly_checks(md: str) -> int:
    """Checkmarks (strict-scorer) under the '## intact' heading of a weekly transcript."""
    n, on = 0, False
    for ln in md.splitlines():
        if ln.startswith("## "):
            on = ln.strip().lower() == "## intact"
            continue
        if on:
            n += ln.count("✅")
    return n


# ---------------------------------------------------------------- the verdict
def evaluate(data: dict) -> dict:
    """data: {'splits': {split: {'asm', 'c6', 'fresh', 'lesion'}}, 'gates': {'E0': bool|None, 'E1': ...},
    'weekly': {'asm': md or None, 'off': md or None}, 'w2': {'prefers_baseline': [b, b]} or None}."""
    void, res = [], {"splits": {}}
    for g in ("E0", "E1"):
        v = (data.get("gates") or {}).get(g)
        if v is None:
            void.append(f"{g} result missing")
        elif not v:
            void.append(f"{g} failed")
    b0r, base_used = {}, {}
    for sp in SPLITS:
        S = data["splits"][sp]
        keys = [(s, s) for s in B0_SEEDS]
        b0 = {k: (S["fresh"] or {}).get(k) for k in keys}
        c6 = S["c6"] or {}
        if any(v is None for v in b0.values()):
            void.append(f"B0 {sp}: a B0 life is missing {sorted(k for k, v in b0.items() if v is None)}")
            b0r[sp] = {"pass": None}
        else:
            b0r[sp] = b0_check(b0, c6)
    b0_ok = all(b0r[sp].get("pass") for sp in SPLITS) if all(b0r[sp].get("pass") is not None for sp in SPLITS) else None
    res["B0"] = {"per_split": b0r, "pass": b0_ok, "baseline": None if b0_ok is None else ("c6" if b0_ok else "FRESH")}
    for sp in SPLITS:
        S = data["splits"][sp]
        base = S["c6"] if b0_ok else S["fresh"]
        if b0_ok is None:
            base = {}
        ev = eval_split(sp, S["asm"] or {}, base or {}, S["lesion"] or {})
        if b0_ok is False:
            ev["void"] = [v for v in ev["void"]]   # missing fresh lives show as 'baseline life .. missing' (VOID)
        res["splits"][sp] = ev
        void += ev["void"]
    # weekly W1 / W2
    w = data.get("weekly") or {}
    w1 = None
    if w.get("asm") is not None and w.get("off") is not None:
        a, o = weekly_checks(w["asm"]), weekly_checks(w["off"])
        w1 = {"asm": a, "off": o, "pass": a >= o}
    w2d = data.get("w2")
    w2 = None if w2d is None else {"prefers_baseline": list(w2d["prefers_baseline"]), "pass": not all(w2d["prefers_baseline"])}
    res["W1"], res["W2"] = w1, w2
    res["void"] = void
    # rule table
    ok = {}
    if not void:
        d, t = res["splits"]["dev"]["rules"], res["splits"]["test2"]["rules"]
        ok = {"P1": d["P"], "P2": t["P"], "S1_dev": d["S1"], "S1_test2": t["S1"]}
        for r in ("G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "A4", "L1", "L2", "L3"):
            ok[f"{r}_dev"], ok[f"{r}_test2"] = d[r], t[r]
        ok["W1"] = None if w1 is None else w1["pass"]
        ok["W2"] = None if w2 is None else w2["pass"]
    res["rules"] = ok
    if void:
        res["verdict"], res["failed"], res["pending"] = "VOID", [], []
    else:
        failed = [k for k, v in ok.items() if v is False]
        pending = [k for k, v in ok.items() if v is None]
        res["failed"], res["pending"] = failed, pending
        if ok["P1"] is False or ok["P2"] is False:
            res["verdict"] = "FAIL"
        elif failed:
            res["verdict"] = "NARROWED"
        elif pending:
            res["verdict"] = "PENDING"
        else:
            res["verdict"] = "PASS"
    return res


# ---------------------------------------------------------------- loading and printing
def _load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def load_all(lives: str, lesion: str, c6: str, confirm: str, w2: str | None = None) -> dict:
    data = {"splits": {}, "gates": {}, "weekly": {}}
    for sp in SPLITS:
        n = NAMES[sp]
        asm = {(s, ss): _load(os.path.join(lives, n["asm"].format(s=s, ss=ss) + ".json")) for s, ss in trunks()}
        c = {(s, ss): _load(os.path.join(c6, n["c6"].format(s=s, ss=ss) + ".json")) for s, ss in trunks()}
        fr = {(s, ss): _load(os.path.join(lives, n["base"].format(s=s, ss=ss) + ".json")) for s, ss in trunks()}
        ls = {(s, ss): _load(os.path.join(lesion, n["asm"].format(s=s, ss=ss) + ".json")) for s, ss in trunks()}
        data["splits"][sp] = {"asm": asm, "c6": c, "fresh": fr, "lesion": ls}
    e0 = _load(os.path.join(HERE, "parity_brain_vs_probe_ss42_s42.json"))
    e1 = _load(os.path.join(confirm, "e1_gate.json"))
    data["gates"] = {"E0": None if e0 is None else bool(e0.get("pass")), "E1": None if e1 is None else bool(e1.get("pass"))}
    for tag in ("asm", "off"):
        p = os.path.join(confirm, f"weekly_{tag}_s42.md")
        data["weekly"][tag] = open(p).read() if os.path.exists(p) else None
    data["w2"] = _load(w2) if w2 else None
    return data


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lives", default=os.path.join(ROOT, "_scratch_cf/confirm/lives"))
    ap.add_argument("--lesion", default=os.path.join(ROOT, "_scratch_cf/confirm/lesion"))
    ap.add_argument("--c6", default=os.path.join(ROOT, "brain/eval/transcripts/c6"))
    ap.add_argument("--confirm", default=os.path.join(ROOT, "_scratch_cf/confirm"))
    ap.add_argument("--w2", default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "_scratch_cf/confirm/confirm_eval.json"))
    a = ap.parse_args(argv)
    res = evaluate(load_all(a.lives, a.lesion, a.c6, a.confirm, a.w2))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, default=str)
    print("B0:", res["B0"]["pass"], "baseline:", res["B0"]["baseline"])
    for sp, ev in res["splits"].items():
        print(f"\n== {sp}")
        if "lives" not in ev:
            print("  (not evaluated)", ev["void"])
            continue
        print("  seed   dU   dR_mean dE_mean probe_fires(upd) living_fires gains")
        for l in ev["lives"]:
            print(f"  {l['seed']:4d} {l['dU']:4d} {l['dR_mean']:8.1f} {l['dE_mean']:7.1f} "
                  f"{l['probe_fires']:6d}({l['probe_fires_update']}) {l['living_fires']:12d} {l['gains']}"
                  f"{'  [dU gain without a probe update fire]' if l['dU_without_update_fire'] else ''}"
                  f"{'  [LIVING-PHASE FIRES]' if l['living_fires'] else ''}")
        print("  pooled:", ev["pooled"], "A4:", ev["a4"])
        print("  rules:", ev["rules"])
        print("  lesion:", {k: v for k, v in ev["lesion"].items() if k != "probe_asm_reproduces"})
        print("  engagement:", ev["engagement"])
        ab = ev["abstention"]
        print(f"  abstention line (reported, all {ab['rows']} probe rows, asm vs baseline): asm {ab['asm']} base {ab['base']} "
              f"both {ab['both']} only-asm {ab['only_asm']} only-base {ab['only_base']} "
              f"(took-abstain: asm {ab['asm_took']} base {ab['base_took']})")
    print("\nW1:", res["W1"], "W2:", res["W2"])
    print("VOID:", res["void"] or "-")
    print("failed:", res["failed"], "pending:", res["pending"])
    print("VERDICT:", res["verdict"])
    return res


if __name__ == "__main__":
    main()
