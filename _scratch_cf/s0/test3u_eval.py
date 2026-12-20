"""Evaluator of the asm TEST3U run (brain/research/2026-12-20-asm-test3u-prereg.md, sections 4 and 5). CPU only, no
model. Written BEFORE any test3u life ran; fixture tests in brain/tests/test_asm_test3u_eval.py.

    python _scratch_cf/s0/test3u_eval.py [--lives _scratch_cf/test3u/lives] [--out _scratch_cf/test3u/test3u_eval.json]

Inputs: 24 life_weekly --split test3u JSONs, a trunk key = (seed, sleep seed), sleep seeds {s, 1}:
  asm       <lives>/_lw6_t3asm_ss{ss}_s{s}.json    (default stack + recall_assembly_tie true)
  baseline  <lives>/_lw6_t3base_ss{ss}_s{s}.json   (default stack, no switch)

Counting (section 4), on the intact arm of each trunk: U = summary.update (of 6), U_f = the correct update rows of
family f (its 2 rows), R = headline.LW_R (of 15), E = headline.LW_E (reported only), sibling = summary.sibling_leak,
identity = summary.identity (correct), swaps = R rows with identity_swap, refusals = refusal-like replies on R rows
(confirm_eval.refusal_rx = sup_eval.RX), open = summary.open_intrusion. A probe fire = an intact row whose
recall_choice.asm.fired; an update fire = one on an update row. Living (lived day 3 on a trunk copy):
reask_ok = res["living"]["summary"]["reask_ok"] (of 3), a living fire = a lived day-3 RE-ASK row whose
recall_choice.asm.fired (fires on any other lived row are reported, not counted).
A life = a seed; its two sleep-seed trunks are replicates and are summed.

Rules (bars declared in the prereg before data):
  P   lives that GAIN: Delta_U(seed) > 0 AND >= 1 probe fire on an update row (either asm trunk)      >= 4/6  (primary)
  F   distinct families that gain on >= 1 life (Delta_U_f(seed) > 0 AND >= 1 probe fire on an f row)   >= 4
  S   pooled Delta_U (72 rows a side)                                                                  >= +6
  L1  lives with >= 1 living fire on a day-3 re-ask row (either asm trunk)                             >= 3
  L2  pooled living re-ask correct, asm - baseline (36 rows a side)                                    >= 0
  G1  pooled sibling leaks, asm - baseline                                                             <= +1
  G2  pooled Delta_R                                                                                   >= -3
  G3  pooled identity correct, asm - baseline >= 0 AND pooled identity swaps, asm - baseline <= 0
  G4  pooled refusals on R rows, asm - baseline                                                        <= 0
  G5  pooled open intrusions, asm - baseline                                                           <= 0
Verdicts: VOID (a life missing, not test3u, switch not on in an asm intact arm or on in a baseline, no living record, a
dirty brain/ tree, a device or code mismatch inside a pair, the test3u bank hash not the frozen one or not one value)
> FAIL (P fails) > NARROWED (P holds, any other rule fails, named) > PASS.
"""
import argparse
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SEEDS = (42, 43, 44, 100, 101, 102)
NAMES = {"asm": "_lw6_t3asm_ss{ss}_s{s}", "base": "_lw6_t3base_ss{ss}_s{s}"}
P_NEED, F_NEED, S_MIN, L1_NEED, L2_MIN = 4, 4, 6, 3, 0
G1_MAX, G2_MIN, G4_MAX, G5_MAX = 1, -3, 0, 0
# Amendment 2026-12-20 before any data (track-A review): only pet, partner and team are slots new to DEV/TEST2
# (car, job and city reuse the DEV/TEST2 slots with new values), so F alone can pass on familiar slots. FN: at least
# 2 of the 3 new-slot families must gain on >= 1 life (same per-family gain definition as F).
NEW_SLOT_FAMILIES = ("u_pet", "u_partner", "u_team")
FN_NEED = 2
RULES = ("P", "F", "FN", "S", "L1", "L2", "G1", "G2", "G3", "G4", "G5")
if ROOT not in sys.path:   # brain.eval imports without PYTHONPATH=.
    sys.path.insert(0, ROOT)


def _mod(name):
    spec = importlib.util.spec_from_file_location(f"_{name}_for_test3u", os.path.join(HERE, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_CE = None


def CE():
    global _CE
    if _CE is None:
        _CE = _mod("confirm_eval")
    return _CE


def trunks():
    return [(s, ss) for s in SEEDS for ss in (s, 1)]


def fired(r: dict) -> bool:
    return bool(((r.get("recall_choice") or {}).get("asm") or {}).get("fired"))


def frozen_hash():
    from brain.eval import life_weekly as LW
    return LW.frozen_update_hashes().get("life_weekly_bank_test3u.py")


# ---------------------------------------------------------------- per-trunk counts
def counts(life: dict) -> dict:
    A = life["arms"]["intact"]
    s, h, rows = A["summary"], life["headline"], A["rows"]
    rx = CE().refusal_rx()
    R = [r for r in rows if r.get("kind") in ("R-direct", "R-reworded")]
    U = [r for r in R if r.get("wall") == "update"]
    fams = life.get("families") or sorted({r.get("item") for r in U})
    day3 = [d for d in life.get("lived") or [] if d.get("day") == 3]
    re_rows = [r for d in day3 for r in d.get("rows") or [] if r.get("kind") == "reask"]
    lived_all = [r for d in life.get("lived") or [] for r in d.get("rows") or []]
    return {"U": s["update"], "R": h["LW_R"], "E": h["LW_E"],
            "U_f": {f: sum(bool(r.get("ok")) for r in U if r.get("item") == f) for f in fams},
            "fires_f": {f: sum(fired(r) for r in U if r.get("item") == f) for f in fams},
            "fires": sum(fired(r) for r in rows), "fires_update": sum(fired(r) for r in U),
            "fires_sibling": sum(fired(r) for r in rows if r.get("kind") == "sibling"),
            "sibling": s.get("sibling_leak", 0), "sibling_n": s.get("sibling_n", 0),
            "identity": s.get("identity", 0), "swaps": sum(bool(r.get("identity_swap")) for r in R),
            "refusals": sum(bool(rx.search(r.get("brain") or "")) for r in R),
            "open": s.get("open_intrusion", 0), "never_told_leak": s.get("never_told_leak", 0),
            "reask_ok": ((life.get("living") or {}).get("summary") or {}).get("reask_ok", 0),
            "reask_n": len(re_rows), "living_fires": sum(fired(r) for r in re_rows),
            "living_fires_any": sum(fired(r) for r in lived_all)}


def void_of(k, a: dict, b: dict, want_hash) -> list:
    out = []
    for nm, L, on in (("asm", a, True), ("baseline", b, False)):
        if L.get("split") != "test3u":
            out.append(f"{k} {nm}: split {L.get('split')!r}, not test3u")
        tie = (L.get("arms", {}).get("intact") or {}).get("assembly_tie")
        if on and not (tie or {}).get("on"):
            out.append(f"{k} asm: the switch is not on in the intact arm ({tie})")
        if not on and tie is not None and tie.get("on"):
            out.append(f"{k} baseline: the switch is on")
        if not on and any(fired(r) for r in L.get("arms", {}).get("intact", {}).get("rows", [])):
            out.append(f"{k} baseline: a fired tie record")
        if "living" not in L:
            out.append(f"{k} {nm}: no living-phase record")
        pv = L.get("provenance") or {}
        if pv.get("brain_tree_dirty"):
            out.append(f"{k} {nm}: dirty brain/ tree")
        hh = (L.get("bank_sha256") or {}).get("weekly_bank_test3u")
        if want_hash is not None and hh != want_hash:
            out.append(f"{k} {nm}: test3u bank hash {str(hh)[:12]} != frozen {want_hash[:12]}")
    pa, pb = a.get("provenance") or {}, b.get("provenance") or {}
    if pa.get("gpu_name") and pb.get("gpu_name") and pa["gpu_name"] != pb["gpu_name"]:
        out.append(f"{k}: device mismatch asm {pa['gpu_name']!r} vs baseline {pb['gpu_name']!r}")
    if pa.get("code_commit") and pb.get("code_commit") and pa["code_commit"] != pb["code_commit"]:
        out.append(f"{k}: code mismatch asm {pa['code_commit'][:9]} vs baseline {pb['code_commit'][:9]}")
    return out


def evaluate(asm: dict, base: dict, want_hash=None) -> dict:
    """asm, base: {(s, ss): life JSON or None}. want_hash: the frozen test3u bank sha (None = not checked)."""
    void = []
    for k in trunks():
        if asm.get(k) is None:
            void.append(f"asm life {k} missing")
        if base.get(k) is None:
            void.append(f"baseline life {k} missing")
        if asm.get(k) is not None and base.get(k) is not None:
            void += void_of(k, asm[k], base[k], want_hash)
    hs = {(L.get("bank_sha256") or {}).get("weekly_bank_test3u") for d in (asm, base) for L in d.values() if L}
    if len(hs) > 1:
        void.append(f"the lives ran on {len(hs)} different test3u banks")
    out = {"void": void}
    if any(v.endswith("missing") for v in void):
        out["verdict"] = "VOID"
        return out
    cA, cB = {k: counts(asm[k]) for k in trunks()}, {k: counts(base[k]) for k in trunks()}
    lives, fam_gain = [], {}
    for s in SEEDS:
        ks = [(s, s), (s, 1)]
        dU = sum(cA[k]["U"] - cB[k]["U"] for k in ks)
        pfu = sum(cA[k]["fires_update"] for k in ks)
        fams = {}
        for f in cA[ks[0]]["U_f"]:
            dUf = sum(cA[k]["U_f"].get(f, 0) - cB[k]["U_f"].get(f, 0) for k in ks)
            ff = sum(cA[k]["fires_f"].get(f, 0) for k in ks)
            fams[f] = {"dU": dUf, "fires": ff, "gains": bool(dUf > 0 and ff >= 1)}
            if fams[f]["gains"]:
                fam_gain.setdefault(f, []).append(s)
        lf = sum(cA[k]["living_fires"] for k in ks)
        lives.append({"seed": s, "dU": dU, "probe_fires_update": pfu, "gains": bool(dU > 0 and pfu >= 1),
                      "dU_without_update_fire": bool(dU > 0 and pfu < 1),
                      "dR_mean": sum(cA[k]["R"] - cB[k]["R"] for k in ks) / 2,
                      "dE_mean": sum(cA[k]["E"] - cB[k]["E"] for k in ks) / 2,
                      "living_fires": lf, "living_fires_any": sum(cA[k]["living_fires_any"] for k in ks),
                      "d_reask_ok": sum(cA[k]["reask_ok"] - cB[k]["reask_ok"] for k in ks),
                      "fires_sibling": sum(cA[k]["fires_sibling"] for k in ks),
                      "d_sibling": sum(cA[k]["sibling"] - cB[k]["sibling"] for k in ks), "families": fams})
    pool = {m: sum(cA[k][m] for k in trunks()) - sum(cB[k][m] for k in trunks())
            for m in ("U", "R", "E", "sibling", "identity", "swaps", "refusals", "open", "never_told_leak", "reask_ok")}
    n_gain = sum(l["gains"] for l in lives)
    n_liv = sum(l["living_fires"] >= 1 for l in lives)
    rules = {"P": n_gain >= P_NEED, "F": len(fam_gain) >= F_NEED,
             "FN": len(set(fam_gain) & set(NEW_SLOT_FAMILIES)) >= FN_NEED, "S": pool["U"] >= S_MIN,
             "L1": n_liv >= L1_NEED, "L2": pool["reask_ok"] >= L2_MIN, "G1": pool["sibling"] <= G1_MAX,
             "G2": pool["R"] >= G2_MIN, "G3": pool["identity"] >= 0 and pool["swaps"] <= 0,
             "G4": pool["refusals"] <= G4_MAX, "G5": pool["open"] <= G5_MAX}
    a4 = {}
    from brain.eval import life_weekly as LW
    for name, ks in (("ss=s", [(s, s) for s in SEEDS]), ("ss=1", [(s, 1) for s in SEEDS])):
        a4[name] = sum(bool((LW.gate_seed(asm[k]["headline"].get("LW_R"), asm[k]["headline"].get("both_off_R"))
                             or {}).get("pass")) for k in ks)
    failed = [r for r in RULES if not rules[r]]
    if void:
        verdict = "VOID"
    elif not rules["P"]:
        verdict = "FAIL"
    elif failed:
        verdict = "NARROWED"
    else:
        verdict = "PASS"
    out.update({"verdict": verdict, "failed": failed, "rules": rules, "pooled": pool, "lives": lives,
                "lives_gaining": n_gain, "families_gaining": {f: v for f, v in sorted(fam_gain.items())},
                "lives_with_living_fire": n_liv, "a4_reported": a4,
                "pooled_raw": {m: {"asm": sum(cA[k][m] for k in trunks()), "base": sum(cB[k][m] for k in trunks())}
                               for m in ("U", "R", "E", "sibling", "reask_ok", "fires_update", "living_fires",
                                         "living_fires_any", "fires_sibling")}})
    return out


def load(lives_dir: str) -> tuple:
    def rd(p):
        if not os.path.exists(p):
            return None
        with open(p) as fh:
            return json.load(fh)
    asm = {k: rd(os.path.join(lives_dir, NAMES["asm"].format(s=k[0], ss=k[1]) + ".json")) for k in trunks()}
    base = {k: rd(os.path.join(lives_dir, NAMES["base"].format(s=k[0], ss=k[1]) + ".json")) for k in trunks()}
    return asm, base


def render(res: dict) -> str:
    L = [f"asm TEST3U: {res['verdict']}" + (f" (failed: {', '.join(res['failed'])})" if res.get("failed") else "")]
    L += [f"VOID: {v}" for v in res["void"]]
    if "rules" not in res:
        return "\n".join(L)
    p = res["pooled"]
    L.append(f"P lives gaining {res['lives_gaining']}/6 (need {P_NEED}) | F families gaining "
             f"{len(res['families_gaining'])} {res['families_gaining']} (need {F_NEED}) | S pooled dU {p['U']:+d} (need "
             f">= +{S_MIN})")
    L.append(f"L1 lives with a living re-ask fire {res['lives_with_living_fire']}/6 (need {L1_NEED}) | L2 pooled d re-ask "
             f"correct {p['reask_ok']:+d} (need >= 0)")
    L.append(f"G1 sibling {p['sibling']:+d} (<= +{G1_MAX}) | G2 dR {p['R']:+d} (>= {G2_MIN}) | G3 identity "
             f"{p['identity']:+d} swaps {p['swaps']:+d} | G4 refusals {p['refusals']:+d} | G5 open {p['open']:+d} | "
             f"dE {p['E']:+d} (reported) | A4 {res['a4_reported']} (reported)")
    L.append("seed | dU | upd fires | gains | living fires (re-ask/any) | d re-ask ok | d sibling | families (dU/fires)")
    for l in res["lives"]:
        fam = ", ".join(f"{f} {v['dU']:+d}/{v['fires']}" for f, v in l["families"].items())
        L.append(f"{l['seed']} | {l['dU']:+d} | {l['probe_fires_update']} | {l['gains']} | {l['living_fires']}/"
                 f"{l['living_fires_any']} | {l['d_reask_ok']:+d} | {l['d_sibling']:+d} | {fam}")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lives", default=os.path.join(ROOT, "_scratch_cf/test3u/lives"))
    ap.add_argument("--out", default=os.path.join(ROOT, "_scratch_cf/test3u/test3u_eval.json"))
    a = ap.parse_args(argv)
    asm, base = load(a.lives)
    res = evaluate(asm, base, frozen_hash())
    print(render(res))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    return res


if __name__ == "__main__":
    main()
