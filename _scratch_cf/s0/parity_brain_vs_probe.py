"""Brain(recall_assembly_tie) vs the lw_probe asm arm on ONE real dev trunk (GPU; queue it, do not run it on CPU: 1.5B).

    cd <worktree> && python _scratch_cf/s0/parity_brain_vs_probe.py [--trunk brain_data/_lw4_on_ss42_s42/trunk]
        [--seed 42] [--sleep-seed 42] [--banked _scratch_cf/s0/runs_0c/_lw4_on_ss42_s42.json]
        [--out _scratch_cf/s0/parity_brain_vs_probe_ss42_s42.json] [--device cuda]

In ONE process on the same cortex (so GPU numerics are shared):
  A. the Brain switch: lw_probe arm 'repro' with --brain-kw = the explicit default stack + recall_assembly_tie True
     (the trunk was lived without the switch, so the Brain builds its pair table lazily: record table 'lazy: ...');
  B. the probe arm: lw_probe arm 'asm' with the explicit default stack (the 0c arm, re-run now).
Compared with each other and with the banked 0c asm arm (runs_0c), on the fired set, the winner, G, pair z and the
reply of every fired row, and the reply of every row.

PASS (printed, and 'pass' in the JSON) =
  1. A and B fire on the identical qids with identical winners, G and pair z (|dz| < 1e-6), and speak identical
     replies on every row;
  2. A's fired set equals the banked 0c asm fired set of this trunk (the 0c engagement set restricted to the trunk:
     ['R-reworded:u_car'] on _lw4_on_ss42_s42), with the same winners;
  3. the trunk hash is unchanged.
Reported, not gated: A vs banked reply mismatches (cross-run GPU drift; the 0c repro arm matched c6 on 718/720 rows).
"""
import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

STACK = {"recall_choice": "hwq_led", "recall_led_gain": 0.5,
         "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}


def fires(rows):
    out = {}
    for r in rows:
        ax = (r.get("recall_choice") or {}).get("asm")
        if ax and ax["fired"]:
            out[r["qid"]] = {"winner": ax["winner"], "G": ax["G"], "pair_z": ax["pair_z"], "reply": r["brain"],
                             "table": ax.get("table"), "took": r["recall_choice"].get("took"),
                             "led_gain": r["recall_choice"].get("led_gain")}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--trunk", default="brain_data/_lw4_on_ss42_s42/trunk")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sleep-seed", type=int, default=42)
    ap.add_argument("--banked", default="_scratch_cf/s0/runs_0c/_lw4_on_ss42_s42.json")
    ap.add_argument("--out", default="_scratch_cf/s0/parity_brain_vs_probe_ss42_s42.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model", default="1.5b")
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    from brain.cortex import Cortex, resolve_model
    from brain.experiments import lw_probe as P
    cortex = Cortex(model_path=resolve_model(a.model), device=a.device)
    base = {"sleep_seed": a.sleep_seed, **STACK}
    work = os.path.join(os.path.dirname(os.path.abspath(a.out)), "parity_work")
    A = P.run_arms(a.trunk, cortex, a.seed, ["repro"], {**base, "recall_assembly_tie": True}, work=work + "_brain")
    B = P.run_arms(a.trunk, cortex, a.seed, ["asm"], base, work=work + "_probe")
    ra, rb = A["arms"]["repro"]["rows"], B["arms"]["asm"]["rows"]
    fa, fb = fires(ra), fires(rb)
    banked = json.load(open(a.banked))["arms"]["asm"]
    fk = fires(banked["rows"])
    same_fire = sorted(fa) == sorted(fb) and all(
        fa[q]["winner"] == fb[q]["winner"] and fa[q]["G"] == fb[q]["G"]
        and abs(fa[q]["pair_z"] - fb[q]["pair_z"]) < 1e-6 for q in fa)
    rep_ab = [r["qid"] for r, s in zip(ra, rb) if r["qid"] != s["qid"] or r["brain"] != s["brain"]]
    same_banked = sorted(fa) == sorted(fk) == sorted(banked["asm"]["fired_qids"]) and all(
        fa[q]["winner"] == fk[q]["winner"] for q in fa)
    kb = {r["qid"]: r["brain"] for r in banked["rows"]}
    rep_ak = [r["qid"] for r in ra if kb.get(r["qid"]) != r["brain"]]
    unchanged = A["trunk_unchanged"] and B["trunk_unchanged"]
    res = {"trunk": a.trunk, "seed": a.seed, "sleep_seed": a.sleep_seed, "provenance": A.get("provenance"),
           "brain_switch_fires": fa, "probe_asm_fires": fb, "banked_0c_fires": fk,
           "check_1_brain_eq_probe_fires": same_fire, "check_1_reply_mismatch_qids": rep_ab,
           "check_2_brain_eq_banked_fires": same_banked, "check_3_trunk_unchanged": unchanged,
           "report_brain_vs_banked_reply_mismatch_qids": rep_ak,
           "brain_assembly_tie": A["arms"]["repro"].get("assembly_tie"),
           "brain_headline": A["arms"]["repro"]["headline"], "probe_headline": B["arms"]["asm"]["headline"],
           "banked_headline": banked["headline"]}
    res["pass"] = bool(same_fire and not rep_ab and same_banked and unchanged)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"parity {'PASS' if res['pass'] else 'FAIL'}: brain fires {sorted(fa)} probe {sorted(fb)} banked {sorted(fk)}; "
          f"reply mismatches brain-vs-probe {len(rep_ab)} brain-vs-banked {len(rep_ak)}; trunk unchanged {unchanged}")
    return res


if __name__ == "__main__":
    sys.exit(0 if main()["pass"] else 1)
