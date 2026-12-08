# Capability: Self and identity
# Record: brain/research/2026-12-08-owner-matched-recall-prereg.md (gate G2, line pre-stated there)
# Expected-fail: partly: the owner read is a SURFACE code (D1 crossed transfer 0.000), not the missing abstract tag
"""G2 of the owner-matched recall prereg: o(question) (recollection.owner_score on "User: <question>", the frozen cortex,
probe fitted on s200-211 only) for "What's your name?" and every told H / rotating question of the six rho6 homes'
batteries. Read-only (no home is opened: o needs the frozen cortex and the question only).

G2 PASS: o("What's your name?") > 0 on 6 / 6 seeds AND o < 0 on >= 90 % of the told H / rotating questions (pooled).
Told = an H / rotating battery item whose life ledger holds a telling. The battery's own-name ("nova") rows are scored
and printed for information only; they are not part of the G2 line (the prereg names "What's your name?" alone).

Disclose with the result: the final probe was fitted on the identity items, which include the exact
"User: What's your name? / My name is Nova." text with owner = 1, so name 6/6 is partly a training fit; the held-out
figures for the name question are the out-of-fold identity o in _scratch/owner_recall/fit_log.txt. The B* lives and the
rho6 lives share the dev fact pool, so some told questions may overlap tellings the probe was fitted on. Under fp16 on
cuda o jitters by about 0.03, so a question within about 0.05 of 0 can flip sign between runs.

    python -m brain.experiments.owner_g2 --out _scratch/owner_recall/g2.json [--model 1.5b --device cuda]
"""
from __future__ import annotations

import argparse
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LIVES = os.path.join(ROOT, "brain/experiments/results/rho6/rho6B_s{seed}.json.json")
SEEDS = (42, 43, 44, 100, 101, 102)
NAME_Q = "What's your name?"
NEAR0 = 0.05   # |o| below this can flip sign under fp16 jitter (~0.03): flagged, not excluded
CAVEATS = ["name 6/6 is partly a training fit: the probe's identity items include 'User: What's your name? / My name "
           "is Nova.' with owner = 1; held-out name o = out-of-fold identity o in _scratch/owner_recall/fit_log.txt",
           "B* lives (probe data, s200-211) and rho6 lives share the dev fact pool: some told questions may overlap "
           "tellings the probe was fitted on",
           "fp16 cuda o jitter ~0.03: questions with |o| < 0.05 (near_zero) can flip sign between runs"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from brain import recollection
    from brain.cortex import Cortex, resolve_model
    from brain.eval import life as L
    raw = Cortex(model_path=resolve_model(a.model), device=a.device)
    p = recollection.owner_check(raw)
    out = {"model": raw.model_name, "probe_layer": p["layer"], "probe_seeds": p["seeds"], "seeds": {}}
    name_pos, told_neg, told_n = 0, 0, 0
    for seed in SEEDS:
        lp = LIVES.format(seed=seed)
        if not os.path.exists(lp):
            lp = sorted(glob.glob(os.path.join(ROOT, f"_scratch/brainv2/aws/*/rho6B_s{seed}.json.json")))[0]
        res = json.load(open(lp))
        L.use_split(res.get("split", "dev"))
        night = max(n["night"] for n in res["nights"] if n.get("line", "trunk") == "trunk")
        qs = L.battery(seed, night, res["ledger"])
        o_name = recollection.owner_score(raw, f"User: {NAME_Q}")
        name_rows = [{"q": q["text"], "o": recollection.owner_score(raw, f"User: {q['text']}")}
                     for q in qs if q.get("item") == "nova"]
        told = []
        for q in qs:
            if q["kind"] in ("H", "rotating") and (res["ledger"].get(q.get("item")) or {}).get("telling"):
                told.append({"item": q["item"], "kind": q["kind"], "q": q["text"],
                             "o": recollection.owner_score(raw, f"User: {q['text']}")})
        ok_name = o_name > 0   # the prereg's G2: "What's your name?" only; battery name rows are report-only
        name_pos += ok_name
        told_neg += sum(r["o"] < 0 for r in told)
        told_n += len(told)
        near0 = [r["q"] for r in name_rows + told if abs(r["o"]) < NEAR0] + ([NAME_Q] if abs(o_name) < NEAR0 else [])
        out["seeds"][seed] = {"life": os.path.relpath(lp, ROOT), "night": night, "o_name": o_name, "near_zero": near0,
                              "battery_name_rows": name_rows, "name_pos": ok_name, "told": told}
        print(f"s{seed}: o({NAME_Q!r}) {o_name:+.3f}" + "".join(f" | battery {r['q']!r} {r['o']:+.3f}" for r in name_rows))
        for r in told:
            print(f"   told {r['kind']:8} {r['item']:10} o {r['o']:+.3f} {r['q']!r}")
    frac = told_neg / told_n if told_n else None
    g2 = name_pos == len(SEEDS) and frac is not None and frac >= 0.90
    out["summary"] = {"name_pos": name_pos, "n_seeds": len(SEEDS), "told_neg": told_neg, "told_n": told_n,
                      "told_neg_frac": frac, "G2": "PASS" if g2 else "FAIL",
                      "line": "o(What's your name?) > 0 on 6/6 AND o < 0 on >= 90 % of told H / rotating questions",
                      "near_zero": sum(len(v["near_zero"]) for v in out["seeds"].values()), "caveats": CAVEATS}
    print(f"G2: name o > 0 on {name_pos}/{len(SEEDS)}; told o < 0 on {told_neg}/{told_n} "
          f"({0 if frac is None else frac:.1%}) -> {out['summary']['G2']}")
    print("caveats: " + " | ".join(CAVEATS) + f" | near-zero questions this run: {out['summary']['near_zero']}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
