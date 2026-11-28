"""Pick and verdict of brain/research/2026-11-27-local-rule-v2-prereg.md, by DELEGATION: the bundled units are written to a
local directory and the harness's own CLI (`brain.experiments.local_rule_v2 pick` / `score --pick`) reads them, with all
its refusals (missing cells, mixed model / commit / prompts). No rule is restated here, so a change to the harness's rule
needs no change in this file."""
import json
import shutil
from pathlib import Path

from tools.engine import futility as F


def _dump(bundles, d):
    from brain.experiments import local_rule_v2 as V
    shutil.rmtree(d, ignore_errors=True)          # only this run's units: no same-commit leftovers from a --reset or old grid
    d.mkdir(parents=True)
    for b in bundles:
        for f, u in b["units"].items():
            V.atomic_write(str(d / f), u)
    return d


def _call(argv):
    """Run the harness CLI; SystemExit (a refusal) comes back as its message."""
    from brain.experiments import local_rule_v2 as V
    try:
        V.main(argv)
    except SystemExit as e:
        if e.code not in (None, 0):
            return str(e.code)
    return None


def pick(dev, ctx):
    from brain.experiments import local_rule_v2 as V
    d = _dump(dev.values(), Path(ctx["res"]) / "dev_units")
    out = Path(ctx["res"]) / "pick.json"
    out.unlink(missing_ok=True)
    err = _call(["pick", "--dir", str(d), "--out", str(out)])
    if err or not out.exists():
        return {"stop": f"harness pick refused: {err}"}
    p = json.loads(out.read_text())
    if p.get("verdict") == "NEGATIVE-DEV":
        return None                                   # this model's six seeds are not run
    if p.get("verdict") != "PICKED":
        return {"stop": f"harness pick verdict {p.get('verdict')}", "harness_pick": p}
    lr, tau = p["pick"]["lr"], p["pick"]["tau"]
    return {"harness_pick": p, "lr": lr, "tau": tau,
            "params": f"--arms {','.join(V.ARMS)} --lr {lr} --tau {tau} --tag six"}


def verdict(six, pick, ctx):
    d = _dump(six.values(), Path(ctx["res"]) / "six_units")
    pf, out = Path(ctx["res"]) / "pick.json", Path(ctx["res"]) / "harness_verdict.json"
    pf.write_text(json.dumps(pick["harness_pick"]))
    out.unlink(missing_ok=True)
    err = _call(["score", "--dir", str(d), "--tag", "six", "--out", str(out), "--pick", str(pf)])
    if err or not out.exists():
        return {"verdict": "ERROR", "summary": f"harness score refused: {err}"}
    v = json.loads(out.read_text())
    failed = [k for k, ok in (v.get("clauses") or {}).items() if not ok]
    return {**v, "summary": f"{v['verdict']}; failed clauses {failed}"}



def futility(partial, pick, ctx, all_seeds):
    """Exact early stop of the six-seed stage (tools/engine/core.py; helpers tools/engine/futility.py). Returns UNDEFINED
    only when `local_rule_v2.verdict` must return it whatever the missing seeds return, NOT-GO-EARLY only when it cannot
    return a pass word whatever they return (any values under the same instrument; units the harness's `score`
    would refuse make an ERROR, which this never predicts).

    FIRES (UNDEFINED) when a scored seed has
      1. a gated value (recall, false_recall, generic_kl, heldout_kl) of ANY arm non-finite, or a non-finite v2
         adapter_norm: step 1 returns UNDEFINED if ANY seed has one; or
      2. a v2 adapter_norm of zero: then step 1 returns UNDEFINED or, all values finite, the second exit does ("v2
         adapter norm zero" on ANY seed); nothing between the two returns another word.
    A missing seed can only add reasons. The control-engagement gate is NOT used: it ranks after the core NEGATIVE,
    which pooled clauses decide. A NEGATIVE is never fixed while a seed is missing (the first exit is "any gated value
    non-finite on any seed -> UNDEFINED"), so it is not used.

    NOT-GO-EARLY (only when no UNDEFINED is fixed: UNDEFINED-EARLY has priority) when every GO word is out of reach on
    a per-seed count clause. GO-V2, GO-PLAIN-LOCAL and GO-NONSPECIFIC all need the core, which includes
      (b) v2 recall > v2_shuffled recall on >= SHUF_SEEDS (5) of 6 seeds: fires once 2 scored seeds fail it (a tie
          fails, as in the harness).
    A comparison of the scored seed's own finite values, fixed whatever the missing seeds return. The (f) and (g) win
    counts are NOT used: failing (f) gives GO-PLAIN-LOCAL and failing (g) GO-NONSPECIFIC, both pass words. It claims
    NOTHING about NEGATIVE vs UNDEFINED, and never chains 04b (the ladder maps NEGATIVE to 04b; an early word never
    chains).

    NEVER FIRES on a pooled clause: (a), (c1), (c2), (d), the (f) / (g) ratios, mean gradient recall >= 2 and mean
    v2_shuffled recall <= 1 are pooled over six seeds and unbounded."""
    from brain.experiments import local_rule_v2 as T
    rec_of = lambda u: {**dict(u["result"]), **({"subspace": u["subspace"]} if u.get("subspace") is not None else {})}
    got = F.scored_recs(T, partial, pick, all_seeds, rec_of=rec_of)
    if got is None:
        return None
    recs, scored, missing = got
    why = F.nonfinite(T, recs, scored, T.ARMS, T.GATED, "v2")
    why += [f"v2 s{s} adapter_norm zero" for s in scored
            if T._finite(recs["v2"][s].get("adapter_norm")) and recs["v2"][s]["adapter_norm"] == 0]
    if why:
        return F.early("UNDEFINED", why, scored, missing, F.UNDEFINED_RULE)
    beats = lambda r, s: r["v2"][s]["recall"] > r["v2_shuffled"][s]["recall"]
    return F.not_go([("(b) v2 > v2_shuffled", T.SHUF_SEEDS, F.lost(recs, scored, beats))], len(T.SEEDS), scored, missing)
