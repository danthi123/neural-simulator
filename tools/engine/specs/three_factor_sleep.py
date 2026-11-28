"""Pick and verdict of brain/research/2026-11-28-three-factor-sleep-prereg.md, by DELEGATION: the bundled units are
written to a local directory and the harness's own CLI (`brain.experiments.three_factor_sleep pick` / `score --pick`)
reads them, with all its refusals (missing refs / cells, mixed model / commit / prompts / config). No rule is restated
here."""
import json
import shutil
from pathlib import Path

from tools.engine import futility as F


def _dump(bundles, d):
    from brain.experiments import three_factor_sleep as T
    shutil.rmtree(d, ignore_errors=True)          # only this run's units: no same-commit leftovers
    d.mkdir(parents=True)
    for b in bundles:
        for f, u in b["units"].items():
            T.atomic_write(str(d / f), u)
    return d


def _call(argv):
    """Run the harness CLI; SystemExit (a refusal) comes back as its message."""
    from brain.experiments import three_factor_sleep as T
    try:
        T.main(argv)
    except SystemExit as e:
        if e.code not in (None, 0):
            return str(e.code)
    return None


def pick(dev, ctx):
    from brain.experiments import three_factor_sleep as T
    d = _dump(dev.values(), Path(ctx["res"]) / "dev_units")
    out = Path(ctx["res"]) / "pick.json"
    out.unlink(missing_ok=True)
    err = _call(["pick", "--dir", str(d), "--out", str(out)])
    if err or not out.exists():
        return {"stop": f"harness pick refused: {err}"}
    p = json.loads(out.read_text())
    if p.get("verdict") in ("NEGATIVE-DEV", "KILL-DEV"):
        # the engine then writes its own pick.json ("NEGATIVE-DEV") over this one, so the harness's word (KILL-DEV
        # retires the method at this budget, NEGATIVE-DEV does not) is kept in harness_pick_dev.json
        shutil.copyfile(out, Path(ctx["res"]) / "harness_pick_dev.json")
        return None                                   # this model's six seeds are not run
    if p.get("verdict") != "PICKED":                  # UNDEFINED-DEV
        return {"stop": f"harness pick verdict {p.get('verdict')}: {p.get('why')}", "harness_pick": p}
    lr, sg = p["pick"]["lr"], p["pick"]["sigma"]
    return {"harness_pick": p, "lr": lr, "sigma": sg,
            "params": f"--arms {','.join(T.ARMS)} --lr {lr} --sigma {sg} --tag six"}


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
    return {**v, "summary": f"{v['verdict']}; failed clauses {failed}" + (f"; {v['reading']}" if v.get("reading") else "")}



def futility(partial, pick, ctx, all_seeds):
    """Exact early stop of the six-seed stage (tools/engine/core.py; helpers tools/engine/futility.py). Returns UNDEFINED
    only when `three_factor_sleep.verdict` must return it whatever the missing seeds return, NOT-GO-EARLY only when it cannot
    return a pass word whatever they return (any values under the same instrument; units the harness's `score`
    would refuse make an ERROR, which this never predicts).

    FIRES (UNDEFINED) when a scored seed has
      1. a gated value (recall, false_recall, generic_kl, heldout_kl) of a gated arm non-finite, or a non-finite
         three_factor adapter_norm: step 1 returns UNDEFINED if ANY seed has one; or
      2. a failed core engagement gate (`engagement(...)["core"]`, a per-seed check: no_sleep norm 0; gradient norm > 0
         and loss end < start; three_factor engaged): then step 1 returns UNDEFINED or, all values finite, step 1b does
         (its reasons list ANY failing seed).
    Every exit before step 1b is UNDEFINED, so the word is fixed; a missing seed can only add reasons. A NEGATIVE or
    KILL is never fixed while a seed is missing (a missing seed returning NaN turns it UNDEFINED), so neither is used.

    NOT-GO-EARLY (only when no UNDEFINED is fixed: UNDEFINED-EARLY has priority) when GO-TF is out of reach on a
    per-seed count clause. GO-TF is the last exit of the verdict and needs, among the rest, all of
      (b) three_factor recall > tf_shuffled recall on >= WIN_SEEDS (5) of 6 seeds (b_shuffled), and the same against
          tf_wrong_sign (b_wrong_sign): fires once 2 scored seeds fail one of them (a tie fails, as in the harness);
      c_night: no three_factor night with generic or held-out KL above KL_NIGHT_MAX (1), i.e. 6 of 6 seeds: fires once
          1 scored seed fails it.
    Each is a comparison of the scored seed's own finite values (step 1 already returned UNDEFINED otherwise), fixed
    whatever the missing seeds return; GO-TF is the only pass word of `verdict` (the ladder's GO), so no completion
    passes. It claims NOTHING about NEGATIVE vs KILL vs UNDEFINED: a missing seed returning NaN still makes the full run
    UNDEFINED, an unmet kill rule KILL. Never chains 04b.

    NEVER FIRES on a pooled clause: (a), (c) generic and held-out, (e), the kill means, mean gradient recall >= 2 and the
    control means <= no_sleep + 1 are pooled over six seeds and unbounded in the missing values."""
    from brain.experiments import three_factor_sleep as T
    got = F.scored_recs(T, partial, pick, all_seeds)
    if got is None:
        return None
    recs, scored, missing = got
    why = F.nonfinite(T, recs, scored, T.GATED_ARMS, T.GATED, "three_factor") + T.engagement(recs, scored)["core"]
    if why:
        return F.early("UNDEFINED", why, scored, missing, F.UNDEFINED_RULE)
    beats = lambda ctl: (lambda r, s: r["three_factor"][s]["recall"] > r[ctl][s]["recall"])
    night = lambda r, s: (r["three_factor"][s]["generic_kl"] <= T.KL_NIGHT_MAX
                          and r["three_factor"][s]["heldout_kl"] <= T.KL_NIGHT_MAX)
    n = len(T.SEEDS)
    return F.not_go([("(b) three_factor > tf_shuffled", T.WIN_SEEDS, F.lost(recs, scored, beats("tf_shuffled"))),
                     ("(b) three_factor > tf_wrong_sign", T.WIN_SEEDS, F.lost(recs, scored, beats("tf_wrong_sign"))),
                     (f"c_night (three_factor generic and held-out KL <= {T.KL_NIGHT_MAX})", n,
                      F.lost(recs, scored, night))], n, scored, missing)
