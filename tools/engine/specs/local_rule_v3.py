"""Pick and verdict of brain/research/2026-11-27-local-rule-v3-prereg.md, by DELEGATION: the bundled units are written to a
local directory and the harness's own CLI (`brain.experiments.local_rule_v3 pick` / `score --pick`) reads them, with all
its refusals (missing G0 / ref / cells, mixed model / commit / prompts). No rule is restated here."""
import json
import shutil
from pathlib import Path

from tools.engine import futility as F


def _dump(bundles, d):
    from brain.experiments import local_rule_v3 as V
    shutil.rmtree(d, ignore_errors=True)          # only this run's units: no same-commit leftovers
    d.mkdir(parents=True)
    for b in bundles:
        for f, u in b["units"].items():
            V.atomic_write(str(d / f), u)
    return d


def _call(argv):
    """Run the harness CLI; SystemExit (a refusal) comes back as its message."""
    from brain.experiments import local_rule_v3 as V
    try:
        V.main(argv)
    except SystemExit as e:
        if e.code not in (None, 0):
            return str(e.code)
    return None


def pick(dev, ctx):
    from brain.experiments import local_rule_v3 as V
    d = _dump(dev.values(), Path(ctx["res"]) / "dev_units")
    out = Path(ctx["res"]) / "pick.json"
    out.unlink(missing_ok=True)
    err = _call(["pick", "--dir", str(d), "--out", str(out)])
    if err or not out.exists():
        return {"stop": f"harness pick refused: {err}"}
    p = json.loads(out.read_text())
    if p.get("verdict") == "NEGATIVE-DEV":
        return None                                   # this model's six seeds are not run
    if p.get("verdict") != "PICKED":                  # STOP-G0, UNDEFINED-DEV
        return {"stop": f"harness pick verdict {p.get('verdict')}: {p.get('why')}", "harness_pick": p}
    lr, keep = p["pick"]["lr"], p["pick"]["keep"]
    return {"harness_pick": p, "lr": lr, "keep": keep,
            "params": f"--arms {','.join(V.ARMS)} --lr {lr} --keep {keep} --tag six"}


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
    only when `local_rule_v3.verdict` must return it whatever the missing seeds return, NOT-GO-EARLY only when it cannot
    return a pass word whatever they return (any values under the same instrument; units the harness's `score`
    would refuse make an ERROR, which this never predicts).

    FIRES (UNDEFINED) when a scored seed has
      1. a gated value (recall, false_recall, generic_kl, heldout_kl) of a gated arm non-finite, or a non-finite v3
         adapter_norm: step 1 returns UNDEFINED if ANY seed has one;
      2. a failed core engagement gate (`engagement(...)["core"]`, per seed: no_sleep norm 0; gradient norm > 0 and
         loss end < start; v3 engaged; the core part does not read last_layer); or
      3. the per-seed half of (d): a no_target adapter_norm non-finite or above 1e-6.
    With 2 or 3, step 1 returns UNDEFINED or, all values finite, step 1b does (ANY seed). Every exit before step 1b is
    UNDEFINED, so the word is fixed; a missing seed can only add reasons. The (d) recall mean is pooled: not used.
    A NEGATIVE is never fixed while a seed is missing (the first exit is "any gated value non-finite on any seed ->
    UNDEFINED"), so it is not used.

    NOT-GO-EARLY (only when no UNDEFINED is fixed: UNDEFINED-EARLY has priority) when GO-V3 and GO-SHALLOW are both
    out of reach on a per-seed count clause; both are exits after the core and (b), so both need
      (b) v3 recall > sham_ctx recall on >= WIN_SEEDS (5) of 6 seeds: fires once 2 scored seeds fail it (a tie fails,
          as in the harness);
      c_night: no v3 night with generic or held-out KL above KL_NIGHT_MAX (1), 6 of 6 seeds: fires once 1 scored seed
          fails it.
    Each is a comparison of the scored seed's own finite values, fixed whatever the missing seeds return. It claims
    NOTHING about NEGATIVE vs UNDEFINED, and never chains 04b.

    NEVER FIRES on a pooled clause: (a), (c) generic and held-out, (d) recall mean, (e), mean gradient recall >= 2, the
    sham mean and v3 - top_only are pooled over six seeds and unbounded."""
    from brain.experiments import local_rule_v3 as T
    got = F.scored_recs(T, partial, pick, all_seeds, one=("last_layer",))
    if got is None:
        return None
    recs, scored, missing = got
    why = F.nonfinite(T, recs, scored, T.GATED_ARMS, T.GATED, "v3") + T.engagement(recs, scored)["core"]
    why += [f"(d) per seed: no_target s{s} adapter_norm {recs['no_target'][s].get('adapter_norm')} (needs finite and "
            f"<= {T.INERT_NORM})" for s in scored if not (T._finite(recs["no_target"][s].get("adapter_norm"))
                                                          and abs(recs["no_target"][s]["adapter_norm"]) <= T.INERT_NORM)]
    if why:
        return F.early("UNDEFINED", why, scored, missing, F.UNDEFINED_RULE)
    return F.not_go(not_go_clauses(T, recs, scored), len(T.SEEDS), scored, missing)


def not_go_clauses(T, recs, scored, label="v3"):
    """The per-seed count clauses both v3 pass words need, on v3 arm names; `label` names the v3 arm in the clause
    text (local_rule_v3q passes "v3q" for its renamed arms)."""
    beats = lambda r, s: r["v3"][s]["recall"] > r["sham_ctx"][s]["recall"]
    night = lambda r, s: r["v3"][s]["generic_kl"] <= T.KL_NIGHT_MAX and r["v3"][s]["heldout_kl"] <= T.KL_NIGHT_MAX
    return [(f"(b) {label} > sham_ctx", T.WIN_SEEDS, F.lost(recs, scored, beats)),
            (f"c_night ({label} generic and held-out KL <= {T.KL_NIGHT_MAX})", len(T.SEEDS), F.lost(recs, scored, night))]
