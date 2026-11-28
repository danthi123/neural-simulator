"""Pick and verdict of brain/research/2026-11-28-local-rule-v3q-prereg-DRAFT.md, by DELEGATION: the bundled units are
written to a local directory and the harness's own CLI (`brain.experiments.local_rule_v3q pick` / `score --pick`) reads
them, with all its refusals (missing G0Q / ref / cells, mixed model / commit / prompts / cue set). No rule is restated."""
import json
import re
import shutil
from pathlib import Path

from tools.engine import futility as F


def _dump(bundles, d):
    from brain.experiments import local_rule_v3q as Q
    shutil.rmtree(d, ignore_errors=True)          # only this run's units: no same-commit leftovers
    d.mkdir(parents=True)
    for b in bundles:
        for f, u in b["units"].items():
            Q.atomic_write(str(d / f), u)
    return d


def _call(argv):
    """Run the harness CLI; SystemExit (a refusal) comes back as its message."""
    from brain.experiments import local_rule_v3q as Q
    try:
        Q.main(argv)
    except SystemExit as e:
        if e.code not in (None, 0):
            return str(e.code)
    return None


def pick(dev, ctx):
    from brain.experiments import local_rule_v3q as Q
    d = _dump(dev.values(), Path(ctx["res"]) / "dev_units")
    out = Path(ctx["res"]) / "pick.json"
    out.unlink(missing_ok=True)
    err = _call(["pick", "--dir", str(d), "--out", str(out)])
    if err or not out.exists():
        return {"stop": f"harness pick refused: {err}"}
    p = json.loads(out.read_text())
    if p.get("verdict") == "NEGATIVE-DEV":
        return None                                   # this model's six seeds are not run
    if p.get("verdict") != "PICKED":                  # STOP-G0Q, UNDEFINED-DEV
        return {"stop": f"harness pick verdict {p.get('verdict')}: {p.get('why')}", "harness_pick": p}
    lr, keep = p["pick"]["lr"], p["pick"]["keep"]
    return {"harness_pick": p, "lr": lr, "keep": keep,
            "params": f"--arms {','.join(Q.ARMS)} --lr {lr} --keep {keep} --tag six"}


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
    rep = v.get("report") or {}
    g = (rep.get("graded") or {}).get("v3q") or {}
    pt = rep.get("paraphrase_transfer") or {}
    return {**v, "summary": f"{v['verdict']}; failed clauses {failed}" + (f"; {v['reading']}" if v.get("reading") else "")
            + f"; graded v3q logprob - no_sleep {g.get('mean_logprob_minus_no_sleep')}"
            + f"; eval-cue share {rep.get('eval_cue_gain_share')}" + ("; CAVEAT eval-cue carried"
                                                                       if rep.get("eval_cue_carried") else "")
            + f"; paraphrase v3q - no_sleep {pt.get('v3q_minus_no_sleep')}"}


def futility(partial, pick, ctx, all_seeds):
    """Exact early stop of the six-seed stage (tools/engine/core.py; helpers tools/engine/futility.py). Returns UNDEFINED
    only when `local_rule_v3q.verdict` must return it whatever the missing seeds return, NOT-GO-EARLY only when it cannot
    return a pass word whatever they return (any values under the same instrument and cue set; units the harness's `score`
    would refuse make an ERROR, which this never predicts).

    local_rule_v3q.verdict is: G0Q cue record not passed -> UNDEFINED; else local_rule_v3.verdict on the arms renamed
    (v3q -> v3; gradient_q is report only), word renamed GO-V3 -> GO-V3Q. Both of its UNDEFINED paths give UNDEFINED, so
    FIRES (UNDEFINED) exactly on local_rule_v3's per-seed UNDEFINED exits, on the renamed scored seeds:
      1. a gated value of a gated arm non-finite, or a non-finite v3q adapter_norm (step 1, ANY seed);
      2. a failed core engagement gate (no_sleep norm 0; gradient engaged; v3q engaged), per seed;
      3. the per-seed half of (d): a no_target adapter_norm non-finite or above 1e-6.
    The G0Q check itself is not used (the cue record is read from the first unit of the whole set; it passed at the
    pick, and the cue sha is one instrument). A NEGATIVE is never fixed while a seed is missing (local_rule_v3's first
    exit), so it is not used.

    NOT-GO-EARLY (only when no UNDEFINED is fixed: UNDEFINED-EARLY has priority) when GO-V3Q and GO-SHALLOW are both
    out of reach: local_rule_v3's count clauses on the renamed arms (tools/engine/specs/local_rule_v3.not_go_clauses):
      (b) v3q recall > sham_ctx recall on >= 5 of 6 seeds: fires once 2 scored seeds fail it;
      c_night: no v3q night with generic or held-out KL above 1 (6 of 6): fires once 1 scored seed fails it.
    The G0Q exit only adds UNDEFINED, never a pass. It claims NOTHING about NEGATIVE vs UNDEFINED; never chains 04b.

    NEVER FIRES on a pooled clause: the pooled means are unbounded in the missing values."""
    from brain.experiments import local_rule_v3 as V
    from brain.experiments import local_rule_v3q as Q
    from tools.engine.specs import local_rule_v3 as S3
    got = F.scored_recs(Q, partial, pick, all_seeds, one=("last_layer",))
    if got is None:
        return None
    recs, scored, missing = got
    r = Q._to_v3(recs)
    why = F.nonfinite(V, r, scored, V.GATED_ARMS, V.GATED, "v3") + V.engagement(r, scored)["core"]
    why += [f"(d) per seed: no_target s{s} adapter_norm {r['no_target'][s].get('adapter_norm')} (needs finite and "
            f"<= {V.INERT_NORM})" for s in scored if not (V._finite(r["no_target"][s].get("adapter_norm"))
                                                          and abs(r["no_target"][s]["adapter_norm"]) <= V.INERT_NORM)]
    if why:
        return F.early("UNDEFINED", [_v3q(w) for w in why], scored, missing, F.UNDEFINED_RULE)
    cl = S3.not_go_clauses(V, r, scored, label="v3q")
    return F.not_go(cl, len(V.SEEDS), scored, missing)


def _v3q(text):
    """Rename the arm token v3 -> v3q in a local_rule_v3 reason (whole token only: v3_x, local_rule_v3 and v3q stay)."""
    return re.sub(r"(?<![\w])v3(?![\w])", "v3q", text)
