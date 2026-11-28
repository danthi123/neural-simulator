"""Form gate of brain/research/2026-11-28-kv-write-prereg-DRAFT.md ("Run order", step 2), by DELEGATION: the 3 bundled
dev jobs (ref + the two kv_grad_value jobs) are written to a local directory and the harness's own
`brain.experiments.kv_write formgate` reads them (it calls `kv_write.form_gate`, with its refusals). No rule is
restated here. This module only checks that the units are the 3 registered form-gate jobs (a preconditions block,
tools.verdict.Verdict) and maps the outcome:

    harness refused, or a precondition unmet  -> UNDEFINED-DEV
    else the harness word                      -> PROCEED / FORM-LIMIT-DEV / UNDEFINED-DEV

The result is written to form_gate.json. pick then always STOPS the chain (engine word HOLD-DEV, the form-gate word in
the summary). There is no six-seed stage and no ladder: after a PROCEED the 12-cell grid (kv_write_01b) is launched by
hand after review."""
import json
import shutil
from pathlib import Path

from tools.verdict import UNDEFINED, Verdict

JOBS = ("ref", "gv_l045_w1", "gv_l45_w1")
WORDS = ("PROCEED", "FORM-LIMIT-DEV", "UNDEFINED-DEV")
OUT = "form_gate.json"


def _dump(bundles, d):
    from brain.experiments import kv_write as T
    shutil.rmtree(d, ignore_errors=True)          # only this run's units: no same-commit leftovers
    d.mkdir(parents=True)
    for b in bundles:
        for f, u in b["units"].items():
            T.atomic_write(str(d / f), u)
    return d


def _call(argv):
    """Run the harness CLI; SystemExit (a refusal) comes back as its message."""
    from brain.experiments import kv_write as T
    try:
        T.main(argv)
    except SystemExit as e:
        if e.code not in (None, 0):
            return str(e.code)
    return None


def checks(dev, ctx):
    """The preconditions block: the units are the 3 registered form-gate jobs (read from the units, never typed)."""
    from brain.experiments import kv_write as T
    v = Verdict(f"kv_write form gate {ctx.get('spec', '')}".strip())
    units = [u for b in dev.values() for u in (b.get("units") or {}).values() if isinstance(u, dict)]
    v.require("dev jobs are exactly ref, gv_l045_w1, gv_l45_w1", sorted(dev), sorted(JOBS))
    ref = [u for u in units if u.get("tag") == "ref"]
    gv = [u for u in units if u.get("arm") == "kv_grad_value"]
    v.require("ref units are no_sleep and gradient", sorted(u.get("arm") for u in ref), sorted(T.REF_ARMS))
    v.require("one kv_grad_value unit per registered dev layer set",
              sorted(tuple(u.get("layers") or ()) for u in gv), sorted(tuple(x) for x in T.DEV_LAYERS))
    v.require("no other arm in the form-gate units", sorted({u.get("arm") for u in units} - {*T.REF_ARMS, "kv_grad_value"}), [])
    for u in gv:
        t = u.get("tag")
        v.knob(f"{t} value", requested="grad", applied=u.get("value"))
        v.knob(f"{t} window", requested=1, applied=u.get("window"))
        v.knob(f"{t} shrink", requested=1.0, applied=u.get("shrink"))
    v.require("every unit on the dev seed", sorted({u.get("seed") for u in units}), [T.DEV_SEED])
    v.require("every unit on the fixed dev facts", sorted({u.get("facts", "fixed") for u in units}), ["fixed"])
    one = lambda k: len({json.dumps(u.get(k)) for u in units}) == 1 if units else None
    v.require("one model across the units", one("model_id"))
    v.require("one prompts list across the units", one("prompts_sha256"))
    commits = {u.get("commit") for u in units}
    v.require("one non-empty commit across the units", (len(commits) == 1 and None not in commits and "" not in commits)
              if units else None)
    want = ctx.get("commit")
    if want and len(commits) == 1 and None not in commits:
        c = next(iter(commits))
        v.require("unit commit is the engine state's commit", bool(c) and (want.startswith(c) or c.startswith(want)),
                  note=f"units {c}, engine {want}")
    v.disabled("keep term of the backprop value", "kv_grad_value has no keep term; its drift is not judged at the form "
               "gate, only its recall (prereg Run order)")
    return v


def decide(harness, err, v):
    """(word, reason) from the harness result (or its refusal) and the preconditions Verdict."""
    d = v.decide(go=(harness or {}).get("verdict") == "PROCEED", verbose=False)
    if err or not harness:
        return "UNDEFINED-DEV", f"harness formgate refused: {err}", d
    if d["status"] == UNDEFINED:
        return "UNDEFINED-DEV", "preconditions unmet: " + "; ".join(d["undefined_reasons"]), d
    w = harness.get("verdict")
    if w not in WORDS:
        return "UNDEFINED-DEV", f"harness word {w!r} not in {WORDS}", d
    return w, harness.get("why") or "", d


def form_gate(dev, ctx):
    """Run the gate: dump units, call the harness, check, map. Writes and returns the form_gate.json record."""
    res = Path(ctx["res"])
    d = _dump(dev.values(), res / "dev_units")
    out = res / "harness_formgate.json"
    out.unlink(missing_ok=True)
    err = _call(["formgate", "--dir", str(d), "--out", str(out)])
    harness = json.loads(out.read_text()) if (not err and out.exists()) else None
    word, why, d = decide(harness, err, checks(dev, ctx))
    rec = {"verdict": word, "why": why, "harness": harness, "preconditions": d["preconditions"],
           "preconditions_status": d["status"], "undefined_reasons": d["undefined_reasons"],
           "disabled_processes": d["disabled_processes"], "next": {
               "PROCEED": "run the 12-cell grid (kv_write_01b) by hand after review",
               "FORM-LIMIT-DEV": "the 12 cells are not run; read as 'NEGATIVE, form-limit' (prereg Decision table)",
               "UNDEFINED-DEV": "diagnose, amend the prereg, re-run the form gate"}[word]}
    res.mkdir(parents=True, exist_ok=True)
    (res / OUT).write_text(json.dumps(rec, indent=1, default=str))
    return rec


def pick(dev, ctx):
    rec = form_gate(dev, ctx)
    h = rec["harness"] or {}
    nums = f"best gv recall {h.get('best_gv_recall')} vs bar {h.get('floor')}; gv recalls {h.get('gv_recalls')}"
    # always a stop: no six seeds and no ladder from the form gate (the engine reports HOLD-DEV with this summary)
    return {"stop": f"FORM GATE {rec['verdict']}: {nums}" + (f"; {rec['why']}" if rec["why"] else "")
                    + f"; next: {rec['next']}", "form_gate": rec}


def preconditions(results, ctx):
    """Engine hook: the form gate's own checks travel into the engine's verdict.json block."""
    fg = (results.get("pick") or {}).get("form_gate") or {}
    return [(f"form gate: {c['name']}", c["ok"], c["detail"]) for c in fg.get("preconditions") or []]


def verdict(six, pick, ctx):
    """Never reached: pick always stops before the six-seed stage."""
    return {"verdict": "ERROR", "summary": "kv_write_formgate_01b has no six-seed stage; pick should have stopped"}
