"""EXPLORE explore_recall_drift_01b (brain/research/2026-11-29-recall-per-drift-candidates.md): no pick, no verdict.
summarize() reads the one unit a job wrote (one arm, one seed; brain/experiments/three_factor_sleep.py run with the
recall_drift switches) and returns the table's numbers, with recall per unit of drift made readable. Nothing is gated."""


def _per(x, d):
    return round(x / d, 2) if isinstance(x, (int, float)) and isinstance(d, (int, float)) and d > 0 else None


def summarize(bundle, ctx):
    units = list((bundle.get("units") or {}).values())
    if len(units) != 1:
        raise ValueError(f"expected one unit per job, got {len(units)}")
    u = units[0]
    r, e = u.get("result") or {}, u.get("engagement") or {}
    rd = e.get("recall_drift") or {}
    rec, hk, gk = r.get("recall"), r.get("heldout_kl_dev"), r.get("generic_kl")
    return {"arm": u.get("arm"), "recall/12": rec, "false_recall": r.get("false_recall"),
            "paraphrase": r.get("paraphrase"), "generic_kl": gk, "heldout_kl_dev": hk,
            "recall_per_heldout_kl": _per(rec, hk), "recall_per_generic_kl": _per(rec, gk),
            "replay_start": e.get("loss_start"), "replay_end": e.get("replay_end"), "adapter_norm": r.get("adapter_norm"),
            "answer_logprob": r.get("answer_logprob"), "steps_run": e.get("steps_run"),
            "gain_top_share": rd.get("gain_top_share"), "n_dreams": rd.get("n_dreams"),
            "seconds": round(u["elapsed_s"], 1) if isinstance(u.get("elapsed_s"), (int, float)) else None}
