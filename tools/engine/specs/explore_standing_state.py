"""EXPLORE explore_standing_state_01b (brain/experiments/standing_state.py): no pick, no verdict.
summarize() reads the one unit a job wrote (one arm, one seed; brain/experiments/three_factor_sleep.py run, arm
"standing" or a reference arm) and returns the table's numbers, recall per unit of drift made readable. Nothing gated."""


def _per(x, d):
    return round(x / d, 2) if isinstance(x, (int, float)) and isinstance(d, (int, float)) and d > 0 else None


def summarize(bundle, ctx):
    units = list((bundle.get("units") or {}).values())
    if len(units) != 1:
        raise ValueError(f"expected one unit per job, got {len(units)}")
    u = units[0]
    r, e = u.get("result") or {}, u.get("engagement") or {}
    ss = e.get("standing") or {}
    rec, hk, gk = r.get("recall"), r.get("heldout_kl_dev"), r.get("generic_kl")
    return {"arm": u.get("arm"), "recall/12": rec, "false_recall": r.get("false_recall"),
            "paraphrase": r.get("paraphrase"), "generic_kl": gk, "heldout_kl_dev": hk,
            "recall_per_heldout_kl": _per(rec, hk), "recall_per_generic_kl": _per(rec, gk),
            "answer_logprob": r.get("answer_logprob"), "answer_top10": r.get("answer_top10"),
            "adapter_norm": r.get("adapter_norm"), "backwards": e.get("backwards"),
            "ss_gain": ss.get("gain"), "ss_combine": ss.get("combine"), "ss_layers": ss.get("layers"),
            "standing_norm": ss.get("standing_norm"), "common_share": ss.get("common_share"),
            "pairwise_cos": ss.get("pairwise_cos_mean"),
            "seconds": round(u["elapsed_s"], 1) if isinstance(u.get("elapsed_s"), (int, float)) else None}
