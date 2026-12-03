"""EXPLORE explore_resonant_engram_01b (brain/experiments/resonant_engram.py): no pick, no verdict.
summarize() reads the one unit a job wrote (one arm, one seed; brain/experiments/three_factor_sleep.py run, an RSE arm
or a reference with --echo-diag) and returns the numbers the prereg's pre-stated lines read. Nothing gated here."""


def summarize(bundle, ctx):
    units = list((bundle.get("units") or {}).values())
    if len(units) != 1:
        raise ValueError(f"expected one unit per job, got {len(units)}")
    u = units[0]
    r, e = u.get("result") or {}, u.get("engagement") or {}
    rs = e.get("rse") or {}
    d, b, n = rs.get("diag") or {}, rs.get("bank") or {}, rs.get("null") or {}
    return {"arm": u.get("arm"), "gain": rs.get("gain"), "p": rs.get("p"),
            "recall/12": r.get("recall"), "paraphrase": r.get("paraphrase"), "false_recall": r.get("false_recall"),
            "dev_never_false": r.get("dev_never_false_recall"), "echo/24": r.get("echo"),
            "generic_kl": r.get("generic_kl"), "heldout_kl_dev": r.get("heldout_kl_dev"),
            "answer_logprob": r.get("answer_logprob"), "answer_top10": r.get("answer_top10"),
            "own_fire": d.get("told_own_fire"), "wrong_fire": d.get("told_wrong_fire"),
            "para_own_fire": d.get("para_own_fire"), "never_fire": d.get("never_fire"),
            "heldout_turn_fire": d.get("heldout_turn_fire"), "echo_stmt_fire": d.get("echo_stmt_fire"),
            "null_fire": n.get("fire_after_margin"), "common_share_raw": b.get("common_share_raw"),
            "common_share_deframed": b.get("common_share_deframed"), "adapter_norm": r.get("adapter_norm"),
            "backwards": e.get("backwards"),
            "seconds": round(u["elapsed_s"], 1) if isinstance(u.get("elapsed_s"), (int, float)) else None}
