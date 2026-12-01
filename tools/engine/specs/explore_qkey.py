"""EXPLORE explore_qkey_01b (brain/experiments/qkey_sleep.py; brain/research/2026-12-01-rescope-plan.md, Study 1 as
rescoped in its "Review status"): no pick, no verdict. summarize() reads the one unit a job wrote (one arm, one lr,
one seed) and returns the table's numbers; the pre-stated read is in the spec header and is applied by hand."""


def _per(x, d):
    return round(x / d, 2) if isinstance(x, (int, float)) and isinstance(d, (int, float)) and d > 0 else None


def summarize(bundle, ctx):
    units = list((bundle.get("units") or {}).values())
    if len(units) != 1:
        raise ValueError(f"expected one unit per job, got {len(units)}")
    u = units[0]
    r, e, d = u.get("result") or {}, u.get("engagement") or {}, u.get("day") or {}
    p = r.get("panel") or {}
    hk = r.get("heldout_kl_dev")
    return {"arm": u.get("arm"), "lr": u.get("lr"), "n_asked": r.get("n_asked"),
            "asked_para": r.get("recall_asked_paraphrase"), "asked_same(leak)": r.get("recall_asked_samewords"),
            "toldonly": r.get("recall_toldonly"), "toldonly_para": r.get("recall_toldonly_paraphrase"),
            "strict_asked_para": r.get("strict_asked_paraphrase"), "false_recall": r.get("false_recall"),
            "generic_kl": r.get("generic_kl"), "heldout_kl_dev": hk,
            "asked_para_per_heldout_kl": _per(r.get("recall_asked_paraphrase"), hk),
            "user_voice": p.get("user_voice_share"), "stock": p.get("stock_share"), "refusal": p.get("refusal_share"),
            "echo": p.get("echo_share"), "n_replies": p.get("n_replies"),
            "steps_run": e.get("steps_run"), "trained_tokens": e.get("trained_tokens"), "n_q_rows": e.get("n_q_rows"),
            "loss_start": e.get("loss_start"), "loss_end": e.get("loss_end"), "adapter_norm": r.get("adapter_norm"),
            "day_key_hit": d.get("key_hit"), "day_right_fetch": d.get("right_fetch"), "day_echo": d.get("echo"),
            "day_kept": d.get("kept"), "day_kept_key_hit": d.get("kept_key_hit"), "day_sha": d.get("day_sha"),
            "seconds": round(u["elapsed_s"], 1) if isinstance(u.get("elapsed_s"), (int, float)) else None}
