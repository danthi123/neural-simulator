"""EXPLORE explore_store_form_01b (brain/research/2026-11-28-explore-store-form.md): no pick, no verdict. summarize()
reads the one unit a job wrote (one arm, one seed; brain/experiments/three_factor_sleep.py run) and returns the
table's numbers. Nothing is gated here."""


def summarize(bundle, ctx):
    units = list((bundle.get("units") or {}).values())
    if len(units) != 1:
        raise ValueError(f"expected one unit per job, got {len(units)}")
    u = units[0]
    r, e = u.get("result") or {}, u.get("engagement") or {}
    fn = r.get("factor_norms") or [None, None]
    return {"arm": u.get("arm"), "recall/12": r.get("recall"), "false_recall": r.get("false_recall"),
            "paraphrase": r.get("paraphrase"), "generic_kl": r.get("generic_kl"), "heldout_kl_dev": r.get("heldout_kl_dev"),
            "replay_start": e.get("loss_start"), "replay_end": e.get("replay_end"), "adapter_norm": r.get("adapter_norm"),
            "norm_A": fn[0], "norm_B": fn[1], "answer_logprob": r.get("answer_logprob"),
            "seconds": round(u["elapsed_s"], 1) if isinstance(u.get("elapsed_s"), (int, float)) else None}
