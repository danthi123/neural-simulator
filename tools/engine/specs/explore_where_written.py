"""EXPLORE explore_where_written_01b (brain/research/2026-11-29-recall-per-drift-candidates.md, candidate 4 + the 0.4B
scale check): no pick, no verdict. The explore_recall_drift row plus the model and the allocation record (how many
units the episodes took, how much their unit sets overlap). Nothing is gated."""
from tools.engine.specs.explore_recall_drift import summarize as _row


def summarize(bundle, ctx):
    row = _row(bundle, ctx)
    u = list(bundle["units"].values())[0]
    al = ((u.get("engagement") or {}).get("recall_drift") or {}).get("alloc") or {}
    mid = str(u.get("model_id") or u.get("model") or "")
    size = next((t for t in ("0.1b", "0.4b", "1.5b", "2.9b") if t in mid), mid or None)
    ov = al.get("overlap")
    return {"model": size, **{k: v for k, v in row.items() if k not in ("gain_top_share", "n_dreams")},
            "alloc_owned": round(al["units_owned_share"], 3) if "units_owned_share" in al else None,
            "alloc_overlap": round(ov, 3) if isinstance(ov, (int, float)) else None}
