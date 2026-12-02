"""EXPLORE explore_dayscale (brain/experiments/qkey_sleep.py day): no pick, no verdict. summarize() reads the one day
unit a job wrote (one model, one seed) and returns its counts; the pre-stated read is in the spec header."""


def summarize(bundle, ctx):
    units = list((bundle.get("units") or {}).values())
    if len(units) != 1:
        raise ValueError(f"expected one unit per job, got {len(units)}")
    u = units[0]
    row = {"model": u.get("model_id"), "gain": u.get("gain"), "store_form": u.get("store_form", "user"), "n_asked": u.get("n_asked")}
    for part in ("same", "para", "off", "ctx"):
        for k, v in ((u.get(part) or {}).get("counts") or {}).items():
            row[f"{part}_{k}"] = v
    row["seconds"] = round(u["elapsed_s"], 1) if isinstance(u.get("elapsed_s"), (int, float)) else None
    return row
