"""EXPLORE explore_surprise_gate_01b (brain.hippocampus.surprise_gated_delta; recall_drift sur_power): no pick, no
verdict. summarize() is explore_standing_state's row plus the gate settings and the replay surprise power."""
import importlib.util
from pathlib import Path

_sp = importlib.util.spec_from_file_location("_xss", Path(__file__).with_name("explore_standing_state.py"))
_ss = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(_ss)


def summarize(bundle, ctx):
    row = _ss.summarize(bundle, ctx)
    u = next(iter(bundle["units"].values()))
    ss, x = (u.get("engagement") or {}).get("standing") or {}, u.get("explore") or {}
    row.update(gate=ss.get("gate"), gate_surprise_mean=ss.get("gate_surprise_mean"),
               gate_top_tokens=(ss.get("gate_top_tokens") or [None])[0], sur_power=x.get("sur_power"))
    return row
