"""Parity drift of Brain(recall_choice)'s online update vs lw_probe hwq_decide (past history) on all 8 rbench dumps,
for the deployed centring ('use') and the alternative ('heard'); plus CPU cost of the online update at real C."""
import json, os, sys, time, gc
import torch
sys.path.insert(0, "/home/dant123/Projects/sim/_scratch/wt-mixday")
import brain.experiments.rbench as RB
import brain.experiments.lw_probe as P
import brain.recall_choice as RC
from brain.tests.test_recall_choice import parity_on_dump

torch.set_num_threads(4)
out = {}
for name in ("s42", "s102", "ss1_s42", "ss1_s102", "s43", "s44", "s100", "s101"):
    path = os.path.join(RB.REPO, "brain/experiments/results/rbench", f"{name}.pt")
    rec = {}
    for c in ("use", "heard"):
        r = parity_on_dump(path, c)
        rec[c] = {"agree": r["agree"], "n": r["n"], "max_dz": r["max_dz"],
                  "differ": [x for x in r["rows"] if x["online"] != x["lw_probe"]]}
    # cost: stats.add per lived turn, decide per bench question (real C, real episode count)
    d = RB.load_dump(path); tb = RB.TB(d); l = 8
    st = RC.RecallStats(l)
    lv = [(tb.rows("off", "res", l, f"lv:{k}"), x["n_h"], x["you"]) for k, x in enumerate(d["lived"])]
    t0 = time.perf_counter()
    for X, nh, you in lv:
        st.add(X, nh, you)
    t_add = (time.perf_counter() - t0) / len(lv)
    ep_rows = [tb.rows("off", "res", l, f"ep:{i}") for i in range(tb.E)]
    created = [e["created"] for e in tb.eps]
    t0 = time.perf_counter()
    for n, q in enumerate(tb.qtext):
        RC.decide(st, ep_rows, created, tb.cand, tb.rows("off", "res", l, f"q:{n}"), q)
    t_dec = (time.perf_counter() - t0) / tb.Q
    rec["cost"] = {"C": int(ep_rows[0].shape[1]), "lived_turns": len(lv), "rows_per_turn": st.mu_n / len(lv),
                   "stats_add_ms_per_turn": 1e3 * t_add, "decide_ms_per_question": 1e3 * t_dec, "episodes": tb.E,
                   "stats_bytes": 8 * ep_rows[0].shape[1] * (1 + len(st.cue))}
    out[name] = rec
    print(name, json.dumps({c: (rec[c]["agree"], rec[c]["n"], round(rec[c]["max_dz"], 6)) for c in ("use", "heard")}),
          json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec["cost"].items()}), flush=True)
    del d, tb, lv, ep_rows
    gc.collect()
# The real per-heard-turn cost is NOT stats.add: it is one extra adapters-off forward of the lived turn (Reader.fwd via
# read_rows) + the layer-8 .cpu() copy, plus on the first question after each Brain open the episode reads (one forward
# per stored episode; the row cache lives per open). At 1.5B that is a GPU forward, measured only by the GPU run:
# hear() logs info['recall_choice_ms'] = {observe, choose, reads} and life_weekly's lived rows carry it.
# Here: the same hear() path on the tiny CPU fixture (stub cortex, 2-layer PlasticCortex), mechanics only.
import statistics, tempfile
import pytest
from brain.tests import test_recall_choice as T
mp = pytest.MonkeyPatch()
mp.setattr(RC, "LAYER", T.LAYER)
try:
    with tempfile.TemporaryDirectory(dir="/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_hwqsw") as td:
        lived, infos, b = T._live_on(os.path.join(td, "h"), mp)
        ms = [i["recall_choice_ms"] for i in infos]
        b.release()
finally:
    mp.undo()
    from brain import clock
    clock.set(None)
out["cost_tiny_fixture"] = {
    "note": "stub cortex + 2-layer PlasticCortex on CPU; NOT the 1.5B cost (read recall_choice_ms from the GPU run)",
    "heard_turns": len(ms), "observe_ms_median": statistics.median(m["observe"] for m in ms),
    "observe_ms_max": max(m["observe"] for m in ms),
    "choose_ms_median_on_questions": statistics.median(m["choose"] for m, i in zip(ms, infos) if i["recall_choice"]),
    "reads_ms_total": sum(m["reads"] for m in ms)}
print("tiny fixture", out["cost_tiny_fixture"], flush=True)
json.dump(out, open("/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_hwqsw/parity_drift.json", "w"), indent=1, default=str)
