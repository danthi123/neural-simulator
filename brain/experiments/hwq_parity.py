# Capability: Memory selection (pattern completion and separation)
# Record: brain/experiments/results/rbench/rbench_score.md (S1_HWQ cell + rule D; this checks lw_probe hwq computes it)
"""hwq parity on saved rbench dumps (CPU; python -m brain.experiments.hwq_parity [names], default all 8 dumps; record:
results/rbench/hwq_parity.json): the live chooser, fed the dump's stored rows, picks rbench's S1 choice for every
dumped question; the live key encoding (hwq_keys) reproduces the dump's token ids from the trunk's life transcript."""
import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from rwkv.utils import PIPELINE  # noqa: E402

import brain.experiments.lw_probe as P  # noqa: E402
import brain.experiments.rbench as RB  # noqa: E402

DIR = "brain/experiments/results/rbench"


def parity(name: str, pipe, score: dict) -> dict:
    d = RB.load_dump(os.path.join(DIR, f"{name}.pt"))
    tb0 = RB.TB(d)
    l = P.HWQ_CELL["l"]
    keys = [k for k in d["offsets"] if k.split(":")[0] in ("ep", "q", "lv")]
    rows = {k: tb0.rows("off", "res", l, k) for k in keys}
    eps = d["episodes"]
    # the live encoding from the trunk's own lived stream (as hwq_lived_path resolves it)
    lp = P.hwq_lived_path(d["meta"]["trunk"])
    lived, _ = RB.lived_of(lp, d["meta"]["seed"])
    qs = RB.bench_questions(d["meta"]["seed"])
    ids, lv = P.hwq_keys([e["text"] for e in eps], lived, qs, d["meta"]["asst"], pipe.encode)
    ids_ok = all(ids[k] == d["ids"][k] for k in keys) and set(ids) == set(keys)
    lv_ok = [{k: x[k] for k in ("you", "n_h", "question")} for x in lv] == \
        [{k: x[k] for k in ("you", "n_h", "question")} for x in d["lived"]]
    q_ok = [q["text"] for q in qs] == [q["text"] for q in d["questions"]]
    tb = P.hwq_tb(eps, lv, qs, rows, l)
    sp = P.hwq_space(tb, l)
    live, infos = [], []
    for n, q in enumerate(qs):
        j, info = P.hwq_decide(sp, tb, rows[f"q:{n}"], q["text"])
        live.append(j)
        infos.append(info)
        assert (j is None) == (info["why"] == "abstain") == (info["z"] < P.HWQ_Z0), (name, n, info)
    want = score["judged"]["S1_HWQ"]["choices"][name]
    # rbench's own scorer on the dump (independent of the saved JSON)
    out = {}
    RB.score_s1(tb0, out, layers=[l], conds=["off"], rhos=("res",))
    bench = out[score["selection"]["s1_group"]]["z0=2.0,kap=1.0"].choice
    lab = json.load(open(os.path.join(DIR, f"{name}.labels.json")))["labels"]
    m = RB.metrics(RB.VR(live, True), lab)
    saved_m = score["judged"]["S1_HWQ"]["per_trunk"][name]
    same_m = all(abs(m[k] - saved_m[k]) < 1e-9 for k in ("TOP1", "U_NEW", "SIB_ERR", "OLD_ERR", "NEVER_FETCH"))
    res = {"name": name, "n_q": len(qs), "ids_ok": ids_ok, "lived_ok": lv_ok, "questions_ok": q_ok,
           "live_eq_saved": live == want, "live_eq_rbench_scorer": live == bench, "metrics_eq_saved": same_m,
           "mismatch": [(n, a, b) for n, (a, b) in enumerate(zip(live, want)) if a != b],
           "abstained": sum(x is None for x in live), "z": [None if x["z"] is None else round(x["z"], 3) for x in infos],
           "near": [x["near"] for x in infos], "metrics": {k: m[k] for k in ("TOP1", "U_NEW", "SIB_ERR", "NEVER_FETCH")}}
    del d, tb0, rows, tb, sp
    return res


def main(names):
    pipe = PIPELINE(None, "rwkv_vocab_v20230424")
    score = json.load(open(os.path.join(DIR, "rbench_score.json")))
    allres = []
    for n in names:
        r = parity(n, pipe, score)
        print(json.dumps({k: v for k, v in r.items() if k not in ("z", "near")}))
        allres.append(r)
    with open(os.path.join(DIR, "hwq_parity.json"), "w") as fh:
        json.dump(allres, fh, indent=1)
    ok = all(r["ids_ok"] and r["lived_ok"] and r["questions_ok"] and r["live_eq_saved"] and r["live_eq_rbench_scorer"]
             and r["metrics_eq_saved"] for r in allres)
    print("PARITY", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1:] or ["s42", "s102", "ss1_s42", "ss1_s102", "s43", "s44", "s100", "s101"]) else 1)
