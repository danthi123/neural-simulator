# Capability: Memory selection (pattern completion and separation)
# Record: brain/research/2026-12-04-qcr-selection-diag.md (pre-stated LEAD / KILL lines)
# Expected-fail: partly: near-duplicate separation and a paraphrase-robust cue are MISSING (PREREQUISITES.md); the admin
#   row is out of reach by construction (raw rank 27-29); a read-only diagnostic, no switch, no default
"""QCR selection diagnostic: for each battery question, the raw-S0 top-K candidate episodes are each reinstated (native
gain) into the birth base; the cortex answers greedily, and kappa = [log p(a | c, q) - log p(a | c, null)] / |a| scores
how much the answer depends on THIS question. Selection by argmax kappa; strength plays no part. Read-only (recall is
never called: no use boosts). PRIMARY kappa on the pretrained cortex; the live cortex's kappa logged beside it.

    python -m brain.experiments.qcr_diag --life <life .json.json> --home <homes>/trunk --out <file.json>
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import tempfile

K = 8
A_TOKENS = 12
NULL = "User: \n\nAssistant:"


def lp_answer(cx, state, prompt, ids):
    """Teacher-forced log p of the answer tokens after `prompt`, read from `state`."""
    import torch.nn.functional as F
    lg, st = cx.read(prompt, state)
    lp = 0.0
    for t in ids:
        lp += float(F.log_softmax(lg.float(), -1)[t])
        lg, st = cx.forward([t], st)
    return lp


def answer_and_kappa(cx, state, q, end_ids=None):
    """Greedy answer to q from `state` and its per-token PMI against the null question (same state)."""
    import torch
    import torch.nn.functional as F
    lg, st = cx.read(f"User: {q}\n\nAssistant:", state)
    ids, lp_q = [], 0.0
    for _ in range(A_TOKENS):
        p = F.log_softmax(lg.float(), -1)
        t = int(torch.argmax(p))
        if t == 0:
            break
        ids.append(t)
        lp_q += float(p[t])
        if "\n\n" in cx.pipe.decode(ids):
            break
        lg, st = cx.forward([t], st)
    if not ids:
        return "", 0.0, -math.inf, []
    lg, st = cx.read(NULL, state)
    lp_n = 0.0
    for t in ids:
        lp_n += float(F.log_softmax(lg.float(), -1)[t])
        lg, st = cx.forward([t], st)
    return cx.pipe.decode(ids).strip(), (lp_q - lp_n) / len(ids), lp_q / len(ids), ids


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--life", required=True)
    ap.add_argument("--home", required=True)
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--live", action="store_true", help="also compute kappa on the live (slept-on) cortex")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import torch
    from brain import clock
    from brain.brain import Brain
    from brain.cortex import Cortex, resolve_model
    from brain.eval import life as L
    res = json.load(open(a.life))
    LB = L.use_split(res.get("split", "dev"))
    night = max(n["night"] for n in res["nights"] if n.get("line", "trunk") == "trunk")
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in res["brain_kw"].items()}
    cortex = Cortex(model_path=resolve_model(a.model), device=a.device)
    qs = L.battery(res["seed"], night, res["ledger"])
    work = tempfile.mkdtemp(prefix="qcr_", dir=os.path.dirname(os.path.abspath(a.home)))
    cp = os.path.join(work, "home")
    shutil.copytree(a.home, cp)
    sim = L.SimClock()
    sim.to(L.day_start(night + 1, False))
    clock.set(sim.now)
    b = Brain(cp, cortex=cortex, lock=True, **{**kw, "sleep_on_restart": False})
    h = b.hippocampus
    gain = float(h.GAIN)
    cxs = {"pre": b.raw_cortex, **({"live": b.cortex} if a.live else {})}
    out = {"life": a.life, "seed": res["seed"], "night": night, "host": os.uname().nodename, "gain": gain, "K": K,
           "n_episodes": len(h.episodes), "rows": []}
    try:
        now = clock.now()
        for q in qs:
            kind = q["kind"]
            it = LB.ALL.get(q.get("item")) if kind in ("H", "rotating") else None
            with torch.no_grad():
                sims = h.similarities(b.cortex, b.base, q["text"])
                score = h.scores(b.cortex, b.base, q["text"], now=now)
            r_order = torch.argsort(sims, descending=True).tolist()
            w_order = torch.argsort(score, descending=True).tolist()
            cand = r_order[:K]
            src = [i for i, e in enumerate(h.episodes) if it is not None and L.episode_is_source(it, e.text)]
            # logging only (B* confirm prereg 12-04): today's real competition over ALL episodes, decided without mutating
            # (the same rule as Hippocampus._compete on the plain path: weighted winner, FAMILIARITY bar, MARGIN)
            wb = w_order[0]
            w_runner = float(score[w_order[1]]) if len(w_order) > 1 else -1.0
            native_fires = not (float(score[wb]) < h.FAMILIARITY or float(score[wb]) - w_runner < h.MARGIN)
            row = {"q": q["text"], "kind": kind, "item": q.get("item"), "no_telling": bool(it is not None and it.telling is None),
                   "native_winner": wb, "native_fires": native_fires,
                   "sources": src, "in_set": bool(set(src) & set(cand)), "weighted_winner": w_order[0],
                   "weighted_hit": bool(src) and w_order[0] in src,
                   "z": round(float((sims[r_order[0]] - sims.mean()) / sims.std().clamp_min(1e-8)), 3), "cands": []}
            for j in cand:
                e = h.episodes[j]
                c = {"idx": j, "text": e.text[:80], "permanent": bool(e.permanent), "source": j in src,
                     "sim": round(float(sims[j]), 4), "score_w": round(float(score[j]), 4)}
                for name, cx in cxs.items():
                    st = cx.add_delta(b.base, e.delta, gain)
                    with torch.no_grad():
                        ans, kap, lpq, ids = answer_and_kappa(cx, st, q["text"])
                        # amendment R: trace-dependence of the same answer (same question, no reinstated trace)
                        rho = (lpq * len(ids) - lp_answer(cx, b.base, f"User: {q['text']}\n\nAssistant:", ids)) / len(ids) \
                            if ids else -math.inf
                    c[f"{name}_answer"], c[f"{name}_kappa"], c[f"{name}_lpq"] = ans, round(kap, 4), round(lpq, 4)
                    c[f"{name}_rho"] = round(rho, 4)
                row["cands"].append(c)
            for name in cxs:
                bestr = max(row["cands"], key=lambda c: c[f"{name}_rho"])
                rs = sorted((c[f"{name}_rho"] for c in row["cands"]), reverse=True)
                row[f"{name}_rho_winner"], row[f"{name}_rho_win_source"] = bestr["idx"], bestr["source"]
                row[f"{name}_rho_win_permanent"], row[f"{name}_best_rho"] = bestr["permanent"], rs[0]
                row[f"{name}_rho_margin"] = rs[0] - (rs[1] if len(rs) > 1 else -1.0)
                row[f"{name}_rho_win_answer"] = bestr[f"{name}_answer"]
                best = max(row["cands"], key=lambda c: c[f"{name}_kappa"])
                ks = sorted((c[f"{name}_kappa"] for c in row["cands"]), reverse=True)
                row[f"{name}_winner"] = best["idx"]
                row[f"{name}_win_source"] = best["source"]
                row[f"{name}_win_permanent"] = best["permanent"]
                row[f"{name}_best_kappa"] = ks[0]
                row[f"{name}_margin"] = ks[0] - (ks[1] if len(ks) > 1 else -1.0)
                row[f"{name}_win_answer"] = best[f"{name}_answer"]
            out["rows"].append(row)
            print(f"s{res['seed']} {kind:9} {str(q.get('item')):10} in_set {int(row['in_set'])} w-hit {int(row['weighted_hit'])} "
                  f"pre-win {'SRC' if row['pre_win_source'] else 'PERM' if row['pre_win_permanent'] else '---'} "
                  f"k {row['pre_best_kappa']:.2f} m {row['pre_margin']:.2f} | {row['pre_win_answer'][:50]!r}", flush=True)
    finally:
        b.release()
        clock.set(None)
        shutil.rmtree(work, ignore_errors=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
