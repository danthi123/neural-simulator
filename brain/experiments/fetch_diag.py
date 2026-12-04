# Capability: Memory selection (pattern completion and separation)
# Record: brain/research/2026-12-03-oracle-fetch-gain.md (native right-episode fetch 0-2/8 on the B night-4 homes while
#   forced recall carries the fact); routing arc (PREREQUISITES.md memory selection: rank was not the limit, the gate was)
# Expected-fail: none (a diagnostic: no switch, no default, read-only on a home copy)
"""Why does the hippocampus fetch the wrong episode? For each H / rotating question of the life's night-N battery, on a
copy of the night-N trunk home: the source episode's rank by RAW centred similarity and by the strength-WEIGHTED score
(what recall competes on), the winner, the bar / margin decision, and the strengths. Classifies each miss as KEY (raw
rank of the source > 1), WEIGHT (raw rank 1 but weighted rank > 1), GATE (weighted rank 1 but below the bar or margin),
or HIT. Read-only: scores() does not change any episode.

    python -m brain.experiments.fetch_diag --life <life .json.json> --home <homes>/trunk --out <file.json>
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--life", required=True)
    ap.add_argument("--home", required=True)
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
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
    qs = [q for q in L.battery(res["seed"], night, res["ledger"]) if q["kind"] in ("H", "rotating")]
    work = tempfile.mkdtemp(prefix="fdiag_", dir=os.path.dirname(os.path.abspath(a.home)))
    cp = os.path.join(work, "home")
    shutil.copytree(a.home, cp)
    sim = L.SimClock()
    sim.to(L.day_start(night + 1, False))
    clock.set(sim.now)
    b = Brain(cp, cortex=cortex, lock=True, **{**kw, "sleep_on_restart": False})
    h = b.hippocampus
    out = {"life": a.life, "seed": res["seed"], "night": night, "host": os.uname().nodename, "n_episodes": len(h.episodes),
           "FAMILIARITY": h.FAMILIARITY, "MARGIN": h.MARGIN, "rows": []}
    try:
        now = clock.now()
        for q in qs:
            it = LB.ALL[q["item"]]
            src = [i for i, e in enumerate(h.episodes) if L.episode_is_source(it, e.text)]
            with torch.no_grad():
                sims = h.similarities(b.cortex, b.base, q["text"])
                score = h.scores(b.cortex, b.base, q["text"], now=now)
            r_order = torch.argsort(sims, descending=True).tolist()
            w_order = torch.argsort(score, descending=True).tolist()
            best = w_order[0]
            runner = float(score[w_order[1]]) if len(w_order) > 1 else -1.0
            fires = not (float(score[best]) < h.FAMILIARITY or float(score[best]) - runner < h.MARGIN)
            if not src:
                kind, rr, wr = "NO-SOURCE", None, None
            else:
                # any source episode counts (a fact told twice has two; review of the first run 12-04)
                rr = min(r_order.index(i) for i in src) + 1
                wr = min(w_order.index(i) for i in src) + 1
                s = min(src, key=lambda i: w_order.index(i))
                kind = "KEY" if rr > 1 else "WEIGHT" if wr > 1 else ("HIT" if fires else "GATE")
            row = {"q": q["text"], "item": it.id, "kind": kind, "raw_rank": rr, "weighted_rank": wr, "fires": fires,
                   "winner": h.episodes[best].text[:90], "winner_permanent": bool(h.episodes[best].permanent),
                   "winner_score": round(float(score[best]), 4), "runner_score": round(runner, 4)}
            if src:
                row["n_source"] = len(src)
                row["no_telling"] = it.telling is None   # H dan / nova: "source" = any episode holding the key (unreliable)
                e = h.episodes[s]
                row.update(src_sim=round(float(sims[s]), 4), src_score=round(float(score[s]), 4),
                           src_strength=round(h.effective_strength(e, now), 3),
                           winner_strength=round(h.effective_strength(h.episodes[best], now), 3),
                           top_raw=h.episodes[r_order[0]].text[:90])
            out["rows"].append(row)
            print(f"s{res['seed']} {it.id:10} {kind:7} raw#{rr} w#{wr} fires {fires} src sim {row.get('src_sim')} str "
                  f"{row.get('src_strength')} | winner {'PERM ' if row['winner_permanent'] else ''}{row['winner'][:60]!r} "
                  f"str {row.get('winner_strength')}", flush=True)
    finally:
        b.release()
        clock.set(None)
        shutil.rmtree(work, ignore_errors=True)
    from collections import Counter
    out["kinds"] = dict(Counter(r["kind"] for r in out["rows"]))
    out["kinds_told_items"] = dict(Counter(r["kind"] for r in out["rows"] if not r.get("no_telling")))
    print(f"s{res['seed']} kinds {out['kinds']} | told items only {out['kinds_told_items']}")
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
