# Capability: Lifelong learning
# Record: brain/research/2026-12-17-reset-explore-week1-plan.md (L1, Step 0 and its 2-day kill rule)
# Expected-fail: STOP if the update pairs do not clear every D-H pair by MARGIN (the UGE-CR failure mode: a
#   frame-sharing new telling, u 2.07, STOP F2); a STOP is a verdict on the S_all comparator at write, not on supersession
"""L1 Step 0 (minutes; the cortex reads only, no nights, no replies): is the brain's own all-layer change at encoding a
usable supersession signal on the life-weekly script?

For one seed the life-weekly day-1 + day-2 schedule is rebuilt with its own functions (life_weekly.draws / catalog /
build_days, the life bank's split and life_weekly_bank's updates). A Brain is born in a scratch home (its 3 permanent
self episodes, the default S0 store; inquiry off: the birth lesson lives outside the episode list anyway), and every
turn the Brain would store (brain._is_telling) is written in schedule order with Hippocampus.store. At each write the
new episode's S_all cosine to every earlier episode is read with hippocampus_keys.delta_cosines: exactly the
quantity Brain(supersede=(sim_bar, demote)) thresholds at that write (same function, same stored fp16 change, same
centring over every stored episode incl. the permanent ones; silencing does not remove an episode, so the cosines do
not depend on the bar). Read:
  (a) each update pair: the day-2 superseding telling vs its old telling (u_car vs volvo, u_job vs admin,
      u_city vs u_city:old);
  (b) each told D item vs its H-frame partner (dup_of), e.g. Philippa/Marguerite, Bramble/Pixel, Vespa/Volvo;
  (c) every other (earlier stored lived telling, later telling) pair as background.
STOP rule (plan L1, before any build): on EVERY seed, min(update cos) - max(D-H cos) >= MARGIN (0.02,
Hippocampus.MARGIN). On a GO the suggested bar is the midpoint of that gap; background pairs at or above it are counted
(each would be a false supersession in the run).
Caveat: day-2 tellings are read through the unslept cortex here; in the run they are read through the cortex after
night 1 (LiveCortex with the slept adapters), so the run's cosines can differ.

    python -m brain.experiments.supersede_step0 --seeds 42,43 --model 1.5b --device cuda \
        --out brain/experiments/results/supersede_step0/s42_43 [--split dev] [--homes brain_data/_supersede_step0]
    (CPU plumbing: --model 0.1b --device cpu)

On the GPU (tools/brain_gpu.sh knows only night / weekly / life_weekly), the house line from the worktree:
    bash tools/mem_ok.sh && bash tools/gpu_queue.sh add "cd /home/dant123/Projects/sim/_scratch/wt-mixday && \
        bash tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.supersede_step0 \
        --seeds 42,43 --model 1.5b --device cuda --out brain/experiments/results/supersede_step0/s42_43" \
      && bash tools/local_llm/llm.sh yield --max-hours 4
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

import torch

from brain.brain import Brain, _is_telling
from brain.eval import life
from brain.eval import life_weekly as LW
from brain.eval import life_weekly_bank as WB
from brain.hippocampus import Hippocampus
from brain.hippocampus_keys import delta_cosines

MARGIN = Hippocampus.MARGIN   # 0.02, the plan's STOP margin


def schedule(seed: int, split: str = "dev"):
    """The life-weekly day-1 + day-2 turns the Brain stores, in order: [(day, kind, item, text)], plus the update and
    D-H pairs as (new item, old item) ids."""
    bank = life.use_split(split)
    ups = WB.updates(split)
    dr = LW.draws(seed, bank)
    sched = LW.build_days(seed, split, bank, ups, dr)
    told = [(d["day"], t["kind"], t["item"], t["text"]) for d in sched for t in d["turns"] if _is_telling(t["text"])]
    upd = [(u.id, u.old_item or f"{u.id}:old") for u in ups]
    dh = [(d, bank.ALL[d].dup_of) for d in dr["D"]]
    return told, upd, dh


def stop_rule(update_cos, dh_cos, margin: float = MARGIN) -> dict:
    """The plan's STOP rule on one seed: GO iff min(update) - max(D-H) >= margin. The bar is the gap's midpoint."""
    lo, hi = min(update_cos), max(dh_cos)
    gap = lo - hi
    go = gap >= margin - 1e-12
    return {"min_update": round(lo, 6), "max_dh": round(hi, 6), "gap": round(gap, 6), "margin": margin,
            "go": bool(go), "bar": round((lo + hi) / 2, 6) if go else None}


@torch.no_grad()
def measure(seed: int, cortex, home: str, split: str = "dev", brain_kw: dict | None = None) -> dict:
    """Store the seed's tellings in order on a fresh Brain and read every pair's S_all cosine at the later write."""
    told, upd, dh = schedule(seed, split)
    shutil.rmtree(home, ignore_errors=True)
    b = Brain(home, cortex=cortex, **{"sleep_on_restart": False, "sleep_seed": seed, "inquiry": None, **(brain_kw or {})})
    try:
        h = b.hippocampus
        n0 = len(h.episodes)          # the permanent self episodes (never candidates)
        cos = {}                      # (earlier k, later k) -> cosine at the later write
        rows = []
        for k, (day, kind, item, text) in enumerate(told):
            ep = h.store(b.cortex, b.base, text, speaker="User")
            if k:
                q = getattr(ep, "route_delta", None) or ep.delta
                layers = [i // 3 for i, d in enumerate(q) if i % 3 == 1 and d is not None]
                sims = delta_cosines(q, h.episodes[:-1], layers)
                for j in range(k):
                    cos[(j, k)] = float(sims[n0 + j])
                jmax = max(range(k), key=lambda j: cos[(j, k)])
                rows.append({"k": k, "day": day, "kind": kind, "item": item, "text": text,
                             "max_cos": round(cos[(jmax, k)], 6), "max_item": told[jmax][2], "max_text": told[jmax][3]})
            else:
                rows.append({"k": 0, "day": day, "kind": kind, "item": item, "text": text, "max_cos": None})
    finally:
        b.release()
    pos = {item: k for k, (_, _, item, _) in enumerate(told) if item}

    def pair(new, old):
        a, c = pos[old], pos[new]
        if a >= c:
            raise ValueError(f"{old!r} is not told before {new!r}")
        rank = 1 + sum(cos[(j, c)] > cos[(a, c)] for j in range(c) if j != a)   # 1 = the old telling is the top match
        return {"new": new, "old": old, "cos": round(cos[(a, c)], 6), "rank_among_earlier": rank,
                "new_text": told[c][3], "old_text": told[a][3]}
    up = [pair(n, o) for n, o in upd]
    dhp = [pair(n, o) for n, o in dh]
    special = {(pos[o], pos[n]) for n, o in upd + dh}
    bg = sorted(({"a": told[j][2] or told[j][1], "b": told[k][2] or told[k][1], "cos": round(c, 6),
                  "a_text": told[j][3], "b_text": told[k][3]} for (j, k), c in cos.items() if (j, k) not in special),
                key=lambda r: -r["cos"])
    rule = stop_rule([r["cos"] for r in up], [r["cos"] for r in dhp])
    if rule["go"]:
        rule["background_at_or_above_bar"] = sum(r["cos"] >= rule["bar"] for r in bg)
    return {"seed": seed, "split": split, "model": getattr(cortex, "model_name", None), "n_told": len(told),
            "update_pairs": up, "dh_pairs": dhp, "rule": rule,
            "background": {"n": len(bg), "max": bg[0]["cos"] if bg else None,
                           "mean": round(sum(r["cos"] for r in bg) / len(bg), 6) if bg else None, "top10": bg[:10]},
            "writes": rows}


def verdict(per_seed: list) -> dict:
    """STOP if any seed fails the rule (plan L1: 'on either seed')."""
    per_seed_go = all(r["rule"]["go"] for r in per_seed)
    bars = [r["rule"]["bar"] for r in per_seed if r["rule"]["go"]]
    # one bar for every seed: inside every seed's gap only if max(max_dh) + MARGIN <= min(min_update)
    lo = max(r["rule"]["max_dh"] for r in per_seed)
    hi = min(r["rule"]["min_update"] for r in per_seed)
    common_ok = hi - lo >= MARGIN
    go = per_seed_go and common_ok   # the run takes ONE --brain-kw bar, so a GO needs a common gap
    return {"go": go, "verdict": "GO" if go else "STOP", "seeds": [r["seed"] for r in per_seed],
            "failed_seeds": [r["seed"] for r in per_seed if not r["rule"]["go"]],
            "common_gap": [round(lo, 6), round(hi, 6)], "common_gap_ok": common_ok,
            "common_bar": round((lo + hi) / 2, 6) if common_ok else None,
            "seed_bars": bars}


def render(res: dict) -> str:
    out = []
    for r in res["per_seed"]:
        ru = r["rule"]
        out.append(f"seed {r['seed']}: update " + ", ".join(f"{p['new']}={p['cos']:.4f}(r{p['rank_among_earlier']})"
                                                         for p in r["update_pairs"])
                   + " | D-H " + ", ".join(f"{p['new']}/{p['old']}={p['cos']:.4f}" for p in r["dh_pairs"])
                   + f" | bg max {r['background']['max']} mean {r['background']['mean']}")
        out.append(f"  min update {ru['min_update']:.4f} - max D-H {ru['max_dh']:.4f} = gap {ru['gap']:.4f} "
                   f"(need >= {ru['margin']}) -> {'GO' if ru['go'] else 'STOP'}"
                   + (f", bar {ru['bar']:.4f}, background >= bar: {ru['background_at_or_above_bar']}" if ru["go"] else ""))
    v = res["verdict"]
    out.append(f"STOP RULE (plan L1): update pairs must clear every D-H pair by >= {MARGIN} on every seed -> "
               f"{v['verdict']}" + (f" (failed: {v['failed_seeds']})" if v["failed_seeds"] else "")
               + f"; common gap [max D-H, min update] = {v['common_gap']}")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m brain.experiments.supersede_step0")
    ap.add_argument("--seeds", default="42,43")
    ap.add_argument("--split", default="dev", choices=("dev",))   # TEST2 is the CONFIRM set: never read for a bar
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True, help="prefix: writes <out>.json")
    ap.add_argument("--homes", default="brain_data/_supersede_step0", help="scratch Brain homes (deleted per seed)")
    a = ap.parse_args(argv)
    from brain.cortex import Cortex, resolve_model
    cortex = Cortex(model_path=resolve_model(a.model), device=a.device)
    per = [measure(int(s), cortex, os.path.join(a.homes, f"s{s}"), a.split) for s in a.seeds.split(",")]
    res = {"test": "supersede_step0", "plan": "brain/research/2026-12-17-reset-explore-week1-plan.md L1",
           "margin": MARGIN, "per_seed": per, "verdict": verdict(per)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(f"{a.out}.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print(render(res))
    print(f"wrote {a.out}.json")
    return res


if __name__ == "__main__":
    main()
