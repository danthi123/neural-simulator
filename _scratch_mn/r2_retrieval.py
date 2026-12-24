"""R2 Track A probe (12-24). READ-ONLY on a disk copy of the saved day-40 trunk. Definitions: _scratch_mn/R2_RETRIEVAL.md.
No reply generation: calls HwqChooser.choose (what Hippocampus.recall calls on a '?' cue) and captures the pooled score vector."""
import json, os, re, shutil, socket, subprocess, time
import torch
from brain import clock
from brain import recall_choice as RC
from brain.brain import Brain
from brain.eval import life, life_long as LL

LIFE = "_scratch_data/lives/L-dev-04.json"
SMOKE = os.environ.get("R2_SMOKE")
TRUNK = SMOKE or "brain_data/_d1_L-dev-04_on_s42/trunk"
WORK = "_scratch_mn/work/r2"
OUT = "_scratch_mn/r2_smoke.json" if SMOKE else "_scratch_mn/r2_retrieval.json"
SEED, CP = 42, 40
CAP = {}
_orig = RC.pool_scores


def _wrap(*a, **k):
    r = _orig(*a, **k)
    CAP["s"] = r[0].detach().float().cpu()
    return r


def main():
    RC.pool_scores = _wrap
    os.makedirs(WORK, exist_ok=True)
    cp = os.path.join(WORK, "trunk")
    shutil.rmtree(cp, ignore_errors=True)
    shutil.copytree(TRUNK, cp)
    from brain.cortex import Cortex, resolve_model
    cortex = Cortex(model_path=resolve_model("0.1b"), device="cpu") if SMOKE else Cortex(model_path=resolve_model("1.5b"), device="cuda", cuda_precision="fp16")
    L = LL.load_life(LIFE)
    qs = LL.questions(L, CP, SEED, 0)
    ctx = LL.probe_ctx(L, qs, CP)
    sim = life.SimClock(); clock.set(sim.now); sim.to(life.day_start(CP) + 5 * 3600)
    b = Brain(cp, cortex=cortex, lock=True, **life.arm_kw("intact", {"sleep_seed": SEED, **({"recall_choice": "hwq_led", "recall_led_gain": 0.5} if SMOKE else {})}))
    hip = b.hippocampus
    ch = hip.choice
    full = list(hip.episodes)
    ref = {} if SMOKE else {r["qid"]: r["recall_choice"]["chosen"] for r in
           [x for x in json.load(open("_scratch_mn/probe_collapse.json"))["variants"] if x["name"] == "V1"][0]["rows"]}
    texts = [e.text for e in full]
    gold = {}
    for q in qs:
        it = ctx["cat"].get(q["item"]) if q["item"] else None
        tl = getattr(it, "telling", None) if it else None
        gold[q["qid"]] = {"telling": tl, "idx": [i for i, t in enumerate(texts) if tl and (t.strip() == f"User: {tl}".strip() or tl in t)]}
    day_of = lambda t: int((t - life.day_start(1)) // 86400) + 1
    res = {"host": socket.gethostname(), "gpu": "cpu-smoke" if SMOKE else torch.cuda.get_device_name(0), "git": subprocess.getoutput("git rev-parse HEAD"),
           "n_episodes": len(full), "ep_days": [day_of(e.created) for e in full], "ep_text": texts,
           "ep_permanent": [bool(e.permanent) for e in full], "variants": {}}
    for D in (7, 14, 21, 28, 40):
        keep = [i for i, e in enumerate(full) if day_of(e.created) <= D]
        hip.episodes = [full[i] for i in keep]
        if not keep:
            res['variants'][f'D{D}'] = {'n_ep': 0, 'rows': []}
            continue
        rows = []
        for q in qs:
            cue = q["text"] if q["text"].strip().endswith("?") else q["text"] + "?"
            j, info = ch.choose(hip, b.base, cue, "User", ())
            s = CAP["s"]
            cand = [i for i, e in enumerate(hip.episodes)]      # hwq_led: every episode is a candidate (no exclude)
            order = sorted(range(len(s)), key=lambda k: (-float(s[k]), k))
            ranked = [keep[cand[k]] for k in order]
            med = float(torch.quantile(s, 0.5)); mad = float(torch.quantile((s - med).abs(), 0.5))
            gs = [i for i in gold[q["qid"]]["idx"] if i in keep]
            row = {"qid": q["qid"], "kind": q["kind"], "text": cue, "gold_idx": gs,
                   "winner": keep[j] if j is not None else None, "why": info.get("why"), "z": info.get("z"),
                   "near": [keep[k] for k in info.get("near_idx", [])], "mad": mad, "median": med,
                   "top5": [(ranked[r], round(float(s[order[r]]), 4)) for r in range(5)],
                   "gold_rank": min([ranked.index(g) + 1 for g in gs]) if gs else None,
                   "gold_score": max([float(s[order[ranked.index(g)]]) for g in gs]) if gs else None,
                   "winner_score": info.get("score")}
            rows.append(row)
        res["variants"][f"D{D}"] = {"n_ep": len(keep), "rows": rows}
        par = sum(1 for r in rows if D == 40 and ref.get(r["qid"]) == r["winner"]) if D == 40 else None
        if D == 40:
            res["parity"] = {"match": par, "n": len(rows), "mismatch": [(r["qid"], r["winner"], ref.get(r["qid"])) for r in rows if ref.get(r["qid"]) != r["winner"]]}
            print("parity", par, "/", len(rows), flush=True)
        json.dump(res, open(OUT, "w"), indent=1, default=str)
    hip.episodes = full
    res["gold"] = gold
    json.dump(res, open(OUT, "w"), indent=1, default=str)
    b.release(); shutil.rmtree(cp, ignore_errors=True)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
