"""Top-k anatomy job (12-24). Pre-registration: _scratch_rp/TOPK.md. Read-only on a disk copy of the day-40 trunk."""
import json, math, os, shutil, socket, subprocess, time
import torch, torch.nn.functional as F
from brain import clock, recollection as RCN
from brain import recall_choice as RC
from brain.brain import Brain
from brain.eval import life, life_long as LL

LIFE = "_scratch_data/lives/L-dev-04.json"
SMOKE = os.environ.get("TK_SMOKE")
TRUNK = SMOKE or "brain_data/_d1_L-dev-04_on_s42/trunk"
WORK = "_scratch_rp/work"
OUT = "_scratch_rp/topk_smoke.json" if SMOKE else "_scratch_rp/topk.json"
SEED, CP, K = 42, 40, 10
CAP = {}
_orig = RC.pool_scores
def _wrap(*a, **k):
    r = _orig(*a, **k); CAP["s"] = r[0].detach().float().cpu(); return r

@torch.no_grad()
def rho_of(cx, base, state, cue):
    ids, lp = RCN._greedy(cx, state, cue)
    if not ids: return None, ""
    lpq = lp / len(ids)
    r = (lpq * len(ids) - RCN._lp(cx, base, f"User: {cue}\n\nAssistant:", ids)) / len(ids)
    return r, cx.pipe.decode(ids)

@torch.no_grad()
def main():
    t0 = time.time()
    RC.pool_scores = _wrap
    os.makedirs(WORK, exist_ok=True)
    cp = os.path.join(WORK, "trunk"); shutil.rmtree(cp, ignore_errors=True); shutil.copytree(TRUNK, cp)
    from brain.cortex import Cortex, resolve_model
    cx = Cortex(model_path=resolve_model("0.1b"), device="cpu") if SMOKE else Cortex(model_path=resolve_model("1.5b"), device="cuda", cuda_precision="fp16")
    L = LL.load_life(LIFE); qs = LL.questions(L, CP, SEED, 0); ctx = LL.probe_ctx(L, qs, CP)
    sim = life.SimClock(); clock.set(sim.now); sim.to(life.day_start(CP) + 5 * 3600)
    b = Brain(cp, cortex=cx, lock=True, **life.arm_kw("intact", {"sleep_seed": SEED, **({"recall_choice": "hwq_led", "recall_led_gain": 0.5} if SMOKE else {})}))
    hip, ch, base = b.hippocampus, b.hippocampus.choice, b.base
    eps = hip.episodes; texts = [e.text for e in eps]
    prev = {r["qid"]: r for r in json.load(open("_scratch_mn/r2_retrieval.json"))["variants"]["D40"]["rows"]} if not SMOKE else {}
    rows = []
    for q in qs:
        if q["kind"] == "never" or q["kind"].startswith("open"): continue
        it = ctx["cat"].get(q["item"]) if q["item"] else None
        tl = getattr(it, "telling", None) if it else None
        gold = [i for i, t in enumerate(texts) if tl and (t.strip() == f"User: {tl}".strip() or tl in t)]
        cue = q["text"] if q["text"].strip().endswith("?") else q["text"] + "?"
        j, info = ch.choose(hip, base, cue, "User", ())
        s = CAP["s"]; order = sorted(range(len(s)), key=lambda k: (-float(s[k]), k))[:K]
        # bare references
        nq_bare = cx.read_nll(f"User: {cue}", base)[2].mean().item()
        _, st_q, _ = cx.read_nll(f"User: {cue}\n\n", base)
        cands = []
        for k in order:
            e = eps[k]; ct = e.text[:600]
            st = cx.add_delta(base, e.delta, hip.GAIN)
            rho, ans = rho_of(cx, base, st, cue)
            nq_c = cx.read_nll(f"User: {cue}", st)[2].mean().item()
            n0 = cx.read_nll(ct, base)[2].mean().item()
            n1 = cx.read_nll(ct, st_q)[2].mean().item()
            cands.append({"idx": k, "pooled": float(s[k]), "b1": rho, "b2": nq_bare - nq_c, "b3": n0 - n1, "ans": ans,
                          "created": e.created, "c1": k, "c2": float(hip.effective_strength(e)), "c3": e.uses, "perm": bool(e.permanent)})
        rows.append({"qid": q["qid"], "kind": q["kind"], "text": cue, "gold_idx": gold, "winner": order[0] if j is not None else None,
                     "prev_winner": prev.get(q["qid"], {}).get("winner"), "cands": cands})
        print(len(rows), q["qid"], round(time.time() - t0), flush=True)
    res = {"host": socket.gethostname(), "gpu": "cpu" if SMOKE else torch.cuda.get_device_name(0), "git": subprocess.getoutput("git rev-parse HEAD"),
           "n_ep": len(eps), "ep_text": texts, "rows": rows, "secs": time.time() - t0}
    json.dump(res, open(OUT, "w"), indent=1, default=str)
    b.release(); shutil.rmtree(cp, ignore_errors=True); print("wrote", OUT)

if __name__ == "__main__":
    main()
