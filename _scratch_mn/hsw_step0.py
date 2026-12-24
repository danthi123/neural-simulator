"""HSW Step 0 (12-24): does content transit the state? Two arms from FRESH adapters on a copy of the saved day-40 trunk
(205 episodes), each NIGHTS carried nights of default length (480 steps at 1.5B), then probes the same 50 day-40 questions:
  hip-off as written (adapters only), intact with '?' appended (stack engaged).
Arms: default (plain night, plain wake), heard (Brain(sleep_write_stream="heard")).
Read: R/39, mean words, first person /50, production KL (KL adapters-on vs pretrained at reply positions of the 24 held-out
dialogues; heard arm: heard positions on, reply positions off as in its wake; default arm: all on), adapter norm, night
record (grad norms). Pre-kill: gradient through the split < 1% of the unmasked replay gradient (fresh adapters).
Usage: python -m _scratch_mn.hsw_step0 [--nights 4] [--arms default,heard] [--out _scratch_mn/hsw_step0.json]
Read-only on the trunk (copies)."""
import argparse, json, os, re, shutil, sys, time, statistics as st
import torch, torch.nn.functional as F

sys.path.insert(0, "_scratch_mn")
import probe_collapse as PC
from brain import clock
from brain.brain import Brain
from brain.eval import life, life_weekly as LW, life_long as LL
from brain.eval.life_heldout import HELDOUT
from brain.eval.life_langguard import measure
from brain.source_tag import user_mask

WORK = PC.WORK


def prod_kl(cortex, base, heard_only: bool) -> dict:
    """KL (on vs pretrained) averaged over the reply positions (not inside a User: turn) of each held-out dialogue.
    heard_only: the slept terms act on the User: positions only (the HSW wake); else on every position."""
    p = cortex.plastic
    dt = p.z["emb.weight"].dtype
    kls = []
    with torch.no_grad():
        for t in HELDOUT:
            ids = cortex.pipe.encode(t)
            um = torch.tensor(user_mask(cortex.pipe, ids))
            rp = ~um
            p.enabled = False
            off = F.log_softmax(p(ids, base)[0].float(), -1)
            p.enabled = True
            p.expr_gain = um.to(dt)[:, None].to(off.device) if heard_only else None
            try:
                on = F.log_softmax(p(ids, base)[0].float(), -1)
            finally:
                p.expr_gain = None
            kl = (on.exp() * (on - off)).sum(-1)
            kls.append(float(kl[rp.to(kl.device)].mean()))
    return {"prod_kl": round(sum(kls) / len(kls), 6), "heard_only": heard_only}


def grad_engagement(b, n=24) -> dict:
    """Fresh adapters: replay-loss gradient norm on the adapters, masked (random split) vs unmasked, same episodes."""
    import random
    p = b._plastic()
    base = [s.float() for s in b.base]
    dt = p.z["emb.weight"].dtype
    texts = [e.text + "\n\n" for e in b.hippocampus.episodes if not e.permanent][:400]
    rng = random.Random(1)
    params = [q for q in p.parameters() if q.requires_grad]
    gm, gu = [], []
    for text in rng.sample(texts, min(n, len(texts))):
        ids = b.cortex.pipe.encode(text)
        if len(ids) < 3:
            continue
        for masked in (True, False):
            for q in params:
                q.grad = None
            if masked:
                u = rng.randint(1, len(ids) - 2)
                m = torch.zeros(len(ids), 1, dtype=dt, device=p.z["emb.weight"].device)
                m[:u] = 1.0
                p.expr_gain = m
            try:
                with torch.enable_grad():
                    lg, _ = p(ids, base)
                    if masked:
                        loss = F.cross_entropy(lg[u:-1], torch.tensor(ids[u + 1:], device=lg.device))
                    else:
                        loss = F.cross_entropy(lg[:-1], torch.tensor(ids[1:], device=lg.device))
                    loss.backward()
            finally:
                p.expr_gain = None
            g = float(sum(float(q.grad.float().norm()) ** 2 for q in params if q.grad is not None) ** 0.5)
            (gm if masked else gu).append(g)
    for q in params:
        q.grad = None
    return {"masked_mean": sum(gm) / len(gm), "unmasked_mean": sum(gu) / len(gu),
            "ratio": sum(gm) / max(sum(gu), 1e-30), "n": len(gm)}


def probe(b, qs, ctx, sim, h_off, qmark):
    sim.to(life.day_start(PC.CP + 1))
    b.set_lesions(hippocampus_off=h_off, consolidated_off=False)
    b.hippocampus.FREEZE_USE = True
    rows = []
    for pos, q in enumerate(qs):
        LW._fresh(b)
        LW._reseed_q(PC.SEED, q["qid"])
        snap = LW._snapshot(b)
        text = q["text"] + "?" if qmark and not q["text"].strip().endswith("?") else q["text"]
        try:
            reply, info = b.hear(text)
        finally:
            LW._restore(b, snap)
            LW._fresh(b)
        row = LL.score_q(q, reply, info.get("recalled"), ctx)
        row["pos"] = pos
        row["hsw"] = info.get("hsw")
        for k in ("fetch", "recall_choice", "inner_recollection"):
            if k in info:
                row[k] = info[k]
        rows.append(row)
    return {"summary": PC.summarize(rows), "rows": rows}


def run_arm(name, extra, nights, cortex, qs, ctx, sim, do_grad):
    t0 = time.time()
    d = os.path.join(WORK, f"hsw_{name}")
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(PC.TRUNK, d)
    os.remove(os.path.join(d, "cortex_adapters.pt"))
    sim.to(life.day_start(PC.CP) + 5 * 3600)
    b = Brain(d, cortex=cortex, lock=True, **life.arm_kw("intact", {"sleep_seed": PC.SEED, **extra}))
    rec = {"name": name, "extra": extra, "nights": nights}
    try:
        if do_grad:
            rec["grad_engagement"] = grad_engagement(b)
            print(name, "grad", rec["grad_engagement"], flush=True)
            if rec["grad_engagement"]["ratio"] < 0.01:
                rec["prekill"] = "gradient through the split < 1% of default"
                return rec
        rec["night_records"] = []
        for k in range(nights):
            t1 = time.time()
            b.sleep()
            r = {"night": k + 1, "seconds": round(time.time() - t1, 1), "adapter_norm": round(b._plastic().adapter_norm(), 1)}
            if getattr(b, "last_write_stream_record", None):
                r["write_stream"] = b.last_write_stream_record
            rec["night_records"].append(r)
            print(name, "night", r, flush=True)
        base = [s.float() for s in b.base]
        rec["heldout"] = measure(b.cortex, base)
        rec["prod_kl"] = prod_kl(b.cortex, base, heard_only=bool(extra.get("sleep_write_stream")))
        rec["prod_kl_all_on"] = prod_kl(b.cortex, base, heard_only=False)
        rec["hipoff"] = probe(b, qs, ctx, sim, True, False)
        print(name, "hipoff", rec["hipoff"]["summary"], flush=True)
        rec["hipoff_q"] = probe(b, qs, ctx, sim, True, True)
        print(name, "hipoff?", rec["hipoff_q"]["summary"], flush=True)
        rec["intact_q"] = probe(b, qs, ctx, sim, False, True)
        print(name, "intact?", rec["intact_q"]["summary"], flush=True)
        rec["wake_replies"] = getattr(b, "hsw_wake", None)
    finally:
        rec["seconds"] = round(time.time() - t0, 1)
        b.release()
        del b
        LW.free_gpu()
        shutil.rmtree(d, ignore_errors=True)
    return rec


def verdict(res):
    A = {a["name"]: a for a in res["arms"]}
    d, h = A.get("default"), A.get("heard")
    if h is None:
        return "no heard arm"
    if h.get("prekill"):
        return "PRE-KILL: " + h["prekill"]
    out, kill = [], False
    hs, hq = h["hipoff"]["summary"], h["hipoff_q"]["summary"]
    ds = d["hipoff"]["summary"] if d else None
    if hs["R_ok"] <= 2:
        kill = True; out.append(f"hip-off R {hs['R_ok']} <= 2 (content does not transit the state)")
    if ds and hs["R_ok"] < ds["R_ok"] - 1:
        kill = True; out.append(f"hip-off R {hs['R_ok']} < default {ds['R_ok']} - 1")
    if hs["first_person"] > 12:
        kill = True; out.append(f"first person {hs['first_person']}/50 > 12")
    if hs["words_mean"] < 25:
        kill = True; out.append(f"words {hs['words_mean']} < 25")
    return ("KILL: " if kill else "PASS: ") + "; ".join(out or [f"hip-off R {hs['R_ok']}, words {hs['words_mean']}, fp {hs['first_person']}"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nights", type=int, default=4)
    ap.add_argument("--arms", default="heard,default")
    ap.add_argument("--out", default="_scratch_mn/hsw_step0.json")
    a = ap.parse_args()
    os.makedirs(WORK, exist_ok=True)
    from brain.cortex import Cortex, resolve_model
    cortex = Cortex(model_path=resolve_model("1.5b"), device="cuda", cuda_precision="fp16")
    L = LL.load_life(PC.LIFE)
    qs = LL.questions(L, PC.CP, PC.SEED, 0)
    ctx = LL.probe_ctx(L, qs, PC.CP)
    sim = life.SimClock()
    clock.set(sim.now)
    res = {"nights": a.nights, "n_questions": len(qs), "arms": []}
    for name in a.arms.split(","):
        extra = {"sleep_write_stream": "heard"} if name == "heard" else {}
        res["arms"].append(run_arm(name, extra, a.nights, cortex, qs, ctx, sim, do_grad=name == "heard"))
        res["verdict"] = verdict(res)
        json.dump(res, open(a.out, "w"), indent=1, default=str)
        if res["arms"][-1].get("prekill"):
            break
    print("VERDICT", res["verdict"])


if __name__ == "__main__":
    main()
