"""DCR Step 0 (12-24): OFFLINE on the saved day-40 trunk of L-dev-04 on s42 (norm 979). READ-ONLY on the trunk (disk copies).
Stages (each writes _scratch_mn/dcr_step0.json):
  1. tags: dream + engram tags per SVD component (brain/dream_renorm.py, apply=False); separability pre-kill (a).
  2. matched kappas: norm 490 and 245 (closed form from sigma), and the rule-2 kappa (dream KL = a fresh one-night brain's).
  3. continuous read: teacher-forced gain of the told key on the R questions (adapters on minus off), held-out KL, permanent
     texts' gain; uniform gains {1.0, .7, .5, .35, .25, .1} for the frontier, and DCR@490, DCR@245, DCR@rule2.
  4. the probe harness (_scratch_mn/probe_collapse.run_variant): hippocampus-off (H) and '?' (V1) arms per DCR target.
Kill rules are evaluated in dcr_verdict() from the written json only."""
import json, math, os, shutil, sys, time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
import probe_collapse as PC
from brain import clock, dream_renorm as DR
from brain.brain import Brain
from brain.eval import life, life_weekly as LW, life_long as LL
from brain.eval.life_langguard import measure

SMOKE = os.environ.get("DCR_SMOKE")   # CPU, 0.1B, a made trunk, 6 questions: the plumbing check before a GPU slot is spent
OUT = "_scratch_mn/dcr_step0_smoke.json" if SMOKE else "_scratch_mn/dcr_step0.json"
WORK = PC.WORK
if SMOKE:
    PC.TRUNK = SMOKE


def save(res):
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1, default=str)


def save_to(path, res):
    with open(path, "w") as fh:
        json.dump(res, fh, indent=1, default=str)


def open_brain(trunk, cortex, sim, name):
    cp = os.path.join(WORK, f"dcr_{name}")
    shutil.rmtree(cp, ignore_errors=True)
    shutil.copytree(trunk, cp)
    sim.to(life.day_start(PC.CP) + 5 * 3600)
    return Brain(cp, cortex=cortex, lock=True, **life.arm_kw("intact", {"sleep_seed": PC.SEED})), cp


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def g_of(d, r, kappa, eps):
    return 1.0 / (1.0 + kappa * d.clamp_min(0) / (r.clamp_min(0) + eps))


def norm_of(S, g):
    return float(((S * g) ** 2).sum(-1).sqrt().sum())


def solve_kappa(S, d, r, eps, target):
    """kappa with norm(kappa) = target (norm falls monotonically with kappa); log-space bisection. None if unreachable."""
    if norm_of(S, g_of(d, r, 1e12, eps)) > target:
        return None
    lo, hi = 1e-9, 1e12
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        n = norm_of(S, g_of(d, r, mid, eps))
        if n > target:
            lo = mid
        else:
            hi = mid
        if abs(n - target) < 0.05:
            break
    return mid


def key_gain(b, plastic, base, probes, ctx_byid):
    """Teacher-forced log p of the told key after 'User: <q>\\n\\nAssistant:' (a read of the cortex alone, no hippocampus):
    log-sum-exp over the key as written and capitalised; gain = adapters on minus off, mean over the R questions."""
    pipe = plastic.cortex.pipe
    fr = b._asst
    gains = []
    for q in probes:
        keys = (ctx_byid.get(q["qid"]) or {}).get("expect_keys") or []
        if not keys or not q["kind"].startswith("R"):
            continue
        k = keys[0]
        pre = pipe.encode(f"User: {q['text']}\n\n{fr}")
        lps = {}
        for en in (True, False):
            vals = []
            for form in {k, k.capitalize()}:
                tail = pipe.encode(" " + form)
                ids = pre + tail
                was = plastic.enabled
                plastic.enabled = en
                try:
                    with torch.no_grad():
                        lg, _ = plastic(ids, [x.float().clone() for x in base])
                finally:
                    plastic.enabled = was
                lp = F.log_softmax(lg[len(pre) - 1:-1].float(), -1)
                vals.append(float(lp.gather(1, torch.tensor(tail, device=lp.device)[:, None]).sum()))
            lps[en] = float(torch.logsumexp(torch.tensor(vals), 0))
        gains.append(lps[True] - lps[False])
    return {"n": len(gains), "mean": float(np.mean(gains)) if gains else None, "gains": [round(g, 3) for g in gains]}


def perm_gain(b, plastic, base):
    out = []
    pipe = plastic.cortex.pipe
    for e in b.hippocampus.episodes:
        if not e.permanent:
            continue
        ids = pipe.encode(f"{e.text}\n\n")
        row = {}
        for en in (True, False):
            was = plastic.enabled
            plastic.enabled = en
            try:
                with torch.no_grad():
                    lg, _ = plastic(ids, [x.float().clone() for x in base])
            finally:
                plastic.enabled = was
            lp = F.log_softmax(lg[:-1].float(), -1).gather(1, torch.tensor(ids[1:], device=lg.device)[:, None])[:, 0]
            row[en] = float(lp.sum())
        out.append({"text": e.text[:60], "gain": round(row[True] - row[False], 3)})
    return out


def read_variant(name, trunk, cortex, sim, qs, ctx):
    """Open a copy, read held-out KL, norm, key gain, permanent gains. No question generation."""
    b, cp = open_brain(trunk, cortex, sim, "read_" + name)
    try:
        p = b._plastic()
        base = [s.float() for s in b.base]
        rec = {"name": name, "adapter_norm": round(p.adapter_norm(), 1), "heldout": measure(b.cortex, base),
               "key_gain": key_gain(b, p, base, qs, ctx["_byid"]), "perm_gain": perm_gain(b, p, base)}
    finally:
        b.release(); LW.free_gpu(); shutil.rmtree(cp, ignore_errors=True)
    print("read", name, rec["adapter_norm"], rec["heldout"]["kl"], rec["key_gain"]["mean"], flush=True)
    return rec


def make_dcr_trunk(name, g, trunk, cortex, sim):
    """A trunk copy whose adapters are the day-40 ones rewritten with per-component factors g (n_sets x r)."""
    d = os.path.join(WORK, f"trunk_{name}")
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(trunk, d)
    b, cp = open_brain(d, cortex, sim, "mk_" + name)
    try:
        p = b._plastic()
        DR.apply_factors(p, DR.components(p), g.to(p.A_k["0"].device))
        b._adapters_dirty = True
        b.save()
        shutil.copy(os.path.join(cp, "cortex_adapters.pt"), os.path.join(d, "cortex_adapters.pt"))
    finally:
        b.release(); LW.free_gpu(); shutil.rmtree(cp, ignore_errors=True)
    return d


def main():
    from brain.cortex import Cortex, resolve_model
    os.makedirs(WORK, exist_ok=True)
    if SMOKE:
        cortex = Cortex(model_path=resolve_model("0.1b"), device="cpu")
    else:
        cortex = Cortex(model_path=resolve_model("1.5b"), device="cuda", cuda_precision="fp16")
    L = LL.load_life(PC.LIFE)
    qs = LL.questions(L, PC.CP, PC.SEED, 0)
    if SMOKE:
        qs = qs[:6]
    ctx = LL.probe_ctx(L, qs, PC.CP)
    sim = life.SimClock(); clock.set(sim.now)
    res = {"stage": 0, "cp": PC.CP}
    t0 = time.time()
    # ---------- 1. tags
    b, cp = open_brain(PC.TRUNK, cortex, sim, "tags")
    try:
        p = b._plastic(); base = [s.float() for s in b.base]
        rec = b._dream_renorm_night(p, base, kappa=1.0, apply=False)
        d, r, S, comps, dreams = rec["_d"].cpu(), rec["_r"].cpu(), rec["_sigma"].cpu(), rec["_comps"], rec["_dreams"]
        eps = rec["eps"]
        ranks = []
        for k, c in enumerate(comps):
            ranks += [(c[0], c[1], i) for i in range(S.shape[1])]
        dflat, rflat, Sflat = d.flatten().numpy(), r.flatten().numpy(), S.flatten().numpy()
        ratio = np.clip(dflat, 0, None) / (np.clip(rflat, 0, None) + eps)
        order = np.argsort(-ratio)
        top = order[: max(1, int(round(0.2 * len(order))))]
        dpos = np.clip(dflat, 0, None)
        sep = {"top20_share_of_pos_d": float(dpos[top].sum() / max(dpos.sum(), 1e-30)),
               "top20_share_of_signed_d": float(dflat[top].sum() / dflat.sum()) if dflat.sum() != 0 else None,
               "spearman_d_r": spearman(dflat, rflat), "n_components": int(len(order)),
               "n_d_pos": int((dflat > 0).sum()), "n_r_pos": int((rflat > 0).sum()),
               "sum_d": float(dflat.sum()), "sum_r": float(rflat.sum()), "eps": eps}
        res["tags"] = {k: v for k, v in rec.items() if not k.startswith("_")}
        res["separability"] = sep
        res["sets"] = [[c[0], c[1]] for c in comps]
        res["d"], res["r"], res["sigma"] = dflat.tolist(), rflat.tolist(), Sflat.tolist()
        # dream KL read with the original adapters (the dream set is fixed)
        res["dream_kl_day40"] = DR.dream_kl(p, base, dreams)
        res["norm_day40"] = p.adapter_norm()
        # ---------- 2. matched kappas
        dt, rt, St = d, r, S
        kap = {}
        for tag, target in (("n490", 489.6), ("n245", 244.8)):
            kap[tag] = solve_kappa(St, dt, rt, eps, target)
        # rule 2: kappa with dream KL == a fresh one-night brain's dream KL on the same dreams (stage 2b below)
        orig = {k: v.detach().clone() for k, v in p.state_dict().items() if k.startswith(("A_", "B_"))}
        res["kappas"] = kap
    finally:
        pass
    save(res)
    # one-night fresh brain: the night-1 dream KL (F1 geometry) read on the SAME dreams
    d1 = PC.variant_trunk("dcrF1", drop_adapters=True)
    b1, cp1 = open_brain(d1, cortex, sim, "f1")
    try:
        b1.sleep()
        p1 = b1._plastic()
        res["dream_kl_night1"] = DR.dream_kl(p1, [s.float() for s in b1.base], dreams)
        res["norm_night1"] = p1.adapter_norm()
    finally:
        b1.release(); LW.free_gpu(); shutil.rmtree(cp1, ignore_errors=True); shutil.rmtree(d1, ignore_errors=True)
    # bisect kappa on the dream KL (apply on the day-40 brain, restore after every trial)
    tgt = res["dream_kl_night1"]
    def kl_at(kappa):
        DR.apply_factors(p, comps, g_of(dt, rt, kappa, eps).to(p.A_k["0"].device))
        try:
            return DR.dream_kl(p, base, dreams)
        finally:
            with torch.no_grad():
                for n_, prm in p.named_parameters():
                    if n_ in orig:
                        prm.copy_(orig[n_])
    lo, hi = 0.0, 1e9
    if kl_at(hi) > tgt:
        kap["rule2"] = None
    else:
        lo_, hi_ = 1e-6, 1e9
        for _ in range(40):
            mid = math.sqrt(lo_ * hi_)
            if kl_at(mid) > tgt:
                lo_ = mid
            else:
                hi_ = mid
        kap["rule2"] = hi_
    res["kappas"] = kap
    try:
        b.release()
    finally:
        shutil.rmtree(cp, ignore_errors=True)
    # free every plastic copy (each Brain holds a float32 weight copy: three live brains OOM the 24 GB card)
    import gc
    del b, p, base, comps, orig, b1, p1
    gc.collect(); LW.free_gpu()
    save(res)
    sep = res["separability"]
    print("separability", sep, flush=True)
    if sep["top20_share_of_pos_d"] < 0.40 or sep["spearman_d_r"] > 0.70:
        res["verdict"] = {"killed": "a", "why": "separability pre-kill", **sep}
        save(res)
        print("KILL (a): separability", flush=True)
        return
    # ---------- 3. continuous reads
    targets = []
    for tag in ("n490", "n245", "rule2"):
        if kap.get(tag) is not None:
            targets.append((tag, g_of(dt, rt, kap[tag], eps)))
    res["reads"] = []
    for gain in ((1.0, 0.5) if SMOKE else (1.0, 0.7, 0.5, 0.35, 0.25, 0.1)):
        tr = PC.variant_trunk(f"U{gain}", gain=gain)
        try:
            res["reads"].append({"kind": "uniform", "gain": gain, **read_variant(f"U{gain}", tr, cortex, sim, qs, ctx)})
        finally:
            shutil.rmtree(tr, ignore_errors=True)
        save(res)
    trunks = {}
    for tag, g in targets:
        trunks[tag] = make_dcr_trunk(tag, g, PC.TRUNK, cortex, sim)
        res["reads"].append({"kind": "dcr", "target": tag, "kappa": kap[tag], **read_variant("DCR_" + tag, trunks[tag], cortex, sim, qs, ctx)})
        save(res)
    # ---------- 4. the probe harness, DCR targets (H = hippocampus-off, V1 = '?' intact)
    res["probe"] = []
    kw = {"sleep_seed": PC.SEED}
    for tag, _g in targets:
        if tag == "rule2" and len(targets) > 2 and False:
            continue
        for nm, h_off, qm in ((f"H_{tag}", True, False), (f"V1_{tag}", False, True)):
            res["probe"].append(PC.run_variant(nm, trunks[tag], cortex, qs, ctx, sim, kw, h_off, qmark=qm))
            save(res)
    for t in trunks.values():
        shutil.rmtree(t, ignore_errors=True)
    res["verdict"] = dcr_verdict(res)
    res["seconds"] = round(time.time() - t0, 1)
    save(res)
    print(json.dumps(res["verdict"], indent=1))


def dcr_verdict(res):
    """Kill rules (JUDGE.md eng-1 + amendments). Baselines are from probe_collapse.json (H05: KL .97, fp 16, R 6; H025: R 2)."""
    out = {}
    reads = {x.get("target") or x.get("gain"): x for x in res["reads"]}
    uni = sorted([(x["heldout"]["kl"], x["key_gain"]["mean"], x["gain"]) for x in res["reads"] if x["kind"] == "uniform"])
    def frontier(kl):
        xs = [u[0] for u in uni]; ys = [u[1] for u in uni]
        return float(np.interp(kl, xs, ys))
    pr = {x["name"]: x for x in res["probe"]}
    for tag, base_kl, base_fp, base_R in (("n490", 0.97, 16, 6), ("n245", 0.445, 12, 2)):
        rd = reads.get(tag)
        h = pr.get(f"H_{tag}")
        if rd is None or h is None:
            out[tag] = {"missing": True}
            continue
        s = h["summary"]
        fg = frontier(rd["heldout"]["kl"])
        out[tag] = {"kl": rd["heldout"]["kl"], "kl_uniform_same_norm": base_kl, "fp_H": s["first_person"], "fp_uniform": base_fp,
                    "R_H": s["R_ok"], "R_uniform": base_R, "words_H": s["words_mean"], "key_gain": rd["key_gain"]["mean"],
                    "key_gain_frontier_same_kl": fg,
                    "gain_over_frontier_pct": round(100 * (rd["key_gain"]["mean"] - fg) / abs(fg), 1) if fg else None}
    o = out.get("n490", {})
    if not o.get("missing"):
        o["kill_b"] = not (o["kl"] <= 0.73 and o["fp_H"] <= 12)
        o["kill_c"] = o["R_H"] < 6
        o["words_ok"] = o["words_H"] >= 20
    o2 = out.get("n245", {})
    if not o2.get("missing"):
        o2["kill_c"] = o2["R_H"] < 2
    kg = [x for x in (o.get("gain_over_frontier_pct"), o2.get("gain_over_frontier_pct")) if x is not None]
    out["kill_amend2_answer_gain_within_10pct_of_frontier"] = bool(kg) and all(x < 10 for x in kg)
    out["killed"] = bool(o.get("kill_b") or o.get("kill_c") or o2.get("kill_c") or out["kill_amend2_answer_gain_within_10pct_of_frontier"]
                         or not o.get("words_ok", False))
    out["note"] = "R_uniform at norm 490 is H05 (6/39); at 245 H025 (2/39); counts are 2-8 rows, read with the continuous gain"
    return out


if __name__ == "__main__":
    main()
