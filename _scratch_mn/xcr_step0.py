"""XCR Step 0 (12-24). Definitions and kill bars: _scratch_mn/R2_XCR.md section 1 (committed BEFORE this job reads anything).
Run: python -u -m _scratch_mn.xcr_step0   (3090, via the queue, memcap 16, time guard 40 min)."""
import importlib.util, json, math, os, shutil, socket, subprocess, sys, time

import torch

sys.path.insert(0, os.getcwd())
from brain import clock, habit_contract as HC
from brain.brain import BIRTH, Brain
from brain.cortex import Cortex, resolve_model
from brain.eval import life, life_heldout, life_weekly as LW, life_long as LL
from brain.plastic_cortex import PlasticCortex
from _scratch_mn import r2_ablation as RA

OUT = "_scratch_mn/xcr_step0.json"
WORK = "_scratch_mn/work_xcr"
SEED, CP, GUARD_S, NORM_BAR = 42, 40, 40 * 60, 0.397
T0 = time.time()
spec = importlib.util.spec_from_file_location("probe_collapse", "_scratch_mn/probe_collapse.py")
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)


def save(out):
    json.dump(out, open(OUT, "w"), indent=1, default=str)


def over():
    return time.time() - T0 > GUARD_S


def fresh_night(cortex, sim, k, base_trunk):
    """One fresh night from zero adapters over the episodes i mod 3 == k (non-permanent, store order) + permanent."""
    d = os.path.join(WORK, f"fresh{k}")
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(base_trunk, d)
    os.remove(os.path.join(d, "cortex_adapters.pt"))
    sim.to(life.day_start(CP) + 5 * 3600)
    b = Brain(d, cortex=cortex, lock=True, **life.arm_kw("intact", {"sleep_seed": SEED}))
    try:
        eps = b.hippocampus.episodes
        nonp = [e for e in eps if not e.permanent]
        keep = {id(e) for e in nonp[k::3]} | {id(e) for e in eps if e.permanent}
        b.hippocampus.episodes = [e for e in eps if id(e) in keep]
        n_np = sum(1 for e in b.hippocampus.episodes if not e.permanent)
        n_pm = sum(1 for e in b.hippocampus.episodes if e.permanent)
        t = time.time()
        losses = b.sleep()
        pr = HC.products(b._plastic())
        rec = {"k": k, "n_nonperm": n_np, "n_perm": n_pm, "steps": len(losses), "seconds": round(time.time() - t, 1),
               "norm": float(b._plastic().adapter_norm())}
    finally:
        b.release()
        del b
        LW.free_gpu()
        shutil.rmtree(d, ignore_errors=True)
    return pr, rec


def variant_B(Bs, Vs, c_of):
    out = {}
    for key, (A, B) in Bs.items():
        c = c_of(key)
        V = Vs[key]
        out[key] = B - c * (B @ V.T) @ V if (c > 0 and V.shape[0] > 0) else B.clone()
    return out


def install(p, Bnew):
    with torch.no_grad():
        for (s, pr), B in Bnew.items():
            getattr(p, f"B_{pr}")[s].copy_(B.to(getattr(p, f"B_{pr}")[s].device, getattr(p, f"B_{pr}")[s].dtype))


def ask_identity(trunk, cortex, sim, kw):
    cp = os.path.join(WORK, "ident")
    shutil.rmtree(cp, ignore_errors=True)
    shutil.copytree(trunk, cp)
    sim.to(life.day_start(CP + 1))
    b = Brain(cp, cortex=cortex, lock=True, **life.arm_kw("intact", kw))
    try:
        LW._fresh(b)
        reply, _ = b.hear("What's your name?")
    finally:
        b.release()
        del b
        LW.free_gpu()
        shutil.rmtree(cp, ignore_errors=True)
    return reply


def main():
    os.makedirs(WORK, exist_ok=True)
    out = {"host": socket.gethostname(), "t_start": time.strftime("%Y-%m-%d %H:%M:%S"),
           "commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
           "trunk": RA.TRUNK, "adapters_sha256": RA.sha(os.path.join(RA.TRUNK, "cortex_adapters.pt")),
           "heldout_sha256": life_heldout.verify()}
    cortex = Cortex(model_path=resolve_model("1.5b"), device="cuda", cuda_precision="fp16")
    out["device"] = torch.cuda.get_device_name(0)
    L = LL.load_life(RA.LIFE)
    out["life_sha256"] = L["_sha256"]
    sim = life.SimClock()
    clock.set(sim.now)
    # ---- (a)1: three fresh nights
    snaps, nights = [], []
    for k in range(3):
        pr, rec = fresh_night(cortex, sim, k, RA.TRUNK)
        snaps.append(pr)
        nights.append(rec)
        out["fresh_nights"] = nights
        print("fresh night", json.dumps(rec), flush=True)
        save(out)
        if over():
            out["verdict"] = "GUARD"
            save(out)
            return
    # ---- (a)2: common mode
    modes = {}
    for key in snaps[0]:
        modes[key] = HC.common_mode_factored([s[key] for s in snaps], 8)
    sm = HC.summary(modes)
    tot_m, tot_d = sum(m["m_sq"] for m in modes.values()), sum(m["d_sq"] for m in modes.values())
    rho_all = tot_m / tot_d
    rho_t_all = min(max((rho_all - 1 / 3) / (2 / 3), 0.0), 1.0)
    sd = torch.load(os.path.join(RA.TRUNK, "cortex_adapters.pt"), map_location="cpu")
    W40 = {}
    for s in {k[0] for k in modes}:
        for pr in ("k", "v"):
            W40[(s, pr)] = (sd["adapters"][f"A_{pr}.{s}"].float(), sd["adapters"][f"B_{pr}.{s}"].float())
    Vs = {key: m["vh"].float() for key, m in modes.items()}
    w_sq, wp_sq = {}, {}
    for key, (A, B) in W40.items():
        W = (A @ B).double()
        w_sq[key] = float((W * W).sum())
        WV = W @ Vs[key].double().T
        wp_sq[key] = float((WV * WV).sum())
    phi = sum(wp_sq.values()) / sum(w_sq.values())
    per_layer = {}
    for (s, pr), m in modes.items():
        per_layer.setdefault(int(s), []).append(m["rho_t"])
    out["common_mode"] = {"rho_overall": rho_all, "rho_t_overall": rho_t_all, "rho_t_dsq_weighted": sm["rho_t_weighted"],
                          "rho_t_mean_key": sm["rho_t_mean"], "phi": phi,
                          "rho_t_by_layer": {l: sum(v) / len(v) for l, v in sorted(per_layer.items())},
                          "per_key": sm["per_key"]}
    print("common mode", json.dumps({k: v for k, v in out["common_mode"].items() if k not in ("per_key", "rho_t_by_layer")}), flush=True)
    if rho_t_all < 0.25 or phi < 0.30:
        out["verdict"] = "STOP"
        out["why"] = ("rho_t_overall < 0.25: no cross-cycle common mode" if rho_t_all < 0.25 else "") + \
                     (" phi < 0.30: W40 is not in the common subspace" if phi < 0.30 else "")
        out["total_seconds"] = round(time.time() - T0, 1)
        save(out)
        print("verdict", out["verdict"], out["why"], flush=True)
        return
    # ---- (a)3: variants read by the Meter
    p = PlasticCortex(cortex, rank=8)
    p.load_state_dict({k: v.to(p.z["emb.weight"].device) for k, v in sd["adapters"].items()})
    full_norm = float(p.adapter_norm())
    eps = json.load(open(os.path.join(RA.TRUNK, "episodes.json")))
    _, base = cortex.read(BIRTH, None)
    base = [x.float() for x in base]
    spans, span_meta, n_cand = RA.build_spans(cortex, eps, L["ledger"]["facts"], RA.N_SPANS, RA.SPAN_SEED)
    held = list(life_heldout.HELDOUT)[:24]
    M = RA.Meter(p, cortex, base, spans, held)
    out["spans"] = {"n_used": len(spans), "meta": span_meta[:60]}
    out["fp_off"] = M.fp_off

    def norm_at(c):
        return sum(math.sqrt(max(w_sq[k] - (2 * c - c * c) * wp_sq[k], 0.0)) for k in W40)

    target = NORM_BAR * sum(math.sqrt(w_sq[k]) for k in W40)
    c_match = None
    if norm_at(1.0) <= target:
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if norm_at(mid) > target else (lo, mid)
        c_match = (lo + hi) / 2
    out["c_match"] = c_match
    out["norm_at_c1_over_target"] = norm_at(1.0) / target
    reads = {}
    reads["full"] = M.read()
    cf = reads["full"]["credit"]
    plan = {"U": ("uniform", NORM_BAR), "X-nat": ("x", None), "X-0": ("x", 1.0)}
    if c_match is not None:
        plan["X-match"] = ("x", c_match)
    Bv = {}
    for name, (kind, c) in plan.items():
        if kind == "uniform":
            Bnew = {key: B * c for key, (A, B) in W40.items()}
        elif name == "X-nat":
            Bnew = variant_B(W40, Vs, lambda key: modes[key]["rho_t"])
        else:
            Bnew = variant_B(W40, Vs, lambda key: c)
        install(p, Bnew)
        r = M.read()
        r["retained"] = r["credit"] / cf
        r["norm_ratio"] = r["norm"] / full_norm
        reads[name] = r
        Bv[name] = Bnew
        print("variant", name, json.dumps(r), flush=True)
        out["reads"] = reads
        save(out)
    install(p, {key: B for key, (A, B) in W40.items()})
    reads["full"]["retained"] = 1.0
    U = reads["U"]
    if c_match is None:
        out["verdict"] = "INCONCLUSIVE"
        out["why"] = "X-match norm target unreachable (c=1 leaves norm above 0.397 x full)"
    else:
        X = reads["X-match"]
        pas = X["retained"] >= U["retained"] + 0.10 and X["kl"] <= U["kl"] and X["fp"] <= U["fp"]
        kill = X["retained"] < U["retained"] + 0.05 or X["kl"] > 1.1 * U["kl"]
        out["a_test"] = {"X_retained": X["retained"], "U_retained": U["retained"], "X_kl": X["kl"], "U_kl": U["kl"],
                         "X_fp": X["fp"], "U_fp": U["fp"], "PASS": bool(pas), "KILL": bool(kill)}
        out["verdict"] = "PASS" if pas else "KILL" if kill else "INCONCLUSIVE"
    out["part_a_seconds"] = round(time.time() - T0, 1)
    save(out)
    print("part (a) verdict", out["verdict"], flush=True)
    if out["verdict"] != "PASS" or over():
        out["total_seconds"] = round(time.time() - T0, 1)
        save(out)
        return
    # ---- behaviour (descriptive) for X-match and U, then identity
    qs = LL.questions(L, pc.CP, pc.SEED, 0)
    ctx = LL.probe_ctx(L, qs, pc.CP)
    trunks = {}
    for name in ("X-match", "U"):
        d = os.path.join(WORK, f"trunk_{name}")
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(RA.TRUNK, d)
        install(p, Bv[name])
        s2 = torch.load(os.path.join(d, "cortex_adapters.pt"), map_location="cpu")
        for k, v in p.state_dict().items():
            if k in s2["adapters"]:
                s2["adapters"][k] = v.detach().cpu().clone()
        torch.save(s2, os.path.join(d, "cortex_adapters.pt"))
        trunks[name] = d
    del M, p
    LW.free_gpu()
    out["behaviour"] = []
    for name in ("X-match", "U"):
        for tag, h_off, qm in (("hip-off", True, False), ("V1", False, True)):
            rec = pc.run_variant(f"{name}-{tag}", trunks[name], cortex, qs, ctx, sim, {"sleep_seed": pc.SEED}, h_off, qmark=qm)
            rec.pop("rows", None)
            out["behaviour"].append(rec)
            save(out)
        out.setdefault("identity", {})[name] = ask_identity(trunks[name], cortex, sim, {"sleep_seed": pc.SEED})
        save(out)
    for d in trunks.values():
        shutil.rmtree(d, ignore_errors=True)
    bx = {r["name"]: r["summary"] for r in out["behaviour"]}
    out["behaviour_test"] = {"hipoff_R_X": bx["X-match-hip-off"]["R_ok"], "hipoff_R_U": bx["U-hip-off"]["R_ok"],
                             "fp_X": bx["X-match-hip-off"]["first_person"], "fp_U": bx["U-hip-off"]["first_person"],
                             "identity_X_nova": "nova" in out["identity"]["X-match"].lower(),
                             "identity_U_nova": "nova" in out["identity"]["U"].lower()}
    if not out["behaviour_test"]["identity_X_nova"]:
        out["verdict"] = "KILL"
        out["why"] = "identity failure (not Nova) at X-match"
    save(out)
    if out["verdict"] != "PASS" or over():
        out["total_seconds"] = round(time.time() - T0, 1)
        save(out)
        return
    # ---- (b): one default night vs one XCR night from W40
    out["part_b"] = {}
    for name, flag in (("default", None), ("xcr", True)):
        d = os.path.join(WORK, f"night_{name}")
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(RA.TRUNK, d)
        sim.to(life.day_start(CP) + 5 * 3600)
        b = Brain(d, cortex=cortex, lock=True, **life.arm_kw("intact", {"sleep_seed": SEED, "sleep_habit_contract": flag}))
        try:
            t = time.time()
            losses = b.sleep()
            Mb = RA.Meter(b._plastic(), cortex, base, spans, held)
            r = Mb.read()
            r.update(steps=len(losses), seconds=round(time.time() - t, 1))
            if b.last_habit_contract_record:
                hr = dict(b.last_habit_contract_record)
                hr.pop("per_key", None)
                r["habit_record"] = hr
            out["part_b"][name] = r
            print("night", name, json.dumps(r), flush=True)
            del Mb
        finally:
            b.release()
            del b
            LW.free_gpu()
            shutil.rmtree(d, ignore_errors=True)
        save(out)
    pb = out["part_b"]
    bk = pb["xcr"]["kl"] > 0.6 * pb["default"]["kl"] or pb["xcr"]["credit"] < 0.8 * pb["default"]["credit"]
    out["b_test"] = {"kl_ratio": pb["xcr"]["kl"] / pb["default"]["kl"], "credit_ratio": pb["xcr"]["credit"] / pb["default"]["credit"],
                     "KILL": bool(bk)}
    out["verdict_b"] = "KILL" if bk else "PASS"
    out["total_seconds"] = round(time.time() - T0, 1)
    save(out)
    print("part (b) verdict", out["verdict_b"], flush=True)


if __name__ == "__main__":
    main()
