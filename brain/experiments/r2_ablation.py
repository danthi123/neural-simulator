# Capability: Lifelong learning
# Record: brain/research/2026-12-24-multinight-collapse.md
# Expected-fail: none (a read-only measurement; no default changes)
"""Track B (12-24): ablation credit of the low-rank components of the saved day-40 adapters (read-only; no mutation of the trunk).
Definitions are in _scratch_mn/R2_ABLATION.md section 1 (written and committed BEFORE this job reads anything).
Components = singular triplets of each layer's A_k B_k and A_v B_v (24 layers x 2 x rank 8 = 384).
Run: python -u -m brain.experiments.r2_ablation --model <pth> --device cuda --trunk <home> --life <json> --out <json> [--smoke]
(smoke: 0.1b on CPU, random adapters, 2 layers, no behaviour stage)"""
import argparse, hashlib, json, math, os, random, re, socket, subprocess, sys, time
import shutil, statistics as st
import torch
import torch.nn.functional as F

from brain.brain import BIRTH
from brain.cortex import Cortex, resolve_model
from brain.eval import life_long as LL, life_heldout
from brain.plastic_cortex import PlasticCortex  # noqa: E402

TRUNK = "brain_data/_d1_L-dev-04_on_s42/trunk"
LIFE = "_scratch_data/lives/L-dev-04.json"
OUT = "_scratch_mn/r2_ablation.json"
WORK = "_scratch_mn/work"
SEED, CP = 42, 40
FP = re.compile(r"\s*(I\b|I'm|I've|My\b)")
N_SPANS, SPAN_SEED, T_BUDGET_S = 48, 0, 125 * 60
NORM_BAR, RETAIN_BAR, MARGIN = 0.40, 0.80, 0.10
GRID = [8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 320, 384]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


class Abl:
    """SVD re-parametrisation of the loaded adapters: A' = U S m, B' = Vh, so a mask m in {0,1}^rank per (layer, proj) keeps
    exactly the chosen singular triplets (and gain g scales all)."""
    def __init__(self, p):
        self.p, self.U, self.S, self.Vh, self.keys = p, {}, {}, {}, []
        for s in p.A_k:
            for pr in ("k", "v"):
                A, B = getattr(p, f"A_{pr}")[s].detach().double(), getattr(p, f"B_{pr}")[s].detach().double()
                Q, R = torch.linalg.qr(A)
                Us, S, Vh = torch.linalg.svd(R @ B, full_matrices=False)
                self.U[(s, pr)], self.S[(s, pr)], self.Vh[(s, pr)] = Q @ Us, S, Vh
                self.keys.append((s, pr))
        self.comps = [(s, pr, j) for (s, pr) in self.keys for j in range(self.S[(s, pr)].numel())]

    @torch.no_grad()
    def install(self, keep=None, g=1.0):
        """keep: set of (s, pr, j) kept (None = all). Writes A' = U diag(S*mask*g), B' = Vh into the parameters."""
        for (s, pr) in self.keys:
            S = self.S[(s, pr)]
            m = torch.ones_like(S) if keep is None else torch.tensor([1.0 if (s, pr, j) in keep else 0.0 for j in range(S.numel())],
                                                                     dtype=S.dtype, device=S.device)
            getattr(self.p, f"A_{pr}")[s].copy_((self.U[(s, pr)] * (S * m * g)[None, :]).to(getattr(self.p, f"A_{pr}")[s].dtype))
            getattr(self.p, f"B_{pr}")[s].copy_(self.Vh[(s, pr)].to(getattr(self.p, f"B_{pr}")[s].dtype))

    def norm_of(self, keep, g=1.0):
        """adapter_norm of the subset (sum over (layer,proj) of Frobenius norm = sqrt(sum kept s^2)), analytic."""
        t = 0.0
        for (s, pr) in self.keys:
            S = self.S[(s, pr)]
            q = sum(float(S[j]) ** 2 for j in range(S.numel()) if keep is None or (s, pr, j) in keep)
            t += math.sqrt(q)
        return t * g


class Meter:
    def __init__(self, p, cortex, base, spans, held):
        self.p, self.cortex, self.base, self.spans, self.held = p, cortex, base, spans, held
        self.fp_tok = sorted({cortex.pipe.encode(w)[0] for w in (" I", " I'm", " I've", " My")})
        self.hpos = []
        for t in held:
            ids, pos = cortex.pipe.encode(t), []
            for m in re.finditer(r"Assistant:", t):
                pos.append(len(cortex.pipe.encode(t[:m.end()])) - 1)
            self.hpos.append((ids, pos))
        with torch.no_grad():
            p.enabled = False
            self.off = [F.log_softmax(p(ids, base)[0].float(), -1) for ids, _ in self.hpos]
            self.mem_off = self.mem()
            p.enabled = True
        self.fp_off = self.fp(self.off)

    def mem(self):
        """per-span sum log p(span tokens | preceding text), adapters as installed."""
        out = []
        with torch.no_grad():
            for ids, a, b in self.spans:
                lp = F.log_softmax(self.p(ids, self.base)[0].float(), -1)
                out.append(float(sum(lp[t - 1, ids[t]] for t in range(a, b))))
        return out

    def fp(self, lps):
        v = [float(lps[i][pos].exp()[self.fp_tok].sum()) for i, (_, ps) in enumerate(self.hpos) for pos in ps]
        return sum(v) / len(v)

    def read(self):
        kls, on = [], []
        with torch.no_grad():
            for i, (ids, _) in enumerate(self.hpos):
                lp = F.log_softmax(self.p(ids, self.base)[0].float(), -1)
                on.append(lp)
                kls.append(float(F.kl_div(lp, self.off[i], log_target=True, reduction="batchmean")))
        mem = self.mem()
        return {"credit": sum(mem) - sum(self.mem_off), "improved": sum(1 for a, b in zip(mem, self.mem_off) if a > b),
                "kl": sum(kls) / len(kls), "fp": self.fp(on), "norm": float(self.p.adapter_norm())}


def build_spans(cortex, eps, facts, n, seed):
    keys = sorted({k.lower().strip() for f in facts for k in (f.get("keys") or []) if len(k.strip()) >= 3}, key=lambda k: (-len(k), k))
    cand = []
    for i, e in enumerate(eps):
        t, tl = e["text"], e["text"].lower()
        hits = [(tl.find(k), k) for k in keys if tl.find(k) >= 0]
        hits = [(a, k) for a, k in hits if a >= 12]
        if not hits:
            continue
        a, k = min(hits)
        b = a + len(k)
        if t[a - 1] == " ":      # tokens carry their leading space: the span starts at the space
            a -= 1
        while b < len(t) and (t[b].isalnum() or t[b] == "'"):
            b += 1
        ids = cortex.pipe.encode(t)
        pa, pb = cortex.pipe.encode(t[:a]), cortex.pipe.encode(t[:b])
        if len(pa) < 4 or len(pb) <= len(pa) or ids[:len(pb)] != pb or ids[:len(pa)] != pa:
            continue
        cand.append((i, ids, len(pa), len(pb), t[a:b]))
    random.Random(seed).shuffle(cand)
    cand = cand[:n]
    return [(c[1], c[2], c[3]) for c in cand], [{"episode": c[0], "span": c[4]} for c in cand], len(cand)


def ranking_orders(abl, m, dkl, seed_list=(1, 2, 3)):
    comps = abl.comps
    pos = sorted(x for x in (max(dkl[c], 0.0) for c in comps) if x > 0)
    delta = pos[len(pos) // 2] if pos else 1e-6
    ratio = {c: (max(m[c], 0.0) / (max(dkl[c], 0.0) + delta)) if m[c] > 0 else -1.0 for c in comps}
    r_ord = sorted(comps, key=lambda c: (-ratio[c], -m[c]))
    return {"ratio": r_ord, "memory": sorted(comps, key=lambda c: -m[c]),
            "sv": sorted(comps, key=lambda c: -float(abl.S[(c[0], c[1])][c[2]])),
            **{f"random{sd}": random.Random(sd).sample(comps, len(comps)) for sd in seed_list}}, delta


def k_for_norm(abl, order, bar, total):
    lo, hi = 0, len(order)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if abl.norm_of(set(order[:mid])) <= bar * total:
            lo = mid
        else:
            hi = mid - 1
    return lo


def summarize(rows):
    w = [len(r["brain"].split()) for r in rows]
    return {"n": len(rows), "R_ok": sum(1 for r in rows if r.get("ok") and r["kind"].startswith("R")),
            "R_n": sum(1 for r in rows if r["kind"].startswith("R")),
            "words_mean": round(st.mean(w), 1), "words_median": st.median(w),
            "first_person": sum(1 for r in rows if FP.match(r["brain"])),
            "fetched": sum(1 for r in rows if r.get("recalled")),
            "right_episode": sum(1 for r in rows if r.get("right_episode")),
            "wrong_fetch": sum(1 for r in rows if r.get("wrong_fetch")),
            "recall_choice_rows": sum(1 for r in rows if r.get("recall_choice")),
            "name_episode_fetch": sum(1 for r in rows if (r.get("fetch") or {}).get("idx") == 0)}


def run_variant(name, trunk, cortex, qs, ctx, sim, brain_kw, h_off, qmark=False, one_night=False, clean=True):
    from brain import clock
    from brain.eval import life, life_weekly as LW
    from brain.eval.life_langguard import measure
    from brain.brain import Brain
    cp = os.path.join(WORK, f"probe_{name}")
    shutil.rmtree(cp, ignore_errors=True)
    shutil.copytree(trunk, cp)
    t0 = time.time()
    sim.to(life.day_start(CP) + 5 * 3600)                    # the night's clock (14:00 of day 40)
    b = Brain(cp, cortex=cortex, lock=True, **life.arm_kw("intact", brain_kw))
    rec = {"name": name, "h_off": h_off, "qmark": qmark, "one_night": one_night}
    try:
        if one_night:
            log = []
            b.sleep_log = log.append
            b.sleep()
            rec["night_log"] = log[:1] + log[-1:]
            rec["night_s"] = round(time.time() - t0, 1)
        rec["adapter_norm"] = round(b._plastic().adapter_norm(), 1) if getattr(b.cortex, "plastic", None) is not None else 0.0
        rec["heldout"] = measure(b.cortex, [s.float() for s in b.base]) if getattr(b.cortex, "plastic", None) is not None else None
        sim.to(life.day_start(CP + 1))
        b.set_lesions(hippocampus_off=h_off, consolidated_off=False)
        b.hippocampus.FREEZE_USE = True
        rows = []
        for pos, q in enumerate(qs):
            LW._fresh(b)
            LW._reseed_q(SEED, q["qid"])
            snap = LW._snapshot(b)
            text = q["text"] + "?" if qmark and not q["text"].strip().endswith("?") else q["text"]
            try:
                reply, info = b.hear(text)
            finally:
                LW._restore(b, snap)
                LW._fresh(b)
            row = LL.score_q(q, reply, info.get("recalled"), ctx)
            row["pos"] = pos
            for k in ("fetch", "recall_choice", "inner_recollection"):
                if k in info:
                    row[k] = info[k]
            rows.append(row)
        rec["rows"] = rows
        rec["summary"] = summarize(rows)
        rec["seconds"] = round(time.time() - t0, 1)
    finally:
        b.release()
        del b
        LW.free_gpu()
        shutil.rmtree(cp, ignore_errors=True)
    print(name, json.dumps(rec["summary"]), rec.get("heldout"), rec.get("adapter_norm"), flush=True)
    return rec



def write_variant(abl, p, name, keep, g, work):
    d = os.path.join(work, f"trunk_{name}")
    os.system(f"rm -rf {d}")
    os.system(f"cp -r {TRUNK} {d}")
    abl.install(keep, g)
    sd = torch.load(os.path.join(d, "cortex_adapters.pt"), map_location="cpu")
    for k, v in p.state_dict().items():
        if k in sd["adapters"]:
            sd["adapters"][k] = v.detach().cpu().clone()
    torch.save(sd, os.path.join(d, "cortex_adapters.pt"))
    return d


def main():
    global TRUNK, LIFE, OUT, WORK
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--trunk", default=TRUNK)
    ap.add_argument("--life", default=LIFE)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--work", default=WORK)
    a = ap.parse_args()
    TRUNK, LIFE, OUT, WORK = a.trunk, a.life, a.out, a.work
    t_all = time.time()
    out = {"smoke": a.smoke, "host": socket.gethostname(), "t_start": time.strftime("%Y-%m-%d %H:%M:%S"),
           "commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
           "device": None, "adapters_sha256": sha(os.path.join(TRUNK, "cortex_adapters.pt")) if not a.smoke else None,
           "heldout_sha256": life_heldout.verify(), "life_sha256": None,
           "defs": {"N_SPANS": N_SPANS, "NORM_BAR": NORM_BAR, "RETAIN_BAR": RETAIN_BAR, "MARGIN": MARGIN, "GRID": GRID}}
    dev = "cpu" if a.smoke else a.device
    cortex = Cortex(model_path=resolve_model("0.1b" if a.smoke else (a.model or "1.5b")), device=dev, cuda_precision="fp16")
    out["device"] = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    p = PlasticCortex(cortex, rank=8)
    if a.smoke:
        g = torch.Generator().manual_seed(0)
        for s in p.A_k:
            sc = 0.05 if s in ("0", "1") else 0.0     # smoke: only layers 0 and 1 carry adapters
            p.B_k[s].data = (torch.randn(p.B_k[s].shape, generator=g) * sc).to(p.B_k[s].device)
            p.B_v[s].data = (torch.randn(p.B_v[s].shape, generator=g) * sc).to(p.B_v[s].device)
    else:
        sd = torch.load(os.path.join(TRUNK, "cortex_adapters.pt"), map_location="cpu")
        assert sd["rank"] == 8
        p.load_state_dict({k: v.to(p.z["emb.weight"].device) for k, v in sd["adapters"].items()})
    orig_norm = float(p.adapter_norm())
    L = LL.load_life(LIFE)
    out["life_sha256"] = L["_sha256"]
    eps = json.load(open(os.path.join(TRUNK, "episodes.json")))
    _, base = cortex.read(BIRTH, None)
    base = [x.float() for x in base]
    n_sp = 6 if a.smoke else N_SPANS
    spans, span_meta, n_cand = build_spans(cortex, eps, L["ledger"]["facts"], n_sp, SPAN_SEED)
    held = list(life_heldout.HELDOUT)[:3 if a.smoke else 24]
    out["spans"] = {"n_used": len(spans), "n_candidates_ge": n_cand, "meta": span_meta[:60]}
    abl = Abl(p)
    if a.smoke:
        abl.comps = [c for c in abl.comps if c[0] in ("0", "1")]
        abl.keys = [k for k in abl.keys if k[0] in ("0", "1")]
    M = Meter(p, cortex, base, spans, held)
    total_norm = orig_norm
    out["fp_off"], out["orig_norm"] = M.fp_off, orig_norm
    # ---- stage 0: parity and the two ends
    orig = M.read()                       # the adapters exactly as loaded (no SVD re-parametrisation)
    abl.install(None)
    full = M.read()
    out["orig"] = orig
    out["full"] = full
    out["parity_norm"] = [orig_norm, full["norm"]]
    abl.install(set())
    none = M.read()
    out["none"] = none
    abl.install(None)
    P0 = full["credit"] > 0 and full["improved"] >= 0.6 * len(spans) and abs(full["norm"] - orig_norm) < 1e-3 * orig_norm and none["kl"] < 1e-3 \
        and abs(orig["credit"] - full["credit"]) < 0.05 and abs(orig["kl"] - full["kl"]) < 1e-3 * max(1.0, orig["kl"])
    out["P0"] = {"credit_full": full["credit"], "improved": f'{full["improved"]}/{len(spans)}', "kl_none": none["kl"], "parity_credit": [orig["credit"], full["credit"]], "parity_kl": [orig["kl"], full["kl"]], "pass": bool(P0)}
    print("stage0", json.dumps(out["P0"]), "full", json.dumps(full), flush=True)
    json.dump(out, open(OUT if not a.smoke else OUT + ".smoke", "w"), indent=1)
    # ---- stage 1: single-component ablations
    order = list(abl.comps)
    random.Random(7).shuffle(order)
    m, dkl, dfp, tt = {}, {}, {}, time.time()
    for n, c in enumerate(order):
        keep = set(abl.comps) - {c}
        abl.install(keep)
        r = M.read()
        m[c], dkl[c], dfp[c] = full["credit"] - r["credit"], full["kl"] - r["kl"], full["fp"] - r["fp"]
        if n % 24 == 0:
            print(f"abl {n}/{len(order)} {time.time()-tt:.0f}s", flush=True)
            json.dump({**out, "single_partial": [[c[0], c[1], c[2], m[c], dkl[c], dfp[c]] for c in m]},
                      open(OUT if not a.smoke else OUT + ".smoke", "w"), indent=1)
        if time.time() - tt > T_BUDGET_S:
            out["partial"] = {"done": n + 1, "of": len(order)}
            break
    abl.install(None)
    done = [c for c in order if c in m]
    out["single"] = [{"layer": c[0], "proj": c[1], "j": c[2], "s": float(abl.S[(c[0], c[1])][c[2]]), "mem_credit": m[c],
                      "d_kl": dkl[c], "d_fp": dfp[c]} for c in done]
    out["ablation_seconds"] = round(time.time() - tt, 1)
    json.dump(out, open(OUT if not a.smoke else OUT + ".smoke", "w"), indent=1)
    abl.comps = done
    # ---- stage 2: rankings and joint subsets
    orders, delta = ranking_orders(abl, m, dkl)
    out["delta"] = delta
    joint = {}
    kpts = {}
    for name, od in orders.items():
        k40 = k_for_norm(abl, od, NORM_BAR, total_norm)
        kpts[name] = k40
        res = []
        for k in sorted(({x for x in GRID if x <= len(od)} if not name.startswith("random") else set()) | {k40}):
            keep = set(od[:k])
            abl.install(keep)
            r = M.read()
            r.update(k=k, norm_ratio=r["norm"] / total_norm, retained=r["credit"] / full["credit"])
            res.append(r)
        joint[name] = res
        print("joint", name, "k40", k40, flush=True)
    r40 = next(r for r in joint["ratio"] if r["k"] == kpts["ratio"])
    g = r40["norm_ratio"]
    abl.install(None, g)
    uni = M.read()
    uni.update(g=g, norm_ratio=uni["norm"] / total_norm, retained=uni["credit"] / full["credit"])
    abl.install(None)
    at40 = {n: next(r for r in joint[n] if r["k"] == kpts[n]) for n in joint}
    rnd = [at40[n]["retained"] for n in at40 if n.startswith("random")]
    P1 = r40["retained"] >= RETAIN_BAR and r40["norm_ratio"] <= NORM_BAR
    P2 = (r40["retained"] >= uni["retained"] + MARGIN and r40["retained"] >= sum(rnd) / len(rnd) + MARGIN and r40["kl"] <= uni["kl"])
    out["joint"], out["k_at_norm40"], out["uniform_matched"] = joint, kpts, uni
    out["verdict"] = {"P0": bool(P0), "P1": bool(P1), "P2": bool(P2), "separable": bool(P0 and P1 and P2),
                      "ratio_at40": r40, "random_mean_retained": sum(rnd) / len(rnd)}
    print("verdict", json.dumps(out["verdict"]), flush=True)
    json.dump(out, open(OUT if not a.smoke else OUT + ".smoke", "w"), indent=1)
    # ---- stage 3: behaviour (descriptive), hippocampus-off, the day-40 question set
    if not a.smoke:
        from brain import clock
        from brain.eval import life
        pc = sys.modules[__name__]
        qs = LL.questions(L, pc.CP, pc.SEED, 0)
        ctx = LL.probe_ctx(L, qs, pc.CP)
        sim = life.SimClock()
        clock.set(sim.now)
        work = WORK
        os.makedirs(work, exist_ok=True)
        variants = [("full", None, 1.0), ("ratio40", set(orders["ratio"][:kpts["ratio"]]), 1.0),
                    ("sv40", set(orders["sv"][:kpts["sv"]]), 1.0), ("memory40", set(orders["memory"][:kpts["memory"]]), 1.0),
                    ("uniform40", None, g)]
        trunks = {n: write_variant(abl, p, n, kp, gg, work) for n, kp, gg in variants}
        abl.install(None)
        del M, p, abl
        torch.cuda.empty_cache()
        out["behaviour"] = []
        for n, _, _ in variants:
            out["behaviour"].append(pc.run_variant(n, trunks[n], cortex, qs, ctx, sim, {"sleep_seed": pc.SEED}, True))
            os.system(f"rm -rf {trunks[n]}")
            json.dump(out, open(OUT, "w"), indent=1, default=str)
        clock.set(None)
    out["total_seconds"] = round(time.time() - t_all, 1)
    json.dump(out, open(OUT if not a.smoke else OUT + ".smoke", "w"), indent=1, default=str)
    print("wrote", OUT, out["total_seconds"], "s")


if __name__ == "__main__":
    main()
