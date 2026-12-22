# Capability: Language
# Record: brain/research/2026-12-22-faithful-language-sameday-experiment.md (design + Amendment A);
#   brain/research/2026-12-22-faithful-brain-decision-brief.md; before_you_build 12-22 "e-prop Kolen-Pollack local
#   learning language model vs BPTT trigram" (ROADMAP gap#4 KP result; the 07-14 e-prop controls)
# Expected-fail: plausible. Every local learner in the record lost to the trigram (07-14 e-prop 3.180 vs 2.804),
#   and the brain learning language after birth is listed as expected failure in PREREQUISITES.md (Language).
"""Same-day test: does a learner local in time and space (e-prop + Kolen-Pollack feedback) learn next-word prediction
on TinyStories at a useful fraction of what BPTT gets from the SAME 1-layer leaky-tanh cortex on the SAME tokens?

Arms (design §4 + Amendment A): bptt, eprop_kp, eprop_rf, eprop_sym, eprop_kp_flip, eprop_rand, fixed.
The e-prop update is the per-step forward trace summed over the window, computed in the exact reorganised form of
Amendment A6 (carried dense traces + an in-window R scan; one-hot input traces are a scatter-add).

    python -m brain.experiments.faithful_lm_sameday --unit-test
    python -m brain.experiments.faithful_lm_sameday --trigram-only --corpus C --out _scratch_fl/trigram.json
    python -m brain.experiments.faithful_lm_sameday --device cuda --corpus C --seeds 42 --arms ... --out O.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

ARMS = ("bptt", "eprop_kp", "eprop_rf", "eprop_sym", "eprop_kp_flip", "eprop_rand", "fixed")
KP_FAMILY = ("eprop_kp", "eprop_kp_flip", "eprop_rand")      # arms that own a learned B_kp
INHERIT = {"eprop_kp_flip": "eprop_kp", "eprop_rand": "eprop_kp"}   # hp picks taken from eprop_kp (design §5, A1)
CURVE_FRACS = (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0)            # 0.23M .. 3.7M at the full budget
SKIP = 16                                                    # first 16 targets of every eval stream are not scored
PROMPTS = ("once upon a time", "the little girl", "he was very")


def load_ids(corpus, V, train_end):
    from research.runners._emerge_wkv_lm_derisk import _LC_WORD_RE      # l.161, the record's tokenizer
    from research.runners._emerge_reservoir_lm_derisk import Vocab       # l.113
    toks = _LC_WORD_RE.findall(open(corpus, encoding="utf-8", errors="ignore").read().lower())
    voc = Vocab.build([toks[:train_end]], V)                              # train-split vocab (A8)
    ids = np.fromiter((voc.id(w) for w in toks), dtype=np.int64, count=len(toks))
    return ids, voc


def streams(seq, B):
    L = len(seq) // B
    return np.asarray(seq[:L * B]).reshape(B, L)


def trigram_nll(train, dev, test, V, B=64):
    """Amendment A5: the 64 train shards are the 'sentences'; lambdas on dev; the same 64 eval streams, targets t>=16."""
    from research.runners._emerge_wkv_lm_derisk import fit_interp_trigram    # l.356, the fair deleted-interp trigram
    prob, lam = fit_interp_trigram([s.tolist() for s in streams(train, B)], V, [list(map(int, dev))])

    def nll(seq):
        tot, n = 0.0, 0
        for s in streams(seq, B).tolist():
            for t in range(SKIP, len(s)):
                tot -= math.log(max(prob(s[t - 2], s[t - 1], s[t]), 1e-12)); n += 1
        return tot / n, n
    (te, nte), (t50, _), (dv, _) = nll(test), nll(test[:50000]), nll(dev)
    return {"lambdas": list(lam), "test": te, "test50k": t50, "dev": dv, "n_scored_test": nte}


class Net:
    """u = W_rec h + E[:,x] + b ; h <- (1-a) h + a tanh(u) ; p = softmax(W_out h + c). Same init for every arm of a seed."""

    def __init__(self, n, V, seed, logp_uni, device, dtype=torch.float32):
        g = torch.Generator().manual_seed(seed)
        W = torch.randn(n, n, generator=g, dtype=torch.float64) / math.sqrt(n)
        W /= torch.linalg.eigvals(W).abs().max()                               # spectral radius 1.0
        a = torch.exp(torch.empty(n, dtype=torch.float64).uniform_(math.log(0.03), math.log(0.6), generator=g))
        Ein = torch.randn(V, n, generator=g, dtype=torch.float64)              # Ein[v] = E[:, v], E ~ N(0,1)
        B0 = torch.randn(n, V, generator=g, dtype=torch.float64) / math.sqrt(n)   # feedback init (A8)
        mk = lambda t: t.to(device=device, dtype=dtype).clone().requires_grad_(True)
        self.Wrec, self.Ein, self.b = mk(W), mk(Ein), mk(torch.zeros(n, dtype=torch.float64))
        self.Wout, self.c = mk(torch.zeros(V, n, dtype=torch.float64)), mk(torch.as_tensor(logp_uni, dtype=torch.float64))
        self.Bkp = mk(B0)                                                       # used only by the KP family
        self.B0 = B0.to(device=device, dtype=dtype)
        self.a = a.to(device=device, dtype=dtype); self.d = 1 - self.a
        self.n, self.V = n, V

    def main(self):
        return [self.Wrec, self.Ein, self.b, self.Wout, self.c]

    def step(self, h, x):
        u = h @ self.Wrec.T + self.Ein[x] + self.b
        th = torch.tanh(u)
        return self.d * h + self.a * th, th

    def logits(self, H):
        return H @ self.Wout.T + self.c


def new_traces(net, B):
    z = lambda *s: torch.zeros(*s, device=net.a.device, dtype=net.a.dtype)
    return {"h": z(B, net.n), "R": z(B, net.n, net.n), "I": z(B, net.V, net.n), "b": z(B, net.n)}


@torch.no_grad()
def eprop_window(net, arm, x, tr, gen=None):
    """One window (x: B x T+1 ids). Sets .grad on every plastic tensor from local quantities only (A6). Returns
    (mean CE, L) where L is the learning signal actually used. No autograd graph is built."""
    Bsz, T = x.shape[0], x.shape[1] - 1
    d = net.d
    h, Hp, Ps, Hs = tr["h"], [], [], []
    for t in range(T):
        Hp.append(h)
        h, th = net.step(h, x[:, t])
        Ps.append(net.a * (1 - th * th)); Hs.append(h)
    tr["h"] = h
    Hp, Ps, Hs = torch.stack(Hp, 1), torch.stack(Ps, 1), torch.stack(Hs, 1)     # B x T x n
    lg = net.logits(Hs)
    tgt = x[:, 1:]
    ce = F.cross_entropy(lg.reshape(-1, net.V), tgt.reshape(-1))
    delta = torch.softmax(lg, -1)
    delta.scatter_add_(-1, tgt.unsqueeze(-1), -torch.ones_like(delta[..., :1]))
    delta /= Bsz * T                                                             # grad of the window-mean CE (A8)
    net.Wout.grad = delta.reshape(-1, net.V).T @ Hs.reshape(-1, net.n)           # local delta rule (= its gradient)
    net.c.grad = delta.sum((0, 1))
    if arm in KP_FAMILY:
        net.Bkp.grad = net.Wout.grad.T.clone()                                  # KP: same pre/post update as W_out^T
    if arm == "fixed":
        return ce, None
    Bfb = {"eprop_sym": net.Wout.T, "eprop_rf": net.B0, "eprop_kp": net.Bkp,
           "eprop_kp_flip": -net.Bkp, "eprop_rand": net.Bkp}[arm]
    L = delta @ Bfb.T                                                            # B x T x n
    if arm == "eprop_rand":                                                      # norm-matched, credit-free (A1)
        z = torch.randn(L.shape, generator=gen, dtype=L.dtype).to(L.device)
        L = z * (L.norm(dim=-1, keepdim=True) / z.norm(dim=-1, keepdim=True).clamp_min(1e-30))
    R, acc = torch.empty_like(L), torch.zeros_like(L[:, 0])
    for s in range(T - 1, -1, -1):
        acc = L[:, s] + d * acc; R[:, s] = acc
    PR, w0 = Ps * R, d * R[:, 0]                                                 # w0 weights the carried trace
    net.Wrec.grad = torch.einsum("bj,bji->ji", w0, tr["R"]) + PR.reshape(-1, net.n).T @ Hp.reshape(-1, net.n)
    gE = torch.einsum("bj,bvj->vj", w0, tr["I"])
    net.Ein.grad = gE.index_add_(0, x[:, :T].reshape(-1), PR.reshape(-1, net.n))
    net.b.grad = (w0 * tr["b"]).sum(0) + PR.sum((0, 1))
    W = Ps * (d ** torch.arange(T - 1, -1, -1, device=d.device, dtype=d.dtype).unsqueeze(-1))   # d^(T-1-s) psi_s
    dT = d ** T
    tr["R"] = dT[None, :, None] * tr["R"] + torch.einsum("btj,bti->bji", W, Hp)
    tr["I"] *= dT
    bidx = torch.arange(Bsz, device=x.device).repeat_interleave(T)
    tr["I"].index_put_((bidx, x[:, :T].reshape(-1)), W.reshape(-1, net.n), accumulate=True)
    tr["b"] = dT * tr["b"] + W.sum(1)
    return ce, L


def bptt_window(net, x, tr):
    h = tr["h"].detach()
    Hs = []
    for t in range(x.shape[1] - 1):
        h, _ = net.step(h, x[:, t]); Hs.append(h)
    tr["h"] = h.detach()
    lg = net.logits(torch.stack(Hs, 1))
    ce = F.cross_entropy(lg.reshape(-1, net.V), x[:, 1:].reshape(-1))
    for p in net.main():
        p.grad = None
    ce.backward()
    return ce.detach()


@torch.no_grad()
def evaluate(net, seq, B=64, chunk=64):
    S = torch.as_tensor(streams(seq, B), device=net.a.device)
    h = torch.zeros(B, net.n, device=net.a.device, dtype=net.a.dtype)
    tot, cnt = 0.0, 0
    for t0 in range(0, S.shape[1] - 1, chunk):
        Hs = []
        for t in range(t0, min(t0 + chunk, S.shape[1] - 1)):
            h, _ = net.step(h, S[:, t]); Hs.append(h)
        lp = torch.log_softmax(net.logits(torch.stack(Hs, 1)), -1)
        tg = S[:, t0 + 1:t0 + 1 + len(Hs)]
        nl = -lp.gather(-1, tg.unsqueeze(-1)).squeeze(-1)
        keep = torch.arange(t0 + 1, t0 + 1 + len(Hs), device=S.device) >= SKIP
        tot += nl[:, keep].double().sum().item(); cnt += int(keep.sum()) * B
    return tot / cnt


@torch.no_grad()
def greedy(net, voc, prompt, k=40):
    h = torch.zeros(1, net.n, device=net.a.device, dtype=net.a.dtype)
    out = [voc.id(w) for w in prompt.split()]
    for i in range(len(out) + k - 1):
        h, _ = net.step(h, torch.tensor([out[i]], device=h.device))
        if i >= len(out) - 1:
            out.append(int(net.logits(h).argmax()))
    return " ".join(voc.word(i) for i in out)


def cos(a, b):
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-30))


def run_arm(arm, seed, train, evals, logp_uni, args, device, voc=None):
    torch.manual_seed(seed)
    net = Net(args.n, args.vocab, seed, logp_uni, device)
    init = {"Wrec": net.Wrec.detach().clone(), "Ein": net.Ein.detach().clone()}
    opt = torch.optim.AdamW(net.main(), lr=args.lr, weight_decay=args.wd)
    optB = torch.optim.AdamW([net.Bkp], lr=args.lr, weight_decay=args.wd) if arm in KP_FAMILY else None
    gen = torch.Generator().manual_seed(10_000 + seed)
    S = torch.as_tensor(streams(train, args.streams), device=device)
    T, nwin = args.window, (S.shape[1] - 1) // args.window
    marks = {max(1, round(f * nwin)): f for f in CURVE_FRACS}
    tr, curve, nan, t0 = new_traces(net, args.streams), [], False, time.time()
    for w in range(nwin):
        x = S[:, w * T: w * T + T + 1]
        ce = bptt_window(net, x, tr) if arm == "bptt" else eprop_window(net, arm, x, tr, gen)[0]
        if not torch.isfinite(ce):
            nan = True; break
        gn = torch.sqrt(sum((p.grad.double() ** 2).sum() for p in net.main() if p.grad is not None))
        coef = min(1.0, 1.0 / (float(gn) + 1e-6))
        for p in net.main() + ([net.Bkp] if optB else []):
            if p.grad is not None:
                p.grad.mul_(coef)
        opt.step(); optB and optB.step()
        if (w + 1) in marks and evals:
            curve.append({"frac": marks[w + 1], "tokens": (w + 1) * T * args.streams,
                          **{k: evaluate(net, v, args.streams) for k, v in evals.items()}})
    secs = time.time() - t0
    rec = {"arm": arm, "seed": seed, "n": args.n, "lr": args.lr, "wd": args.wd, "nan": nan, "curve": curve,
           "train_tokens_applied": nwin * T * args.streams, "secs": secs, "ms_per_step": 1e3 * secs / max(1, nwin * T),
           "dWrec": float((net.Wrec.detach() - init["Wrec"]).norm()), "dEin": float((net.Ein.detach() - init["Ein"]).norm())}
    if arm in KP_FAMILY:
        rec["cos_Bkp_WoutT"] = cos(net.Bkp.detach(), net.Wout.detach().T)
    if curve and "test" in curve[-1]:
        fin = [c["test"] for c in curve if math.isfinite(c["test"])]
        rec["test"] = None if nan else curve[-1]["test"]
        rec["diverged"] = nan or not fin or curve[-1]["test"] > min(fin) + 0.05
    if voc is not None and not nan:
        rec["samples"] = [greedy(net, voc, p) for p in PROMPTS]
    return rec


def unit_test():
    torch.manual_seed(0)
    n, V, B, T = 8, 12, 3, 6
    net = Net(n, V, 1, np.zeros(V), "cpu", torch.float64)
    with torch.no_grad():
        net.Wout.normal_(0, 0.5)                                                 # non-zero W_out (A3)
    x = torch.randint(0, V, (B, 2 * T + 1))
    res = {}
    for wrec0 in (False, True):
        if wrec0:
            with torch.no_grad():
                net.Wrec.zero_()
        tr = new_traces(net, B)
        g = {k: 0 for k in ("Wrec", "Ein", "b")}
        for k in range(2):                                                       # two windows, carried trace
            eprop_window(net, "eprop_sym", x[:, k * T:(k + 1) * T + 1], tr)
            for nm in g:
                g[nm] = g[nm] + getattr(net, nm).grad * (B * T)
        for p in net.main():
            p.grad = None
        h, Hs = torch.zeros(B, n, dtype=torch.float64), []
        for t in range(2 * T):
            h, _ = net.step(h, x[:, t]); Hs.append(h)
        F.cross_entropy(net.logits(torch.stack(Hs, 1)).reshape(-1, V), x[:, 1:].reshape(-1), reduction="sum").backward()
        res["Wrec=0" if wrec0 else "Wrec!=0"] = {nm: cos(g[nm], getattr(net, nm).grad) for nm in g}
    print(json.dumps(res, indent=1))
    ok = all(v > 0.999 for v in res["Wrec=0"].values())
    print("K0 unit test (W_rec=0, E/W_rec/b vs autograd BPTT, cos>0.999):", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit-test", action="store_true"); ap.add_argument("--trigram-only", action="store_true")
    ap.add_argument("--corpus"); ap.add_argument("--vocab", type=int, default=2000)
    ap.add_argument("--split", type=int, nargs=2, default=[3_700_000, 3_740_000])
    ap.add_argument("--n", type=int, default=1024); ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--train-tokens", type=int, default=3_700_000)
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    ap.add_argument("--streams", type=int, default=64); ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3); ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--sweep-lr", type=float, nargs="*"); ap.add_argument("--sweep-wd", type=float, nargs="*")
    ap.add_argument("--hp-from"); ap.add_argument("--trigram"); ap.add_argument("--device", default="cpu")
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.unit_test:
        raise SystemExit(0 if unit_test() else 1)
    ids, voc = load_ids(args.corpus, args.vocab, args.split[0])
    train_all, dev, test = ids[:args.split[0]], ids[args.split[0]:args.split[1]], ids[args.split[1]:]
    data_sha = hashlib.sha256(ids.tobytes()).hexdigest()[:16]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.trigram_only:
        tri = {"data_sha": data_sha, "vocab": args.vocab, "split": args.split, **trigram_nll(train_all, dev, test, args.vocab)}
        json.dump(tri, open(args.out, "w"), indent=1); print(json.dumps(tri)); return
    tri = json.load(open(args.trigram)) if args.trigram else None
    assert tri is None or tri["data_sha"] == data_sha, "trigram cache was built on different data"
    train = train_all[:args.train_tokens]
    cnt = np.bincount(train, minlength=args.vocab) + 1.0
    logp_uni = np.log(cnt / cnt.sum())
    device = torch.device(args.device)
    sweep = bool(args.sweep_lr)
    picks = json.load(open(args.hp_from))["picks"] if args.hp_from else None
    out = {"meta": {**vars(args), "data_sha": data_sha, "n_tokens": len(ids)}, "trigram": tri, "runs": [], "picks": {}}
    for seed in args.seeds:
        for arm in args.arms:
            grid = [(lr, wd) for lr in args.sweep_lr for wd in args.sweep_wd] if sweep and arm not in INHERIT else \
                [(args.lr, args.wd)]
            if picks is not None:
                p = picks[INHERIT.get(arm, arm)]; grid = [(p["lr"], p["wd"])]
            for lr, wd in grid:
                args.lr, args.wd = lr, wd
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                evals = {"dev": dev} if sweep else {"test": test, "test50k": test[:50000]}
                rec = run_arm(arm, seed, train, evals, logp_uni, args, device, None if sweep else voc)
                if device.type == "cuda":
                    rec["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
                rec["proj_secs_full"] = rec["secs"] * 3_700_000 / max(1, rec["train_tokens_applied"])
                out["runs"].append(rec)
                print(json.dumps({k: v for k, v in rec.items() if k != "samples"}), flush=True)
                json.dump(out, open(args.out, "w"), indent=1)
    if sweep:
        for arm in args.arms:
            rs = [r for r in out["runs"] if r["arm"] == arm and not r["nan"] and r["curve"]]
            if rs:
                best = min(rs, key=lambda r: r["curve"][-1]["dev"])
                out["picks"][arm] = {"lr": best["lr"], "wd": best["wd"], "dev": best["curve"][-1]["dev"]}
        json.dump(out, open(args.out, "w"), indent=1); print("picks", json.dumps(out["picks"]))


if __name__ == "__main__":
    main()
