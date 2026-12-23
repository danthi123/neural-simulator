"""Transformer baseline plugin (the competitor that matters): causal pre-LN GPT, tied input/output embeddings,
learned absolute positions, trained STREAMING single pass on the yardstick's windows.

Context: each window's 64 inputs attend to the PREVIOUS window's 64 inputs as prefix context (128 tokens), loss only
on the current 64 targets. The prefix is recomputed each window (gradient flows through it; no stop-grad cache),
so the model is trained on exactly the context it is evaluated with. eval_mat scores held-out text the same way:
64-token chunks, each with the previous 64 tokens as prefix. Score-then-learn: step() returns the window loss from
the forward pass BEFORE the optimiser update on that window.

Optimiser: AdamW (betas 0.9/0.95, decoupled wd on matrices + embeddings only), linear warmup then constant lr (the
stream has no known horizon, as for the nets), grad-norm clip. bf16 autocast on CUDA, fp32 on CPU.

    --arm plugin --plugin _scratch_gs/plugins/tfm.py --plugin-kw '{"size": "small", "lr": 0.001}'

kw: size small (~33M learned params, about eprop n1024's 2*V*n = 32.8M) | medium (~90M) | tiny (tests);
    or explicit d, L, H. lr (default 1e-3), wd (0.1), warmup (windows, default 100 = 0.41M tokens), clip (1.0),
    sched const | invsqrt (lr * sqrt(warmup / step) after warmup).
    cool_end (stream tokens, default absent = OFF, byte-identical) + cool_frac (0.2): linear cooldown of the lr to 0
    over the last cool_frac * cool_end tokens (_scratch_gs/cooldown.py; window index = self.steps).
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

SIZES = {"tiny": {"d": 32, "L": 2, "H": 2}, "small": {"d": 512, "L": 8, "H": 8}, "medium": {"d": 768, "L": 11, "H": 12}}
DEFAULTS = {"size": "small", "lr": 1e-3, "wd": 0.1, "warmup": 100, "clip": 1.0, "sched": "const", "prefix": 64}


class Block(nn.Module):
    def __init__(self, d, H):
        super().__init__()
        self.H = H
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        B, L, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.H, d // self.H).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, L, d))
        return x + self.out(F.gelu(self.fc(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, V, d, L, H, ctx):
        super().__init__()
        self.emb, self.pos = nn.Embedding(V, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, H) for _ in range(L))
        self.lnf = nn.LayerNorm(d)
        self.c = nn.Parameter(torch.zeros(V))                 # output bias; zero = uniform start (no peeking)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
        for b in self.blocks:                                 # GPT-2 residual-branch scaling
            nn.init.normal_(b.proj.weight, 0.0, 0.02 / math.sqrt(2 * L))
            nn.init.normal_(b.out.weight, 0.0, 0.02 / math.sqrt(2 * L))

    def forward(self, ids, keep_from=0):
        """ids B x L -> logits B x (L - keep_from) x V (the head runs only on the positions that are scored)."""
        x = self.emb(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))
        for b in self.blocks:
            x = b(x)
        return self.lnf(x[:, keep_from:]) @ self.emb.weight.T + self.c


class _Net:
    sparse = True

    def __init__(self, owner):
        self.owner = owner


class TfmLearner:
    def __init__(self, V, kw, seed, device):
        self.kw = {**DEFAULTS, **kw}
        arch = {**SIZES[self.kw["size"]], **{k: self.kw[k] for k in ("d", "L", "H") if k in self.kw}}
        self.arch, self.P, self.dev, self.V = arch, int(self.kw["prefix"]), torch.device(device), V
        torch.manual_seed(seed)
        self.model = GPT(V, arch["d"], arch["L"], arch["H"], ctx=2 * self.P).to(self.dev)
        dec = [p for n, p in self.model.named_parameters() if p.dim() >= 2]
        nod = [p for n, p in self.model.named_parameters() if p.dim() < 2]
        self.opt = torch.optim.AdamW([{"params": dec, "weight_decay": self.kw["wd"]}, {"params": nod, "weight_decay": 0.0}],
                                     lr=self.kw["lr"], betas=(0.9, 0.95), fused=self.dev.type == "cuda")
        self.amp = self.dev.type == "cuda"
        self.prev, self.steps = None, 0
        self.net = _Net(self)
        self.name = "tfm_%s" % (self.kw["size"] if not any(k in kw for k in ("d", "L", "H"))
                                else "d%dL%dH%d" % (arch["d"], arch["L"], arch["H"]))
        self.n_params = sum(p.numel() for p in self.model.parameters())
        self.cool = None
        if self.kw.get("cool_end") is not None:                 # default OFF: no import, no attribute use below
            import importlib.util, os
            spec = importlib.util.spec_from_file_location(
                "gs_cooldown", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cooldown.py"))
            cd = importlib.util.module_from_spec(spec); spec.loader.exec_module(cd)
            self.cool, self._cool_scale = cd.from_kw(self.kw), cd.scale   # a function deep-copies atomically (fork)
            self.name += cd.tag(self.cool)

    def _lr(self):
        s, w = self.steps + 1, max(1, int(self.kw["warmup"]))
        if s <= w:
            lr = self.kw["lr"] * s / w
        else:
            lr = self.kw["lr"] * (math.sqrt(w / s) if self.kw["sched"] == "invsqrt" else 1.0)
        return lr if self.cool is None else lr * self._cool_scale(self.cool, self.steps)

    def _logits(self, ids, keep_from):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            return self.model(ids, keep_from)

    def step(self, x):
        inp, tgt = x[:, :-1], x[:, 1:]
        ctx = inp if self.prev is None or self.prev.shape[0] != inp.shape[0] else torch.cat([self.prev, inp], 1)
        lg = self._logits(ctx, ctx.shape[1] - inp.shape[1])
        loss = F.cross_entropy(lg.float().reshape(-1, self.V), tgt.reshape(-1))
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.kw["clip"])
        for g in self.opt.param_groups:
            g["lr"] = self._lr()
        self.opt.step()
        self.steps += 1
        self.prev = inp[:, -self.P:].detach().clone()
        return loss.detach()

    def fork(self):
        f = copy.deepcopy(self)                                # model + optimizer state + prefix, shared memo
        f.net = _Net(f)
        return f

    @torch.no_grad()
    def eval_mat(self, M, skip, chunk=64):
        """Mean NLL of M[:, t] for t >= skip, each 64-token chunk scored with the previous 64 tokens as prefix
        (exactly the training context). `chunk` is fixed to the prefix length P (the context the model knows)."""
        S = torch.as_tensor(M, device=self.dev)
        B, L = S.shape
        tot, cnt, C = 0.0, 0, self.P
        for t0 in range(0, L - 1, C):
            t1, p0 = min(t0 + C, L - 1), max(0, t0 - self.P)
            lg = self._logits(S[:, p0:t1], t0 - p0)
            nl = F.cross_entropy(lg.float().reshape(-1, self.V), S[:, t0 + 1:t1 + 1].reshape(-1), reduction="none").view(B, -1)
            keep = torch.arange(t0 + 1, t1 + 1, device=S.device) >= skip
            tot += nl[:, keep].double().sum().item(); cnt += int(keep.sum()) * B
        return tot / cnt

    @torch.no_grad()
    def probe(self, P, cols, fx):
        X = torch.as_tensor(P, device=self.dev)
        lg = self._logits(X[:, :max(cols)], 0).float()
        nl = {c: F.cross_entropy(lg[:, c - 1], X[:, c], reduction="none").double().cpu().numpy() for c in cols}
        return {s: {nm: float(nl[c][fx[s]].mean()) for nm, c in zip(("city", "job"), cols)} for s in ("A", "B", "C")}

    def stats(self):
        out = {"steps": self.steps, "lr_now": self._lr()}
        if self.cool is not None:
            out["cool_scale"] = self._cool_scale(self.cool, max(0, self.steps - 1))   # applied to the LAST update
        return out

    def info(self):
        return {**self.kw, **self.arch, "n_params": self.n_params, "context": 2 * self.P}


def build(V, args, device):
    return TfmLearner(V, args.kw, args.seed, device)
