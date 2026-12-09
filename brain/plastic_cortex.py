"""Plastic cortex: the same RWKV-7 cortex with gradients on, plus slow low-rank synapses that sleep can change.

The rwkv package runs inference only (every forward is under no_grad), so consolidation needs its own forward. This
module reuses the package's loaded weights (Cortex.model.z) and re-implements its v7 sequence math without in-place
writes, so autograd can flow. The pretrained weights stay frozen; learning goes into per-layer low-rank adapters on the
channel-mix (feed-forward) key and value weights: the cortex's slow store. With the adapters at zero the output equals
the package's (tests/test_plastic_cortex.py).

Scaffold note (SCAFFOLDS.md): the adapter update is gradient descent, the declared pretraining-style trade, applied
during sleep only; what is replayed and how often is the hippocampus's job (brain/sleep.py, next).
"""
from __future__ import annotations

import hashlib

import torch
import torch.nn.functional as F

FACTORS = ("A_k", "B_k", "A_v", "B_v")


class FrozenBlock(torch.nn.Module):
    """Night-allocated synapse block (Brain(synapse_blocks="night"), declared scaffold, brain/SCAFFOLDS.md): the
    trainable factors of one night frozen as structure (buffers A_k, B_k, A_v, B_v per layer, never trained again) and
    one expression gain per rank unit, path and layer (Parameters gk[l], gv[l], shape (rank,), in [0, 1]).
    States: fixed (gain held at its value, not trainable; a new block is fixed at 1), held (gain 0, not trainable,
    skipped in the forward pass: exactly the same as no block), released (gains trainable by the night's own loss).
    Buffer names are "<factor>_<layer>"; label is a free tag (e.g. "night1", "donor")."""

    def __init__(self, layers, shapes: dict, rank: int, device, dtype, label: str = ""):
        super().__init__()
        self.layers = [str(i) for i in layers]
        for s in self.layers:
            for f in FACTORS:
                self.register_buffer(f"{f}_{s}", torch.zeros(shapes[f], device=device, dtype=dtype))
        self.gk = torch.nn.ParameterDict({s: torch.nn.Parameter(torch.ones(rank, device=device, dtype=dtype),
                                                                requires_grad=False) for s in self.layers})
        self.gv = torch.nn.ParameterDict({s: torch.nn.Parameter(torch.ones(rank, device=device, dtype=dtype),
                                                                requires_grad=False) for s in self.layers})
        self.held = False
        self.label = label

    def factor(self, f: str, s: str) -> torch.Tensor:
        return getattr(self, f"{f}_{s}")

    def gains(self) -> list:
        return [self.gk[s] for s in self.layers] + [self.gv[s] for s in self.layers]

    @property
    def trainable(self) -> bool:
        return any(g.requires_grad for g in self.gains())

    def all_zero(self) -> bool:
        with torch.no_grad():
            return not bool(torch.cat([g.detach().reshape(-1) for g in self.gains()]).ne(0).any())

    def factor_sha(self) -> str:
        """sha256 over every factor buffer (layer order, then A_k, B_k, A_v, B_v), float32 bytes on the CPU."""
        h = hashlib.sha256()
        for s in self.layers:
            for f in FACTORS:
                h.update(self.factor(f, s).detach().float().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def state(self) -> dict:
        """The non-tensor state saved beside the state_dict."""
        return {"held": self.held, "trainable": self.trainable, "label": self.label}


class PlasticCortex(torch.nn.Module):
    # Receptance tap (default None = off, outputs byte-identical): a list; every forward then appends (layer, r) for
    # each layer, r the receptance query (T, H, N) the time-mix reads its matrix state with (state @ r[t]) for every
    # token read. Read-only instrument for brain/experiments/resonant_engram.py (RSE prereg 2026-12-03).
    r_tap = None
    _live = None   # the forward's live blocks, set for one forward call (None = compute in _cmix)

    def __init__(self, cortex, rank: int = 8, layers=None, dtype=torch.float32):
        super().__init__()
        self.cortex = cortex
        self.z = {k: v.to(dtype) for k, v in cortex.model.z.items()}  # frozen copy in a trainable dtype
        self.H, self.N = cortex.model.n_head, cortex.model.head_size
        self.C, self.L = cortex.model.n_embd, cortex.model.n_layer
        self.layers = list(range(self.L)) if layers is None else list(layers)
        dev = self.z["emb.weight"].device
        hidden = self.z["blocks.0.ffn.key.weight"].shape[1]
        self.A_k, self.B_k, self.A_v, self.B_v = (torch.nn.ParameterDict() for _ in range(4))
        for i in self.layers:
            # delta = A @ B; B starts at zero so a fresh cortex is exactly the pretrained one
            self.A_k[str(i)] = torch.nn.Parameter(torch.randn(self.C, rank, device=dev, dtype=dtype) / self.C ** 0.5)
            self.B_k[str(i)] = torch.nn.Parameter(torch.zeros(rank, hidden, device=dev, dtype=dtype))
            self.A_v[str(i)] = torch.nn.Parameter(torch.randn(hidden, rank, device=dev, dtype=dtype) / hidden ** 0.5)
            self.B_v[str(i)] = torch.nn.Parameter(torch.zeros(rank, self.C, device=dev, dtype=dtype))
        self.rank, self.hidden = rank, hidden
        # Night-allocated synapse blocks (FrozenBlock; Brain(synapse_blocks="night"), default OFF): empty = no state_dict
        # key, no parameter, and the forward is the two lines of _cmix verbatim.
        self.blocks = torch.nn.ModuleList()
        self.enabled = True  # lesion switch: False = the pretrained cortex alone
        # Source tag (switch, default OFF = None; brain/research/2026-11-26-source-tag-prereg-DRAFT.md): a vector added
        # to the residual after block tag_layer on the tokens the host's channel marks as heard from the user (a
        # "User:" turn, brain/source_tag.py). Part of the slow store: applied only while enabled.
        self.source_tag = None
        self.tag_layer = None
        # Optional mask function (pipe, ids) -> list[bool] naming the tagged positions; None = the "User:" turn mask
        # (brain/source_tag.py). The source-monitor port sets it to the own-production (efference) mask.
        self.tag_mask_fn = None

    def zero_state(self):
        dev, dt = self.z["emb.weight"].device, self.z["emb.weight"].dtype
        st = []
        for _ in range(self.L):
            st += [torch.zeros(self.C, device=dev, dtype=dt), torch.zeros(self.H, self.N, self.N, device=dev),
                   torch.zeros(self.C, device=dev, dtype=dt)]
        return st

    def _tmix(self, i, x, x_prev, v_first, state):
        z, H, N = self.z, self.H, self.N
        a_ = f"blocks.{i}.att."
        T = x.shape[0]
        xx = torch.cat((x_prev.unsqueeze(0), x[:-1, :])) - x
        xr, xw, xk = x + xx * z[a_ + "x_r"], x + xx * z[a_ + "x_w"], x + xx * z[a_ + "x_k"]
        xv, xa, xg = x + xx * z[a_ + "x_v"], x + xx * z[a_ + "x_a"], x + xx * z[a_ + "x_g"]
        r = xr @ z[a_ + "receptance.weight"]
        if self.r_tap is not None:
            self.r_tap.append((i, r.detach().view(T, H, N).clone()))
        w = torch.tanh(xw @ z[a_ + "w1"]) @ z[a_ + "w2"]
        k = xk @ z[a_ + "key.weight"]
        v = xv @ z[a_ + "value.weight"]
        a = torch.sigmoid(z[a_ + "a0"] + (xa @ z[a_ + "a1"]) @ z[a_ + "a2"])
        g = torch.sigmoid(xg @ z[a_ + "g1"]) @ z[a_ + "g2"]
        kk = F.normalize((k * z[a_ + "k_k"]).view(T, H, N), dim=-1, p=2.0).view(T, H * N)
        k = k * (1 + (a - 1) * z[a_ + "k_a"])
        if i == 0:
            v_first = v
        else:
            v = v + (v_first - v) * torch.sigmoid(z[a_ + "v0"] + (xv @ z[a_ + "v1"]) @ z[a_ + "v2"])
        w = torch.exp(-0.606531 * torch.sigmoid((z[a_ + "w0"] + w).float()))
        outs = []
        for t in range(T):
            vk = v[t].view(H, N, 1) @ k[t].view(H, 1, N)
            ab = (-kk[t]).view(H, N, 1) @ (kk[t] * a[t]).view(H, 1, N)
            state = state * w[t].view(H, 1, N) + state @ ab.float() + vk.float()
            outs.append((state.to(dtype=x.dtype) @ r[t].view(H, N, 1)).view(H * N))
        y = torch.stack(outs)
        y = F.group_norm(y, num_groups=H, weight=z[a_ + "ln_x.weight"], bias=z[a_ + "ln_x.bias"], eps=64e-5)
        y = y + ((r * k * z[a_ + "r_k"]).view(T, H, N).sum(dim=-1, keepdim=True) * v.view(T, H, N)).view(T, H * N)
        return (y * g) @ z[a_ + "output.weight"], x[-1, :], state, v_first

    def _cmix(self, i, x, x_prev):
        f = f"blocks.{i}.ffn."
        xx = torch.cat((x_prev.unsqueeze(0), x[:-1, :])) - x
        k_in = x + xx * self.z[f + "x_k"]
        K, V = self.z[f + "key.weight"], self.z[f + "value.weight"]
        s = str(i)
        if self.enabled and s in self.A_k:
            live = (self._live if self._live is not None else self._live_blocks()) if len(self.blocks) else ()
            if not live:
                h = torch.relu(k_in @ K + (k_in @ self.A_k[s]) @ self.B_k[s]) ** 2
                return h @ V + (h @ self.A_v[s]) @ self.B_v[s], x[-1, :]
            # synapse blocks: the same two terms, then one separate low-rank term per live block (gain per rank unit)
            pre = k_in @ K + (k_in @ self.A_k[s]) @ self.B_k[s]
            for b in live:
                pre = pre + ((k_in @ b.factor("A_k", s)) * b.gk[s]) @ b.factor("B_k", s)
            h = torch.relu(pre) ** 2
            out = h @ V + (h @ self.A_v[s]) @ self.B_v[s]
            for b in live:
                out = out + ((h @ b.factor("A_v", s)) * b.gv[s]) @ b.factor("B_v", s)
            return out, x[-1, :]
        return (torch.relu(k_in @ K) ** 2) @ V, x[-1, :]

    def _live_blocks(self) -> list:
        """The blocks the forward runs: not held, and (under no_grad) not all gains exactly 0. Skipping is exact."""
        grad = torch.is_grad_enabled()
        return [b for b in self.blocks if not b.held and (grad or not b.all_zero())]

    def forward(self, tokens, state=None):
        """Logits for every position (T, vocab) and the new state. Gradients flow into the adapters only."""
        if len(self.blocks):
            self._live = self._live_blocks() if self.enabled else []
            try:
                return self._forward(tokens, state)
            finally:
                self._live = None
        return self._forward(tokens, state)

    def _forward(self, tokens, state=None):
        z = self.z
        state = [s.clone() for s in (state if state is not None else self.zero_state())]
        x = z["emb.weight"][tokens]
        v_first = torch.empty_like(x)
        tag = self.source_tag if self.enabled else None
        if tag is not None:
            from brain.source_tag import user_mask
            ids = tokens.tolist() if torch.is_tensor(tokens) else list(tokens)
            mask_fn = self.tag_mask_fn or user_mask
            tag_add = torch.tensor(mask_fn(self.cortex.pipe, ids), dtype=x.dtype, device=x.device)[:, None] * tag
        for i in range(self.L):
            b = f"blocks.{i}."
            xx = F.layer_norm(x, (self.C,), weight=z[b + "ln1.weight"], bias=z[b + "ln1.bias"])
            xx, state[i * 3], state[i * 3 + 1], v_first = self._tmix(i, xx, state[i * 3], v_first, state[i * 3 + 1])
            x = x + xx
            xx = F.layer_norm(x, (self.C,), weight=z[b + "ln2.weight"], bias=z[b + "ln2.bias"])
            xx, state[i * 3 + 2] = self._cmix(i, xx, state[i * 3 + 2])
            x = x + xx
            if tag is not None and i == self.tag_layer:
                x = x + tag_add
        x = F.layer_norm(x, (self.C,), weight=z["ln_out.weight"], bias=z["ln_out.bias"])
        return x @ z["head.weight"], state

    def adapter_norm(self) -> float:
        """sum over layers of ||A_k B_k|| + ||A_v B_v||: the trainable adapters only (a FrozenBlock is never counted;
        Brain refuses sleep_downscale with synapse_blocks)."""
        with torch.no_grad():
            return float(sum((self.A_k[s] @ self.B_k[s]).norm() + (self.A_v[s] @ self.B_v[s]).norm()
                             for s in self.A_k))

    def downscale(self, g: float, factors: str = "B"):
        """M-scale: multiply every B_k and B_v by g (A untouched). adapter_norm is exactly linear in B, so the norm
        becomes g times what it was (brain/research/2026-11-19-life-muse-mscale-prereg.md). factors="AB" is the
        pre-registered M-scale-3 variant: A and B are each multiplied by sqrt(g), so the norm still becomes g times
        what it was and ||A|| cannot compound."""
        if factors not in ("B", "AB"):
            raise ValueError(f"factors must be 'B' or 'AB', not {factors!r}")
        r = g ** 0.5 if factors == "AB" else g
        with torch.no_grad():
            for s in self.A_k:
                self.B_k[s].mul_(r)
                self.B_v[s].mul_(r)
                if factors == "AB":
                    self.A_k[s].mul_(r)
                    self.A_v[s].mul_(r)

    def factor_norms(self):
        """(||A||, ||B||): the Frobenius norms over every A_k, A_v and every B_k, B_v. Logging only."""
        with torch.no_grad():
            a = sum(float((self.A_k[s] ** 2).sum() + (self.A_v[s] ** 2).sum()) for s in self.A_k) ** 0.5
            b = sum(float((self.B_k[s] ** 2).sum() + (self.B_v[s] ** 2).sum()) for s in self.A_k) ** 0.5
        return a, b

    # ---------------------------------------------------------------- night-allocated synapse blocks (default OFF)
    def _shapes(self) -> dict:
        return {"A_k": (self.C, self.rank), "B_k": (self.rank, self.hidden), "A_v": (self.hidden, self.rank),
                "B_v": (self.rank, self.C)}

    def _new_block(self, label: str = "") -> FrozenBlock:
        dev, dt = self.z["emb.weight"].device, self.A_k[str(self.layers[0])].dtype
        return FrozenBlock(self.layers, self._shapes(), self.rank, dev, dt, label)

    def freeze_block(self, generator: torch.Generator, cap: int | None = None, label: str = "") -> int:
        """Freeze the trainable factors (every layer) into a new block at gain 1 (fixed), then give the trainable
        adapters fresh factors: A from `generator` (CPU, the init's scale), B = 0, so the output is unchanged. No global
        RNG draw. -> the new block's index. cap: a block beyond it raises."""
        if cap is not None and len(self.blocks) >= cap:
            raise RuntimeError(f"synapse blocks: cap {cap} reached; no block recycling (prerequisite (d) missing)")
        blk = self._new_block(label)
        with torch.no_grad():
            for s in blk.layers:
                for f in FACTORS:
                    blk.factor(f, s).copy_(getattr(self, f)[s].detach())
            for s in blk.layers:
                a_k = torch.randn(self.C, self.rank, generator=generator, dtype=torch.float32) / self.C ** 0.5
                a_v = torch.randn(self.hidden, self.rank, generator=generator, dtype=torch.float32) / self.hidden ** 0.5
                self.A_k[s].copy_(a_k.to(self.A_k[s].device, self.A_k[s].dtype))
                self.B_k[s].zero_()
                self.A_v[s].copy_(a_v.to(self.A_v[s].device, self.A_v[s].dtype))
                self.B_v[s].zero_()
        self.blocks.append(blk)
        return len(self.blocks) - 1

    def hold_block(self, k: int):
        """Gain 0, not trainable, skipped in the forward pass (the Step-0 forgetting stand-in)."""
        b = self.blocks[k]
        with torch.no_grad():
            for g in b.gains():
                g.zero_()
                g.requires_grad_(False)
        b.held = True

    def release_block(self, k: int):
        """Gains become trainable by the night's own loss, starting from their current values (0 after a hold)."""
        b = self.blocks[k]
        b.held = False
        for g in b.gains():
            g.requires_grad_(True)

    def fix_block(self, k: int, value: float | None = None):
        """Gains fixed (not trainable), optionally set to `value` (oracle gain-forcing: value 1.0, eval only)."""
        b = self.blocks[k]
        b.held = False
        with torch.no_grad():
            for g in b.gains():
                if value is not None:
                    g.fill_(value)
                g.requires_grad_(False)

    def remove_block(self, k: int):
        del self.blocks[k]

    def block_factors(self, k: int) -> dict:
        """{factor: {layer: tensor (CPU clone)}} of block k (the donor export)."""
        b = self.blocks[k]
        return {f: {s: b.factor(f, s).detach().cpu().clone() for s in b.layers} for f in FACTORS}

    def replace_block_factors(self, k: int, other, norm_match: bool = True) -> dict:
        """Replace block k's factors with `other` (a FrozenBlock or a block_factors dict). norm_match: per layer and
        path, the donor's B is rescaled so ||A B||_F equals block k's own value before the swap. Gains untouched.
        -> {"k": {layer: scale}, "v": {...}} (1.0 without norm_match)."""
        b = self.blocks[k]
        src = other if isinstance(other, dict) else {f: {s: other.factor(f, s) for s in other.layers} for f in FACTORS}
        scales = {"k": {}, "v": {}}
        with torch.no_grad():
            for s in b.layers:
                for path in ("k", "v"):
                    A, B = src[f"A_{path}"][s].to(b.factor(f"A_{path}", s)), src[f"B_{path}"][s].to(b.factor(f"B_{path}", s))
                    r = 1.0
                    if norm_match:
                        want = float((b.factor(f"A_{path}", s) @ b.factor(f"B_{path}", s)).norm())
                        have = float((A @ B).norm())
                        if have == 0.0:
                            raise ValueError(f"replace_block_factors: donor layer {s} path {path} has ||A B|| = 0")
                        r = want / have
                    b.factor(f"A_{path}", s).copy_(A)
                    b.factor(f"B_{path}", s).copy_(B * r)
                    scales[path][s] = r
        return scales

    def blocks_state(self) -> list:
        return [b.state() for b in self.blocks]

    def load_blocks_state(self, states: list):
        """Rebuild empty blocks for a saved list (before load_state_dict fills factors and gains)."""
        self.blocks = torch.nn.ModuleList()
        for st in states:
            blk = self._new_block(st.get("label", ""))
            blk.held = bool(st["held"])
            for g in blk.gains():
                g.requires_grad_(bool(st["trainable"]))
            self.blocks.append(blk)

    def blocks_report(self) -> list:
        """Per block: state, factor sha, gains (mean/min/max over everything and per layer and path) and ||A B||_F per
        layer and path. Read-only, no RNG."""
        out = []
        with torch.no_grad():
            for i, b in enumerate(self.blocks):
                allg = torch.cat([g.detach().float().reshape(-1) for g in b.gains()])
                per = {s: {"k": [round(float(b.gk[s].mean()), 6), round(float(b.gk[s].min()), 6),
                                 round(float(b.gk[s].max()), 6)],
                           "v": [round(float(b.gv[s].mean()), 6), round(float(b.gv[s].min()), 6),
                                 round(float(b.gv[s].max()), 6)]} for s in b.layers}
                norms = {s: {"k": round(float((b.factor("A_k", s) @ b.factor("B_k", s)).norm()), 6),
                             "v": round(float((b.factor("A_v", s) @ b.factor("B_v", s)).norm()), 6)} for s in b.layers}
                out.append({"index": i, **b.state(), "factor_sha": b.factor_sha(),
                            "gain_mean": float(allg.mean()), "gain_min": float(allg.min()), "gain_max": float(allg.max()),
                            "gain_per_layer": per, "norm_per_layer": norms,
                            "norm_total": round(sum(v["k"] + v["v"] for v in norms.values()), 6)})
        return out
