"""Plastic cortex: the same RWKV-7 cortex with gradients on, plus slow low-rank synapses that sleep can change.

The rwkv package runs inference only (every forward is under no_grad), so consolidation needs its own forward. This
module reuses the package's loaded weights (Cortex.model.z) and re-implements its v7 sequence math without in-place
writes, so autograd can flow. The pretrained weights stay frozen; learning goes into per-layer low-rank adapters on the
channel-mix (feed-forward) key and value weights: the cortex's slow store. With the adapters at zero the output equals
the package's (tests/test_plastic_cortex.py). With Brain(sleep_route="deposit") (CDS, default OFF) sleep instead trains
low-rank deposit factors on the time-mix value write into the recurrent state (DEPOSIT_MODES; brain/tests/test_cds.py).
With Brain(slept_gate=...) (ACS-2, default OFF) every slept low-rank term of the channel mix is multiplied by a learned
sigmoid gate per rank unit read in-forward from the layer's own WKV matrix state (SleptGate, attach_gate;
brain/research/2026-12-16-acs2-step0-prereg.md; brain/tests/test_slept_gate.py).

Scaffold note (SCAFFOLDS.md): the adapter update is gradient descent, the declared pretraining-style trade, applied
during sleep only; what is replayed and how often is the hippocampus's job (brain/sleep.py, next).
"""
from __future__ import annotations

import hashlib

import os

import torch
import torch.nn.functional as F

FACTORS = ("A_k", "B_k", "A_v", "B_v")
# CDS, cue-deposit synapses (Brain(sleep_route="deposit"), default OFF; brain/research/2026-12-10-blurting-write-side-round.md
# Pick): "deposit" = the low-rank change dv = (xv @ A_d) @ B_d enters only the time-mix value WRITE into the recurrent
# matrix state, after that token's own read (so it reaches the output only at later positions); "bonus" (DEP-BONUS, a
# test-only measurement control) = the same factors on the full v (v_first, the value-residual mix and the same-token
# bonus included: the known "value LoRA").
DEPOSIT_MODES = ("deposit", "bonus")
# ACS-2 slept gate (Brain(slept_gate=...), default OFF = None; prereg brain/research/2026-12-16-acs2-step0-prereg.md
# sections 2 and 9): a sigmoid gate per rank unit on every slept low-rank term of _cmix, computed in-forward from the
# layer's own WKV matrix state S_t ("wkv", "wkv_frame") or from a control input ("hist", "bow", "hid"). "ungated" = the
# lived negatives with no gate module (g = 1 exactly). GATE_B0: the initial bias (sigmoid(4.0) = 0.982 with W = 0).
SLEPT_GATE_MODES = ("ungated", "wkv", "wkv_frame", "hist", "bow", "hid")
GATE_FEATURE = {"wkv": "wkv", "wkv_frame": "wkv", "hist": "hist", "bow": "bow", "hid": "hid"}
GATE_B0 = 4.0

# Frozen-copy dtype (BRAIN_PLASTIC_DTYPE, default "fp32" = unchanged; 12-25 feasibility: _scratch_sc/FEASIBILITY.md).
# "bf16": the frozen matrices the forward multiplies by (BF16_SUFFIXES) are STORED in bfloat16 and upcast to fp32 for
# each matmul (_FrozenMM); vectors (x_*, w0, a0, norms) and emb.weight stay fp32. Activations, adapters, optimiser and
# loss stay fp32, so the only numerical change is the rounding of those weights. The released checkpoints are stored in
# bf16, so on them nothing is rounded (the fp16 / fp32 cortex holds bf16 values); a reader-merged cortex is rounded.
# "shared": NO copy of the matrices: self.z holds the cortex's own tensors (same storage, detached), so a cortex resident in
# fp16 (GPU) costs no second set of matrices; each matmul upcasts per call through _FrozenMM, which saves only the fp16
# tensor. Every fp16 value is exact in fp32, so the numbers are the fp32 path's (GPU kernels: not yet measured). An fp32
# cortex (CPU, cuda_precision="fp32") is simply aliased. Vectors and emb.weight are fp32 as under "bf16". Nothing in a
# night writes self.z; an in-place write to a shared matrix would change the cortex itself.
FROZEN_DTYPES = ("fp32", "bf16", "shared")
BF16_SUFFIXES = ("receptance.weight", "key.weight", "value.weight", "output.weight", "head.weight",
                 ".att.w1", ".att.w2", ".att.a1", ".att.a2", ".att.g1", ".att.g2", ".att.v1", ".att.v2")


class _FrozenMM(torch.autograd.Function):
    """x @ W for a frozen bf16 / fp16 W, in fp32 arithmetic. The graph saves the half-size W itself (the stored tensor, no copy); the
    fp32 casts are transient in forward and in backward. (A plain x @ W.float() would keep every cast alive until
    backward, i.e. the full fp32 copy again.)"""

    @staticmethod
    def forward(ctx, x, W):
        ctx.save_for_backward(W)
        return x @ W.float()

    @staticmethod
    def backward(ctx, g):
        W, = ctx.saved_tensors
        return g @ W.float().t(), None


def _mm(x, W):
    """x @ W with a frozen weight W; bf16 W, or fp16 W under fp32 x ("shared"), upcasts; else the plain matmul."""
    if W.dtype is torch.bfloat16 or (W.dtype is torch.float16 and x.dtype is torch.float32):
        return _FrozenMM.apply(x, W)
    return x @ W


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


class SleptGate(torch.nn.Module):
    """ACS-2 slept gate (declared scaffold, brain/SCAFFOLDS.md): per layer l a learned query q_l (H, N) (feature "wkv"
    only; drawn from `generator` at scale 1/sqrt(N), layer order), W_l (C, 2 rank) = 0 and b_l (2 rank,) = GATE_B0.
    gate(s, U) = sigmoid(layer_norm(U) @ W_l + b_l) split rank + rank -> (g_k, g_v), each (T, rank). For "hist", lam_l is
    a 0-d buffer per layer (the layer's static WKV decay, channel mean). force_one (test seam): exact ones."""

    def __init__(self, layers, C, H, N, rank, feature, generator, device, dtype, lam=None):
        super().__init__()
        if feature not in ("wkv", "hist", "bow", "hid"):
            raise ValueError(f"SleptGate feature must be 'wkv', 'hist', 'bow' or 'hid', not {feature!r}")
        self.layers = [str(i) for i in layers]
        self.C, self.H, self.N, self.rank, self.feature = C, H, N, rank, feature
        self.q = torch.nn.ParameterDict()
        if feature == "wkv":
            for s in self.layers:
                q = torch.randn(H, N, generator=generator, dtype=torch.float32) / N ** 0.5
                self.q[s] = torch.nn.Parameter(q.to(device, dtype))
        self.W = torch.nn.ParameterDict({s: torch.nn.Parameter(torch.zeros(C, 2 * rank, device=device, dtype=dtype))
                                         for s in self.layers})
        self.b = torch.nn.ParameterDict({s: torch.nn.Parameter(torch.full((2 * rank,), GATE_B0, device=device,
                                                                          dtype=dtype)) for s in self.layers})
        if feature == "hist":
            if lam is None:
                raise ValueError("SleptGate 'hist' needs lam (one scalar per layer)")
            for s in self.layers:
                self.register_buffer(f"lam_{s}", torch.tensor(float(lam[s]), device=device, dtype=torch.float32))
        self.force_one = False

    def lam(self, s: str) -> torch.Tensor:
        return getattr(self, f"lam_{s}")

    def gate(self, s: str, U: torch.Tensor):
        T = U.shape[0]
        if self.force_one:
            one = torch.ones(T, self.rank, device=U.device, dtype=self.W[s].dtype)
            return one, one.clone()
        z = F.layer_norm(U, (self.C,)) @ self.W[s] + self.b[s]
        g = torch.sigmoid(z)
        return g[:, :self.rank], g[:, self.rank:]


class PlasticCortex(torch.nn.Module):
    # Receptance tap (default None = off, outputs byte-identical): a list; every forward then appends (layer, r) for
    # each layer, r the receptance query (T, H, N) the time-mix reads its matrix state with (state @ r[t]) for every
    # token read. Read-only instrument for brain/experiments/resonant_engram.py (RSE prereg 2026-12-03).
    r_tap = None
    kv_tap = None   # TU W2 (default None = off, byte-identical): a list; every forward appends (layer, v, k, kk, a), each (T, H*N), for the replay write
    # SPEED-EXACT X1 (default OFF = the original per-token ops; BRAIN_HOIST_TMIX=1 or set the attribute): hoisted time loop,
    # bit-identical outputs and grads (see _wkv_hoisted).
    hoist_tmix = os.environ.get("BRAIN_HOIST_TMIX", "1") == "1"   # ON 12-24: GPU proof PASS EXACT (adapters sha, losses, greedy replies equal; 2.30x)
    # Frozen-copy dtype, "fp32" (default = the original copy in `dtype`), "bf16" or "shared" (see FROZEN_DTYPES above);
    # read at construction. A subclass with its own matmuls on self.z fails loudly (dtype mismatch) under "bf16", and
    # under "shared" on an fp16 cortex (on an fp32 cortex "shared" hands it the same fp32 values).
    frozen_dtype = os.environ.get("BRAIN_PLASTIC_DTYPE") or "fp32"
    # Deposit tap (default None = off): a list; every forward on the deposit path then appends (layer, dv, k) with dv the
    # (T, C) deposit change of each token and k the (T, C) key its write uses (after k_a), so the state increment is
    # dv (x) k per head. Read-only instrument for the CDS attachment map (deposit_map below).
    dv_tap = None
    _live = None   # the forward's live blocks, set for one forward call (None = compute in _cmix)
    # Expression gain (Brain(expression_mode), switch, default None = _cmix runs its lines verbatim): a float g that
    # multiplies every slept low-rank term of _cmix (A_k B_k, A_v B_v and each live block's terms). Set by Brain only
    # around one heard turn's read and reply (brain/erm.py); commit, recall and sleep see None.
    expr_gain = None
    # ACS-2 slept gate (default OFF: slept_gate None, set per instance in __init__; a Module attribute must not be a
    # class attribute). gate_feature: "wkv" | "hist" | "bow" | "hid" once attached. _gate_u: {layer: U (T, C)} for one
    # forward. gate_override: {layer: U} replacing _gate_u in _cmix (FRAME's donor input; set by sleep() around one
    # forward). gate_u_keep: store the forward's U in last_gate_u. gate_tap: a list; every gated _cmix appends
    # (layer, g_k, g_v) detached. gate_override_count: forwards that used an override. gate_u_grad (FRAME's donor read,
    # set by sleep() only): u_t = S_t @ q_l keeps its graph to q (S_t detached, the rest of the forward under no_grad),
    # so the replay positive trains q through the donor input as GATE's does through its own.
    gate_feature = None
    _gate_u = None
    gate_override = None
    gate_u_keep = False
    gate_u_grad = False
    last_gate_u = None
    gate_tap = None
    gate_override_count = 0
    _gate_override_used = False
    # Tonic bank (TU B1, default OFF = None: _tmix is byte-identical; _scratch_tu/PLAN.md section 4). bank = {str(layer):
    # fp32 (H, N, N)}, bank_gain = fp32 (L,) one scalar per layer. When set, every _tmix adds g_l * (B_l @ r_t) to the
    # time-mix read y_t (before the group norm), on every token, with no gate. B is never written by the recurrence or the
    # decay. Built by brain/tonic_bank.py; no parameter, no state_dict key.
    bank = None
    bank_gain = None

    def __init__(self, cortex, rank: int = 8, layers=None, dtype=torch.float32, deposit_rank: int | None = None,
                 deposit_seed: int | None = None, deposit_mode: str = "deposit"):
        super().__init__()
        self.slept_gate = None   # ACS-2 (default OFF): no parameter, no state_dict key, no RNG draw until attach_gate
        self.gate_feature = self._gate_u = self.gate_override = self.last_gate_u = self.gate_tap = None
        self.gate_u_keep, self.gate_u_grad, self.gate_override_count = False, False, 0
        self.cortex = cortex
        if self.frozen_dtype not in FROZEN_DTYPES:
            raise ValueError(f"BRAIN_PLASTIC_DTYPE / frozen_dtype must be one of {FROZEN_DTYPES}, not {self.frozen_dtype!r}")
        if self.frozen_dtype == "fp32":
            self.z = {k: v.to(dtype) for k, v in cortex.model.z.items()}  # frozen copy in a trainable dtype
        else:
            if dtype != torch.float32:
                raise ValueError(f"frozen_dtype {self.frozen_dtype!r} needs dtype float32 (adapters and activations)")
            if self.frozen_dtype == "bf16":
                self.z = {k: v.to(torch.bfloat16 if k.endswith(BF16_SUFFIXES) else dtype) for k, v in cortex.model.z.items()}
            else:   # "shared": the matrices are the cortex's own tensors (no copy); vectors and emb.weight in fp32
                self.z = {k: v.detach() if k.endswith(BF16_SUFFIXES) else v.detach().to(dtype)
                          for k, v in cortex.model.z.items()}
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
        # CDS deposit factors (default OFF = deposit_rank None: no attribute holds a parameter, no state_dict key, no RNG
        # drawn, and _tmix runs its lines verbatim). A_d (C x r_d) is drawn from its own torch.Generator seeded
        # deposit_seed (the global RNG and the A_k / A_v draws are untouched); B_d (r_d x C) starts at zero, so a fresh
        # deposit cortex is exactly the pretrained one.
        self.A_d = self.B_d = None
        self.deposit_rank = self.deposit_mode = None
        if deposit_rank is not None:
            if deposit_mode not in DEPOSIT_MODES:
                raise ValueError(f"deposit_mode must be one of {DEPOSIT_MODES}, not {deposit_mode!r}")
            if deposit_seed is None:
                raise ValueError("deposit_rank needs deposit_seed (A_d is drawn from its own generator)")
            if int(deposit_rank) < 1:
                raise ValueError(f"deposit_rank must be >= 1, not {deposit_rank!r}")
            gen = torch.Generator().manual_seed(int(deposit_seed))
            self.A_d, self.B_d = torch.nn.ParameterDict(), torch.nn.ParameterDict()
            for i in self.layers:
                a_d = torch.randn(self.C, int(deposit_rank), generator=gen, dtype=torch.float32) / self.C ** 0.5
                self.A_d[str(i)] = torch.nn.Parameter(a_d.to(dev, dtype))
                self.B_d[str(i)] = torch.nn.Parameter(torch.zeros(int(deposit_rank), self.C, device=dev, dtype=dtype))
            self.deposit_rank, self.deposit_mode = int(deposit_rank), deposit_mode

    def frozen_bytes(self) -> int:
        """Bytes referenced by self.z (tensors shared with the cortex, as all matrices under "shared", count too)."""
        return sum(v.numel() * v.element_size() for v in self.z.values())

    def reinit_adapters(self, generator: torch.Generator):
        """Brain(dream_nights="rebuild") (brain/dream_nights.py): the channel-mix adapters back to a fresh cortex, A drawn
        from `generator` (a CPU torch.Generator; the global RNG is untouched) by the same law and in the same order as
        __init__ (per layer A_k then A_v, randn / sqrt(fan-in), in the adapter dtype), B = 0, so the cortex is exactly the
        pretrained one again. On the CPU a reinit with Generator().manual_seed(s) equals a fresh PlasticCortex built after
        torch.manual_seed(s) (test_dream_nights). Refuses deposit factors, synapse blocks and a slept gate."""
        if getattr(self, "A_d", None) is not None or len(self.blocks) or getattr(self, "slept_gate", None) is not None:
            raise ValueError("reinit_adapters: not with CDS deposit factors, synapse blocks or a slept gate")
        with torch.no_grad():
            for i in self.layers:
                s = str(i)
                dt, dev = self.A_k[s].dtype, self.A_k[s].device
                a_k = torch.randn(self.C, self.rank, generator=generator, dtype=dt) / self.C ** 0.5
                a_v = torch.randn(self.hidden, self.rank, generator=generator, dtype=dt) / self.hidden ** 0.5
                self.A_k[s].copy_(a_k.to(dev))
                self.A_v[s].copy_(a_v.to(dev))
                self.B_k[s].zero_()
                self.B_v[s].zero_()

    def freeze_readout(self):
        """CDS: the channel-mix adapters (A_k, B_k, A_v, B_v) stop being trainable, so sleep's optimiser (it collects
        requires_grad parameters) trains the deposit factors only and the readout store stays exactly where it is."""
        for d in (self.A_k, self.B_k, self.A_v, self.B_v):
            for prm in d.values():
                prm.requires_grad_(False)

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
        r = _mm(xr, z[a_ + "receptance.weight"])
        if self.r_tap is not None:
            self.r_tap.append((i, r.detach().view(T, H, N).clone()))
        w = _mm(torch.tanh(_mm(xw, z[a_ + "w1"])), z[a_ + "w2"])
        k = _mm(xk, z[a_ + "key.weight"])
        v = _mm(xv, z[a_ + "value.weight"])
        a = torch.sigmoid(z[a_ + "a0"] + _mm(_mm(xa, z[a_ + "a1"]), z[a_ + "a2"]))
        g = _mm(torch.sigmoid(_mm(xg, z[a_ + "g1"])), z[a_ + "g2"])
        kk = F.normalize((k * z[a_ + "k_k"]).view(T, H, N), dim=-1, p=2.0).view(T, H * N)
        k = k * (1 + (a - 1) * z[a_ + "k_a"])
        dv = None
        A_d = getattr(self, "A_d", None)   # (getattr: a stand-in built without __init__ has no deposit factors)
        if A_d is not None and self.enabled and str(i) in A_d:   # CDS (default OFF: never entered)
            dv = (xv @ A_d[str(i)]) @ self.B_d[str(i)]
            if self.dv_tap is not None:   # dv and the key it is written against (the state increment is dv (x) k)
                self.dv_tap.append((i, dv.detach().clone(), k.detach().clone()))
            if self.deposit_mode == "bonus":   # DEP-BONUS: the full v (v_first, value-residual mix, bonus), no deposit
                v, dv = v + dv, None
        if i == 0:
            v_first = v
        else:
            v = v + (v_first - v) * torch.sigmoid(z[a_ + "v0"] + _mm(_mm(xv, z[a_ + "v1"]), z[a_ + "v2"]))
        w = torch.exp(-0.606531 * torch.sigmoid((z[a_ + "w0"] + w).float()))
        kvt = getattr(self, "kv_tap", None)
        if kvt is not None:   # TU W2 replay tap (default OFF: never entered): the write-side tensors of this layer
            kvt.append((i, v.detach().clone(), k.detach().clone(), kk.detach().clone(), a.detach().clone()))
        outs = []
        sg = getattr(self, "slept_gate", None)
        if sg is not None and self.enabled and self.gate_feature == "wkv":   # ACS-2 (default OFF: never entered)
            # the default loop verbatim, plus u_t = S_t @ q_l after each token's state update (S_t detached)
            q = sg.q[str(i)]
            us = []
            gu = bool(self.gate_u_grad)   # FRAME's donor read: u keeps its graph to q under an outer no_grad
            for t in range(T):
                vk = v[t].view(H, N, 1) @ k[t].view(H, 1, N)
                ab = (-kk[t]).view(H, N, 1) @ (kk[t] * a[t]).view(H, 1, N)
                state = state * w[t].view(H, 1, N) + state @ ab.float() + vk.float()
                if gu:
                    with torch.enable_grad():
                        us.append((state.detach() @ q.view(H, N, 1).float()).view(H * N))
                else:
                    us.append((state.detach() @ q.view(H, N, 1).float()).view(H * N))
                outs.append((state.to(dtype=x.dtype) @ r[t].view(H, N, 1)).view(H * N))
            if gu:
                with torch.enable_grad():
                    self._gate_u[i] = torch.stack(us).to(x.dtype)
            else:
                self._gate_u[i] = torch.stack(us).to(x.dtype)
        elif dv is None and self.hoist_tmix:   # SPEED-EXACT X1 (default OFF): loop-invariant ops hoisted, same recurrence
            outs, state = self._wkv_hoisted(v, k, kk, a, w, r, state, x.dtype)
        elif dv is None:
            for t in range(T):
                vk = v[t].view(H, N, 1) @ k[t].view(H, 1, N)
                ab = (-kk[t]).view(H, N, 1) @ (kk[t] * a[t]).view(H, 1, N)
                state = state * w[t].view(H, 1, N) + state @ ab.float() + vk.float()
                outs.append((state.to(dtype=x.dtype) @ r[t].view(H, N, 1)).view(H * N))
        else:   # CDS deposit: token t's dv joins the state write after token t's own read (it reaches positions > t only)
            for t in range(T):
                vk = v[t].view(H, N, 1) @ k[t].view(H, 1, N)
                ab = (-kk[t]).view(H, N, 1) @ (kk[t] * a[t]).view(H, 1, N)
                state = state * w[t].view(H, 1, N) + state @ ab.float() + vk.float()
                outs.append((state.to(dtype=x.dtype) @ r[t].view(H, N, 1)).view(H * N))
                state = state + (dv[t].view(H, N, 1) @ k[t].view(H, 1, N)).float()
        y = torch.stack(outs)
        bank = self.bank
        if bank is not None and str(i) in bank:   # TU B1 tonic bank (default OFF: never entered)
            y = y + (self.bank_gain[i] * torch.einsum("hij,thj->thi", bank[str(i)], r.view(T, H, N).float())).to(y.dtype).reshape(T, H * N)
        y = F.group_norm(y, num_groups=H, weight=z[a_ + "ln_x.weight"], bias=z[a_ + "ln_x.bias"], eps=64e-5)
        y = y + ((r * k * z[a_ + "r_k"]).view(T, H, N).sum(dim=-1, keepdim=True) * v.view(T, H, N)).view(T, H * N)
        return _mm(y * g, z[a_ + "output.weight"]), x[-1, :], state, v_first

    def _wkv_hoisted(self, v, k, kk, a, w, r, state, out_dtype):
        """The default _tmix time loop with its loop-invariant ops batched over T (EXACT: every hoisted product is a K=1
        outer product, one multiply per element, so batching cannot change an accumulation order; the recurrence
        state*w + state@ab + vk and the read state@r are kept op for op). 3x fewer aten ops per layer; the T selects
        become one unbind each. Proof: brain/tests/test_hoist_tmix.py (CPU, torch.equal) and the queued GPU job."""
        T, H, N = v.shape[0], self.H, self.N
        vk = (v.view(T, H, N, 1) @ k.view(T, H, 1, N)).float().unbind(0)
        ab = ((-kk).view(T, H, N, 1) @ (kk * a).view(T, H, 1, N)).float().unbind(0)
        w4, r4 = w.view(T, H, 1, N).unbind(0), r.view(T, H, N, 1).unbind(0)
        outs = []
        for t in range(T):
            state = state * w4[t] + state @ ab[t] + vk[t]
            outs.append((state.to(dtype=out_dtype) @ r4[t]).view(H * N))
        return outs, state

    def _cmix(self, i, x, x_prev):
        f = f"blocks.{i}.ffn."
        xx = torch.cat((x_prev.unsqueeze(0), x[:-1, :])) - x
        k_in = x + xx * self.z[f + "x_k"]
        K, V = self.z[f + "key.weight"], self.z[f + "value.weight"]
        s = str(i)
        if self.enabled and s in self.A_k:
            sg = getattr(self, "slept_gate", None)
            if sg is not None:   # ACS-2 slept gate (default OFF: never entered): every slept low-rank term gated
                if self.gate_feature == "hid":
                    U = x.detach()
                elif self.gate_override is not None:
                    U = self.gate_override[i]
                    self._gate_override_used = True
                else:
                    U = self._gate_u[i]
                gk, gv = sg.gate(s, U)
                pre = _mm(k_in, K) + ((k_in @ self.A_k[s]) * gk) @ self.B_k[s]
                h = torch.relu(pre) ** 2
                out = _mm(h, V) + ((h @ self.A_v[s]) * gv) @ self.B_v[s]
                if self.gate_tap is not None:
                    self.gate_tap.append((i, gk.detach(), gv.detach()))
                return out, x[-1, :]
            live = (self._live if self._live is not None else self._live_blocks()) if len(self.blocks) else ()
            if self.expr_gain is not None:
                return self._cmix_expr(s, k_in, K, V, live, self.expr_gain), x[-1, :]
            if not live:
                h = torch.relu(_mm(k_in, K) + (k_in @ self.A_k[s]) @ self.B_k[s]) ** 2
                return _mm(h, V) + (h @ self.A_v[s]) @ self.B_v[s], x[-1, :]
            # synapse blocks: the same two terms, then one separate low-rank term per live block (gain per rank unit)
            pre = _mm(k_in, K) + (k_in @ self.A_k[s]) @ self.B_k[s]
            for b in live:
                pre = pre + ((k_in @ b.factor("A_k", s)) * b.gk[s]) @ b.factor("B_k", s)
            h = torch.relu(pre) ** 2
            out = _mm(h, V) + (h @ self.A_v[s]) @ self.B_v[s]
            for b in live:
                out = out + ((h @ b.factor("A_v", s)) * b.gv[s]) @ b.factor("B_v", s)
            return out, x[-1, :]
        return _mm(torch.relu(_mm(k_in, K)) ** 2, V), x[-1, :]

    def _cmix_expr(self, s, k_in, K, V, live, g):
        """_cmix's slept path with every slept low-rank term scaled by the expression gain g (g = 1.0 is _cmix exactly:
        x * 1.0 == x in IEEE floats; g = 0.0 leaves the pretrained terms alone)."""
        pre = _mm(k_in, K) + ((k_in @ self.A_k[s]) @ self.B_k[s]) * g
        for b in live:
            pre = pre + (((k_in @ b.factor("A_k", s)) * b.gk[s]) @ b.factor("B_k", s)) * g
        h = torch.relu(pre) ** 2
        out = _mm(h, V) + ((h @ self.A_v[s]) @ self.B_v[s]) * g
        for b in live:
            out = out + (((h @ b.factor("A_v", s)) * b.gv[s]) @ b.factor("B_v", s)) * g
        return out

    def _live_blocks(self) -> list:
        """The blocks the forward runs: not held, and (under no_grad) not all gains exactly 0. Skipping is exact."""
        grad = torch.is_grad_enabled()
        return [b for b in self.blocks if not b.held and (grad or not b.all_zero())]

    def forward(self, tokens, state=None):
        """Logits for every position (T, vocab) and the new state. Gradients flow into the adapters only."""
        if getattr(self, "slept_gate", None) is not None:   # ACS-2 (default OFF: never entered)
            self._gate_u, self._gate_override_used = {}, False
            try:
                out = self._forward(tokens, state)
                if self.gate_u_keep:
                    self.last_gate_u = {k: (u if self.gate_u_grad else u.detach()) for k, u in self._gate_u.items()}
                if self._gate_override_used:
                    self.gate_override_count += 1
                return out
            finally:
                self._gate_u, self._gate_override_used = None, False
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
        sg = getattr(self, "slept_gate", None)
        if sg is not None and self.enabled and self.gate_feature in ("hist", "bow"):   # ACS-2 (default OFF)
            self._gate_input_from_embeddings(x.detach())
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
        return _mm(x, z["head.weight"]), state

    # ---------------------------------------------------------------- ACS-2 slept gate (default OFF)
    def _gate_input_from_embeddings(self, e: torch.Tensor):
        """HIST / BOW gate input from the token embeddings e (T, C), detached, restarting at this forward call.
        BOW: u_t = mean of e_s over s <= t. HIST: u_t = sum over s <= t of lam^(t-s) (1 - lam) e_s (lam = the layer's
        scalar static WKV decay). Sets _gate_u[i] for every layer."""
        T = e.shape[0]
        ef = e.float()
        if self.gate_feature == "bow":
            u = ef.cumsum(0) / torch.arange(1, T + 1, device=e.device, dtype=torch.float32)[:, None]
            for i in self.layers:
                self._gate_u[i] = u.to(e.dtype)
            return
        t = torch.arange(T, device=e.device)
        d = (t[:, None] - t[None, :]).float()
        low = d >= 0
        for i in self.layers:
            lam = float(self.slept_gate.lam(str(i)))
            M = torch.where(low, lam ** d.clamp_min(0) * (1.0 - lam), torch.zeros_like(d))
            self._gate_u[i] = (M @ ef).to(e.dtype)

    def attach_gate(self, feature: str, seed: int):
        """ACS-2: build the slept gate (SleptGate) for `feature` from torch.Generator().manual_seed(seed) (the global RNG
        is untouched). For "hist", lam_l = the channel mean of exp(-0.606531 * sigmoid(z[att.w0])) per layer. Refuses a
        cortex with synapse blocks, CDS deposit factors, a source tag or an expression gain."""
        if feature not in ("wkv", "hist", "bow", "hid"):
            raise ValueError(f"attach_gate: feature must be 'wkv', 'hist', 'bow' or 'hid', not {feature!r}")
        if getattr(self, "slept_gate", None) is not None:
            raise RuntimeError("attach_gate: a slept gate is already attached")
        if len(self.blocks):
            raise ValueError("attach_gate: not with synapse blocks")
        if getattr(self, "A_d", None) is not None:
            raise ValueError("attach_gate: not with CDS deposit factors")
        if self.source_tag is not None:
            raise ValueError("attach_gate: not with a source tag")
        if self.expr_gain is not None:
            raise ValueError("attach_gate: not with an expression gain")
        lam = None
        if feature == "hist":
            lam = {str(i): float(torch.exp(-0.606531 * torch.sigmoid(self.z[f"blocks.{i}.att.w0"].float())).mean())
                   for i in self.layers}
        gen = torch.Generator().manual_seed(int(seed))
        dev, dt = self.z["emb.weight"].device, self.A_k[str(self.layers[0])].dtype
        self.slept_gate = SleptGate(self.layers, self.C, self.H, self.N, self.rank, feature, gen, dev, dt, lam=lam)
        self.gate_feature = feature
        return self.slept_gate

    def gate_params(self) -> list:
        """The slept gate's trainable parameters ([] when no gate is attached)."""
        sg = getattr(self, "slept_gate", None)
        return [] if sg is None else [p for p in sg.parameters() if p.requires_grad]

    def adapter_norm(self) -> float:
        """sum over layers of ||A_k B_k|| + ||A_v B_v|| (+ ||A_d B_d|| with CDS deposit factors): the trainable adapters
        only (a FrozenBlock is never counted; Brain refuses sleep_downscale with synapse_blocks)."""
        with torch.no_grad():
            n = float(sum((self.A_k[s] @ self.B_k[s]).norm() + (self.A_v[s] @ self.B_v[s]).norm()
                          for s in self.A_k))
            if getattr(self, "A_d", None) is not None:   # CDS: plus sum over layers of ||A_d B_d|| (traces, dose reads)
                n += float(sum((self.A_d[s] @ self.B_d[s]).norm() for s in self.A_d))
            return n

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
            for s in (getattr(self, "A_d", None) or ()):   # CDS: the deposit factors the same way
                self.B_d[s].mul_(r)
                if factors == "AB":
                    self.A_d[s].mul_(r)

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


def deposit_map(plastic, base_state, texts, keep_texts) -> dict:
    """CDS attachment map: where the deposit store writes. Each text in `texts` (the night's replayed episodes, one read
    per distinct text) is read from `base_state` with the deposit factors on, no gradient and no RNG. The deposit norm of
    token t is the Frobenius norm of what it actually writes into the recurrent state: per layer and head the increment
    is dv_t,h (x) k_t,h, of norm ||dv_t,h|| * ||k_t,h|| (k after the k_a scaling, the key the write uses), summed in
    quadrature over heads and layers. ||dv_t|| alone (the design text's literal read, which leaves out the per-token key
    norm) is kept as the secondary "_dv" report. Bins, all derived from tonight's texts (no host token list): "frame" =
    token ids present in EVERY replayed text; "keep" = token ids of the keep texts not in frame; "unique" = everything
    else. -> per bin: distinct ids, positions, norm mass and its share (and share_dv); frame_keep_share (and
    frame_keep_share_dv); rows [[[token id, increment norm], ...] per text] and rows_dv [[[token id, ||dv||], ...]] for
    harness-side bins (the person tripwire lives in the harness only)."""
    if getattr(plastic, "A_d", None) is None:
        raise ValueError("deposit_map needs the CDS deposit factors (deposit_rank)")
    pipe = plastic.cortex.pipe
    texts = list(dict.fromkeys(texts))
    ep_ids = [pipe.encode(t) for t in texts]
    frame = set.intersection(*(set(x) for x in ep_ids)) if ep_ids else set()
    keep = set().union(*(set(pipe.encode(t)) for t in keep_texts)) - frame if keep_texts else set()
    rows, rows_dv = [], []
    H, N = plastic.H, plastic.N
    was_tap, was_en = plastic.dv_tap, plastic.enabled
    plastic.enabled = True
    try:
        with torch.no_grad():
            for ids in ep_ids:
                plastic.dv_tap = []
                plastic(ids, [s.clone() for s in base_state])
                T = len(ids)
                sq_dv = sum((dv.float() ** 2).sum(-1) for _, dv, _ in plastic.dv_tap)
                sq_inc = sum(((dv.float().view(T, H, N) ** 2).sum(-1) * (k.float().view(T, H, N) ** 2).sum(-1)).sum(-1)
                             for _, dv, k in plastic.dv_tap)   # ||dv_h (x) k_h||_F^2 = ||dv_h||^2 ||k_h||^2
                rows.append([[int(t), float(n)] for t, n in zip(ids, sq_inc.sqrt().tolist())])
                rows_dv.append([[int(t), float(n)] for t, n in zip(ids, sq_dv.sqrt().tolist())])
    finally:
        plastic.dv_tap, plastic.enabled = was_tap, was_en
    out = {}
    tot_n = sum(n for r in rows for _, n in r)
    tot_dv = sum(n for r in rows_dv for _, n in r)
    tot_p = sum(len(r) for r in rows)
    for name, member in (("frame", lambda t: t in frame), ("keep", lambda t: t in keep),
                         ("unique", lambda t: t not in frame and t not in keep)):
        sel = [n for r in rows for t, n in r if member(t)]
        sel_dv = sum(n for r in rows_dv for t, n in r if member(t))
        ids_ = frame if name == "frame" else keep if name == "keep" else {t for r in rows for t, _ in r} - frame - keep
        out[name] = {"n_ids": len(ids_), "positions": len(sel), "pos_share": len(sel) / tot_p if tot_p else None,
                     "norm": sum(sel), "share": sum(sel) / tot_n if tot_n > 0 else None,
                     "norm_dv": sel_dv, "share_dv": sel_dv / tot_dv if tot_dv > 0 else None}
    mass = {}
    for r in rows:
        for t, n in r:
            mass[t] = mass.get(t, 0.0) + n
    top = sorted(mass.items(), key=lambda kv: -kv[1])[:12]
    fk = (out["frame"]["norm"] + out["keep"]["norm"]) / tot_n if tot_n > 0 else None
    fk_dv = (out["frame"]["norm_dv"] + out["keep"]["norm_dv"]) / tot_dv if tot_dv > 0 else None
    return {"n_texts": len(texts), "n_positions": tot_p, "total_norm": tot_n, "total_norm_dv": tot_dv, "bins": out,
            "frame_keep_share": fk, "frame_keep_share_dv": fk_dv,
            "top": [{"id": t, "tok": pipe.decode([t]), "norm": n, "share": n / tot_n if tot_n > 0 else None}
                    for t, n in top],
            "frame_ids": sorted(frame), "rows": rows, "rows_dv": rows_dv}
