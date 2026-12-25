# Capability: Lifelong learning
# Record: _scratch_tu/PLAN.md section 4 (B1), _scratch_tu/DESIGN_state.md (TUB, tonic user bank)
# Expected-fail: none (builder for a read-only tonic bank; default OFF, PlasticCortex.bank = None is byte-identical)
"""Tonic user bank (TU B1): a slow per-layer, per-head matrix B read on EVERY token next to the working state.

B is rebuilt from scratch from the cortex's own matrix-memory deltas of the user-told episodes (the same construction the
hippocampus uses, Cortex.matrix_delta(state, base) after reading "User: <text>"), centred on a common mode mu, weighted,
and normalised per head to a fixed Frobenius budget, so its norm is the same at night 30 as at night 1. Nothing here gates
it or looks anything up; `PlasticCortex._tmix` adds gain * (B @ r_t) to the time-mix read (see plastic_cortex.py).

Host constants (declared in _scratch_tu/, SCAFFOLDS.md row at B2): rho, the mu sample (500 lines), the budget sample (200
contexts). Delta layout here: dict str(layer) -> fp32 (H, N, N) on the cortex's device.
"""
from __future__ import annotations

import math

import torch


def _reader(cortex):
    """(forward, pipe, device, n_layers): `cortex` is a PlasticCortex (forward on token tensors) or a Cortex (rwkv package)."""
    if hasattr(cortex, "zero_state") and hasattr(cortex, "cortex"):
        pipe = cortex.cortex.pipe
        dev = cortex.z["emb.weight"].device

        def fwd(text, state):
            ids = torch.tensor(pipe.encode(text), device=dev)
            return cortex(ids, state)
        return fwd, pipe, dev, cortex.L
    return (lambda text, state: cortex.read(text, state)), cortex.pipe, None, cortex.n_layers


def _matrix_slots(state) -> dict:
    return {str(i // 3): s for i, s in enumerate(state) if i % 3 == 1}


@torch.no_grad()
def episode_delta(cortex, text: str, base_state, speaker: str = "User") -> dict:
    """The change reading `speaker: text` makes to fast synaptic memory from `base_state`: {str(layer): (H, N, N) fp32}.
    base_state None = the birth state (all zeros)."""
    fwd, _, _, _ = _reader(cortex)
    if base_state is None and hasattr(cortex, "zero_state"):
        base_state = cortex.zero_state()
    _, st = fwd(f"{speaker}: {text}\n\n", base_state)
    if base_state is None:
        return {k: v.float().clone() for k, v in _matrix_slots(st).items()}
    base = _matrix_slots(base_state)
    return {k: (v - base[k]).float().clone() for k, v in _matrix_slots(st).items()}


def delta_from_episode(ep) -> dict:
    """A hippocampus Episode's stored delta (per state slot, fp16 on the CPU) -> the layout above (fp32 CPU)."""
    return {str(i // 3): d.float() for i, d in enumerate(ep.delta) if d is not None}


@torch.no_grad()
def common_mode(cortex, lines, base_state=None) -> dict:
    """mu: the mean episode delta over `lines` (generic spoken lines read as user turns): the part of every telling that is
    the cortex's response to being spoken to, not to the content."""
    mu, n = None, 0
    for line in lines:
        d = episode_delta(cortex, line, base_state)
        mu = d if mu is None else {k: mu[k] + d[k] for k in mu}
        n += 1
    return {k: v / max(n, 1) for k, v in mu.items()}


@torch.no_grad()
def head_budget(cortex, contexts, base_state=None) -> dict:
    """Per (layer, head) median Frobenius norm of the matrix memory the cortex holds after reading each ordinary context
    (its typical working-state size): {str(layer): (H,) fp32}. The bank is scaled to this, so g = 1 is 'as loud as a head's
    usual state'."""
    fwd, _, _, _ = _reader(cortex)
    if base_state is None and hasattr(cortex, "zero_state"):
        base_state = cortex.zero_state()
    norms = {}
    for text in contexts:
        _, st = fwd(text, base_state)
        for k, m in _matrix_slots(st).items():
            norms.setdefault(k, []).append(m.float().flatten(1).norm(dim=1).cpu())
    return {k: torch.stack(v).median(dim=0).values for k, v in norms.items()}


def head_normalise(x: torch.Tensor) -> torch.Tensor:
    """(H, N, N) -> every head scaled to unit Frobenius norm (a zero head stays zero)."""
    n = x.flatten(1).norm(dim=1).clamp_min(1e-12).view(-1, 1, 1)
    out = x / n
    return torch.where(x.flatten(1).norm(dim=1).view(-1, 1, 1) > 0, out, torch.zeros_like(out))


def bank_from_sum(delta_sum: dict, weight_sum: float, mu: dict, budget: dict, rho: float = 1.0) -> dict:
    """B = rho * budget * N(sum_e w_e dS_e - (sum_e w_e) mu), from a running sum (the streaming form of build_w1)."""
    out = {}
    for k, s in delta_sum.items():
        acc = s.float() - weight_sum * mu[k].to(s.device).float()
        b = budget[k].to(s.device).float().view(-1, 1, 1)
        out[k] = rho * b * head_normalise(acc)
    return out


def build_w1(deltas: list, weights: list, mu: dict, budget: dict, rho: float = 1.0) -> dict:
    """W1 bank rebuilt from scratch: deltas = list of {str(layer): (H, N, N)}, weights = w_e >= 0 (0 = left out). Per-head
    Frobenius norm of the result is rho * budget (or 0 for a head no episode touched)."""
    keys = list(mu)
    dev = mu[keys[0]].device
    total, wsum = {k: torch.zeros_like(mu[k]) for k in keys}, 0.0
    for d, w in zip(deltas, weights):
        if w == 0:
            continue
        for k in keys:
            total[k] = total[k] + float(w) * d[k].to(dev).float()
        wsum += float(w)
    return bank_from_sum(total, wsum, mu, budget, rho)


def episode_weights(episodes, now: float | None = None) -> list:
    """w_e = tanh(strength); 0 for the brain's own words (source "self"), superseded and silent episodes (a superseded
    episode is made silent by the hippocampus), so a stale telling never enters B."""
    out = []
    for ep in episodes:
        if getattr(ep, "source", "other") == "self" or getattr(ep, "silent", False):
            out.append(0.0)
        else:
            out.append(math.tanh(float(ep.strength)))
    return out


def from_hippocampus(hc, cortex, mu: dict, budget: dict, rho: float = 1.0) -> dict:
    """Rebuild B from every stored episode of the hippocampus (the nightly rebuild; `cortex` only fixes the device)."""
    dev = next(iter(mu.values())).device
    deltas = [{k: v.to(dev) for k, v in delta_from_episode(ep).items()} for ep in hc.episodes]
    return build_w1(deltas, episode_weights(hc.episodes), mu, budget, rho)


# ---------------------------------------------------------------- W2: delta-rule replay with overwrite (decay forced to 1)
@torch.no_grad()
def replay_text(plastic, text: str, B: dict | None = None, speaker: str = "User") -> dict:
    """W2 write. Read `speaker: text` through the cortex from the birth state with the write tap on, then replay every
    token's write into B (per layer, (H, N, N) fp32) with the cortex's own delta rule and the decay forced to 1:
        B <- B + B @ (-kk (x) (kk * a)) + v (x) k        (the cortex's  S*w + S@ab + vk  with w = 1)
    so a later telling with the same key overwrites an earlier value (the rule's own erase term) and B never decays.
    Returns a new dict (B is not modified); B None = start from zero."""
    H, N = plastic.H, plastic.N
    dev = plastic.z["emb.weight"].device
    out = {str(i): (torch.zeros(H, N, N, device=dev) if B is None else B[str(i)].float().to(dev).clone()) for i in range(plastic.L)}
    taps = []
    plastic.kv_tap = taps
    try:
        plastic(torch.tensor(plastic.cortex.pipe.encode(f"{speaker}: {text}\n\n"), device=dev), plastic.zero_state())
    finally:
        plastic.kv_tap = None
    for i, v, k, kk, a in taps:
        T = v.shape[0]
        vk = (v.view(T, H, N, 1) @ k.view(T, H, 1, N)).float()
        ab = ((-kk).view(T, H, N, 1) @ (kk * a).view(T, H, 1, N)).float()
        b = out[str(i)]
        for t in range(T):
            b = b + b @ ab[t] + vk[t]
        out[str(i)] = b
    return out


@torch.no_grad()
def common_mode_w2(plastic, lines) -> dict:
    """mu_W2: the mean replay of ONE generic line from an empty bank (the cortex's response to being spoken to). Subtracted
    once, not n times: with overwrite the common keys saturate instead of accumulating."""
    mu, n = None, 0
    for line in lines:
        d = replay_text(plastic, line)
        mu = d if mu is None else {k: mu[k] + d[k] for k in mu}
        n += 1
    return {k: v / max(n, 1) for k, v in mu.items()}


def bank_w2(raw: dict, mu: dict, budget: dict, rho: float = 1.0) -> dict:
    """B = rho * budget * N(raw_replay - mu_W2), per-head Frobenius normalised, same budget and rho as W1."""
    return {k: rho * budget[k].to(v.device).float().view(-1, 1, 1) * head_normalise(v.float() - mu[k].to(v.device).float())
            for k, v in raw.items()}


def install(plastic, bank: dict | None, gain: float | torch.Tensor = 1.0) -> None:
    """Attach (or with bank None, remove) a bank on a PlasticCortex. gain: one scalar for all layers or a (L,) tensor."""
    if bank is None:
        plastic.bank, plastic.bank_gain = None, None
        return
    if torch.is_tensor(gain):
        g = gain.float()
    else:
        g = torch.full((plastic.L,), float(gain))
    plastic.bank = bank
    plastic.bank_gain = g.to(next(iter(bank.values())).device)
