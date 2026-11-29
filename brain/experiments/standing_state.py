# Capability: Sleep consolidation
# Record: brain/experiments/results/2026-11-28-translation-s1a-read.md (DELTA / DELTA-NOTEXT: +7/67, no weight change)
# Expected-fail: likely. One summed state cannot hold 12 facts apart: RWKV matrix memory decays and is overwritten by
#   the question's own tokens, and a sum of 12 reinstatements may read as noise (or as one dominant fact) rather than 12
#   addressable facts. At 0.1B the cortex's own in-context recall ceiling is about 6/12 (2026-11-02 scale ladder), so
#   even a perfect standing state is bounded there. A negative is a verdict on the summed-state form at 0.1B, not on
#   state-borne memory.
"""Standing state: at sleep every told episode is reinstated by the brain's own path (Hippocampus.store on the day's
tellings, then Hippocampus.reinstate at the shipped GAIN, the same call translation_s1a's DELTA arm forced), the
reinstatement deltas are combined (sum or mean) and scaled by g into ONE persistent state delta, and that delta is
added to the state every later conversation starts from: the questions AND the generic / held-out KL prompts (the KL
reference is the pretrained cortex at the plain start state, so the delta's drift is counted in full). No cue
selection, no weight change (forward-only, zero backward passes, asserted), and the hippocampus is off at test.

Explore arm "standing" of brain/experiments/three_factor_sleep.py (default OFF: no other arm reaches this code).
gate (default None = the plain store, explore_standing_state_01b exactly): ("pow", p) / ("top", q), each telling is
stored by the surprise-gated write (brain.hippocampus.surprise_gated_delta; EXPLORE explore_surprise_gate_01b)."""
from __future__ import annotations

import contextlib
import math

import torch

from brain.hippocampus import GATE_MODES, Hippocampus

COMBINES = ("sum", "mean")
LAYERS = ("all", "lo", "hi")      # every layer, the lower half, the upper half (matrix-memory slots only)


def check(gain, combine, layers, gate=None):
    if gate is not None and (len(gate) != 2 or gate[0] not in GATE_MODES):
        raise SystemExit(f"standing: gate must be None or (mode in {GATE_MODES}, x), got {gate!r}")
    if not (isinstance(gain, (int, float)) and math.isfinite(gain) and gain >= 0):
        raise SystemExit(f"standing: gain must be finite and >= 0, got {gain}")
    if combine not in COMBINES:
        raise SystemExit(f"standing: combine must be one of {COMBINES}, got {combine!r}")
    if layers not in LAYERS:
        raise SystemExit(f"standing: layers must be one of {LAYERS}, got {layers!r}")


def telling_of(text: str) -> str:
    """The told sentence of a harness episode ("User: S\\n\\nAssistant: ...\\n\\n" -> "S"), i.e. what the brain hears
    and stores on a day with the default "tell" episode format (brain.Brain.hear: store(cortex, base, text))."""
    t = text[len("User: "):] if text.startswith("User: ") else text
    return t.split("\n\n", 1)[0].strip()


@contextlib.contextmanager
def no_backward(counter: dict):
    """Counts (and refuses) every backward pass while active; also runs the block under torch.no_grad."""
    counter.setdefault("backwards", 0)
    orig_t, orig_a = torch.Tensor.backward, torch.autograd.backward

    def _refuse(*a, **k):
        counter["backwards"] += 1
        raise RuntimeError("standing state is forward-only: a backward pass was attempted")

    torch.Tensor.backward, torch.autograd.backward = _refuse, _refuse
    try:
        with torch.no_grad():
            yield counter
    finally:
        torch.Tensor.backward, torch.autograd.backward = orig_t, orig_a


def _slot_on(i: int, n_slots: int, layers: str) -> bool:
    L = n_slots // 3
    layer = i // 3
    return layers == "all" or (layers == "lo" and layer < L // 2) or (layers == "hi" and layer >= L // 2)


def standing_state(cortex, base, episodes, *, gain=1.0, combine="mean", layers="all", info=None, gate=None):
    """The start state of every later conversation: base + gain x combine_i(reinstate(base, ep_i) - base), restricted
    to `layers`. `cortex` is the raw cortex (Hippocampus.store reads through it; reinstate adds through its add_delta).
    episodes: the harness's [(text, salience)]. Returns a new list of tensors (base is not changed)."""
    check(gain, combine, layers, gate)
    rec = info if info is not None else {}
    cnt = {"backwards": 0}
    with no_backward(cnt):
        hc = Hippocampus()
        gates = []
        for text, sal in episodes:                       # the day: each telling heard and stored (tell format)
            if gate is None:
                hc.store(cortex, base, telling_of(text), speaker="User", salience=sal)
            else:
                hc.store(cortex, base, telling_of(text), speaker="User", salience=sal, surprise_gate=tuple(gate))
                gates.append(hc.last_gate)
        deltas = []
        for ep in hc.episodes:                           # the night: each episode reinstated by the brain's own path
            st = hc.reinstate(cortex, base, ep)
            deltas.append([s.float() - b.float() for s, b in zip(st, base)])
        n = len(deltas)
        if n == 0:
            raise SystemExit("standing: no episodes to reinstate")
        tot = [sum(d[i] for d in deltas) for i in range(len(base))]
        if combine == "mean":
            tot = [t / n for t in tot]
        out = [b + (gain * t).to(b.dtype) if (i % 3 == 1 and _slot_on(i, len(base), layers)) else b.clone()
               for i, (b, t) in enumerate(zip(base, tot))]
        flat = [torch.cat([d[i].flatten() for i in range(len(base)) if i % 3 == 1]) for d in deltas]
        norms = [float(f.norm()) for f in flat]
        mean_flat = sum(flat) / n
        cos = [float(flat[a] @ flat[b]) / max(norms[a] * norms[b], 1e-12) for a in range(n) for b in range(a + 1, n)]
        applied = math.sqrt(sum(float((o.float() - b.float()).pow(2).sum()) for o, b in zip(out, base)))
        hc.enabled = False                               # off at test: recall must come from the standing state
        hc.episodes.clear()
    rec.update(gain=gain, combine=combine, layers=layers, n_episodes=n, hc_gain=Hippocampus.GAIN,
               episode_delta_norm=sum(norms) / n, common_share=float(mean_flat.norm()) / max(sum(norms) / n, 1e-12),
               pairwise_cos_mean=(sum(cos) / len(cos)) if cos else None, standing_norm=applied,
               forwards=len(episodes), backwards=cnt["backwards"], hippocampus_at_test=False)
    if gate is not None:
        rec.update(gate=list(gate), gate_surprise_mean=sum(g["surprise_mean"] for g in gates) / len(gates),
                   gate_token_forwards=sum(g["tokens"] for g in gates),
                   gate_top_tokens=[g["top_tokens"] for g in gates[:4]])
    assert cnt["backwards"] == 0
    return out


class StandingCortex:
    """A plastic cortex whose every conversation starts from the standing state: a call whose state IS the plain start
    state object (`start`) runs from `standing` instead; continuing states run as given. With `enabled` False (the KL
    reference pass of sleep_probe.evaluate / heldout_drift) nothing is added and the inner cortex is off, so the KL is
    the standing delta's full drift against the pretrained cortex at the plain start. Everything else delegates."""

    def __init__(self, pc, start, standing):
        self._pc, self._start, self._standing = pc, start, standing
        self.enabled = True
        self.calls = {"standing": 0, "plain": 0}

    def __call__(self, tokens, state=None):
        if state is self._start and self.enabled:
            state = self._standing
            self.calls["standing"] += 1
        elif state is self._start:
            self.calls["plain"] += 1
        was = self._pc.enabled
        self._pc.enabled = self.enabled and was
        try:
            return self._pc(tokens, state)
        finally:
            self._pc.enabled = was

    def __getattr__(self, k):
        return getattr(self._pc, k)
