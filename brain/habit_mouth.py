"""Brain(habit_mismatch=kappa) (r1_voice2, "HAB", declared scaffold, default None): a recalled episode speaks what it CHANGES
in the consolidated cortex's own answer (a CA1-comparator mouth).

On a question turn where the chooser took a LIVED winner (the scope of recall_led_gain), two extra streams of the
CONSOLIDATED cortex (slept adapters ON at full gain, expr_gain None; the gain is set only around each stream's own forward and
the speaker's own setting is put back) read the same turn prompt:

  H1 = the speaking state with the episode reinstated (state + GAIN * d_ep): the consolidated system, episode present.
  H0 = the state alone: the consolidated system's habitual answer.

At every token the speaker's logits get  kappa * [log_softmax(H1) - log_softmax(H0)]. Where the habit and the episode agree
the term is about 0; a value the habit predicts and the episode does not raise gets no lift; a value only the episode raises
gets its full log-lift. The adapters' gain is never lowered by this switch; nothing is stored, written or edited; no token
identity is read. ONE pair-contrast speaker (`pair_speak`) takes any list of contrast pairs, so the default B*-gated blend
(frozen cortex, with / without the draft trace) rides in the same loop when it fires (pass 2).
"""
from __future__ import annotations

import contextlib
import copy

import torch
import torch.nn.functional as F

from brain import think_rescue as _rescue
from brain.cortex import END_OF_TEXT

KAPPA_DEFAULT = 1.0   # host constant (EXPLORE), SCAFFOLDS.md


def check(v):
    """Brain(habit_mismatch=...): None / False (off), True (KAPPA_DEFAULT) or a float kappa > 0 -> kappa or None."""
    if v is None or v is False:
        return None
    if v is True:
        return KAPPA_DEFAULT
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not float(v) > 0.0:
        raise ValueError(f"habit_mismatch must be None, True or a float kappa > 0, not {v!r}")
    return float(v)


@contextlib.contextmanager
def full_gain(cortex):
    """The consolidated cortex at full gain for a stream's own forward: slept synapses on, expr_gain None; the caller's
    settings (the speaker's led gain) are put back on exit, also on an exception."""
    p = cortex.plastic
    on0 = cortex.consolidated_on
    g0 = None if p is None else p.expr_gain
    cortex.consolidated_on = True
    if p is not None:
        p.expr_gain = None
    try:
        yield
    finally:
        cortex.consolidated_on = on0
        if p is not None:
            p.expr_gain = g0


def contrast(lu, l0) -> torch.Tensor:
    return F.log_softmax(lu.float(), -1) - F.log_softmax(l0.float(), -1)


class Pair:
    """One contrast pair: weight, the (logits, state) of its with / without streams, and each stream's forward."""

    def __init__(self, name, weight, u, z, fwd_u, fwd_z):
        self.name, self.w = name, weight
        self.lu, self.su = u[0].clone(), copy.deepcopy(u[1])
        self.lz, self.sz = z[0].clone(), copy.deepcopy(z[1])
        self.fwd_u, self.fwd_z = fwd_u, fwd_z

    def term(self, like):
        return self.w * contrast(self.lu, self.lz).to(like.device)

    def advance(self, tok):
        self.lu, self.su = self.fwd_u([tok], self.su)
        self.lz, self.sz = self.fwd_z([tok], self.sz)


@torch.no_grad()
def pair_speak(slept, logits, state, pairs: list, max_tokens: int = 120, temperature: float = 1.0, top_p: float = 0.3,
               presence: float = 0.4, frequency: float = 0.4, block: dict | None = None, block_n: int = 4,
               carry: dict | None = None, decay: float = 0.996, stats: dict | None = None,
               think_rescue: int | None = None, rescue_log: list | None = None):
    """Cortex.speak with every pair's weighted contrast added at each step (then the brain's own reply rule unchanged:
    penalties, habituation block, carry counts, sampler, stops). `pairs` empty = Cortex.speak's loop. stats (report only):
    appends {"steps", "flips": {pair name: [(step, argmax without that pair's term, argmax with all terms)]}}."""
    pipe = slept.pipe
    st = copy.deepcopy(state)
    out = []
    counts = carry if carry is not None else {}
    logits = logits.clone()
    flips = {p.name: [] for p in pairs}

    def rule(lg):
        for t, c in counts.items():
            lg[t] -= presence + c * frequency
        if block and len(out) >= block_n - 1:
            for t in block.get(tuple(out[-(block_n - 1):]), ()):
                lg[t] = float("-inf")
        return lg

    end = "max"
    for step in range(max_tokens):
        if pairs:
            terms = {p.name: p.term(logits) for p in pairs}
            base = logits.float()
            lg = base.clone()
            for tm in terms.values():
                lg = lg + tm
        else:
            lg = logits
        lg = rule(lg)
        if pairs and stats is not None:   # report only: where each pair moved the argmax (never used to decide)
            full = int(torch.argmax(lg))
            for p in pairs:
                alt = base.clone()
                for n_, tm in terms.items():
                    if n_ != p.name:
                        alt = alt + tm
                a = int(torch.argmax(rule(alt)))
                if a != full:
                    flips[p.name].append((step, pipe.decode([a]), pipe.decode([full])))
        tok = int(torch.argmax(lg)) if temperature <= 0 else pipe.sample_logits(lg, temperature=temperature, top_p=top_p)
        if tok == END_OF_TEXT:
            end = "eos"
            break
        out.append(tok)
        if carry is not None:
            for t in counts:
                counts[t] *= decay
        counts[tok] = counts.get(tok, 0) + 1
        text = pipe.decode(out)
        if "\n\n" in text or "\nUser:" in text:
            end = "stop"
            break
        logits, st = slept.forward([tok], st)   # the same token into every stream
        for p in pairs:
            p.advance(tok)
    said = None
    if think_rescue is not None:   # only when the reply would be empty (brain/think_rescue.py)
        def adjust(lg):
            if pairs:
                base_ = lg.float()
                lg = base_.clone()
                for p in pairs:
                    lg = lg + p.term(base_)
            return rule(lg)

        def feed(t):
            nonlocal st
            lg, st = slept.forward([t], st)
            for p in pairs:
                p.advance(t)
            return lg
        said = _rescue.rescue(pipe, out, end=end, logits=lg if end == "eos" else logits, adjust=adjust, feed=feed,
                              counts=counts, carry=carry is not None, decay=decay, temperature=temperature, top_p=top_p,
                              max_tokens=max_tokens, extra=think_rescue, log=rescue_log)
    if stats is not None:
        stats.setdefault("calls", []).append({"steps": len(out), "flips": flips})
    if said is not None:
        return said, st
    text = pipe.decode(out).split("\n\n")[0].split("\nUser:")[0].strip()
    return text, st


class HabitMouth:
    """Replaces Brain.cortex.speak for one turn by pair_speak (instance attribute; removed on exit). The streams read the turn
    prompt lazily at the first speak call (from the speaker's own `active` state and the pre-reinstatement `state0`) and every
    call (reply, reply-monitor and veto re-speaks) restarts them from their post-read state. blend = (fu, f0, lam) adds the
    default blend's pair. With the slept synapses off (a veto re-speak) the habit pair is inert (only the blend pair, if any)."""

    def __init__(self, b, text: str, active, state0, kappa: float | None, blend: tuple | None = None):
        self.b, self.text, self.active, self.state0 = b, text, active, state0
        self.kappa, self.blend, self.stats, self._h = kappa, blend, {}, None
        self.read_calls = 0

    def _read(self):
        b = self.b
        prompt = f"User: {self.text}\n\n{b._asst}"
        with full_gain(b.cortex):
            h1 = b.cortex.read(prompt, self.active)
            h0 = b.cortex.read(prompt, self.state0)
        self.read_calls += 1
        return h1, h0

    def _fwd(self, tokens, state):
        with full_gain(self.b.cortex):
            return self.b.cortex.forward(tokens, state)

    def speak(self, logits, state, **kw):
        b = self.b
        pairs = []
        if self.blend is not None:
            fu, f0, lam = self.blend
            pairs.append(Pair("blend", lam, fu, f0, b.raw_cortex.forward, b.raw_cortex.forward))
        if self.kappa is not None and b.cortex.consolidated_on:
            if self._h is None:
                self._h = self._read()
            pairs.append(Pair("habit", self.kappa, self._h[0], self._h[1], self._fwd, self._fwd))
        return pair_speak(b.cortex, logits, state, pairs, stats=self.stats, **kw)

    def __enter__(self):
        self.b.cortex.speak = self.speak
        return self

    def __exit__(self, *exc):
        self.b.cortex.__dict__.pop("speak", None)
        return False

    def flips(self, name: str):
        calls = self.stats.get("calls", [])
        return calls[-1]["flips"].get(name, []) if calls else []

    @property
    def calls(self) -> int:
        return len(self.stats.get("calls", []))

    def record(self) -> dict:
        calls = self.stats.get("calls", [])
        last = calls[-1] if calls else {"steps": 0, "flips": {}}
        f = last["flips"].get("habit", [])
        return {"applied": self._h is not None, "kappa": self.kappa, "flips": len(f), "steps": last["steps"],
                "speak_calls": len(calls), "first_flips": [list(x) for x in f[:8]]}


def note(h: dict) -> str:
    return f" _[habit: kappa {h['kappa']}; flips {h['flips']}/{h['steps']}]_"
