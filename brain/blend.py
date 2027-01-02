"""The per-token blend of two memory systems speaking together (voice wall, round #2; brain/research/
2026-12-17-voice-wall-research-round.md): the slept speaker's logits plus lambda times what a reinstated trace adds for
the frozen cortex. ONE implementation shared by the Step 0 probes (brain/experiments/voice_blend_step0.py,
voice_blend_gated.py) and the live switch Brain(inner_recollection={"mode": "blend", ...}) (brain.py _blend_turn).

  logits = logits_slept + lam * [log_softmax(frozen +trace) - log_softmax(frozen, nothing reinstated)]

(the round's log p_slept + lam * [log p_frozen(+draft) - log p_frozen(none)] up to a per-step constant no sampler sees),
then the brain's own reply rule unchanged: presence/frequency penalties, habituation block, carry counts, the sampler,
max tokens, stop at end of text / blank line / "\\nUser:". The emitted token is fed to all three streams. The rule is the
same at every token: no token identity is read (the flip record is report only), no text is edited.
"""
from __future__ import annotations

import copy

import torch
import torch.nn.functional as F

from brain import think_rescue as _rescue
from brain.cortex import END_OF_TEXT


def contrast(lu, l0) -> torch.Tensor:
    """What the reinstated trace adds for the frozen cortex at this step: log p(+trace) - log p(none), fp32."""
    return F.log_softmax(lu.float(), -1) - F.log_softmax(l0.float(), -1)


@torch.no_grad()
def blend_speak(slept, frozen, logits, state, fu: tuple, f0: tuple, lam: float, max_tokens: int = 120,
                temperature: float = 1.0, top_p: float = 0.3, presence: float = 0.4, frequency: float = 0.4,
                block: dict | None = None, block_n: int = 4, carry: dict | None = None, decay: float = 0.996,
                stats: dict | None = None, think_rescue: int | None = None, rescue_log: list | None = None):
    """Cortex.speak with the frozen contrast added at every step. slept: the cortex whose forward continues `state`
    (Brain.cortex, a LiveCortex); frozen: Brain.raw_cortex; fu / f0: (logits, state) of the frozen streams after the
    same prompt read, with / without the trace reinstated. lam == 0 is Cortex.speak exactly (no contrast is added; the
    frozen streams still advance, so the sync is the same). stats (report only): appends {"steps", "flips"} per call,
    flips = (step, argmax without the blend, argmax with it) where they differ. Returns (text, slept state)."""
    pipe = slept.pipe
    stops = getattr(pipe, "turn_stops", ("\nUser:",))   # Brain(turn_labels) adds its user tag
    st = copy.deepcopy(state)
    lu, su = fu[0].clone(), copy.deepcopy(fu[1])
    l0, s0 = f0[0].clone(), copy.deepcopy(f0[1])
    out = []
    counts = carry if carry is not None else {}
    logits = logits.clone()
    flips = []
    end = "max"
    for step in range(max_tokens):
        if lam:
            base_lg = logits
            logits = logits.float() + lam * contrast(lu, l0).to(logits.device)
        for t, c in counts.items():
            logits[t] -= presence + c * frequency
        if block and len(out) >= block_n - 1:
            for t in block.get(tuple(out[-(block_n - 1):]), ()):
                logits[t] = float("-inf")
        if lam and stats is not None:   # report only: where the blend changed the argmax (never used to decide)
            ref = base_lg.float().clone()
            for t, c in counts.items():
                ref[t] -= presence + c * frequency
            if block and len(out) >= block_n - 1:
                for t in block.get(tuple(out[-(block_n - 1):]), ()):
                    ref[t] = float("-inf")
            a, b = int(torch.argmax(ref)), int(torch.argmax(logits))
            if a != b:
                flips.append((step, pipe.decode([a]), pipe.decode([b])))
        tok = int(torch.argmax(logits)) if temperature <= 0 else \
            pipe.sample_logits(logits, temperature=temperature, top_p=top_p)
        if tok == END_OF_TEXT:
            end = "eos"
            break
        out.append(tok)
        if carry is not None:
            for t in counts:
                counts[t] *= decay
        counts[tok] = counts.get(tok, 0) + 1
        text = pipe.decode(out)
        if "\n\n" in text or any(s in text for s in stops):
            end = "stop"
            break
        logits, st = slept.forward([tok], st)        # the same token into all three streams
        lu, su = frozen.forward([tok], su)
        l0, s0 = frozen.forward([tok], s0)
    said = None
    if think_rescue is not None:   # only when the reply would be empty (brain/think_rescue.py)
        def adjust(lg):
            if lam:
                lg = lg.float() + lam * contrast(lu, l0).to(lg.device)
            for t, c in counts.items():
                lg[t] -= presence + c * frequency
            if block and len(out) >= block_n - 1:
                for t in block.get(tuple(out[-(block_n - 1):]), ()):
                    lg[t] = float("-inf")
            return lg

        def feed(t):
            nonlocal st, lu, su, l0, s0
            lg, st = slept.forward([t], st)
            lu, su = frozen.forward([t], su)
            l0, s0 = frozen.forward([t], s0)
            return lg
        said = _rescue.rescue(pipe, out, end=end, logits=logits, adjust=adjust, feed=feed, counts=counts,
                              carry=carry is not None, decay=decay, temperature=temperature, top_p=top_p,
                              max_tokens=max_tokens, extra=think_rescue, log=rescue_log)
    if stats is not None:
        stats.setdefault("calls", []).append({"steps": len(out), "flips": flips})
    if said is not None:
        return said, st
    text = pipe.decode(out).split("\n\n")[0]
    for s in stops:
        text = text.split(s)[0]
    return text.strip(), st


def frozen_streams(b, text: str, delta, g: float) -> tuple:
    """(fu, f0): the frozen cortex's (logits, state) after the turn's read from the birth state with / without the trace
    delta at gain g (the read Brain._say makes: "User: <text>\\n\\n" + the speaking frame). delta None = nothing
    reinstated (fu is a copy of f0: the contrast is exactly 0)."""
    prompt = f"User: {text.strip()}\n\n{b._asst}"
    raw = b.raw_cortex
    f0 = raw.read(prompt, b.base)
    fu = raw.read(prompt, raw.add_delta(b.base, delta, g)) if delta is not None else (f0[0].clone(),
                                                                                       copy.deepcopy(f0[1]))
    return fu, f0


class Blend:
    """Replaces Brain.cortex.speak for one turn by blend_speak (instance attribute; removed on exit). Every call (the
    reply and any reply-monitor re-speak) restarts the frozen streams from their post-read state."""

    def __init__(self, b, fu, f0, lam):
        self.b, self.fu, self.f0, self.lam, self.stats = b, fu, f0, lam, {}

    def speak(self, logits, state, **kw):
        return blend_speak(self.b.cortex, self.b.raw_cortex, logits, state, self.fu, self.f0, self.lam,
                           stats=self.stats, **kw)

    def __enter__(self):
        self.b.cortex.speak = self.speak
        return self

    def __exit__(self, *exc):
        self.b.cortex.__dict__.pop("speak", None)
        return False

    @property
    def calls(self) -> int:
        return len(self.stats.get("calls", []))


def note(ir: dict) -> str:
    """The transcript note of one Brain(inner_recollection) BLEND-mode turn record (weekly.py, life_weekly._row_md)."""
    if not ir.get("fired"):
        return f" _[blend: B* {'rho ' + str(ir['rho']) if ir.get('read') else 'not read'}, not fired]_"
    return (f" _[blend: B* rho {ir['rho']}; draft: {ir['draft']}; lam {ir['lam']} g {ir['gain']}; "
            f"flips {ir.get('reply_flips')}/{ir.get('reply_steps')}]_")
