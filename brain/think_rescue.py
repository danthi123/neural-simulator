"""Declared host-decoding scaffold (brain/SCAFFOLDS.md): the empty "think only" reply. Switch Brain(think_rescue=N),
default None = off. The g1 cortex often opens a <think> block and is cut by max_tokens before closing it (or closes it
with nothing after), so nothing is left to say. ONLY when the reply the unchanged loop returns is empty after removing
think blocks, decoding goes on from the same state with the same sampler: up to N more tokens until visible text
appears; then, if the block is still open, "</think>" is fed to the network and decoding continues. Hard cap: at most
N + max_tokens further sampled tokens (plus the closing tokens). A non-empty reply is never touched and draws nothing
more. Used by the three speaking loops (Cortex.speak, blend.blend_speak, habit_mouth.pair_speak).
"""
from __future__ import annotations

import re

_EOT = 0   # brain.cortex.END_OF_TEXT
_BLOCK = re.compile(r"<think>.*?</think>", re.S | re.I)
_OPEN = re.compile(r"<think>.*$", re.S | re.I)
_CLOSER = re.compile(r"</think>", re.I)
CLOSE = "\n</think>\n\n"


def body(raw: str) -> str:
    """raw minus think blocks (closed, an unclosed trailing one, a stray closer), leading space and the fake_think ">"."""
    t = _CLOSER.sub("", _OPEN.sub("", _BLOCK.sub("", raw)))
    return t.lstrip("> \t\r\n\ufffd")


def visible(raw: str) -> str:
    """What would be said of raw: the first paragraph of its body. "" for a think-only (or role-play-only) output."""
    t = body(raw)
    return "" if t.startswith("User:") else t.split("\n\n")[0].split("\nUser:")[0].strip()


def is_open(raw: str) -> bool:
    return bool(_OPEN.search(_BLOCK.sub("", raw)))


def rescue(pipe, out: list, *, end: str, logits, adjust, feed, counts: dict, carry: bool, decay: float,
           temperature: float, top_p: float, max_tokens: int, extra: int, log: list | None = None) -> str | None:
    """Continue an empty turn. out: the loop's tokens (extended in place). end: how the loop stopped: "eos" (END_OF_TEXT
    sampled; `logits` already carry the loop's penalties), "stop" (a stop string; out[-1] not yet fed) or "max" (`logits`
    fresh). adjust(logits) applies the loop's own reply rule in place or returns a new tensor; feed(tok) advances every
    stream and returns the next logits. Returns the visible reply, or None when the loop's reply was not empty."""
    first = pipe.decode(out).split("\n\n")[0].split("\nUser:")[0]
    if visible(first):
        return None
    adjusted = end == "eos"
    if end == "stop":
        logits = feed(out[-1])
    n, closed, cap = 0, False, extra + max_tokens
    while n < cap:
        raw = pipe.decode(out)
        seen = body(raw)
        if seen.startswith("User:") or ("\n\n" in seen or "\nUser:" in seen):
            break
        if not seen and not closed and n >= extra and is_open(raw):
            for t in pipe.encode(CLOSE):
                out.append(t)
                logits = feed(t)
            closed, adjusted = True, False
            continue
        if not adjusted:
            logits = adjust(logits)
        adjusted = False
        tok = int(logits.argmax()) if temperature <= 0 else \
            pipe.sample_logits(logits, temperature=temperature, top_p=top_p)
        if tok == _EOT:
            if seen:
                break
            if not closed and is_open(raw):   # the model ended its turn inside the think block
                n = max(n, extra)
                for t in pipe.encode(CLOSE):
                    out.append(t)
                    logits = feed(t)
                closed = True
                continue
            logits = logits.clone()           # nothing said yet: not the end of the turn
            logits[_EOT] = float("-inf")
            adjusted = True
            n += 1                            # counted, so a network that only ends its turn still stops at the cap
            continue
        out.append(tok)
        n += 1
        if carry:
            for t in counts:
                counts[t] *= decay
        counts[tok] = counts.get(tok, 0) + 1
        logits = feed(tok)
    said = visible(pipe.decode(out))
    if log is not None:
        log.append({"tokens": n, "closed": closed, "visible": bool(said)})
    return said


def check_cfg(v):
    if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v <= 0):
        raise ValueError(f"think_rescue must be None or a positive int (extra tokens), not {v!r}")
    return v
