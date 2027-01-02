# Capability: Self and identity (BET-0102, check 3 of the 01-03 stuck report)
# Record: _scratch_rp/CHAT_DIAG.md (who-is-speaking defects); brain/SCAFFOLDS.md (turn labels)
"""Brain(turn_labels=(user_label, self_label)): the two speaker tags of the turn format, swapped where text becomes
tokens. Declared scaffold (SCAFFOLDS.md): it changes the tags "User:" / "Assistant:" at the start of a turn and nothing
else; no reply is ever rewritten.

The swap sits on the tokeniser of a per-Brain VIEW of the cortex, so every read this Brain makes sees the same labels
(heard turn, reply frame, committed exchange, episode write and cue keys, recall reads, sleep replay of the stored
episodes), while the stored episode text keeps the canonical tags that the host's parsers read, and the shared Cortex
object (and any calibration a caller makes on it: brain.affect) stays "User:" / "Assistant:".
"""
from __future__ import annotations

import copy
import re

DEFAULT_STOPS = ("\nUser:",)   # the turn-boundary stop of Cortex.speak / blend_speak
_TAG = re.compile(r"(\A|\n)(User|Assistant):")


def check(v):
    """None (off) or (user_label, self_label); an entry may be None (= its default, resolve())."""
    if v is None:
        return None
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        raise ValueError("turn_labels must be None or (user_label, self_label)")
    for x in v:
        if x is not None and (not isinstance(x, str) or not x.strip() or x != x.strip() or ":" in x or "\n" in x):
            raise ValueError("turn_labels: each label is None or a non-empty one-line string without ':'")
    return tuple(v)


def resolve(v, name: str | None) -> tuple:
    """Fill the None entries: user -> "User"; self -> the brain's own name if it has one, else "Assistant"."""
    user, own = v
    return (user or "User", own or (name or "").strip() or "Assistant")


def relabel(text: str, labels: tuple) -> str:
    user, own = labels
    return _TAG.sub(lambda m: f"{m.group(1)}{user if m.group(2) == 'User' else own}:", text)


class LabelledPipe:
    """The cortex tokeniser with the turn tags swapped on the way in. Decoding is untouched."""

    def __init__(self, pipe, labels: tuple):
        self.inner, self.labels = pipe, labels
        self.turn_stops = DEFAULT_STOPS + (f"\n{labels[0]}:",)

    def __getattr__(self, name):
        if name == "inner":   # not yet set (copy / pickle)
            raise AttributeError(name)
        return getattr(self.inner, name)

    def encode(self, text):
        return self.inner.encode(relabel(text, self.labels))


def view(cortex, labels: tuple):
    """A shallow copy of `cortex` (same model and weights) whose tokeniser swaps the tags; `cortex` is not touched."""
    v = copy.copy(cortex)
    v.pipe = LabelledPipe(cortex.pipe, labels)
    return v
