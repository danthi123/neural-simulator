# Capability: Lifelong learning (update / supersession)
# Record: brain/research/2026-12-17-update-wall-oqr-design.md (OQR: own-question reconsolidation)
"""OQR reads on the FROZEN cortex (no switch here yet; nothing in Brain imports this module).

For an earlier telling o and a new telling n:
  q_o = the frozen cortex's own question about o (near_miss.near_miss_cues, OWN frame, greedy; SCAFFOLDS row 29)
  a_o = its greedy answer to q_o with o in context:      "User: {o}\n\nUser: {q_o}\n\nAssistant:"
  a_n = its greedy answer to q_o with o, n in context:   "User: {o}\n\nUser: {n}\n\nUser: {q_o}\n\nAssistant:"
  K(o, n) = sum over the tokens t of a_o of [log p(t | o, q_o) - log p(t | o, n, q_o)]   (teacher-forced, nats)
K is the drop in the old answer's likelihood once n is also in context. o sits in both contexts, so priming from a
repeated word cancels out. K > 0: n lowers the old answer to o's own question.

Conventions (all deterministic: greedy, no sampling, no RNG drawn; near_miss_cues forks the RNG):
  - every context is read from `base` (the birth state: brain.brain.BIRTH read from None), one user turn at a time
    (`"User: {t}\n\n"` per telling, then the question turn), so o's tokens and state are identical in both contexts
    of K whatever n is;
  - answers are recollection._greedy (A_TOKENS = 12 tokens max, stops at end of text or a blank line; the token that
    completes the blank line is part of the answer ids, as in B*); log-probs are recollection._lp (teacher-forced,
    step-by-step, fp32 log-softmax). LiveCortex.forward returns only the last logits, so the step-wise _lp is the
    one scoring helper that works on every cortex the brain holds.
  - own_question uses near_miss_cues(k=1): the OWN question is greedy and independent of k and seed; the one greedy
    rewrite it also generates is discarded.
"""
from __future__ import annotations

import torch

from brain.near_miss import near_miss_cues
from brain.recollection import A_TOKENS, _greedy, _lp   # noqa: F401  (A_TOKENS re-exported: the answer length)

_BIRTH: dict = {}   # id(cortex) -> (cortex, birth state)


def turn(text: str) -> str:
    """One user turn of the dialogue-turn context format (declared scaffold, OQR row)."""
    return f"User: {text}\n\n"


def question_prompt(q: str) -> str:
    return f"User: {q}\n\nAssistant:"


def birth_state(cortex):
    """The birth state (brain.brain.BIRTH read from None), cached per cortex object."""
    key = id(cortex)
    if key not in _BIRTH or _BIRTH[key][0] is not cortex:
        from brain.brain import BIRTH
        _BIRTH[key] = (cortex, cortex.read(BIRTH, None)[1])
    return _BIRTH[key][1]


@torch.no_grad()
def own_question(cortex, telling: str) -> str:
    """The frozen cortex's own question about `telling` (the user's words): near_miss_cues' OWN frame, greedy."""
    own, _ = near_miss_cues(cortex, None, telling, k=1)
    return own.removeprefix("User:").strip()


@torch.no_grad()
def context_state(cortex, context_tellings, base=None):
    """The state after reading each telling as one user turn, in order, from `base` (default: birth state)."""
    st = birth_state(cortex) if base is None else base
    for t in context_tellings:
        st = cortex.read(turn(t), st)[1]
    return st


@torch.no_grad()
def greedy_answer(cortex, context_tellings, question: str, base=None):
    """(answer ids, answer text) of the frozen cortex to `question` after the context tellings. Text = the decoded ids
    up to the first blank line, stripped."""
    ids, _ = _greedy(cortex, context_state(cortex, context_tellings, base), question)
    return ids, cortex.pipe.decode(ids).split("\n\n")[0].strip()


@torch.no_grad()
def answer_logp(cortex, context_tellings, question: str, ids, base=None) -> float:
    """Teacher-forced summed log p of `ids` as the answer to `question` after the context tellings."""
    return _lp(cortex, context_state(cortex, context_tellings, base), question_prompt(question), ids)


@torch.no_grad()
def mismatch(cortex, o: str, n: str, q_o: str, a_ids, base=None) -> dict:
    """K(o, n) and its two terms: {"K", "lp_o", "lp_on", "n_tokens"}. K = 0.0 when a_o is empty."""
    if not a_ids:
        return {"K": 0.0, "lp_o": 0.0, "lp_on": 0.0, "n_tokens": 0}
    lp_o = answer_logp(cortex, [o], q_o, a_ids, base)
    lp_on = answer_logp(cortex, [o, n], q_o, a_ids, base)
    return {"K": lp_o - lp_on, "lp_o": lp_o, "lp_on": lp_on, "n_tokens": len(a_ids)}
