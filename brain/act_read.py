"""CAE, the cortical act expectation (Brain(act_read="cae"), default OFF). Design: _scratch_sa/DESIGN.md (9b23bd2d5).

The frozen cortex reads "User: <text>" from the birth base in ONE full-output pass. At every position it gives the
probability of the next token starting with "?", ".", "!" or a newline (the cortex's output alphabet, SCAFFOLDS.md row).
closure c_t = P_? + P_. + P_! + P_nl; question share s_t = P_? / (P_? + P_. + P_!). Candidate clause ends: c_t >= CLOSE
plus the last two positions. s* = max of s_t over the candidates. ASK if s* >= ASK_BAR, TELL if s* <= TELL_BAR, else
ABSTAIN (the caller falls back to the host rule). The constants are fixed, never fitted. The typed "?" is not an input:
the read at the position BEFORE it is made without seeing it.
"""
import copy
import json
import os

import torch

CLOSE = 0.5
ASK_BAR = 0.65
TELL_BAR = 0.35
MARKS = ("?", ".", "!", "\n")
REPLY_FRAME = "\n\nAssistant:"
THETA2 = 0.2315   # cae2: the ONE threshold, calibrated on DEV only (_scratch_sa/calib_cae2.py, brain/research/2026-12-24-cae2.md)


def decide2(text: str, s: float) -> str:
    """cae2: a typed trailing '?' is ASK; otherwise ASK if s* >= THETA2 else TELL. No abstain."""
    if text.strip().endswith("?"):
        return "ask"
    return "ask" if s >= THETA2 else "tell"


_ACK = None


def ack():
    """cae3: the derived acknowledgement token set + threshold (brain/act_ack.json, written by _scratch_sa/calib_cae3.py from DEV)."""
    global _ACK
    if _ACK is None:
        _ACK = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "act_ack.json")))
    return _ACK


def reply_surprise(p: torch.Tensor, ack_ids) -> float:
    """cae3 second read r3 = 1 - the reply-start mass the frozen cortex puts on its own acknowledgement tokens."""
    return float(1.0 - p[list(ack_ids)].sum())


def decide3(text: str, s: float, r3, theta3) -> str:
    """cae3: typed '?' -> ASK; s* >= THETA2 -> ASK; else (cae2 reads TELL) r3 >= theta3 -> ASK, else TELL. theta3 None = never."""
    if decide2(text, s) == "ask":
        return "ask"
    return "ask" if (theta3 is not None and r3 is not None and r3 >= theta3) else "tell"


def decide(s: float) -> str:
    """'ask' / 'tell' / 'abstain' from the per-turn read s*."""
    if s >= ASK_BAR:
        return "ask"
    if s <= TELL_BAR:
        return "tell"
    return "abstain"


def mark_masks(pipe, vocab: int) -> torch.Tensor:
    """(4, vocab) bool: tokens whose decoded text starts with ?, ., ! or a newline. Found once from the vocabulary."""
    m = torch.zeros(4, vocab, dtype=torch.bool)
    for i in range(1, vocab):
        try:
            t = pipe.decode([i])
        except Exception:
            continue
        if t:
            for k, ch in enumerate(MARKS):
                if t[0] == ch:
                    m[k, i] = True
    return m


class ActReader:
    """Reads one turn's act from the raw cortex at the birth base. Read-only (never mutates base)."""

    def __init__(self, raw_cortex, base):
        self.cx, self.base = raw_cortex, base
        self._masks = None

    def _m(self, dev, vocab):
        if self._masks is None or self._masks.shape[1] != vocab:
            self._masks = mark_masks(self.cx.pipe, vocab)
        return self._masks.to(dev)

    def probs(self, text: str):
        """-> (ids, P) with P (T, 4) = [P_?, P_., P_!, P_nl] at every text position (next-token mass)."""
        ids = self.cx.pipe.encode("User: " + text)
        with torch.no_grad():
            lg, _ = self.cx.model.forward(ids, copy.deepcopy(self.base), full_output=True)
        p = torch.softmax(lg.float(), -1)
        return ids, (p @ self._m(p.device, p.shape[-1]).float().T).cpu()

    def read(self, text: str) -> dict:
        """{'s': s*, 'pos': position of s*, 'decision': 'ask'|'tell'|'abstain', 'last': s at the last position,
        'prod': 1 - prod(1 - P_?) (report-only)}"""
        _, P = self.probs(text)
        return read_from_probs(P)

    def reply_probs(self, text: str):
        """cae3: the cortex's next-token distribution (vocab,) after 'User: <text>\n\nAssistant:' from the birth base."""
        ids = self.cx.pipe.encode("User: " + text + REPLY_FRAME)
        with torch.no_grad():
            lg, _ = self.cx.model.forward(ids, copy.deepcopy(self.base))
        return torch.softmax(lg.float().reshape(-1), -1).cpu()

    def read2(self, text: str) -> dict:
        """cae2 per-turn record. A typed trailing '?' needs no read (decision 'ask', typed True)."""
        if text.strip().endswith("?"):
            return {"s": None, "pos": -1, "decision": "ask", "typed": True}
        r = self.read(text)
        r["decision"] = decide2(text, r["s"])
        r["typed"] = False
        return r


def _read3(self, text: str) -> dict:
    """cae3 per-turn record: the cae2 read, plus (only when cae2 reads TELL) the reply-expectation read r3."""
    r = self.read2(text)
    r["r3"] = None
    if r["decision"] == "tell":
        a = ack()
        r["r3"] = round(reply_surprise(self.reply_probs(text), a["ack_ids"]), 4)
        r["decision"] = decide3(text, r["s"], r["r3"], a["theta3"])
    return r


ActReader.read3 = _read3


def read_from_probs(P: torch.Tensor) -> dict:
    T = P.shape[0]
    c = P.sum(1)
    q = P[:, 0] / (P[:, :3].sum(1) + 1e-12)
    cand = {t for t in range(T) if float(c[t]) >= CLOSE} | {T - 1, max(T - 2, 0)}
    pos = max(sorted(cand), key=lambda t: float(q[t]))
    s = float(q[pos])
    return {"s": round(s, 4), "pos": int(pos), "decision": decide(s), "last": float(q[T - 1]),
            "prod": float(1.0 - torch.prod(1.0 - P[:, 0]))}
