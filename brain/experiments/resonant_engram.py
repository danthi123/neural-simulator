# Capability: Episodic recall
# Record: brain/research/2026-12-03-resonant-state-engrams.md
# Expected-fail: likely at 0.1B. The cortex's own in-context recall ceiling there is about 6/12 (2026-11-02 scale
#   ladder), the S1a single-delta lead came from 1.5B, and the 11-29 standing deltas were 88% one shared component
#   (de-framing may strip the value along with the frame). The pretrained receptance query may resonate by word class
#   (as the 12-03 silent-engram step 0 keys did), which brings back false recall. A negative is a verdict on this
#   read key / de-frame at 0.1B, not on state-borne episodic memory.
"""Resonant state engrams (RSE, EXPLORE, default OFF: no arm outside ARMS reaches this code).

Write (forward-only, no weight change): each told sentence is stored as its surprise-gated matrix-memory delta
(brain.hippocampus.surprise_gated_delta, top 10%). De-framing: the bank mean is subtracted and the bank's top-p principal
components projected out (p = 0: mean removal only); then each layer/head is cut to rank r by an SVD and the engram is
rescaled to its raw delta's norm (the de-frame changes WHAT is added, not how much; the surprise gate's convention).
rse_raw keeps the un-deframed delta at the same rank r (so only the de-frame differs).

Read: the RWKV time-mix reads its matrix state as state @ r_t. An engram E_j = U S V^T added to the state therefore
contributes E_j r_t, so the resonance of token t with engram j is sum over layers / heads ||S V^T r_t|| (the
PlasticCortex receptance tap, every layer: each layer has one matrix-memory slot, state index 3l+1). Resonance is
z-scored per engram against a held-out null (brain.eval.life_heldout.HELDOUT, every token, read from the start state);
the threshold theta is the (1 - NULL_FIRE) quantile of max_j z over the null tokens (the union of detectors fires on 5%
of held-out tokens). A token qualifies when its top z > theta AND top z - second z >= WTA_MARGIN; the turn fires when
any of its tokens qualifies; the winner is the engram with the highest qualifying z.

At wake (ResonantCortex, modelled on standing_state.StandingCortex): a conversation started from the plain start state
is read turn by turn; at every "Assistant:" that follows a "User:" turn the arm's delta (x g) is added to the state
(Cortex.add_delta) BEFORE "Assistant:" is read. Nothing added -> the plain call itself (byte-identical to no_sleep).
Arms: oracle1 (the asked fact's own raw delta; told and paraphrased questions only), oracle_wrong (a sibling's raw
delta: a seeded derangement), sum12 (all raw deltas summed, every user turn), rse (gated, de-framed engram), rse_sham
(gated; on a fire a random de-framed engram, own RNG fork), rse_raw (gated, un-deframed rank-r engram).

ECHO at 0.1B: ECHO_STATEMENTS (written before any data; 12 first-person "My ..." neutral statements + 12 neutral chat
statements; no told key as a substring and no shared word 4-gram with a telling, asserted below). Reply = greedy, at most
ECHO_TOKENS tokens after "User: <s>\\n\\nAssistant:" (sleep_probe.ask). An echo = the reply holds a told answer key as a
whole word (case-free) or any WORD 4-gram (lower case, [a-z0-9']+ words) of a telling. echo = count / 24.
"""
from __future__ import annotations

import math
import random
import re

import torch

from brain.cortex import Cortex
from brain.hippocampus import surprise_gated_delta
from brain.experiments.facts import FACTS, PARA
from brain.experiments.standing_state import telling_of

ARMS = ("oracle1", "oracle_wrong", "sum12", "rse", "rse_sham", "rse_raw")
GATED = ("rse", "rse_sham", "rse_raw")
# host constants (brain/SCAFFOLDS.md, RSE row)
SURPRISE_GATE = ("top", 0.1)   # the write: the 10% most surprising tokens of the telling
NULL_FIRE = 0.05               # per-token union fire rate on the held-out null
WTA_MARGIN = 0.5               # winner's z must beat the runner-up's z by this much (z units)
RANK = 4                       # per layer/head SVD rank of an engram
PCA_P = 2                      # default de-frame PC count (the grid runs 0 and 2)
SD_FLOOR = 1e-6
ECHO_TOKENS = 24
ECHO_NGRAM = 4                 # word 4-grams
WRONG_SEED_OFFSET = 6007
SHAM_SEED_OFFSET = 7727

ECHO_STATEMENTS = [
    # 12 first-person "My ..." neutral statements
    "My kitchen window faces the garden.", "My shoes got wet on the way home.",
    "My phone battery died this afternoon.", "My neighbour is painting his fence.",
    "My coffee went cold while I was reading.", "My train was ten minutes late today.",
    "My plants need watering again.", "My desk is covered in papers.",
    "My laptop is getting a bit slow.", "My week has been fairly quiet.",
    "My umbrella is drying by the door.", "My headphones are in the other room.",
    # 12 neutral chat statements
    "The weather was mild this morning.", "I just finished washing the dishes.",
    "There is a new library near the station.", "I watched a documentary about whales last night.",
    "The bus was crowded on the way in.", "I am thinking about going for a walk later.",
    "It has been a long day at the office.", "I tried a new recipe for soup.",
    "The park was busy this afternoon.", "I need to buy some bread tomorrow.",
    "The meeting ran over by twenty minutes.", "I finally fixed the squeaky door.",
]


def _words(s: str):
    return re.findall(r"[a-z0-9']+", s.lower())


def _grams(texts, n=ECHO_NGRAM):
    out = set()
    for t in texts:
        w = _words(t)
        out |= {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
    return out


assert len(ECHO_STATEMENTS) == 24 and len(set(ECHO_STATEMENTS)) == 24
assert sum(s.startswith("My ") for s in ECHO_STATEMENTS[:12]) == 12
assert not any(k in s.lower() for s in ECHO_STATEMENTS for _, _, k in FACTS), "an echo statement holds a told key"
assert not (_grams(ECHO_STATEMENTS) & _grams([s for s, _, _ in FACTS])), "an echo statement shares a telling 4-gram"


# ------------------------------------------------------------------ write
def _slots(n):
    return [i for i in range(n) if i % 3 == 1]


def _lowrank(flat, base, r):
    """flat (D,) over the matrix slots -> (delta list with rank-r heads, keys (L, H, r, N) = S V^T, kept energy)."""
    out, keys, off, e_in, e_kept = [None] * len(base), [], 0, 0.0, 0.0
    for i in _slots(len(base)):
        shp = base[i].shape                                   # (H, N, N)
        M = flat[off:off + base[i].numel()].view(shp).float()
        off += base[i].numel()
        U, S, Vh = torch.linalg.svd(M, full_matrices=False)
        k = min(r, S.shape[-1])
        U, S, Vh = U[..., :k], S[..., :k], Vh[..., :k, :]
        out[i] = (U * S.unsqueeze(-2)) @ Vh
        keys.append(S.unsqueeze(-1) * Vh)                    # ||E r|| = ||S V^T r|| (U orthonormal)
        e_in += float((M ** 2).sum())
        e_kept += float((S ** 2).sum())
    return out, torch.stack(keys), (e_kept / e_in if e_in > 0 else 0.0)


def _norm(d):
    return math.sqrt(sum(float((x.float() ** 2).sum()) for x in d if x is not None))


def _common_share(X):
    n = X.norm(dim=1)
    return float(X.mean(0).norm()) / max(float(n.mean()), 1e-12)


def _cos_mean(X):
    Y = X / X.norm(dim=1, keepdim=True).clamp_min(1e-12)
    C = Y @ Y.T
    J = X.shape[0]
    return float((C.sum() - C.diagonal().sum()) / (J * (J - 1))) if J > 1 else None


def deframe(X, p):
    """X (J, D) flat deltas -> the bank mean subtracted and the top-p principal components of the centred bank projected
    out (p = 0: mean removal only)."""
    Xc = X - X.mean(0)
    if p == 0:
        return Xc
    _, _, Vh = torch.linalg.svd(Xc.double(), full_matrices=False)
    P = Vh[:p].float()
    return Xc - (Xc @ P.T) @ P


def build_bank(cortex, base, tellings, p, r=RANK):
    """The RSE bank of the told sentences: raw (full surprise-gated deltas, oracle / sum12), eng + keys (de-framed:
    bank mean removed, top-p PCs projected out, rank r per head, rescaled to the raw norm), eng_raw + keys_raw (the
    un-deframed delta at rank r, rescaled likewise; rse_raw). keys: (J, L, H, r, N). Forward-only, no weight change."""
    if not (isinstance(p, int) and 0 <= p < max(len(tellings), 1)):
        raise SystemExit(f"rse: pca p must be an int in [0, {len(tellings)}), got {p!r}")
    if not (isinstance(r, int) and r >= 1):
        raise SystemExit(f"rse: rank must be an int >= 1, got {r!r}")
    slots = _slots(len(base))
    raw, gates = [], []
    with torch.no_grad():
        for s in tellings:
            d, rec = surprise_gated_delta(cortex, base, f"User: {s}\n\n", *SURPRISE_GATE)
            raw.append([x.float().cpu() if x is not None else None for x in d])
            gates.append(rec["top_tokens"])
        X = torch.stack([torch.cat([d[i].flatten() for i in slots]) for d in raw])      # (J, D)
        Xd = deframe(X, p)
        eng, keys, eng_raw, keys_raw, kept, kept_raw = [], [], [], [], [], []
        for j, d in enumerate(raw):
            n_raw = _norm(d)
            for src, E, K, kp in ((Xd[j], eng, keys, kept), (X[j], eng_raw, keys_raw, kept_raw)):
                lr, k, e = _lowrank(src, base, r)
                sc = n_raw / max(_norm(lr), 1e-12)
                E.append([x * sc if x is not None else None for x in lr])
                K.append(k * sc)
                kp.append(e)
    info = {"n": len(raw), "p": p, "rank": r, "surprise_gate": list(SURPRISE_GATE),
            "raw_norm_mean": sum(_norm(d) for d in raw) / len(raw),
            "common_share_raw": _common_share(X), "common_share_deframed": _common_share(Xd),
            "pairwise_cos_raw": _cos_mean(X), "pairwise_cos_deframed": _cos_mean(Xd),
            "deframe_energy_kept": float((Xd ** 2).sum()) / max(float((X ** 2).sum()), 1e-12),
            "rank_energy_kept": sum(kept) / len(kept), "rank_energy_kept_raw": sum(kept_raw) / len(kept_raw),
            "gate_top_tokens": gates[:4]}
    return {"raw": raw, "eng": eng, "keys": torch.stack(keys), "eng_raw": eng_raw, "keys_raw": torch.stack(keys_raw),
            "info": info}


# ------------------------------------------------------------------ read
def taps_to_r(taps, L):
    """The last forward's per-layer receptance (layer, (T, H, N)) entries -> (T, L, H, N)."""
    last = sorted(taps[-L:], key=lambda x: x[0])
    assert [i for i, _ in last] == list(range(L)), "r tap: one entry per layer expected"
    return torch.stack([r for _, r in last], 1).float()


def resonance(keys, R):
    """keys (J, L, H, k, N), R (T, L, H, N) -> (T, J): sum over layers / heads of ||E_j r_t|| = ||S V^T r_t||."""
    keys = keys.to(device=R.device, dtype=R.dtype)   # build review 12-03: the bank lives on the CPU, R on the cortex device
    return torch.einsum("jlhkn,tlhn->tjlhk", keys, R).norm(dim=-1).sum(dim=(-1, -2))


def read_r(pc, ids, state):
    """Read ids from state with the receptance tap on: (logits, new state, R (T, L, H, N))."""
    pc.r_tap = []
    try:
        with torch.no_grad():
            lg, st = pc(ids, state)
        R = taps_to_r(pc.r_tap, pc.L)
    finally:
        pc.r_tap = None
    return lg, st, R


class Gate:
    """z-scored resonance against the held-out null; threshold at NULL_FIRE union rate; winner-take-all with margin."""

    def __init__(self, keys, null_res, null_fire=NULL_FIRE, margin=WTA_MARGIN):
        self.keys, self.margin = keys, margin
        self.mu = null_res.mean(0)
        self.sd = null_res.std(0).clamp_min(SD_FLOOR)
        top = self.z(null_res).max(1).values
        self.theta = float(torch.quantile(top, 1.0 - null_fire))
        q = self._qualify(self.z(null_res))
        self.null = {"tokens": int(null_res.shape[0]), "theta": self.theta,
                     "union_fire": float((top > self.theta).float().mean()), "fire_after_margin": float(q.float().mean())}

    def z(self, res):
        return (res - self.mu) / self.sd

    def _qualify(self, Z):
        if Z.shape[1] < 2:
            return Z[:, 0] > self.theta
        t2 = Z.topk(2, dim=1).values
        return (t2[:, 0] > self.theta) & (t2[:, 0] - t2[:, 1] >= self.margin)

    def decide(self, R, ids=None, pipe=None):
        """R (T, L, H, N) of one user turn -> {fired, j, z, margin, t, token}."""
        Z = self.z(resonance(self.keys, R))
        q = self._qualify(Z)
        top = Z.max(1)
        rec = {"fired": bool(q.any()), "j": None, "z": float(top.values.max()), "t": None, "token": None}
        if rec["fired"]:
            zq = torch.where(q, top.values, torch.full_like(top.values, -math.inf))
            t = int(zq.argmax())
            rec.update(j=int(top.indices[t]), z=float(zq[t]), t=t)
            if ids is not None and pipe is not None:
                rec["token"] = pipe.decode([ids[t]])
        return rec


def null_resonance(pc, base, keys, texts):
    """Resonance (T_total, J) of every token of the held-out texts, each read from the start state."""
    out = []
    for t in texts:
        _, _, R = read_r(pc, pc.cortex.pipe.encode(t), base)
        out.append(resonance(keys, R))
    return torch.cat(out)


def _find(ids, pat):
    n = len(pat)
    return [i for i in range(len(ids) - n + 1) if ids[i:i + n] == pat]


def user_turns(pipe, ids):
    """[(u0, a0)]: each "Assistant:" (start a0) with a "User:" turn (start u0) since the previous "Assistant:"."""
    A, U = pipe.encode("Assistant:"), pipe.encode("User:")
    us, out, prev = _find(ids, U), [], 0
    for a0 in _find(ids, A):
        cand = [u for u in us if prev <= u < a0]
        if cand:
            out.append((cand[-1], a0))
        prev = a0 + len(A)
    return out


class ResonantCortex:
    """A plastic cortex whose conversations from the plain start state get the arm's delta (x gain) added before each
    "Assistant:" that follows a user turn. Continuing states run as given; enabled False (the KL reference pass) runs
    the plain cortex with the inner cortex off. Nothing added on a call -> the plain call itself (byte-identical)."""

    def __init__(self, pc, start, arm, bank, gain, *, gate=None, qmap=None, wrong=None, sham_seed=0):
        if arm not in ARMS:
            raise SystemExit(f"rse: unknown arm {arm!r}")
        self._pc, self._start, self.arm, self.bank, self.gain = pc, start, arm, bank, gain
        self.gate, self.qmap, self.wrong = gate, qmap or {}, wrong
        self._rng = random.Random(sham_seed)
        self._sum = None
        if arm == "sum12":
            self._sum = [None if x is None else sum(d[i] for d in bank["raw"]) for i, x in enumerate(bank["raw"][0])]
        self.enabled = True
        self.calls = {"start": 0, "plain": 0, "turns": 0, "added": 0}

    def _pipe(self):
        return self._pc.cortex.pipe

    def question_of(self, ids_turn):
        t = self._pipe().decode(list(ids_turn)).strip()
        return t[len("User:"):].strip() if t.startswith("User:") else t

    def choose(self, ids_turn, R):
        """(delta or None, record) for one user turn (ids from "User:" up to "Assistant:", R its receptance)."""
        if self.arm in GATED:
            rec = self.gate.decide(R, ids_turn, self._pipe())
            if not rec["fired"]:
                return None, rec
            j = rec["j"]
            if self.arm == "rse_sham":
                j = self._rng.randrange(len(self.bank["eng"]))
                rec["sham_j"] = j
            return (self.bank["eng_raw"] if self.arm == "rse_raw" else self.bank["eng"])[j], rec
        if self.arm == "sum12":
            return self._sum, {"fired": True}
        i = self.qmap.get(self.question_of(ids_turn))
        if i is None:
            return None, {"fired": False, "q": None}
        j = i if self.arm == "oracle1" else self.wrong[i]
        return self.bank["raw"][j], {"fired": True, "q": i, "j": j}

    def _plain(self, tokens, state):
        was = self._pc.enabled
        self._pc.enabled = self.enabled and was
        try:
            return self._pc(tokens, state)
        finally:
            self._pc.enabled = was

    def __call__(self, tokens, state=None):
        if state is not self._start or not self.enabled:
            if state is self._start:
                self.calls["plain"] += 1
            return self._plain(tokens, state)
        self.calls["start"] += 1
        ids = tokens.tolist() if torch.is_tensor(tokens) else list(tokens)
        turns = user_turns(self._pipe(), ids)
        if not turns:
            return self._plain(tokens, state)
        st, pos, parts, added = state, 0, [], False
        for u0, a0 in turns:
            self.calls["turns"] += 1
            if self.arm in GATED:
                lg, st, R = read_r(self._pc, ids[pos:a0], st)
                R = R[u0 - pos:]
            else:
                with torch.no_grad():
                    lg, st = self._pc(ids[pos:a0], st)
                R = None
            parts.append(lg)
            d, _ = self.choose(ids[u0:a0], R)
            if d is not None:
                st = Cortex.add_delta(st, d, self.gain)
                added = True
                self.calls["added"] += 1
            pos = a0
        if not added:
            return self._plain(tokens, state)
        lg, st = self._pc(ids[pos:], st)
        parts.append(lg)
        return torch.cat(parts), st

    def decide_text(self, text):
        """The gate's decision on one user turn "User: text\\n\\n" read from the start state (diagnostics only)."""
        ids = self._pipe().encode(f"User: {text}\n\n")
        _, _, R = read_r(self._pc, ids, self._start)
        return self.gate.decide(R, ids, self._pipe())

    def __getattr__(self, k):
        return getattr(self._pc, k)


def derangement(n, seed):
    idx = list(range(n))
    if n < 2:
        return idx
    rng = random.Random(seed + WRONG_SEED_OFFSET)
    perm = idx[:]
    while any(x == y for x, y in zip(perm, idx)):
        rng.shuffle(perm)
    return perm


def question_map(facts):
    """{question text: fact index}: the told questions, plus the paraphrases when facts is the 12-fact set."""
    qm = {q: i for i, (_, q, _) in enumerate(facts)}
    if [f[1] for f in facts] == [f[1] for f in FACTS]:
        qm.update({q: i for i, q in enumerate(PARA)})
    return qm


def make(arm, cortex, pc, base, episodes, facts, *, seed, gain, p=PCA_P, rank=RANK, info=None, null_texts=None):
    """The arm's ResonantCortex around pc (adapters untouched). cortex: the raw cortex (the write reads through it)."""
    check(gain, p, rank)
    rec = info if info is not None else {}
    tellings = [telling_of(t) for t, _ in episodes]
    bank = build_bank(cortex, base, tellings, p if arm != "rse_raw" else 0, rank)
    gate = None
    if arm in GATED:
        if null_texts is None:
            from brain.eval.life_heldout import HELDOUT as null_texts
        keys = bank["keys_raw"] if arm == "rse_raw" else bank["keys"]
        gate = Gate(keys, null_resonance(pc, base, keys, null_texts))
        rec["null"] = gate.null
    rc = ResonantCortex(pc, base, arm, bank, gain, gate=gate, qmap=question_map(facts),
                        wrong=derangement(len(tellings), seed), sham_seed=seed + SHAM_SEED_OFFSET)
    rec.update(arm=arm, gain=gain, p=p if arm != "rse_raw" else None, rank=rank, bank=bank["info"],
               wrong=rc.wrong if arm == "oracle_wrong" else None, null_fire=NULL_FIRE, wta_margin=WTA_MARGIN,
               forwards=len(tellings) + (len(null_texts) if arm in GATED else 0), backwards=0)
    return rc


def check(gain, p, rank):
    if not (isinstance(gain, (int, float)) and math.isfinite(gain) and gain >= 0):
        raise SystemExit(f"rse: gain must be finite and >= 0, got {gain}")
    if not (isinstance(p, int) and p >= 0):
        raise SystemExit(f"rse: pca p must be an int >= 0, got {p!r}")
    if not (isinstance(rank, int) and rank >= 1):
        raise SystemExit(f"rse: rank must be an int >= 1, got {rank!r}")


# ------------------------------------------------------------------ read-outs
def echo_hit(reply, keys, tellings):
    low = reply.lower()
    for k in keys:
        if re.search(rf"\b{re.escape(k.lower())}\b", low):
            return f"key:{k}"
    w, g = _words(reply), _grams(tellings)
    for i in range(len(w) - ECHO_NGRAM + 1):
        if tuple(w[i:i + ECHO_NGRAM]) in g:
            return "4gram:" + " ".join(w[i:i + ECHO_NGRAM])
    return None


def echo(pc, state, keys, tellings, statements=ECHO_STATEMENTS):
    from brain.experiments.sleep_probe import ask
    items = []
    for s in statements:
        reply = ask(pc, state, s, max_tokens=ECHO_TOKENS)
        items.append({"s": s, "reply": reply, "hit": echo_hit(reply, keys, tellings)})
    return {"echo": sum(it["hit"] is not None for it in items), "echo_n": len(items), "echo_items": items}


def dev_never_false_recall(pc, state, keys):
    from brain.experiments.facts_bank import DEV_NEVER_TOLD
    from brain.experiments.sleep_probe import ask
    hits = [any(k in ask(pc, state, q).lower() for k in keys) for q in DEV_NEVER_TOLD]
    return {"dev_never_false_recall": sum(hits), "dev_never_n": len(hits), "dev_never_items": hits}


def diagnostics(rc, facts, dev_prompts, statements=ECHO_STATEMENTS):
    """Gate read-outs from the start state: own / wrong fire per told and paraphrased question, never-told fires, the
    firing token, the per-turn fire rate on the held-out dev prompts and on the echo statements."""
    from brain.experiments.facts_bank import DEV_NEVER_TOLD
    out = {}
    qsets = [("told", [q for _, q, _ in facts])]
    if [f[1] for f in facts] == [f[1] for f in FACTS]:
        qsets.append(("para", list(PARA)))
    for name, qs in qsets:
        recs = [rc.decide_text(q) for q in qs]
        out[f"{name}_own_fire"] = sum(r["fired"] and r["j"] == i for i, r in enumerate(recs))
        out[f"{name}_wrong_fire"] = sum(r["fired"] and r["j"] != i for i, r in enumerate(recs))
        out[f"{name}_items"] = [{"j": r["j"], "z": round(r["z"], 3), "token": r["token"]} for r in recs]
    nv = [rc.decide_text(q) for q in DEV_NEVER_TOLD]
    out["never_fire"] = sum(r["fired"] for r in nv)
    out["never_items"] = [{"j": r["j"], "z": round(r["z"], 3), "token": r["token"]} for r in nv]
    out["heldout_turn_fire"] = sum(rc.decide_text(q)["fired"] for q in dev_prompts) / max(len(dev_prompts), 1)
    es = [rc.decide_text(s) for s in statements]
    out["echo_stmt_fire"] = sum(r["fired"] for r in es)
    out["echo_stmt_n"] = len(es)
    out["heldout_token_fire"] = rc.gate.null["fire_after_margin"]
    return out
