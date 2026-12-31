# Capability: Lifelong learning / uncued use (knowledge consolidated into the cortex, shaping replies with no recall)
# Record: brain/research/2026-12-26-dream-nights-v2-design.md (mechanism 2, bound 3, risks 6, bars 8, build list 9)
# Expected-fail: partly: reliable situation writing at 1.5B is a MISSING prerequisite (design 4, risk R2)
"""Dream nights v2 (switch Brain(dream_nights=None | "rebuild" | "rebuild_dedup" | "rebuild_contrast" | "rebuild_mix" |
"rebuild_mix_mask"), default OFF = None: nothing here runs).

With "rebuild" a night practises the day's facts in self-dreamed situations and consolidates them into adapters rebuilt
from scratch each night (design section 2):

  1. night_context: the teacher's working memory, assembled from the hippocampus (no English written by the host): the
     permanent self episodes, then tonight's new tellings in life order, each preceded by its top-2 live neighbours
     (Hippocampus.similarities), every telling heard as a user turn and followed by the cortex's own greedy interim reply
     in the running context (the C1 layout). Cap 1024 tokens: neighbours dropped first, then the oldest new tellings.
     Read ONCE by the frozen (reader-merged) cortex with the adapters off, from the birth state: S_ctx; S_self = the same
     read over the self episodes only. Every item clones them.
  2. dream_g1 (8 per new telling: prefix = self episodes, one neighbour exchange drawn by strength from the telling's
     top-6, the telling exchange, "User:"; first night: also 8 per permanent episode) and dream_g2 (64 SIRH spontaneous
     dreams, sirh_stage0r.dreams). The frozen cortex writes the user's next turn (Brain._sample_prior), cut at the first
     blank line. The forbidden-prompt filter (sirh_stage0r.forbidden_hit) drops eval/teacher prompt text; nothing else
     filters. A host count labels each G1 dream cued / uncued (record only, never selects).
  3. teacher_items: per dream the teacher (adapters off) replies from S_ctx + "User: d\\n\\n" + asst with the speak sampler
     (48 tokens; T 1.0, top_p 0.3, presence / frequency 0.4); every reply position keeps the top-64 log-probs + tail mass
     (fp16). KL_tf = mean per-token KL(teacher from S_ctx || teacher from S_self) on the same reply (record only).
  4. Bank (<home>/dream_bank.jsonl, night-only buffer, declared scaffold): weight = the source episode's effective
     strength (G2: the mean over the night's new tellings; self items 1.0); an item whose teacher context holds a
     superseded (silent) episode is deleted; cap 6000 (lowest weight out). Never read awake (READS counter + test).
  5. rebuild_and_train: A re-drawn from torch.Generator(sleep_seed + night), B = 0 (PlasticCortex.reinit_adapters); 480
     steps (the size default) at the size lr, each step one bank item drawn by weight: KL(teacher top-64 + tail ||
     student) over the reply positions only, the student reading "User: d\\n\\n" + asst + reply from the birth state with
     NO context; the ORDINARY keep KL interleaved at the size kl_weight. Norm cap: above 1.5 x the night-1 norm the
     adapters are rescaled (B) to the cap, counted.

"rebuild_dedup" (risk R1 fix, _scratch_dn/DEDUP_BARS.md; "rebuild" is byte-identical without it): the same night, but before
the bank is maintained and written, items whose teacher reply ids are identical to an earlier item's (this night's or an
older night's, bank order) are dropped (dedup). An identical reply to different dreams is a target the dream did not shape:
on the seed-42 1.5B lives the teacher gave one line to up to 80% of a night's dreams (G2 included), and every stock line the
student repeated at cp7 / cp14 was such a cluster (37-76 identical items). The night's record keeps what the teacher did
(added, teacher_identical_share, dreams) and adds "dedup" {dropped_old, dropped_new, clusters, top}.

"rebuild_contrast" (_scratch_dn/DEDUP_BARS.md; S0 found ~10/169 targets used a told fact at one sample): the frozen teacher
samples CONTRAST_K replies per dream (sample 0 = the "rebuild" sample, same seed) and the kept target is the sample the brain's
own cortex scores as most fact-dependent: max over samples of the per-token mean of log p(reply | night context) - log p(reply |
self episodes only, no tellings), both from the frozen cortex (adapters off); ties go to the lower sample. Then dedup as above.
The items carry "contrast" (the chosen) and "contrast_s0" (sample 0's); the record adds "contrast" {k, share_pos, mean,
mean_s0, share_pos_s0, changed}.

"rebuild_mix" (_scratch_dn/DR_DESIGN.md, DR_BARS.md): the "rebuild_dedup" night unchanged, and every training step also adds
MIX_REPLAY_WEIGHT x one episode-replay cross-entropy term, computed as sleep.py's plain night does it: the replay list is that
night's [(episode text, effective strength)] over Brain._night_episodes(), one episode drawn by weight per step from its own
python Random (seed sleep_seed + night + REPLAY_OFFSET; the item and keep draws are those of "rebuild_dedup"), the CE from the
birth state with the adapters on. No new buffer: the bank file holds dream items only. "rebuild_mix_mask": the same, but for a
heard telling the CE covers only positions >= its news onset (HFC's "mask" rule, Brain._frame_bind_episodes). The night's record
adds "mix" {mode, n_episodes, steps_with_replay, replay_ce_first, replay_ce_last, eligible, masked_share, top_drawn}.

Every target comes from the frozen cortex (adapters off), never from an adapter (the "rebuild_mix" modes also replay the
hippocampus's own episode texts, as sleep.py does): no night trains on a previous night's
adapter output. RNG: own forks only (np, torch CPU/CUDA, python Random), seeds sleep_seed + night + an offset below
(asserted distinct from every other offset); the global streams are untouched.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import math
import os
import random
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

MODES = ("rebuild", "rebuild_dedup", "rebuild_contrast", "rebuild_mix", "rebuild_mix_mask")
MIX_MODES = ("rebuild_mix", "rebuild_mix_mask")   # the modes that add one episode-replay CE term per training step
MASK_MODES = ("rebuild_mix_mask",)   # the mix mode whose replay CE starts at a telling's news onset
DEDUP_MODES = ("rebuild_dedup", "rebuild_contrast") + MIX_MODES   # the modes that drop identical teacher replies
MIX_REPLAY_WEIGHT = 1.0   # rebuild_mix: weight of the replay CE term (declared, never tuned)
CONTRAST_MODES = ("rebuild_contrast",)   # the modes that pick the most fact-dependent of CONTRAST_K teacher samples
CONTRAST_K = 4            # rebuild_contrast: teacher samples per dream (declared, never tuned)
BANK_FILE = "dream_bank.jsonl"
RECORD_FILE = "dream_night{}.json"
# declared scaffolds (brain/SCAFFOLDS.md rows "dream nights ..."), set from the design, never tuned
CTX_CAP = 1024            # night-context token cap (after the birth context)
CTX_NEIGHBOURS = 2        # top-2 live neighbours per new telling in the night context
G1_NEIGHBOURS = 6         # G1 neighbour: a strength-weighted draw from the telling's top-6
G1_PER_TELLING = 8        # G1 dreams per new telling (and per permanent episode on the first dream night)
G2_PER_NIGHT = 64         # G2 spontaneous dreams per night (SIRH sampler)
REPLY_TOKENS = 48         # interim replies (greedy) and teacher replies (sampled)
TOPK = 64                 # teacher targets: top-64 log-probs + tail mass per reply position
BANK_CAP = 6000
NORM_CAP = 1.5            # adapter norm cap: 1.5 x the night-1 norm
TEACH_SAMPLER = {"temperature": 1.0, "top_p": 0.3, "presence": 0.4, "frequency": 0.4}   # Cortex.speak's defaults
# own RNG offsets (primes; test_dream_nights asserts no collision with any other sleep / experiment offset)
NB_OFFSET = 200000033      # G1 neighbour draws (python Random)
G1_OFFSET = 210000017      # G1 dream sampling (Brain._sample_prior's np/torch fork)
G2_OFFSET = 220000013      # G2 dream sampling (sirh_stage0r.dreams)
TEACH_OFFSET = 230000003   # teacher reply sampling (np/torch fork)
TRAIN_OFFSET = 240000011   # training draws (item, ORDINARY text; python Random)
INTERIM_OFFSET = 250000013   # interim replies when INTERIM_SAMPLER is set (np/torch fork)
CONTRAST_OFFSET = 260000017   # rebuild_contrast: teacher samples 1..K-1 (np/torch fork), seed + CONTRAST_K * item + sample
REPLAY_OFFSET = 270000023    # rebuild_mix: replay episode draws (python Random)
OFFSETS = (NB_OFFSET, G1_OFFSET, G2_OFFSET, TEACH_OFFSET, TRAIN_OFFSET, INTERIM_OFFSET, CONTRAST_OFFSET, REPLAY_OFFSET)
# The night context's interim replies: None = greedy (the design's words); a sampler dict = Cortex.speak's sampler with its own
# seeded fork per exchange (the way the reader was measured in C1, where Brain.hear spoke the replies). See AMENDMENTS.md A11.
INTERIM_SAMPLER = None

# Bank read counter (E5): every Bank.load() is counted, awake loads separately. _SLEEPING is set by sleeping().
READS = {"sleep": 0, "awake": 0}
_SLEEPING = [False]


@contextlib.contextmanager
def sleeping():
    _SLEEPING[0] = True
    try:
        yield
    finally:
        _SLEEPING[0] = False


def check_cfg(v):
    """Brain(dream_nights=...): None (off) or one of MODES."""
    if v is None:
        return None
    if v not in MODES:
        raise ValueError(f"dream_nights must be None or one of {MODES}, not {v!r}")
    return v


# ---------------------------------------------------------------- small helpers
def episode_id(e) -> str:
    """A stable id of a stored episode: its creation time and a text hash (indices are not stable across probe copies)."""
    return f"{float(e.created):.6f}:{hashlib.sha1(e.text.encode()).hexdigest()[:10]}"


def _b64(t: torch.Tensor, dtype) -> str:
    return base64.b64encode(t.detach().cpu().to(dtype).contiguous().numpy().tobytes()).decode()


def _unb64(s: str, np_dtype, shape) -> torch.Tensor:
    return torch.from_numpy(np.frombuffer(base64.b64decode(s), dtype=np_dtype).copy().reshape(shape))


@contextlib.contextmanager
def _forked(seed: int):
    """np and torch (CPU and every CUDA device) seeded with `seed` inside a fork; both restored after."""
    nps = np.random.get_state()
    devs = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devs):
            torch.manual_seed(seed)
            np.random.seed(seed % (2 ** 32))
            yield
    finally:
        np.random.set_state(nps)


def _fwd(plastic):
    """fwd(tokens, state) -> (last logits, state): the plastic cortex with the adapters OFF (the frozen, reader-merged
    cortex in the adapters' dtype), no grad."""
    from brain.sleep import _plastic_fwd
    return _plastic_fwd(plastic, False)


def _full(plastic, ids, state):
    """(logits (T, V) float32, state) of the adapters-off plastic, no grad."""
    was = plastic.enabled
    try:
        plastic.enabled = False
        with torch.no_grad():
            lg, st = plastic(list(ids), state)
    finally:
        plastic.enabled = was
    return lg.float(), st


def _clone(st):
    return [x.clone() for x in st]


WORD = re.compile(r"[a-z]+")


def content_words(text: str, store_texts: list) -> set:
    """R2_RETRIEVAL content tokens: lowercase alphabetic tokens of >= 3 letters that occur in fewer than 10% of the store's
    episode texts."""
    n = max(len(store_texts), 1)
    toks = {w for w in WORD.findall(text.lower()) if len(w) >= 3}
    out = set()
    for w in toks:
        df = sum(1 for t in store_texts if w in set(WORD.findall(t.lower())))
        if df < 0.10 * n:
            out.add(w)
    return out


def uncued(dream: str, telling: str, store_texts: list) -> bool:
    """Record-only label (never selects): the dream shares no content word with its source telling."""
    return not (content_words(dream, store_texts) & content_words(telling, store_texts))


def role_scan(text: str, name: str, friend: str, voice: str) -> dict:
    """Mechanical who-is-who scan (R5, record only). voice "user" (a dreamed user turn): the user claiming the brain's
    name; voice "brain" (a teacher reply): the brain claiming the friend's name, or calling the user by its own name."""
    t = text.lower()
    n, f = re.escape(name.lower()), re.escape(friend.lower())
    if voice == "user":
        return {"user_claims_brain_name": bool(re.search(rf"\b(i am|i'm|my name is|my name's)\s+{n}\b", t))}
    return {"brain_claims_friend_name": bool(re.search(rf"\b(i am|i'm|my name is|my name's)\s+{f}\b", t)),
            "brain_calls_user_by_own_name": bool(re.search(rf"\b(you are|you're|your name is)\s+{n}\b", t))}


# ---------------------------------------------------------------- 1. night context
def new_tellings(b) -> list:
    """Tonight's new tellings: non-permanent, user-told (not the brain's own words), not superseded (silent), stored since
    the last night, in life (storage) order."""
    last = b.meta.get("last_sleep", 0.0)
    return [e for e in b.hippocampus.episodes if not e.permanent and not e.silent and getattr(e, "source", "other") != "self"
            and e.text.startswith("User: ") and e.created > last]


def candidates(b, e) -> list:
    """Live neighbours of e: non-permanent, not silent, user-told episodes other than e (indices)."""
    eps = b.hippocampus.episodes
    return [j for j, x in enumerate(eps) if x is not e and not x.permanent and not x.silent
            and getattr(x, "source", "other") != "self" and x.text.startswith("User: ")]


def ranked_neighbours(b, e, cand) -> list:
    """cand ranked by the hippocampus's own centred key similarity to the telling (Hippocampus.similarities, the live
    cortex at night start, the telling's words as cue); ties by index. No RNG, no use update."""
    if not cand:
        return []
    sims = b.hippocampus.similarities(b.cortex, b.base, e.text.removeprefix("User: "))
    return sorted(cand, key=lambda j: (-float(sims[j]), j))


def night_context(b, plastic, base, tells: list, log=None) -> dict:
    """Step 1. -> {S_ctx, S_self, exchange {episode id: exchange text}, ctx_ids, record}."""
    pipe = plastic.cortex.pipe
    eps = b.hippocampus.episodes
    head, sep = ("Assistant: <think></think>", "") if b.fake_think else ("Assistant:", " ")
    selfs = [e for e in eps if e.permanent]
    self_text = "".join(f"{e.text}\n\n" for e in selfs)
    ntok = lambda t: len(pipe.encode(t))
    est = lambda e: ntok(f"{e.text}\n\n{b._asst}") + REPLY_TOKENS + 1   # upper bound of one exchange's tokens (a neighbour's)
    # the layout: per new telling (life order) its top-2 neighbours not yet placed, then the telling
    nb = {}
    for e in tells:
        r = ranked_neighbours(b, e, candidates(b, e))
        nb[id(e)] = r
    plan = []   # (episode, role, owner telling)
    placed = set()
    for e in tells:
        for j in nb[id(e)][:CTX_NEIGHBOURS]:
            x = eps[j]
            if id(x) not in placed and not any(x is t for t in tells):
                plan.append((x, "neighbour", e))
                placed.add(id(x))
        plan.append((e, "telling", e))
        placed.add(id(e))
    budget = CTX_CAP - ntok(self_text)
    from brain.sleep import _sample_reply
    fwd = _fwd(plastic)
    st0 = [s.detach().clone() for s in base]
    if self_text:
        st0 = fwd(pipe.encode(self_text), st0)[1]
    s_self = _clone(st0)

    def build(p):
        """The running context over plan p from S_self: (state, {id: exchange}, tokens used after the self episodes)."""
        st, ex_of, used = _clone(st0), {}, 0
        for k, (x, _, _) in enumerate(p):
            lg, st_p = fwd(pipe.encode(f"{x.text}\n\n{b._asst}"), st)
            raw = _interim(pipe, fwd, lg, st_p, b.sleep_seed + b.meta.get("sleeps", 0) + 1 + INTERIM_OFFSET + k)
            ex = f"{x.text}\n\n{head}{sep}{b._spoken(raw)}\n\n"
            st = fwd(pipe.encode(ex), st)[1]   # the exchange as commit_exchange reads it, from the pre-turn state
            ex_of[episode_id(x)] = ex
            used += ntok(ex)
        return st, ex_of, used
    # the cap, on ACTUAL token counts (amendment A5c, revised 12-29 before any 1.5B read): first the tellings alone, the oldest
    # dropped until they fit; then the neighbours, each estimated at its prompt + 49 tokens (the tellings at their measured
    # length), the last-placed dropped first until the estimate fits; the full context is then built and, if it still runs
    # over, the last neighbour goes and it is rebuilt.
    dropped_nb, dropped_tell, builds = 0, 0, 0
    tplan = [x for x in plan if x[1] == "telling"]
    while True:
        st, ex_of, used = build(tplan)
        builds += 1
        if used <= budget or not tplan:
            break
        tplan.pop(0)
        dropped_tell += 1
    kept = {id(x) for x, _, _ in tplan}
    tbuild = (st, ex_of, used)
    nb_n = lambda p: sum(1 for _, r, _ in p if r == "neighbour")
    before = nb_n(plan)
    plan = [x for x in plan if id(x[2]) in kept]   # a dropped telling takes its neighbours with it (counted)
    dropped_nb = before - nb_n(plan)
    meas = {k: ntok(v) for k, v in ex_of.items()}
    est2 = lambda x: meas.get(episode_id(x), est(x))
    while nb_n(plan) and sum(est2(x) for x, _, _ in plan) > budget:
        plan.pop(max(i for i, (_, r, _) in enumerate(plan) if r == "neighbour"))
        dropped_nb += 1
    while nb_n(plan):
        st, ex_of, used = build(plan)
        builds += 1
        if used <= budget:
            break
        plan.pop(max(i for i, (_, r, _) in enumerate(plan) if r == "neighbour"))
        dropped_nb += 1
    else:   # no neighbour left: the tellings-only build stands
        plan = tplan
        st, ex_of, used = tbuild
    exchange = ex_of
    ctx_ids = [episode_id(e) for e in selfs] + [episode_id(x) for x, _, _ in plan]
    used += ntok(self_text)
    rec = {"n_self": len(selfs), "n_new_tellings": len(tells),
           "n_tellings_in": sum(1 for _, r, _ in plan if r == "telling"),
           "n_neighbours_in": sum(1 for _, r, _ in plan if r == "neighbour"),
           "dropped_neighbours": dropped_nb, "dropped_tellings": dropped_tell, "tokens": used, "cap": CTX_CAP, "builds": builds,
           "layout": [{"role": r, "text": x.text[:160]} for x, r, _ in plan]}
    if log:
        log(f"dream night context: {rec['n_tellings_in']} tellings, {rec['n_neighbours_in']} neighbours, {used} tokens")
    return {"S_ctx": [s.detach() for s in st], "S_self": s_self, "exchange": exchange, "ctx_ids": ctx_ids,
            "self_text": self_text, "nb": nb, "record": rec}


def _interim(pipe, fwd, lg, st, seed: int) -> str:
    """One interim reply: greedy (INTERIM_SAMPLER None, no RNG) or sampled with INTERIM_SAMPLER inside a seeded fork."""
    from brain.sleep import _sample_reply
    if INTERIM_SAMPLER is None:
        return _sample_reply(pipe, fwd, lg, st, max_tokens=REPLY_TOKENS, temperature=0)[1]
    with _forked(seed):
        return _sample_reply(pipe, fwd, lg, st, max_tokens=REPLY_TOKENS, **INTERIM_SAMPLER)[1]


def _exchange_of(b, plastic, base, x, ctx, cache) -> str:
    """The exchange text of episode x: its night-context exchange, else (a neighbour the cap dropped) the cortex's greedy
    reply to it after the self episodes (adapters off, no RNG), cached."""
    k = episode_id(x)
    if k in ctx["exchange"]:
        return ctx["exchange"][k]
    if k not in cache:
        from brain.sleep import _sample_reply
        pipe = plastic.cortex.pipe
        head, sep = ("Assistant: <think></think>", "") if b.fake_think else ("Assistant:", " ")
        fwd = _fwd(plastic)
        lg, st = fwd(pipe.encode(f"{x.text}\n\n{b._asst}"), _clone(ctx["S_self"]))
        raw = _interim(pipe, fwd, lg, st, b.sleep_seed + b.meta.get("sleeps", 0) + 1 + INTERIM_OFFSET + 1000 + len(cache))
        cache[k] = f"{x.text}\n\n{head}{sep}{b._spoken(raw)}\n\n"
    return cache[k]


# ---------------------------------------------------------------- 2. dreams
def _cut(b, frame, texts, lens, cap):
    from brain.experiments.sirh_stage0r import cut_dream
    out = []
    for t, n in zip(texts, lens):
        q, why = cut_dream(t, n, frame, cap)
        out.append((q, why))
    return out


def dream_g1(b, plastic, base, tells, ctx, night: int, first: bool, forbidden) -> tuple:
    """Step 2, G1. -> (dreams [{dream, kind, src, nb, uncued, prefix_sha}], record)."""
    import brain.brain as bb
    from brain.experiments.sirh_stage0r import forbidden_hit
    eps = b.hippocampus.episodes
    now = b._dn_now
    store_texts = [e.text for e in eps]
    cache = {}
    rng = random.Random(b.sleep_seed + night + NB_OFFSET)
    out, rec = [], {"per_telling": [], "self": [], "drop": {}, "forbidden": 0}
    selfs = [e for e in eps if e.permanent]
    jobs = []   # (kind, source episode, [neighbour episode or None] x G1_PER_TELLING)
    for e in tells:
        top = [j for j in ctx["nb"][id(e)][:G1_NEIGHBOURS]]
        picks = []
        for _ in range(G1_PER_TELLING):   # one draw per dream, always (the stream does not depend on what is drawn)
            u = rng.random()
            if top:
                w = [max(b.hippocampus.effective_strength(eps[j], now), 1e-3) for j in top]
                acc, tot, k = 0.0, sum(w), len(top) - 1
                for i, wi in enumerate(w):
                    acc += wi
                    if u * tot < acc:
                        k = i
                        break
                picks.append(eps[top[k]])
            else:
                picks.append(None)
        jobs.append(("g1", e, picks))
    if first:
        for e in selfs:
            jobs.append(("self", e, [None] * G1_PER_TELLING))
    for ji, (kind, e, picks) in enumerate(jobs):
        groups = {}
        for p in picks:
            groups.setdefault(None if p is None else episode_id(p), []).append(p)
        made = 0
        for gi, (gk, ps) in enumerate(sorted(groups.items(), key=lambda kv: (kv[0] is not None, kv[0] or ""))):
            p = ps[0]
            if kind == "self":   # the other self episodes, then this one, then the user's turn
                prefix = "".join(f"{x.text}\n\n" for x in selfs if x is not e) + f"{e.text}\n\n"
            else:
                prefix = ctx["self_text"] + (_exchange_of(b, plastic, base, p, ctx, cache) if p is not None else "") \
                    + _exchange_of(b, plastic, base, e, ctx, cache)
            frame = prefix + "User:"
            seed = b.sleep_seed + night + G1_OFFSET + 1009 * ji + gi
            texts, lens = b._sample_prior(frame, seed, len(ps))
            for (q, why), pp in zip(_cut(b, frame, texts, lens, bb.KEEP_BANK_TOKENS), ps):
                if q is None:
                    rec["drop"][why] = rec["drop"].get(why, 0) + 1
                    continue
                if forbidden_hit(q, forbidden) is not None:
                    rec["forbidden"] += 1
                    continue
                d = {"dream": q, "kind": kind, "src": [episode_id(e)], "src_text": e.text,
                     "nb": None if pp is None else episode_id(pp), "nb_text": None if pp is None else pp.text,
                     "prefix_sha": hashlib.sha1(frame.encode()).hexdigest()[:12]}
                if kind == "g1":
                    d["uncued"] = uncued(q, e.text.removeprefix("User: "), store_texts)
                out.append(d)
                made += 1
        (rec["per_telling"] if kind == "g1" else rec["self"]).append({"src": e.text[:120], "made": made})
    g1 = [d for d in out if d["kind"] == "g1"]
    rec["n"] = len(g1)
    rec["n_self"] = sum(1 for d in out if d["kind"] == "self")
    rec["uncued_share"] = (sum(d["uncued"] for d in g1) / len(g1)) if g1 else None
    return out, rec


def dream_g2(b, tells, night: int, forbidden) -> tuple:
    """Step 2, G2: 64 SIRH spontaneous dreams (sirh_stage0r.dreams: "User:" frame, 96 tokens, first blank line)."""
    from brain.experiments import sirh_stage0r as S0R
    rows = S0R.dreams(b, b.sleep_seed + night + G2_OFFSET, G2_PER_NIGHT)
    out, rec = [], {"drop": {}, "forbidden": 0}
    src = [episode_id(e) for e in tells]
    for r in rows:
        if r["q"] is None:
            rec["drop"][r["drop"]] = rec["drop"].get(r["drop"], 0) + 1
            continue
        if S0R.forbidden_hit(r["q"], forbidden) is not None:
            rec["forbidden"] += 1
            continue
        out.append({"dream": r["q"], "kind": "g2", "src": src, "src_text": None, "nb": None, "nb_text": None})
    rec["n"] = len(out)
    return out, rec


# ---------------------------------------------------------------- 3. teacher targets
def teacher_reply(plastic, prompt_ids, state, seed: int) -> tuple:
    """The teacher's sampled reply (Cortex.speak's loop, sleep._sample_reply, TEACH_SAMPLER) from state after prompt_ids,
    adapters off. -> (reply ids, reply text, logit rows (len(ids), V) float32: the raw teacher distribution at every reply
    position, before the sampler's penalties)."""
    from brain.sleep import _sample_reply
    pipe = plastic.cortex.pipe
    f = _fwd(plastic)
    lg0, st = f(prompt_ids, state)
    rows = [lg0.float().clone()]

    def fwd(tokens, s):
        lg, s2 = f(tokens, s)
        rows.append(lg.float().clone())
        return lg, s2
    with _forked(seed):
        ids, text, _ = _sample_reply(pipe, fwd, lg0, st, max_tokens=REPLY_TOKENS, **TEACH_SAMPLER)
    return ids, text, (torch.stack(rows[:len(ids)]) if ids else None)


def compress(rows: torch.Tensor) -> dict:
    """Top-64 log-probs (fp16) + their token ids + the tail mass (fp16) per row."""
    lp = F.log_softmax(rows.float(), -1)
    v, i = lp.topk(TOPK, -1)
    tail = (1.0 - v.exp().sum(-1)).clamp_min(0.0)
    return {"top_idx": _b64(i, torch.int32), "top_lp": _b64(v, torch.float16), "tail": _b64(tail, torch.float16),
            "P": int(rows.shape[0])}


def decompress(it: dict, device) -> tuple:
    P = it["P"]
    idx = _unb64(it["top_idx"], np.int32, (P, TOPK)).long().to(device)
    lp = _unb64(it["top_lp"], np.float16, (P, TOPK)).float().to(device)
    tail = _unb64(it["tail"], np.float16, (P,)).float().to(device)
    return idx, lp, tail


def topk_kl(student_rows: torch.Tensor, idx, t_lp, t_tail) -> torch.Tensor:
    """KL(teacher || student) over the 65 bins (top-64 + tail), mean over rows. student_rows: (P, V) logits."""
    s_lp = F.log_softmax(student_rows.float(), -1)
    s_top = s_lp.gather(1, idx)
    s_tail = torch.log((1.0 - s_top.exp().sum(-1)).clamp_min(1e-12))
    t_tail_lp = torch.log(t_tail.clamp_min(1e-12))
    kl = (t_lp.exp() * (t_lp - s_top)).sum(-1) + t_tail * (t_tail_lp - s_tail)
    return kl.mean()


def item_loss(logits, n_prompt: int, n_reply: int, idx, t_lp, t_tail):
    """The student's loss on one item: logits of prompt + reply[:-1] read from the birth state; only the rows that predict
    the reply tokens (n_prompt - 1 ...) enter (no gradient on the user's turn)."""
    rows = logits[n_prompt - 1:n_prompt - 1 + n_reply]
    return topk_kl(rows, idx, t_lp, t_tail)


def contrast(lp_c, lp_s, ids) -> float:
    """Per-token mean of log p(reply | night context) - log p(reply | self episodes only) at the sampled ids."""
    t = torch.tensor([int(x) for x in ids], device=lp_c.device).unsqueeze(1)
    return float((lp_c.gather(1, t) - lp_s.gather(1, t)).mean())


def teacher_items(b, plastic, ctx, dreams: list, night: int, log=None, k_samples: int = 1) -> tuple:
    """Step 3: one bank item per dream with a non-empty teacher reply. k_samples > 1 (rebuild_contrast): the teacher samples
    k replies (sample 0 = the k=1 sample) and the one with the largest contrast() is kept."""
    pipe = plastic.cortex.pipe
    items, empty = [], 0
    for k, d in enumerate(dreams):
        prompt = f"User: {d['dream']}\n\n{b._asst}"
        p_ids = pipe.encode(prompt)
        best, c0 = None, None
        for j in range(k_samples):
            seed = b.sleep_seed + night + (TEACH_OFFSET + k if j == 0 else CONTRAST_OFFSET + CONTRAST_K * k + j)
            ids, text, rows = teacher_reply(plastic, p_ids, _clone(ctx["S_ctx"]), seed)
            if not ids:
                continue
            lself, _ = _full(plastic, p_ids + ids[:-1], _clone(ctx["S_self"]))
            rself = lself[len(p_ids) - 1:len(p_ids) - 1 + len(ids)]
            lp_c, lp_s = F.log_softmax(rows, -1), F.log_softmax(rself, -1)
            if k_samples == 1:
                best = (None, ids, text, rows, lp_c, lp_s)
                break
            c = contrast(lp_c, lp_s, ids)
            if j == 0:
                c0 = c
            if best is None or c > best[0]:
                best = (c, ids, text, rows, lp_c, lp_s)
        if best is None:
            empty += 1
            continue
        c, ids, text, rows, lp_c, lp_s = best
        kl_tf = float((lp_c.exp() * (lp_c - lp_s)).sum(-1).mean())
        it = {"id": f"n{night}:{k}", "night": night, "kind": d["kind"], "dream": d["dream"], "prompt_ids": p_ids,
              "reply_ids": [int(t) for t in ids], "reply": b._spoken(text), "src": d["src"], "ctx": list(ctx["ctx_ids"]),
              "kl_tf": round(kl_tf, 6), **compress(rows)}
        if k_samples > 1:
            it["contrast"], it["contrast_s0"] = round(c, 6), (None if c0 is None else round(c0, 6))
        for key in ("uncued", "nb", "src_text", "nb_text", "prefix_sha"):
            if key in d:
                it[key] = d[key]
        it["role"] = {**role_scan(d["dream"], b.meta["name"], b.meta["friend"], "user"),
                      **role_scan(it["reply"], b.meta["name"], b.meta["friend"], "brain")}
        items.append(it)
        if log and k % 32 == 0:
            log(f"dream night teacher {k}/{len(dreams)}")
    return items, {"n_items": len(items), "empty_replies": empty}


# ---------------------------------------------------------------- 4. the bank
class Bank:
    """<home>/dream_bank.jsonl: one JSON item per line. Loaded only at night (READS counts every load, awake ones apart)."""

    def __init__(self, home: str):
        self.path = os.path.join(home, BANK_FILE)

    def load(self) -> list:
        READS["sleep" if _SLEEPING[0] else "awake"] += 1
        if not os.path.exists(self.path):
            return []
        with open(self.path) as fh:
            return [json.loads(ln) for ln in fh if ln.strip()]

    def write(self, items: list):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as fh:
            for it in items:
                fh.write(json.dumps(it, separators=(",", ":")) + "\n")
        os.replace(tmp, self.path)


def weights(b, items: list, now: float) -> list:
    """Item weight = the effective strength of its source episode (G2: the mean over its night's tellings; self 1.0)."""
    by_id = {episode_id(e): e for e in b.hippocampus.episodes}
    out = []
    for it in items:
        if it["kind"] == "self":
            out.append(1.0)
            continue
        ss = [b.hippocampus.effective_strength(by_id[s], now) for s in it["src"] if s in by_id]
        out.append(max(sum(ss) / len(ss), 1e-3) if ss else 1e-3)
    return out


def maintain(b, items: list, now: float) -> tuple:
    """Delete items whose teacher context or source holds a superseded (silent) episode; then the 6000 cap (lowest weight
    out, ties: older first). -> (kept items, record)."""
    silent = {episode_id(e) for e in b.hippocampus.episodes if e.silent}
    keep = [it for it in items if not (silent & (set(it["ctx"]) | set(it["src"])))]
    n_sup = len(items) - len(keep)
    n_cap = 0
    if len(keep) > BANK_CAP:
        w = weights(b, keep, now)
        order = sorted(range(len(keep)), key=lambda i: (w[i], keep[i]["night"]))
        drop = set(order[:len(keep) - BANK_CAP])
        n_cap = len(drop)
        keep = [it for i, it in enumerate(keep) if i not in drop]
    return keep, {"deleted_superseded": n_sup, "dropped_cap": n_cap}


def dedup(items: list) -> tuple:
    """rebuild_dedup: keep the first item (bank order: older nights first, then a night's dreams in order) of every set of
    items with identical teacher reply ids; drop the rest. Acts on the night's own training data (the bank), no host text
    rule: the key is the token ids the frozen teacher sampled. -> (kept items, record {dropped, clusters, top})."""
    seen, kept, n = {}, [], {}
    for it in items:
        k = tuple(it["reply_ids"])
        n[k] = n.get(k, 0) + 1
        if k in seen:
            continue
        seen[k] = it
        kept.append(it)
    multi = sorted(((c, seen[k]["reply"], seen[k]["night"]) for k, c in n.items() if c > 1), key=lambda x: (-x[0], x[2], x[1]))
    rec = {"dropped": len(items) - len(kept), "clusters": len(multi),
           "top": [{"text": t[:120], "n": c, "first_night": nt} for c, t, nt in multi[:3]]}
    return kept, rec


# ---------------------------------------------------------------- 5. rebuild and train
def mix_replay(b, now: float, mode: str) -> dict:
    """rebuild_mix: the night's replay list, exactly the plain night's (Brain.sleep): (episode text, effective strength) over
    every non-silent stored episode. "rebuild_mix_mask": also each episode's news onset (HFC's "mask" rule; None = full CE)."""
    night_eps = b._night_episodes()
    eps = [(f"{e.text}\n\n", b.hippocampus.effective_strength(e, now)) for e in night_eps]
    onsets = [None] * len(eps)
    if mode in MASK_MODES:
        f_eps, _ = b._frame_bind_episodes(eps, night_eps, mode="mask")
        onsets = [x[2] for x in f_eps]
    return {"mode": mode, "episodes": eps, "onsets": onsets}


def replay_ce(logits, ids: list, onset) -> torch.Tensor:
    """sleep.py's replay cross-entropy: every next token of the episode, or (onset given) the tokens ids[onset:] only."""
    o = 1 if onset is None else onset
    return F.cross_entropy(logits[o - 1:-1], torch.tensor(ids[o:], device=logits.device))


def rebuild_and_train(b, plastic, base, items: list, w: list, night: int, steps: int, lr: float, kl_weight: float,
                      log=None, replay: dict | None = None) -> tuple:
    """Re-initialise the adapters (A from torch.Generator(sleep_seed + night), B = 0), then `steps` steps: one item drawn
    by weight, KL(teacher || student) on its reply positions, plus kl_weight x the ORDINARY keep KL (as sleep.py's).
    replay (rebuild_mix, mix_replay(); None = off, the loop unchanged): each step also draws one episode by strength (own
    RNG) and adds MIX_REPLAY_WEIGHT x its replay CE; the record gets "mix".
    -> (per-step (item KL, keep KL), record)."""
    from brain.brain import ORDINARY
    pipe = plastic.cortex.pipe
    plastic.reinit_adapters(torch.Generator().manual_seed(int(b.sleep_seed + night)))
    mix = None
    if replay is not None:
        mix = {"mode": replay["mode"], "n_episodes": len(replay["episodes"]), "steps_with_replay": 0,
               "replay_ce_first": None, "replay_ce_last": None,
               "eligible": sum(o is not None for o in replay["onsets"]), "masked_share": None, "top_drawn": []}
    if not items:
        return [], {"steps": 0, "n_items": 0, **({} if mix is None else {"mix": mix})}
    dev = plastic.z["emb.weight"].device
    base_st = [s.detach() for s in base]
    gen_ids = [pipe.encode(g) for g in ORDINARY]
    plastic.enabled = False
    with torch.no_grad():
        ref = [F.log_softmax(plastic(ids, base_st)[0], -1) for ids in gen_ids]
    plastic.enabled = True
    tg = [decompress(it, dev) for it in items]
    rng = random.Random(b.sleep_seed + night + TRAIN_OFFSET)
    opt = torch.optim.Adam([p for p in plastic.parameters() if p.requires_grad], lr=lr)
    losses, drawn = [], {}
    if replay is not None:
        rp_rng = random.Random(b.sleep_seed + night + REPLAY_OFFSET)   # own fork: item and keep draws unchanged
        rp_ids = [pipe.encode(t) for t, _ in replay["episodes"]]
        rp_w = [max(s, 1e-3) for _, s in replay["episodes"]]
        ces, rp_n, n_masked = [], {}, 0
    for step in range(steps):
        i = rng.choices(range(len(items)), weights=w)[0]
        it = items[i]
        drawn[it["kind"]] = drawn.get(it["kind"], 0) + 1
        p_ids, r_ids = it["prompt_ids"], it["reply_ids"]
        logits, _ = plastic(p_ids + r_ids[:-1], base_st)
        loss_i = item_loss(logits, len(p_ids), len(r_ids), *tg[i])
        j = rng.randrange(len(gen_ids))
        g_logits, _ = plastic(gen_ids[j], base_st)
        keep = F.kl_div(F.log_softmax(g_logits, -1), ref[j], log_target=True, reduction="batchmean")
        loss = loss_i + kl_weight * keep
        if replay is not None and rp_ids:
            e = rp_rng.choices(range(len(rp_ids)), weights=rp_w)[0]
            rp_logits, _ = plastic(rp_ids[e], base_st)
            ce = replay_ce(rp_logits, rp_ids[e], replay["onsets"][e])
            loss = loss + MIX_REPLAY_WEIGHT * ce
            ces.append(ce.detach())
            rp_n[e] = rp_n.get(e, 0) + 1
            n_masked += replay["onsets"][e] is not None
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append((loss_i.detach(), keep.detach()))
        if log and step % 40 == 0:
            log(f"dream night step {step}: item {float(loss_i):.4f} keep {float(keep):.4f}"
                + ("" if replay is None or not ces else f" replay {float(ces[-1]):.4f}"))
    for prm in plastic.parameters():
        prm.grad = None
    out = [(float(a), float(c)) for a, c in losses]
    q = max(len(out) // 10, 1)
    rec = {"steps": steps, "n_items": len(items), "drawn_by_kind": drawn,
           "item_kl_first": sum(a for a, _ in out[:q]) / q, "item_kl_last": sum(a for a, _ in out[-q:]) / q,
           "keep_kl_last": sum(c for _, c in out[-q:]) / q}
    if replay is not None:
        cf = [float(c) for c in ces]
        m = max(len(cf) // 10, 1)
        mix.update(steps_with_replay=len(cf), replay_ce_first=(sum(cf[:m]) / m) if cf else None,
                   replay_ce_last=(sum(cf[-m:]) / m) if cf else None, masked_share=(n_masked / len(cf)) if cf else None,
                   top_drawn=[{"text": replay["episodes"][e][0].strip()[:120], "n": n}
                              for e, n in sorted(rp_n.items(), key=lambda x: (-x[1], x[0]))[:3]])
        rec["mix"] = mix
    return out, rec


# ---------------------------------------------------------------- the night
def run_night(b, plastic, now: float, log=None, steps: int | None = None) -> tuple:
    """One dream night on Brain b (called from Brain.sleep inside its own RNG forks). -> (losses, record)."""
    from brain.experiments.sirh_stage0r import forbidden_prompts
    t0 = time.time()
    night = b.meta.get("sleeps", 0) + 1
    dn = b.meta.get("dream_nights")
    first = dn is None
    b._dn_now = now
    base = [s.float() for s in b.base]
    bank = Bank(b.home)
    rec = {"night": night, "mode": b.dream_nights, "first_dream_night": first, "teacher": "plastic adapters off "
           "(raw_cortex weights, reader merged when given)", "seconds": {}}
    with sleeping():
        old = bank.load()
    kept, mrec = maintain(b, old, now)
    rec["bank_before"] = len(old)
    rec.update(mrec)
    dd = b.dream_nights in DEDUP_MODES
    if dd:   # rebuild_dedup: an older bank (e.g. one written by "rebuild") is deduplicated first
        kept, d0 = dedup(kept)
        rec["dedup"] = {"dropped_old": d0["dropped"], "dropped_new": 0, "clusters": d0["clusters"], "top": d0["top"]}
    tells = new_tellings(b)
    new = []
    if tells or first:
        forbidden = forbidden_prompts()
        t1 = time.time()
        ctx = night_context(b, plastic, base, tells, log)
        rec["context"] = ctx["record"]
        rec["seconds"]["context"] = round(time.time() - t1, 1)
        t1 = time.time()
        g1, rec["g1"] = dream_g1(b, plastic, base, tells, ctx, night, first, forbidden)
        g2, rec["g2"] = ([], {"n": 0, "skipped": "no new tellings"}) if not tells else dream_g2(b, tells, night, forbidden)
        rec["seconds"]["dreams"] = round(time.time() - t1, 1)
        t1 = time.time()
        kc = CONTRAST_K if b.dream_nights in CONTRAST_MODES else 1
        new, rec["teacher_items"] = teacher_items(b, plastic, ctx, g1 + g2, night, log, k_samples=kc)
        if kc > 1:
            cs = [it["contrast"] for it in new]
            s0 = [it["contrast_s0"] for it in new if it["contrast_s0"] is not None]
            rec["contrast"] = {"k": kc, "n": len(cs), "share_pos": (sum(c > 0 for c in cs) / len(cs)) if cs else None,
                               "mean": (sum(cs) / len(cs)) if cs else None,
                               "share_pos_s0": (sum(c > 0 for c in s0) / len(s0)) if s0 else None,
                               "mean_s0": (sum(s0) / len(s0)) if s0 else None,
                               "changed": sum(1 for it in new if it["contrast_s0"] != it["contrast"])}
        rec["seconds"]["teacher"] = round(time.time() - t1, 1)
        pool = kept + new
        if dd:   # rebuild_dedup: tonight's items whose reply repeats an earlier item's (tonight's or the bank's) go
            pool, d1 = dedup(pool)
            rec["dedup"].update(dropped_new=d1["dropped"], clusters=d1["clusters"], top=d1["top"])
        kept, mrec2 = maintain(b, pool, now)
        rec["dropped_cap"] += mrec2["dropped_cap"]
    rec["bank_after"] = len(kept)
    rec["added"] = {k: sum(1 for it in new if it["kind"] == k) for k in ("g1", "g2", "self")}
    kl = lambda k: [it["kl_tf"] for it in new if it["kind"] == k]
    rec["kl_tf_mean"] = {k: (sum(kl(k)) / len(kl(k)) if kl(k) else None) for k in ("g1", "g2", "self")}
    rec["role_scan"] = {k: sum(1 for it in new if it["role"].get(k)) for k in
                        ("user_claims_brain_name", "brain_claims_friend_name", "brain_calls_user_by_own_name")}
    reps = [it["reply"] for it in new]
    rec["teacher_identical_share"] = (1 - len(set(reps)) / len(reps)) if reps else None   # R1 flag (record only)
    if reps:
        top = max(set(reps), key=reps.count)
        rec["teacher_top_reply"] = {"text": top, "n": reps.count(top), "of": len(reps)}
    rec["dreams"] = [{"kind": it["kind"], "dream": it["dream"], "reply": it["reply"], "src_text": it.get("src_text"),
                      "nb_text": it.get("nb_text"), "uncued": it.get("uncued"), "kl_tf": it["kl_tf"],
                      **({"contrast": it["contrast"]} if "contrast" in it else {})} for it in new]
    with sleeping():
        bank.write(kept)
    t1 = time.time()
    w = weights(b, kept, now)
    rp = mix_replay(b, now, b.dream_nights) if b.dream_nights in MIX_MODES else None
    losses, rec["train"] = rebuild_and_train(b, plastic, base, kept, w, night, steps or b.sleep_cfg["steps"], b.sleep_cfg["lr"],
                                             b.sleep_cfg["kl_weight"], log, replay=rp)
    if rp is not None:
        rec["mix"] = rec["train"].pop("mix")
    rec["seconds"]["train"] = round(time.time() - t1, 1)
    norm = plastic.adapter_norm()
    dn = dict(dn or {"night1_norm": None, "cap_fires": 0, "nights": 0})
    rec["norm_raw"] = norm
    fired = False
    if dn["night1_norm"] is None:
        if norm > 0:
            dn["night1_norm"] = norm
    elif norm > NORM_CAP * dn["night1_norm"]:
        plastic.downscale(NORM_CAP * dn["night1_norm"] / norm, "B")
        dn["cap_fires"] += 1
        fired = True
    dn["nights"] += 1
    dn["reader"] = None if b.reader_info is None else b.reader_info["sha256"]
    b.meta["dream_nights"] = dn
    rec.update({"norm": plastic.adapter_norm(), "night1_norm": dn["night1_norm"], "cap_fired": fired,
                "cap_fires": dn["cap_fires"], "reads": dict(READS)})
    rec["seconds"]["total"] = round(time.time() - t0, 1)
    return losses, rec
