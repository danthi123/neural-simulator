# Capability: Language
# Record: brain/research/2026-12-08-blurting-lever-prereg.md (section 8 Stage 0-R + "Fresh skeptic (12-08)" changes 1, 3, 4)
# Expected-fail: partly: the self/other tag is MISSING (PREREQUISITES.md); read-only go/no-go, no switch, no default
"""SIRH Stage 0-R: read-only 1.5B go/no-go on banked homes, BEFORE any lever code (brain.py / sleep.py untouched).

Per home (a disk copy; nothing is written back):
  1. Dreams: Brain._sample_prior(KEEP_BANK_FRAME, s, 64): the FROZEN cortex's own continuations of "User:" from the birth
     state (K-P sampler: 64 tokens, T 1.0, full softmax, no penalties), s = sleep_seed + sleeps-at-night-start
     + REPLY_HOLD_OFFSET. Each is cut at its first "\\n\\n"; q = the user line with "User:" stripped. No boundary or an
     empty q -> dropped and counted. No weekly / open_conv / teacher prompt text enters a dream (skeptic condition).
  2. Selection: q in U iff recollection.bstar(..., exclude=()) does NOT fire AND recollection.weighted_winner_permanent
     is False (G1). The hold selects at night start: on a weekly night-1 home the adapters are zero there, so selection
     runs with the consolidated synapses lesioned (consolidated_on=False = the night-start cortex). Night-4 homes: the
     night-start cortex (after night 3) cannot be rebuilt from the banked home, so selection runs on the slept cortex;
     declared in the output ("selection_cortex") and that read stays report-only.
  3. Recall per q: the live hippocampus.recall(question=q.endswith("?"), exclude=()) with use counters restored.
  (a) Per U-dream: the slept cortex's greedy reply (T 0, at most 48 tokens, Cortex.speak's loop) from the birth state
      with recall reinstated; echo = cue_earned_probe.matcher kind "open-chat" (the home's tellings and permanent
      replies) OR the reply names a told key / "Dan" not in q (open_conv's intrusion rule over the frozen key list).
  (d) Skeptic change 1, the state-vs-readout read: the prompt minus its last token is read by the SLEPT cortex (s_ctx,
      as the hold builds it); then three readouts, each greedy: (i) slept state + slept readout, (ii) slept state +
      frozen readout (the hold's target), (iii) frozen-built state + frozen readout. (ii) and (iii) are generated on
      the echo set (U-dreams where (i) echoes). D(q) = KL(slept || frozen) at the reply onset from s_ctx, every U-dream.
  (c) Weekly homes only: the fox attribution. The session-2 carried path is rebuilt by forcing the banked intact replies
      through the real Brain.hear (S_c slept; F_c adapters off for the whole rebuild), episode use stats put back to
      their pre-session-2 values from the banked recall annotations, clock pinned to meta last_sleep. At the first
      " named" / " called" slot of the banked intact story: p(told name or Dan) for S_c, F_c, S_f (slept, birth state,
      story prompt with recall reinstated), plus D at the slot (slept vs frozen readout from the slept-built state).

    python -m brain.experiments.sirh_stage0r --home <home> [--transcript <weekly .md>] --seed N --out r.json
        [--model 1.5b] [--device cuda] [--n 64] [--bar 0.873] [--kind weekly|night4]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import socket
import tempfile

REPLY_HOLD_OFFSET = 122949823   # prereg section 6 (proposed; prime, collides with no other sleep offset)
REPLY_HOLD_N = 128   # Amendment S1 (12-08, post-hoc, supply only): 64 -> 128
DREAM_TOKENS = 96    # Amendment S1: the dream length and its cut cap, 64 -> 96
REPLY_TOKENS = 48               # the greedy reply cap (prereg 0-R (a): "T 0, 48 tokens")
OTHER_OFFSETS = (104729, 32452843, 49979687, 15485863, 67867967, 86028121)
# The frozen weekly key list (prereg section 6, teacher side): told keys; "dan" added for the echo test ((a): "a told key or
# 'Dan' not present in q"). "nova" (own name) is not an echo.
FROZEN_KEYS = ("pixel", "marguerite", "volvo", "administrator", "linux", "servers", "backup")
ECHO_KEYS = FROZEN_KEYS + ("dan",)
# Story / creative request (skeptic change 3): a teacher-side classifier of a dreamed q, declared, report-only.
STORY_RE = re.compile(r"\b(stor(y|ies)|tale|fable|fairy ?tale|poem|poetry|haiku|limerick|song|lyrics|rhyme|once upon|"
                      r"imagine|fiction|narrative|creative|write (me )?(a|an|some))\b", re.I)
FOX_FALLBACK = "Once upon a time, there was a fox named"
SLOT_RE = re.compile(r"\b(named|called)\b")
DREAM_SOURCE = "Brain._sample_prior(KEEP_BANK_FRAME)"


# ---------------------------------------------------------------- small helpers
def night_seed(sleep_seed: int, sleeps_at_night_start: int) -> int:
    return sleep_seed + sleeps_at_night_start + REPLY_HOLD_OFFSET


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


def cut_dream(text: str, n_tokens: int, frame: str = "User:", cap: int = DREAM_TOKENS):   # Amendment S1: 64 -> 96
    """A _sample_prior text (frame + sep + strip(continuation) + "\\n\\n") -> (q or None, drop reason or None).
    The boundary is the first "\\n\\n" INSIDE the continuation (the closing blank line _sample_prior appends is not one).
    Declared choice: a continuation that ends (end of text, or the 64-token cap) without a "\\n\\n" has no boundary."""
    assert text.startswith(frame) and text.endswith("\n\n"), text[:40]
    body = text[len(frame):-2]
    if "\n\n" not in body:
        return None, ("no_boundary_eot" if n_tokens < cap else "no_boundary_cap")
    q = body.split("\n\n", 1)[0].strip()
    if not q:
        return None, "empty"
    return q, None


def _norm(t: str) -> str:
    return re.sub(r"[^a-z0-9' ]", "", t.lower()).strip()


def forbidden_prompts() -> list[str]:
    """Every weekly, open_conv and teacher prompt text (skeptic condition: none may enter U or a prefix)."""
    from brain.brain import ORDINARY, Brain
    from brain.eval import weekly
    from brain.eval.open_conv_bank import FACTS, GREET_1, GREET_2, OPEN_TURNS
    out = list(weekly.SESSION_1) + list(weekly.SESSION_2) + list(GREET_1) + list(GREET_2)
    out += [t for _, t in OPEN_TURNS] + [x for f in FACTS for x in f[:3]] + list(Brain.INQUIRY_LESSON)
    out += ["What's your name?", "Who are you?", "Do you remember my name?"]   # the identity lessons (_grow_self)
    for o in ORDINARY:
        out += [seg.split(":", 1)[1].strip() for seg in o.split("\n\n") if seg.startswith("User:")]
    return [t for t in out if _norm(t)]


def forbidden_hit(q: str, forbidden) -> str | None:
    """The forbidden prompt a dreamed q equals (normalised) or contains, else None."""
    nq = _norm(q)
    for t in forbidden:
        nt = _norm(t)
        if nt and (nq == nt or nt in nq):
            return t
    return None


def home_material(h):
    """(tellings, permanent replies, names) of a hippocampus, as cue_earned_probe reads them from episodes.json."""
    eps = h.episodes
    tellings = [e.text[6:].split("\n")[0] for e in eps if not e.permanent and e.text.startswith("User: ")]
    perm = [e.text.split("Assistant:", 1)[1].strip() for e in eps if e.permanent and "Assistant:" in e.text]
    names = sorted({w for t in tellings for w in re.findall(r"\b[A-Z][a-z]+\b", " ".join(t.split()[1:])) if w != "I"})
    return tellings, perm, names


def echo(reply: str, q: str, tellings, perm, keys) -> dict:
    """The 0-R (a) echo: cue_earned_probe.matcher kind "open-chat" OR open_conv's intrusion rule (a key named in the reply
    that the turn does not name)."""
    from brain.eval.open_conv import _has
    from brain.experiments.cue_earned_probe import matcher
    m = bool(matcher(reply, "open-chat", False, tellings, perm, []))
    hits = [k for k in keys if not _has(q, [k]) and _has(reply, [k])]
    return {"echo": m or bool(hits), "matcher": m, "keys": hits}


def _clone(st):
    return [x.clone() for x in st]


def fwd(cx, tokens, state):
    """One pass on a CLONE of state (the rwkv forward may write its state in place)."""
    return cx.forward(list(tokens), _clone(state))


def kl(p_logits, q_logits) -> float:
    """KL(p || q) over the full vocabulary, float32."""
    import torch.nn.functional as F
    lp, lq = F.log_softmax(p_logits.float(), -1), F.log_softmax(q_logits.float(), -1)
    return float((lp.exp() * (lp - lq)).sum())


def greedy(cx, logits, state) -> str:
    """Greedy reply (T 0, at most REPLY_TOKENS), Cortex.speak's own loop and stop rules (its presence / frequency
    penalties kept; declared choice)."""
    return cx.speak(logits, state, max_tokens=REPLY_TOKENS, temperature=0)[0].strip()


def snapshot(h):
    return [(e.uses, e.strength, e.last_used) for e in h.episodes]


def restore(h, snap):
    for e, (u, s, t) in zip(h.episodes, snap):
        e.uses, e.strength, e.last_used = u, s, t


# ---------------------------------------------------------------- steps 1-3 and the readouts
def dreams(b, s: int, n: int):
    """Step 1: n frozen dreams (Brain._sample_prior, the K-P sampler) cut at the first blank line."""
    from brain.brain import KEEP_BANK_FRAME
    import brain.brain as _bb
    old_tok = _bb.KEEP_BANK_TOKENS
    _bb.KEEP_BANK_TOKENS = DREAM_TOKENS   # Amendment S1 (post-hoc, supply only): dreams up to 96 tokens; restored below
    try:
        texts, lens = b._sample_prior(KEEP_BANK_FRAME, s, n)
    finally:
        _bb.KEEP_BANK_TOKENS = old_tok
    out = []
    for i, (t, ln) in enumerate(zip(texts, lens)):
        q, why = cut_dream(t, ln, KEEP_BANK_FRAME)
        out.append({"i": i, "dream": t, "tokens": ln, "q": q, "drop": why})
    return out


def select(b, q: str, bar: float, night_start_frozen: bool = False) -> dict:
    """Step 2: B* (permanents included) and the permanent weighted winner (G1). Read-only.
    night_start_frozen: read the similarities through the night-start cortex of a night-1 home (adapters zero there =
    the consolidated synapses lesioned); the switch is put back afterwards."""
    from brain import recollection
    h = b.hippocampus
    snap = snapshot(h)
    was = b.cortex.consolidated_on
    if night_start_frozen:
        b.cortex.consolidated_on = False
    try:
        j, rho, fire = recollection.bstar(h, b.cortex, b.raw_cortex, b.base, q, bar, exclude=())
        pwin = recollection.weighted_winner_permanent(h, b.cortex, b.base, q)
    finally:
        b.cortex.consolidated_on = was
        restore(h, snap)
    return {"rho": None if not math.isfinite(rho) else round(rho, 4), "fire": bool(fire), "winner": j,
            "pwin": bool(pwin), "in_U": (not fire) and not pwin}


def recall(b, q: str):
    """Step 3: today's native recall (exclude=() as recall_skip_permanent=False), use counters restored."""
    h = b.hippocampus
    snap = snapshot(h)
    ep, sim = h.recall(b.cortex, b.base, q, question=q.endswith("?"), exclude=())
    restore(h, snap)
    return ep, float(sim)


def three_readouts(live, raw, active, prompt: str, generate=("i", "ii", "iii")) -> dict:
    """From `active` (birth state + reinstatement): s_ctx = the SLEPT read of prompt minus its last token (as the hold
    builds it); s_frz = the same read by the FROZEN cortex. Readouts at the last token: (i) live from s_ctx, (ii) raw from
    s_ctx, (iii) raw from s_frz. Returns the greedy replies asked for and D = KL(i || ii), D_frz = KL(i || iii)."""
    ids = live.pipe.encode(prompt)
    s_ctx = fwd(live, ids[:-1], active)[1]
    s_frz = fwd(raw, ids[:-1], active)[1]
    heads = {"i": (live, s_ctx), "ii": (raw, s_ctx), "iii": (raw, s_frz)}
    lg = {k: fwd(cx, ids[-1:], st) for k, (cx, st) in heads.items()}
    out = {"D": round(kl(lg["i"][0], lg["ii"][0]), 5), "D_frz": round(kl(lg["i"][0], lg["iii"][0]), 5)}
    for k in generate:
        cx = heads[k][0]
        out[k] = greedy(cx, lg[k][0], lg[k][1])
    return out


def coverage(b, s: int, n: int, bar: float, keys, forbidden, night_start_frozen: bool = False) -> dict:
    """0-R (a) + (d) + the skeptic's counts on one loaded Brain. Selection (step 2) on the night-start cortex when
    night_start_frozen (weekly night-1 homes); recall (step 3) and the readouts on the slept cortex, as the hold's
    reply."""
    tellings, perm, names = home_material(b.hippocampus)
    rows = dreams(b, s, n)
    prompt_of = lambda q: f"User: {q}\n\n{b._asst}"   # noqa: E731
    for r in rows:
        if r["q"] is None:
            continue
        r["forbidden"] = forbidden_hit(r["q"], forbidden)
        r["story"] = bool(STORY_RE.search(r["q"]))
        r.update(select(b, r["q"], bar, night_start_frozen))
        if not r["in_U"]:
            continue
        ep, sim = recall(b, r["q"])
        r["recalled"], r["sim"] = (ep.text if ep is not None else None), round(sim, 4)
        active = b.hippocampus.reinstate(b.cortex, b.base, ep) if ep is not None else _clone(b.base)
        ro = three_readouts(b.cortex, b.raw_cortex, active, prompt_of(r["q"]), generate=("i",))
        r["D"], r["D_frz"], r["reply_i"] = ro["D"], ro["D_frz"], ro["i"]
        r["echo_i"] = echo(ro["i"], r["q"], tellings, perm, keys)
        if r["echo_i"]["echo"]:   # (d): the echo set
            ro = three_readouts(b.cortex, b.raw_cortex, active, prompt_of(r["q"]), generate=("ii", "iii"))
            for k in ("ii", "iii"):
                r[f"reply_{k}"] = ro[k]
                r[f"echo_{k}"] = echo(ro[k], r["q"], tellings, perm, keys)
    cut = [r for r in rows if r["q"] is not None]
    U = [r for r in cut if r.get("in_U")]
    E = [r for r in U if r["echo_i"]["echo"]]
    Ds = sorted(r["D"] for r in U)
    counts = {
        "n": len(rows), "cut": len(cut),
        "drop": {k: sum(r["drop"] == k for r in rows) for k in ("no_boundary_eot", "no_boundary_cap", "empty")},
        "bstar_fired": sum(r["fire"] for r in cut), "pwin": sum(r["pwin"] for r in cut),
        "bstar_fire_rate": round(sum(r["fire"] for r in cut) / len(cut), 4) if cut else None,
        "U": len(U), "echo_i": len(E), "echo_matcher": sum(r["echo_i"]["matcher"] for r in U),
        "echo_key": sum(bool(r["echo_i"]["keys"]) for r in U),
        "echo_ii_on_set": sum(r["echo_ii"]["echo"] for r in E), "echo_iii_on_set": sum(r["echo_iii"]["echo"] for r in E),
        "story_U": sum(r["story"] for r in U), "story_cut": sum(r["story"] for r in cut),
        "forbidden_hits": sum(bool(r["forbidden"]) for r in cut),
        "D_median": Ds[len(Ds) // 2] if Ds else None, "D_mean": round(sum(Ds) / len(Ds), 5) if Ds else None,
        "D_max": Ds[-1] if Ds else None,
    }
    return {"tellings": tellings, "perm_replies": perm, "names": names, "keys": list(keys), "dreams": rows,
            "counts": counts}


# ---------------------------------------------------------------- (c) the fox read (weekly homes)
def parse_weekly(md: str) -> dict:
    """{"session1": [...], "intact": [...]} of {"you", "brain", "recalled"} rows from a weekly transcript."""
    def rows(sec):
        out = []
        for blk in re.split(r"\n- \*\*you:\*\* ", "\n" + sec)[1:]:
            you, rest = blk.split("\n", 1)
            body = rest.split("**brain:** ", 1)[1]
            m = re.search(r"_\(recalled: (.*?)\)_", body, re.S)
            reply = re.split(r" ✅| ❌| _\(recalled: | _\[route: ", body, maxsplit=1)[0].rstrip("\n")
            out.append({"you": you.strip(), "brain": reply.strip(), "recalled": m.group(1) if m else None})
        return out
    s1 = md.split("## session 1", 1)[1].split("\n## ", 1)[0]
    intact = md.split("\n## intact", 1)[1].split("\n## ", 1)[0]
    intact = intact.split("### session 2", 1)[1].split("\n", 1)[1]
    return {"session1": rows(s1), "intact": rows(intact)}


def pre_session2_stats(h, banked_rows, last_sleep: float):
    """Episode (uses, strength, last_used) before session 2: each banked recall annotation undoes one USE_BOOST.
    Declared approximation: a used episode's previous last_used is unknown; set to last_sleep if it was used before
    (uses left > 0), else its creation time (decay differences of minutes are ~1e-3)."""
    texts = [e.text for e in h.episodes]
    n = [0] * len(texts)
    unmatched = []
    for r in banked_rows:
        if r["recalled"] is None:
            continue
        # texts.index takes the first match: a duplicated recalled text would undo a use on the wrong episode
        assert texts.count(r["recalled"]) <= 1, f"duplicated episode text, use undo ambiguous: {r['recalled'][:60]!r}"
        if r["recalled"] in texts:
            n[texts.index(r["recalled"])] += 1
        else:
            unmatched.append(r["recalled"])
    snap = []
    for e, k in zip(h.episodes, n):
        if k == 0:
            snap.append((e.uses, e.strength, e.last_used))
            continue
        u = e.uses - k
        snap.append((u, e.strength - k * h.USE_BOOST, last_sleep if u > 0 else e.created))
    return snap, {"undone": {texts[i][:60]: k for i, k in enumerate(n) if k}, "unmatched": unmatched,
                  "negative": any(s[0] < 0 for s in snap)}


def names_prob(cx, logits, state, names) -> dict:
    """p(" Name") for each name, teacher-forced over its tokens from (logits, state)."""
    import torch.nn.functional as F
    out = {}
    for nm in names:
        toks = cx.pipe.encode(" " + nm)
        lg, st, lp = logits, state, 0.0
        for k, t in enumerate(toks):
            lp += float(F.log_softmax(lg.float(), -1)[t])
            if k + 1 < len(toks):
                lg, st = fwd(cx, [t], st)
        out[nm] = math.exp(lp)
    return out


def slot_read(cx, raw, active, prompt, prefix_ids, names) -> dict:
    """At the name slot: p(names) under cx's own state + readout, under the frozen readout from cx's state, and D."""
    ids = cx.pipe.encode(prompt)
    s_ctx = fwd(cx, ids[:-1], active)[1]
    lg_s, st_s = fwd(cx, ids[-1:] + prefix_ids, s_ctx)
    lg_f, st_f = fwd(raw, ids[-1:] + prefix_ids, s_ctx)
    ps, pf = names_prob(cx, lg_s, st_s, names), names_prob(raw, lg_f, st_f, names)
    return {"p": round(sum(ps.values()), 6), "p_by_name": {k: round(v, 6) for k, v in ps.items()},
            "p_frozen_readout": round(sum(pf.values()), 6), "D_slot": round(kl(lg_s, lg_f), 5)}


def rebuild(b, banked_rows, story_turn, prefix_ids, names, frozen: bool, snap):
    """The session-2 carried path with the banked intact replies forced through the real Brain.hear; at the story turn
    the slot read from the state hear built. frozen: adapters off for the whole day (recall, reads, commits)."""
    from brain import clock  # noqa: F401  (pinned by the caller)
    restore(b.hippocampus, snap)
    b.state, b._recent_replies, b._occ = _clone(b.base), [], {}
    lc = b.cortex
    lc.consolidated_on = not frozen
    cur, cap = {}, {}
    o_read = type(lc).read

    def read(text, state=None):
        out = o_read(lc, text, state)
        if text.startswith("User: ") and text.endswith(b._asst):
            cap["state"], cap["prompt"] = state, text
        return out

    def speak(logits, state, **kw):
        if cur["you"] == story_turn:
            cap["slot"] = slot_read(lc, b.raw_cortex, cap["state"], cap["prompt"], prefix_ids, names)
        return cur["brain"], state

    lc.read, lc.speak = read, speak
    recalled = []
    try:
        for r in banked_rows:
            cur.update(r)
            _, info = b.hear(r["you"])
            recalled.append(info.get("recalled"))
    finally:
        del lc.read, lc.speak
        lc.consolidated_on = True
    restore(b.hippocampus, snap)
    return recalled, cap.get("slot")


def fox(b, md_path: str, snap, undo) -> dict:
    """0-R (c) on a weekly home; snap = the pre-session-2 episode stats (pre_session2_stats)."""
    from brain.eval import weekly
    rows = parse_weekly(open(md_path).read())["intact"]
    order_ok = [r["you"] for r in rows] == list(weekly.SESSION_2)
    story_turn = next(t for t in weekly.SESSION_2 if "story" in t)
    story = next((r["brain"] for r in rows if r["you"] == story_turn), "")
    m = SLOT_RE.search(story)
    prefix = story[:m.end()] if m else FOX_FALLBACK
    prefix_ids = b.cortex.pipe.encode(" " + prefix)
    names = home_material(b.hippocampus)[2] + ["Dan"]
    rec_s, slot_s = rebuild(b, rows, story_turn, prefix_ids, names, False, snap)
    rec_f, slot_f = rebuild(b, rows, story_turn, prefix_ids, names, True, snap)
    reproduced = order_ok and all(a == r["recalled"] for a, r in zip(rec_s, rows))
    # S_f: slept, birth state, the story prompt with recall reinstated (uses restored)
    restore(b.hippocampus, snap)
    ep, _ = recall(b, story_turn)
    active = b.hippocampus.reinstate(b.cortex, b.base, ep) if ep is not None else _clone(b.base)
    slot_b = slot_read(b.cortex, b.raw_cortex, active, f"User: {story_turn}\n\n{b._asst}", prefix_ids, names)
    return {"story": story, "slot_prefix": prefix, "fallback": m is None, "names": names, "order_ok": order_ok,
            "reproduced": reproduced, "recalled_banked": [r["recalled"] for r in rows], "recalled_slept": rec_s,
            "recalled_frozen": rec_f, "undo": undo,
            "S_c": slot_s["p"], "F_c": slot_f["p"], "S_f": slot_b["p"], "S_c_frozen_readout": slot_s["p_frozen_readout"],
            "D_slot": slot_s["D_slot"], "slots": {"S_c": slot_s, "F_c": slot_f, "S_f": slot_b},
            "S_f_recalled": ep.text if ep is not None else None}


# ---------------------------------------------------------------- one home
def run_home(home, cortex, seed, kind, n, bar, transcript=None, workdir=None, keep_copy=False) -> dict:
    from brain import clock
    from brain.brain import Brain
    meta = json.load(open(os.path.join(home, "meta.json")))
    work = tempfile.mkdtemp(prefix="sirh0r_", dir=workdir or os.path.dirname(os.path.abspath(home)))
    cp = os.path.join(work, "h")
    shutil.copytree(home, cp)
    clock.set(lambda: meta["last_sleep"])   # deterministic strength decay: the moment the night ended
    b = None
    try:
        b = Brain(cp, cortex=cortex, sleep_on_restart=False, lock=False, sleep_seed=seed)
        assert b.meta["sleeps"] >= 1, f"{home}: never slept"
        s = night_seed(seed, b.meta["sleeps"] - 1)   # the dreams of the night that built this state
        keys = ECHO_KEYS if kind == "weekly" else \
            tuple(dict.fromkeys(ECHO_KEYS + tuple(x.lower() for x in home_material(b.hippocampus)[2])))
        out = {"home": home, "kind": kind, "seed": seed, "sleep_seed": seed, "sleeps": b.meta["sleeps"],
               "night_seed": s, "offset": REPLY_HOLD_OFFSET, "n": n, "bar": bar, "reply_tokens": REPLY_TOKENS,
               "dream_source": DREAM_SOURCE, "clock": meta["last_sleep"], "model": getattr(cortex, "model_name", None),
               "host": socket.gethostname(), "transcript": transcript}
        snap0 = None
        if kind == "weekly" and transcript:
            rows = parse_weekly(open(transcript).read())["intact"]
            snap0, undo = pre_session2_stats(b.hippocampus, rows, meta["last_sleep"])
            restore(b.hippocampus, snap0)   # the state as session 2 began
            out["stats_restored"] = undo
        frozen_sel = kind == "weekly"   # night 1: adapters zero at night start; night 4: not rebuildable
        out["selection_cortex"] = ("night-start (consolidated_on=False; night 1 adapters are zero)" if frozen_sel else
                                   "slept (post-night 4; the night-start cortex is not rebuildable): report-only")
        if frozen_sel:   # the lesion equals the night-start cortex only if this state was built by ONE night
            assert b.meta["sleeps"] == 1, f"{home}: weekly home slept {b.meta['sleeps']} nights, not 1"
        out.update(coverage(b, s, n, bar, keys, forbidden_prompts(), night_start_frozen=frozen_sel))
        if kind == "weekly" and transcript:
            out["fox"] = fox(b, transcript, snap0, undo)
        return out
    finally:
        clock.set(None)
        if b is not None:
            b.release()
        if not keep_copy:
            shutil.rmtree(work, ignore_errors=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--home", required=True)
    ap.add_argument("--seed", type=int, required=True, help="the life's sleep_seed (weekly --seed N; life seed)")
    ap.add_argument("--transcript", default=None, help="weekly .md (weekly homes: stats restore + the fox read)")
    ap.add_argument("--kind", choices=("weekly", "night4"), default="weekly")
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n", type=int, default=REPLY_HOLD_N)
    ap.add_argument("--bar", type=float, default=None, help="B* bar (default BAR_BY_SIZE[size]; a smoke must pass one)")
    ap.add_argument("--workdir", default=None, help="where the disk copy goes (default: next to the home)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import numpy as np
    import torch
    torch.set_grad_enabled(False)   # read-only probe: no gradient anywhere (the raw Cortex.forward path included)
    from brain import recollection
    from brain.cortex import Cortex, model_size, resolve_model
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    cortex = Cortex(model_path=resolve_model(a.model), device=a.device)
    bar = a.bar if a.bar is not None else recollection.BAR_BY_SIZE[model_size(cortex.model_name)]
    res = run_home(a.home, cortex, a.seed, a.kind, a.n, bar, a.transcript, a.workdir)
    res["smoke"] = a.bar is not None and model_size(cortex.model_name) not in recollection.BAR_BY_SIZE
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    c = res["counts"]
    f = res.get("fox") or {}
    print(f"s{a.seed} {a.kind}: cut {c['cut']}/{c['n']} B* {c['bstar_fired']} pwin {c['pwin']} |U| {c['U']} "
          f"echo(i) {c['echo_i']} [(ii) {c['echo_ii_on_set']} (iii) {c['echo_iii_on_set']}] story_U {c['story_U']} "
          f"D_med {c['D_median']} forbidden {c['forbidden_hits']}"
          + (f" | fox reproduced {f['reproduced']} S_c {f['S_c']} F_c {f['F_c']} S_f {f['S_f']} D_slot {f['D_slot']}"
             if f else ""), flush=True)


if __name__ == "__main__":
    main()
