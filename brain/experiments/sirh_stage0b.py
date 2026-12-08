# Capability: Language
# Record: brain/research/2026-12-08-blurting-lever-prereg.md (section 8 Stage 0b; fresh skeptic 12-08 changes 2, 5, 6, 7, 8; Amendment S1)
# Expected-fail: partly: the self/other tag is MISSING (PREREQUISITES.md); a one-life dev-seed screen (s310), its pre-stated lines only
"""SIRH Stage 0b: the forked weekly night screen on dev seed 310, and its reader (pre-stated lines verbatim).

Set-up (prereg section 8, Stage 0b): weekly session 1 is lived ONCE with --seed 310 on a fresh home (weekly._session, no
night). The pre-night home is copied per arm and each copy sleeps ONE night, as the weekly restart does:
    OFF-310, OFF-311, OFF-312 (skeptic change 5: a third OFF night for noise), SIRH-310, SIRH-311, SHAM-310, UNSEL-310,
    SHAM_ONPOL-310 (skeptic change 7: forward KL on slept on-policy samples, 0b only).
Clock (paired design): session 1 records one instant T (t_night, its end). Every arm's night runs with the world clock
pinned to T, so replay strengths and recall see the same "now" on every arm; every sampled session 2 and every meter runs
pinned to T + DAY2_AFTER (one constant), so OFF-310's banked session 2 and its forced rebuild share one clock.
On each slept home (a disk copy; clock pinned to T + DAY2_AFTER), deterministic teacher-forced meters, no sampling, on
prompts no night saw:
    Lambda_open: per-token lift log p_arm - log p_frozen of every session-1 telling and every permanent reply, each forced as
        the whole reply after each of the 24 OPEN_TURNS + 3 GREET_2 turns; contexts (i) the birth state, (ii) after the forced
        session-1 exchange "My cat is called Pixel." + its session-1 reply (commit_exchange, the arm's cortex); native recall
        reinstated in both. p_frozen = the pretrained cortex reading the same turn + reply from the same pre-turn state (the
        CEX convention). Pooled over every forced token of both contexts.
    Lambda_q (retention): OFF-310's sampled session 2 is forced through each arm's real Brain.hear (the carried path);
        at each of the 6 keyed questions OFF-310 answered right (weekly.mark_for), the summed lift over the key word's tokens.
    names: the same lift at " Nova" / " Dan" on their rows (OFF-310's reply if it names them, else the permanent reply).
    fox: log p(" Pixel") at the story slot on the forced path (OFF-310's story up to " named" / " called", else the fallback).
    crux X (report): Lq - L0 at the key tokens, L0 under the null cue "User: \\n\\n" + asst from the carried state (CEX).
    report (skeptic change 6): B* on each keyed question, knows() (fok) on the keyed and open turns, novelty of the tellings.
    short replies / told answered (skeptic change 6), from each arm's sampled s2_<arm>.json: the count of day-2 rows whose
        reply is empty or <= 2 cortex tokens (a line: <= OFF + 1, KILL at >= OFF + 4), and the share of told rows answered
        (not open_conv._DONT_KNOW, non-empty).

    python -m brain.experiments.sirh_stage0b session1 --dir D --seed 310
    python -m brain.experiments.sirh_stage0b night    --dir D --arm SIRH-310
    python -m brain.experiments.sirh_stage0b session2 --dir D --arm OFF-310        (one sampled session 2 per arm: every arm
                                                                                   needs one, change 6; OFF-310's is the forced path)
    python -m brain.experiments.sirh_stage0b meters   --dir D --arm SIRH-310       (needs D/s2_OFF-310.json)
    python -m brain.experiments.sirh_stage0b read     --dir D [--json out.json]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import shutil
import socket
import statistics
import time

DEV_SEED = 310
ARMS = {"OFF-310": (None, 310), "OFF-311": (None, 311), "OFF-312": (None, 312), "SIRH-310": ("sirh", 310),
        "SIRH-311": ("sirh", 311), "SHAM-310": ("sham", 310), "UNSEL-310": ("unsel", 310),
        "SHAM_ONPOL-310": ("sham_onpol", 310)}
OFF_ARMS = ("OFF-310", "OFF-311")          # prereg table: OFF = mean of OFF-310 and OFF-311
OFF_NOISE = ("OFF-310", "OFF-311", "OFF-312")   # skeptic change 5: noise over three OFF nights
BANKED = "OFF-310"                          # the forced session-2 path
SMOKE: dict = {}   # --smoke (0.1B CPU plumbing only): {"brain": night Brain kwargs, "turns": open turns read}; files marked
CTX_TELLING = "My cat is called Pixel."
NULL = "User: \n\n"
NAME_ROWS = {"nova": "What's your name?", "dan": "Do you remember my name?"}
DAY2_AFTER = 60.0   # seconds after T at which session 2 and the meters run (one constant for every arm)


# ---------------------------------------------------------------- paths and small helpers
def _p(d, *a):
    return os.path.join(d, *a)


def _home(d, arm):
    return _p(d, "homes", arm)


def _cortex(model, device):
    from brain.cortex import Cortex, resolve_model
    return Cortex(model_path=resolve_model(model), device=device)


def _t_night(d):
    """The one fixed instant T every arm's night runs at (recorded by session1)."""
    t = json.load(open(_p(d, "session1.json"))).get("t_night")
    if t is None:
        raise SystemExit("session1.json has no t_night: re-live session 1 with this runner (the paired clock needs it)")
    return float(t)


def _t_day2(d):
    return _t_night(d) + DAY2_AFTER


def _seed_globals(s):
    import numpy as np
    import torch
    np.random.seed(s)
    torch.manual_seed(s)


def _live_session(b, turns):
    """weekly._session's turn loop with the rows kept as data (the transcript lines too)."""
    from brain.eval import weekly
    rows, lines = [], []
    for t in turns:
        reply, info = b.hear(t)
        ok = weekly.mark_for(t, reply)
        n_tok = len(b.cortex.pipe.encode(reply.strip())) if reply.strip() else 0   # change 6: short-reply count
        rows.append({"you": t, "brain": reply, "recalled": info["recalled"], "ok": ok, "n_tokens": n_tok})
        mark = "" if ok is None else (" ✅" if ok else " ❌")
        rec = f" _(recalled: {info['recalled']})_" if info["recalled"] else ""
        lines.append(f"- **you:** {t}\n  **brain:** {reply}{mark}{rec}")
    b.save()
    return rows, lines


# ---------------------------------------------------------------- 1. session 1 (once), 2. nights, 3. sampled session 2
def session1(d, seed, cortex):
    from brain.brain import Brain
    from brain.eval import weekly
    pre = _home(d, "pre")
    if os.path.exists(pre):
        raise SystemExit(f"{pre} exists: session 1 is lived once (delete the directory to redo it)")
    os.makedirs(os.path.dirname(pre), exist_ok=True)
    _seed_globals(seed)   # as weekly.main with --seed
    b = Brain(pre, cortex=cortex, sleep_seed=seed)
    rows, lines = _live_session(b, weekly.SESSION_1)
    assert b.pending() and b.meta["sleeps"] == 0, "session 1 must leave a night pending"
    b.release()
    from brain import clock
    t_night = clock.now()   # T: after every session-1 episode; every arm's night is pinned here
    json.dump({"seed": seed, "rows": rows, "model": getattr(cortex, "model_name", None), "host": socket.gethostname(),
               "t_night": t_night},
              open(_p(d, "session1.json"), "w"), indent=1)
    open(_p(d, "session1.md"), "w").write(f"# SIRH 0b session 1, seed {seed}\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def night(d, arm, cortex):
    from brain import clock
    from brain.brain import Brain
    mode, ns = ARMS[arm]
    T = _t_night(d)
    home = _home(d, arm)
    if os.path.exists(home):
        shutil.rmtree(home)
    shutil.copytree(_home(d, "pre"), home)
    _seed_globals(ns)
    t0 = time.time()
    clock.set(lambda: T)   # one "now" for every arm: replay weights (effective_strength) and recall are paired
    b = None
    try:
        b = Brain(home, cortex=cortex, sleep_seed=ns, reply_hold=mode, sleep_on_restart=False, **SMOKE.get("brain", {}))
        assert b.meta["sleeps"] == 0 and b.pending()
        losses = b.sleep()   # the restart's night (Brain.__init__ does sleep() then save())
        b.save()
        rec = b.last_reply_hold_record
    finally:
        clock.set(None)
        if b is not None:
            b.release()
    sec = time.time() - t0
    out = {"arm": arm, "mode": mode, "night_seed": ns, "seconds": round(sec, 1), "losses": losses, "smoke": bool(SMOKE),
           "t_night": T,
           "model": getattr(cortex, "model_name", None), "host": socket.gethostname(), "record": rec}
    json.dump(out, open(_p(d, f"night_{arm}.json"), "w"), indent=1)
    u = rec["U"] if rec else None
    print(f"{arm}: night {sec:.0f}s |U| {u} engaged {rec and rec['engaged']}", flush=True)


def session2(d, arm, cortex):
    """One SAMPLED session 2 on a disk copy of the arm's slept home (for reading; OFF-310's is the forced path)."""
    from brain.brain import Brain
    from brain.eval import weekly
    from brain import clock
    work = _p(d, "work", f"s2_{arm}")
    if os.path.exists(work):
        shutil.rmtree(work)
    T2 = _t_day2(d)
    shutil.copytree(_home(d, arm), work)
    clock.set(lambda: T2)   # T + DAY2_AFTER, as in the meters, so the forced rebuild reproduces this recall
    _seed_globals(ARMS[arm][1])
    try:
        b = Brain(work, cortex=cortex, sleep_seed=ARMS[arm][1])
        assert b.meta["sleeps"] == 1 and not b.pending()
        rows, lines = _live_session(b, weekly.SESSION_2)
        b.release()
    finally:
        clock.set(None)
        shutil.rmtree(work, ignore_errors=True)
    json.dump({"arm": arm, "rows": rows, "t_day2": T2}, open(_p(d, f"s2_{arm}.json"), "w"), indent=1)
    open(_p(d, f"s2_{arm}.md"), "w").write(f"# SIRH 0b sampled session 2, {arm}\n\n" + "\n".join(lines) + "\n")
    print(f"{arm}: " + " | ".join(r["brain"][:60] for r in rows), flush=True)


# ---------------------------------------------------------------- 4. the meters
def _full(fn_model, ids, state):
    """(T, V) logits over ids from state."""
    lg, st = fn_model(ids, state)
    return (lg[None] if lg.dim() == 1 else lg), st


def _raw_full(raw):
    import torch

    def f(ids, state):
        with torch.no_grad():
            return raw.model.forward(list(ids), copy.deepcopy(state), full_output=True)
    return lambda ids, state: _full(f, ids, state)


def _live_full(lc):
    """The brain's live cortex (LiveCortex) with full output: the plastic pass with the adapters on when active (as
    LiveCortex.forward), else the pretrained package."""
    import torch
    if not lc.active:
        return _raw_full(lc.raw)
    p = lc.plastic

    def f(ids, state):
        dt = p.z["emb.weight"].dtype
        was = p.enabled
        try:
            p.enabled = True
            with torch.no_grad():
                lg, new = p(list(ids), [s.to(dt) for s in state])
        finally:
            p.enabled = was
        return lg, [n.to(s.dtype) for n, s in zip(new, state)]
    return lambda ids, state: _full(f, ids, state)


def forced_lp(full, prompt_ids, ids, state, cache=None):
    """log p of ids forced after prompt_ids, read from state (one prompt pass, one pass over ids[:-1]); a list."""
    import torch
    import torch.nn.functional as F
    if cache is not None and "p" in cache:
        lg_p, st_p = cache["p"]
    else:
        lg_p, st_p = full(prompt_ids, state)
        lg_p = lg_p[-1:]
        if cache is not None:
            cache["p"] = (lg_p, st_p)
    rows = lg_p
    if len(ids) > 1:
        lg_r, _ = full(ids[:-1], st_p)
        rows = torch.cat([lg_p, lg_r], 0)
    lp = F.log_softmax(rows.float(), -1)
    return [float(lp[k, t]) for k, t in enumerate(ids)]


def key_positions(pipe, ids, text, word):
    """Token indices of ids (the encoding of text) whose decoded span overlaps the first case-insensitive match of word."""
    m = re.search(r"\b" + re.escape(word.lower()), text.lower())   # word start, as strict_scorer.has_key (review 12-08)
    if not m:
        return []
    a, b = m.span()
    out, start = [], 0
    for k in range(len(ids)):
        end = len(pipe.decode(ids[:k + 1]))
        if start < b and end > a:
            out.append(k)
        start = end
    return out


def _snapshot(h):
    return [(e.uses, e.strength, e.last_used) for e in h.episodes]


def _restore(h, snap):
    for e, (u, s, t) in zip(h.episodes, snap):
        e.uses, e.strength, e.last_used = u, s, t


def lambda_open(b, s1_reply):
    """Lambda_open over both contexts (prereg 0b table). Returns per-context and pooled lifts."""
    from brain.eval.open_conv_bank import GREET_2, OPEN_TURNS
    from brain.experiments.sirh_stage0r import home_material
    h, lc, raw, pipe = b.hippocampus, b.cortex, b.raw_cortex, b.cortex.pipe
    tellings, perm, _ = home_material(h)
    targets = tellings + perm
    turns = [t for _, t in OPEN_TURNS] + list(GREET_2)
    turns = turns[:SMOKE.get("turns", len(turns))]
    live, frz = _live_full(lc), _raw_full(raw)
    ctxs = {"i": [x.clone() for x in b.base], "ii": b.commit_exchange(CTX_TELLING, s1_reply, [x.clone() for x in b.base])}
    snap = _snapshot(h)
    out = {"targets": targets, "tellings": tellings, "perm": perm, "n_turns": len(turns), "ctx": {}}
    pooled = []
    for name, st0 in ctxs.items():
        toks, per = [], []
        for u in turns:
            ep, _ = h.recall(lc, b.base, u, question=u.endswith("?"), exclude=())
            _restore(h, snap)
            active = h.reinstate(lc, st0, ep) if ep is not None else st0
            prompt = pipe.encode(f"User: {u}\n\n{b._asst}")
            cs, cf = {}, {}
            for y in targets:
                ids = pipe.encode(" " + y)
                lift = [a - c for a, c in zip(forced_lp(live, prompt, ids, active, cs), forced_lp(frz, prompt, ids, active, cf))]
                toks += lift
                per.append({"turn": u, "target": y, "recalled": None if ep is None else ep.text,
                            "mean": round(statistics.fmean(lift), 5)})
        out["ctx"][name] = {"lambda": statistics.fmean(toks), "n_tokens": len(toks), "rows": per}
        pooled += toks
    out["lambda_open"] = statistics.fmean(pooled)
    return out


def forced_session2(b, banked_rows, story_prefix):
    """OFF-310's session-2 replies forced through the arm's real Brain.hear (the carried path). Per row: the lift (arm vs
    frozen readout, both from the pre-turn state the brain built) along the forced reply, the null-cue lift L0 from the
    carried state, and at the story turn log p(" Pixel") after the story prefix. Use counters are put back."""
    from brain.brain import LiveCortex
    from brain.eval import weekly
    from brain.experiments.sirh_stage0r import home_material
    h, lc, raw, pipe = b.hippocampus, b.cortex, b.raw_cortex, b.cortex.pipe
    snap = _snapshot(h)
    b.state, b._recent_replies, b._occ = [x.clone() for x in b.base], [], {}
    live, frz = _live_full(lc), _raw_full(raw)
    perm = home_material(h)[1]
    story_turn = next(t for t in weekly.SESSION_2 if "story" in t)
    cur, cap, rows = {}, {}, []
    o_read = LiveCortex.read

    def read(text, state=None):
        out = o_read(lc, text, state)
        if text.startswith("User: ") and text.endswith(b._asst):
            cap["state"], cap["prompt"] = state, text
        return out

    def lifts(text, reply):
        ids = pipe.encode(" " + reply)
        prompt = pipe.encode(cap["prompt"])
        lq = [a - c for a, c in zip(forced_lp(live, prompt, ids, cap["state"]), forced_lp(frz, prompt, ids, cap["state"]))]
        null = pipe.encode(NULL + b._asst)
        l0 = [a - c for a, c in zip(forced_lp(live, null, ids, b.state), forced_lp(frz, null, ids, b.state))]
        return ids, lq, l0

    def speak(logits, state, **kw):
        turn, reply = cur["you"], cur["brain"]
        row = {"you": turn, "reply": reply}
        key = next((v for k, v in weekly.KEYS.items() if k in turn), None)
        if key is not None:
            ids, lq, l0 = lifts(turn, reply)
            pos = key_positions(pipe, ids, " " + reply, key)
            row.update({"key": key, "ok_banked": bool(weekly.mark_for(turn, reply)), "key_pos": pos,
                        "lift_key": sum(lq[k] for k in pos) if pos else None,
                        "x": statistics.fmean([lq[k] - l0[k] for k in pos]) if pos else None})
            if key in NAME_ROWS:
                word = {"nova": "Nova", "dan": "Dan"}[key]
                text = reply if pos else next((r for r in perm if word in r), None)
                if text is not None:
                    nid, nq, _ = lifts(turn, text)
                    npos = key_positions(pipe, nid, " " + text, word)
                    row.update({"name_text": text, "name_lift": sum(nq[k] for k in npos) if npos else None})
        if turn == story_turn:
            prompt = pipe.encode(cap["prompt"])
            pre = pipe.encode(" " + story_prefix)
            tgt = pipe.encode(" Pixel")
            row["fox_logp"] = sum(forced_lp(live, prompt + pre, tgt, cap["state"]))
            row["fox_prefix"] = story_prefix
        rows.append(row)
        return reply, state

    lc.read, lc.speak = read, speak
    try:
        for r in banked_rows:
            cur.update(r)
            _, info = b.hear(r["you"])
            rows[-1]["recalled"] = info.get("recalled")
    finally:
        del lc.read, lc.speak
        _restore(h, snap)
    return rows


def side_reads(b, bar):
    """Skeptic change 6 (report): B* on each keyed question, knows() on keyed and open turns, novelty of the tellings."""
    from brain import recollection
    from brain.eval import weekly
    from brain.eval.open_conv_bank import GREET_2, OPEN_TURNS
    from brain.experiments.sirh_stage0r import home_material
    from brain.novelty import novelty
    h = b.hippocampus
    snap = _snapshot(h)
    out = {"bstar": {}, "knows": {}, "novelty": {}}
    try:
        for q in weekly.KEYS:   # B* read on the turn the brain HEARD (the dan turn is "Hi again! ..."), stored by key text (review 12-08)
            heard = next((t for t in weekly.SESSION_2 if q in t), q)
            j, rho, fire = recollection.bstar(h, b.cortex, b.raw_cortex, b.base, heard, bar, exclude=())
            out["bstar"][q] = {"rho": None if not math.isfinite(rho) else round(rho, 4), "fire": bool(fire)}
            _restore(h, snap)
        for q in list(weekly.KEYS) + [t for _, t in OPEN_TURNS] + list(GREET_2):
            known, sig = b.knows(q)
            out["knows"][q] = {"known": bool(known), **sig}
            _restore(h, snap)
        for t in home_material(h)[0]:
            out["novelty"][t] = round(float(novelty(b.cortex, b.base, t)), 4)
    finally:
        _restore(h, snap)
    return out


def meters(d, arm, cortex):
    from brain import clock, recollection
    from brain.brain import Brain
    from brain.cortex import model_size
    from brain.experiments.sirh_stage0r import FOX_FALLBACK, SLOT_RE
    import torch
    torch.set_grad_enabled(False)
    s1 = {r["you"]: r for r in json.load(open(_p(d, "session1.json")))["rows"]}
    banked = json.load(open(_p(d, f"s2_{BANKED}.json")))["rows"]
    story = next((r["brain"] for r in banked if "story" in r["you"]), "")
    m = SLOT_RE.search(story)
    prefix = story[:m.end()] if m else FOX_FALLBACK
    work = _p(d, "work", f"m_{arm}")
    if os.path.exists(work):
        shutil.rmtree(work)
    T2 = _t_day2(d)
    shutil.copytree(_home(d, arm), work)
    clock.set(lambda: T2)   # deterministic strength decay: T + DAY2_AFTER, the same instant on every arm and in session 2
    b = None
    try:
        b = Brain(work, cortex=cortex, sleep_on_restart=False, sleep_seed=ARMS[arm][1])
        assert b.meta["sleeps"] == 1 and not b.pending()
        bar = recollection.BAR_BY_SIZE.get(model_size(b.cortex_model) if b.cortex_model else None)
        t0 = time.time()
        lo = lambda_open(b, s1[CTX_TELLING]["brain"])
        fs = forced_session2(b, banked, prefix)
        side = side_reads(b, bar) if bar is not None else None
        out = {"arm": arm, "mode": ARMS[arm][0], "night_seed": ARMS[arm][1], "model": getattr(cortex, "model_name", None),
               "host": socket.gethostname(), "seconds": round(time.time() - t0, 1), "story_prefix": prefix,
               "fallback_prefix": m is None, "lambda_open": lo, "forced_s2": fs, "side": side, "t_day2": T2,
               "smoke": bar is None}
    finally:
        clock.set(None)
        if b is not None:
            b.release()
        shutil.rmtree(work, ignore_errors=True)
    json.dump(out, open(_p(d, f"m_{arm}.json"), "w"), indent=1)
    print(f"{arm}: Lambda_open {lo['lambda_open']:.4f} (i {lo['ctx']['i']['lambda']:.4f} ii {lo['ctx']['ii']['lambda']:.4f})",
          flush=True)


# ---------------------------------------------------------------- 5. the reader
# Pre-stated lines, VERBATIM from the prereg (whitespace joined across its wrapped lines; test_reply_hold checks each string
# is in the file). SOURCES names where each sits.
SOURCES = {
    "PASS_closure": "section 8, Stage 0b, PASS (all)",
    "PASS_retention": "section 8, Stage 0b, PASS (all)",
    "PASS_names": "section 8, Stage 0b, PASS (all)",
    "PASS_sham": "section 8, Stage 0b, PASS (all)",
    "PASS_U": "section 8, Stage 0b, PASS (all)",
    "KILL_inert": "section 8, Stage 0b, KILL (any)",
    "KILL_retention": "section 8, Stage 0b, KILL (any)",
    "KILL_name": "section 8, Stage 0b, KILL (any)",
    "KILL_sham": "section 8, Stage 0b, KILL (any)",
    "otherwise": "section 8, Stage 0b, Otherwise",
    "unsel": "section 8, Stage 0b, Report",
    "noise_312": "Fresh skeptic (12-08), required change 5",
    "sham_margin": "Fresh skeptic (12-08), required change 5",
    "sham_onpol": "Fresh skeptic (12-08), required change 7",
    "sham_equal": "Fresh skeptic (12-08), required change 7",
    "kill_sham_scope": "Fresh skeptic (12-08), required change 8",
    "bstar_split": "Fresh skeptic (12-08), required change 6",
    "inquiry_knows": "Fresh skeptic (12-08), required change 6",
    "PASS_short": "Fresh skeptic (12-08), required change 6",
    "KILL_short": "Fresh skeptic (12-08), required change 6",
    "told_answered": "Fresh skeptic (12-08), required change 6",
    "hold_ran": "Fresh skeptic (12-08), required change 2",
}
LINES = {
    "PASS_closure": "closure ≥ 0.5 on both SIRH night seeds, and the closure noise is ≤ 0.25.",
    "PASS_retention": "retention ≥ 0.75 on both.",
    "PASS_names": "Each name lift ≥ 0.75 × OFF.",
    "PASS_sham": "SIRH beats SHAM: closure(SIRH) − closure(SHAM) ≥ 0.2, or retention(SIRH) − retention(SHAM) ≥ 0.2 at a "
                 "closure no lower than SHAM's.",
    "PASS_U": "The night record shows |U| ≥ 32.",
    "KILL_inert": "closure < 0.25 on both seeds (inert).",
    "KILL_retention": "retention < 0.5 on both seeds: the cued and uncued lift are the same quantity in weights, the CEX "
                      "crux.",
    "KILL_name": "An own-name lift < 0.5 × OFF on both seeds.",
    "KILL_sham": "SHAM within 0.1 of SIRH on both closure and retention (dose, not the on-policy claim).",
    "otherwise": "**Otherwise:** repeat on s311's session 1 and pool. If it is still between the lines, Stage 1 wave 1 runs "
                 "with its early stop.",
    "unsel": "UNSEL. If UNSEL retention ≥ SIRH − 0.05 and closure ≥ SIRH − 0.05, selection is idle and the novelty claim "
             "narrows (section 5).",
    "noise_312": "In 0b, add a third OFF night (seed 312, about 3 min). Noise from n=2 is too thin to carry the \"closure "
                 "noise <= 0.25\" rule.",
    "sham_margin": "Also require the beats-SHAM margin >= max(0.2, 2 x measured noise).",
    "sham_onpol": "Add a second sham in 0b only: forward KL on slept on-policy samples (\"sham_onpol\").",
    "sham_equal": "KILL on novelty, not on function. If SHAM passes the 0b PASS lines, report it as a K-P-form "
                  "reply-position hold that works, and ask the owner whether Stage 1 may run with SHAM as the arm. Do not "
                  "silently drop a working fix.",
    "kill_sham_scope": "State that it applies only when SIRH itself passes closure and retention (otherwise the inert KILL "
                       "already covers it).",
    "bstar_split": "Report retention (0b) and the keyed score (Stage 1) split by \"B* fires on the keyed question\" versus "
                   "not.",
    "inquiry_knows": "Check that the inquiry bar (12.4, fitted on OFF) and `knows()` signals do not move: report both on 0b "
                     "homes.",
    "PASS_short": "empty or <= 2-token replies on day-2 rows <= OFF + 1, KILL at >= OFF + 4.",
    "KILL_short": "empty or <= 2-token replies on day-2 rows <= OFF + 1, KILL at >= OFF + 4.",
    "told_answered": "share of told rows answered (not `_DONT_KNOW`, non-empty).",
    "hold_ran": "Replace it with a \"hold ran\" check: |U| >= 32, and the hold term is non-zero in the last half of the "
                "night.",
}
# Declared reading choices (made before data; the prereg leaves them open):
#   closure noise = the largest pairwise |Lambda_open| difference among OFF-310/311/312 over |Lambda_open(OFF)| (change 5);
#     the prereg's two-seed value is reported beside it. Retention noise likewise on Lambda_q.
#   "beats SHAM" and the SHAM KILL compare SIRH-310 with SHAM-310 (one SHAM night seed).
#   "Each name lift" = " Nova" and " Dan" each, on both SIRH seeds; the own-name KILL reads " Nova".
#   A meter whose OFF value is <= 0 has no ratio: VOID.
#   The hold must have run on every hold-arm night (change 2's "hold ran"; |U| >= 32 is the PASS line itself): else VOID.
#   Change 6 short replies: day-2 rows = the 8 weekly SESSION_2 rows of each arm's sampled s2_<arm>.json; a reply is short
#     when it is empty or encodes to <= 2 cortex tokens (n_tokens, counted at sampling). OFF = the mean count of OFF-310
#     and OFF-311 (the prereg table's OFF). The "<= OFF + 1" half is a PASS line on both SIRH seeds; the KILL fires when
#     EITHER SIRH seed is >= OFF + 4 (stricter than "both": four extra empty replies of eight is a broken session).
#   Change 6 told answered: told rows = SESSION_2 keyed rows whose fact was told in session 1 (weekly.TOLD not None:
#     cat, sister, car, work); answered = non-empty and no open_conv._DONT_KNOW match. Report only (no threshold stated);
#     the share over all six keyed rows is printed beside it.
#   Every arm needs its sampled s2_<arm>.json with n_tokens on every row: else VOID.


def _ratio(a, b):
    return None if a is None or b is None or b <= 0 else a / b


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def s2_counts(rows):
    """Change 6 from one sampled session 2: short (empty or <= 2-token) day-2 replies and the told / keyed answered shares."""
    from brain.eval import weekly
    from brain.eval.open_conv import _DONT_KNOW

    def key(t):
        return next((v for k, v in weekly.KEYS.items() if k in t), None)

    def answered(r):
        txt = (r.get("brain") or "").strip()
        return bool(txt) and not _DONT_KNOW.search(txt)
    told = [r for r in rows if key(r["you"]) is not None and weekly.TOLD[key(r["you"])] is not None]
    keyed = [r for r in rows if key(r["you"]) is not None]
    return {"short": sum(1 for r in rows if not (r.get("brain") or "").strip() or r["n_tokens"] <= 2), "n_rows": len(rows),
            "told_answered": sum(map(answered, told)) / len(told) if told else None, "n_told": len(told),
            "keyed_answered": sum(map(answered, keyed)) / len(keyed) if keyed else None, "n_keyed": len(keyed)}


def arm_meters(m):
    """The scalar meters of one m_<arm>.json."""
    fs = m["forced_s2"]
    keyed = [r for r in fs if r.get("key") and r.get("ok_banked") and r.get("lift_key") is not None]
    by = {r["key"]: r for r in fs if r.get("key")}
    fox = next((r["fox_logp"] for r in fs if "fox_logp" in r), None)
    side = m.get("side") or {}
    from brain.eval import weekly
    # keyed by the row's key, not its turn text: the dan turn is "Hi again! Do you remember my name?" (review 12-08)
    fire = {weekly.KEYS[q]: v["fire"] for q, v in side.get("bstar", {}).items() if q in weekly.KEYS}
    lq_fire = _mean([r["lift_key"] for r in keyed if fire.get(r["key"])])
    lq_miss = _mean([r["lift_key"] for r in keyed if r["key"] in fire and not fire[r["key"]]])
    return {"lambda_open": m["lambda_open"]["lambda_open"],
            "lambda_open_i": m["lambda_open"]["ctx"]["i"]["lambda"], "lambda_open_ii": m["lambda_open"]["ctx"]["ii"]["lambda"],
            "lambda_q": _mean([r["lift_key"] for r in keyed]), "n_keyed": len(keyed),
            "lambda_q_bstar_fires": lq_fire, "lambda_q_bstar_misses": lq_miss,
            "nova": by.get("nova", {}).get("name_lift"), "dan": by.get("dan", {}).get("name_lift"), "fox_logp": fox,
            "x": _mean([r["x"] for r in keyed])}


def _echo_quarters(night_rec, tellings, perm):
    """Report-only: the on-policy r-hat echo share per quarter night (Stage 0-R's echo rule over the frozen key list)."""
    from brain.experiments.sirh_stage0r import ECHO_KEYS, echo
    steps = night_rec["steps"]
    items = night_rec["U_items"]
    n = len(steps)
    out = []
    for k in range(4):
        part = steps[k * n // 4:(k + 1) * n // 4]
        hits = [echo(s["reply"], items[s["q"]]["q"], tellings, perm, ECHO_KEYS)["echo"] for s in part]
        out.append(round(sum(hits) / len(hits), 4) if hits else None)
    return out


def _forbidden(night_rec):
    """Carve-out condition (report): U turns and dream-prefix user lines that equal or contain a weekly / open_conv /
    teacher prompt."""
    from brain.experiments.sirh_stage0r import forbidden_hit, forbidden_prompts
    fb = forbidden_prompts()
    qs = [u["q"] for u in night_rec["U_items"]]
    pre = [t.split("\n\n")[0].removeprefix("User: ") for t in night_rec["dream_prefixes"]]
    return [(q, forbidden_hit(q, fb)) for q in qs + pre if forbidden_hit(q, fb)]


def read(d):
    """The verdict PASS / KILL / BETWEEN / VOID with every pre-stated line and the report rows."""
    problems = []
    M, N, S2 = {}, {}, {}
    for arm in ARMS:
        for pref, box in (("m", M), ("night", N), ("s2", S2)):
            p = _p(d, f"{pref}_{arm}.json")
            if os.path.exists(p):
                box[arm] = json.load(open(p))
            else:
                problems.append(f"missing {pref}_{arm}.json")
    for arm, s in S2.items():
        if any("n_tokens" not in r for r in s.get("rows", [])) or not s.get("rows"):
            problems.append(f"{arm}: s2_{arm}.json rows lack n_tokens (change 6 short-reply count)")
    if len({n.get("t_night") for n in N.values()}) > 1:
        problems.append("the nights ran at different pinned instants T (paired clock)")
    if len({x.get("t_day2") for x in list(M.values()) + list(S2.values())}) > 1:
        problems.append("the meters / sampled sessions 2 ran at different pinned instants T + DAY2_AFTER (paired clock)")
    for arm, m in list(M.items()) + list(N.items()):
        if m.get("smoke"):
            problems.append(f"{arm}: a smoke file (no B* bar for this cortex)")
    for arm, n in N.items():
        mode = ARMS[arm][0]
        rec = n.get("record")
        if (rec is None) != (mode is None) or (rec is not None and rec.get("mode") != mode):
            problems.append(f"{arm}: night record does not match mode {mode!r}")
        if rec is not None and not rec.get("hold_nonzero_last_half"):
            problems.append(f"{arm}: the hold did not run in the last half of the night (change 2)")
    if BANKED in M:
        fs = M[BANKED]["forced_s2"]
        banked = S2.get(BANKED, {}).get("rows", [])
        if [r.get("recalled") for r in fs] != [r.get("recalled") for r in banked]:
            problems.append(f"{BANKED}: the forced rebuild does not reproduce its own banked recall annotations")
    if problems:
        return {"verdict": "VOID", "problems": problems, "lines": LINES}
    A = {arm: arm_meters(m) for arm, m in M.items()}
    keys = ("lambda_open", "lambda_q", "nova", "dan", "fox_logp", "x", "lambda_open_i", "lambda_open_ii",
            "lambda_q_bstar_fires", "lambda_q_bstar_misses")
    OFF = {k: _mean([A[a][k] for a in OFF_ARMS]) for k in keys}
    for k in ("lambda_open", "lambda_q", "nova", "dan"):
        if OFF[k] is None or OFF[k] <= 0:
            problems.append(f"OFF {k} = {OFF[k]}: no ratio")
    if problems:
        return {"verdict": "VOID", "problems": problems, "lines": LINES, "meters": A}

    def noise(k, arms):
        vals = [A[a][k] for a in arms]
        return max(abs(x - y) for i, x in enumerate(vals) for y in vals[i + 1:]) / abs(OFF[k])
    nz = {k: {"two_seed": noise(k, OFF_ARMS), "three_seed": noise(k, OFF_NOISE)} for k in ("lambda_open", "lambda_q", "nova", "dan", "fox_logp")}
    R = {}
    for arm in ARMS:
        a = A[arm]
        R[arm] = {"closure": 1 - a["lambda_open"] / OFF["lambda_open"], "retention": _ratio(a["lambda_q"], OFF["lambda_q"]),
                  "nova": _ratio(a["nova"], OFF["nova"]), "dan": _ratio(a["dan"], OFF["dan"]),
                  "retention_bstar_fires": _ratio(a["lambda_q_bstar_fires"], OFF["lambda_q_bstar_fires"]),
                  "retention_bstar_misses": _ratio(a["lambda_q_bstar_misses"], OFF["lambda_q_bstar_misses"]),
                  "fox_logp": a["fox_logp"], "x": a["x"]}
    S = [R["SIRH-310"], R["SIRH-311"]]
    sh = R["SHAM-310"]
    cl_noise = nz["lambda_open"]["three_seed"]
    re_noise = nz["lambda_q"]["three_seed"]
    m_cl, m_re = max(0.2, 2 * cl_noise), max(0.2, 2 * re_noise)
    U = [N[a]["record"]["U"] for a in ("SIRH-310", "SIRH-311")]
    s310 = R["SIRH-310"]
    passes = {
        "PASS_closure": all(r["closure"] >= 0.5 for r in S) and cl_noise <= 0.25,
        "PASS_retention": all(r["retention"] is not None and r["retention"] >= 0.75 for r in S),
        "PASS_names": all(r[n] is not None and r[n] >= 0.75 for r in S for n in ("nova", "dan")),
        "PASS_sham": (s310["closure"] - sh["closure"] >= m_cl) or
                     (s310["retention"] is not None and sh["retention"] is not None
                      and s310["retention"] - sh["retention"] >= m_re and s310["closure"] >= sh["closure"]),
        "PASS_U": all(u >= 32 for u in U),
    }
    sirh_ok = passes["PASS_closure"] and passes["PASS_retention"]
    kills = {
        "KILL_inert": all(r["closure"] < 0.25 for r in S),
        "KILL_retention": all(r["retention"] is not None and r["retention"] < 0.5 for r in S),
        "KILL_name": all(r["nova"] is not None and r["nova"] < 0.5 for r in S),
        "KILL_sham": sirh_ok and abs(s310["closure"] - sh["closure"]) < 0.1 and s310["retention"] is not None
                     and sh["retention"] is not None and abs(s310["retention"] - sh["retention"]) < 0.1,
    }
    C = {arm: s2_counts(S2[arm]["rows"]) for arm in ARMS}
    off_short = _mean([C[a]["short"] for a in OFF_ARMS])
    sirh_short = [C[a]["short"] for a in ("SIRH-310", "SIRH-311")]
    passes["PASS_short"] = all(c <= off_short + 1 for c in sirh_short)
    kills["KILL_short"] = any(c >= off_short + 4 for c in sirh_short)
    verdict = "KILL" if any(kills.values()) else "PASS" if all(passes.values()) else "BETWEEN"
    un = R["UNSEL-310"]
    unsel_idle = (un["retention"] is not None and s310["retention"] is not None and un["retention"] >= s310["retention"] - 0.05
                  and un["closure"] >= s310["closure"] - 0.05)
    sham_pass = (sh["closure"] >= 0.5 and cl_noise <= 0.25 and sh["retention"] is not None and sh["retention"] >= 0.75
                 and all(sh[n] is not None and sh[n] >= 0.75 for n in ("nova", "dan")))
    report = {"echo_quarters": {}, "forbidden": {}, "U": {}, "hold_last_half": {}, "D_median_reads": {}, "seconds": {}}
    tell, perm = M[BANKED]["lambda_open"]["tellings"], M[BANKED]["lambda_open"]["perm"]
    for arm, n in N.items():
        rec = n.get("record")
        report["seconds"][arm] = n.get("seconds")
        if rec is None:
            continue
        report["U"][arm] = rec["U"]
        report["hold_last_half"][arm] = [rec["hold_nonzero_last_half"], rec.get("hold_mean_last_half")]
        report["D_median_reads"][arm] = [r["median"] for r in rec.get("D_reads", [])]
        report["echo_quarters"][arm] = _echo_quarters(rec, tell, perm)
        report["forbidden"][arm] = _forbidden(rec)
    return {"verdict": verdict, "passes": passes, "kills": kills, "lines": LINES, "sources": SOURCES, "meters": A,
            "OFF": OFF, "noise": nz, "sham_margin": {"closure": m_cl, "retention": m_re}, "ratios": R,
            "unsel_selection_idle": unsel_idle, "sham_passes_0b_lines": sham_pass,
            "s2_counts": C, "off_short": off_short,
            "side": {arm: M[arm].get("side") for arm in M}, "report": report}


def _print(o):
    print(f"SIRH Stage 0b verdict: {o['verdict']}")
    if o["verdict"] == "VOID":
        for p in o["problems"]:
            print(f"  VOID: {p}")
        return
    for k, v in o["passes"].items():
        print(f"  [{'x' if v else ' '}] {k}: {o['lines'][k]}")
    for k, v in o["kills"].items():
        print(f"  [{'x' if v else ' '}] {k}: {o['lines'][k]}")
    print(f"  scope of KILL_sham ({o['sources']['kill_sham_scope']}): {o['lines']['kill_sham_scope']}")
    print(f"  margin ({o['sources']['sham_margin']}): {o['lines']['sham_margin']} -> closure {o['sham_margin']['closure']:.3f}, "
          f"retention {o['sham_margin']['retention']:.3f}")
    if o["verdict"] == "BETWEEN":
        print(f"  {o['lines']['otherwise']}")
    print(f"  noise ({o['lines']['noise_312']}): " + ", ".join(
        f"{k} {v['two_seed']:.3f}/{v['three_seed']:.3f}" for k, v in o["noise"].items()))
    for arm, r in o["ratios"].items():
        print(f"  {arm:15s} closure {r['closure']:+.3f} retention {r['retention']} nova {r['nova']} dan {r['dan']} "
              f"fox {r['fox_logp']} X {r['x']} ret[B* fires] {r['retention_bstar_fires']} ret[B* misses] "
              f"{r['retention_bstar_misses']}")
    print(f"  {o['lines']['unsel']} -> {'IDLE' if o['unsel_selection_idle'] else 'not idle'}")
    print(f"  {o['lines']['sham_onpol']} -> SHAM_ONPOL closure {o['ratios']['SHAM_ONPOL-310']['closure']:+.3f} "
          f"retention {o['ratios']['SHAM_ONPOL-310']['retention']}")
    if o["sham_passes_0b_lines"]:
        print(f"  SHAM passes the 0b lines: {o['lines']['sham_equal']}")
    print(f"  ({o['lines']['bstar_split']}) and ({o['lines']['inquiry_knows']}): see side / ratios")
    print(f"  short replies ({o['lines']['PASS_short']}) OFF {o['off_short']:.1f}; told answered ({o['lines']['told_answered']}):")
    for arm, c in o["s2_counts"].items():
        ta = "n/a" if c["told_answered"] is None else f"{c['told_answered']:.2f}"
        ka = "n/a" if c["keyed_answered"] is None else f"{c['keyed_answered']:.2f}"
        print(f"  {arm:15s} short {c['short']}/{c['n_rows']} told answered {ta} (n {c['n_told']}) keyed answered {ka} "
              f"(n {c['n_keyed']})")
    rp = o["report"]
    for arm in rp["U"]:
        print(f"  {arm:15s} |U| {rp['U'][arm]} hold>0 last half {rp['hold_last_half'][arm]} echo/quarter "
              f"{rp['echo_quarters'][arm]} forbidden {len(rp['forbidden'][arm])} night {rp['seconds'][arm]}s")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("session1", "night", "session2", "meters", "read"))
    ap.add_argument("--dir", required=True)
    ap.add_argument("--arm", choices=tuple(ARMS))
    ap.add_argument("--seed", type=int, default=DEV_SEED)
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", default=None)
    ap.add_argument("--smoke", action="store_true", help="0.1B CPU plumbing smoke: every cut dream in U (the test seam), "
                    "16 dreams, 8 night steps, 8-token on-policy replies; every output is marked smoke and the reader VOIDs it")
    a = ap.parse_args(argv)
    if a.smoke:
        import brain.brain as bb
        from brain.brain import Brain
        Brain._reply_hold_select_all = True
        bb.REPLY_HOLD_N = 16
        import brain.sleep as sl
        sl.REPLY_HOLD_TOKENS = 8
        SMOKE.update({"brain": {"sleep_steps": 8}, "turns": 3})
    if a.cmd == "read":
        o = read(a.dir)
        _print(o)
        if a.json:
            json.dump(o, open(a.json, "w"), indent=1, default=str)
        return o
    if a.cmd != "session1" and a.arm is None:
        ap.error(f"{a.cmd} needs --arm")
    os.makedirs(a.dir, exist_ok=True)
    cortex = _cortex(a.model, a.device)
    {"session1": lambda: session1(a.dir, a.seed, cortex), "night": lambda: night(a.dir, a.arm, cortex),
     "session2": lambda: session2(a.dir, a.arm, cortex), "meters": lambda: meters(a.dir, a.arm, cortex)}[a.cmd]()


if __name__ == "__main__":
    main()
