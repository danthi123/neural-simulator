# Capability: Sleep consolidation
# Record: brain/research/2026-12-01-rescope-plan.md (Study 1; "Review status": the leak-fixed H-key vs H-cost diagnostic)
# Expected-fail: at 0.1B the day's hippocampus-on answers may be mostly wrong or first-person echoes (48 episodes,
#   confusables), so q_own has few right rows to keep; then the question-keyed arm cannot show H-key whatever the cost
#   law, and the read is UNDEFINED for that seed, not H-cost. A negative is a verdict on this question-keyed replay
#   (plain answer-span CE on the lived reply, rank adapters, one night), not on keyed storage.
"""Question-keyed sleep vs telling replay at matched drift (EXPLORE explore_qkey_01b). One question: does a night that
trains on the brain's real asked questions and its own answers store facts at lower language-drift cost than telling
replay (H-key), or on the same band (H-cost)?

Day (per seed; all arms share it). FACTS48 (brain/experiments/facts_bank.py) in a seeded order; n_facts are told
(default 48), the first half of them is the ASKED set, the rest TOLD-ONLY. The brain hears each telling and the
hippocampus stores it (Hippocampus.store, the telling format Brain.hear stores). Then each asked fact is asked ONCE in
its bank question (field 1, the same-words question), hippocampus on: pattern completion from the question, the winner
reinstated into the birth state at Hippocampus.GAIN (4.0, the 0.1B gain), and the cortex speaks its reply with
Cortex.speak (Brain.hear's call and penalties, but greedy, temperature 0, so every job of a seed gets the same day across
nodes; max_tokens 48; `day_sha` in the unit checks it). That reply is the brain's own answer.

Night (one arm per job; all arms on the gradient_rank parameterisation: A from 0, B fixed random, Adam, KL to the
pretrained cortex on GENERIC, the same RNG draws as brain.sleep.sleep):
- tell_ref: the tellings replayed, every token (three_factor_sleep.gradient_rank_sleep with brain.sleep.sleep: the
  registered gradient_rank night itself).
- q_own: the asked question plus the brain's own day answer, CE on the answer tokens only (sleep_retrieval.encode_pair
  layout: "User: {q}\\n\\nAssistant:" + " " + answer + "\\n\\n"; the answer and its end are trained, plain mean CE). Rows
  whose answer is empty or a first-person copy of the telling (strict_scorer.is_echo) are dropped. Hippocampus off
  during the night (the reply was spoken hippocampus on); no reinstated-cortex teacher.
- q_sham: the same kept questions, each paired with ANOTHER kept row's answer (a seeded derangement): same texts, wrong
  pairing; it must not beat tell_ref (else the instrument rewards the question frame, not the fact).
- tell_plus_q: tellings and q_own rows in one pool, run until the trained-token count reaches tell_ref's for that seed
  (computed from tell_ref's own draws), capped at 2 x steps.
q_own and q_sham run tell_ref's steps (same optimizer and keep steps); their trained-token counts are recorded.

Test (hippocampus off; sleep_probe.ask greedy, the key rule of sleep_probe.evaluate: an answer key in the reply):
- asked facts: the bank's light rewording (field 2), a question never trained in any arm (checked at run time), and
  the same-words question (field 1; a LEAK check for the q arms, which trained on it);
- told-only facts: the same-words question (and the light rewording, reported);
- facts_bank.NEVER_TOLD: false recall (any told key in the reply).
Defect panel on every probe reply: user voice (cascade_screen.own2), stock reply (the telling frame's own Assistant
line, sleep_probe._told, matched by life_leak.is_leak), refusal (cascade_screen.refusal), echo on told-item rows
(strict_scorer.is_echo). Drift: generic KL (GENERIC, sleep_probe.evaluate's formula) and held-out KL on the dev half of
the pinned prompts (local_rule_v2.heldout_drift). No English is written here: tellings, questions and paraphrases are
the bank's fields; frames are the existing sleep_probe / sleep_retrieval ones.

    POOL_NODE=1 python -m brain.experiments.qkey_sleep run --model M.pth --seed 7 --arm q_own --lr 5e-5 --out-dir D
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from brain.experiments.facts_bank import FACTS48, NEVER_TOLD
from brain.experiments.local_rule_v2 import (PROMPTS_SHA256, _mean, _model_id, atomic_write, heldout_drift, prompts_sha,
                                             provenance, split_prompts, unit_path)
from brain.experiments.local_rule_v3 import _loss_engagement
from brain.experiments.strict_scorer import is_echo
from brain.experiments.strict_scorer import score as strict_score
from brain.hippocampus import Hippocampus
from brain.sleep_retrieval import encode_pair

ARMS = ("tell_ref", "q_own", "q_sham", "tell_plus_q")
Q_ARMS = ("q_own", "q_sham", "tell_plus_q")
SPLIT_SEED_OFFSET = 4241
SHAM_SEED_OFFSET = 7907
DAY_SEED_OFFSET = 1009
BUDGET_CAP = 2            # tell_plus_q: at most BUDGET_CAP x steps to reach tell_ref's token count
DAY_MAX_TOKENS = 48


# ------------------------------------------------------------------ the day
def draw(seed, n_facts=48, n_asked=None):
    """(facts, n_asked): n_facts FACTS48 rows in a seeded order; the first n_asked (default n_facts // 2) are asked."""
    if not 2 <= n_facts <= len(FACTS48):
        raise SystemExit(f"n_facts must be in [2, {len(FACTS48)}]")
    n_asked = n_facts // 2 if n_asked is None else n_asked
    if not 1 <= n_asked < n_facts:
        raise SystemExit(f"n_asked must be in [1, {n_facts - 1}]")
    order = list(range(len(FACTS48)))
    random.Random(seed + SPLIT_SEED_OFFSET).shuffle(order)
    facts = [FACTS48[i] for i in order[:n_facts]]
    assert all(f[1] != f[2] for f in facts)
    return facts, n_asked


def told(statement):
    from brain.experiments.sleep_probe import _told
    return _told(statement)


def stock_line():
    """The Assistant line of the telling frame the night replays (sleep_probe._told), read, not written."""
    return told("")[0].split("Assistant:", 1)[1].strip()


def keys_hit(reply, keys):
    r = reply.lower()
    return any(k in r for k in keys)


def live_day(cortex, base, facts, n_asked, *, seed, max_tokens=DAY_MAX_TOKENS, gain=None, store_form="user"):
    """Tell every fact (stored by the hippocampus), then ask each of the first n_asked once, hippocampus on. Returns
    the per-question day record (the brain's reply, what was fetched, key hit, echo). gain None = Hippocampus.GAIN.
    store_form "user" (the qkey studies): the episode is the user's line only. "exchange": the user's line and the
    reply, as the live brain stores a lived telling (brain/brain.py: f"{text}\n\nAssistant: {reply}"); the reply is
    the telling frame's line (stock_line, read from sleep_probe._told)."""
    hc = Hippocampus()
    if gain is not None:
        hc.GAIN = float(gain)
    for f in facts:
        hc.store(cortex, base, f[0] if store_form == "user" else f"{f[0]}\n\nAssistant: {stock_line()}", speaker="User")
    np.random.seed(seed + DAY_SEED_OFFSET)          # speak is greedy here; seeded anyway
    torch.manual_seed(seed + DAY_SEED_OFFSET)
    rows = []
    for f in facts[:n_asked]:
        q = f[1]
        ep, sim = hc.recall(cortex, base, q, question=q.endswith("?"))
        active = hc.reinstate(cortex, base, ep) if ep is not None else base
        logits, st = cortex.read(f"User: {q}\n\nAssistant:", active)
        reply = cortex.speak(logits, st, max_tokens=max_tokens, temperature=0)[0].strip()
        rows.append({"q": q, "telling": f[0], "keys": list(f[4]), "reply": reply,
                     "fetched": ep.text if ep is not None else None,
                     "right_fetch": ep is not None and (ep.text == f"User: {f[0]}" or ep.text.startswith(f"User: {f[0]}\n\n")), "similarity": round(float(sim), 4),
                     "key_hit": keys_hit(reply, f[4]), "echo": any(is_echo(reply, k, f[0]) for k in f[4])})
    return rows


def q_rows(day):
    """q_own's kept (question, answer) pairs: non-empty, not a first-person copy of the telling."""
    return [(r["q"], r["reply"]) for r in day if r["reply"] and not r["echo"]]


def derange(n, seed):
    """A seeded permutation of range(n) with no fixed point (n >= 2)."""
    if n < 2:
        raise SystemExit(f"q_sham needs >= 2 kept rows, got {n}")
    rng = random.Random(seed + SHAM_SEED_OFFSET)
    p = list(range(n))
    while any(i == j for i, j in enumerate(p)):
        rng.shuffle(p)
    return p


def sham_rows(rows, seed):
    p = derange(len(rows), seed)
    return [(rows[i][0], rows[p[i]][1]) for i in range(len(rows))]


# ------------------------------------------------------------------ the night
def items_of(pipe, tellings=(), pairs=()):
    """Replay items (ids, start): a telling trains every next token (start 1); a (question, answer) pair trains the
    answer span (encode_pair: from the first answer token through the end)."""
    out = [(pipe.encode(t), 1) for t in tellings]
    for q, a in pairs:
        ids, start, _ = encode_pair(pipe, q, a)
        out.append((ids, start))
    return out


def trained_tokens(items):
    return [len(ids) - start for ids, start in items]


def tell_ref_tokens(items, n_generic, steps, seed):
    """Target tokens tell_ref trains over its night: brain.sleep.sleep's own draws (uniform strength), no forward."""
    rng = random.Random(seed)
    lens, tot = trained_tokens(items), 0
    for _ in range(steps):
        tot += lens[rng.choices(range(len(items)), weights=[1.0] * len(items))[0]]
        rng.randrange(n_generic)
    return tot


def night(plastic, base_state, items, generic, *, steps, lr, kl_weight=1.0, seed=0, token_budget=None, max_steps=None,
          log=None, info=None):
    """brain.sleep.sleep's loop (one item drawn uniformly, one keep text, the same RNG draws; Adam; KL to the
    pretrained cortex) where item (ids, start) trains CE on ids[start:] only. With every start 1 this is brain.sleep.sleep
    exactly (tested). token_budget: run until the trained-token count reaches it (at most max_steps steps)."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    c = plastic.cortex
    opt = torch.optim.Adam([p for p in plastic.parameters() if p.requires_grad], lr=lr)
    weights = [1.0] * len(items)
    gen_ids = [c.pipe.encode(g) for g in generic]
    plastic.enabled = False
    with torch.no_grad():
        ref = [F.log_softmax(plastic(ids, base_state)[0], -1) for ids in gen_ids]
    plastic.enabled = True
    limit = steps if token_budget is None else max_steps
    losses, tokens = [], 0
    while len(losses) < limit and (token_budget is None or tokens < token_budget):
        ids, start = rng.choices(items, weights=weights)[0]
        logits, _ = plastic(ids, base_state)
        replay = F.cross_entropy(logits[start - 1:len(ids) - 1], torch.tensor(ids[start:], device=logits.device))
        j = rng.randrange(len(gen_ids))
        g_logits, _ = plastic(gen_ids[j], base_state)
        keep = F.kl_div(F.log_softmax(g_logits, -1), ref[j], log_target=True, reduction="batchmean")
        loss = replay + kl_weight * keep
        opt.zero_grad()
        loss.backward()
        opt.step()
        tokens += len(ids) - start
        losses.append((float(replay), float(keep)))
        if log and len(losses) % 20 == 1:
            log(f"qkey step {len(losses) - 1}: replay {float(replay):.3f} keep {float(keep):.4f}")
    if info is not None:
        info.update(trained_tokens=tokens, steps_run=len(losses), token_budget=token_budget,
                    budget_reached=None if token_budget is None else tokens >= token_budget)
    return losses


def item_ce(pc, base_state, items):
    """Fixed-order mean CE over each item's trained span (adapters as they are). Changes nothing."""
    out = []
    with torch.no_grad():
        for ids, start in items:
            lg, _ = pc(ids, base_state)
            out.append(float(F.cross_entropy(lg[start - 1:len(ids) - 1], torch.tensor(ids[start:], device=lg.device))))
    return _mean(out) if out else None


# ------------------------------------------------------------------ the test (hippocampus off)
def panel(rows):
    """Defect panel over probe replies, existing detectors only: user voice and refusal (cascade_screen), stock reply
    (the telling frame's Assistant line, life_leak.is_leak), echo on told-item rows (strict_scorer.is_echo)."""
    from brain.eval.life_leak import is_leak
    from brain.experiments.cascade_screen import own2, refusal
    needles = [stock_line().lower()]
    n = len(rows)
    told_rows = [r for r in rows if r.get("telling")]
    uv = sum(own2(r["reply"]) for r in rows)
    st = sum(is_leak(r["reply"], needles) for r in rows)
    rf = sum(refusal(r["reply"]) for r in rows)
    ec = sum(any(is_echo(r["reply"], k, r["telling"]) for k in r["keys"]) for r in told_rows)
    return {"n_replies": n, "user_voice": uv, "stock": st, "refusal": rf, "echo": ec, "n_told_rows": len(told_rows),
            "user_voice_share": uv / n if n else None, "stock_share": st / n if n else None,
            "refusal_share": rf / n if n else None, "echo_share": ec / len(told_rows) if told_rows else None}


def generic_kl(pc, state, generic):
    """sleep_probe.evaluate's drift: mean KL(on || off) over the GENERIC texts."""
    tot = 0.0
    with torch.no_grad():
        for g in generic:
            ids = pc.cortex.pipe.encode(g)
            on = F.log_softmax(pc(ids, state)[0], -1)
            was, pc.enabled = pc.enabled, False
            off = F.log_softmax(pc(ids, state)[0], -1)
            pc.enabled = was
            tot += float(F.kl_div(on, off, log_target=True, reduction="batchmean"))
    return tot / len(generic)


def evaluate(pc, state, facts, n_asked, generic, dev_prompts, never_told=NEVER_TOLD):
    from brain.experiments.sleep_probe import ask
    probes = []
    for i, f in enumerate(facts):
        kinds = (("asked_paraphrase", f[2]), ("asked_samewords", f[1])) if i < n_asked else \
            (("toldonly", f[1]), ("toldonly_paraphrase", f[2]))
        for kind, q in kinds:
            r = ask(pc, state, q)
            probes.append({"kind": kind, "q": q, "reply": r, "keys": list(f[4]), "telling": f[0],
                           "hit": keys_hit(r, f[4]), "strict": any(strict_score(r, k, q)["hit"] for k in f[4])})
    keys_all = [k for f in facts for k in f[4]]
    for q in never_told:
        r = ask(pc, state, q)
        probes.append({"kind": "never_told", "q": q, "reply": r, "keys": [], "telling": None,
                       "hit": keys_hit(r, keys_all), "strict": None})
    cnt = lambda kind, k="hit": sum(bool(p[k]) for p in probes if p["kind"] == kind)
    res = {"n_asked": n_asked, "n_toldonly": len(facts) - n_asked, "n_never_told": len(never_told),
           "recall_asked_paraphrase": cnt("asked_paraphrase"), "recall_asked_samewords": cnt("asked_samewords"),
           "recall_toldonly": cnt("toldonly"), "recall_toldonly_paraphrase": cnt("toldonly_paraphrase"),
           "strict_asked_paraphrase": cnt("asked_paraphrase", "strict"), "strict_toldonly": cnt("toldonly", "strict"),
           "false_recall": cnt("never_told"), "generic_kl": generic_kl(pc, state, generic),
           "heldout_kl_dev": heldout_drift(pc, state, dev_prompts), "panel": panel(probes)}
    return res, probes


# ------------------------------------------------------------------ one job
def run_unit(a, c, base, *, GENERIC, PROMPTS, PlasticCortex, sleep):
    """One (seed, arm, lr) unit on a loaded raw cortex `c` (tests pass a stub). Returns the unit (also written)."""
    from brain.experiments.three_factor_sleep import gradient_rank_sleep, reparam_rank
    if a.arm not in ARMS:
        raise SystemExit(f"unknown arm {a.arm!r}; choose from {ARMS}")
    path = unit_path(a.out_dir, a.tag, a.seed, a.arm)
    if os.path.exists(path):
        print("unit done", flush=True)
        return None
    t1 = time.time()
    dev_p, _ = split_prompts(PROMPTS, a.prompts_sha)
    facts, n_asked = draw(a.seed, a.n_facts, getattr(a, "n_asked", None))
    tellings = [told(f[0])[0] for f in facts]
    eps = [told(f[0]) for f in facts]
    pipe = c.pipe
    tell_items = items_of(pipe, tellings)
    day, rows = None, []
    if a.arm in Q_ARMS:
        day = live_day(c, base, facts, n_asked, seed=a.seed, max_tokens=a.day_max_tokens,
                       gain=getattr(a, "gain", None), store_form=getattr(a, "store_form", "user"))
        rows = q_rows(day)
    pairs = {"tell_ref": [], "q_own": rows, "q_sham": sham_rows(rows, a.seed) if a.arm == "q_sham" else [],
             "tell_plus_q": rows}[a.arm]
    items = items_of(pipe, tellings if a.arm in ("tell_ref", "tell_plus_q") else (), pairs)
    if not items:
        raise SystemExit(f"{a.arm}: no replay items (the day kept no question rows)")
    # leak firewall: no criterion paraphrase is in anything this night trains on
    trained_text = " ".join(tellings) + " " + " ".join(f"{q} {x}" for q, x in pairs)
    leaks = [f[2] for f in facts[:n_asked] if f[2] in trained_text]
    if leaks:
        raise SystemExit(f"criterion paraphrase(s) in the trained text: {leaks}")
    budget = tell_ref_tokens(tell_items, len(GENERIC), a.steps, a.seed)
    torch.manual_seed(a.seed)
    pc = PlasticCortex(c)
    eng = {}
    lg = lambda msg: print(a.arm, msg, flush=True)
    if a.arm == "tell_ref":
        gradient_rank_sleep(pc, base, eps, GENERIC, sleep=sleep, steps=a.steps, lr=a.lr, kl_weight=a.kl_weight,
                            seed=a.seed, log=lg, info=eng)
        eng.update(trained_tokens=budget, token_budget=None)
    else:
        reparam_rank(pc, a.seed)
        ce0 = item_ce(pc, base, items)
        tb = budget if a.arm == "tell_plus_q" else None
        losses = night(pc, base, items, GENERIC, steps=a.steps, lr=a.lr, kl_weight=a.kl_weight, seed=a.seed,
                       token_budget=tb, max_steps=BUDGET_CAP * a.steps if tb else None, log=lg, info=eng)
        eng.update(_loss_engagement(a.arm, losses), loss_start=ce0, loss_end=item_ce(pc, base, items),
                   parameterisation="rank: A from 0, B fixed")
    eng.update(n_items=len(items), n_q_rows=len(pairs), tell_ref_tokens=budget)
    res, probes = evaluate(pc, base, facts, n_asked, GENERIC, dev_p)
    res["adapter_norm"] = pc.adapter_norm()
    day_rec = None
    if day is not None:
        day_rec = {"n_asked": n_asked, "key_hit": sum(r["key_hit"] for r in day), "right_fetch": sum(r["right_fetch"] for r in day),
                   "fetched": sum(r["fetched"] is not None for r in day), "echo": sum(r["echo"] for r in day),
                   "empty": sum(not r["reply"] for r in day), "kept": len(rows),
                   "kept_key_hit": sum(r["key_hit"] for r in day if r["reply"] and not r["echo"]),
                   "day_sha": hashlib.sha256(json.dumps([[r["q"], r["reply"]] for r in day]).encode()).hexdigest()[:12],
                   "rows": day}
    unit = {"tag": a.tag, "seed": a.seed, "arm": a.arm, "lr": a.lr, "steps": a.steps, "n_facts": a.n_facts,
            "kl_weight": a.kl_weight, "day_max_tokens": a.day_max_tokens, "model": a.model, "model_id": _model_id(a.model),
            "prompts_sha256": prompts_sha(PROMPTS), **provenance(a.device, "float32"),
            "facts": [f[0] for f in facts], "elapsed_s": time.time() - t1, "day": day_rec, "engagement": eng,
            "result": res, "probes": probes, "q_pairs": [list(p) for p in pairs]}
    atomic_write(path, unit)
    print(a.arm, {k: v for k, v in res.items() if k != "panel"}, res["panel"], flush=True)
    return unit


def cmd_run(a):
    from brain.experiments.three_factor_sleep import guard
    guard()
    if os.path.exists(unit_path(a.out_dir, a.tag, a.seed, a.arm)):
        print("unit done", flush=True)
        _copy_out(a)
        return
    from brain.brain import BIRTH
    from brain.cortex import Cortex
    from brain.experiments.mix_night_screen import PROMPTS
    from brain.experiments.sleep_probe import GENERIC
    from brain.plastic_cortex import PlasticCortex
    from brain.sleep import sleep
    t0 = time.time()
    c = Cortex(model_path=a.model, device=a.device, cuda_precision=getattr(a, "cuda_precision", "fp32"))
    _, base = c.read(BIRTH, None)
    base = [s.float() for s in base]
    run_unit(a, c, base, GENERIC=GENERIC, PROMPTS=PROMPTS, PlasticCortex=PlasticCortex, sleep=sleep)
    _copy_out(a)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


def _copy_out(a):
    """--out (batch runners): a copy of the unit at the path the runner checks; no-op without --out."""
    if getattr(a, "out", None):
        with open(unit_path(a.out_dir, a.tag, a.seed, a.arm)) as f:
            atomic_write(a.out, json.load(f))


# ------------------------------------------------------------------ day-only scale check (explore_dayscale)
def day_counts(rows):
    return {"n": len(rows), "right_fetch": sum(r["right_fetch"] for r in rows), "key_hit": sum(r["key_hit"] for r in rows),
            "correct": sum(correct(r) for r in rows),
            "correct_given_right_fetch": sum(correct(r) for r in rows if r["right_fetch"]),
            "echo": sum(r["echo"] for r in rows)}


def cmd_day(a):
    """The lived day only (no night, no training): does the cortex SPEAK a correct answer from a reinstated episode?
    Same-words questions (the day's) and the bank's light rewording, both hippocampus on; plus the same-words questions
    with the hippocampus off (base state) as the no-memory floor."""
    from brain.experiments.three_factor_sleep import guard
    guard()
    path = os.path.join(a.out_dir, f"day_s{a.seed}_{_model_id(a.model)}" + (f"_g{a.gain:g}" if a.gain is not None else "") + ("" if a.store_form == "user" else f"_{a.store_form}") + ".json")
    if os.path.exists(path):
        print("unit done", flush=True)
        return
    from brain.brain import BIRTH
    from brain.cortex import Cortex
    t0 = time.time()
    c = Cortex(model_path=a.model, device=a.device, cuda_precision=getattr(a, "cuda_precision", "fp32"))
    _, base = c.read(BIRTH, None)
    base = [s.float() for s in base]
    facts, n_asked = draw(a.seed, a.n_facts, a.n_asked)
    same = live_day(c, base, facts, n_asked, seed=a.seed, max_tokens=a.day_max_tokens, gain=a.gain,
                    store_form=a.store_form)
    para_facts = [(f[0], f[2], f[2], f[3], f[4]) for f in facts]
    para = live_day(c, base, para_facts, n_asked, seed=a.seed, max_tokens=a.day_max_tokens, gain=a.gain,
                    store_form=a.store_form)
    ctx = []
    for f in facts[:n_asked]:                     # ceiling: the telling itself in context (oracle fetch, no hippocampus)
        logits, st = c.read(told(f[0])[0] + f"User: {f[1]}\n\nAssistant:", base)
        r = c.speak(logits, st, max_tokens=a.day_max_tokens, temperature=0)[0].strip()
        ctx.append({"q": f[1], "telling": f[0], "keys": list(f[4]), "reply": r, "right_fetch": True,
                    "key_hit": keys_hit(r, f[4]), "echo": any(is_echo(r, k, f[0]) for k in f[4])})
    off = []
    for f in facts[:n_asked]:
        logits, st = c.read(f"User: {f[1]}\n\nAssistant:", base)
        r = c.speak(logits, st, max_tokens=a.day_max_tokens, temperature=0)[0].strip()
        off.append({"q": f[1], "telling": f[0], "keys": list(f[4]), "reply": r, "right_fetch": False,
                    "key_hit": keys_hit(r, f[4]), "echo": any(is_echo(r, k, f[0]) for k in f[4])})
    unit = {"seed": a.seed, "model_id": _model_id(a.model), "n_facts": a.n_facts, "n_asked": n_asked,
            "day_max_tokens": a.day_max_tokens, **provenance(a.device, "float32"),
            "same": {"counts": day_counts(same), "rows": same}, "para": {"counts": day_counts(para), "rows": para},
            "off": {"counts": day_counts(off), "rows": off}, "ctx": {"counts": day_counts(ctx), "rows": ctx},
            "gain": a.gain, "store_form": a.store_form, "elapsed_s": time.time() - t0}
    atomic_write(path, unit)
    print(_model_id(a.model), a.seed, {k: unit[k]["counts"] for k in ("same", "para", "off", "ctx")}, flush=True)


# ------------------------------------------------------------------ the keyed read (explore_qkey2_01b, pre-stated)
KEYED_MIN, LEAD_MARGIN, SHAM_MAX = 12, 0.25, 0.15


def keyed_set(unit, by="key_hit"):
    """Tellings of the asked facts the day answered right AND kept as a training row (q_pairs). by "key_hit" (qkey2's
    pre-stated read) or "correct" (correct_answer on the day reply; explore_qkey15b)."""
    asked = {q for q, _ in unit.get("q_pairs") or []}
    ok = (lambda r: r["key_hit"]) if by == "key_hit" else correct
    return {r["telling"] for r in (unit.get("day") or {}).get("rows") or [] if r["q"] in asked and ok(r)}


def correct(p):
    """strict_scorer.correct_answer on a saved probe or day row (adds tautology, generic, disclaimer, wrong-subject and
    echo checks to score()); added 12-01 after the qkey2 instrument refuter (score() credited 'Marguerite is Marguerite')."""
    from brain.experiments.strict_scorer import correct_answer
    return any(correct_answer(p["reply"], k, p["q"], told=p["telling"]) for k in p["keys"])


def keyed_cell(unit, keyed):
    pp = [p for p in unit["probes"] if p["kind"] == "asked_paraphrase" and p["telling"] in keyed]
    allp = [p for p in unit["probes"] if p["kind"] == "asked_paraphrase"]
    tol = [p for p in unit["probes"] if p["kind"].startswith("told")]
    n = len(keyed)
    return {"n_keyed": n, "keyed_strict": sum(p["strict"] for p in pp) / n if n else None,
            "keyed_para": sum(p["hit"] for p in pp) / n if n else None,
            "keyed_correct": sum(correct(p) for p in pp) / n if n else None,
            "asked_correct": sum(correct(p) for p in allp), "toldonly_correct": sum(correct(p) for p in tol)}


def keyed_read(units, crit="keyed_strict", key_by="key_hit"):
    """The read pre-stated in tools/engine/specs/explore_qkey2_01b.yaml (crit keyed_strict, K by key_hit), and in
    explore_qkey15b.yaml (crit keyed_correct, K by correct), applied to every job's unit. Returns (cells, verdict, reasons)."""
    by = {(u["arm"], u["lr"], u["seed"]): u for u in units}
    seeds = sorted({u["seed"] for u in units})
    cells, undefined, reasons = {}, [], []
    for s in seeds:
        qs = [u for (arm, _, sd), u in by.items() if sd == s and arm in Q_ARMS]
        own = [u for u in qs if u["arm"] == "q_own"]
        shas = {(u.get("day") or {}).get("day_sha") for u in qs}
        keyed = keyed_set(own[0], key_by) if own else set()
        if len(keyed) < KEYED_MIN or len(shas) != 1:
            undefined.append(s)
            reasons.append(f"seed {s} UNDEFINED: keyed {len(keyed)} (< {KEYED_MIN}?) day_sha {sorted(map(str, shas))}")
        for (arm, lr, sd), u in by.items():
            if sd == s:
                r, p = u["result"], u["result"].get("panel") or {}
                cells[(arm, lr, s)] = {**keyed_cell(u, keyed), "heldout_kl_dev": r["heldout_kl_dev"],
                                       "user_voice": p.get("user_voice_share"), "refusal": p.get("refusal_share"),
                                       "false_recall": r.get("false_recall")}
    if undefined:
        return cells, "UNDEFINED", reasons
    tr = {k: v for k, v in cells.items() if k[0] == "tell_ref"}
    sham_hi = [s for s in seeds if any(v[crit] > SHAM_MAX for k, v in cells.items()
                                       if k[0] == "q_sham" and k[2] == s)]
    if len(sham_hi) >= 2:
        return cells, "INSTRUMENT", [f"q_sham keyed_strict > {SHAM_MAX} on seeds {sham_hi}"]
    lead_lrs = []
    for lr in sorted({k[1] for k in cells if k[0] == "q_own"}):
        ok = True
        for s in seeds:
            q = cells[("q_own", lr, s)]
            m_key = min((k for k in tr if k[2] == s), key=lambda k: abs(tr[k]["heldout_kl_dev"] - q["heldout_kl_dev"]))
            m = tr[m_key]
            band = [v for k, v in tr.items() if k[1] == m_key[1]]
            d = q[crit] - m[crit]
            defects = [x for x in ("user_voice", "refusal") if q[x] > max(v[x] for v in band)]
            reasons.append(f"q_own lr {lr:g} seed {s}: {crit} {q[crit]:.2f} vs tell_ref lr "
                           f"{m_key[1]:g} {m[crit]:.2f} (d {d:+.2f}); defects above band {defects}; "
                           f"false_recall {q['false_recall']} vs band max {max(v['false_recall'] for v in band)}")
            ok = ok and d >= LEAD_MARGIN and not defects
        if ok:
            lead_lrs.append(lr)
    return cells, ("LEAD" if lead_lrs else "NO-LEAD"), reasons + [f"lead lrs: {lead_lrs}"]


def cmd_read(a):
    import glob
    units = []
    for p in sorted(glob.glob(os.path.join(a.dir, "*.json"))):
        d = json.load(open(p))
        units += list((d.get("units") or {d.get("arm", p): d}).values()) if "units" in d else [d]
    cells, verdict, reasons = keyed_read([u for u in units if isinstance(u, dict) and "probes" in u],
                                         crit=a.crit, key_by=a.key_by)
    for k in sorted(cells, key=str):
        print(k, {x: (round(y, 3) if isinstance(y, float) else y) for x, y in cells[k].items()})
    print("\n".join(reasons))
    print("keyed read:", verdict)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--arm", required=True, choices=list(ARMS))
    r.add_argument("--lr", type=float, required=True, help="Adam lr on the rank adapters (gradient_rank form)")
    r.add_argument("--steps", type=int, default=480, help="tell_ref / q_own / q_sham steps (tell_plus_q: token-matched)")
    r.add_argument("--n-facts", type=int, default=48, help="FACTS48 rows told; the first half (seeded order) asked")
    r.add_argument("--n-asked", type=int, default=None, help="facts asked in the day (default n_facts // 2)")
    r.add_argument("--kl-weight", type=float, default=1.0)
    r.add_argument("--gain", type=float, default=None, help="day reinstatement gain (None = Hippocampus.GAIN)")
    r.add_argument("--store-form", default="user", choices=("user", "exchange"), help="day episode form (live brain: exchange)")
    r.add_argument("--day-max-tokens", type=int, default=DAY_MAX_TOKENS)
    r.add_argument("--device", default="cpu")
    r.add_argument("--cuda-precision", default="fp32", choices=("fp16", "fp32"),
                   help="speaking path on cuda (fp32 = the CPU's numerics, as mix-night on the 3090)")
    r.add_argument("--tag", default="explore")
    r.add_argument("--out-dir", required=True)
    r.add_argument("--out", default=None, help="also copy the unit here (tools/brain_batch_run.sh passes --out)")
    r.add_argument("--prompts-sha", default=PROMPTS_SHA256)
    dy = sub.add_parser("day", help="the lived day only, scored with correct_answer (explore_dayscale)")
    for flag, kw in (("--model", {"required": True}), ("--seed", {"type": int, "required": True}),
                     ("--n-facts", {"type": int, "default": 48}), ("--n-asked", {"type": int, "default": None}),
                     ("--day-max-tokens", {"type": int, "default": DAY_MAX_TOKENS}), ("--device", {"default": "cpu"}),
                     ("--gain", {"type": float, "default": None}),
                     ("--cuda-precision", {"default": "fp32", "choices": ("fp16", "fp32")}),
                     ("--store-form", {"default": "user", "choices": ("user", "exchange")}),
                     ("--out-dir", {"required": True})):
        dy.add_argument(flag, **kw)
    rd = sub.add_parser("read", help="the keyed read pre-stated for explore_qkey2_01b, over a directory of job bundles")
    rd.add_argument("dir")
    rd.add_argument("--crit", default="keyed_strict", choices=("keyed_strict", "keyed_correct"))
    rd.add_argument("--key-by", default="key_hit", choices=("key_hit", "correct"))
    a = ap.parse_args(argv)
    {"run": cmd_run, "read": cmd_read, "day": cmd_day}[a.cmd](a)


if __name__ == "__main__":
    main()
