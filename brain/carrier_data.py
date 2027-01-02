# Capability: Lifelong learning / uncued use (shared data and read-outs of the BET-0102 memory-carrier race)
# Record: brain/research/2027-01-01-new-line-of-thinking.md (lines 1 and 2); brain/research/2026-12-26-dream-nights-v2-design.md
# Expected-fail: partly: reliable situation writing at 1.5B is a MISSING prerequisite (dream-nights design, risk R2)
"""What the three carriers (carrier_cmwrite, carrier_state, carrier_dcd) share. No Brain switch: nothing here is imported by
brain/brain.py, so the brain is unchanged when the race is not run.

- trace(): PlasticCortex's forward with the residual after every block and the channel-mix hidden activity recorded
  (tested equal to PlasticCortex's own forward).
- build_data(): from the told episodes of a lived home (read only), per telling: its teacher context (the telling and its 2
  nearest EARLIER-or-same-night tellings, as the exchanges the cortex itself completes), dreamed situations of use (the
  frozen cortex writes the user's next turn) and the teacher's reply to each with the facts in context (the frozen cortex,
  adapters off). Every carrier trains on exactly this. No probe text enters it. The neighbour rule (cosine of the
  telling's own matrix-memory delta) and the "User:" dream frame are declared scaffolds of this EXPLORE race.
"""
from __future__ import annotations

import json
import os

import torch
import torch.nn.functional as F

from brain import dream_nights as DN
from brain.brain import BIRTH, ORDINARY
from brain.plastic_cortex import _mm
from brain.sleep import _sample_reply

ASST = "Assistant:"
DREAM_SAMPLER = {"temperature": 1.0, "top_p": 0.85, "presence": 0.0, "frequency": 0.0}
DREAM_TOKENS = 48
SEED = 270100007   # own RNG offset (np / torch forks only)


def base_state(plastic) -> list:
    """The birth state, read with the adapters off (the frozen, reader-merged cortex)."""
    _, st = DN._full(plastic, plastic.cortex.pipe.encode(BIRTH), None)
    return [s.detach() for s in st]


def hidden(plastic, i: int, x, x_prev):
    """Channel-mix hidden activity of layer i for the block input x (the h of PlasticCortex._cmix's plain path)."""
    z, s = plastic.z, str(i)
    f = f"blocks.{i}.ffn."
    k_in = x + (torch.cat((x_prev.unsqueeze(0), x[:-1, :])) - x) * z[f + "x_k"]
    pre = _mm(k_in, z[f + "key.weight"])
    if plastic.enabled and s in plastic.A_k:
        pre = pre + (k_in @ plastic.A_k[s]) @ plastic.B_k[s]
    return torch.relu(pre) ** 2


def trace(plastic, ids, state, layers=(), want_h=False):
    """(logits (T, V), {layer: residual after the block (T, C)}, {layer: hidden (T, hid)}) for the chosen layers. Grad
    flows as in PlasticCortex.forward. No source tag, slept gate or synapse blocks (none are used in this race)."""
    z = plastic.z
    state = [s.clone() for s in state]
    x = z["emb.weight"][ids]
    v_first = torch.empty_like(x)
    res, hid = {}, {}
    for i in range(plastic.L):
        b = f"blocks.{i}."
        xx = F.layer_norm(x, (plastic.C,), weight=z[b + "ln1.weight"], bias=z[b + "ln1.bias"])
        xx, state[i * 3], state[i * 3 + 1], v_first = plastic._tmix(i, xx, state[i * 3], v_first, state[i * 3 + 1])
        x = x + xx
        xx = F.layer_norm(x, (plastic.C,), weight=z[b + "ln2.weight"], bias=z[b + "ln2.bias"])
        if want_h and i in layers:
            hid[i] = hidden(plastic, i, xx, state[i * 3 + 2])
        xx, state[i * 3 + 2] = plastic._cmix(i, xx, state[i * 3 + 2])
        x = x + xx
        if i in layers:
            res[i] = x
    x = F.layer_norm(x, (plastic.C,), weight=z["ln_out.weight"], bias=z["ln_out.bias"])
    return _mm(x, z["head.weight"]), res, hid


def reply(plastic, prompt: str, state, seed: int, adapters: bool, max_tokens: int = DN.REPLY_TOKENS) -> str:
    """One spoken reply (Cortex.speak's sampler) to `prompt` from `state`, seeded."""
    pipe = plastic.cortex.pipe
    was = plastic.enabled
    plastic.enabled = adapters
    try:
        with torch.no_grad(), DN._forked(seed):
            lg, st = plastic(pipe.encode(prompt), state)

            def fwd(tokens, s):
                out, s2 = plastic(list(tokens), s)
                return out[-1], s2
            return _sample_reply(pipe, fwd, lg[-1].float(), st, max_tokens=max_tokens, **DN.TEACH_SAMPLER)[1]
    finally:
        plastic.enabled = was


def read_text(plastic, text: str, state) -> list:
    """The state after reading `text` from `state`, adapters off."""
    if not text:
        return [s.clone() for s in state]
    return [s.detach() for s in DN._full(plastic, plastic.cortex.pipe.encode(text), state)[1]]


def tellings(home: str) -> list:
    """The told episodes of a lived home (episodes.json only, read): user turns, not permanent, not superseded (silent),
    not the brain's own words. -> [{text, created, night}] in life order, night = whole days since the first."""
    with open(os.path.join(home, "episodes.json")) as fh:
        eps = json.load(fh)
    eps = eps["episodes"] if isinstance(eps, dict) else eps
    told = [e for e in eps if not e.get("permanent") and not e.get("silent") and e.get("source", "other") != "self"
            and e["text"].startswith("User: ")]
    told.sort(key=lambda e: e["created"])
    t0 = told[0]["created"] if told else 0.0
    return [{"text": e["text"].split("\n\nAssistant:")[0], "created": e["created"],
             "night": int((e["created"] - t0) // 86400)} for e in told]


def neighbours(keys: list, i: int, allowed: list, k: int = 2) -> list:
    """The k allowed tellings (never i) whose centred key is most cosine-similar to telling i's; ties by index."""
    cand = [j for j in allowed if j != i]
    if not cand:
        return []
    m = torch.stack(keys).float()
    m = F.normalize(m - m.mean(0), dim=-1)
    sim = m @ m[i]
    return sorted(cand, key=lambda j: (-float(sim[j]), j))[:k]


def build_data(plastic, told: list, n_dreams: int, log=print, n_neighbours: int = 2) -> dict:
    """-> {"tellings": [...], "dreams": [...]}; see the module note. Each telling gains "ctx" (teacher context text) and
    "exchange". Each dream: {"t": telling index, "night", "dream", "prompt_ids", "reply_ids", "reply", compressed teacher
    distribution over the reply positions (dream_nights.compress)}."""
    pipe = plastic.cortex.pipe
    base = base_state(plastic)
    keys, rows = [], [dict(t) for t in told]
    for i, t in enumerate(rows):
        st = read_text(plastic, f"{t['text']}\n\n", base)
        keys.append((st[1] - base[1]).flatten().float().cpu())
        said = reply_greedy(plastic, f"{t['text']}\n\n{ASST}", base)
        t["exchange"] = f"{t['text']}\n\n{ASST} {said}\n\n"
    dreams = []
    for i, t in enumerate(rows):
        nb = neighbours(keys, i, [j for j, u in enumerate(rows) if u["night"] <= t["night"]], n_neighbours)
        t["ctx"] = "".join(rows[j]["exchange"] for j in sorted(nb + [i]))
        s_ctx = read_text(plastic, t["ctx"], base)
        s_frame = None
        for k in range(n_dreams):
            if s_frame is None:
                with torch.no_grad():
                    lg, s_frame = DN._full(plastic, pipe.encode(t["ctx"] + "User:"), base)
            with torch.no_grad(), DN._forked(SEED + 1009 * i + k):
                def fwd(tokens, s):
                    out, s2 = DN._full(plastic, tokens, s)
                    return out[-1], s2
                q = _sample_reply(pipe, fwd, lg[-1], s_frame, max_tokens=DREAM_TOKENS, **DREAM_SAMPLER)[1].strip()
            if len(q) < 8:
                continue
            p_ids = pipe.encode(f"User: {q}\n\n{ASST}")
            ids, text, logit_rows = DN.teacher_reply(plastic, p_ids, [s.clone() for s in s_ctx], SEED + 7 + 1009 * i + k)
            if not ids:
                continue
            dreams.append({"t": i, "night": t["night"], "dream": q, "prompt_ids": list(p_ids),
                           "reply_ids": [int(x) for x in ids], "reply": text, **DN.compress(logit_rows)})
        if i % 10 == 0:
            log(f"data: telling {i}/{len(rows)}, {len(dreams)} dreams")
    return {"tellings": rows, "dreams": dreams}


def reply_greedy(plastic, prompt: str, state) -> str:
    pipe = plastic.cortex.pipe
    with torch.no_grad():
        lg, st = DN._full(plastic, pipe.encode(prompt), state)

        def fwd(tokens, s):
            out, s2 = DN._full(plastic, tokens, s)
            return out[-1], s2
        return _sample_reply(pipe, fwd, lg[-1], st, max_tokens=DN.REPLY_TOKENS, temperature=0)[1]


def keep_refs(plastic, base) -> list:
    """[(ids, the frozen cortex's log-probabilities)] of sleep.py's ORDINARY keep texts."""
    out = []
    for g in ORDINARY:
        ids = plastic.cortex.pipe.encode(g)
        out.append((ids, F.log_softmax(DN._full(plastic, ids, base)[0], -1)))
    return out
