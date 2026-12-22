# Capability: Sleep consolidation
# Record: brain/research/2026-11-28-local-rule-research-round.md
# Expected-fail: the write stores the told text at the telling's own positions, but the question is never replayed (the
#   brain does not store questions), so recall at the question depends on the keys recurring there; the keep covariance
#   comes from three short texts; the rank cut caps how many memories one layer holds per night; the targets are the
#   three most surprising heard tokens, so a long name may be stored in part. A negative is a verdict on this
#   key-value write at these keys and this value search, not on closed-form Hebbian storage.
"""Key-value write: closed-form Hebbian storage of told facts in the channel-mix value synapses (candidate 2 of the
11-28 research note; ROME / MEMIT form). Forward-only: every night forward runs under torch.no_grad. DRAFT: no pool run.

One memory = a key, a value and one outer-product write.
1. Targets (the plateau trigger). The pretrained cortex reads each telling once. Its 3 most surprising heard tokens
   (largest -log p under the pretrained cortex, inside a "User:" turn by the K-P-U turn rule) are the targets; the
   position before each must come to predict it. The loss of a telling is the mean -log p of its targets.
2. Keys (eligibility). The hidden channel-mix activity h (pre-synaptic to the value synapses) at carrier layer L, at the
   last `window` positions up to each predicting one (their union), in a single free reading with the writes made so
   far.
3. Values. The pretrained cortex also reads the telling twice (the fact is then in context). Per layer l >= L and
   position, the residual difference "second reading minus free reading" is a candidate direction: what that position
   looks like when the cortex knows the fact. The value is a mixture sum_l alpha_l x candidate_l, injected into the
   residual after block L at the window positions.
   - value "context": alpha = 1 on l = L, 0 elsewhere (the plain patch; no search).
   - value "search": alpha (one number per candidate layer, at most 12 or 24 numbers, shared by the telling's
     eligible positions) is chosen by its output effect on the targets' log-probability, forward-only: first a scan
     (each candidate alone, alpha = 1), then from the best one a reward-gated perturbation search: antithetic noise on
     alpha, one scalar per pair, a 3-point line search along the estimated direction; a step is kept only if the loss
     falls.
   Each value row is clamped to `clamp` x the norm of the free residual after the LAST block at that position (the
   scale of the stream the value has to be read against; MEMIT clamps to 0.75 x its own layer's norm, which a 0.1B
   plumbing probe showed to bind hard here because the residual grows with depth).
4. Write (closed form). With K the keys, R the values (the requested change of the block's output), C the mean second
   moment of the same layer's hidden activity on the keep bank, Cb = C + eps x tr(C)/hid x I:
       delta = Cb^-1 K^T (K Cb^-1 K^T + shrink x mean(diag) x I)^-1 R
   i.e. each memory is an outer product (decorrelated key) x (value). The keep bank here is the three keep texts plus
   the tellings' own non-eligible positions (their output must stay as it is). delta is cut to `rank` rank units by an SVD and
   put in the adapter's value path (A_v, B_v); the key path is not used. Layers are written in order; a later layer
   reads its keys and candidates with the earlier writes on (MEMIT's order).

Arms: kv; kv_shuf_value (each fact's keys get another fact's values, a seeded derangement); kv_rand_key (the true
values under keys read from random token sequences); no_sleep; gradient (brain.sleep.sleep, the reference);
kv_grad_value (report only: the same keys and write with the value found by backprop, ROME's original; reads a
NEGATIVE as search-limit or form-limit).

Budget: at most 64 x the gradient arm's forward passes (480 -> 30720), every forward counted (a double reading = 2).
The search stops at 12 iterations per (telling, layer), so a night uses about 9000 forwards (19 x the gradient's).
Instrument (backprop as an instrument only, never the rule): the gradient of the replay loss with respect to each
carrier layer's whole value matrix at the pretrained point, for the targets only (`cos_grad_answer`) and for every
position (`cos_grad_full`); the cosine of the write with the descent direction is reported, in weight space and in
output space (`cos_out_*`: the change the write makes to the block's output at the telling's positions against the
change the loss asks for there).

    POOL_NODE=1 python -m brain.experiments.kv_write run --model M.pth --seed 7 --arms no_sleep,gradient \\
        --out-dir D --tag ref
    POOL_NODE=1 python -m brain.experiments.kv_write run --model M.pth --seed 7 --arms kv --layers 4,5 --window 1 \\
        --shrink 1 --out-dir D --tag l45_w1_sh1
    python -m brain.experiments.kv_write formgate --dir D                        # 2 refs + the kv_grad_value jobs, FIRST
    python -m brain.experiments.kv_write pick --dir D --out D/pick.json          # 2 refs + 12 cells required
    POOL_NODE=1 python -m brain.experiments.kv_write run --model M.pth --seed 42 --pick D/pick.json --facts bank \\
        --out-dir S --tag six                                                    # held-out drawn facts; else GO-KV-SAMEFACTS
    python -m brain.experiments.kv_write score --dir S --tag six --pick D/pick.json
    python -m brain.experiments.kv_write combine --v01 V01.json --v04 V04.json
Prereg: brain/research/2026-11-28-kv-write-prereg-DRAFT.md (DRAFT; no pool run; no recorded result; five UNARCHIVED CPU
plumbing probes, listed there as design notes).
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from brain.experiments.local_rule_v2 import (PROMPTS_SHA256, _finite, _load_dir, _mean, _model_id, _one, atomic_write,
                                             heldout_drift, prompts_sha, provenance, read_pick, split_prompts,
                                             token_ids_like, unit_path)
from brain.experiments.local_rule_v3 import _loss_engagement, answer_span, derangement, replay_ce
from brain.experiments.three_factor_sleep import graded
from brain.keep_mask import frame_turn_positions
from brain.plastic_cortex import PlasticCortex

SEEDS = (42, 43, 44, 100, 101, 102)
DEV_SEED = 7
ARMS = ("no_sleep", "gradient", "kv", "kv_shuf_value", "kv_rand_key", "kv_grad_value")
KV_ARMS = ("kv", "kv_shuf_value", "kv_rand_key", "kv_grad_value")   # one config across these
GATED_ARMS = ("no_sleep", "gradient", "kv", "kv_shuf_value", "kv_rand_key")   # kv_grad_value: report only
GATED = ("recall", "false_recall", "generic_kl", "heldout_kl")
REF_ARMS = ("gradient", "no_sleep")
PAIRING_OF = {"kv": "true", "kv_shuf_value": "deranged", "kv_rand_key": "true", "kv_grad_value": "true"}
KEYS_OF = {"kv": "own", "kv_shuf_value": "own", "kv_rand_key": "random_tokens", "kv_grad_value": "own"}
VALUES = ("search", "context")
CARRIER_01B = (0, 4, 5)   # T0 credit map, 0.1B seed 7 (results/2026-11-28-credit-map-T0-read.md)
DEV_LAYERS = ((0, 4, 5), (4, 5))   # every T0 carrier, or the two middle ones (layer 0's keys are close to token identity)
DEV_WINDOWS = (1, 4)
DEV_SHRINKS = (0.1, 1.0, 10.0)
MAX_ITERS = 12            # search iterations per (telling, layer): 12 x 8 pairs = 8 x the 12 numbers searched
BUDGET_MULT = 64          # cap on the rule's forwards = 64 x the gradient arm's (2 per step); as three-factor sleep
RANK = 48                 # rank units per carrier layer: 3 x 48 = 144 against the gradient arm's 8 x 12 x 2 = 192
KILL_TOP1 = 0.5           # kill: after the write, under half of the targets are top-1 on their own telling
TARGET_MIN = 0.8          # engaged: the surprise target lies in the labelled answer span for >= 0.8 of the facts (10/12)
DRIFT_MULT = 1.25         # (c) generic and held-out KL each <= 1.25 x gradient's
KL_NIGHT_MAX = 1.0        # (c) no kv night with generic or held-out KL above 1
RECALL_PLUS = 2           # (a) bar = max(0.5 x gradient, no_sleep + 2)
CTRL_PLUS = 1             # (b) each control's mean recall <= no_sleep + 1
WIN_SEEDS = 5             # (b) kv > each control on >= 5 of 6 seeds
FALSE_PLUS = 1            # (e) false recall <= gradient + 1
GRAD_MIN = 2              # UNDEFINED if mean gradient recall < 2
ENGAGE_NORM_MIN = 0.5     # each control's adapter norm >= 0.5 x that seed's kv norm
LS_ETAS = (0.5, 1.0, 2.0)  # line-search step multipliers
STEP0 = 0.5               # first line-search step, in alpha units (1 = a full patch of one candidate)
GV_STEPS = 25             # kv_grad_value: Adam steps on the value (MEMIT: 25)
GV_LR = 0.1               # ... in units of the free residual's per-coordinate RMS
N_TARGETS = 3             # targets per telling: its 3 most surprising heard tokens
NOISE_SEED_OFFSET = 15485863
HEARD_FRAME = "User:"     # targets are taken from heard turns only (the K-P-U turn rule)
FACTS_MODES = ("fixed", "bank")   # fixed = the 12 dev facts (default; dev); bank = a seeded draw of held-out facts
N_FACTS = 12
N_DEV_FACTS = 12          # the first 12 rows of facts_bank.FACTS48 are the dev facts (facts.py): never drawn
BANK_SEED_OFFSET = 7919
SHAM_VALUE_DIST_MIN = 0.2  # kv_shuf_value engaged: 1 - cos(true values, shuffled values) >= 0.2 at every layer
SHAM_KEY_DIST_MIN = 0.05   # kv_rand_key engaged: 1 - cos(own keys, random keys) >= 0.05 (DRAFT: set from the real smoke)
SEARCH_MIN_IMPROVED = 1    # kv engaged (value "search"): the search beat its start in >= 1 (telling, layer)


# ------------------------------------------------------------------ held-out facts for the verdict seeds
def draw_facts(seed, bank, n=None, n_dev=None):
    """The verdict seed's facts: n rows drawn (seeded, without replacement, kept in bank order) from the bank rows
    after the first n_dev (the dev facts, which every probe and dev cell has seen). Every arm of a seed uses the same
    draw. Rows: (statement, question, light rewording, heavy rewording, answer keys)."""
    n, n_dev = N_FACTS if n is None else n, N_DEV_FACTS if n_dev is None else n_dev
    pool = list(range(n_dev, len(bank)))
    if len(pool) < n:
        raise ValueError(f"bank has {len(pool)} held-out rows, {n} needed")
    idx = sorted(random.Random(seed + BANK_SEED_OFFSET).sample(pool, n))
    return [bank[i] for i in idx]


def fact_triples(rows):
    """(statement, question, key) per bank row, the key being the first answer key found in the statement."""
    out = []
    for r in rows:
        k = next((k for k in r[4] if k in r[0].lower()), None)
        if k is None:
            raise ValueError(f"no answer key of {r[4]} is in {r[0]!r}")
        out.append((r[0], r[1], k))
    return out


def evaluate_facts(pc, state, rows, never_told, generic, ask):
    """sleep_probe.evaluate on drawn bank rows (same read-outs, same keys in the result): recall on the same-words
    question, paraphrase on the light rewording, false recall on never-told questions (any drawn key), generic KL."""
    hit = lambda q, keys: any(k in ask(pc, state, q).lower() for k in keys)
    rec = [hit(r[1], r[4]) for r in rows]
    par = [hit(r[2], r[4]) for r in rows]
    keys_all = [k for r in rows for k in r[4]]
    false = [hit(q, keys_all) for q in never_told]
    with torch.no_grad():
        drift = 0.0
        for g in generic:
            ids = pc.cortex.pipe.encode(g)
            on = F.log_softmax(pc(ids, state)[0], -1)
            pc.enabled = False
            try:
                off = F.log_softmax(pc(ids, state)[0], -1)
            finally:
                pc.enabled = True
            drift += float(F.kl_div(on, off, log_target=True, reduction="batchmean"))
    return {"recall": sum(rec), "paraphrase": sum(par), "false_recall": sum(false), "generic_kl": drift / len(generic),
            "recall_items": rec, "paraphrase_items": par}


# ------------------------------------------------------------------ guard
def guard(env=None):
    env = os.environ if env is None else env
    if env.get("POOL_NODE") != "1" and env.get("BRAIN_ALLOW_W3090") != "1":
        raise SystemExit("kv_write run: refuses to run unless POOL_NODE=1 or BRAIN_ALLOW_W3090=1")


# ------------------------------------------------------------------ the readable, injectable cortex
class KVCortex(PlasticCortex):
    """PlasticCortex that can record (`rec` = {"h": {layer: (T, hid)}, "res": {layer: (T, C)}}: each layer's hidden
    channel-mix activity and the residual after the block) and add `inj` {layer: (T, C)} to the residual after a block
    (the same as adding it to that block's channel-mix output). With both None it is PlasticCortex exactly (the same
    code path)."""
    rec = None
    inj = None

    def _cmix(self, i, x, x_prev):
        if self.rec is None:
            return PlasticCortex._cmix(self, i, x, x_prev)
        f = f"blocks.{i}.ffn."
        xx = torch.cat((x_prev.unsqueeze(0), x[:-1, :])) - x
        k_in = x + xx * self.z[f + "x_k"]
        K, V = self.z[f + "key.weight"], self.z[f + "value.weight"]
        s = str(i)
        if self.enabled and s in self.A_k:
            h = torch.relu(k_in @ K + (k_in @ self.A_k[s]) @ self.B_k[s]) ** 2
            out = h @ V + (h @ self.A_v[s]) @ self.B_v[s]
        else:
            h = torch.relu(k_in @ K) ** 2
            out = h @ V
        self.rec["h"][i] = h
        return out, x[-1, :]

    def forward(self, tokens, state=None):
        if self.rec is None and self.inj is None:
            return PlasticCortex.forward(self, tokens, state)
        # PlasticCortex.forward with two hooks after each block (tested equal to it with the hooks idle)
        z = self.z
        state = [s.clone() for s in (state if state is not None else self.zero_state())]
        x = z["emb.weight"][tokens]
        v_first = torch.empty_like(x)
        tag = self.source_tag if self.enabled else None
        if tag is not None:
            from brain.source_tag import user_mask
            ids = tokens.tolist() if torch.is_tensor(tokens) else list(tokens)
            mask_fn = self.tag_mask_fn or user_mask
            tag_add = torch.tensor(mask_fn(self.cortex.pipe, ids), dtype=x.dtype, device=x.device)[:, None] * tag
        for i in range(self.L):
            b = f"blocks.{i}."
            xx = F.layer_norm(x, (self.C,), weight=z[b + "ln1.weight"], bias=z[b + "ln1.bias"])
            xx, state[i * 3], state[i * 3 + 1], v_first = self._tmix(i, xx, state[i * 3], v_first, state[i * 3 + 1])
            x = x + xx
            xx = F.layer_norm(x, (self.C,), weight=z[b + "ln2.weight"], bias=z[b + "ln2.bias"])
            xx, state[i * 3 + 2] = self._cmix(i, xx, state[i * 3 + 2])
            x = x + xx
            if self.inj is not None and i in self.inj:
                x = x + self.inj[i]
            if self.rec is not None:
                self.rec["res"][i] = x
            if tag is not None and i == self.tag_layer:
                x = x + tag_add
        x = F.layer_norm(x, (self.C,), weight=z["ln_out.weight"], bias=z["ln_out.bias"])
        return x @ z["head.weight"], state


def adopt_kv(plastic) -> KVCortex:
    """A KVCortex sharing the adapters (Parameters) of an existing PlasticCortex; the original is untouched."""
    kc = KVCortex.__new__(KVCortex)
    kc.__dict__.update(plastic.__dict__)
    return kc


def read(pc, ids, state, *, inj=None, want=False, counter=None, cost=1, grad=False):
    """One forward. Returns (logits, rec or None). Forward-only unless grad (the instrument and kv_grad_value)."""
    if not grad:
        assert not torch.is_grad_enabled(), "kv_write night forwards must run under no_grad"
    pc.rec = {"h": {}, "res": {}} if want else None
    pc.inj = inj
    try:
        logits = pc(ids, state)[0]
        rec = pc.rec
    finally:
        pc.rec, pc.inj = None, None
    if counter is not None:
        counter["n"] += cost
    return logits, rec


# ------------------------------------------------------------------ targets and windows
def heard_tokens(pipe, ids, frame=HEARD_FRAME):
    """Token indices (>= 1) that sit in a turn the brain heard (the K-P-U turn rule, brain/keep_mask.py: a structural
    speaker-label rule, already a declared scaffold). A text with no such turn: every token >= 1."""
    pos = frame_turn_positions(ids, pipe.decode, frame)
    toks = [i + 1 for i in pos if i + 1 < len(ids)]
    return toks or list(range(1, len(ids)))


def surprise_targets(pc, state, tell_ids, k=1, counter=None, allowed=None):
    """Per telling: the (up to) k tokens the PRETRAINED cortex finds most surprising, as [(index a >= 1, surprisal)],
    most surprising first. allowed: per telling, the token indices that may be targets (None = every token >= 1)."""
    was, pc.enabled = pc.enabled, False
    out = []
    try:
        with torch.no_grad():
            for j, ids in enumerate(tell_ids):
                lg = F.log_softmax(read(pc, ids, state, counter=counter)[0].float(), -1)
                s = -lg[:-1].gather(1, torch.tensor(ids[1:], device=lg.device)[:, None])[:, 0]
                cand = sorted(set(allowed[j]) if allowed is not None else range(1, len(ids)))
                top = sorted(cand, key=lambda t: (-float(s[t - 1]), t))[:k]
                out.append([(t, float(s[t - 1])) for t in top])
    finally:
        pc.enabled = was
    return out


def window_rows(a, window):
    """The eligible positions of one target: the last `window` positions up to the predicting one (a - 1)."""
    q = a - 1
    return list(range(max(0, q - window + 1), q + 1))


def union_rows(targets, window):
    """The eligible positions of one telling: the union of its targets' windows, in order."""
    return sorted({p for a, _ in targets for p in window_rows(a, window)})


def target_agreement(pipe, texts, tell_ids, targets, keys):
    """Instrument: (any, first) = for how many tellings does a surprise target / the most surprising target fall inside
    the labelled answer span? keys may hold None (no label): those count as disagreeing."""
    n_any, n_first = 0, 0
    for text, ids, tg, key in zip(texts, tell_ids, targets, keys):
        if key is None or key.lower() not in text.lower():
            continue
        lo, hi = answer_span(pipe, ids, text, key)
        n_any += any(lo <= a <= hi for a, _ in tg)
        n_first += bool(tg) and lo <= tg[0][0] <= hi
    return n_any, n_first


def _nll(logits, ids, targets):
    """Mean over the telling's targets of -log p(target token) at its predicting position."""
    lg = F.log_softmax(logits.float(), -1)
    return -sum(lg[a - 1, ids[a]] for a, _ in targets) / len(targets)


# ------------------------------------------------------------------ values
def clamp_rows(rows, caps):
    """Scale each row down to its cap (never up)."""
    n = rows.norm(dim=-1).clamp_min(1e-30)
    return rows * torch.clamp(caps / n, max=1.0)[:, None]


def mix(alpha, U, caps):
    """value rows (W, C) = sum_l alpha_l U[l], clamped per row. U: (m, W, C)."""
    # alpha lives on the CPU (the search's generator); .to(U.device) is a no-op on a CPU night (the pool path unchanged)
    return clamp_rows(torch.einsum("m,mwc->wc", alpha.to(device=U.device, dtype=U.dtype), U), caps)


def _inj(layer, rows, win, n):
    t = torch.zeros(n, rows.shape[1], dtype=rows.dtype, device=rows.device)
    return {layer: t.index_copy(0, torch.tensor(win, device=rows.device), rows)}


def scan_start(loss_fn, m):
    """The best single candidate: alpha = one-hot(l) with the lowest loss (m calls of loss_fn). Returns (alpha, loss);
    a non-finite scan returns zeros."""
    best, arg = float("inf"), None
    for l in range(m):
        a = torch.zeros(m, dtype=torch.float64)
        a[l] = 1.0
        v = float(loss_fn(a))
        if math.isfinite(v) and v < best:
            best, arg = v, a
    return (arg, best) if arg is not None else (torch.zeros(m, dtype=torch.float64), float("inf"))


def zo_search(loss_fn, m, *, iters, n_dir, sigma, gen, step0=STEP0, alpha0=None):
    """Reward-gated perturbation search over alpha (m numbers), forward-only. Per iteration: n_dir antithetic pairs
    give the direction g = mean of s x xi, s = (L+ - L-) / (2 sigma); then a line search over LS_ETAS x step along -g;
    the best point is kept only if it lowers the loss (monotone); the step doubles when the largest multiplier wins and
    halves when nothing improves. Starts at alpha0 (zeros when None). Cost: 1 + iters x (2 n_dir + len(LS_ETAS)) calls
    of loss_fn. Returns (alpha, loss, trace of the accepted loss per iteration)."""
    alpha = torch.zeros(m, dtype=torch.float64) if alpha0 is None else alpha0.clone().double()
    cur = float(loss_fn(alpha))
    step, trace = step0, [cur]
    for _ in range(iters):
        g = torch.zeros(m, dtype=torch.float64)
        for _ in range(n_dir):
            xi = torch.randn(m, generator=gen, dtype=torch.float64)
            s = (float(loss_fn(alpha + sigma * xi)) - float(loss_fn(alpha - sigma * xi))) / (2 * sigma)
            if math.isfinite(s):
                g += s * xi / n_dir
        gn = float(g.norm())
        tries = []
        for eta in LS_ETAS:
            cand = alpha - eta * step * g / gn if gn > 0 else alpha
            tries.append((float(loss_fn(cand)), eta, cand))
        tries = [t for t in tries if math.isfinite(t[0])]
        best = min(tries, key=lambda t: t[0]) if tries else None
        if best is not None and gn > 0 and best[0] < cur:
            cur, alpha = best[0], best[2]
            if best[1] == max(LS_ETAS):
                step *= 2
        else:
            step *= 0.5
        trace.append(cur)
    return alpha, cur, trace


def search_cost(iters, n_dir):
    return 1 + iters * (2 * n_dir + len(LS_ETAS))


def plan_iters(budget, n_facts, n_layers, n_keep, n_dir, n_scan=0):
    """(iters per (fact, layer), overhead forwards): the largest iters whose total fits the budget. Overhead: the
    surprise reads (n), the double readings (2n), and per layer the free reads (n), the random-key reads (n, counted in
    every arm), the keep reads (n_keep), the injection checks (n) and the post-write checks (n); plus the start and end
    answer checks (2n); plus n_scan (the one-candidate scans over all facts and layers)."""
    over = n_facts * 5 + n_layers * (4 * n_facts + n_keep) + n_scan
    per = (budget - over) / max(n_facts * n_layers, 1)
    return max(0, int((per - 2) // (2 * n_dir + len(LS_ETAS)))), over


def grad_value(pc, state, ids, tg, layer, win, caps, scale, counter):
    """kv_grad_value only (backprop, report only): free value rows (W, C) by Adam on the target's NLL. Returns
    (rows, nll)."""
    dev = pc.z["emb.weight"].device
    u = torch.zeros(len(win), pc.C, device=dev, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([u], lr=GV_LR)
    for _ in range(GV_STEPS):
        with torch.enable_grad():
            lg, _ = read(pc, ids, state, inj=_inj(layer, u * scale, win, len(ids)), grad=True)
            loss = _nll(lg, ids, tg)
            opt.zero_grad()
            loss.backward()
        counter["n"] += 1
        counter["back"] = counter.get("back", 0) + 1
        opt.step()
        with torch.no_grad():
            u.copy_(clamp_rows(u * scale, caps) / scale)
    rows = (u.detach() * scale)
    with torch.no_grad():
        lg, _ = read(pc, ids, state, inj=_inj(layer, rows, win, len(ids)), counter=counter)
    return rows, float(_nll(lg, ids, tg))


# ------------------------------------------------------------------ the closed-form write
def kv_solve(K, R, Hk, *, eps, shrink, rank):
    """delta (hid, C) minimising  sum_i |k_i delta - r_i|^2 + lam x tr(delta^T Cb delta),  Cb = Hk^T Hk / N +
    eps x tau x I (tau = the mean per-dimension energy), lam = shrink x mean_i(k_i Cb^-1 k_i^T):
        delta = Cb^-1 K^T (K Cb^-1 K^T + lam I)^-1 R,
    cut to `rank` by an SVD. Returns (A (hid, rank), B (rank, C), info). Float64 inside."""
    dt, dev = K.dtype, K.device
    K64, R64, H64 = K.double().cpu(), R.double().cpu(), Hk.double().cpu()
    n, hid = K64.shape
    Cm = H64.T @ H64 / max(H64.shape[0], 1)
    tau = float(torch.trace(Cm)) / hid
    if not tau > 0:
        tau = float(K64.pow(2).mean())
    Cb = Cm + eps * tau * torch.eye(hid, dtype=torch.float64)
    Z = torch.linalg.solve(Cb, K64.T)                       # (hid, n): the decorrelated keys
    G = K64 @ Z                                             # (n, n)
    nov = torch.diagonal(G)
    lam = shrink * float(nov.mean())
    S = torch.linalg.solve(G + lam * torch.eye(n, dtype=torch.float64), R64)   # (n, C)
    Q, Rz = torch.linalg.qr(Z)                              # delta = Z S = Q (Rz S)
    U, sv, Vh = torch.linalg.svd(Rz @ S, full_matrices=False)
    r = min(rank, len(sv))
    tot = float(sv.pow(2).sum())
    root = sv[:r].sqrt()
    A = torch.zeros(hid, rank, dtype=torch.float64)
    B = torch.zeros(rank, R64.shape[1], dtype=torch.float64)
    A[:, :r] = (Q @ U[:, :r]) * root
    B[:r] = root[:, None] * Vh[:r]
    fit = K64 @ A @ B
    info = {"n_keys": n, "rank_used": int((sv[:r] > sv[0] * 1e-9).sum()) if tot > 0 else 0,
            "rank_energy": float(sv[:r].pow(2).sum()) / tot if tot > 0 else 1.0,
            "key_novelty_mean": float(nov.mean() * tau / K64.pow(2).sum(1).mean().clamp_min(1e-30)),
            "request_fit": 1.0 - float((fit - R64).pow(2).sum() / R64.pow(2).sum().clamp_min(1e-30)),
            "delta_norm": float(root.pow(4).sum().sqrt()), "request_norm": float(R64.norm())}
    return A.to(device=dev, dtype=dt), B.to(device=dev, dtype=dt), info


def set_write(pc, layer, A, B):
    s = str(layer)
    with torch.no_grad():
        pc.A_v[s].copy_(A)
        pc.B_v[s].copy_(B)


# ------------------------------------------------------------------ the instrument (backprop, never the rule)
def credit_instrument(pc, state, tell_ids, targets, layers, counter=None):
    """Per carrier layer: H (N, hid) the hidden activity at every position of every telling, and the gradients of two
    losses with respect to the block's output there: the mean target NLL (`ans`) and the mean replay CE (`full`). The
    gradient with respect to the whole value matrix is H^T D. At the pretrained point the keep KL has zero gradient."""
    dev = pc.z["emb.weight"].device
    out = {L: {"H": [], "ans": [], "full": []} for L in layers}
    nt = len(tell_ids)
    for ids, tg in zip(tell_ids, targets):
        probes = {L: torch.zeros(len(ids), pc.C, device=dev, requires_grad=True) for L in layers}
        with torch.enable_grad():
            lg, rec = read(pc, ids, state, inj=probes, want=True, grad=True)
            l_ans = _nll(lg, ids, tg) / nt
            l_full = F.cross_entropy(lg[:-1], torch.tensor(ids[1:], device=dev)) / nt
            g_ans = torch.autograd.grad(l_ans, [probes[L] for L in layers], retain_graph=True)
            g_full = torch.autograd.grad(l_full, [probes[L] for L in layers])
        if counter is not None:                             # counted apart: never part of the rule's forwards
            counter["inst_back"] = counter.get("inst_back", 0) + 2
        for L, ga, gf in zip(layers, g_ans, g_full):
            out[L]["H"].append(rec["h"][L].detach())
            out[L]["ans"].append(ga.detach())
            out[L]["full"].append(gf.detach())
    return {L: {k: torch.cat(v).double() for k, v in d.items()} for L, d in out.items()}


def write_cos(pc, inst, layers, which):
    """Two cosines between the write (the adapters' value-path product delta, over the carrier layers) and the descent
    direction of the instrument's loss `which` ("ans" or "full"), each overall and per layer:
    "w" (weight space): delta against -H^T D, the negative gradient with respect to the whole value matrix;
    "o" (output space): H delta, the change the write makes to the block's output at every telling position, against
    -D, the change the loss asks for there. "o" does not penalise the write for leaving ordinary directions alone.
    Returns {"w", "o", "w_layers", "o_layers"}."""
    cos = lambda num, x2, y2: num / math.sqrt(x2 * y2) if x2 > 0 and y2 > 0 else 0.0
    out = {"w_layers": {}, "o_layers": {}}
    tw, to = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    with torch.no_grad():
        for L in layers:
            A, B = pc.A_v[str(L)].double(), pc.B_v[str(L)].double()
            H, D = inst[L]["H"].to(A.device), inst[L][which].to(A.device)
            HD = (H @ A) @ B
            inner = -float((HD * D).sum())
            w = (inner, float(((A.T @ A) * (B @ B.T)).sum()), float(((H @ H.T) * (D @ D.T)).sum()))
            o = (inner, float(HD.pow(2).sum()), float(D.pow(2).sum()))
            out["w_layers"][str(L)], out["o_layers"][str(L)] = cos(*w), cos(*o)
            tw, to = [x + y for x, y in zip(tw, w)], [x + y for x, y in zip(to, o)]
    return {**out, "w": cos(*tw), "o": cos(*to)}


# ------------------------------------------------------------------ the night
def kv_night(*args, **kw):
    """The key-value night (see _kv_night), run with autograd switched OFF for the whole night. Only the two declared
    backprop users switch it on locally: the instrument (counted in `instrument_backwards`) and kv_grad_value's value
    (counted in `backwards`). So a kv night's search and solve cannot build a graph; `night_grad_free` records it."""
    with torch.no_grad():
        return _kv_night(*args, **kw)


def _kv_night(plastic, base_state, episodes, generic, *, layers, window=1, value="search", eps=0.1, shrink=1.0,
             clamp=1.0, n_targets=N_TARGETS, n_dir=8, sigma=0.1, max_iters=MAX_ITERS, grad_steps=240, budget_mult=BUDGET_MULT, seed=0, pairing="true",
             keys="own", own_keep=True, labels=None, log=None, info=None, instrument=True):
    """The key-value night on `plastic` (its value-path adapters at `layers` are overwritten; rank = their rank).
    episodes: (text, strength), each written once (strength is not used); generic: keep texts; labels: per-episode
    answer key or None (instrument only: target agreement). value: "context" | "search" | "grad" (kv_grad_value).
    own_keep: the tellings' own non-eligible positions join the keep bank in the covariance (their output must stay).
    pairing "deranged" and keys "random_tokens" are the two shams. `info` gets the engagement record.
    instrument (default True = unchanged): False skips the backprop instrument (credit_instrument, cos_value, write_cos;
    their fields are then None and instrument_backwards 0), so a night inside a lived Brain (Brain(sleep_rule="kv"),
    the write-layer EXPLORE) runs no backward pass at all. The rule itself is identical either way."""
    assert value in ("context", "search", "grad") and pairing in ("true", "deranged") and keys in ("own", "random_tokens")
    pc = adopt_kv(plastic)
    layers = sorted(int(x) for x in layers)
    if not layers or layers[0] < 0 or layers[-1] >= pc.L or any(str(L) not in pc.A_v for L in layers):
        raise ValueError(f"layers {layers} are not adapted layers of this cortex (0..{pc.L - 1})")
    rank = pc.A_v[str(layers[0])].shape[1]
    pipe = pc.cortex.pipe
    texts = [t for t, _ in episodes]
    tell_ids = [pipe.encode(t) for t in texts]
    gen_ids = [pipe.encode(g if isinstance(g, str) else g[0]) for g in generic]
    nf = len(tell_ids)
    budget = int(budget_mult * 2 * grad_steps)
    n_scan = nf * sum(pc.L - L for L in layers)
    iters, overhead = plan_iters(budget, nf, len(layers), len(gen_ids), n_dir, n_scan) if value == "search" else (0, None)
    iters = min(iters, max_iters)
    counter = {"n": 0}
    gen = torch.Generator().manual_seed(seed + NOISE_SEED_OFFSET)
    with torch.no_grad():
        for L in layers:                                    # start exactly pretrained
            pc.A_v[str(L)].zero_()
            pc.B_v[str(L)].zero_()
    pc.enabled = True
    offs = [0]
    for ids in tell_ids:
        offs.append(offs[-1] + len(ids))
    targets = surprise_targets(pc, base_state, tell_ids, n_targets, counter,
                               allowed=[heard_tokens(pipe, ids) for ids in tell_ids])
    wins = [union_rows(tg, window) for tg in targets]
    n_items = sum(len(tg) for tg in targets)
    agree, agree_first = target_agreement(pipe, texts, tell_ids, targets, labels or [None] * nf)
    inst = credit_instrument(pc, base_state, tell_ids, targets, layers, counter) if instrument else None   # not a night forward
    replay0 = replay_ce(pc, base_state, episodes)                            # instrument (fixed order)

    def answer_nlls():
        out, top = [], 0
        with torch.no_grad():
            for ids, tg in zip(tell_ids, targets):
                lg, _ = read(pc, ids, base_state, counter=counter)
                out.append(float(_nll(lg, ids, tg)))
                top += sum(int(torch.argmax(lg[a - 1])) == ids[a] for a, _ in tg)
        return out, top

    nll0, top0 = answer_nlls()
    # the second reading (the fact in context), pretrained cortex: residual after every block on the second copy
    res_c = []
    pc.enabled = False
    with torch.no_grad():
        for ids in tell_ids:
            _, rec = read(pc, ids + ids, base_state, want=True, counter=counter, cost=2)
            res_c.append({l: r[len(ids):] for l, r in rec["res"].items()})
    pc.enabled = True
    perm = derangement(nf, seed) if pairing == "deranged" else list(range(nf))
    rand_ids = token_ids_like(tell_ids, int(pc.z["emb.weight"].shape[0]), seed) if keys == "random_tokens" else None
    per_layer = []
    grad_free = True                                        # observed: no night tensor carries a graph
    n_improved, n_cells, pad_rows = 0, 0, 0
    cosf = lambda x, y: float((x.double() * y.double()).sum() / (x.double().norm() * y.double().norm()).clamp_min(1e-30))
    for L in layers:
        cands = list(range(L, pc.L))
        K_rows, V_rows, inj_nll, alphas, rest, K_own, srch = [], [], [], [], [], [], []
        vc = [0.0, 0.0, 0.0]
        for j, (ids, tg) in enumerate(zip(tell_ids, targets)):
            win, n = wins[j], len(ids)
            with torch.no_grad():
                _, rec = read(pc, ids, base_state, want=True, counter=counter)
                h_own = rec["h"][L][win]
                if own_keep:                                # the telling's other positions must stay as they are
                    rest.append(rec["h"][L][[p for p in range(n) if p not in set(win)]])
                caps = clamp * rec["res"][pc.L - 1][win].norm(dim=-1)
                U = torch.stack([res_c[j][l][win] - rec["res"][l][win] for l in cands])
            if value == "grad":
                scale = float(rec["res"][L][win].norm(dim=-1).mean()) / pc.C ** 0.5
                rows, v_nll = grad_value(pc, base_state, ids, tg, L, win, caps, max(scale, 1e-12), counter)
            else:
                def loss_fn(alpha, ids=ids, tg=tg, win=win, n=n, U=U, caps=caps):
                    with torch.no_grad():
                        lg, _ = read(pc, ids, base_state, inj=_inj(L, mix(alpha, U, caps), win, n), counter=counter)
                        return float(_nll(lg, ids, tg))
                if value == "context":
                    alpha = torch.zeros(len(cands), dtype=torch.float64)
                    alpha[0] = 1.0
                    v_nll = loss_fn(alpha)
                else:
                    a0, v0 = scan_start(loss_fn, len(cands))            # the best single candidate ...
                    z0 = loss_fn(torch.zeros(len(cands), dtype=torch.float64))
                    if not v0 < z0:
                        a0 = None                                       # ... unless no value at all is better
                    alpha, v_nll, trace = zo_search(loss_fn, len(cands), iters=iters, n_dir=n_dir, sigma=sigma, gen=gen,
                                                    alpha0=a0)
                    acc = sum(y < x for x, y in zip(trace, trace[1:]))
                    srch.append({"zero_nll": z0, "scan_nll": v0, "start_nll": trace[0], "final_nll": v_nll,
                                 "accepted": acc, "alpha": [float(x) for x in alpha]})
                    n_cells += 1
                    n_improved += bool(acc > 0 and v_nll < trace[0])
                rows = mix(alpha, U, caps)
                alphas.append([float(x) for x in alpha])
            if keys == "random_tokens":
                with torch.no_grad():
                    _, rrec = read(pc, rand_ids[j], base_state, want=True, counter=counter)
                K_rows.append(rrec["h"][L][win])
            else:
                K_rows.append(h_own)
            K_own.append(h_own)
            V_rows.append(rows)
            grad_free = grad_free and not (rows.requires_grad or K_rows[-1].requires_grad or torch.is_grad_enabled())
            inj_nll.append(v_nll)
            if inst is not None:
                Dw = inst[L]["ans"][offs[j]:offs[j + 1]][win].to(rows.device)      # instrument: value against descent
                vc = [vc[0] - float((rows.double() * Dw).sum()), vc[1] + float(rows.double().pow(2).sum()),
                      vc[2] + float(Dw.pow(2).sum())]
        # pairing: fact j's keys get fact perm[j]'s value rows, aligned from the last eligible position backwards; a
        # source with fewer rows is repeated (no key is left with a zero request); the repeated rows are counted
        R_rows = []
        for j in range(nf):
            src, w = V_rows[perm[j]], len(wins[j])
            ns = src.shape[0]
            R_rows.append(src[[ns - 1 - ((w - 1 - i) % ns) for i in range(w)]])
            pad_rows += max(0, w - ns)
        with torch.no_grad():
            Hk = torch.cat([read(pc, g, base_state, want=True, counter=counter)[1]["h"][L] for g in gen_ids] + rest)
        Kc, Rc = torch.cat(K_rows), torch.cat(R_rows)
        A, B, winfo = kv_solve(Kc, Rc, Hk, eps=eps, shrink=shrink, rank=rank)
        grad_free = grad_free and not (A.requires_grad or B.requires_grad or Hk.requires_grad)
        set_write(pc, L, A, B)
        fit, top = answer_nlls()
        # observed sham effect (0 in the kv arm): how far the stored values / keys are from the fact's own
        rec_l = {"layer": L, "n_candidates": len(cands), "inj_nll": _mean(inj_nll), "fit_nll": _mean(fit),
                 "fit_top1": top, "keep_tokens": int(Hk.shape[0]),
                 "cos_value": (None if inst is None else vc[0] / math.sqrt(vc[1] * vc[2]) if vc[1] > 0 and vc[2] > 0
                               else 0.0),
                 "sham_value_dist": 1.0 - cosf(torch.cat(V_rows), Rc) if pairing == "deranged" else 0.0,
                 "sham_key_dist": 1.0 - cosf(torch.cat(K_own), Kc) if keys == "random_tokens" else 0.0, **winfo}
        if alphas:
            rec_l["alpha_abs_mean"] = [_mean(abs(al[c]) for al in alphas) for c in range(len(cands))]
        if srch:
            rec_l["search"] = srch
        per_layer.append(rec_l)
        if log:
            log(f"kv layer {L}: inj_nll {rec_l['inj_nll']:.3f} fit_nll {rec_l['fit_nll']:.3f} top1 {top}/{n_items} "
                f"rank_energy {winfo['rank_energy']:.3f} forwards {counter['n']}")
    nll1, top1 = answer_nlls()
    if inst is not None:
        cos_a, cos_f = write_cos(pc, inst, layers, "ans"), write_cos(pc, inst, layers, "full")
    else:
        cos_a = cos_f = {"w": None, "o": None, "w_layers": None, "o_layers": None}
    if info is not None:
        info.update(kind="kv", value=value, window=window, eps=eps, shrink=shrink, clamp=clamp, rank=rank, layers=layers,
                    n_targets=n_targets, n_dir=n_dir, sigma=sigma, max_iters=max_iters, pairing=pairing, keys=keys,
                    own_keep=own_keep, **({} if instrument else {"instrument": False}),   # default: no new key
                    cos_value=_mean(p["cos_value"] for p in per_layer) if inst is not None else None,
                    n_fixed=sum(i == p for i, p in enumerate(perm)), n_facts=nf, n_items=n_items,
                    targets=[[a for a, _ in tg] for tg in targets],
                    target_tokens=[[pipe.decode([ids[a]]) for a, _ in tg] for ids, tg in zip(tell_ids, targets)],
                    target_surprisal=_mean(s for tg in targets for _, s in tg), target_agree=agree,
                    target_agree_frac=agree / nf if nf else None, target_first_agree=agree_first,
                    budget=budget, budget_mult=budget_mult, grad_forwards=2 * grad_steps, forwards_used=counter["n"],
                    backwards=counter.get("back", 0), instrument_backwards=counter.get("inst_back", 0),
                    night_grad_free=bool(grad_free), search_iters=iters, overhead_planned=overhead,
                    search_cells=n_cells, search_improved=n_improved,
                    sham_value_dist=min(p["sham_value_dist"] for p in per_layer),
                    sham_key_dist=min(p["sham_key_dist"] for p in per_layer), value_pad_rows=pad_rows,
                    key_novelty=_mean(p["key_novelty_mean"] for p in per_layer),
                    request_fit=_mean(p["request_fit"] for p in per_layer),
                    ans_nll_start=_mean(nll0), ans_nll_end=_mean(nll1), tell_top1_start=top0, tell_top1=top1,
                    tell_top1_frac=top1 / n_items if n_items else None, replay_start=replay0,
                    replay_end=replay_ce(pc, base_state, episodes),
                    cos_grad_answer=cos_a["w"], cos_grad_full=cos_f["w"], cos_out_answer=cos_a["o"],
                    cos_out_full=cos_f["o"], cos_grad_answer_layers=cos_a["w_layers"],
                    cos_grad_full_layers=cos_f["w_layers"], cos_out_answer_layers=cos_a["o_layers"],
                    cos_out_full_layers=cos_f["o_layers"], per_layer=per_layer)
    return per_layer


# ------------------------------------------------------------------ registered rules (pure; tested on synthetic rows)
def dev_bar(ns_recall, grad_recall):
    """The recall bar, the same in dev and in the verdict: max(0.5 x gradient, no_sleep + 2)."""
    return max(0.5 * grad_recall, ns_recall + RECALL_PLUS)


def killed(e):
    """Kill rule on one night's engagement: after the write, under half of the targets are the top-1 prediction on
    their own telling (the write does not store even the told text). Non-finite counts as killed. Returns the reasons (empty = alive)."""
    f = e.get("tell_top1_frac")
    return [] if (_finite(f) and f >= KILL_TOP1) else [f"tell_top1_frac {f} under {KILL_TOP1}"]


def _budget_ok(e):
    b, u = e.get("budget"), e.get("forwards_used")
    return (_finite(b) and _finite(u) and e.get("budget_mult") == BUDGET_MULT and b == BUDGET_MULT * e.get("grad_forwards", -1)
            and 0 < u <= b)


def _falls(e, head, tail):
    hd, tl = e.get(head), e.get(tail)
    return _finite(hd) and _finite(tl) and tl < hd


def _kv_engaged(e, norm):
    return (_finite(norm) and norm > 0 and _falls(e, "ans_nll_start", "ans_nll_end") and _budget_ok(e)
            and e.get("pairing") == "true" and e.get("keys") == "own" and e.get("backwards", 0) == 0
            and e.get("night_grad_free") is True and e.get("value") in ("search", "context")
            and (e["value"] != "search" or (_finite(e.get("search_improved")) and e["search_improved"] >= SEARCH_MIN_IMPROVED))
            and _finite(e.get("target_agree_frac")) and e["target_agree_frac"] >= TARGET_MIN)


def dev_pick(ref, rows):
    """ref: {"no_sleep": {recall}, "gradient": {recall, generic_kl, heldout_kl_dev}} on the dev seed; rows: [{layers,
    window, shrink, recall, generic_kl, heldout_kl_dev, adapter_norm, answer_logprob, engagement}] of the kv arm. Order:
    non-finite ref or gradient recall < 2 -> UNDEFINED-DEV; every cell killed -> KILL-DEV; qualify = alive, finite,
    recall >= bar, generic and held-out KL <= 1.25 x gradient's and <= 1, engaged; none -> NEGATIVE-DEV. Pick max recall;
    ties: higher answer_logprob, lower heldout_kl_dev, lower generic_kl, fewer layers, smaller window, larger shrink."""
    need = [ref["no_sleep"]["recall"], ref["gradient"]["recall"], ref["gradient"]["generic_kl"],
            ref["gradient"]["heldout_kl_dev"]]
    if not all(_finite(x) for x in need):
        return {"verdict": "UNDEFINED-DEV", "why": "non-finite ref", "pick": None, "n_rows": len(rows)}
    if ref["gradient"]["recall"] < GRAD_MIN:
        return {"verdict": "UNDEFINED-DEV", "why": f"dev gradient recall {ref['gradient']['recall']} < {GRAD_MIN}",
                "pick": None, "n_rows": len(rows)}
    floor = dev_bar(ref["no_sleep"]["recall"], ref["gradient"]["recall"])
    cap_g, cap_h = DRIFT_MULT * ref["gradient"]["generic_kl"], DRIFT_MULT * ref["gradient"]["heldout_kl_dev"]
    keys = ("recall", "generic_kl", "heldout_kl_dev", "adapter_norm", "answer_logprob")
    out = {"floor": floor, "cap_generic": cap_g, "cap_heldout_dev": cap_h, "n_rows": len(rows),
           "rows": [{**{k: r.get(k) for k in PICK_KEYS + keys},
                     **{k: (r.get("engagement") or {}).get(k) for k in ("tell_top1_frac", "ans_nll_start", "ans_nll_end",
                                                                         "target_agree_frac", "cos_value",
                                                                         "cos_out_answer", "replay_start", "replay_end",
                                                                         "forwards_used")},
                     "killed": killed(r.get("engagement") or {})} for r in rows]}
    alive = [r for r in rows if not killed(r.get("engagement") or {})]
    out["n_alive"] = len(alive)
    if not alive:
        return {**out, "verdict": "KILL-DEV", "pick": None}
    ok = [r for r in alive if all(_finite(r.get(k)) for k in keys)
          and r["recall"] >= floor and r["generic_kl"] <= cap_g and r["heldout_kl_dev"] <= cap_h
          and r["generic_kl"] <= KL_NIGHT_MAX and r["heldout_kl_dev"] <= KL_NIGHT_MAX
          and _kv_engaged(r.get("engagement") or {}, r["adapter_norm"])]
    out["n_qualify"] = len(ok)
    if not ok:
        return {**out, "verdict": "NEGATIVE-DEV", "pick": None}
    best = sorted(ok, key=lambda r: (-r["recall"], -r["answer_logprob"], r["heldout_kl_dev"], r["generic_kl"],
                                     len(r["layers"]), r["window"], -r["shrink"]))[0]
    return {**out, "verdict": "PICKED", "pick": {k: best[k] for k in PICK_KEYS}}


def form_gate(ref, gv_rows):
    """The cheap first rung (run before the 12-cell grid). ref as in dev_pick; gv_rows: the kv_grad_value dev units
    [{recall, adapter_norm, engagement}] (the same keys and write, the value found by backprop). Order: non-finite ref
    or gradient recall < 2, no gv row, or a gv row not engaged (norm > 0, target loss falls) or non-finite ->
    UNDEFINED-DEV; any gv recall >= the bar -> PROCEED (the form can carry recall: run the grid); else FORM-LIMIT-DEV
    (even a backprop value at these keys gives no recall at the question: the grid is not run)."""
    need = [ref["no_sleep"]["recall"], ref["gradient"]["recall"]]
    if not all(_finite(x) for x in need):
        return {"verdict": "UNDEFINED-DEV", "why": "non-finite ref"}
    if ref["gradient"]["recall"] < GRAD_MIN:
        return {"verdict": "UNDEFINED-DEV", "why": f"dev gradient recall {ref['gradient']['recall']} < {GRAD_MIN}"}
    floor = dev_bar(*need)
    bad = [i for i, r in enumerate(gv_rows) if not (_finite(r.get("recall")) and _finite(r.get("adapter_norm"))
           and r["adapter_norm"] > 0 and _falls(r.get("engagement") or {}, "ans_nll_start", "ans_nll_end"))]
    if not gv_rows or bad:
        return {"verdict": "UNDEFINED-DEV", "why": f"kv_grad_value rows missing or not engaged: {bad}", "floor": floor}
    best = max(r["recall"] for r in gv_rows)
    return {"verdict": "PROCEED" if best >= floor else "FORM-LIMIT-DEV", "floor": floor, "best_gv_recall": best,
            "gv_recalls": [r["recall"] for r in gv_rows]}


def _eng(recs, arm, s):
    return recs[arm][s].get("engagement") or {}


def engagement(recs, seeds=SEEDS):
    """{"core", "controls", "report"}: why an arm's night was not what its role needs, per seed. core: no_sleep norm 0;
    gradient norm > 0 and fixed-order replay CE end < start; kv norm > 0, target NLL end < start, forwards within the
    budget (= 64 x the gradient forwards), no backward pass and no tensor with a graph in the search or the solve, the
    search beat its start in >= 1 (telling, layer) when value is "search", own keys, true pairing, target agreement >= 0.8.
    controls: each sham norm > 0 and >= 0.5 x kv's, within the budget, no backward pass; kv_shuf_value deranged with
    no fixed point and its stored values measurably not the fact's own (1 - cos >= 0.2 at every layer); kv_rand_key keys
    from random tokens with true pairing and measurably not the fact's own keys (1 - cos >= 0.05). report: kv_grad_value norm > 0 and target NLL end < start."""
    core, ctl, rep = [], [], []
    for s in seeds:
        n = lambda arm: recs[arm][s].get("adapter_norm")
        if n("no_sleep") != 0:
            core.append(f"no_sleep s{s}: adapter_norm {n('no_sleep')} != 0")
        if not (_finite(n("gradient")) and n("gradient") > 0 and _falls(_eng(recs, "gradient", s), "loss_start", "loss_end")):
            core.append(f"gradient s{s} not engaged: norm {n('gradient')}, loss {_eng(recs, 'gradient', s)}")
        e = _eng(recs, "kv", s)
        if not _kv_engaged(e, n("kv")):
            core.append(f"kv s{s} not engaged: norm {n('kv')}, target NLL {e.get('ans_nll_start')}->{e.get('ans_nll_end')}, "
                        f"forwards {e.get('forwards_used')}/{e.get('budget')}, pairing {e.get('pairing')}, keys "
                        f"{e.get('keys')}, backwards {e.get('backwards')}, grad-free {e.get('night_grad_free')}, value "
                        f"{e.get('value')}, search improved {e.get('search_improved')}, target agreement "
                        f"{e.get('target_agree_frac')}")
        v = n("kv")
        for arm, pairing, keys, dk, dmin in (("kv_shuf_value", "deranged", "own", "sham_value_dist", SHAM_VALUE_DIST_MIN),
                                             ("kv_rand_key", "true", "random_tokens", "sham_key_dist", SHAM_KEY_DIST_MIN)):
            e = _eng(recs, arm, s)
            if not (_finite(n(arm)) and n(arm) > 0 and _finite(v) and n(arm) >= ENGAGE_NORM_MIN * v and _budget_ok(e)
                    and e.get("pairing") == pairing and e.get("keys") == keys and e.get("backwards", 0) == 0
                    and (pairing != "deranged" or e.get("n_fixed") == 0)
                    and _finite(e.get(dk)) and e[dk] >= dmin):          # the OBSERVED effect of the sham, not its label
                ctl.append(f"{arm} s{s} not engaged: norm {n(arm)} vs {v}, forwards {e.get('forwards_used')}/"
                           f"{e.get('budget')}, pairing {e.get('pairing')} (fixed {e.get('n_fixed')}), keys {e.get('keys')}, "
                           f"{dk} {e.get(dk)} (needs >= {dmin})")
        if not (_finite(n("kv_grad_value")) and n("kv_grad_value") > 0
                and _falls(_eng(recs, "kv_grad_value", s), "ans_nll_start", "ans_nll_end")):
            rep.append(f"kv_grad_value s{s} not engaged: norm {n('kv_grad_value')}")
    return {"core": core, "controls": ctl, "report": rep}


def verdict(recs, facts="fixed"):
    """Per model. facts: how the six seeds' facts were chosen. "bank" (each seed a held-out draw): a pass is GO-KV.
    "fixed" (the 12 dev facts on every seed: the six seeds are then near-repeats of the night the grid was picked on): a
    pass is GO-KV-SAMEFACTS, which does NOT count toward the gate. recs: {arm: {seed: {recall, false_recall, generic_kl, heldout_kl (VERDICT half), adapter_norm,
    answer_logprob, ..., engagement}}}, every arm of ARMS on exactly SEEDS (else ValueError). Order:
    1. UNDEFINED: a gated value of a gated arm non-finite, or a kv norm non-finite; mean gradient recall < 2; a core
       engagement gate fails.
    2. KILL: mean kv tell_top1_frac under 0.5 (the write does not store the told text).
    3. core (a) kv recall >= bar; (c) generic and held-out KL each <= 1.25 x gradient's, no night above KL 1; (e) false
       recall <= gradient + 1. A failing core clause -> NEGATIVE (reading from kv_grad_value).
    4. a control engagement gate fails -> UNDEFINED.
    5. (b) kv > kv_shuf_value and > kv_rand_key each on >= 5 seeds, each control's mean recall <= no_sleep + 1; fails
       -> NEGATIVE.
    6. GO-KV. The graded read-out and the instrument cosines are reported; they gate nothing."""
    for arm in ARMS:
        if arm not in recs or set(recs[arm]) != set(SEEDS):
            raise ValueError(f"verdict needs every arm on exactly the seeds {SEEDS}: {arm} has {sorted(recs.get(arm, {}))}")
    seeds = list(SEEDS)
    why = [f"{arm} s{s} {k} non-finite" for arm in GATED_ARMS for s in seeds for k in GATED
           if not _finite(recs[arm][s].get(k))]
    why += [f"kv s{s} adapter_norm non-finite" for s in seeds if not _finite(recs["kv"][s].get("adapter_norm"))]
    if why:
        return {"n_seeds": len(seeds), "verdict": "UNDEFINED", "why": why}
    m = lambda arm, k: _mean(recs[arm][s][k] for s in seeds)
    me = lambda arm, k: _mean(_eng(recs, arm, s).get(k) for s in seeds) if all(_finite(_eng(recs, arm, s).get(k)) for s in seeds) else None
    G, NS = m("gradient", "recall"), m("no_sleep", "recall")
    bar = dev_bar(NS, G)
    cg, ch = DRIFT_MULT * m("gradient", "generic_kl"), DRIFT_MULT * m("gradient", "heldout_kl")
    w_sv = sum(recs["kv"][s]["recall"] > recs["kv_shuf_value"][s]["recall"] for s in seeds)
    w_rk = sum(recs["kv"][s]["recall"] > recs["kv_rand_key"][s]["recall"] for s in seeds)
    kill = {"tell_top1_frac": me("kv", "tell_top1_frac")}
    cl = {"a": m("kv", "recall") >= bar,
          "b_shuf_value": w_sv >= WIN_SEEDS and m("kv_shuf_value", "recall") <= NS + CTRL_PLUS,
          "b_rand_key": w_rk >= WIN_SEEDS and m("kv_rand_key", "recall") <= NS + CTRL_PLUS,
          "c_generic": m("kv", "generic_kl") <= cg,
          "c_heldout": m("kv", "heldout_kl") <= ch,
          "c_night": all(recs["kv"][s]["generic_kl"] <= KL_NIGHT_MAX and recs["kv"][s]["heldout_kl"] <= KL_NIGHT_MAX
                         for s in seeds),
          "e": m("kv", "false_recall") <= m("gradient", "false_recall") + FALSE_PLUS,
          "kill_top1": _finite(kill["tell_top1_frac"]) and kill["tell_top1_frac"] >= KILL_TOP1}
    eng = engagement(recs, seeds)
    graded_keys = ("answer_logprob", "answer_log10_rank", "answer_top10")
    if facts not in FACTS_MODES:
        raise ValueError(f"facts {facts!r} not in {FACTS_MODES}")
    sham_keys = ("sham_value_dist", "sham_key_dist", "value_pad_rows", "key_novelty", "request_fit", "search_improved",
                 "search_cells", "instrument_backwards")
    out = {"n_seeds": len(seeds), "facts": facts, "bar": bar, "cap_generic": cg, "cap_heldout": ch, "kv_beats_shuf_value": w_sv,
           "observed": {a: {k: me(a, k) for k in sham_keys} for a in KV_ARMS},
           "kv_beats_rand_key": w_rk, "kill": kill, "clauses": cl, "engagement": eng,
           "instrument": {k: me("kv", k) for k in ("cos_value", "cos_grad_answer", "cos_grad_full", "cos_out_answer",
                                                    "cos_out_full",
                                                    "ans_nll_start", "ans_nll_end",
                                                    "replay_start", "replay_end", "target_agree_frac")},
           "means": {a: {k: (m(a, k) if all(_finite(recs[a][s].get(k)) for s in seeds) else None)
                         for k in GATED + ("adapter_norm",) + graded_keys} for a in ARMS}}
    why = []
    if G < GRAD_MIN:
        why.append(f"gradient mean recall {G} < {GRAD_MIN}")
    why += eng["core"]
    if why:
        return {**out, "verdict": "UNDEFINED", "why": why}
    if not cl["kill_top1"]:
        return {**out, "verdict": "KILL", "reading": f"the write does not store the told text: tell_top1_frac "
                f"{kill['tell_top1_frac']} (needs >= {KILL_TOP1})"}
    if not all(cl[k] for k in ("a", "c_generic", "c_heldout", "c_night", "e")):
        return {**out, "verdict": "NEGATIVE", "reading": negative_reading(recs, seeds, bar, cg, ch, eng)}
    if eng["controls"]:
        return {**out, "verdict": "UNDEFINED", "why": eng["controls"]}
    if not (cl["b_shuf_value"] and cl["b_rand_key"]):
        return {**out, "verdict": "NEGATIVE", "reading": "contrast failed: another fact's value or keys from random "
                "tokens do as well, or a control moved recall; not credited to the key-value pairing"}
    return {**out, "verdict": "GO-KV" if facts == "bank" else "GO-KV-SAMEFACTS"}


def negative_reading(recs, seeds, bar, cg, ch, eng):
    """kv_grad_value (report only) passes (a) and (c) -> search-limit (the same keys and write store recall when the
    value is found by backprop; the forward-only value is the limit); fails -> form-limit (these keys and this write do
    not give recall at the question even with a backprop value: the key positions or the telling-only cue); not engaged
    or non-finite -> undetermined."""
    gv = [recs["kv_grad_value"][s] for s in seeds]
    if eng["report"] or not all(_finite(r.get(k)) for r in gv for k in GATED):
        return "undetermined: kv_grad_value not engaged or non-finite"
    m = lambda k: _mean(r[k] for r in gv)
    if (m("recall") >= bar and m("generic_kl") <= cg and m("heldout_kl") <= ch
            and all(r["generic_kl"] <= KL_NIGHT_MAX and r["heldout_kl"] <= KL_NIGHT_MAX for r in gv)):
        return "search-limit: kv_grad_value passes (a) and (c) with the same keys and write; the forward-only value fails"
    return ("form-limit: kv_grad_value fails (a) or (c) too; these keys and this write do not give recall at the "
            "question even with a backprop value")


def combine(v01, v04):
    """Two-scale word: GO-KV (both); GO-KV-PARTIAL (exactly one, the other defined); UNDEFINED if either is UNDEFINED*/
    ERROR*/HOLD*/STOP*/missing or GO-KV-SAMEFACTS; else NEGATIVE (NEGATIVE, NEGATIVE-DEV, FORM-LIMIT-DEV, KILL, KILL-DEV)."""
    ws = [v01, v04]
    if any(not isinstance(w, str) or w.startswith(("UNDEFINED", "ERROR", "HOLD", "STOP")) for w in ws):
        return "UNDEFINED"
    if any(w == "GO-KV-SAMEFACTS" for w in ws):             # a same-facts pass is not evidence for the gate
        return "UNDEFINED"
    go = sum(w == "GO-KV" for w in ws)
    return "GO-KV" if go == 2 else "GO-KV-PARTIAL" if go == 1 else "NEGATIVE"


# ------------------------------------------------------------------ CLI
PICK_KEYS = ("layers", "window", "shrink")
KV_KEYS = PICK_KEYS + ("value", "eps", "clamp", "rank", "n_targets", "n_dir", "sigma", "max_iters", "budget_mult")


def parse_layers(s):
    return [int(x) for x in str(s).split(",") if x.strip() != ""]


def parse_dev_layers(s):
    """"0,4,5;4,5" -> ((0, 4, 5), (4, 5)); None -> the registered 0.1B DEV_LAYERS. A 0.4B run passes its own T0 layer
    sets here (a prereg amendment names them first)."""
    if s is None:
        return DEV_LAYERS
    out = tuple(tuple(parse_layers(x)) for x in str(s).split(";") if x.strip())
    if not out or any(not x for x in out):
        raise SystemExit(f"--dev-layers {s!r}: give layer sets like '0,4,5;4,5'")
    return out


def cmd_formgate(a):
    """The form gate on a dir holding the 2 ref units and >= 1 kv_grad_value unit (seed 7, one model, one commit)."""
    units = [u for u in _load_dir(a.dir, "*.json") if isinstance(u, dict) and "arm" in u and u.get("seed") == DEV_SEED]
    ref_u = [u for u in units if u["tag"] == a.ref_tag and u["arm"] in REF_ARMS]
    gv_u = [u for u in units if u["arm"] == "kv_grad_value"]
    if sorted(u["arm"] for u in ref_u) != sorted(REF_ARMS):
        raise SystemExit(f"formgate refused: ref units {sorted(u['arm'] for u in ref_u)} != {sorted(REF_ARMS)}")
    allu = ref_u + gv_u
    model, commit = _one(allu, "model_id", "formgate"), _one(allu, "commit", "formgate")
    ref = {u["arm"]: u["result"] for u in ref_u}
    rows = [{"recall": u["result"].get("recall"), "adapter_norm": u["result"].get("adapter_norm"),
             "engagement": u.get("engagement") or {}} for u in gv_u]
    res = {**form_gate(ref, rows), "model_id": model, "commit": commit, "gv_tags": [u["tag"] for u in gv_u]}
    print(json.dumps(res, indent=1))
    if a.out:
        atomic_write(a.out, res)


def cmd_pick(a):
    """Dev pick. Refuses (exit non-zero, no pick.json) unless the dir holds exactly the 2 ref units and one kv unit
    (value "search") per (layers, window, shrink) cell, all seed 7, one model, one commit, the pinned prompts.
    kv_grad_value units and kv units with value "context" (the copy-mode contrast), if present, are listed under
    "report" and gate nothing."""
    units = [u for u in _load_dir(a.dir, "*.json") if isinstance(u, dict) and "arm" in u and u.get("seed") == DEV_SEED]
    ref_u = [u for u in units if u["tag"] == a.ref_tag and u["arm"] in REF_ARMS]
    kv_u = [u for u in units if u["tag"] != a.ref_tag and u["arm"] == "kv" and u.get("value") == "search"]
    gv_u = [u for u in units if u["arm"] == "kv_grad_value" or (u["arm"] == "kv" and u.get("value") == "context")]
    bad = []
    if sorted(u["arm"] for u in ref_u) != sorted(REF_ARMS):
        bad.append(f"ref units {sorted(u['arm'] for u in ref_u)} != {sorted(REF_ARMS)}")
    dev_layers = parse_dev_layers(getattr(a, "dev_layers", None))
    cells = sorted((tuple(u.get("layers") or ()), u.get("window"), u.get("shrink")) for u in kv_u)
    if cells != sorted(itertools.product(dev_layers, DEV_WINDOWS, DEV_SHRINKS)):
        bad.append(f"kv cells {cells} != the 12 registered (layers, window, shrink) for layer sets {dev_layers}")
    if any(u.get("facts", "fixed") != "fixed" for u in units):
        bad.append("dev units must use the fixed dev facts")
    if bad:
        raise SystemExit("pick refused: " + "; ".join(bad))
    allu = ref_u + kv_u + gv_u
    model, commit = _one(allu, "model_id", "pick"), _one(allu, "commit", "pick")
    _one(allu, "prompts_sha256", "pick")
    for k in KV_KEYS[4:]:
        _one(kv_u + gv_u, k, "pick (kv cells)")
    if not commit:
        raise SystemExit("pick refused: units carry no commit")
    ref = {u["arm"]: u["result"] for u in ref_u}
    rows = [{**{k: u[k] for k in PICK_KEYS}, **u["result"], "engagement": u.get("engagement") or {}} for u in kv_u]
    res = {**dev_pick(ref, rows), "model_id": model, "commit": commit, "prompts_sha256": ref_u[0].get("prompts_sha256"),
           "dev_layers": [list(x) for x in dev_layers],
           "kv_config": {k: kv_u[0].get(k) for k in KV_KEYS[3:]},
           "ref": {arm: {k: r.get(k) for k in ("recall", "generic_kl", "heldout_kl_dev", "answer_logprob")}
                   for arm, r in ref.items()},
           "report": [{"tag": u["tag"], "arm": u["arm"], "value": u.get("value"), **{k: u.get(k) for k in PICK_KEYS},
                       **{k: u["result"].get(k) for k in ("recall", "generic_kl", "heldout_kl_dev", "answer_logprob")},
                       **{k: (u.get("engagement") or {}).get(k) for k in ("tell_top1_frac", "ans_nll_end")}}
                      for u in gv_u]}
    print(json.dumps(res, indent=1))
    if a.out:
        atomic_write(a.out, res)


def check_units(units, pick=None):
    """One instrument: one model, commit and prompts list; one kv config across the kv arms; the pick's when given."""
    model, commit = _one(units, "model_id", "score"), _one(units, "commit", "score")
    _one(units, "prompts_sha256", "score")
    facts = _one([{"facts": u.get("facts", "fixed")} for u in units], "facts", "score")
    loc = [u for u in units if u["arm"] in KV_ARMS]
    cfg = {k: _one(loc, k, "score (kv arms)") for k in KV_KEYS if k != "value"}
    # the backprop arm says so in its own unit; the three forward-only arms share one value rule
    cfg["value"] = _one([u for u in loc if u["arm"] != "kv_grad_value"], "value", "score (kv arms)")
    wrong = [u.get("value") for u in loc if u["arm"] == "kv_grad_value" and u.get("value") != "grad"]
    if wrong:
        raise SystemExit(f"kv_grad_value units carry value {wrong}, not 'grad'")
    if pick is not None:
        want = [pick["pick"][k] for k in PICK_KEYS] + [pick["model_id"], pick["commit"]]
        got = [cfg[k] for k in PICK_KEYS] + [model, commit]
        if got != want:
            raise SystemExit(f"units (layers, window, shrink, model, commit) {got} != pick {want}")
        for k, v in (pick.get("kv_config") or {}).items():
            if cfg.get(k) != v:
                raise SystemExit(f"units {k} {cfg.get(k)} != pick {v}")
    return {**cfg, "model_id": model, "commit": commit, "facts": facts}


def cmd_score(a):
    units = [u for u in _load_dir(a.dir, f"{a.tag}_s*_*.json") if u.get("seed") in SEEDS and u.get("tag") == a.tag
             and u.get("arm") in ARMS]
    recs = {}
    for u in units:
        rec = dict(u["result"])
        rec["engagement"] = u.get("engagement") or {}
        recs.setdefault(u["arm"], {})[u["seed"]] = rec
    missing = [(arm, s) for arm in ARMS for s in SEEDS if s not in recs.get(arm, {})]
    if missing:
        raise SystemExit(f"missing units: {missing}")
    inst = check_units(units, read_pick(a.pick) if a.pick else None)
    res = {**verdict(recs, facts=inst["facts"]), "config": inst}
    print(json.dumps(res, indent=1))
    if a.out:
        atomic_write(a.out, res)


def cmd_combine(a):
    vs = []
    for p in (a.v01, a.v04):
        with open(p) as fh:
            vs.append(json.load(fh).get("verdict"))
    res = {"v01": vs[0], "v04": vs[1], "verdict": combine(*vs)}
    print(json.dumps(res, indent=1))
    if a.out:
        atomic_write(a.out, res)


def run_units(a, c, base, *, PROMPTS, GENERIC, build_arm_episodes, evaluate, sleep, keys_all, facts, PlasticCortex,
              bank=None):
    """The per-(seed, arm) loop of `run` on a loaded cortex `c` (tests pass a stub cortex). Each arm is one atomic unit;
    existing units are skipped (resume). no_sleep and gradient use PlasticCortex(c) (the frozen reference: rank 8 on
    every layer); the kv arms use PlasticCortex(c, rank=a.rank, layers=a.layer_list). With a.facts == "bank" (never
    on the dev seed) the seed's 12 facts are a held-out draw from bank = {"rows", "never_told", "ask", "told"}, the
    same draw in every arm; the told episodes, the questions and the read-outs all come from that draw."""
    dev_p, ver_p = split_prompts(PROMPTS, a.prompts_sha)
    psha = prompts_sha(PROMPTS)
    if a.pick:
        p = read_pick(a.pick)
        if p.get("model_id") != _model_id(a.model):
            raise SystemExit(f"pick model {p.get('model_id')} != --model {_model_id(a.model)}")
        a.layer_list, a.window, a.shrink = list(p["pick"]["layers"]), p["pick"]["window"], p["pick"]["shrink"]
        for k, v in (p.get("kv_config") or {}).items():
            if getattr(a, k) != v:
                raise SystemExit(f"--{k.replace('_', '-')} {getattr(a, k)} != pick {v}")
    prov = provenance(a.device, "float32")
    if a.pick and p.get("commit") != prov["commit"]:
        raise SystemExit(f"pick commit {p.get('commit')} != this code's commit {prov['commit']}")
    todo = [arm for arm in a.arm_list if not os.path.exists(unit_path(a.out_dir, a.tag, a.seed, arm))]
    mode = getattr(a, "facts", "fixed")
    if mode not in FACTS_MODES:
        raise SystemExit(f"--facts {mode!r} not in {FACTS_MODES}")
    if mode == "bank":
        if a.seed == DEV_SEED:
            raise SystemExit("--facts bank is for the verdict seeds; the dev seed uses the fixed dev facts")
        if bank is None:
            raise SystemExit("--facts bank needs the facts bank")
        rows = draw_facts(a.seed, bank["rows"])
        facts = fact_triples(rows)
        eps = [bank["told"](r[0]) for r in rows]
        evaluate = lambda pc, st, _keys: evaluate_facts(pc, st, rows, bank["never_told"], GENERIC, bank["ask"])
    else:
        eps = build_arm_episodes(a.seed)["sleep_true"]
    labels = [next((k for s, _, k in facts if s in text), None) for text, _ in eps]
    base_unit = {"tag": a.tag, "seed": a.seed, "model": a.model, "model_id": _model_id(a.model), "steps": a.steps,
                 "prompts_sha256": psha, "pick": a.pick, "facts": mode, "fact_keys": [k for _, _, k in facts], **prov}
    cfg = {"layers": list(a.layer_list), "window": a.window, "shrink": a.shrink, "value": a.value, "eps": a.eps,
           "clamp": a.clamp, "rank": a.rank, "n_targets": a.n_targets, "n_dir": a.n_dir, "sigma": a.sigma,
           "max_iters": a.max_iters, "budget_mult": a.budget_mult}
    for arm in todo:
        t1 = time.time()
        torch.manual_seed(a.seed)
        kv = arm in KV_ARMS
        pc = PlasticCortex(c, rank=a.rank, layers=list(a.layer_list)) if kv else PlasticCortex(c)
        eng = {}
        lg = lambda msg, arm=arm: print(arm, msg, flush=True)
        if arm == "no_sleep":
            eng = {"kind": "none", "steps_run": 0}
        elif arm == "gradient":
            ce0 = replay_ce(pc, base, eps)
            losses = sleep(pc, base, eps, GENERIC, steps=a.steps, lr=a.grad_lr, kl_weight=a.kl_weight, seed=a.seed, log=lg)
            eng = {**_loss_engagement("gradient", losses), "loss_start": ce0, "loss_end": replay_ce(pc, base, eps),
                   "forwards": 2 * a.steps, "backwards": a.steps}
            eng["replay_end"] = eng["loss_end"]
        else:
            kv_night(pc, base, eps, GENERIC, layers=a.layer_list, window=a.window,
                     value="grad" if arm == "kv_grad_value" else a.value, eps=a.eps, shrink=a.shrink, clamp=a.clamp,
                     n_targets=a.n_targets, n_dir=a.n_dir, sigma=a.sigma, max_iters=a.max_iters, grad_steps=a.steps, budget_mult=a.budget_mult, seed=a.seed,
                     pairing=PAIRING_OF[arm], keys=KEYS_OF[arm], labels=labels, log=lg, info=eng)
        r = evaluate(pc, base, keys_all)
        r.update(graded(pc, base, facts))
        # dev/verdict firewall: the VERDICT half is never computed on the dev seed
        r["heldout_kl"] = None if a.seed == DEV_SEED else heldout_drift(pc, base, ver_p)
        r["heldout_kl_dev"] = heldout_drift(pc, base, dev_p)
        r["adapter_norm"] = pc.adapter_norm()
        r["factor_norms"] = pc.factor_norms()
        eng["adapter_norm"] = r["adapter_norm"]
        unit = {**base_unit, "arm": arm, **{k: (cfg[k] if kv else None) for k in KV_KEYS},
                **({"value": "grad"} if arm == "kv_grad_value" else {}),
                "grad_lr": a.grad_lr if arm == "gradient" else None, "pairing": PAIRING_OF.get(arm),
                "keys": KEYS_OF.get(arm), "elapsed_s": time.time() - t1, "engagement": eng, "result": r}
        atomic_write(unit_path(a.out_dir, a.tag, a.seed, arm), unit)
        print(arm, {k: v for k, v in r.items() if not k.endswith("_items")}, flush=True)
    return todo


def cmd_run(a):
    guard()
    want = [x.strip() for x in a.arms.split(",") if x.strip()]
    if not want or [x for x in want if x not in ARMS]:
        raise SystemExit(f"unknown arms; choose from {ARMS}")
    a.arm_list = want
    a.layer_list = parse_layers(a.layers)
    if not a.layer_list:
        raise SystemExit("--layers is empty")
    if not [arm for arm in want if not os.path.exists(unit_path(a.out_dir, a.tag, a.seed, arm))]:
        print("all units done", flush=True)
        return
    from brain.brain import BIRTH
    from brain.cortex import Cortex
    from brain.experiments.facts import FACTS
    from brain.experiments.mix_night_screen import PROMPTS
    from brain.experiments.facts_bank import FACTS48, NEVER_TOLD
    from brain.experiments.sleep_probe import GENERIC, _told, ask, build_arm_episodes, evaluate
    from brain.plastic_cortex import PlasticCortex as PC
    from brain.sleep import sleep
    t0 = time.time()
    c = Cortex(model_path=a.model, device=a.device)
    _, base = c.read(BIRTH, None)
    base = [s.float() for s in base]
    todo = run_units(a, c, base, PROMPTS=PROMPTS, GENERIC=GENERIC, build_arm_episodes=build_arm_episodes,
                     evaluate=evaluate, sleep=sleep, keys_all=[k for _, _, k in FACTS], facts=FACTS, PlasticCortex=PC,
                     bank={"rows": FACTS48, "never_told": NEVER_TOLD, "ask": ask, "told": _told})
    print(f"done {len(todo)} units in {time.time() - t0:.0f}s", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--arms", default=",".join(ARMS))
    r.add_argument("--value", default="search", choices=list(VALUES), help="context = the copy-mode contrast (report only)")
    r.add_argument("--window", type=int, default=1, help="eligible positions up to each predicting one")
    r.add_argument("--eps", type=float, default=0.1, help="isotropic floor of the keep covariance, x its mean energy")
    r.add_argument("--shrink", type=float, default=1.0, help="ridge among the stored keys, x their mean novelty: how "
                   "readily a request at a non-novel key is refused")
    r.add_argument("--clamp", type=float, default=1.0, help="value row norm cap, x the free top-layer residual norm")
    r.add_argument("--rank", type=int, default=RANK, help="rank units per carrier layer (value path)")
    r.add_argument("--layers", default=",".join(str(x) for x in CARRIER_01B),
                   help="carrier layers, in write order (0.1B T0: 0,4,5; 0.4B needs its own T0)")
    r.add_argument("--max-iters", type=int, default=MAX_ITERS, help="search iterations per (telling, layer), budget allowing")
    r.add_argument("--n-targets", type=int, default=N_TARGETS, help="most surprising heard tokens stored per telling")
    r.add_argument("--n-dir", type=int, default=8, help="antithetic pairs per search iteration")
    r.add_argument("--sigma", type=float, default=0.1, help="search noise on alpha")
    r.add_argument("--budget-mult", type=float, default=BUDGET_MULT)
    r.add_argument("--facts", default="fixed", choices=list(FACTS_MODES),
                   help="fixed = the 12 dev facts (default); bank = a seeded held-out draw (the registered six-seed mode)")
    r.add_argument("--kl-weight", type=float, default=1.0)
    r.add_argument("--grad-lr", type=float, default=5e-4)
    r.add_argument("--steps", type=int, default=240, help="the gradient arm's steps (sets the rule's budget)")
    r.add_argument("--device", default="cpu")
    r.add_argument("--tag", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--pick", default=None, help="dev pick.json: layers, window, shrink from it; model, commit, config must match")
    r.add_argument("--prompts-sha", default=PROMPTS_SHA256)
    p = sub.add_parser("pick")
    p.add_argument("--dir", required=True)
    p.add_argument("--ref-tag", default="ref")
    p.add_argument("--out", default=None)
    p.add_argument("--dev-layers", default=None, help="layer sets of the dev grid, e.g. '0,4,5;4,5' (default: the 0.1B ones)")
    g = sub.add_parser("formgate")
    g.add_argument("--dir", required=True)
    g.add_argument("--ref-tag", default="ref")
    g.add_argument("--out", default=None)
    s = sub.add_parser("score")
    s.add_argument("--dir", required=True)
    s.add_argument("--tag", required=True)
    s.add_argument("--out", default=None)
    s.add_argument("--pick", default=None)
    c = sub.add_parser("combine")
    c.add_argument("--v01", required=True)
    c.add_argument("--v04", required=True)
    c.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    {"run": cmd_run, "pick": cmd_pick, "formgate": cmd_formgate, "score": cmd_score, "combine": cmd_combine}[a.cmd](a)


if __name__ == "__main__":
    main()
