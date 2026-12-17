# Capability: Lifelong learning
# Scope: interference wall, WRB Step 0 "keyread" = Stage A (replay-condition read) and Stage B (wake + no-frame read) of the entity-key round; report-only, no Brain switch, no default, no core edit (Stage C, the build, is NOT here)
# Record: brain/research/2026-12-17-entity-key-design-round.md (sections 4 Stage A/B, 5 nulls, 6 engagement, 8 code to reuse)
# Expected-fail: STOP-A is the likely outcome (the round's honest prior for GO is 20-30%: y at layer l feeds k_in at l+1, which stays frame-dominated, so the entity may be a small share of the time-mix readout's variance); a STOP is a verdict on the value-token time-mix readout as the key's source, not on entity separation, and it moves the key to the entity token's own position (read C3)
"""WRB-S0 keyread (dev split, seeds 42 and 43). Report-only: no brain default changes, no Brain switch, no core edit.
brain/plastic_cortex.py is untouched: the taps are instance-level _tmix / _cmix on ONE PlasticCortex (the pattern of
aew_s0._tap_rows), removed on exit; each returns the class method's own output, so every forward is the plain forward.
The _tmix tap re-runs the class's default time-mix path (no CDS deposit, no ACS-2 gate: refused) to read y_t after the
ln_x group norm; brain/tests/test_wrb_s0.py proves that copy equals PlasticCortex._tmix bit for bit.

Homes: <root>/_uon_s<seed>/pre_night2 (the state night 2 replays), opened on a DISK COPY (aew_s0.brain_copy).
SIGNALS per layer l (all 2048-d at 1.5B), every one centred on mu and coded:
  C1 (primary) y_t after the ln_x group norm, all heads, before the r_k bonus, the gate g and output.weight
  C0 (instrument, key null) k_in of the channel mix at the same layer
  C2 (report) S_t q, q a fixed random unit vector per head (seeded), S_t the WKV state after token t
  C3 (report) k_in at the ENTITY token: the item's entity word = the word its telling (before the value) shares with its
      direct question that is rarest over the bank's catalog texts (document frequency; ties -> the later word); its
      last token in the telling (TOLD) and in the question segment (Q). Positions only: no new text.
CENTRING: mu = the mean over all token rows of a fixed birth calibration set, adapters OFF, from base_state, frozen. The
  doc's "frozen_replies prompt list" does not exist as a fixed list in the repo (acs2_s0.frozen_replies reads a life's
  own read rows). SUBSTITUTE (stated in the json and md): brain/experiments/mix_night_screen.PROMPTS (24 ordinary prompts,
  none from the life banks), each as "User: <p>\\n\\n<asst>". Pool-mean variant (report only): the mean over every token
  row of the replay texts (as aew geo).
CODE: phi = k-WTA_4 (dg_separation._kwta) of a seeded sparse sign expansion to 128 units, fan-in 16; overlap |a & b| / 4
  (chance 1/32); every metric is the mean over code seeds 0-4.
ROWS: items fixed by the doc (same-frame siblings, cross-frame Volvo/bike pairs out); Y is a sibling of X iff (X, Y) is an
  aew "sibling" pair (same frame family, not an update pair). TOLD = the value row of the item's telling in the replayed
  episode (aew_s0.value_row), from base_state, adapters ON. Q = aew_s0.question_prefixes (direct, reworded; + the host
  answer frame), last position. D = the never-told D items' question prefixes.
  OWN = ov(Q(X), TOLD(X)); CAP = ov(Q(X), TOLD(Y)); WIN = share of Q rows with OWN > max_Y CAP (ties lose); FALSE = share
  of D rows whose max ov with any told item's TOLD >= median OWN; margin = OWN - max_Y CAP (report).
STAGE A (condition R). l_c* = argmax over LAYER_GRID of median(OWN - CAP), s42, C1 (ties -> the lower layer); judged at
  l_c*. The doc defines CAP per sibling Y, so the median runs over every (Q row, sibling Y) pair (pair_margin_med; the
  same reading as A2's median CAP). Report-only beside it: median(OWN - max_Y CAP) and median(OWN - mean_Y CAP).
  VOID rows (< 8 resolved sibling Q rows on a seed), VOID instrument (s43 C0 sibling told/told centred cos < 0.80),
  VOID easy rows (C0 passes A1-A3 on s43); STOP-A if s43 fails any of A1 OWN >= 0.40, A2 CAP <= 0.15, A3 WIN >= 0.75,
  A4 FALSE <= 0.25, or its label null (1000 seeded within-seed permutations of the told labels; WIN must exceed the
  null's 95th percentile); UNSTABLE (a STOP) if s42 fails A1-A4; STOP-A if s42's label null fails; else GO-A.
STAGE B (only on GO-A; l_c* read back from the Stage A json). W: from the opened home's b.state, hippocampus.recall and
  reinstate called as Brain._speak_turn calls them, then the question prefix; N: "User: <q>\\n\\n<asst>" from base_state,
  first reply position. TOLD from condition R. GO-B iff on each seed W median OWN >= 0.30, W WIN >= 0.65, W WIN on
  sibling-recalled rows >= 0.50 (if >= 3 such rows), N WIN >= 0.60; else STOP-B. NOTE: a home does not persist the
  conversation state, so the opened b.state is the birth base (recorded as state_is_base); W then differs from the
  base by the reinstated episode only. W bypasses the familiarity/FOK gate (known = True: every row recalls) and reads
  adapters ON as the doc says; the live _say speaks adapters ON only when the cortex is active (a changed synapse and
  consolidated_on): both recorded per seed (known_gate, cortex_changed, cortex_active).
Two seeds: a Step-0 gate, no generalisation claim. Nothing here changes a Brain default.

    python -m brain.experiments.wrb_s0 --stage AB --seeds 42 43 --model 1.5b --device cuda \\
        --out brain/experiments/results/wrb_s0/
GPU (1.5B, budget per the doc, unmeasured): Stage A ~3 GPU-min (2 opens, ~120 short no-grad forwards), Stage B ~3.
From the worktree, after tools/mem_ok.sh:
    bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash /home/dant123/Projects/sim/tools/memcap.sh 20 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.wrb_s0 --stage AB --seeds 42 43 --model 1.5b --device cuda --out brain/experiments/results/wrb_s0/'
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import statistics
import tempfile
import time
import types

import torch
import torch.nn.functional as F

from brain.dg_separation import _kwta
from brain.experiments import aew_s0 as A
from brain.plastic_cortex import PlasticCortex

SEEDS = (42, 43)
SELECT_SEED, JUDGE_SEED = 42, 43
REPO = A.REPO
RECORD = "brain/research/2026-12-17-entity-key-design-round.md"
OUT_DEFAULT = "brain/experiments/results/wrb_s0/"
WORK_DEFAULT = os.path.join(REPO, "_scratch_wrb", "work")
# fixed before data (doc section 4)
ITEMS = {42: ("admin", "d05", "u_job", "pixel", "d06", "marguerite", "d01"),
         43: ("pixel", "d02", "marguerite", "d01")}
LAYER_GRID = (4, 8, 12, 16, 20)
N_UNITS, FAN_IN, K_ACT = 128, 16, 4
CODE_SEEDS = (0, 1, 2, 3, 4)
MIN_ROWS = 8
A1_OWN, A2_CAP, A3_WIN, A4_FALSE = 0.40, 0.15, 0.75, 0.25
INSTR_COS = 0.80
N_PERM, PERM_Q = 1000, 0.95
PERM_SEED = 20261217
B_OWN, B_WIN, B_SIB_WIN, B_SIB_MIN, B_N_WIN = 0.30, 0.65, 0.50, 3, 0.60
C2_Q_SEED = 31337
SIGNALS = ("C1", "C0", "C2", "C3")
SRC = {"C1": "C1", "C0": "C0", "C2": "C2", "C3": "C0"}     # C3 is k_in (the C0 tap) at the entity token
CALIB_SOURCE = "brain/experiments/mix_night_screen.py PROMPTS (substitute for the absent frozen_replies prompt list)"


# ================================================================ the tap (instance-level, removed on exit)
def tmix_readout(self, i, x, x_prev, v_first, state, q=None):
    """PlasticCortex._tmix's default path verbatim (no CDS deposit, no ACS-2 gate) -> (out, x_last, state, v_first,
    y_n, sq): y_n = y after the ln_x group norm (before the r_k bonus, g and output.weight); sq (T, H*N) = S_t q per
    token (None without q)."""
    z, H, N = self.z, self.H, self.N
    a_ = f"blocks.{i}.att."
    T = x.shape[0]
    xx = torch.cat((x_prev.unsqueeze(0), x[:-1, :])) - x
    xr, xw, xk = x + xx * z[a_ + "x_r"], x + xx * z[a_ + "x_w"], x + xx * z[a_ + "x_k"]
    xv, xa, xg = x + xx * z[a_ + "x_v"], x + xx * z[a_ + "x_a"], x + xx * z[a_ + "x_g"]
    r = xr @ z[a_ + "receptance.weight"]
    w = torch.tanh(xw @ z[a_ + "w1"]) @ z[a_ + "w2"]
    k = xk @ z[a_ + "key.weight"]
    v = xv @ z[a_ + "value.weight"]
    a = torch.sigmoid(z[a_ + "a0"] + (xa @ z[a_ + "a1"]) @ z[a_ + "a2"])
    g = torch.sigmoid(xg @ z[a_ + "g1"]) @ z[a_ + "g2"]
    kk = F.normalize((k * z[a_ + "k_k"]).view(T, H, N), dim=-1, p=2.0).view(T, H * N)
    k = k * (1 + (a - 1) * z[a_ + "k_a"])
    if i == 0:
        v_first = v
    else:
        v = v + (v_first - v) * torch.sigmoid(z[a_ + "v0"] + (xv @ z[a_ + "v1"]) @ z[a_ + "v2"])
    w = torch.exp(-0.606531 * torch.sigmoid((z[a_ + "w0"] + w).float()))
    outs, sq = [], []
    for t in range(T):
        vk = v[t].view(H, N, 1) @ k[t].view(H, 1, N)
        ab = (-kk[t]).view(H, N, 1) @ (kk[t] * a[t]).view(H, 1, N)
        state = state * w[t].view(H, 1, N) + state @ ab.float() + vk.float()
        outs.append((state.to(dtype=x.dtype) @ r[t].view(H, N, 1)).view(H * N))
        if q is not None:
            sq.append((state @ q.view(H, N, 1).float()).view(H * N))
    y = torch.stack(outs)
    y = F.group_norm(y, num_groups=H, weight=z[a_ + "ln_x.weight"], bias=z[a_ + "ln_x.bias"], eps=64e-5)
    y_n = y
    y = y + ((r * k * z[a_ + "r_k"]).view(T, H, N).sum(dim=-1, keepdim=True) * v.view(T, H, N)).view(T, H * N)
    out = (y * g) @ z[a_ + "output.weight"]
    return out, x[-1, :], state, v_first, y_n, (torch.stack(sq) if q is not None else None)


class Tap:
    """Installed on ONE PlasticCortex: records rows[sig][layer] = (T, d) float CPU for C1, C2 (the _tmix copy) and C0
    (k_in), for the layers asked; the forward returns the class methods' own outputs. Refuses a CDS deposit or an
    ACS-2 gate (the copy is the default path only)."""

    def __init__(self, plastic, layers, qs: dict | None = None):
        if getattr(plastic, "slept_gate", None) is not None or getattr(plastic, "A_d", None) is not None:
            raise ValueError("the keyread tap reads the default time-mix path only (no ACS-2 gate, no CDS deposit)")
        self.p, self.layers, self.qs = plastic, set(int(l) for l in layers), qs or {}
        self.rows: dict = {}
        self.calls = 0

    def __enter__(self):
        p, tap = self.p, self
        if "_tmix" in p.__dict__ or "_cmix" in p.__dict__:
            raise RuntimeError("a tap is already installed on this plastic")

        def _tmix(self_, i, x, x_prev, v_first, state):
            out = PlasticCortex._tmix(self_, i, x, x_prev, v_first, state)
            if i in tap.layers:
                with torch.no_grad():
                    r = tmix_readout(self_, i, x, x_prev, v_first, state, tap.qs.get(i))
                tap.rows.setdefault("C1", {})[i] = r[4].detach().float().cpu()
                if r[5] is not None:
                    tap.rows.setdefault("C2", {})[i] = r[5].detach().float().cpu()
                tap.calls += 1
            return out

        def _cmix(self_, i, x, x_prev):
            out = PlasticCortex._cmix(self_, i, x, x_prev)
            if i in tap.layers:
                f = f"blocks.{i}.ffn."
                xx = torch.cat((x_prev.unsqueeze(0), x[:-1, :])) - x
                tap.rows.setdefault("C0", {})[i] = (x + xx * self_.z[f + "x_k"]).detach().float().cpu()
            return out
        p._tmix = types.MethodType(_tmix, p)
        p._cmix = types.MethodType(_cmix, p)
        return self

    def __exit__(self, *exc):
        for a in ("_tmix", "_cmix"):
            if a in self.p.__dict__:
                delattr(self.p, a)
        return False


def c2_queries(plastic, layers) -> dict:
    """{layer: q (H, N)}: a fixed random unit vector per head, seeded per layer (no global RNG)."""
    dev = plastic.z["emb.weight"].device
    out = {}
    for l in layers:
        g = torch.Generator().manual_seed(C2_Q_SEED + int(l))
        out[int(l)] = F.normalize(torch.randn(plastic.H, plastic.N, generator=g), dim=-1).to(dev)
    return out


def read_texts(plastic, state, pipe, texts, layers, qs=None, on: bool = True) -> dict:
    """{text: {"ids", "rows": {sig: {layer: (T, d)}}}} under the tap, no grad, adapters `on`, from `state` (cast to the
    plastic's dtype, as LiveCortex.forward does); plastic.enabled put back."""
    dt = plastic.z["emb.weight"].dtype
    was = plastic.enabled
    out = {}
    try:
        plastic.enabled = bool(on)
        with torch.no_grad(), Tap(plastic, layers, qs) as tap:
            for t in dict.fromkeys(texts):
                tap.rows = {}
                ids = pipe.encode(t)
                plastic(list(ids), [s.to(dt).clone() for s in state])
                out[t] = {"ids": list(ids), "rows": tap.rows}
    finally:
        plastic.enabled = was
    return out


def mean_rows(reads: dict) -> dict:
    """{sig: {layer: mean over every token row of every text}} (C3 shares C0's)."""
    acc = {}
    for r in reads.values():
        for sig, d in r["rows"].items():
            for l, X in d.items():
                s, n = acc.get((sig, l), (0.0, 0))
                acc[(sig, l)] = (s + X.double().sum(0), n + X.shape[0])
    mu = {}
    for (sig, l), (s, n) in acc.items():
        mu.setdefault(sig, {})[l] = (s / n).float()
    if "C0" in mu:
        mu["C3"] = mu["C0"]
    return mu


def tensor_hash(ts) -> str:
    h = hashlib.sha256()
    for t in ts:
        h.update(t.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def mu_hash(mu: dict, layers=None) -> str:
    return tensor_hash([mu[s][l] for s in sorted(mu) for l in sorted(mu[s]) if layers is None or l in layers])


def calib_texts(asst: str = "Assistant:") -> list:
    from brain.experiments.mix_night_screen import PROMPTS
    _, _, _, U = A._lazy()
    return [U.q_prefix(p, asst) for p in PROMPTS]


# ================================================================ the code (pure)
_CODES: dict = {}


def code_of(d: int, seed: int):
    """(fan (E, FAN_IN) long, sign (E, FAN_IN)) for input dim d and code seed (cached; own generator)."""
    key = (d, seed)
    if key not in _CODES:
        g = torch.Generator().manual_seed(int(seed))
        fan = torch.randint(0, d, (N_UNITS, FAN_IN), generator=g)
        sg = torch.randint(0, 2, (N_UNITS, FAN_IN), generator=g).float() * 2 - 1
        _CODES[key] = (fan, sg)
    return _CODES[key]


def phi(X: torch.Tensor, seed: int) -> torch.Tensor:
    """X (n, d) centred rows -> (n, N_UNITS) binary k-WTA_K_ACT codes."""
    fan, sg = code_of(X.shape[1], seed)
    h = (X.float()[:, fan] * sg).sum(-1)
    return _kwta(h, K_ACT)


def overlap_metrics(told: dict, q: list, d: list, sib: dict, mu, code_seeds=CODE_SEEDS) -> dict:
    """told {iid: vec} (every told item with a row; FALSE compares against all of them), q [(iid, tag, vec)], d [(iid,
    tag, vec)], sib {iid: [sibling iids]}, mu (d,) or None (no centring). Each metric per code seed, then the mean.
    Q rows count only if their own TOLD row and >= 1 sibling TOLD row exist. -> metrics + per-row means; the
    per-code-seed overlap matrices under "_O" (for the label null; stripped from the json)."""
    cols = sorted(told)
    rows = [(x, tag, v) for x, tag, v in q if x in told and any(y in told for y in sib.get(x, ()))]
    out = {"n_rows": len(rows), "n_q": len(q), "n_d": len(d), "cols": cols, "code_seeds": list(code_seeds)}
    if not rows:
        return {**out, "own_med": None, "cap_med": None, "win": None, "false": None, "margin_med": None,
                "pair_margin_med": None, "meancap_margin_med": None, "active_ok": None, "rows": [], "_O": None}
    c = (lambda v: v - mu) if mu is not None else (lambda v: v)
    T = torch.stack([c(told[i]) for i in cols])
    Q = torch.stack([c(v) for _, _, v in rows])
    D = torch.stack([c(v) for _, _, v in d]) if d else None
    per, Os, active, win_rows, own_rows, cap_rows = [], [], [], [], [], []
    for s in code_seeds:
        ct, cq = phi(T, s), phi(Q, s)
        active.append(bool((ct.sum(1) == K_ACT).all() and (cq.sum(1) == K_ACT).all()))
        O = cq @ ct.t() / K_ACT                                         # (rows, cols)
        Os.append(O)
        own, caps, mx, mn, pair = [], [], [], [], []
        for r, (x, _, _) in enumerate(rows):
            own.append(float(O[r, cols.index(x)]))
            cs = [float(O[r, cols.index(y)]) for y in sib[x] if y in told]
            caps += cs
            pair += [own[-1] - c for c in cs]
            mx.append(max(cs))
            mn.append(sum(cs) / len(cs))
        wins = [o > m for o, m in zip(own, mx)]
        om = statistics.median(own)
        fl = None
        if D is not None:
            cd = phi(D, s)
            active[-1] = active[-1] and bool((cd.sum(1) == K_ACT).all())
            best = (cd @ ct.t() / K_ACT).max(1).values
            fl = float((best >= om).float().mean())
        per.append({"own_med": om, "cap_med": statistics.median(caps), "win": sum(wins) / len(wins), "false": fl,
                    "margin_med": statistics.median([o - m for o, m in zip(own, mx)]),
                    "pair_margin_med": statistics.median(pair),
                    "meancap_margin_med": statistics.median([o - m for o, m in zip(own, mn)])})
        win_rows.append(wins)
        own_rows.append(own)
        cap_rows.append(mx)
    for k in ("own_med", "cap_med", "win", "false", "margin_med", "pair_margin_med", "meancap_margin_med"):
        vals = [p[k] for p in per]
        out[k] = statistics.fmean(vals) if all(v is not None for v in vals) else None
    n = len(code_seeds)
    out["rows"] = [{"item": x, "tag": tag, "own": sum(o[r] for o in own_rows) / n,
                    "max_cap": sum(m[r] for m in cap_rows) / n, "win_frac": sum(w[r] for w in win_rows) / n}
                   for r, (x, tag, _) in enumerate(rows)]
    out["per_code_seed"] = per
    out["active_ok"] = all(active)
    out["active_ok_per_seed"] = dict(zip([str(s) for s in code_seeds], active))
    out["_O"] = Os
    return out


def subset_win(m: dict, keep) -> tuple:
    """(WIN on the rows whose index is in keep, n): the mean over code seeds of the subset WIN (= mean of win_frac)."""
    r = [x["win_frac"] for i, x in enumerate(m.get("rows", [])) if i in set(keep)]
    return (statistics.fmean(r) if r else None), len(r)


def label_null(m: dict, sib: dict, items, n: int = N_PERM, seed: int = PERM_SEED) -> dict:
    """Within-seed label permutation of WIN: the told labels of the listed items (with a TOLD row) are permuted
    (TOLD'(X) = TOLD(pi(X))), the sibling structure kept; n seeded draws; WIN averaged over code seeds as observed."""
    if not m.get("_O") or not m["rows"]:
        return {"observed": None, "p95": None, "pass": None, "n": 0}
    cols = m["cols"]
    lab = [x for x in items if x in cols]
    ci = {x: cols.index(x) for x in cols}
    rows = [r["item"] for r in m["rows"]]

    def win(pi: dict) -> float:
        ws = []
        for O in m["_O"]:
            w = 0
            for r, x in enumerate(rows):
                own = float(O[r, ci[pi.get(x, x)]])
                mx = max(float(O[r, ci[pi.get(y, y)]]) for y in sib[x] if y in ci)
                w += own > mx
            ws.append(w / len(rows))
        return statistics.fmean(ws)
    obs = win({})
    g = torch.Generator().manual_seed(int(seed))
    null = []
    for _ in range(n):
        p = torch.randperm(len(lab), generator=g).tolist()
        null.append(win({x: lab[j] for x, j in zip(lab, p)}))
    p95 = float(torch.quantile(torch.tensor(null), PERM_Q))
    return {"observed": obs, "p95": p95, "null_mean": statistics.fmean(null), "pass": obs > p95, "n": n,
            "seed": int(seed), "labels": lab}


def centred_cos(told: dict, pairs: list, mu) -> dict:
    """{kind: {"median", "n", "pairs"}} centred cosine between two items' TOLD rows; pairs [(a, b, kind)]."""
    out = {}
    for a, b, kind in pairs:
        if a not in told or b not in told:
            continue
        va, vb = told[a] - mu, told[b] - mu
        c = float(F.cosine_similarity(va, vb, dim=0))
        out.setdefault(kind, []).append({"a": a, "b": b, "cos": c})
    return {k: {"median": statistics.median([p["cos"] for p in v]), "n": len(v), "pairs": v} for k, v in out.items()}


# ================================================================ verdicts (pure; fixed before data)
def a_checks(m: dict | None) -> dict:
    m = m or {}
    ok = lambda v, f: v is not None and f(v)   # noqa: E731
    return {"A1": ok(m.get("own_med"), lambda v: v >= A1_OWN), "A2": ok(m.get("cap_med"), lambda v: v <= A2_CAP),
            "A3": ok(m.get("win"), lambda v: v >= A3_WIN), "A4": ok(m.get("false"), lambda v: v <= A4_FALSE)}


A_RULES = {"rows": f"VOID if fewer than {MIN_ROWS} same-frame sibling Q rows resolve on either seed",
           "instrument": f"VOID if s{JUDGE_SEED} C0 sibling told/told centred cos at l_c* < {INSTR_COS}",
           "easy": f"VOID if C0 passes A1-A3 on s{JUDGE_SEED} at l_c*",
           "A1": f"median OWN >= {A1_OWN}", "A2": f"median CAP <= {A2_CAP}", "A3": f"WIN >= {A3_WIN}",
           "A4": f"FALSE <= {A4_FALSE}",
           "GO-A": f"A1-A4 hold on s{JUDGE_SEED} and on s{SELECT_SEED} (else UNSTABLE, a STOP), and on each seed WIN > the "
                   f"label null's {PERM_Q:.0%} percentile ({N_PERM} draws), else STOP-A",
           "l_c*": f"argmax over {list(LAYER_GRID)} of median(OWN - CAP) over every (sibling Q row, same-frame sibling Y) "
                   f"pair (the doc's CAP is per Y, as in A2's median CAP), s{SELECT_SEED}, C1, condition R, mean over code "
                   f"seeds; ties -> the lower layer. Report-only: the max-sibling-CAP margin and the mean-sibling-CAP "
                   f"margin per layer (l_c_scores_max_cap / l_c_scores_mean_cap)"}


def stage_a_verdict(lc, c1: dict, c0_judge: dict | None, c0_sib_cos, n_rows: dict, null: dict) -> dict:
    """lc: l_c* (None = not selected); c1 {seed: C1 metrics at l_c*}; c0_judge: C0 metrics at l_c* on s43; c0_sib_cos:
    s43 C0 sibling told/told centred cos (median) at l_c*; n_rows {seed: resolved sibling Q rows}; null {seed: {"pass"}}.
    -> INCOMPLETE / VOID (rows | instrument | easy rows) / STOP-A / UNSTABLE / GO-A."""
    base = {"rules": A_RULES, "l_c*": lc}
    j, s = str(JUDGE_SEED), str(SELECT_SEED)
    if lc is None or j not in c1 or s not in c1:
        return {**base, "verdict": "INCOMPLETE", "why": f"l_c* or seed {j}/{s} not read"}
    few = {k: v for k, v in n_rows.items() if v < MIN_ROWS}
    if few:
        return {**base, "verdict": "VOID", "void": "rows", "why": f"resolved sibling Q rows {few} < {MIN_ROWS}"}
    if c0_sib_cos is None or c0_sib_cos < INSTR_COS:
        return {**base, "verdict": "VOID", "void": "instrument",
                "why": f"C0 s{j} sibling told/told centred cos {c0_sib_cos} < {INSTR_COS}: geo not reproduced"}
    c0c = a_checks(c0_judge)
    if c0c["A1"] and c0c["A2"] and c0c["A3"]:
        return {**base, "verdict": "VOID", "void": "easy rows", "c0_checks": c0c,
                "why": "the key null (C0, k_in) passes A1-A3: the rows do not test entity separation"}
    checks = {k: a_checks(v) for k, v in c1.items()}
    out = {**base, "checks": checks, "c0_checks": c0c, "null": null}
    failed_j = [k for k, v in checks[j].items() if not v]
    if failed_j:
        return {**out, "verdict": "STOP-A", "why": f"s{j} fails {failed_j}"}
    if not (null.get(j) or {}).get("pass"):
        return {**out, "verdict": "STOP-A", "why": f"s{j} WIN not above the label null's {PERM_Q:.0%} percentile"}
    failed_s = [k for k, v in checks[s].items() if not v]
    if failed_s:
        return {**out, "verdict": "UNSTABLE", "why": f"s{j} passes but s{s} fails {failed_s} (a STOP)"}
    if not (null.get(s) or {}).get("pass"):
        return {**out, "verdict": "STOP-A", "why": f"s{s} WIN not above the label null's {PERM_Q:.0%} percentile"}
    return {**out, "verdict": "GO-A"}


B_RULES = {"rows": f"VOID if fewer than {MIN_ROWS} sibling Q rows resolve on either seed",
           "W1": f"W median OWN >= {B_OWN}", "W2": f"W WIN >= {B_WIN}",
           "W3": f"W WIN on sibling-recalled rows >= {B_SIB_WIN} (only if >= {B_SIB_MIN} such rows)",
           "N1": f"N WIN >= {B_N_WIN}", "GO-B": "W1-W3 and N1 on each seed, else STOP-B"}


def stage_b_verdict(w: dict, n: dict, n_rows: dict, seeds=SEEDS) -> dict:
    """w {seed: {"own_med", "win", "sib_win", "n_sib"}}, n {seed: {"win"}}, n_rows {seed: rows} -> INCOMPLETE / VOID /
    GO-B / STOP-B."""
    base = {"rules": B_RULES}
    miss = [str(s) for s in seeds if str(s) not in w or str(s) not in n]
    if miss:
        return {**base, "verdict": "INCOMPLETE", "why": f"seed(s) {miss} not read"}
    few = {k: v for k, v in n_rows.items() if v < MIN_ROWS}
    if few:
        return {**base, "verdict": "VOID", "void": "rows", "why": f"resolved sibling Q rows {few} < {MIN_ROWS}"}
    ok = lambda v, f: v is not None and f(v)   # noqa: E731
    checks = {}
    for s in (str(x) for x in seeds):
        ws, ns = w[s], n[s]
        c = {"W1": ok(ws.get("own_med"), lambda v: v >= B_OWN), "W2": ok(ws.get("win"), lambda v: v >= B_WIN),
             "W3": None if (ws.get("n_sib") or 0) < B_SIB_MIN else ok(ws.get("sib_win"), lambda v: v >= B_SIB_WIN),
             "N1": ok(ns.get("win"), lambda v: v >= B_N_WIN)}
        checks[s] = c
    failed = {s: [k for k, v in c.items() if v is False] for s, c in checks.items()}
    failed = {s: f for s, f in failed.items() if f}
    if failed:
        return {**base, "checks": checks, "verdict": "STOP-B", "why": f"failed {failed}"}
    return {**base, "checks": checks, "verdict": "GO-B"}


# ================================================================ world: rows and positions
def sibling_map(w: dict, items) -> dict:
    """{x: [y]} over the listed items: (x, y) an aew 'sibling' pair (same family, not an update pair)."""
    sib = {x: [] for x in items}
    for p in w["pairs"]:
        if p["kind"] == "sibling" and p["a"] in sib and p["b"] in sib:
            sib[p["a"]].append(p["b"])
            sib[p["b"]].append(p["a"])
    return sib


def _words(text: str) -> list:
    return [m.group(0).lower() for m in re.finditer(r"[A-Za-z]+", re.sub(r"'s\b", "", text or ""))]


def catalog_df(w: dict) -> dict:
    """Document frequency of each word over the catalog items' tellings and questions (one doc per item)."""
    df = {}
    for it in w["cat"].values():
        ws = set()
        for f in ("telling", "direct", "reworded"):
            ws |= set(_words(getattr(it, f, None)))
        for x in ws:
            df[x] = df.get(x, 0) + 1
    return df


def entity_word(w: dict, iid: str, df: dict) -> str | None:
    """The word the item's telling (before the value) shares with its direct question that is rarest over the catalog
    (ties -> the later word in the telling). None if they share no word."""
    it = w["cat"][iid]
    pre = _words(it.telling[:A.value_start(w, iid)])
    dq = set(_words(getattr(it, "direct", None)))
    cand = [(df.get(x, 0), -k, x) for k, x in enumerate(pre) if x in dq]
    return min(cand)[2] if cand else None


def token_covering(pipe, ids, char: int) -> int | None:
    """Index of the token whose decoded span covers char offset `char` of decode(ids) (None if past the end)."""
    pos = 0
    for k, t in enumerate(ids):
        n = len(pipe.decode([t]))
        if pos <= char < pos + n:
            return k
        pos += n
    return None


def word_token(pipe, ids, text: str, word: str, lo: int, hi: int) -> int | None:
    """The token covering the LAST char of the first whole-word match of `word` in text[lo:hi]."""
    if word is None:
        return None
    m = re.search(rf"\b{re.escape(word)}\b", text[lo:hi], re.I)
    if not m:
        return None
    return token_covering(pipe, ids, lo + m.end() - 1)


def value_positions(pipe, w, items, reads: dict, texts: list, df: dict) -> dict:
    """{iid: {"text", "value": row, "entity": row or None} or None}: the TOLD rows in the replayed episodes."""
    bank = {"eps": [{"text": t, "ids": reads[t]["ids"]} for t in texts]}
    out = {}
    for iid in items:
        vr = A.value_row(pipe, w, iid, bank)
        if vr is None:
            out[iid] = None
            continue
        e, t = vr
        text, ids = texts[e], reads[texts[e]]["ids"]
        tell = w["cat"][iid].telling
        lo = text.find(tell)
        out[iid] = {"text": text, "value": t,
                    "entity": word_token(pipe, ids, text, entity_word(w, iid, df), lo, lo + A.value_start(w, iid)),
                    "entity_word": entity_word(w, iid, df)}
    return out


def q_positions(pipe, w, iid, text: str, q: str, ids, df: dict) -> dict:
    """Q row positions: the last position (value) and the entity word's last token in the question segment."""
    lo = len("User: ")
    return {"value": len(ids) - 1, "entity": word_token(pipe, ids, text, entity_word(w, iid, df), lo, lo + len(q))}


def gather(reads, told_pos, qrows, drows, layers) -> dict:
    """{sig: {layer: {"told": {iid: vec}, "q": [(iid, tag, vec)], "d": [...]}}} at the value (C1, C0, C2) or entity
    (C3) positions; a None position drops that row for that signal."""
    out = {}
    for sig in SIGNALS:
        src, key = SRC[sig], ("entity" if sig == "C3" else "value")
        for l in layers:
            told = {}
            for iid, p in told_pos.items():
                if p is not None and p[key] is not None and src in reads[p["text"]]["rows"]:
                    told[iid] = reads[p["text"]]["rows"][src][l][p[key]]
            q = [(r["item"], r["tag"], reads[r["text"]]["rows"][src][l][r["pos"][key]]) for r in qrows
                 if r["pos"][key] is not None and src in reads[r["text"]]["rows"]]
            d = [(r["item"], r["tag"], reads[r["text"]]["rows"][src][l][r["pos"][key]]) for r in drows
                 if r["pos"][key] is not None and src in reads[r["text"]]["rows"]]
            out.setdefault(sig, {})[l] = {"told": told, "q": q, "d": d}
    return out


def q_rows(pipe, w, iids, df, asst: str, frame: bool = True) -> list:
    """[{item, tag, text, q, ids, pos}] for the items' direct and reworded questions (+ the host frame if `frame`)."""
    _, _, _, U = A._lazy()
    out = []
    for iid in iids:
        it = w["cat"][iid]
        pref = dict(A.question_prefixes(w, iid, asst))
        for tag, q in (("direct", it.direct), ("reworded", it.reworded)):
            text = pref[tag] if frame else U.q_prefix(q, asst)
            ids = pipe.encode(text)
            out.append({"item": iid, "tag": tag, "text": text, "q": q, "ids": list(ids),
                        "pos": q_positions(pipe, w, iid, text, q, ids, df)})
    return out


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


# ================================================================ Stage A
def _open(cortex, seed, root, work, tag, bkw):
    pre = os.path.join(root, A.PRE_FMT.format(seed=seed))
    return A.brain_copy(pre, os.path.join(work, f"{tag}_s{seed}"), cortex, {"sleep_seed": seed, **(bkw or {})},
                        A._evening2()), pre


def _home_reads(b, seed, layers, w, df):
    """Common to A and B: plastic, pipe, base (plastic dtype), mu (calibration, adapters OFF), the replay reads."""
    plastic = b._plastic()
    pipe = b.raw_cortex.pipe
    if not b.pending():
        raise RuntimeError("not a pre-night-2 home (no pending day)")
    bad = [l for l in layers if l >= plastic.L]
    if bad:
        raise ValueError(f"layer(s) {bad} outside the cortex's {plastic.L} layers")
    base = [s.float() for s in b.base]
    qs = c2_queries(plastic, layers)
    cal = calib_texts(b._asst)
    mu = mean_rows(read_texts(plastic, base, pipe, cal, layers, qs, on=False))
    texts = A._texts_of(b)
    reads = read_texts(plastic, base, pipe, texts, layers, qs, on=True)
    told_pos = value_positions(pipe, w, w["told"], reads, texts, df)
    return {"plastic": plastic, "pipe": pipe, "base": base, "qs": qs, "mu": mu, "texts": texts, "reads": reads,
            "told_pos": told_pos, "calib_n": len(cal), "mu_hash": mu_hash(mu), "base_hash": tensor_hash(b.base),
            "mu_hash_by_layer": {str(l): mu_hash(mu, (l,)) for l in layers}}


def run_a(cortex, seeds, root, work, log=print, bkw=None, layers=None) -> dict:
    layers = tuple(LAYER_GRID if layers is None else layers)
    res = {"stage": "A", "condition": "R", "layers": list(layers), "seeds": {}, "constants": _constants()}
    eng = {"seeds": {}, "code_seeds": list(CODE_SEEDS), "mu_source": CALIB_SOURCE, "mu_hash": {},
           "base_hash": {}, "code": {"units": N_UNITS, "fan_in": FAN_IN, "k": K_ACT}}
    per = {}
    for s in seeds:
        w = A.build_world(s)
        items = ITEMS[s]
        miss = [x for x in items if x not in w["told"]]
        if miss:
            raise RuntimeError(f"s{s}: doc items {miss} are not told in this world")
        df = catalog_df(w)
        sib = sibling_map(w, items)
        cm, src = _open(cortex, s, root, work, "a", bkw)
        with cm as b:
            h = _home_reads(b, s, layers, w, df)
            pipe = h["pipe"]
            qr = q_rows(pipe, w, items, df, b._asst)
            dr = q_rows(pipe, w, w["untold"], df, b._asst)
            qreads = read_texts(h["plastic"], h["base"], pipe, [r["text"] for r in qr + dr], layers, h["qs"], on=True)
        reads = {**h["reads"], **qreads}
        g = gather(reads, h["told_pos"], qr, dr, layers)
        pool_mu = mean_rows(h["reads"])
        pairs = [(p["a"], p["b"], "sibling" if p["a"] in items and p["b"] in items and p["kind"] == "sibling"
                  else p["kind"] if p["kind"] == "update" else "sibling_other") for p in w["pairs"]]
        fam = w["family"]
        told_items = [i for i in w["told"]]
        for x in range(len(told_items)):
            for y in range(x + 1, len(told_items)):
                a, bb = told_items[x], told_items[y]
                if fam.get(a) != fam.get(bb):
                    pairs.append((a, bb, "unrelated"))
        sd = {"items": list(items), "siblings": sib, "layers": {}, "home": src}
        for l in layers:
            sd["layers"][l] = {}
            for sig in SIGNALS:
                gg = g[sig][l]
                m = overlap_metrics(gg["told"], gg["q"], gg["d"], sib, h["mu"][sig][l])
                rec = {"birth_mu": m}
                if sig in ("C1", "C0"):
                    rec["pool_mu"] = overlap_metrics(gg["told"], gg["q"], gg["d"], sib, pool_mu[SRC[sig]][l])
                    rec["centred_cos"] = centred_cos(gg["told"], pairs, h["mu"][sig][l])
                    rec["centred_cos_pool"] = centred_cos(gg["told"], pairs, pool_mu[SRC[sig]][l])
                sd["layers"][l][sig] = rec
        per[s] = sd
        res["seeds"][str(s)] = sd
        fails = {i: p is None for i, p in h["told_pos"].items()}
        ent_fail = [i for i, p in h["told_pos"].items() if p is not None and p["entity"] is None]
        eng["seeds"][str(s)] = {
            "R": {"q_rows_requested": len(qr), "d_rows_requested": len(dr),
                  "told_rows_requested": len(w["told"]), "told_rows_resolved": sum(not v for v in fails.values()),
                  "value_row_failures": [i for i, v in fails.items() if v],
                  "sibling_q_rows_resolved": sd["layers"][layers[0]]["C1"]["birth_mu"]["n_rows"],
                  "entity_failures_told": ent_fail,
                  "entity_failures_q": [f"{r['item']}:{r['tag']}" for r in qr + dr if r["pos"]["entity"] is None],
                  "entity_words": {i: entity_word(w, i, df) for i in list(items) + list(w["untold"])},
                  "replay_texts": len(h["texts"]), "calib_texts": h["calib_n"]},
            "active_ok": all(sd["layers"][l][sig]["birth_mu"].get("active_ok") is not False
                             for l in layers for sig in SIGNALS),
            "sibling_pairs": [(x, y) for x in items for y in sib[x] if x < y],
            "excluded_sibling_pairs": [(p["a"], p["b"]) for p in w["pairs"] if p["kind"] == "sibling"
                                       and not (p["a"] in items and p["b"] in items)]}
        eng["mu_hash"][str(s)] = h["mu_hash"]
        eng.setdefault("mu_hash_by_layer", {})[str(s)] = h["mu_hash_by_layer"]
        eng["base_hash"][str(s)] = h["base_hash"]
        log(f"[wrb A s{s}] rows {eng['seeds'][str(s)]['R']['sibling_q_rows_resolved']} " + "; ".join(
            f"L{l} C1 margin {_r(sd['layers'][l]['C1']['birth_mu']['margin_med'])} WIN "
            f"{_r(sd['layers'][l]['C1']['birth_mu']['win'])}" for l in layers))
    eng["mu_equal_across_seeds"] = len(set(eng["mu_hash"].values())) <= 1
    # l_c*: argmax of median(OWN - CAP) over (row, sibling) pairs on s42, C1, condition R (ties -> the lower layer)
    lc = None
    if SELECT_SEED in per:
        sel = {l: per[SELECT_SEED]["layers"][l]["C1"]["birth_mu"] for l in layers}
        sc = {l: m["pair_margin_med"] for l, m in sel.items()}
        res["l_c_scores_max_cap"] = {l: m["margin_med"] for l, m in sel.items()}
        res["l_c_scores_mean_cap"] = {l: m["meancap_margin_med"] for l, m in sel.items()}
        ok = {l: v for l, v in sc.items() if v is not None}
        if ok:
            best = max(ok.values())
            lc = min(l for l, v in ok.items() if v == best)
        res["l_c_scores"] = sc
    res["l_c*"] = lc
    c1, nulls, nrows = {}, {}, {}
    for s, sd in per.items():
        nrows[str(s)] = sd["layers"][layers[0]]["C1"]["birth_mu"]["n_rows"]
        if lc is not None:
            m = sd["layers"][lc]["C1"]["birth_mu"]
            c1[str(s)] = m
            nulls[str(s)] = label_null(m, sd["siblings"], sd["items"], seed=PERM_SEED + s)
    c0j = c0cos = None
    if lc is not None and JUDGE_SEED in per:
        c0j = per[JUDGE_SEED]["layers"][lc]["C0"]["birth_mu"]
        c0cos = ((per[JUDGE_SEED]["layers"][lc]["C0"]["centred_cos"].get("sibling") or {}).get("median"))
    res["label_null"] = nulls
    eng["c0_reproduction"] = {"seed": JUDGE_SEED, "layer": lc, "sibling_told_cos_birth_mu": c0cos,
                              "sibling_told_cos_pool_mu": None if lc is None or JUDGE_SEED not in per else
                              (per[JUDGE_SEED]["layers"][lc]["C0"]["centred_cos_pool"].get("sibling") or {}).get("median")}
    res["verdict"] = stage_a_verdict(lc, c1, c0j, c0cos, nrows, nulls)
    res["engaged"] = eng
    return res


def _constants():
    return {"ITEMS": {str(k): list(v) for k, v in ITEMS.items()}, "LAYER_GRID": list(LAYER_GRID), "N_UNITS": N_UNITS,
            "FAN_IN": FAN_IN, "K_ACT": K_ACT, "CODE_SEEDS": list(CODE_SEEDS), "MIN_ROWS": MIN_ROWS,
            "A": [A1_OWN, A2_CAP, A3_WIN, A4_FALSE], "INSTR_COS": INSTR_COS, "N_PERM": N_PERM, "PERM_Q": PERM_Q,
            "PERM_SEED": PERM_SEED, "B": [B_OWN, B_WIN, B_SIB_WIN, B_SIB_MIN, B_N_WIN], "C2_Q_SEED": C2_Q_SEED,
            "mu_source": CALIB_SOURCE}


def _r(x, n=4):
    return None if x is None else round(x, n)


# ================================================================ Stage B
def recalled_class(w, ep, x, sib) -> str:
    if ep is None:
        return "none"
    if w["cat"][x].telling in ep.text:
        return "own"
    if any(w["cat"][y].telling in ep.text for y in sib.get(x, ())):
        return "sibling"
    return "other"


def wake_rows(b, w, items, sib, df, lc, qs):
    """Condition W: per question, recall and reinstate exactly as Brain._speak_turn does (known = True, no route),
    from a copy of b.state, then the question prefix (+ host frame) read with adapters ON; the hippocampus' episode
    scalars are put back after every row so each row recalls from the same home. -> (reads, rows, record)."""
    if getattr(b, "abstain", False) or b.owner_recall is not None or b.recollection_boundary is not None:
        raise ValueError("condition W reads the default speaking path only (no abstain, owner_recall or boundary)")
    plastic, pipe = b._plastic(), b.raw_cortex.pipe
    h = b.hippocampus
    state0 = [s.clone() for s in b.state]
    rec = {"state_is_base": all(torch.equal(a, c) for a, c in zip(b.state, b.base)), "state_hash": tensor_hash(b.state),
           "rows": [], "consolidated_on": b.cortex.consolidated_on,
           "cortex_changed": bool(getattr(b.cortex, "_changed", False)),
           "cortex_active": bool(getattr(b.cortex, "active", False)),
           "adapters_read": "ON (forced, as the doc's condition W says; the live _say gate is "
                            "on = consolidated_on and known and not boundary, and the live cortex speaks adapters ON "
                            "only when cortex_active)",
           "known_gate": "bypassed (known=True): every row recalls and reinstates; the live _speak_turn recalls only "
                         "when the familiarity/FOK gate says known"}
    reads, rows = {}, []
    for r in q_rows(pipe, w, items, df, b._asst):
        snap = [(e.uses, e.strength, e.last_used) for e in h.episodes]
        lf = getattr(h, "last_fetch", None)
        q = r["q"].strip()
        skip = tuple(i for i, e in enumerate(h.episodes) if e.permanent) if b.recall_skip_permanent else ()
        if h.USE_GATE is not None or h.FREEZE_USE or h.RANK_ON_RAW:   # _speak_turn's `gated` reset
            h.last_fetch = None
        ep, sim = h.recall(b.cortex, b.base, q, question=q.endswith("?"), exclude=skip)
        active = h.reinstate(b.cortex, state0, ep) if ep is not None else state0
        rd = read_texts(plastic, active, pipe, [r["text"]], [lc], qs, on=True)[r["text"]]
        for e, (u, st, lu) in zip(h.episodes, snap):
            e.uses, e.strength, e.last_used = u, st, lu
        h.last_fetch = lf
        key = f"W|{r['item']}|{r['tag']}"
        reads[key] = rd
        cls = recalled_class(w, ep, r["item"], sib)
        idx = next((i for i, e in enumerate(h.episodes) if e is ep), None)
        rows.append({**r, "text": key})
        rec["rows"].append({"item": r["item"], "tag": r["tag"], "episode": idx,
                            "episode_file": getattr(ep, "_file", None) if ep is not None else None,
                            "episode_text": ep.text[:120] if ep is not None else None, "class": cls,
                            "similarity": float(sim), "reinstated": ep is not None})
    return reads, rows, rec


def run_b(cortex, seeds, root, work, lc: int, a_mu_hash: dict | None = None, log=print, bkw=None) -> dict:
    res = {"stage": "B", "l_c*": lc, "seeds": {}, "constants": _constants()}
    eng = {"seeds": {}, "mu_hash": {}, "base_hash": {}, "mu_source": CALIB_SOURCE, "code_seeds": list(CODE_SEEDS)}
    wv, nv, nrows = {}, {}, {}
    for s in seeds:
        w = A.build_world(s)
        items = ITEMS[s]
        df = catalog_df(w)
        sib = sibling_map(w, items)
        cm, src = _open(cortex, s, root, work, "b", bkw)
        with cm as b:
            h = _home_reads(b, s, (lc,), w, df)
            pipe = h["pipe"]
            nr = q_rows(pipe, w, items, df, b._asst, frame=False)
            nreads = read_texts(h["plastic"], h["base"], pipe, [r["text"] for r in nr], (lc,), h["qs"], on=True)
            wreads, wr, wrec = wake_rows(b, w, items, sib, df, lc, h["qs"])
        out = {"home": src, "items": list(items), "siblings": sib}
        for cond, rs, rd in (("W", wr, wreads), ("N", nr, nreads)):
            g = gather({**h["reads"], **rd}, h["told_pos"], rs, [], (lc,))
            out[cond] = {sig: overlap_metrics(g[sig][lc]["told"], g[sig][lc]["q"], [], sib, h["mu"][sig][lc])
                         for sig in ("C1", "C0")}
        m = out["W"]["C1"]
        sib_idx = [i for i, row in enumerate(m["rows"])
                   if next(x["class"] for x in wrec["rows"] if x["item"] == row["item"] and x["tag"] == row["tag"])
                   == "sibling"]
        sw, ns = subset_win(m, sib_idx)
        wv[str(s)] = {"own_med": m["own_med"], "win": m["win"], "sib_win": sw, "n_sib": ns}
        nv[str(s)] = {"win": out["N"]["C1"]["win"]}
        nrows[str(s)] = m["n_rows"]
        out["W_summary"], out["N_summary"] = wv[str(s)], nv[str(s)]
        res["seeds"][str(s)] = out
        eng["seeds"][str(s)] = {"W": {"rows_requested": len(wr), "sibling_q_rows_resolved": m["n_rows"], **wrec,
                                      "classes": {c: sum(x["class"] == c for x in wrec["rows"])
                                                  for c in ("own", "sibling", "other", "none")}},
                                "N": {"rows_requested": len(nr), "sibling_q_rows_resolved": out["N"]["C1"]["n_rows"]},
                                "value_row_failures": [i for i, p in h["told_pos"].items() if p is None],
                                "active_ok": all(out[c][sig].get("active_ok") is not False for c in ("W", "N")
                                                 for sig in ("C1", "C0"))}
        eng["mu_hash"][str(s)] = h["mu_hash"]
        eng["base_hash"][str(s)] = h["base_hash"]
        log(f"[wrb B s{s}] W {wv[str(s)]} N {nv[str(s)]} recalled {eng['seeds'][str(s)]['W']['classes']}")
    if a_mu_hash is not None:   # the frozen mu at l_c* recomputed here must equal Stage A's
        eng["mu_hash_matches_A"] = all((a_mu_hash.get(k) or {}).get(str(lc)) == v for k, v in eng["mu_hash"].items())
    res["verdict"] = stage_b_verdict(wv, nv, nrows, seeds)
    res["engaged"] = eng
    return res


# ================================================================ outputs
def _fmt(x):
    return f"{x:.4g}" if isinstance(x, float) else str(x)


def render_md(res: dict) -> str:
    v = res.get("verdict", {})
    L = [f"# WRB-S0 keyread, Stage {res['stage']}, {res.get('date')}",
         f"\n_report-only; cortex {res.get('model')}; device {res.get('device')}; seeds {res.get('seeds_run')}; data root "
         f"{res.get('data_root')}; commit {res.get('code_commit')}_\n",
         f"**Verdict: {v.get('verdict')}**" + (f" ({v.get('why')})" if v.get("why") else "") + f"; l_c* = {res.get('l_c*')}",
         "\nRules: " + "; ".join(f"{k}: {t}" for k, t in v.get("rules", {}).items()),
         f"\nCentring mu source: {CALIB_SOURCE}. Code: k-WTA {K_ACT} of {N_UNITS} units, fan-in {FAN_IN}, mean over code "
         f"seeds {list(CODE_SEEDS)}; chance overlap {K_ACT / N_UNITS:.4g}.\n"]
    if res["stage"] == "A":
        L.append(f"l_c* scores (s{SELECT_SEED} C1 median over (row, sibling) pairs of OWN - CAP; the doc's rule read "
                 f"verbatim, CAP per sibling Y): {json.dumps(res.get('l_c_scores'))}\n")
        L.append(f"Report-only alternatives, not used for selection: median(OWN - max sibling CAP) "
                 f"{json.dumps(res.get('l_c_scores_max_cap'))}; median(OWN - mean sibling CAP) "
                 f"{json.dumps(res.get('l_c_scores_mean_cap'))}\n")
        L.append(f"Label null: {json.dumps(_strip(res.get('label_null')), default=str)}\n")
        L += ["| seed | layer | signal | mu | rows | OWN med | CAP med | WIN | FALSE | OWN-CAP (pairs) | OWN-max CAP | "
              "sib cos | upd cos | unrel cos |", "|---" * 14 + "|"]
        for s, sd in res["seeds"].items():
            for l, d in sd["layers"].items():
                for sig, rec in d.items():
                    for mk in ("birth_mu", "pool_mu"):
                        if mk not in rec:
                            continue
                        m = rec[mk]
                        cc = rec.get("centred_cos" if mk == "birth_mu" else "centred_cos_pool") or {}
                        cs = lambda k: _fmt((cc.get(k) or {}).get("median"))   # noqa: E731
                        L.append(f"| {s} | {l} | {sig} | {mk.split('_')[0]} | {m['n_rows']} | {_fmt(m['own_med'])} | "
                                 f"{_fmt(m['cap_med'])} | {_fmt(m['win'])} | {_fmt(m['false'])} | {_fmt(m['pair_margin_med'])} | "
                                 f"{_fmt(m['margin_med'])} | "
                                 f"{cs('sibling')} | {cs('update')} | {cs('unrelated')} |")
    else:
        L += ["| seed | cond | signal | rows | OWN med | CAP med | WIN | margin |", "|---" * 8 + "|"]
        for s, sd in res["seeds"].items():
            for cond in ("W", "N"):
                for sig, m in sd[cond].items():
                    L.append(f"| {s} | {cond} | {sig} | {m['n_rows']} | {_fmt(m['own_med'])} | {_fmt(m['cap_med'])} | "
                             f"{_fmt(m['win'])} | {_fmt(m['margin_med'])} |")
            L.append(f"\ns{s} W summary {json.dumps(sd['W_summary'])}; N {json.dumps(sd['N_summary'])}\n")
        L.append("Note: a home does not persist the conversation state; W starts from the opened b.state (see "
                 "engaged.seeds.*.W.state_is_base).\n")
        L.append("Live-path match of W: the familiarity/FOK gate is bypassed (known=True, every row recalls) and adapters "
                 "are read ON (the doc's condition W); the live brain speaks adapters ON only when the cortex is active. "
                 "Per seed: " + "; ".join(
                     f"s{s} consolidated_on {e['W'].get('consolidated_on')} cortex_changed {e['W'].get('cortex_changed')} "
                     f"cortex_active {e['W'].get('cortex_active')}"
                     for s, e in (res.get("engaged") or {}).get("seeds", {}).items()) + "\n")
    L.append(f"\n## Engaged\n\n```\n{json.dumps(_strip(res.get('engaged')), default=str)[:8000]}\n```")
    return "\n".join(L) + "\n"


def write_stage(res: dict, out_dir: str, name: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, name)
    with open(base + ".json", "w") as fh:
        json.dump(_strip(res), fh, indent=1, default=lambda o: o.tolist() if torch.is_tensor(o) else str(o))
    with open(base + ".md", "w") as fh:
        fh.write(render_md(res))
    return base


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="WRB-S0 keyread: Stage A (replay read) and Stage B (wake / no-frame read)")
    ap.add_argument("--stage", choices=("A", "B", "AB"), default="AB")
    ap.add_argument("--seeds", nargs="+", default=["42", "43"], help="e.g. --seeds 42 43 (or 42,43)")
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--data-root", default=None, help="brain_data root (default: the worktree's, else the main checkout's)")
    ap.add_argument("--work", default=WORK_DEFAULT, help="disk scratch for home copies (not /tmp, never a saved home)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cuda-precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--no-gate", action="store_true", help="run Stage B even if Stage A is not GO-A (the doc stops)")
    ap.add_argument("--brain-kw", default=None, help="JSON dict of extra Brain(...) args for every copy (tests / smoke)")
    a = ap.parse_args(argv)
    a.seeds = [int(x) for s in a.seeds for x in str(s).split(",") if x.strip()]
    a.brain_kw = json.loads(a.brain_kw) if a.brain_kw else None
    bad = [s for s in a.seeds if s not in ITEMS]
    if bad:
        ap.error(f"seeds {bad} have no fixed item list (doc: {sorted(ITEMS)})")
    return a


def _header(res, a, root, load_s):
    res = A._header(res, a, root, load_s)
    res["record"] = RECORD
    if res.get("code_commit"):
        res["engaged"]["harness_commit"] = res["code_commit"]
    return res


def main(argv=None, cortex=None, log=print):
    a = parse_args(argv)
    root = A.resolve_data_root(a.data_root)
    work = os.path.abspath(a.work)
    for s in a.seeds:
        A.check_disjoint(os.path.join(root, A.PRE_FMT.format(seed=s)), work)
    os.makedirs(work, exist_ok=True)
    work = tempfile.mkdtemp(prefix="wrb_", dir=work)   # a fresh run dir: cleanup never touches what --work held
    t0 = time.time()
    if cortex is None:
        from brain.cortex import Cortex, resolve_model
        cortex = Cortex(model_path=resolve_model(a.model), device=a.device, cuda_precision=a.cuda_precision)
    load_s = round(time.time() - t0, 1)
    out = {}
    try:
        if "A" in a.stage:
            res = _header(run_a(cortex, a.seeds, root, work, log, a.brain_kw), a, root, load_s)
            p = write_stage(res, a.out, "wrb_s0_a")
            out["A"] = res["verdict"]["verdict"]
            log(f"Stage A: {out['A']} (l_c* {res['l_c*']}) -> {p}.json")
        if "B" in a.stage:
            pa = os.path.join(a.out, "wrb_s0_a.json")
            if not os.path.exists(pa):
                raise FileNotFoundError(f"{pa}: Stage B reads l_c* back from the Stage A json")
            ra = json.load(open(pa))
            lc, va = ra.get("l_c*"), ra["verdict"]["verdict"]
            if va != "GO-A" and not a.no_gate:
                out["B"] = f"SKIPPED (Stage A {va}, stopped per doc)"
                log(f"Stage B skipped: Stage A {va} (--no-gate forces it)")
            elif lc is None:
                out["B"] = "SKIPPED (no l_c* in the Stage A json)"
            else:
                a_mu = ra.get("engaged", {}).get("mu_hash_by_layer")
                res = _header(run_b(cortex, a.seeds, root, work, int(lc), a_mu, log, a.brain_kw), a, root, load_s)
                res["stage_a_verdict"] = va
                p = write_stage(res, a.out, "wrb_s0_b")
                out["B"] = res["verdict"]["verdict"]
                log(f"Stage B: {out['B']} -> {p}.json")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    log(f"verdicts {out}")
    return out


if __name__ == "__main__":
    main()
