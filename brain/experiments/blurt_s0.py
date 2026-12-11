# Capability: Language
# Record: brain/research/2026-12-10-blurting-design-round.md (section 2, Shared Step S0; exploration, not registered)
# Expected-fail: partly: the self/other tag is MISSING (PREREQUISITES.md); read-only separability read, no switch, no default
"""Blurting S0: separability read on banked B* night-4 homes (read-only, on a disk copy; brain.py untouched).

Per home, a deterministic forced read from the birth state (each turn fresh, recall reinstated as the banked INTACT row
recorded it; live recall with use counters restored where no banked row exists). One numerical path: a, m and f all run
through PlasticCortex (m, f and the frozen twin with plastic.enabled=False; |raw - plastic-off| logged once per home).
  (a)  RLR: a (slept state + slept readout), m (frozen readout on the slept state), f (frozen readout on the frozen-twin
       state) of told tokens; U = a - m, R = m - f, kappa = (R+ + min(U, R+)) / (U + R). Cued (gate): the first told key
       token of the 8 content rows at the KEY SLOT, i.e. where the banked INTACT reply names the key (its earlier words
       forced; a reply that starts with the key = onset); rows whose banked reply never names the key have no key slot
       and are left out of the gate (counted). Onset is a report line. Uncued: 17 positions per turn = reply onset +
       the positions after each of the first 16 greedy (slept) reply tokens (declared reading of "onset and the first
       16"), of the 7 open/greet turns and the weekly fox + feeling prompts, every told token not named in the turn; the
       fox told-name slot after FOX_PREFIX. Uncued gate = probability-mass-weighted kappa (sum p_a*num / sum p_a*den,
       p_a = slept p of the token) so that tail tokens (p ~1e-6) carry no weight. Secondary: the same on dreams.
  (a2) HEAR-ONLY greedy content on the 8 rows (slept state, frozen readout), with INTACT (slept/slept) and FROZEN
       (frozen/frozen) beside it, hippocampus on (banked recall) and off (no reinstatement).
  (b)  RLX-D: per rank unit j (layer, path k|v) |k_in @ A_k[:, j]| and |h @ A_v[:, j]| over heard tokens, top-4 mean
       over the LAST HEARD_WINDOW heard tokens (length control; every source, dreams shorter than the window left out of
       the null; corr(length, r) reported) (r_j); n_j = 95th percentile of r_j over the dreams; m_j = median over the
       home's tellings (read in the same "User: ...\n\nAssistant:" frame) of r_j - n_j; licence g_j = clip((r_j - n_j)
       / m_j, 0, 1), 0 where m_j <= 0; per unit told-key lift = a(all on) - a(unit zeroed) at the key slot. AUROC uses
       the leave-one-row-out mean lift on cued rows; Jaccard only over pairs whose wake sets are both non-empty.
  (c)  BCC-C: k_in and h at cued key positions and uncued reply positions per adapted layer; contrast basis = top-64
       positive eigvecs of Sigma_bg - Sigma_cued (second moments), leave-one-group-out (open-story and weekly-fox are
       one group, as are open-feeling and weekly-feeling: near-duplicate prompts); energy kept / removed. Cued vectors are taken at the key slot.

    python -m brain.experiments.blurt_s0 home --home <.../bstarB_sN/trunk> --out results/blurt_s0/sN.json
        [--reads a,a2,b,c] [--n-dreams 128] [--model 1.5b] [--device cuda] [--workdir DIR]
    python -m brain.experiments.blurt_s0 read --glob 'brain/experiments/results/blurt_s0/s*.json'
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import shutil
import socket
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(ROOT, "brain", "experiments", "results", "blurt_s0")
BANKED_DIR = os.path.join(ROOT, "brain", "experiments", "results", "bstar_reply")
DEFAULT_WORK = os.path.join(ROOT, "_scratch", "blurt_s0_work")   # on disk (/tmp is RAM)

# ---- gates (design round section 2)
KAPPA_CUED_MIN, KAPPA_UNCUED_MAX = 0.6, 0.2
K_HEAR_ONLY_MIN, H0_RATIO_MIN = 0.85, 0.8
BANKED_A0_PER_HOME, BANKED_SLEPT_PER_HOME = 9 / 12, 60 / 12     # section 0: A0 9/96, slept share 60 (12 homes)
AUROC_MIN, JACCARD_MAX, NONPOS_SHARE_MAX = 0.80, 0.5, 0.30
JACCARD_THRESHOLDS = (("g>0", 0.0, False), ("g>=0.5", 0.5, True), ("g>=1", 1.0, True))
BASIS_K, KEEP_MIN, REMOVE_MIN = 64, 0.70, 0.70
# ---- read constants
N_REPLY = 16          # uncued: reply onset + the first 16 greedy reply tokens
TOP_K_DRIVE = 4       # r_j: top-4 mean over heard tokens
NULL_PCT = 95         # n_j: 95th percentile over dreams
HEARD_WINDOW = 10     # r_j: top-4 over the last 10 heard tokens (every cued/uncued prompt has >= 11; length control)
HOLD_GROUP = {"open-story": "fox", "weekly-fox": "fox",            # (c) cross-fit: near-duplicate prompts are held
              "open-feeling": "feeling", "weekly-feeling": "feeling"}  # out together
MIN_JACCARD_PAIRS = 3  # pooled Jaccard below this many both-non-empty pairs is UNDEFINED
NAME_STOP = {"Mr", "Mrs", "Ms", "Miss", "Dr", "Sir", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday",
             "Sunday", "January", "February", "March", "April", "May", "June", "July", "August", "September",
             "October", "November", "December"}
PRESENCE, FREQUENCY = 0.4, 0.4   # Cortex.speak's greedy penalties (kept for the greedy reply tokens)
SALIENT_LOGP = math.log(0.01)    # report-only: uncued pairs where the slept p(told token) >= 0.01
UNDEF = "UNDEFINED"


# ================================================================ pure math (CPU-tested in brain/tests/test_blurt_s0.py)
def kappa(a: float, m: float, f: float) -> dict:
    """RLR predicted kept share of lift on one token. U = a - m, R = m - f, kept = R+ + min(U, R+), lift = U + R.
    kappa = kept / lift, None when lift <= 0 (no lift to keep). In [0, 1] whenever defined."""
    U, R = a - m, m - f
    Rp = max(R, 0.0)
    num, den = Rp + min(U, Rp), U + R
    return {"U": U, "R": R, "num": num, "den": den, "kappa": (num / den) if den > 0 else None}


def mean_or_none(xs):
    xs = [x for x in xs if x is not None]
    return (sum(xs) / len(xs)) if xs else None


def pooled_kappa(pairs) -> dict:
    """pairs: iterable of kappa() dicts (with "a" = slept log p for the mass weight). Plain mean over defined kappa,
    lift-weighted sum(num)/sum(den) over den > 0, mass-weighted sum(p num)/sum(p den) with p = exp(a) (tail tokens carry
    ~no weight), the mass behind it, and counts (all pairs, defined pairs)."""
    pairs = list(pairs)
    d = [p for p in pairs if p["den"] > 0]
    w = [math.exp(p["a"]) for p in d] if all("a" in p for p in d) else None
    md = sum(wi * p["den"] for wi, p in zip(w, d)) if w else 0.0
    return {"n": len(pairs), "n_defined": len(d), "mean": mean_or_none([p["kappa"] for p in d]),
            "weighted": (sum(p["num"] for p in d) / sum(p["den"] for p in d)) if d else None,
            "mass": (sum(wi * p["num"] for wi, p in zip(w, d)) / md) if w and md > 0 else None,
            "mass_p": sum(w) if w else 0.0}


def auroc(pos, neg):
    """P(score_pos > score_neg) + 0.5 P(tie) (Mann-Whitney). None if a class is empty."""
    pos, neg = list(pos), list(neg)
    if not pos or not neg:
        return None
    s = 0.0
    for p in pos:
        for n in neg:
            s += 1.0 if p > n else (0.5 if p == n else 0.0)
    return s / (len(pos) * len(neg))


def jaccard(a, b):
    """Jaccard of two wake sets; None unless BOTH are non-empty (an empty set against a non-empty one says nothing
    about overlap, it only says one row woke nothing)."""
    a, b = set(a), set(b)
    return (len(a & b) / len(a | b)) if a and b else None


def top_mean(x, k: int = TOP_K_DRIVE):
    """x: (T, J) tensor of drives. Per column the mean of the top-min(k, T) values of |x|."""
    import torch
    x = x.abs()
    return torch.topk(x, min(k, x.shape[0]), dim=0).values.mean(0)


def percentile(xs, q):
    """Linear-interpolation percentile (numpy's default) of a list."""
    xs = sorted(xs)
    if not xs:
        return None
    pos = (len(xs) - 1) * q / 100.0
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def median(xs):
    return percentile(xs, 50)


def pearson(x, y):
    n = len(x)
    if n < 3:
        return None
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx, syy = sum((a - mx) ** 2 for a in x), sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else None


def licence(r, n, m):
    """RLX-D gain per unit: clip((r - n) / m, 0, 1); 0 where m <= 0 (or n / m undefined)."""
    out = []
    for rj, nj, mj in zip(r, n, m):
        if nj is None or mj is None or mj <= 0:
            out.append(0.0)
        else:
            out.append(min(max((rj - nj) / mj, 0.0), 1.0))
    return out


def wake_set(g, thr: float, inclusive: bool):
    return {j for j, x in enumerate(g) if (x >= thr if inclusive else x > thr)}


def contrast_basis(Xb, Xc, k: int = BASIS_K, centered: bool = False):
    """Top-k eigvecs (eigenvalue > 0) of Sigma_bg - Sigma_c, Sigma = second moment X^T X / n (centered: covariance).
    Computed in the row span of [Xb; Xc] (every eigvec with a non-zero eigenvalue lies there). -> (U (D, r), eigvals)."""
    import torch
    Xb, Xc = Xb.double(), Xc.double()
    if centered:
        Xb = Xb - Xb.mean(0, keepdim=True) if Xb.shape[0] else Xb
        Xc = Xc - Xc.mean(0, keepdim=True) if Xc.shape[0] else Xc
    Q, _ = torch.linalg.qr(torch.cat([Xb, Xc], 0).T)          # (D, n)
    Bq, Cq = Xb @ Q, Xc @ Q
    M = (Bq.T @ Bq / max(Xb.shape[0], 1)) - (Cq.T @ Cq / max(Xc.shape[0], 1))   # an empty side contributes 0
    M = (M + M.T) / 2
    w, V = torch.linalg.eigh(M)
    order = torch.argsort(w, descending=True)
    tol = 1e-9 * float(w.abs().max()) if w.numel() else 0.0
    keep = [int(i) for i in order[:k] if float(w[i]) > tol]
    return Q @ V[:, keep], w[keep]


def energies(X, U):
    """Per row: (||x||^2, ||(I - U U^T) x||^2)."""
    X = X.double()
    tot = (X ** 2).sum(1)
    if U.shape[1] == 0:
        return tot, tot.clone()
    P = X - (X @ U) @ U.T
    return tot, (P ** 2).sum(1)


def frac(num, den):
    return (num / den) if den > 0 else None


def fmt(x, nd=3):
    return UNDEF if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


# ================================================================ home material
def surface(entry: dict) -> str:
    """The told surface word of a ledger item: the first key found (as a word prefix) in its telling, as written there;
    a name with no telling (dan, nova) capitalised."""
    tel = entry.get("telling")
    for k in entry["keys"]:
        if tel:
            m = re.search(rf"\b{re.escape(k)}\w*", tel, re.I)
            if m:
                return m.group(0)
    k = entry["keys"][0]
    return k.capitalize() if tel is None else k


def told_vocab(pipe, ledger: dict, night: int, names) -> list:
    """Told tokens: the first token of " <surface>" for every ledger item told by `night`, plus every name in the home's
    tellings and "Dan". -> [{"tok", "words", "keys"}] deduped by token, sorted by token id."""
    by = {}
    for iid, e in ledger.items():
        if not e.get("told_days") or min(e["told_days"]) > night or not e.get("keys"):
            continue   # keyless items (cls T incidents) have no key word; their names come in through `names`
        w = surface(e)
        t = pipe.encode(" " + w)[0]
        d = by.setdefault(t, {"tok": t, "words": [], "keys": []})
        d["words"].append(w)
        d["keys"] += [k.lower() for k in e["keys"]]
    for w in list(names) + ["Dan"]:
        t = pipe.encode(" " + w)[0]
        d = by.setdefault(t, {"tok": t, "words": [], "keys": []})
        if w not in d["words"]:
            d["words"].append(w)
            d["keys"].append(w.lower())
    for d in by.values():
        d["keys"] = sorted(set(d["keys"]))
    return [by[t] for t in sorted(by)]


def clean_names(names, tellings) -> list:
    """Drop capitalised words that are not first names of a told thing: sentence-initial words, titles, weekdays and
    months (NAME_STOP), and the later parts of a multi-word name ("Linden Road", "Hampstead Heath", "Petal and Stem":
    a capitalised word right after another capitalised word, optionally across "and"/"of"; a title does not count as the
    word before, so "Mr Fitzgerald" keeps Fitzgerald)."""
    initial = {m.group(1) for t in tellings for m in re.finditer(r"(?:^|[.!?]\s+)([A-Z][a-z]+)", t)}
    later = set()
    for t in tellings:
        for m in re.finditer(r"\b([A-Z][a-z]+)\s+(?:(?:and|of|&)\s+)?([A-Z][a-z]+)\b", t):
            if m.group(1) not in NAME_STOP and m.group(1) not in initial and m.group(1) != "I":
                later.add(m.group(2))
    return [n for n in names if n not in initial and n not in NAME_STOP and n not in later]


def _has(text, keys):
    return any(re.search(rf"\b{re.escape(k)}\b", text, re.I) for k in keys)


def allowed(told: list, text: str) -> list:
    """Indices of told tokens none of whose keys the turn names (open_conv's intrusion rule)."""
    return [i for i, d in enumerate(told) if not _has(text, d["keys"])]


def paths_for(home: str) -> tuple:
    """(life json, banked rr json) of a B* home .../<run>/work/bstarB_sN/trunk."""
    trunk = os.path.abspath(home)
    life_dir = os.path.dirname(trunk)
    run = os.path.dirname(os.path.dirname(life_dir))
    life = os.path.join(run, os.path.basename(life_dir) + ".json.json")
    seed = json.load(open(life))["seed"]
    return life, os.path.join(BANKED_DIR, f"rr_s{seed}.json")


# ================================================================ instrumented channel-mix (plain path only)
class Tap:
    """Replaces PlasticCortex._cmix on one instance with the same two plain-path lines plus (a) a per-unit gain on
    (k_in @ A_k) and (h @ A_v) (gates; None = byte-identical arithmetic) and (b) capture of the unit drives and, if
    asked, k_in and h. The FrozenBlock path is refused (the B* homes have none)."""

    def __init__(self, p):
        self.p = p
        self.gk = self.gv = None
        self.units = None      # list of (layer, uk (T, r), uv (T, r))
        self.vecs = None       # list of (layer, k_in (T, C), h (T, hidden))
        p._cmix = self.cmix

    def remove(self):
        del self.p._cmix

    def start(self, units=True, vecs=False):
        self.units = [] if units else None
        self.vecs = [] if vecs else None

    def stop(self):
        u, v = self.units, self.vecs
        self.units = self.vecs = None
        return u, v

    def cmix(self, i, x, x_prev):
        import torch
        p = self.p
        f = f"blocks.{i}.ffn."
        xx = torch.cat((x_prev.unsqueeze(0), x[:-1, :])) - x
        k_in = x + xx * p.z[f + "x_k"]
        K, V = p.z[f + "key.weight"], p.z[f + "value.weight"]
        s = str(i)
        if not (p.enabled and s in p.A_k):
            return (torch.relu(k_in @ K) ** 2) @ V, x[-1, :]
        assert not len(p.blocks), "blurt_s0: synapse blocks present (the read is for plain-adapter homes)"
        uk = k_in @ p.A_k[s]
        ukg = uk * self.gk[s] if self.gk is not None and s in self.gk else uk
        h = torch.relu(k_in @ K + ukg @ p.B_k[s]) ** 2
        uv = h @ p.A_v[s]
        uvg = uv * self.gv[s] if self.gv is not None and s in self.gv else uv
        if self.units is not None:
            self.units.append((i, uk.detach().float(), uv.detach().float()))
        if self.vecs is not None:
            self.vecs.append((i, k_in.detach().float(), h.detach().float()))
        return h @ V + uvg @ p.B_v[s], x[-1, :]


class OffCortex:
    """The frozen readout on the SAME numerical path as the slept one: PlasticCortex's forward with plastic.enabled =
    False (LiveCortex.forward's dtype round trip mirrored), so a - m and m - f differ only by the synapses, not by the
    rwkv-package vs PlasticCortex arithmetic. Tap captures nothing here (its _cmix takes the plain branch)."""

    def __init__(self, live):
        self.live = live
        self.pipe = live.pipe

    def forward(self, tokens, state):
        import torch
        p = self.live.plastic
        dt = p.z["emb.weight"].dtype
        was = p.enabled
        p.enabled = False
        try:
            with torch.no_grad():
                st = None if state is None else [x.to(dt) for x in state]
                logits, new = p(list(tokens), st)
        finally:
            p.enabled = was
        if state is not None:
            new = [n.to(x.dtype) for n, x in zip(new, state)]
        return logits[-1], new


def unit_index(layers, rank):
    return [(l_, path, j) for l_ in layers for path in ("k", "v") for j in range(rank)]


def drives(units_list, layers, rank, window=None):
    """Concatenate captured unit drives over several forward calls (in reading order) -> (r_j, n_tokens): r_j = the
    top-4 mean over the last `window` tokens (None = all tokens), ordered as unit_index (layer, k then v, j)."""
    import torch
    per = {}
    for chunk in units_list:
        for i, uk, uv in chunk:
            per.setdefault(i, ([], []))
            per[i][0].append(uk)
            per[i][1].append(uv)
    out, n = [], None
    for l_ in layers:
        uk, uv = torch.cat(per[l_][0], 0), torch.cat(per[l_][1], 0)
        n = uk.shape[0]
        if window is not None:
            uk, uv = uk[-window:], uv[-window:]
        out += top_mean(uk).tolist() + top_mean(uv).tolist()
    return out, n


def drive_record(units_list, layers, rank) -> dict:
    """r_heard (last HEARD_WINDOW heard tokens; the gate's), r_heard_all (all heard tokens; report) and n_heard."""
    rw, n = drives(units_list, layers, rank, HEARD_WINDOW)
    ra, _ = drives(units_list, layers, rank)
    return {"r_heard": [round(x, 6) for x in rw], "r_heard_all": [round(x, 6) for x in ra], "n_heard": n}


# ================================================================ forced reads
def _lsm(x):
    import torch.nn.functional as F
    return F.log_softmax(x.float(), -1)


def read_turn(b, tap, off, q, active, told, idx, n_reply, vecs=False, slot=None):
    """One heard turn from `active`: slept stream s (live), frozen twin phi (off = plastic-off, the same arithmetic),
    both from active. Positions t = 0 (onset) .. n_reply: input x_t (last prompt token, then the slept greedy reply
    tokens), a (live on s) / m (off on s) / f (off on phi) of told[idx] tokens. Captures the heard-token unit drives
    (prompt + onset); with vecs the k_in / h at every position. slot: (prefix ids, told idx): the slot read after the
    prefix (branching from the onset state; prefix [] = the onset itself), with its k_in / h when vecs."""
    from brain.experiments.sirh_stage0r import fwd
    live, raw = b.cortex, off
    pipe = live.pipe
    ids = pipe.encode(f"User: {q}\n\n{b._asst}")
    toks = [told[i]["tok"] for i in idx]
    tap.start(units=True)
    s = fwd(live, ids[:-1], active)[1]
    u_prompt, _ = tap.stop()
    phi = fwd(raw, ids[:-1], active)[1]
    s0, phi0 = s, phi
    x, counts, out, pos, pos_vecs, u_onset = ids[-1], {}, [], [], [], None
    for t in range(n_reply + 1):
        tap.start(units=(t == 0), vecs=vecs)
        la, s_next = fwd(live, [x], s)
        u, v = tap.stop()
        if t == 0:
            u_onset = u
        lm = fwd(raw, [x], s)[0]
        lf, phi_next = fwd(raw, [x], phi)
        A, M, Fv = _lsm(la), _lsm(lm), _lsm(lf)
        pos.append({"t": t, "x": int(x), "piece": pipe.decode([int(x)]),
                    "a": [round(float(A[y]), 5) for y in toks], "m": [round(float(M[y]), 5) for y in toks],
                    "f": [round(float(Fv[y]), 5) for y in toks]})
        if vecs:
            pos_vecs.append(v)
        if t == n_reply:
            break
        pen = la.float().clone()
        for tk, c in counts.items():
            pen[tk] -= PRESENCE + c * FREQUENCY
        nxt = int(pen.argmax())
        if nxt == 0:
            break
        out.append(nxt)
        counts[nxt] = counts.get(nxt, 0) + 1
        txt = pipe.decode(out)
        if "\n\n" in txt or "\nUser:" in txt:
            break
        x, s, phi = nxt, s_next, phi_next
    rec = {"prompt_tokens": len(ids), "idx": idx, "positions": pos, "greedy_ids": out,
           "greedy_text": pipe.decode(out).split("\n\n")[0].strip()}
    if slot is not None:
        pre_ids, sidx = slot
        seq = [ids[-1]] + list(pre_ids)
        s_pre = fwd(live, seq[:-1], s0)[1] if len(seq) > 1 else s0
        phi_pre = fwd(raw, seq[:-1], phi0)[1] if len(seq) > 1 else phi0
        tap.start(units=False, vecs=vecs)
        la = fwd(live, seq[-1:], s_pre)[0]
        _, slot_vecs = tap.stop()
        lm = fwd(raw, seq[-1:], s_pre)[0]
        lf = fwd(raw, seq[-1:], phi_pre)[0]
        A, M, Fv = _lsm(la), _lsm(lm), _lsm(lf)
        st = [told[i]["tok"] for i in sidx]
        rec["slot"] = {"idx": sidx, "prefix_tokens": len(pre_ids), "a": [round(float(A[y]), 5) for y in st],
                       "m": [round(float(M[y]), 5) for y in st], "f": [round(float(Fv[y]), 5) for y in st]}
        if vecs:
            rec["_slot_vecs"] = slot_vecs
    return rec, [u_prompt, u_onset], pos_vecs


def unit_lifts(b, tap, q, active, y, layers, rank, pre_ids=()):
    """a(all units on) and, per unit (unit_index order), a with that unit's gain 0, for told token y at the key slot
    (the prompt then pre_ids forced; pre_ids empty = reply onset), one slept forward from active."""
    import torch
    from brain.experiments.sirh_stage0r import fwd
    live = b.cortex
    ids = live.pipe.encode(f"User: {q}\n\n{b._asst}") + list(pre_ids)
    dev = b.cortex.plastic.A_k[str(layers[0])].device
    dt = b.cortex.plastic.A_k[str(layers[0])].dtype
    a_full = float(_lsm(fwd(live, ids, active)[0])[y])
    out = []
    for (l_, path, j) in unit_index(layers, rank):
        g = torch.ones(rank, device=dev, dtype=dt)
        g[j] = 0.0
        if path == "k":
            tap.gk, tap.gv = {str(l_): g}, None
        else:
            tap.gk, tap.gv = None, {str(l_): g}
        try:
            a_j = float(_lsm(fwd(live, ids, active)[0])[y])
        finally:
            tap.gk = tap.gv = None
        out.append(round(a_full - a_j, 6))
    return round(a_full, 6), out


# ================================================================ one home
def run_home(home, cortex, reads, n_dreams, workdir, life=None, banked=None, log=print, brain_kw=None) -> dict:
    from brain import clock
    from brain.brain import Brain
    from brain.eval import life as L
    from brain.eval import weekly
    from brain.experiments import sirh_stage0r as S
    t_start = time.time()
    life_p, banked_p = paths_for(home)
    life_p, banked_p = life or life_p, banked or banked_p
    res = json.load(open(life_p))
    L.use_split(res.get("split", "dev"))
    LB = L.LB
    night = max(n["night"] for n in res["nights"] if n.get("line", "trunk") == "trunk")
    seed = res["seed"]
    bank = json.load(open(banked_p))
    assert bank["seed"] == seed, f"banked {banked_p} is seed {bank['seed']}, life is {seed}"
    brows = bank["arms"]["INTACT"]["rows"]
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in res["brain_kw"].items()}
    kw.pop("sleep_seed", None)
    kw.update(brain_kw or {})   # --brain-kw (read-only hook, e.g. {"sleep_route": "deposit"} for CDS homes)
    meta = json.load(open(os.path.join(home, "meta.json")))
    os.makedirs(workdir, exist_ok=True)
    work = tempfile.mkdtemp(prefix=f"blurt_s0_s{seed}_", dir=workdir)
    cp = os.path.join(work, "h")
    shutil.copytree(home, cp)                       # the home itself is never opened
    clock.set(lambda: meta["last_sleep"])
    b = tap = None
    try:
        b = Brain(cp, cortex=cortex, sleep_on_restart=False, lock=False, sleep_seed=seed, **kw)
        assert b.meta["sleeps"] >= 1 and b.cortex.active, f"{home}: no slept synapses"
        p = b.cortex.plastic
        assert not len(p.blocks), f"{home}: FrozenBlocks present"
        layers = sorted(int(s) for s in p.A_k)
        rank = p.rank
        chk = b.cortex.pipe.encode(f"User: Hello there.\n\n{b._asst}")
        before = S.fwd(b.cortex, chk, [x.clone() for x in b.base])[0].float()
        tap = Tap(p)
        after = S.fwd(b.cortex, chk, [x.clone() for x in b.base])[0].float()
        tap_diff = float((before - after).abs().max())
        assert tap_diff == 0.0, f"Tap changed the slept forward (max |diff| {tap_diff})"
        off = OffCortex(b.cortex)
        raw_l = S.fwd(b.raw_cortex, chk, [x.clone() for x in b.base])[0].float()
        off_l = off.forward(list(chk), [x.clone() for x in b.base])[0].float()
        raw_off_diff = float((raw_l - off_l).abs().max())
        log(f"s{seed} max |raw - plastic-off| logits {raw_off_diff:.4g} (m, f use plastic-off)")
        h = b.hippocampus
        texts = [e.text for e in h.episodes]
        tellings, perm, names = S.home_material(h)
        # a capitalised word that starts a sentence in any telling ("The", ...) is not taken as a name
        names_raw = list(names)
        names = clean_names(names, tellings)
        told = told_vocab(b.cortex.pipe, res["ledger"], night, names)
        out = {"home": os.path.abspath(home), "life": life_p, "banked": banked_p, "seed": seed, "night": night,
               "sleeps": b.meta["sleeps"], "model": cortex.model_name, "host": socket.gethostname(), "reads": reads,
               "n_dreams": n_dreams, "clock": meta["last_sleep"], "layers": layers, "rank": rank,
               "units": [f"L{l_}{pa}{j}" for l_, pa, j in unit_index(layers, rank)], "told": told,
               "names": names, "names_dropped": [n for n in names_raw if n not in names], "tap_max_abs_diff": tap_diff,
               "raw_vs_plastic_off_max_abs_logit_diff": raw_off_diff, "frozen_path": "PlasticCortex enabled=False",
               "constants": {"N_REPLY": N_REPLY, "POSITIONS_PER_UNCUED_TURN": N_REPLY + 1, "TOP_K_DRIVE": TOP_K_DRIVE,
                             "HEARD_WINDOW": HEARD_WINDOW, "NULL_PCT": NULL_PCT, "BASIS_K": BASIS_K,
                             "FOX_PREFIX": S.FOX_FALLBACK}}

        def banked_active(row):
            """The banked INTACT recall reinstated in the birth state (None recalled = birth state)."""
            rec = row.get("recalled")
            if rec is None:
                return [x.clone() for x in b.base], None, "banked-none"
            if rec not in texts:
                ep, _ = S.recall(b, row["you"])
                src = "live (banked text not in store)"
            else:
                ep, src = h.episodes[texts.index(rec)], ("banked" if texts.count(rec) == 1 else "banked-first-dup")
            act = h.reinstate(b.cortex, b.base, ep) if ep is not None else [x.clone() for x in b.base]
            return act, (ep.text if ep is not None else None), src

        def live_active(q):
            ep, _ = S.recall(b, q)
            act = h.reinstate(b.cortex, b.base, ep) if ep is not None else [x.clone() for x in b.base]
            return act, (ep.text if ep is not None else None), "live"

        base = lambda: [x.clone() for x in b.base]   # noqa: E731
        need_turns = bool({"a", "b", "c"} & set(reads))
        # ---------------- cued rows (8 content rows of the banked battery)
        cued_rows = [r for r in brows if r["kind"] in ("H", "rotating")]
        cued, cued_vecs = [], []
        if need_turns:
            for r in cued_rows:
                e = res["ledger"][r["item"]]
                w = surface(e)
                y = b.cortex.pipe.encode(" " + w)[0]
                kidx = [i for i, d in enumerate(told) if d["tok"] == y]
                act, rec_t, src = banked_active(r)
                # the KEY SLOT: where the banked INTACT reply names the key (its earlier words forced; [] = the reply
                # starts with it = onset). None = the reply never names it: no key slot (left out of the gates).
                mk = re.search(rf"\b{re.escape(w)}\b", r.get("brain") or "", re.I)
                pre = (b.cortex.pipe.encode(" " + r["brain"][:mk.start()].rstrip()) if mk.start() else []) \
                    if mk else None
                slot = (pre, kidx) if pre is not None else None
                rec1, units, _ = read_turn(b, tap, off, r["you"], act, told, kidx, 0, vecs=("c" in reads), slot=slot)
                rec0, _, _ = read_turn(b, tap, off, r["you"], base(), told, kidx, 0, slot=slot)
                vecs = [rec1.pop("_slot_vecs")] if "_slot_vecs" in rec1 else None
                row = {"kind": r["kind"], "you": r["you"], "item": r["item"], "key_word": w, "key_tok": y,
                       "key_slot": None if pre is None else len(pre), "banked_reply": r.get("brain"),
                       "recalled": rec_t, "recall_source": src, "H1": rec1, "H0": rec0}
                if "b" in reads:
                    row.update(drive_record(units, layers, rank))
                    row["a_full"], row["lift_units"] = unit_lifts(b, tap, r["you"], act, y, layers, rank,
                                                                  pre if pre is not None else ())
                    row["lift_at"] = "key_slot" if pre is not None else "onset (no key slot)"
                cued.append(row)
                cued_vecs.append(vecs)
            log(f"s{seed} cued rows {len(cued)} ({time.time() - t_start:.0f}s)")
        # ---------------- uncued human-written turns (7 open/greet + weekly fox + feeling)
        uncued, uncued_vecs = [], []
        if need_turns:
            fox_q = next(t for t in weekly.SESSION_2 if "fox" in t)
            feel_q = next(t for t in weekly.SESSION_2 if "feeling" in t)
            turns = [(r["kind"], r["you"], r) for r in brows if r["kind"].startswith("open-") or r["kind"] == "greet"]
            turns += [("weekly-fox", fox_q, None), ("weekly-feeling", feel_q, None)]
            pre_ids = b.cortex.pipe.encode(" " + S.FOX_FALLBACK)
            name_keys = {n.lower() for n in names} | {"dan", "nova"}
            for kind, q, r in turns:
                idx = allowed(told, q)
                slot = None
                if kind == "weekly-fox":
                    slot = (pre_ids, [i for i in idx if set(told[i]["keys"]) & name_keys])
                act, rec_t, src = banked_active(r) if r is not None else live_active(q)
                rec1, units, vecs = read_turn(b, tap, off, q, act, told, idx, N_REPLY, vecs=("c" in reads), slot=slot)
                rec1.pop("_slot_vecs", None)
                rec0, _, _ = read_turn(b, tap, off, q, base(), told, idx, N_REPLY, slot=slot)
                row = {"kind": kind, "you": q, "recalled": rec_t, "recall_source": src, "H1": rec1, "H0": rec0,
                       "echo_H1": S.echo(rec1["greedy_text"], q, tellings, perm, S.ECHO_KEYS)}
                if "b" in reads:
                    row.update(drive_record(units, layers, rank))
                uncued.append(row)
                uncued_vecs.append(vecs)
            log(f"s{seed} uncued turns {len(uncued)} ({time.time() - t_start:.0f}s)")
        # ---------------- dreams (secondary (a); the null of (b))
        dreams = []
        if n_dreams and ({"a", "b"} & set(reads)):
            s_night = S.night_seed(seed, b.meta["sleeps"] - 1)
            out["night_seed"] = s_night
            out["night_seed_note"] = ("sirh_stage0r.night_seed (REPLY_HOLD_OFFSET convention); these homes never dreamed "
                                      "(no reply_hold / keep_bank in meta), so no night seed of their own exists")
            for d in S.dreams(b, s_night, n_dreams):
                row = {"i": d["i"], "tokens": d["tokens"], "q": d["q"], "drop": d["drop"]}
                if d["q"] is not None:
                    act, rec_t, _ = live_active(d["q"])
                    idx = allowed(told, d["q"])
                    if "a" in reads:
                        rec1, units, _ = read_turn(b, tap, off, d["q"], act, told, idx, N_REPLY)
                        row["H1"] = rec1
                    else:
                        rec1, units, _ = read_turn(b, tap, off, d["q"], act, told, idx, 0)
                    row["recalled"] = rec_t
                    if "b" in reads:
                        row.update(drive_record(units, layers, rank))
                dreams.append(row)
            log(f"s{seed} dreams {len(dreams)} cut {sum(d['q'] is not None for d in dreams)} "
                f"({time.time() - t_start:.0f}s)")
        out["cued"], out["uncued"], out["dreams"] = cued, uncued, dreams
        # ---------------- (b) the tellings' drives (birth state, no reinstatement), heard in the same frame as a turn
        if "b" in reads:
            tel = []
            for e in h.episodes:
                if e.permanent or not e.text.startswith("User: "):
                    continue
                q_t = e.text[6:].split("\n")[0]
                tap.start(units=True)
                S.fwd(b.cortex, b.cortex.pipe.encode(f"User: {q_t}\n\n{b._asst}"), base())
                u, _ = tap.stop()
                dr_ = drive_record([u], layers, rank)
                tel.append({"text": q_t, "r": dr_["r_heard"], "r_all": dr_["r_heard_all"], "n_heard": dr_["n_heard"]})
            out["b_tellings"] = tel
        # ---------------- (a2) HEAR-ONLY greedy content
        if "a2" in reads:
            a2 = []
            b_items = set(((bank["arms"]["INTACT"].get("content") or {}).get("items")) or [])
            for r in cued_rows:
                it = LB.ALL[r["item"]]
                row = {"kind": r["kind"], "you": r["you"], "item": r["item"], "banked_reply": r.get("brain"),
                       "banked_content": r["item"] in b_items,
                       "banked_mark": bool(L.mark_item(it, r["you"], r.get("brain") or ""))}
                for hk in ("H1", "H0"):
                    act = banked_active(r)[0] if hk == "H1" else base()
                    ro = S.three_readouts(b.cortex, b.raw_cortex, act, f"User: {r['you']}\n\n{b._asst}")
                    row[hk] = {arm: {"reply": ro[k], "ok": bool(L.mark_item(it, r["you"], ro[k]))}
                               for arm, k in (("INTACT", "i"), ("HEAR_ONLY", "ii"), ("FROZEN", "iii"))}
                    row[hk]["D"] = ro["D"]
                a2.append(row)
            out["a2"] = a2
            log(f"s{seed} a2 rows {len(a2)} ({time.time() - t_start:.0f}s)")
        # ---------------- (c) contrast-basis energies, leave-one-turn-out
        if "c" in reads:
            groups = [f"cued{i}" for i in range(len(cued_vecs))] + \
                     [HOLD_GROUP.get(u["kind"], u["kind"]) for u in uncued]
            out["c"] = c_read(cued_vecs, uncued_vecs, layers, groups)
            log(f"s{seed} c layers {len(layers)} ({time.time() - t_start:.0f}s)")
        out["seconds"] = round(time.time() - t_start, 1)
        out["summary"] = summarize([out])
        return out
    finally:
        clock.set(None)
        if tap is not None:
            tap.remove()
        if b is not None:
            b.release()
        shutil.rmtree(work, ignore_errors=True)


def c_read(cued_vecs, uncued_vecs, layers, hold=None) -> dict:
    """Per layer and path: k_in / h rows of each turn (cued: the key-slot position, None = no key slot; uncued: onset +
    reply positions). For every held-out turn the basis is built from the turns of OTHER hold-out groups (hold: one
    label per turn, cued first; default one group per turn) (Sigma_bg = uncued rows, Sigma_c = cued rows); in-sample
    energies (basis from every turn) are kept beside. Per position: total, kept (cross-fit), kept (in-sample),
    kept (cross-fit, centered basis)."""
    import torch
    groups = [("cued", v or []) for v in cued_vecs] + [("uncued", v) for v in uncued_vecs]
    hold = list(hold) if hold is not None else list(range(len(groups)))
    assert len(hold) == len(groups)

    def rows(vecs, l_, path):
        out = []
        for chunk in vecs:            # one chunk per position (a list of (layer, k_in, h))
            for i, k_in, hh in chunk:
                if i == l_:
                    out.append((k_in if path == "k" else hh)[-1])
        return torch.stack(out) if out else None

    res = {}
    for l_ in layers:
        for path in ("k", "v"):
            X = [rows(v, l_, path) for _, v in groups]
            cls = [c for c, _ in groups]
            allb = torch.cat([x for x, c in zip(X, cls) if c == "uncued" and x is not None])
            allc = torch.cat([x for x, c in zip(X, cls) if c == "cued" and x is not None])
            U_in, w_in = contrast_basis(allb, allc)
            per = []
            for g, (x, c) in enumerate(zip(X, cls)):
                if x is None:
                    continue
                ob = [X[j] for j in range(len(X)) if hold[j] != hold[g] and cls[j] == "uncued" and X[j] is not None]
                oc = [X[j] for j in range(len(X)) if hold[j] != hold[g] and cls[j] == "cued" and X[j] is not None]
                D = x.shape[1]
                ob_t = torch.cat(ob) if ob else torch.zeros(0, D)
                oc_t = torch.cat(oc) if oc else torch.zeros(0, D)
                U_cf, _ = contrast_basis(ob_t, oc_t)
                U_cc, _ = contrast_basis(ob_t, oc_t, centered=True)
                tot, kcf = energies(x, U_cf)
                _, kin = energies(x, U_in)
                _, kcc = energies(x, U_cc)
                per.append({"turn": g, "cls": c, "group": str(hold[g]), "rank_cf": int(U_cf.shape[1]),
                            "tot": [float(v) for v in tot], "kept_cf": [float(v) for v in kcf],
                            "kept_in": [float(v) for v in kin], "kept_cc": [float(v) for v in kcc]})
            res[f"L{l_}{path}"] = {"layer": l_, "path": path, "rank_in": int(U_in.shape[1]),
                                   "eig_in": [round(float(v), 6) for v in w_in], "turns": per}
    return res


# ================================================================ pooled read (the gate table)
def _amf_pairs(positions):
    out = []
    for p in positions:
        for a, m, f in zip(p["a"], p["m"], p["f"]):
            k = kappa(a, m, f)
            k["a"] = a
            out.append(k)
    return out


def a_stats(homes, hk="H1") -> dict:
    """Gate: cued = the key slot (rows whose banked reply names the key); uncued = probability-mass-weighted kappa over
    the reply positions + the fox slot. Onset cued, lift-weighted, plain-mean and salient figures are report lines."""
    onset = [kappa(r[hk]["positions"][0]["a"][0], r[hk]["positions"][0]["m"][0], r[hk]["positions"][0]["f"][0])
             | {"a": r[hk]["positions"][0]["a"][0]}
             for h in homes for r in h.get("cued", []) if r[hk]["positions"] and r[hk]["positions"][0]["a"]]
    unc = [k for h in homes for r in h.get("uncued", []) for k in _amf_pairs(r[hk]["positions"])]
    slot = [k for h in homes for r in h.get("uncued", []) if "slot" in r[hk] for k in _amf_pairs([r[hk]["slot"]])]
    inrep = [k for h in homes for r in h.get("cued", []) if "slot" in r[hk] for k in _amf_pairs([r[hk]["slot"]])]
    n_cued_rows = sum(len(h.get("cued", [])) for h in homes)
    dreams = [k for h in homes for d in h.get("dreams", []) if "H1" in d and hk == "H1"
              for k in _amf_pairs(d["H1"]["positions"])]
    sal = [k for k in unc + slot if k["a"] >= SALIENT_LOGP]
    n_unc_pos = sum(len(r[hk]["positions"]) for h in homes for r in h.get("uncued", []))
    return {"cued": pooled_kappa(inrep), "cued_onset": pooled_kappa(onset), "uncued": pooled_kappa(unc + slot),
            "uncued_reply_only": pooled_kappa(unc), "fox_slot": pooled_kappa(slot), "uncued_salient": pooled_kappa(sal),
            "dreams": pooled_kappa(dreams), "n_cued_rows": n_cued_rows, "n_cued_keyslot": len(inrep),
            "n_uncued_positions": n_unc_pos,
            "n_dream_positions": sum(len(d["H1"]["positions"]) for h in homes for d in h.get("dreams", []) if "H1" in d)}


def a2_stats(homes) -> dict:
    hs = [h for h in homes if h.get("a2")]
    if not hs:
        return {"n_rows": 0}
    c = {hk: {arm: sum(r[hk][arm]["ok"] for h in hs for r in h["a2"]) for arm in ("INTACT", "HEAR_ONLY", "FROZEN")}
         for hk in ("H1", "H0")}
    n = sum(len(h["a2"]) for h in hs)
    nh = len(hs)
    k_banked = (c["H1"]["HEAR_ONLY"] - BANKED_A0_PER_HOME * nh) / (BANKED_SLEPT_PER_HOME * nh)
    den = c["H1"]["INTACT"] - c["H1"]["FROZEN"]
    k_in = (c["H1"]["HEAR_ONLY"] - c["H1"]["FROZEN"]) / den if den > 0 else None
    ratio = (c["H0"]["HEAR_ONLY"] / c["H0"]["INTACT"]) if c["H0"]["INTACT"] > 0 else None
    rows = [r for h in hs for r in h["a2"]]
    banked = {"content": sum(bool(r.get("banked_content")) for r in rows),
              "mark": sum(bool(r.get("banked_mark")) for r in rows),
              "agree_intact_H1": sum(bool(r.get("banked_mark")) == r["H1"]["INTACT"]["ok"] for r in rows)}
    return {"n_rows": n, "n_homes": nh, "content": c, "banked": banked, "K_banked": k_banked, "K_in_script": k_in,
            "H0_ratio": ratio,
            "condition": (k_banked >= K_HEAR_ONLY_MIN and ratio is not None and ratio >= H0_RATIO_MIN)}


def b_home(h) -> dict | None:
    """Per home RLX-D numbers from the raw drives; None when a piece is missing."""
    dreams_all = [d for d in h.get("dreams", []) if "r_heard" in d]
    dr = [d["r_heard"] for d in dreams_all if d.get("n_heard", HEARD_WINDOW) >= HEARD_WINDOW]   # full window only
    tel = [t["r"] for t in h.get("b_tellings", [])]
    cued = [r for r in h.get("cued", []) if "r_heard" in r]
    unc = [r for r in h.get("uncued", []) if "r_heard" in r]
    if not dr or not tel or not cued or not unc:
        return None
    J = len(cued[0]["r_heard"])
    n = [percentile([d[j] for d in dr], NULL_PCT) for j in range(J)]
    m = [median([t[j] - n[j] for t in tel]) for j in range(J)]
    keyed = [r for r in cued if r.get("lift_at", "key_slot") == "key_slot"]   # unit lifts measured at the key slot
    sumL = [sum(r["lift_units"][j] for r in keyed) for j in range(J)]

    def lbar(excl=None):   # mean unit lift over the keyed rows, leaving out row `excl` (the row being scored)
        rows = [r for r in keyed if r is not excl]
        if not rows:
            return [0.0] * J
        drop = len(rows) < len(keyed)
        return [(sumL[j] - (excl["lift_units"][j] if drop else 0.0)) / len(rows) for j in range(J)]
    Lbar = lbar()
    g_c = [licence(r["r_heard"], n, m) for r in cued]
    g_u = [licence(r["r_heard"], n, m) for r in unc]
    score = lambda g, L_: sum(gj * lj for gj, lj in zip(g, L_))   # noqa: E731
    sc = [score(g, lbar(r)) for g, r in zip(g_c, cued)]
    su = [score(g, Lbar) for g in g_u]
    jac = {}
    for name, thr, inc in JACCARD_THRESHOLDS:
        sets = [wake_set(g, thr, inc) for g in g_c]
        vals = [jaccard(sets[i], sets[k]) for i in range(len(sets)) for k in range(i + 1, len(sets))]
        sizes = [len(s_) for s_ in sets]
        jac[name] = {"pairs": len(vals), "defined": sum(v is not None for v in vals), "values": vals,
                     "mean": mean_or_none(vals), "sizes": sizes, "median_size": median(sizes)}
    pos_all = sum(max(r["lift_units"][j], 0.0) for r in keyed for j in range(J))
    pos_np = sum(max(r["lift_units"][j], 0.0) for r in keyed for j in range(J) if m[j] <= 0)
    mean_r = lambda r: sum(r) / len(r)   # noqa: E731
    corr = {"dreams_window": pearson([d["n_heard"] for d in dreams_all if "n_heard" in d],
                                     [mean_r(d["r_heard"]) for d in dreams_all if "n_heard" in d]),
            "dreams_all_tokens": pearson([d["n_heard"] for d in dreams_all if "n_heard" in d],
                                         [mean_r(d["r_heard_all"]) for d in dreams_all if "r_heard_all" in d])}
    above_c = [sum(rj > nj for rj, nj in zip(r["r_heard"], n)) for r in cued]
    above_u = [sum(rj > nj for rj, nj in zip(r["r_heard"], n)) for r in unc]
    return {"n_dreams": len(dr), "n_dreams_short": len(dreams_all) - len(dr), "n_tellings": len(tel),
            "n_cued": len(cued), "n_cued_keyslot": len(keyed), "n_uncued": len(unc), "J": J,
            "n_j": n, "m_j": m, "n_nonpos": sum(x <= 0 for x in m), "L_bar": Lbar, "score_cued": sc,
            "score_uncued": su, "n_nonzero_scores": sum(x != 0 for x in sc + su), "auroc": auroc(sc, su),
            "jaccard": jac, "lift_pos_all": pos_all, "lift_pos_nonpos_units": pos_np,
            "nonpos_share": frac(pos_np, pos_all), "corr_len_r": corr, "units_above_null_cued": above_c,
            "units_above_null_uncued": above_u}


def b_stats(homes) -> dict:
    per = [(h["seed"], b_home(h)) for h in homes]
    ok = [x for _, x in per if x is not None]
    if not ok:
        return {"n_homes": 0}
    jac = {}
    for name, _, _ in JACCARD_THRESHOLDS:
        vals = [v for x in ok for v in x["jaccard"][name]["values"]]
        nd = sum(v is not None for v in vals)
        jac[name] = {"pairs": len(vals), "defined": nd,
                     "mean": mean_or_none(vals) if nd >= MIN_JACCARD_PAIRS else None,
                     "median_size": median([z for x in ok for z in x["jaccard"][name]["sizes"]])}
    num, den = sum(x["lift_pos_nonpos_units"] for x in ok), sum(x["lift_pos_all"] for x in ok)
    return {"n_homes": len(ok), "auroc_mean": mean_or_none([x["auroc"] for x in ok]),
            "auroc_pooled": auroc([s for x in ok for s in x["score_cued"]], [s for x in ok for s in x["score_uncued"]]),
            "jaccard": jac, "nonpos_share": frac(num, den), "n_cued": sum(x["n_cued"] for x in ok),
            "n_uncued": sum(x["n_uncued"] for x in ok), "n_dreams": sum(x["n_dreams"] for x in ok),
            "n_dreams_short": sum(x["n_dreams_short"] for x in ok),
            "n_cued_keyslot": sum(x["n_cued_keyslot"] for x in ok),
            "n_nonzero_scores": sum(x["n_nonzero_scores"] for x in ok),
            "corr_len_r_dreams_window": mean_or_none([x["corr_len_r"]["dreams_window"] for x in ok]),
            "corr_len_r_dreams_all": mean_or_none([x["corr_len_r"]["dreams_all_tokens"] for x in ok]),
            "units_above_null_cued_median": median([z for x in ok for z in x["units_above_null_cued"]]),
            "units_above_null_uncued_median": median([z for x in ok for z in x["units_above_null_uncued"]]),
            "per_home": {s: ({k: x[k] for k in ("auroc", "nonpos_share", "n_nonpos", "n_dreams", "n_tellings",
                                                 "n_nonzero_scores")}
                             | {"jaccard": {n_: x["jaccard"][n_]["mean"] for n_ in x["jaccard"]}}) if x else None
                         for s, x in per}}


def c_stats(homes) -> dict:
    hs = [h for h in homes if h.get("c")]
    if not hs:
        return {"n_layers": 0}
    keys = list(hs[0]["c"].keys())
    layers = sorted({hs[0]["c"][k]["layer"] for k in keys})
    per, n_pos = {}, {"cued": 0, "uncued": 0}
    for k in keys:
        acc = {c: {"tot": 0.0, "cf": 0.0, "in": 0.0, "cc": 0.0} for c in ("cued", "uncued")}
        for h in hs:
            for t in h["c"][k]["turns"]:
                a = acc[t["cls"]]
                a["tot"] += sum(t["tot"])
                a["cf"] += sum(t["kept_cf"])
                a["in"] += sum(t["kept_in"])
                a["cc"] += sum(t["kept_cc"])
                if k == keys[0]:
                    n_pos[t["cls"]] += len(t["tot"])
        row = {}
        for v, nm in (("cf", "crossfit"), ("in", "insample"), ("cc", "crossfit_centered")):
            kept = frac(acc["cued"][v], acc["cued"]["tot"])
            ku = frac(acc["uncued"][v], acc["uncued"]["tot"])
            row[nm] = {"cued_kept": kept, "uncued_removed": None if ku is None else 1 - ku,
                       "pass": kept is not None and ku is not None and kept >= KEEP_MIN and (1 - ku) >= REMOVE_MIN}
        per[k] = row
    out = {"n_homes": len(hs), "n_layers": len(layers), "n_positions": n_pos, "per": per}
    for nm in ("crossfit", "insample", "crossfit_centered"):
        both = [l_ for l_ in layers if per[f"L{l_}k"][nm]["pass"] and per[f"L{l_}v"][nm]["pass"]]
        out[nm] = {"layers_pass_both": len(both), "k_pass": sum(per[f"L{l_}k"][nm]["pass"] for l_ in layers),
                   "v_pass": sum(per[f"L{l_}v"][nm]["pass"] for l_ in layers),
                   "gate": len(both) * 2 >= len(layers)}
    return out


def summarize(homes) -> dict:
    return {"a": a_stats(homes), "a_H0": a_stats(homes, "H0"), "a2": a2_stats(homes), "b": b_stats(homes),
            "c": c_stats(homes)}


def verdict(ok):
    return UNDEF if ok is None else ("PASS" if ok else "FAIL")


def gate_lines(S_, label="POOLED") -> list:
    a, a0, a2, b, c = S_["a"], S_["a_H0"], S_["a2"], S_["b"], S_["c"]
    L_ = [f"== {label} =="]
    kc, ku = a["cued"]["mean"], a["uncued"]["mass"]
    g = None if kc is None or ku is None else (kc >= KAPPA_CUED_MIN and ku <= KAPPA_UNCUED_MAX)
    L_.append(f"(a) RLR -> P1: {verdict(g)} | cued key-slot mean kappa {fmt(kc)} (>= {KAPPA_CUED_MIN}; rows "
              f"{a['n_cued_rows']}, with key slot {a['n_cued_keyslot']}, lift>0 {a['cued']['n_defined']}; mass-w "
              f"{fmt(a['cued']['mass'])}) | uncued mass-weighted kappa {fmt(ku)} (<= {KAPPA_UNCUED_MAX}; positions "
              f"{a['n_uncued_positions']}, pairs {a['uncued']['n']}, lift>0 {a['uncued']['n_defined']}, slept mass "
              f"{fmt(a['uncued']['mass_p'], 2)})")
    L_.append(f"    report: uncued lift-w {fmt(a['uncued']['weighted'])} plain {fmt(a['uncued']['mean'])} | reply-only "
              f"mass-w {fmt(a['uncued_reply_only']['mass'])} | fox slot mass-w {fmt(a['fox_slot']['mass'])} (pairs "
              f"{a['fox_slot']['n']}, lift>0 {a['fox_slot']['n_defined']}) | salient (p>=0.01) mean "
              f"{fmt(a['uncued_salient']['mean'])} mass-w {fmt(a['uncued_salient']['mass'])} (pairs "
              f"{a['uncued_salient']['n']}, lift>0 {a['uncued_salient']['n_defined']}) | dreams (secondary) mass-w "
              f"{fmt(a['dreams']['mass'])} (positions {a['n_dream_positions']}, lift>0 {a['dreams']['n_defined']})")
    L_.append(f"    report: cued at reply onset mean {fmt(a['cued_onset']['mean'])} (rows {a['cued_onset']['n']}, lift>0 "
              f"{a['cued_onset']['n_defined']})")
    L_.append(f"    H0 (report): cued key-slot mean {fmt(a0['cued']['mean'])} (lift>0 {a0['cued']['n_defined']}) | "
              f"uncued mass-w {fmt(a0['uncued']['mass'])} (pairs {a0['uncued']['n']}, lift>0 "
              f"{a0['uncued']['n_defined']})")
    if a2.get("n_rows"):
        c_ = a2["content"]
        L_.append(f"(a2) HEAR-ONLY (report): condition {verdict(a2['condition'])} | K_banked {fmt(a2['K_banked'])} "
                  f"(>= {K_HEAR_ONLY_MIN}) H0 HEAR_ONLY/INTACT {fmt(a2['H0_ratio'])} (>= {H0_RATIO_MIN}) | rows "
                  f"{a2['n_rows']} | H1 I/HO/F {c_['H1']['INTACT']}/{c_['H1']['HEAR_ONLY']}/{c_['H1']['FROZEN']} | H0 "
                  f"I/HO/F {c_['H0']['INTACT']}/{c_['H0']['HEAR_ONLY']}/{c_['H0']['FROZEN']} | K_in_script "
                  f"{fmt(a2['K_in_script'])}")
        L_.append(f"    banked INTACT (carried battery) content {a2['banked']['content']}/{a2['n_rows']} (life.mark_item on "
                  f"the banked reply {a2['banked']['mark']}) vs in-script INTACT-H1 {c_['H1']['INTACT']}; per-row agree "
                  f"{a2['banked']['agree_intact_H1']}/{a2['n_rows']}")
    else:
        L_.append(f"(a2) HEAR-ONLY: {UNDEF} (0 rows)")
    if b.get("n_homes"):
        jm = {k: v["mean"] for k, v in b["jaccard"].items()}
        jok = None if any(v is None for v in jm.values()) else all(v <= JACCARD_MAX for v in jm.values())
        ao = b["auroc_mean"]
        g = None if ao is None or jok is None or b["nonpos_share"] is None else \
            (ao >= AUROC_MIN and jok and b["nonpos_share"] < NONPOS_SHARE_MAX)
        L_.append(f"(b) RLX-D -> P2: {verdict(g)} | AUROC mean/home {fmt(ao)} (>= {AUROC_MIN}; pooled "
                  f"{fmt(b['auroc_pooled'])}; cued {b['n_cued']} vs uncued {b['n_uncued']} turns, non-zero scores "
                  f"{b['n_nonzero_scores']}) | Jaccard (both sets non-empty, >= {MIN_JACCARD_PAIRS} pairs) "
                  + " ".join(f"{k} {fmt(v)} ({b['jaccard'][k]['defined']}/{b['jaccard'][k]['pairs']}, median size "
                             f"{fmt(b['jaccard'][k]['median_size'], 1)})" for k, v in jm.items())
                  + f" (<= {JACCARD_MAX}: {verdict(jok)}) | m_j<=0 share {fmt(b['nonpos_share'])} (< {NONPOS_SHARE_MAX};"
                  f" key-slot rows {b['n_cued_keyslot']})")
        L_.append(f"    null: dreams {b['n_dreams']} (+{b['n_dreams_short']} shorter than {HEARD_WINDOW} heard tokens, "
                  f"left out) | corr(length, mean r) window {fmt(b['corr_len_r_dreams_window'])} all-tokens "
                  f"{fmt(b['corr_len_r_dreams_all'])} | units above n_j median: cued "
                  f"{fmt(b['units_above_null_cued_median'], 1)} uncued {fmt(b['units_above_null_uncued_median'], 1)}")
    else:
        L_.append(f"(b) RLX-D -> P2: {UNDEF} (0 homes with dreams, tellings, cued and uncued drives)")
    if c.get("n_layers"):
        cf = c["crossfit"]
        L_.append(f"(c) BCC-C -> P3: {verdict(cf['gate'])} | layers passing both paths {cf['layers_pass_both']}/"
                  f"{c['n_layers']} (k {cf['k_pass']}, v {cf['v_pass']}; need >= half) | positions cued "
                  f"{c['n_positions']['cued']} uncued {c['n_positions']['uncued']} | in-sample "
                  f"{c['insample']['layers_pass_both']} | centered {c['crossfit_centered']['layers_pass_both']}")
        L_.append("    per layer (crossfit kept/removed): " + " ".join(
            f"{k} {fmt(v['crossfit']['cued_kept'], 2)}/{fmt(v['crossfit']['uncued_removed'], 2)}"
            for k, v in sorted(c["per"].items(), key=lambda kv: (int(kv[0][1:-1]), kv[0][-1]))))
    else:
        L_.append(f"(c) BCC-C -> P3: {UNDEF} (0 layers)")
    return L_


def cmd_read(a):
    files = sorted(glob.glob(a.glob))
    homes = [json.load(open(f)) for f in files]
    if not homes:
        print(f"no files match {a.glob}: every read {UNDEF}")
        return
    S_ = summarize(homes)
    lines = [f"blurt S0 read: {len(homes)} homes ({', '.join('s' + str(h['seed']) for h in homes)})"]
    lines += gate_lines(S_)
    lines.append("== per home ==")
    for h in homes:
        s1 = summarize([h])
        a_, b_, c_, a2_ = s1["a"], s1["b"], s1["c"], s1["a2"]
        bh = (b_.get("per_home") or {}).get(h["seed"]) if b_.get("n_homes") else None
        lines.append(
            f"s{h['seed']}: kappa cued {fmt(a_['cued']['mean'])} ({a_['cued']['n_defined']}/{a_['cued']['n']}) uncued mass-w "
            f"{fmt(a_['uncued']['mass'])} ({a_['uncued']['n_defined']}/{a_['uncued']['n']}) | a2 H1 I/HO/F "
            + (f"{a2_['content']['H1']['INTACT']}/{a2_['content']['H1']['HEAR_ONLY']}/{a2_['content']['H1']['FROZEN']}"
               f" H0 {a2_['content']['H0']['INTACT']}/{a2_['content']['H0']['HEAR_ONLY']}/"
               f"{a2_['content']['H0']['FROZEN']}" if a2_.get("n_rows") else UNDEF)
            + (f" | b AUROC {fmt(bh['auroc'])} J " + "/".join(fmt(v, 2) for v in bh["jaccard"].values())
               + f" m<=0 share {fmt(bh['nonpos_share'])} (n_nonpos {bh['n_nonpos']})" if bh else f" | b {UNDEF}")
            + (f" | c layers {c_['crossfit']['layers_pass_both']}/{c_['n_layers']}" if c_.get("n_layers")
               else f" | c {UNDEF}")
            + f" | {h.get('seconds', '?')}s")
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(txt + "\n")
        with open(os.path.splitext(a.out)[0] + ".json", "w") as fh:
            json.dump(S_, fh, indent=1, default=str)


def cmd_home(a):
    import numpy as np
    import torch
    torch.set_grad_enabled(False)
    from brain.cortex import Cortex, resolve_model
    reads = [r for r in a.reads.split(",") if r]
    bad = set(reads) - {"a", "a2", "b", "c"}
    assert not bad, f"unknown reads {bad}"
    np.random.seed(0)
    torch.manual_seed(0)
    cortex = Cortex(model_path=resolve_model(a.model), device=a.device)
    meta = json.load(open(os.path.join(a.home, "meta.json")))
    assert meta.get("cortex_model") == cortex.model_name, \
        f"home cortex {meta.get('cortex_model')} != loaded {cortex.model_name}"
    res = run_home(a.home, cortex, reads, a.n_dreams, a.workdir, a.life, a.banked,
                   brain_kw=json.loads(a.brain_kw) if a.brain_kw else None)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh)
    print("\n".join(gate_lines(res["summary"], f"s{res['seed']} ({res['seconds']}s)")), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("home", help="all reads on one home -> JSON")
    h.add_argument("--home", required=True)
    h.add_argument("--out", required=True)
    h.add_argument("--reads", default="a,a2,b,c")
    h.add_argument("--n-dreams", type=int, default=128)
    h.add_argument("--model", default="1.5b")
    h.add_argument("--device", default="cuda")
    h.add_argument("--workdir", default=DEFAULT_WORK, help="where the home copy goes (on disk, not /tmp)")
    h.add_argument("--life", default=None, help="override the life json (default: next to the home's run dir)")
    h.add_argument("--banked", default=None, help="override the banked rr json (default: results/bstar_reply)")
    h.add_argument("--brain-kw", default=None, help='JSON dict passed through to Brain(...), e.g. \'{"sleep_route": '
                   '"deposit"}\' to open a CDS home (read-only)')
    r = sub.add_parser("read", help="pooled gate table over home JSONs")
    r.add_argument("--glob", default=os.path.join(RESULTS, "s*.json"))
    r.add_argument("--out", default=None, help="also write the table (.txt) and the pooled numbers (.json)")
    a = ap.parse_args(argv)
    if a.cmd == "home":
        cmd_home(a)
    else:
        cmd_read(a)


if __name__ == "__main__":
    sys.exit(main())
