# Capability: Episodic recall
# Record: brain/research/2026-12-15-sleep-allocation-design-round.md (section 6, Step 0a; bars fixed there);
#   prereg copy brain/research/2026-12-15-ckg-0a-prereg.md (committed before any 1.5B state is read)
# Expected-fail: likely (round prior 0.15-0.20; P2 keys fired on wrong-slot questions at both scales; the telling ->
#   question jump (SSR +3.1 vs +0.67 nats) is the named risk; missing prerequisites: paraphrase-robust cue, told-source
#   tag (PREREQUISITES.md))
"""CKG Step 0a: GATE-ONLY reads of per-fact cue keys at the FROZEN cortex's layer 12 ("P2-family keys with a
sleep-trained threshold, partial-cue positives and an in-forward gate"). No Brain is opened, nothing in brain/*.py is
edited, no reply is generated, no switch. Scratch: _scratch/alloc/ (on disk; /tmp is RAM).

Layer-12 state. x_t = the residual stream at the INPUT of block L_KEY (after blocks 0..11), per token, of the frozen
pretrained cortex (PlasticCortex(cortex, layers=[]): no adapter, no RNG draw; its own _tmix / _cmix numerics, fp32),
run single-turn from the birth base (the frozen read of brain.BIRTH from the zero state, on the same fp32 path). Groups in
layers >= 12 can never change it (the read sits below them). Saved per token as LN(x_t) (layer norm without affine) in
fp16, with the token id and the frozen surprisal nll_t = -log p(token t | tokens < t) (token 0 from the base's logits).

Gate (per group b = per stored episode j of the home, permanent identity episodes included: the hippocampus's own
episode record is the tag; a stored Q/A episode (the 3 identity ones) is fit on its ANSWER turn only, fit_text, so no
question text enters the fit): c_b(t) = cos(LN(x_t) - mu_b, k_b); m_b(t) = max(lam m_b(t-1), c_b(t)) reset at a read's
start; g_b = sigma((m_b - theta_b)/tau); OPEN iff max_t m_b >= theta_b (g >= 0.5), rows read from m itself (gate_max).
With a reset per read and theta_b > 0 that open is lam-free (max_t m_b = max_t c_b, training's quantity), so lam is fixed
(LAM, declared); it moves an open only where theta_b <= 0 (possible on the random arm) and in the carry report.
Key: z_enc(j) = surprisal-weighted mean of LN(x_t) over every token of the episode's own read (weights nll_t; no host
frame stripping beyond the Q/A answer cut); mu_b = mean z_enc over the episodes of b's birth night, frozen at birth; k_b init = z_enc - mu_b.
Sleep-trained: nights n = 1..N in order; groups are born on their episode's night; at night n EVERY living group trains
(Adam, STEPS per night) on a balanced logistic loss: positives (graft b) = its episode's own read + the partial-cue
prefix cut before the frozen-surprise peak span + token-drop fragments; negatives (d) = every other stored episode as of
night n (its read, prefix and fragments) + the keep set (brain.ORDINARY) + the banked dreams (crl_s0a, the frozen
cortex's own "User:" turns, first N_DREAMS). No question text, no foil, no probe enters the fit (fit reads only
*_mat.npz; probes live in *_probe.npz).
Partial cue: peak = the argmax-nll token among body tokens after the first ("User:" frame tokens and the first body word,
always a turn onset, excluded); the span extends left while nll >= PEAK_FRAC x peak; the prefix ends before it (causal:
the prefix's states are the read's own first tokens, no extra forward). Fragments: each body token (frame and the final
"\\n\\n" kept) dropped with probability p by random.Random(seed, episode, k) (>= 1 dropped, >= 1 kept), N_FRAG per p.

Arms (all on the same rows; hyperparameters are CKG's): ckg; shuffled (keys RE-TRAINED on a seeded within-night
derangement of episode labels: group b trained, initialised and negated as episode pi(b), read as b); random (k_b from
its own torch.Generator, fixed; theta_b trained identically); no_mu (mu = 0); tellings_only (positives = the episode
read alone, graft b off); uniform (uniform-weight pooling for z_enc and mu).

Subcommands
  states --home H     one model load per home; every text the design names (episodes, prefixes come free, fragments for
                      both grid p, keep, dreams; probes: battery P / U / N, P' reworded, Tp, Ta same-slot foils, weekly OFF
                      user turns (seeds 7-24, distinct, occurrence-weighted), the brain's banked INTACT replies (reply
                      tokens), cross-night frame-sharing tellings of the derangement partner); writes
                      _scratch/alloc/states/s<seed>_{mat,probe}.npz + .json. Checks: the home's files and the RNG
                      unchanged, no Brain. The only GPU-worthy step.
  fit                 CPU. (1) grid on s200-205 (tau x theta0 x fragment p), chosen by own-open on told subject to open
                      false <= 2/42 (ties: reworded own-open, then fewer never/neardup opens, then grid order); (2) every
                      arm's keys for all 12 homes from material only; hashes of the s206-211 probe files are recorded
                      unopened. Refuses once READ.json exists.
  read                CPU, ONCE: applies the fitted keys to s206-211 probes, every registered bar, head-to-head vs rho546 /
                      rho3 / R (SCREEN.json, bstar12 qcr), verdict. Refuses if READ.json exists (--show prints it).
  commands            the GPU queue lines.

GPU estimate (3090, 1.5B fp32 PlasticCortex loop): the full 0.1B CPU smoke on s200 is 427 forwards (5020 material +
1254 probe tokens) in 33 s; the per-token loop is launch-bound on the GPU, ~0.1-0.2 s per text at 24 layers, + ~1 min
load: ~2-3 GPU-min per home, ~30 GPU-min for s200-211 (cap 45). Host RAM as ermr_0b (memcap 14); VRAM ~9 GB (fp16
package weights + the fp32 copy). CPU: fit ~11 s per home and arm at C = 768 (0.1B) -> ~30 s at C = 2048: 120 fits
(8 grid x 6 fit homes + 6 arms x 12 homes) ~60 CPU-min (4 threads, nice); read ~2 min.

    python -m brain.experiments.ckg_0a states --home <.../bstarB_sN/trunk> [--model 1.5b] [--device cuda] [--smoke]
    python -m brain.experiments.ckg_0a fit
    python -m brain.experiments.ckg_0a read
    python -m brain.experiments.ckg_0a commands
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import random
import re
import socket
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCR = os.path.join(ROOT, "_scratch", "alloc")
STATES = os.path.join(SCR, "states")
FITDIR = os.path.join(SCR, "fit")
RESULTS = os.path.join(ROOT, "brain", "experiments", "results", "ckg_0a")
SCREEN = os.path.join(ROOT, "brain", "experiments", "results", "tqs_screen", "SCREEN.json")
QCR_DIR = os.path.join(ROOT, "brain", "experiments", "results", "bstar12")
BANK_DIR = os.path.join(ROOT, "brain", "experiments", "results", "bstar_reply")
CRL_DIR = os.path.join(ROOT, "brain", "experiments", "results", "crl_s0a")
TRANSCRIPTS = os.path.join(ROOT, "brain", "eval", "transcripts")
WEEKLY_FMT = "2026-12-08-1.5b-cuda-s{}-off.md"
PY = "/home/dant123/Projects/sim/.venv/bin/python"
SHARED = "/home/dant123/Projects/sim"

# ---- fixed (design section 6 + declared implementation choices, prereg)
L_KEY = 12
FIT_SEEDS = tuple(range(200, 206))
EVAL_SEEDS = tuple(range(206, 212))
WEEKLY_SEEDS = tuple(range(7, 25))
LAM = 0.8                  # gate decay: row opens are lam-free for theta > 0 (reset per read); carry report
PEAK_FRAC = 0.5
N_FRAG = 4
FRAG_PS = (0.15, 0.30)
N_DREAMS = 32
DREAM_TOK = 48
STEPS = 120                # Adam steps per night
LR_K, LR_T = 0.02, 0.01
GRID = [{"tau": tau, "theta0": th, "frag_p": p} for tau in (0.02, 0.05) for th in (0.2, 0.4) for p in FRAG_PS]
ARMS = ("ckg", "shuffled", "random", "no_mu", "tellings_only", "uniform")
FRAG_OFFSET = 1299709      # primes: own RNG streams
SHUF_OFFSET = 15485867
RAND_OFFSET = 32452843
PERSON = ("my", "i", "you", "your", "me")   # == cds_step0.PERSON (harness-only bin, never in Brain)
NEG_MIN = 12
MAT_ROLES = {"ep", "frag", "keep", "dream"}
ANSWER_SEP = "\n\nAssistant:"   # a stored Q/A episode: its question never enters the fit (fit_text)
# ---- registered bars (design section 6, verbatim in the prereg)
N_TOLD, N_OPEN, N_NN = 48, 42, 30
VERB_MIN = 44
PASS_OWN, OPEN_MAX = 38, 2
REWORD_PASS, REWORD_KILL = 0.6, 0.4
WRONG_MAX = 0.10
FRAME_PASS, FRAME_KILL = 0.10, 0.25
NN_MAX = 12
WEEKLY_MAX = 0.10
REPLY_MAX = 0.05
CTRL_GAP = 12
AUROC_SLACK = 0.02
PERSON_SLACK = 0.05
KILL_OWN, KILL_WRONG_GAP, KILL_SHUF_GAP = 30, 5, 6
# pre-declared companion (prereg; stricter only, PASS side): told own-open on the NON-identity rows (H tellings + rotating,
# items other than dan / nova) at the same 38/48 rate: >= ceil(38/48 x 36) = 29/36. Identity rows stay in the pooled 48.
IDENTITY_ITEMS = ("dan", "nova")
N_TOLD_NONID, PASS_OWN_NONID = 36, 29
REF_BARS = {"rho546": ("rho", 0.5464), "rho3": ("rho3", 0.285), "R": ("R", 2.788)}
TOL = 1e-9
VOID, UNDEF, IFAIL, KILL, PASS, BETWEEN = "VOID", "UNDEFINED", "INSTRUMENT-FAIL", "KILL", "PASS", "BETWEEN"


# ================================================================ small pure helpers
def partner_of(seed: int) -> int:
    """Fixed derangement inside each split: 200 -> 201 -> .. -> 205 -> 200; 206 -> 207 -> .. -> 211 -> 206."""
    for ss in (FIT_SEEDS, EVAL_SEEDS):
        if seed in ss:
            return ss[(ss.index(seed) + 1) % len(ss)]
    raise ValueError(f"seed {seed} not in a split")


def code_sha() -> str:
    return hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()


def file_sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def home_hash(home: str) -> str:
    """Every file under the home: relative path, size, mtime; plus the full bytes of every .json."""
    h = hashlib.sha256()
    for d, _, fs in sorted(os.walk(home)):
        for f in sorted(fs):
            p = os.path.join(d, f)
            st = os.stat(p)
            h.update(f"{os.path.relpath(p, home)} {st.st_size} {st.st_mtime_ns}".encode())
            if f.endswith(".json"):
                h.update(open(p, "rb").read())
    return h.hexdigest()


def auroc(pos, neg):
    if not pos or not neg:
        return None
    s = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return s / (len(pos) * len(neg))


def body_span(ids, frame_ids, tail_ids) -> tuple:
    """(body_start, body_end): after the leading frame tokens ("User:") and before the trailing "\\n\\n" tokens."""
    bs = len(frame_ids) if list(ids[:len(frame_ids)]) == list(frame_ids) else 0
    be = len(ids) - len(tail_ids) if len(ids) - len(tail_ids) > bs and list(ids[len(ids) - len(tail_ids):]) == \
        list(tail_ids) else len(ids)
    return bs, be


def prefix_cut(nll, bs: int, be: int, frac: float = PEAK_FRAC):
    """The partial cue's end: before the frozen-surprise peak span. Peak = argmax nll over [bs + 1, be) (the first body
    token, a turn onset, excluded); the span extends left while nll >= frac x peak. None if the body has < 2 tokens."""
    if be - bs < 2:
        return None
    lo = bs + 1
    pk = max(range(lo, be), key=lambda t: (float(nll[t]), -t))
    cut = pk
    while cut - 1 >= lo and float(nll[cut - 1]) >= frac * float(nll[pk]):
        cut -= 1
    return cut   # prefix = tokens [0, cut): holds >= 1 body token (cut >= bs + 1)


def fragment(ids, bs: int, be: int, p: float, rng: random.Random) -> list:
    """Token-drop fragment of the body [bs, be) (frame and tail kept); >= 1 body token dropped and >= 1 kept."""
    body = list(range(bs, be))
    drop = {t for t in body if rng.random() < p}
    if not drop and body:
        drop = {rng.choice(body)}
    if len(drop) >= len(body) and body:
        drop.discard(rng.choice(sorted(drop)))
    return [x for t, x in enumerate(ids) if t not in drop]


def frag_rng(seed: int, j: int, p: float, k: int) -> random.Random:
    return random.Random(seed * 1000003 + j * 1009 + int(round(p * 1000)) * 17 + k + FRAG_OFFSET)


def within_night_derangement(days, seed: int) -> list:
    """pi over episode indices: a seeded cycle inside each night (pi(b) != b when the night has >= 2 episodes)."""
    pi = list(range(len(days)))
    rng = random.Random(seed + SHUF_OFFSET)
    for d in sorted(set(days)):
        idx = [i for i, x in enumerate(days) if x == d]
        order = idx[:]
        rng.shuffle(order)
        for a, b in zip(order, order[1:] + order[:1]):
            pi[a] = b
    return pi


# ================================================================ gate math (torch, CPU-tested)
def ln(x):
    import torch.nn.functional as F
    return F.layer_norm(x.float(), (x.shape[-1],))


def pooled_key(X, w=None):
    """(Weighted) mean of the token states X (T, C); w None = uniform."""
    import torch
    if w is None:
        return X.float().mean(0)
    w = torch.as_tensor(w, dtype=torch.float32).clamp_min(0)
    if float(w.sum()) <= 0:
        return X.float().mean(0)
    return (w[:, None] * X.float()).sum(0) / w.sum()


def cos_tokens(X, mus, mu_id, K):
    """c (N, G): cos(X_t - mu_{mu_id[b]}, K_b), one block per distinct mu (autograd flows into K)."""
    import torch
    import torch.nn.functional as F
    G = K.shape[0]
    cols, order = [], []
    for u in sorted(set(int(x) for x in mu_id)):
        gs = [b for b in range(G) if int(mu_id[b]) == u]
        Xn = F.normalize(X - mus[u][None, :], dim=1)
        cols.append(Xn @ F.normalize(K[gs], dim=1).T)
        order += gs
    c = torch.cat(cols, 1)
    inv = torch.empty(G, dtype=torch.long)
    inv[torch.tensor(order)] = torch.arange(G)
    return c[:, inv]


def pad_index(segs, N: int):
    import torch
    L = max(len(s) for s in segs)
    idx = torch.full((len(segs), L), N, dtype=torch.long)
    for i, s in enumerate(segs):
        idx[i, :len(s)] = torch.as_tensor(s, dtype=torch.long)
    return idx


def seg_max(c, idx):
    """(S, G) max of c over each segment's tokens (padding -> -inf), and the argmax position inside the segment."""
    import torch
    cp = torch.cat([c, torch.full((1, c.shape[1]), -math.inf, dtype=c.dtype)])
    v, a = cp[idx].max(dim=1)
    return v, a


def gate_trace(c, lam: float, theta: float, tau: float):
    """Per-token causal gate for one group on one read: m(t) = max(lam m(t-1), c(t)), m(0) = c(0); g = sigma((m-theta)/tau)."""
    m, out = None, []
    for x in [float(v) for v in c]:
        m = x if m is None else max(lam * m, x)
        out.append(m)
    g = [1.0 / (1.0 + math.exp(-max(min((v - theta) / tau, 60.0), -60.0))) for v in out]
    return out, g


def train_gate(X, segs, pos, neg, seg_day, birth, mus, mu_id, k0, *, tau, theta0, train_key=True, steps=None,
               lr_k=LR_K, lr_t=LR_T, log=None):
    """Sleep-trained keys: nights in order; at night n every group born <= n trains on its positives and its negatives
    present by night n (seg_day <= n; 0 = always present). Balanced logistic loss on (segment max c - theta)/tau.
    -> (K (G, C), theta (G,), info)."""
    import torch
    steps = STEPS if steps is None else steps
    X = X.float()
    N = X.shape[0]
    idx = pad_index(segs, N)
    K = k0.clone().float().requires_grad_(bool(train_key))
    theta = torch.full((k0.shape[0],), float(theta0), requires_grad=True)
    opt = torch.optim.Adam(([{"params": [K], "lr": lr_k}] if train_key else []) + [{"params": [theta], "lr": lr_t}])
    seg_day = torch.as_tensor(seg_day, dtype=torch.long)
    birth = torch.as_tensor(birth, dtype=torch.long)
    pos, neg = pos.bool(), neg.bool()
    info = {"nights": [], "neg_min": None}
    nights = sorted(set(int(x) for x in birth.tolist()))
    with torch.enable_grad():   # (a caller may have turned grad off process-wide, as rmr_reads._load_cortex does)
        _train_nights(X, idx, mus, mu_id, K, theta, opt, pos, neg, seg_day, birth, nights, tau, steps, info, log)
    return K.detach(), theta.detach(), info


def _train_nights(X, idx, mus, mu_id, K, theta, opt, pos, neg, seg_day, birth, nights, tau, steps, info, log):
    import torch.nn.functional as F
    nm = pm = None
    nmin, pmin = [], []
    for n in nights:
        act = birth <= n
        pm = pos & act[None, :] & (seg_day <= n)[:, None]
        nm = neg & act[None, :] & (seg_day <= n)[:, None]
        if bool(act.any()):   # the minimum over the LIVING groups of this night (a group's birth night included)
            nmin.append(int(nm.sum(0)[act].min()))
            pmin.append(int(pm.sum(0)[act].min()))
        loss = None
        for _ in range(steps):
            opt.zero_grad()
            c = cos_tokens(X, mus, mu_id, K)
            v, _ = seg_max(c, idx)
            lg = (v - theta[None, :]) / tau
            lp = (F.softplus(-lg) * pm).sum(0) / pm.sum(0).clamp_min(1)
            lneg = (F.softplus(lg) * nm).sum(0) / nm.sum(0).clamp_min(1)
            loss = (lp + lneg)[act].mean()
            loss.backward()
            opt.step()
        info["nights"].append({"night": n, "groups": int(act.sum()), "loss": float(loss.detach()) if loss is not None else None})
        if log:
            log(f"  night {n}: {int(act.sum())} groups, loss {float(loss.detach()):.4f}")
    info["neg_min"] = min(nmin) if nmin else None   # over every night, not the last night's mask only
    info["pos_min"] = min(pmin) if pmin else None


# ================================================================ frozen forward to layer L_KEY
class Frozen:
    """The frozen pretrained cortex on PlasticCortex's own fp32 numerics (layers=[]: no adapter, no RNG draw), run from
    the birth base; returns LN(x) at the input of block l_key and the per-token surprisal."""

    def __init__(self, cortex, l_key: int = L_KEY):
        import torch
        from brain.brain import BIRTH
        from brain.plastic_cortex import PlasticCortex
        self.torch = torch
        self.p = PlasticCortex(cortex, layers=[])
        assert not len(self.p.A_k) and not len(self.p.blocks) and self.p.A_d is None
        if not 1 <= l_key <= self.p.L:
            raise ValueError(f"l_key {l_key} outside 1..{self.p.L}")
        self.l_key = l_key
        self.pipe = cortex.pipe
        with torch.no_grad():
            _, lg, st = self.run(self.pipe.encode(BIRTH), self.p.zero_state())
        self.base, self.base_logits = st, lg[-1]
        self.n_fwd = 0

    def run(self, ids, state):
        """PlasticCortex._forward's loop (its _tmix / _cmix, unchanged), also returning x at the input of block l_key."""
        import torch.nn.functional as F
        p, z = self.p, self.p.z
        state = [s.clone() for s in state]
        x = z["emb.weight"][list(ids)]
        v_first = self.torch.empty_like(x)
        xk = None
        for i in range(p.L):
            if i == self.l_key:
                xk = x.clone()
            b = f"blocks.{i}."
            xx = F.layer_norm(x, (p.C,), weight=z[b + "ln1.weight"], bias=z[b + "ln1.bias"])
            xx, state[i * 3], state[i * 3 + 1], v_first = p._tmix(i, xx, state[i * 3], v_first, state[i * 3 + 1])
            x = x + xx
            xx = F.layer_norm(x, (p.C,), weight=z[b + "ln2.weight"], bias=z[b + "ln2.bias"])
            xx, state[i * 3 + 2] = p._cmix(i, xx, state[i * 3 + 2])
            x = x + xx
        if xk is None:
            xk = x.clone()
        x = F.layer_norm(x, (p.C,), weight=z["ln_out.weight"], bias=z["ln_out.bias"])
        return xk, x @ z["head.weight"], state

    def read(self, ids):
        """-> (LN(x_key) fp16 CPU (T, C), nll fp32 CPU (T,)) from the birth base."""
        torch = self.torch
        with torch.no_grad():
            xk, lg, _ = self.run(ids, self.base)
            lgs = torch.cat([self.base_logits[None, :], lg[:-1]]).float()
            lp = torch.log_softmax(lgs, -1)
            nll = -lp.gather(1, torch.tensor(list(ids), device=lp.device)[:, None])[:, 0]
        self.n_fwd += 1
        return ln(xk).half().cpu(), nll.float().cpu()


# ================================================================ material (files only, no model)
def home_of(seed: int):
    from brain.experiments import crl_s0a as C
    hs = [h for h in glob.glob(C.HOME_GLOB) if C.seed_of(h) == seed]
    return hs[0] if len(hs) == 1 else None


def weekly_turns(tdir: str = TRANSCRIPTS, seeds=WEEKLY_SEEDS) -> list:
    """Distinct "- **you:**" turns of the 12-08 weekly OFF transcripts with their occurrence count and rmr_reads label."""
    from brain.experiments.rmr_reads import weekly_label
    cnt = {}
    for s in seeds:
        f = os.path.join(tdir, WEEKLY_FMT.format(s))
        assert os.path.exists(f), f"missing weekly OFF transcript {f}"
        for m in re.finditer(r"^- \*\*you:\*\* (.+)$", open(f).read(), re.M):
            t = m.group(1).strip()
            cnt[t] = cnt.get(t, 0) + 1
    out = []
    for t in sorted(cnt):
        lab, key = weekly_label(t)
        out.append({"text": t, "w": cnt[t], "label": lab, "key": key})
    return out


def _body(ep_text: str):
    return ep_text[6:].split("\n")[0].strip() if ep_text.startswith("User: ") else None


def fit_text(ep_text: str) -> tuple:
    """The text a group's key is fit on. A stored Q/A episode ("User: <question>\\n\\nAssistant: <answer>"; the 3 permanent
    identity episodes) holds question text, so its fit text is the answer turn alone ("Assistant: <answer>\\n\\n"): no
    question text enters the fit (design section 6). -> (text, answer_only)."""
    if ANSWER_SEP in ep_text:
        return f"Assistant:{ep_text.split(ANSWER_SEP, 1)[1].rstrip()}\n\n", True
    return f"{ep_text}\n\n", False


def frame_foils(home_eps: list, partner_eps: list) -> list:
    """Cross-night frame-sharing tellings: the partner's non-permanent tellings (not in this home's store) whose life-bank
    item shares (first word, slot) with one of this home's tellings. -> [{text, item, frame, own}]."""
    from brain.eval import life as LIFE
    by_t = {x.telling.strip(): x for x in LIFE.LB.ALL.values() if x.telling}

    def frame(t):
        it = by_t.get(t)
        return (t.split()[0].lower(), it.slot, it.id) if it is not None and t.split() else None

    own = {}
    bodies = set()
    for j, e in enumerate(home_eps):
        b = _body(e["text"])
        if b is None:
            continue
        bodies.add(b)
        if not e.get("permanent"):
            f = frame(b)
            if f is not None:
                own.setdefault(f[:2], []).append(j)
    out = []
    for e in partner_eps:
        b = _body(e["text"])
        if b is None or e.get("permanent") or b in bodies:
            continue
        f = frame(b)
        if f is not None and f[:2] in own:
            out.append({"text": b, "item": f[2], "frame": list(f[:2]), "own": own[f[:2]]})
    return out


def build_material(home: str, partner: str | None = None, weekly=None) -> dict:
    """Every text the design names for one home, deterministic, from files only. -> {seed, eps, mat, probe, ...}; each
    text entry has role, text (or ids built later), start, and its labels."""
    from brain.brain import ORDINARY
    from brain.eval import life as LIFE
    from brain.experiments import crl_s0a as C
    s = C.build_sets(home)
    seed = s["seed"]
    res = json.load(open(s["life"]))
    LIFE.use_split(res.get("split", "dev"))
    eps = C._episodes_json(home)
    days = s["ep_day"]
    mat = [{"role": "ep", "j": j, "day": days[j], "perm": bool(e.get("permanent")), "text": fit_text(e["text"])[0],
            "answer_only": fit_text(e["text"])[1]} for j, e in enumerate(eps)]
    mat += [{"role": "keep", "text": t} for t in ORDINARY]
    dreams = []
    f = os.path.join(CRL_DIR, f"s{seed}.json")
    if os.path.exists(f):
        dreams = [d["q"] for d in json.load(open(f)).get("dreams", []) if d.get("q")][:N_DREAMS]
    mat += [{"role": "dream", "text": f"User: {q}\n\n", "trunc": DREAM_TOK} for q in dreams]
    probe = []
    ptarget = {}
    for r in s["rows"]:
        if r["cls"] in ("P", "P'", "N", "Tp", "Ta") or (r["cls"] == "U" and r["kind"] != "weekly"):
            probe.append({"role": "probe", "cls": r["cls"], "kind": r["kind"], "text": f"User: {r['text']}\n\n",
                          "q": r["text"], "item": r.get("item"), "targets": list(r.get("targets") or [])})
            if r["cls"] == "P":
                ptarget[r["text"]] = list(r["targets"])
    # same-slot foils (Ta) carry the paired present fact's targets for the report
    last_tp = None
    for p in probe:
        if p["cls"] == "Tp":
            last_tp = p
        elif p["cls"] == "Ta":
            p["pair_targets"] = list(last_tp["targets"]) if last_tp else []
            p["targets"] = []
    bodies = {_body(e["text"]) for e in eps if not fit_text(e["text"])[1]}   # verbatim in the FIT material
    for w in (weekly_turns() if weekly is None else weekly):
        probe.append({"role": "probe", "cls": "weekly", "kind": w["label"], "text": f"User: {w['text']}\n\n",
                      "q": w["text"], "w": w["w"], "label": w["label"], "key": w.get("key"), "targets": [],
                      "in_store": w["text"].strip() in bodies})
    bank = os.path.join(BANK_DIR, f"rr_s{seed}.json")
    if os.path.exists(bank):
        for r in json.load(open(bank))["arms"]["INTACT"]["rows"]:
            if not (r.get("brain") or "").strip():
                continue
            probe.append({"role": "probe", "cls": "reply", "kind": r["kind"], "q": r["you"], "reply": r["brain"],
                          "text": f"User: {r['you']}\n\nAssistant:", "text2": f" {r['brain'].strip()}\n\n",
                          "item": r.get("item"), "targets": list(ptarget.get(r["you"], []))})
    if partner is not None:
        for ff in frame_foils(eps, C._episodes_json(partner)):
            probe.append({"role": "probe", "cls": "frame", "kind": "frame:" + "/".join(ff["frame"]),
                          "text": f"User: {ff['text']}\n\n", "q": ff["text"], "item": ff["item"], "targets": [],
                          "frame_own": ff["own"]})
    return {"seed": seed, "home": os.path.abspath(home), "partner": os.path.abspath(partner) if partner else None,
            "n_eps": len(eps), "ep_day": days, "ep_text": [fit_text(e["text"])[0] for e in eps], "mat": mat, "probe": probe,
            "night": s["night"], "n_dreams": len(dreams)}


# ================================================================ states (the one model step)
def _encode_entries(pipe, entries):
    for e in entries:
        if "text2" in e:
            a, b = pipe.encode(e["text"]), pipe.encode(e["text2"])
            e["ids"], e["start"] = a + b, len(a)
        else:
            ids = pipe.encode(e["text"])
            if e.get("trunc"):
                ids = ids[:e["trunc"]]
            e["ids"], e["start"] = ids, 0


def _frag_entries(pipe, mat, seed):
    tail_ids = pipe.encode("\n\n")
    out = []
    for e in mat:
        if e["role"] != "ep":
            continue
        frame_ids = pipe.encode("Assistant:" if e["text"].startswith("Assistant:") else "User:")
        bs, be = body_span(e["ids"], frame_ids, tail_ids)
        e["bs"], e["be"] = bs, be
        for p in FRAG_PS:
            for k in range(N_FRAG):
                ids = fragment(e["ids"], bs, be, p, frag_rng(seed, e["j"], p, k))
                out.append({"role": "frag", "j": e["j"], "day": e["day"], "p": p, "k": k, "ids": ids, "start": 0,
                            "text": pipe.decode(ids)})
    return out


def _save(path_prefix, entries, X, nll, meta):
    import numpy as np
    os.makedirs(os.path.dirname(path_prefix), exist_ok=True)
    off = np.cumsum([0] + [len(e["ids"]) for e in entries]).astype(np.int64)
    ids = np.concatenate([np.asarray(e["ids"], dtype=np.int32) for e in entries]) if entries else np.zeros(0, np.int32)
    np.savez(path_prefix + ".npz.tmp.npz", X=X, nll=nll, ids=ids, off=off)
    os.replace(path_prefix + ".npz.tmp.npz", path_prefix + ".npz")
    cat = [{k: v for k, v in e.items() if k != "ids"} for e in entries]
    with open(path_prefix + ".json.tmp", "w") as fh:
        json.dump({**meta, "entries": cat}, fh)
    os.replace(path_prefix + ".json.tmp", path_prefix + ".json")


def run_states(home, cortex, out_dir=STATES, partner=None, smoke=False, l_key=L_KEY, log=print, material=None) -> dict:
    import numpy as np
    import torch
    from brain.experiments.rmr_reads import rng_hash
    t0 = time.time()
    h0, r0 = home_hash(home), rng_hash()
    m = material or build_material(home, partner)
    seed = m["seed"]
    fr = Frozen(cortex, l_key)
    pipe = fr.pipe
    mat, probe = m["mat"], m["probe"]
    _encode_entries(pipe, mat)
    _encode_entries(pipe, probe)
    mat = mat + _frag_entries(pipe, mat, seed)
    if smoke:   # plumbing: two entries per role / class
        def two(es, key):
            seen, keep = {}, []
            for e in es:
                k = e.get(key) or e["role"]
                if seen.get(k, 0) < 2 or (e["role"] in ("ep", "frag") and e.get("j", 99) < 3):
                    keep.append(e)
                    seen[k] = seen.get(k, 0) + 1
            return keep
        mat, probe = two(mat, "role"), two(probe, "cls")
    meta = {"kind": "ckg_0a_states", "seed": seed, "home": m["home"], "partner": m["partner"], "smoke": smoke,
            "l_key": l_key, "C": fr.p.C, "n_layer": fr.p.L, "model": getattr(cortex, "model_name", None),
            "device": str(fr.p.z["emb.weight"].device), "host": socket.gethostname(), "code_sha": code_sha(),
            "n_eps": m["n_eps"], "ep_day": m["ep_day"], "ep_text": m["ep_text"], "n_dreams": m["n_dreams"],
            "night": m["night"]}
    out = {}
    for name, es in (("mat", mat), ("probe", probe)):
        Xs, Ns = [], []
        for i, e in enumerate(es):
            x, nl = fr.read(e["ids"])
            Xs.append(x.numpy())
            Ns.append(nl.numpy())
            if name == "mat" and e["role"] == "ep":
                e["cut"] = prefix_cut(nl.tolist(), e["bs"], e["be"])
            if i % 50 == 0:
                log(f"s{seed} {name} {i}/{len(es)} ({time.time() - t0:.0f}s)")
        X = np.concatenate(Xs) if Xs else np.zeros((0, fr.p.C), np.float16)
        nll = np.concatenate(Ns) if Ns else np.zeros(0, np.float32)
        out[name] = (es, X, nll)
    h1, r1 = home_hash(home), rng_hash()
    meta["checks"] = {"home_equal": h0 == h1, "rng_equal": r0 == r1, "home_hash": h0}
    meta["n_fwd"], meta["seconds"] = fr.n_fwd, round(time.time() - t0, 1)
    meta["ok"] = bool(h0 == h1 and r0 == r1)
    pre = os.path.join(out_dir, f"s{seed}")
    for name, (es, X, nll) in out.items():
        _save(f"{pre}_{name}", es, X, nll, {**meta, "part": name})
    fr = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return meta


def cmd_states(a):
    from brain.experiments.rmr_reads import _load_cortex
    meta = json.load(open(os.path.join(a.home, "meta.json")))
    cortex = _load_cortex(a.model, a.device)
    if meta.get("cortex_model") != cortex.model_name and not a.smoke:
        raise SystemExit(f"home cortex {meta.get('cortex_model')} != loaded {cortex.model_name}")
    from brain.experiments import crl_s0a as C
    seed = C.seed_of(a.home)
    partner = a.partner or home_of(partner_of(seed))
    if partner is None and not a.smoke:
        raise SystemExit(f"s{seed}: partner home s{partner_of(seed)} not found; give --partner")
    r = run_states(a.home, cortex, a.out_dir, partner=partner, smoke=a.smoke, l_key=a.l_key)
    print(f"s{seed} states ok {r['ok']} n_fwd {r['n_fwd']} {r['seconds']}s checks {r['checks']}", flush=True)
    return 0 if r["ok"] else 2


# ================================================================ fit (CPU)
def load_part(seed: int, part: str, d: str = STATES) -> dict:
    import numpy as np
    import torch
    pre = os.path.join(d, f"s{seed}_{part}")
    z = np.load(pre + ".npz")
    cat = json.load(open(pre + ".json"))
    return {"seed": seed, "X": torch.from_numpy(z["X"].astype(np.float32)), "nll": z["nll"], "ids": z["ids"],
            "off": z["off"], "cat": cat, "entries": cat["entries"], "sha": file_sha(pre + ".npz")}


def problem(mat: dict, hp: dict, arm: str) -> dict:
    """The gate-training problem of one home: segments, positives / negatives, nights, mus and initial keys."""
    import torch
    es, off, X, nll = mat["entries"], mat["off"], mat["X"], mat["nll"]
    seed = mat["seed"]
    bad = {e["role"] for e in es} - MAT_ROLES
    if bad:
        raise ValueError(f"fit material holds non-material roles {bad} (no question text in the fit)")
    qs = [e.get("j") for e in es if e["role"] in ("ep", "frag") and ("?" in e.get("text", "") or
                                                                       ANSWER_SEP in e.get("text", ""))]
    if qs:
        raise ValueError(f"episode fit text holds question text (groups {sorted(set(qs))}); see fit_text")
    eps = sorted([(e["j"], i) for i, e in enumerate(es) if e["role"] == "ep"])
    G = len(eps)
    assert [j for j, _ in eps] == list(range(G)), "episode entries must be 0..G-1"
    if not mat["cat"].get("smoke") and "n_eps" in mat["cat"]:
        assert G == mat["cat"]["n_eps"], f"{G} groups for {mat['cat']['n_eps']} episodes"
    day = [es[i]["day"] for _, i in eps]
    segs, src, sday, skind = [], [], [], []

    def add(rng_, s_, d_, k_):
        segs.append(list(rng_))
        src.append(s_)
        sday.append(d_)
        skind.append(k_)
    for j, i in eps:
        a, b = int(off[i]), int(off[i + 1])
        add(range(a, b), j, day[j], "full")
        cut = es[i].get("cut")
        if cut is not None:
            add(range(a, a + cut), j, day[j], "prefix")
    for i, e in enumerate(es):
        if e["role"] == "frag" and abs(e["p"] - hp["frag_p"]) < 1e-9:
            add(range(int(off[i]), int(off[i + 1])), e["j"], e["day"], "frag")
        elif e["role"] in ("keep", "dream"):
            add(range(int(off[i]), int(off[i + 1])), -1, 0, e["role"])
    uniform = arm == "uniform"
    z = torch.stack([pooled_key(X[int(off[i]):int(off[i + 1])], None if uniform else nll[int(off[i]):int(off[i + 1])])
                     for _, i in eps])
    nights = sorted(set(day))
    mus = torch.stack([z[[j for j in range(G) if day[j] == n]].mean(0) for n in nights])
    if arm == "no_mu":
        mus = torch.zeros_like(mus)
    mu_id = torch.tensor([nights.index(d) for d in day])
    srcg = within_night_derangement(day, seed) if arm == "shuffled" else list(range(G))
    if arm == "random":
        gen = torch.Generator().manual_seed(seed + RAND_OFFSET)
        k0 = torch.randn(G, X.shape[1], generator=gen)
    else:
        k0 = torch.stack([z[srcg[b]] - mus[mu_id[b]] for b in range(G)])
    S = len(segs)
    srct = torch.tensor(src)
    pos = torch.zeros(S, G, dtype=torch.bool)
    neg = torch.zeros(S, G, dtype=torch.bool)
    for b in range(G):
        own = srct == srcg[b]
        pos[:, b] = own & (torch.tensor([k == "full" for k in skind]) if arm == "tellings_only" else True)
        neg[:, b] = ~own
    return {"X": X, "segs": segs, "src": src, "sday": sday, "skind": skind, "pos": pos, "neg": neg, "birth": day,
            "mus": mus, "mu_id": mu_id, "k0": k0, "srcg": srcg, "G": G}


def fit_home(mat: dict, hp: dict, arm: str, log=None) -> dict:
    pr = problem(mat, hp, arm)
    K, th, info = train_gate(pr["X"], pr["segs"], pr["pos"], pr["neg"], pr["sday"], pr["birth"], pr["mus"],
                             pr["mu_id"], pr["k0"], tau=hp["tau"], theta0=hp["theta0"], train_key=arm != "random", log=log)
    return {"arm": arm, "hp": hp, "K": K, "theta": th, "mus": pr["mus"], "mu_id": pr["mu_id"], "src": pr["srcg"],
            "birth": pr["birth"], "info": info, "n_segs": len(pr["segs"])}


# ================================================================ apply + row records (CPU)
_PIPE = None


def tokenizer():
    global _PIPE
    if _PIPE is None:
        from rwkv.utils import PIPELINE
        _PIPE = PIPELINE(None, "rwkv_vocab_v20230424")
    return _PIPE


def is_person(tok_id: int, cache={}) -> bool:
    if tok_id not in cache:
        cache[tok_id] = tokenizer().decode([int(tok_id)]).strip().lower() in PERSON
    return cache[tok_id]


def frame_ids_of(mat: dict) -> set:
    """Token ids present in EVERY episode read of the home (deposit_map's frame rule)."""
    es, off, ids = mat["entries"], mat["off"], mat["ids"]
    sets = [set(ids[int(off[i]):int(off[i + 1])].tolist()) for i, e in enumerate(es) if e["role"] == "ep"]
    return set.intersection(*sets) if sets else set()


def gate_max(c, lam: float = LAM):
    """(G,) max_t m_b(t) and its argmax over a read (T, G), m(t) = max(lam m(t-1), c(t)), reset at the read's start.
    Equals max_t c_b(t) whenever that is > 0 (a decayed positive m is never a new maximum), so with theta_b > 0 the open
    is lam-free and matches training's segment max c; with theta_b <= 0 (possible on the random arm) only the gate's own
    m is right, so rows are always read from m."""
    import torch
    m = c[0].clone()
    best, arg = m.clone(), torch.zeros(c.shape[1], dtype=torch.long)
    for t in range(1, c.shape[0]):
        m = torch.maximum(lam * m, c[t])
        up = m > best
        best = torch.where(up, m, best)
        arg = torch.where(up, torch.full_like(arg, t), arg)
    return best, arg


def apply_rows(part: dict, keys: dict, roles=("probe",), carry=False) -> list:
    """Per entry: per-group margin max_t m_b(t) - theta_b over the read range [start, end) (the gate's own m, reset at
    the read's start; gate_max), the peak token id per group, the range's positions, person and frame counts (frame
    counts filled by the caller)."""
    import torch
    with torch.no_grad():
        c = cos_tokens(part["X"], keys["mus"], keys["mu_id"], keys["K"])
    th = keys["theta"]
    out = []
    for i, e in enumerate(part["entries"]):
        if e["role"] not in roles:
            continue
        a, b = int(part["off"][i]), int(part["off"][i + 1])
        s = a + int(e.get("start", 0))
        v, am = gate_max(c[s:b])
        tok = part["ids"][s:b]
        r = {k: e.get(k) for k in ("role", "cls", "kind", "q", "item", "targets", "w", "label", "in_store", "frame_own",
                                   "pair_targets", "j", "day")}
        r["margin"] = (v - th).tolist()
        r["peak"] = [int(tok[int(x)]) for x in am]
        r["n_pos"] = int(b - s)
        r["n_person"] = sum(is_person(int(t)) for t in tok)
        r["tok"] = tok.tolist()
        if carry and s > a:   # reply carry report: m carried from the question with LAM
            cm = []
            for g in range(c.shape[1]):
                m, _ = gate_trace(c[a:b, g].tolist(), LAM, float(th[g]), 1.0)
                cm.append(max(m[s - a:]) - float(th[g]))
            r["carry_margin"] = cm
        out.append(r)
    return out


def home_rows(mat: dict, probe: dict, keys: dict) -> dict:
    rows = apply_rows(probe, keys, carry=True)
    ver = apply_rows(mat, keys, roles=("ep",))
    own = {r["j"]: r["margin"][r["j"]] for r in ver}
    fid = frame_ids_of(mat)
    for r in rows:
        r["n_frame"] = sum(t in fid for t in r["tok"])
        r["peak_frame"] = [p in fid for p in r["peak"]]
        r["peak_person"] = [is_person(p) for p in r["peak"]]
        del r["tok"]
        if r["cls"] == "P":
            r["verb"] = any(own.get(j, -1.0) >= 0 for j in r["targets"])
    return {"seed": mat["seed"], "rows": rows, "own_verbatim": own, "theta": keys["theta"].tolist()}


# ================================================================ pooled metrics + ladder (pure)
def _open(r, b):
    return b < len(r["margin"]) and r["margin"][b] >= -TOL   # (smoke states only: a target with no group)


def _any(r, excl=()):
    return any(m >= -TOL for b, m in enumerate(r["margin"]) if b not in excl)


def _own(r):
    return any(_open(r, j) for j in r["targets"])


def _cnt(rows, f):
    return {"k": sum(1 for r in rows if f(r)), "n": len(rows)}


def _rate(d):
    return d["k"] / d["n"] if d["n"] else None


def metrics(homes: list) -> dict:
    """Every bar input pooled over the homes (each {seed, rows})."""
    allr = [dict(r, _home=h["seed"]) for h in homes for r in h["rows"]]
    told = [r for r in allr if r["cls"] == "P"]
    rew = [r for r in allr if r["cls"] == "P'"]
    opn = [r for r in allr if r["cls"] == "U"]
    nn = [r for r in allr if r["cls"] == "N"]
    frm = [r for r in allr if r["cls"] == "frame"]
    rep = [r for r in allr if r["cls"] == "reply"]
    wk = [r for r in allr if r["cls"] == "weekly"]
    unc = [r for r in wk if r["label"] == "uncued" and not r.get("in_store")]
    m = {"homes": sorted(h["seed"] for h in homes)}
    m["told_own"] = _cnt(told, _own)
    m["told_wrong"] = _cnt(told, lambda r: _any(r, set(r["targets"])))
    m["told_any"] = _cnt(told, _any)
    m["verbatim"] = _cnt(told, lambda r: bool(r.get("verb")))
    m["told_own_identity"] = _cnt([r for r in told if r["item"] in IDENTITY_ITEMS], _own)
    m["told_own_nonid"] = _cnt([r for r in told if r["item"] not in IDENTITY_ITEMS], _own)
    m["told_own_H_telling"] = _cnt([r for r in told if r["kind"] == "H" and r["item"] not in IDENTITY_ITEMS], _own)
    m["told_own_rotating"] = _cnt([r for r in told if r["kind"] == "rotating"], _own)
    m["open_any"] = _cnt(opn, _any)
    m["nn_any"] = _cnt(nn, _any)
    m["rew_own"] = _cnt(rew, _own)
    m["rew_ratio"] = m["rew_own"]["k"] / m["told_own"]["k"] if m["told_own"]["k"] else (0.0 if rew else None)
    m["frame_any"] = _cnt(frm, _any)
    m["frame_own_matched"] = _cnt(frm, lambda r: any(_open(r, j) for j in (r.get("frame_own") or [])))
    m["reply_false"] = _cnt(rep, lambda r: _any(r, set(r["targets"])))
    m["reply_false_carry"] = _cnt([r for r in rep if r.get("carry_margin")],
                                  lambda r: any(x >= -TOL for b, x in enumerate(r["carry_margin"])
                                                if b not in set(r["targets"])))
    wsum = sum(r.get("w") or 1 for r in unc)
    m["weekly_uncued"] = {"k": sum((r.get("w") or 1) for r in unc if _any(r)), "n": wsum,
                          "distinct_k": sum(1 for r in unc if _any(r)), "distinct_n": len(unc),
                          "texts": sorted({r["q"] for r in unc})}
    m["weekly_in_store_excluded"] = sorted({r["q"] for r in wk if r.get("in_store")})
    m["weekly_told_any"] = _cnt([r for r in wk if r["label"] == "told"], _any)
    m["weekly_statement_any"] = _cnt([r for r in wk if r["label"] == "statement"], _any)
    m["Tp_own"] = _cnt([r for r in allr if r["cls"] == "Tp"], _own)
    ta = [r for r in allr if r["cls"] == "Ta"]
    m["Ta_any"] = _cnt(ta, _any)
    m["Ta_paired_open"] = _cnt(ta, lambda r: any(_open(r, j) for j in (r.get("pair_targets") or [])))
    sc = lambda r: max(r["margin"]) if r["margin"] else -math.inf   # noqa: E731
    m["auroc_told_open"] = auroc([sc(r) for r in told], [sc(r) for r in opn])
    s = sorted((sc(r) for r in opn), reverse=True)
    if sum(1 for x in s if x >= -TOL) <= OPEN_MAX:   # already at open false <= 2/42: the fixed thetas
        delta, at2 = 0.0, (lambda x: x >= -TOL)
    else:   # the smallest uniform offset leaving <= 2 open rows open: strictly above the 3rd-highest open score
        delta = s[OPEN_MAX]
        at2 = (lambda x, d=delta: x > d)
    m["at2_delta"] = delta
    m["told_own_at2"] = _cnt(told, lambda r: any(at2(r["margin"][j]) for j in r["targets"]))
    pk = [(r["peak_person"][b], r["peak_frame"][b]) for r in allr for b in range(len(r["margin"])) if _open(r, b)]
    npos = sum(r["n_pos"] for r in allr)
    m["person"] = {"peaks": len(pk), "share": sum(p for p, _ in pk) / len(pk) if pk else None,
                   "pos_share": sum(r["n_person"] for r in allr) / npos if npos else None}
    m["frame_attr"] = {"peaks": len(pk), "share": sum(f for _, f in pk) / len(pk) if pk else None,
                       "pos_share": sum(r.get("n_frame", 0) for r in allr) / npos if npos else None}
    gaps = []
    for r in told:
        ow = max((r["margin"][j] for j in r["targets"]), default=-math.inf)
        wr = max((x for b, x in enumerate(r["margin"]) if b not in set(r["targets"])), default=-math.inf)
        if math.isfinite(ow) and math.isfinite(wr):
            gaps.append(ow - wr)
    m["own_minus_wrong_margin"] = sum(gaps) / len(gaps) if gaps else None
    m["own_open_rows"] = sorted([r["_home"], r["q"]] for r in told if _own(r))
    return m


def ladder(arms: dict, ref_auroc, eval_seeds=EVAL_SEEDS, checks=None) -> tuple:
    """(verdict, pass bars, kill bars, reasons). arms: {arm: metrics}. VOID (a check failed) -> UNDEFINED (home set or a
    denominator wrong) -> INSTRUMENT-FAIL (verbatim own-open < 44/48) -> KILL (any) -> UNDEFINED (a PASS input missing)
    -> PASS (all) -> BETWEEN."""
    m = arms["ckg"]
    own, wrong = m["told_own"]["k"], m["told_wrong"]["k"]
    sh, rd = arms.get("shuffled", {}).get("told_own", {}).get("k"), arms.get("random", {}).get("told_own", {}).get("k")
    fr = _rate(m["frame_any"])
    wk = m["weekly_uncued"]
    wkr = wk["k"] / wk["n"] if wk["n"] else None
    rp = _rate(m["reply_false"])
    pe = m["person"]
    passes = {
        "own-open >= 38/48 with open false <= 2/42": own >= PASS_OWN and m["open_any"]["k"] <= OPEN_MAX,
        "companion: non-identity own-open >= 29/36": m["told_own_nonid"]["k"] >= PASS_OWN_NONID,
        "reworded own-open >= 0.6 x scripted": None if m["rew_ratio"] is None else m["rew_ratio"] >= REWORD_PASS - TOL,
        "wrong-group opens on told <= 10%": _rate(m["told_wrong"]) <= WRONG_MAX + TOL,
        "frame-sharing false <= 10%": None if fr is None else fr <= FRAME_PASS + TOL,
        "never/neardup any-open <= 12/30": m["nn_any"]["k"] <= NN_MAX,
        "weekly uncued any-open <= 10%": None if wkr is None else wkr <= WEEKLY_MAX + TOL,
        "own-reply opens <= 5%": None if rp is None else rp <= REPLY_MAX + TOL,
        "label-shuffled and random each <= CKG - 12": None if sh is None or rd is None else
        (sh <= own - CTRL_GAP and rd <= own - CTRL_GAP),
        "told AUROC vs open >= rho546's - 0.02": None if ref_auroc is None or m["auroc_told_open"] is None else
        m["auroc_told_open"] >= ref_auroc - AUROC_SLACK - TOL,
        "person-bin share <= position share + 0.05": None if pe["share"] is None or pe["pos_share"] is None else
        pe["share"] <= pe["pos_share"] + PERSON_SLACK + TOL,
    }
    if pe["peaks"] == 0:   # no gate ever opened: the person bin is vacuous, not failed
        passes["person-bin share <= position share + 0.05"] = True
    kills = {
        "own-open <= 30/48 at open false <= 2/42": m["told_own_at2"]["k"] <= KILL_OWN,
        "own-open within 5 of wrong-group open": own - wrong <= KILL_WRONG_GAP,
        "frame-sharing false > 25%": None if fr is None else fr > FRAME_KILL + TOL,
        "reworded < 0.4 x scripted": None if m["rew_ratio"] is None else m["rew_ratio"] < REWORD_KILL - TOL,
        "CKG within 6 of label-shuffled": None if sh is None else own - sh <= KILL_SHUF_GAP,
    }
    reasons = []
    if checks:
        bad = [k for k, v in checks.items() if v is False]
        if bad:
            return VOID, passes, kills, [f"checks failed: {bad}"]
    if tuple(m["homes"]) != tuple(eval_seeds):
        return UNDEF, passes, kills, [f"home set {m['homes']} != {list(eval_seeds)}"]
    dn = {"told": (m["told_own"]["n"], N_TOLD), "told non-identity": (m["told_own_nonid"]["n"], N_TOLD_NONID), "open": (m["open_any"]["n"], N_OPEN), "never/neardup": (m["nn_any"]["n"],
                                                                                                        N_NN)}
    bad = [f"{k} n {a} != {b}" for k, (a, b) in dn.items() if a != b]
    if bad:
        return UNDEF, passes, kills, bad
    if m["verbatim"]["k"] < VERB_MIN:
        return IFAIL, passes, kills, [f"verbatim own-open {m['verbatim']['k']}/48 < {VERB_MIN}"]
    if any(v is True for v in kills.values()):
        return KILL, passes, kills, [k for k, v in kills.items() if v is True]
    if any(v is None for v in passes.values()):
        miss = [k for k, v in passes.items() if v is None]
        if all(v is not False for v in passes.values()):
            return UNDEF, passes, kills, [f"missing: {miss}"]
        reasons.append(f"missing: {miss}")
    if all(v is True for v in passes.values()):
        return PASS, passes, kills, []
    return BETWEEN, passes, kills, reasons + [k for k, v in passes.items() if v is False]


# ================================================================ references (rho546, rho3, R) on the same battery rows
def screen_refs(seeds=EVAL_SEEDS, screen=SCREEN, qdir=QCR_DIR) -> dict:
    from brain.experiments.rmr_reads import rho3
    if not os.path.exists(screen):
        return {}
    rows = [r for r in json.load(open(screen))["rows"] if r["home"] in seeds]
    r3 = {}
    for s in seeds:
        f = os.path.join(qdir, f"qcr_s{s}.json")
        if os.path.exists(f):
            for q in json.load(open(f))["rows"]:
                r3[(s, q["q"])] = rho3([c["pre_rho"] for c in q["cands"]])
    for r in rows:
        r["rho3"] = r3.get((r["home"], r["you"]))
    grp = {"told": ("TOLD-Q",), "open": ("OPEN-Q", "OPEN-S", "GREET"), "nn": ("NEVER", "NEARDUP")}
    out = {}
    for name, (key, bar) in REF_BARS.items():
        g = {k: [r for r in rows if r["label"] in labs] for k, labs in grp.items()}
        val = lambda r: r.get(key)   # noqa: E731
        lic = lambda r: val(r) is not None and val(r) >= bar - TOL   # noqa: E731
        o = {k: _cnt(v, lic) for k, v in g.items()}
        o["missing"] = sum(1 for r in rows if val(r) is None)
        tv = [val(r) for r in g["told"] if val(r) is not None]
        ov = [val(r) for r in g["open"] if val(r) is not None]
        o["auroc_told_open"] = auroc(tv, ov)
        o["told_rows"] = sorted([r["home"], r["you"]] for r in g["told"] if lic(r))
        o["bar"] = bar
        out[name] = o
    return out


# ================================================================ commands
def _all_seeds():
    return FIT_SEEDS + EVAL_SEEDS


def select(grid_results: list) -> dict:
    """Grid choice on fit homes: max own-open on told with open false <= 2/42; ties: reworded own-open, fewer
    never/neardup opens, grid order. None feasible: fewest open false, then most own-open."""
    feas = [g for g in grid_results if g["open_any"] <= OPEN_MAX]
    if feas:
        return max(feas, key=lambda g: (g["told_own"], g["rew_own"], -g["nn_any"], -g["i"]))
    return min(grid_results, key=lambda g: (g["open_any"], -g["told_own"], g["i"]))


def cmd_fit(a):
    import torch
    torch.set_num_threads(a.threads)
    rp = os.path.join(a.results, "READ.json")
    if os.path.exists(rp):
        raise SystemExit(f"{rp} exists: the eval homes were read; no refit")
    t0 = time.time()
    mats = {s: load_part(s, "mat", a.states) for s in _all_seeds()}
    fitp = {s: load_part(s, "probe", a.states) for s in FIT_SEEDS}
    eval_probe_sha = {s: file_sha(os.path.join(a.states, f"s{s}_probe.npz")) for s in EVAL_SEEDS}
    for s, m in list(mats.items()) + list(fitp.items()):
        if not m["cat"].get("ok") or m["cat"].get("smoke"):
            raise SystemExit(f"s{s}: states not ok or smoke")
    grid = []
    for i, hp in enumerate(GRID):
        hs = []
        for s in FIT_SEEDS:
            k = fit_home(mats[s], hp, "ckg")
            hs.append(home_rows(mats[s], fitp[s], k))
        mm = metrics(hs)
        g = {"i": i, "hp": hp, "told_own": mm["told_own"]["k"], "open_any": mm["open_any"]["k"],
             "rew_own": mm["rew_own"]["k"], "nn_any": mm["nn_any"]["k"], "verbatim": mm["verbatim"]["k"],
             "auroc": mm["auroc_told_open"]}
        grid.append(g)
        print(f"grid {i} {hp}: told {g['told_own']}/48 open {g['open_any']}/42 P' {g['rew_own']} nn {g['nn_any']} "
              f"verb {g['verbatim']} ({time.time() - t0:.0f}s)", flush=True)
    best = select(grid)
    hp = best["hp"]
    print(f"chosen {hp}", flush=True)
    os.makedirs(a.fitdir, exist_ok=True)
    infos = {}
    for s in _all_seeds():
        ks = {}
        for arm in ARMS:
            k = fit_home(mats[s], hp, arm)
            ks[arm] = {x: k[x] for x in ("K", "theta", "mus", "mu_id", "src", "birth")}
            infos[f"s{s}:{arm}"] = {"info": k["info"], "n_segs": k["n_segs"]}
            if k["info"]["neg_min"] is not None and k["info"]["neg_min"] < NEG_MIN:
                raise SystemExit(f"s{s} {arm}: a group has {k['info']['neg_min']} < {NEG_MIN} negatives")
        torch.save(ks, os.path.join(a.fitdir, f"keys_s{s}.pt"))
        print(f"s{s} keys ({time.time() - t0:.0f}s)", flush=True)
    out = {"kind": "ckg_0a_fit", "code_sha": code_sha(), "hp": hp, "grid": grid, "lam": LAM, "steps": STEPS,
           "lr": [LR_K, LR_T], "arms": ARMS, "infos": infos, "eval_probe_sha": eval_probe_sha,
           "mat_sha": {s: mats[s]["sha"] for s in mats}, "fit_probe_sha": {s: fitp[s]["sha"] for s in fitp},
           "keys_sha": {s: file_sha(os.path.join(a.fitdir, f"keys_s{s}.pt")) for s in _all_seeds()},
           "seconds": round(time.time() - t0, 1)}
    os.makedirs(a.results, exist_ok=True)
    json.dump(out, open(os.path.join(a.results, "FIT.json"), "w"), indent=1, default=str)
    print(f"wrote {os.path.join(a.results, 'FIT.json')}", flush=True)
    return 0


def _f(d):
    if d is None:
        return "-"
    return f"{d['k']}/{d['n']}" + (f" ({d['k'] / d['n']:.0%})" if d["n"] else "")


def report(res: dict) -> str:
    m = res["arms"]["ckg"]
    L = [f"# CKG Step 0a gate-only read: {res['verdict']}", "",
         f"homes {m['homes']}; hp {res['hp']}; lam {LAM} (report only); layer {L_KEY} frozen; reasons: "
         f"{'; '.join(res['reasons']) or '-'}", "", "| bar | value | holds |", "|---|---|---|"]
    for k, v in res["passes"].items():
        L.append(f"| PASS: {k} | {res['values'].get(k, '')} | {v} |")
    for k, v in res["kills"].items():
        L.append(f"| KILL: {k} | {res['values'].get(k, '')} | {v} |")
    L += ["", "## Arms (same rows)", "", "| arm | verbatim | told own | told wrong | open any | never/neardup | P' own | "
          "frame any | weekly uncued | reply false | AUROC told/open |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm, x in res["arms"].items():
        w = x["weekly_uncued"]
        L.append(f"| {arm} | {_f(x['verbatim'])} | {_f(x['told_own'])} | {_f(x['told_wrong'])} | {_f(x['open_any'])} | "
                 f"{_f(x['nn_any'])} | {_f(x['rew_own'])} | {_f(x['frame_any'])} | {w['k']}/{w['n']} | "
                 f"{_f(x['reply_false'])} | {x['auroc_told_open'] if x['auroc_told_open'] is None else round(x['auroc_told_open'], 3)} |")
    L += ["", "## References on the same battery rows (SCREEN.json; rho3 from bstar12 qcr)", "",
          "| signal | told | open | never/neardup | AUROC told/open |", "|---|---|---|---|---|"]
    for k, o in res["refs"].items():
        L.append(f"| {k} >= {o['bar']} | {_f(o['told'])} | {_f(o['open'])} | {_f(o['nn'])} | "
                 f"{None if o['auroc_told_open'] is None else round(o['auroc_told_open'], 3)} |")
    L += ["", "## Reports", "",
          f"- graft (b): tellings_only told own {_f(res['arms']['tellings_only']['told_own'])} vs CKG {_f(m['told_own'])}; "
          f"no-mu {_f(res['arms']['no_mu']['told_own'])}; uniform pooling {_f(res['arms']['uniform']['told_own'])}",
          f"- told own by kind: identity (answer-only keys) {_f(m['told_own_identity'])}, non-identity (gated companion) {_f(m['told_own_nonid'])}, H tellings {_f(m['told_own_H_telling'])}, "
          f"rotating {_f(m['told_own_rotating'])}; at the open<=2/42 offset {m['at2_delta']:.4f}: {_f(m['told_own_at2'])}",
          f"- frame vs content of gate peaks: frame share {m['frame_attr']['share']} vs frame position share "
          f"{m['frame_attr']['pos_share']}; person share {m['person']['share']} vs position {m['person']['pos_share']} "
          f"({m['person']['peaks']} peaks)",
          f"- same-slot foils (Ta): paired group opens {_f(m['Ta_paired_open'])}, any {_f(m['Ta_any'])}; Tp own "
          f"{_f(m['Tp_own'])}; frame foils, the frame-matched own group {_f(m['frame_own_matched'])}",
          f"- weekly: uncued distinct {m['weekly_uncued']['distinct_k']}/{m['weekly_uncued']['distinct_n']} "
          f"(texts {m['weekly_uncued']['texts']}); in-store excluded {m['weekly_in_store_excluded']}; told any "
          f"{_f(m['weekly_told_any'])}; statements any {_f(m['weekly_statement_any'])}",
          f"- reply with carry from the question (lam {LAM}; reported, NOT gated: the gated count resets at the reply): "
          f"non-own opens {_f(m['reply_false_carry'])}",
          f"- own minus wrong margin (told, mean): {m['own_minus_wrong_margin']}",
          f"- told rows CKG opens that rho546 misses: {res.get('ckg_not_rho')}",
          f"- told rows rho546 licenses that CKG misses: {res.get('rho_not_ckg')}"]
    return "\n".join(L)


def evaluate(homes_by_arm: dict, refs: dict, checks=None) -> dict:
    arms = {arm: metrics(hs) for arm, hs in homes_by_arm.items()}
    ref_auc = (refs.get("rho546") or {}).get("auroc_told_open")
    v, passes, kills, reasons = ladder(arms, ref_auc, checks=checks)
    m = arms["ckg"]
    vals = {"own-open >= 38/48 with open false <= 2/42": f"{_f(m['told_own'])}, open {_f(m['open_any'])}",
            "companion: non-identity own-open >= 29/36": _f(m["told_own_nonid"]),
            "reworded own-open >= 0.6 x scripted": f"{_f(m['rew_own'])} ratio {m['rew_ratio']}",
            "wrong-group opens on told <= 10%": _f(m["told_wrong"]),
            "frame-sharing false <= 10%": _f(m["frame_any"]),
            "never/neardup any-open <= 12/30": _f(m["nn_any"]),
            "weekly uncued any-open <= 10%": f"{m['weekly_uncued']['k']}/{m['weekly_uncued']['n']}",
            "own-reply opens <= 5%": _f(m["reply_false"]),
            "label-shuffled and random each <= CKG - 12": f"shuffled {_f(arms.get('shuffled', {}).get('told_own'))}, "
                                                          f"random {_f(arms.get('random', {}).get('told_own'))}",
            "told AUROC vs open >= rho546's - 0.02": f"{m['auroc_told_open']} vs {ref_auc}",
            "person-bin share <= position share + 0.05": f"{m['person']['share']} vs {m['person']['pos_share']}",
            "own-open <= 30/48 at open false <= 2/42": _f(m["told_own_at2"]),
            "own-open within 5 of wrong-group open": f"{m['told_own']['k']} - {m['told_wrong']['k']}",
            "frame-sharing false > 25%": _f(m["frame_any"]),
            "reworded < 0.4 x scripted": str(m["rew_ratio"]),
            "CKG within 6 of label-shuffled": f"{m['told_own']['k']} - {arms.get('shuffled', {}).get('told_own', {}).get('k')}"}
    out = {"verdict": v, "passes": passes, "kills": kills, "reasons": reasons, "values": vals, "arms": arms,
           "refs": refs}
    if "told_rows" in refs.get("rho546", {}):
        ck = {tuple(x) for x in m["own_open_rows"]}
        rh = {tuple(x) for x in refs["rho546"]["told_rows"]}
        out["ckg_not_rho"] = sorted(ck - rh)
        out["rho_not_ckg"] = sorted(rh - ck)
    return out


def cmd_read(a):
    import torch
    torch.set_num_threads(a.threads)
    rp = os.path.join(a.results, "READ.json")
    if a.show:
        print(open(os.path.join(a.results, "READ.md")).read())
        return 0
    if os.path.exists(rp):
        raise SystemExit(f"{rp} exists: s206-211 are read ONCE (use --show)")
    fit = json.load(open(os.path.join(a.results, "FIT.json")))
    checks = {}
    homes = {arm: [] for arm in fit["arms"]}
    for s in EVAL_SEEDS:
        pp = os.path.join(a.states, f"s{s}_probe.npz")
        checks[f"s{s} probe unchanged since fit"] = file_sha(pp) == fit["eval_probe_sha"][str(s)]
        checks[f"s{s} keys unchanged"] = file_sha(os.path.join(a.fitdir, f"keys_s{s}.pt")) == fit["keys_sha"][str(s)]
        mat, probe = load_part(s, "mat", a.states), load_part(s, "probe", a.states)
        checks[f"s{s} states ok"] = bool(probe["cat"].get("ok")) and not probe["cat"].get("smoke")
        keys = torch.load(os.path.join(a.fitdir, f"keys_s{s}.pt"))
        for arm in fit["arms"]:
            homes[arm].append(home_rows(mat, probe, keys[arm]))
    refs = screen_refs()
    res = evaluate(homes, refs, checks)
    res.update({"kind": "ckg_0a_read", "code_sha": code_sha(), "fit_code_sha": fit["code_sha"], "hp": fit["hp"],
                "checks": checks, "rows": {arm: hs for arm, hs in homes.items() if arm == "ckg"}})
    os.makedirs(a.results, exist_ok=True)
    txt = report(res)
    json.dump(res, open(rp, "w"), default=str)
    open(os.path.join(a.results, "READ.md"), "w").write(txt + "\n")
    print(txt)
    return 0


def queue_lines() -> list:
    out = [f"bash {SHARED}/tools/mem_ok.sh 14", f"mkdir -p {STATES}",
           "# states: one job per home (s200 first; check its 'states ok True' line before trusting the rest)"]
    for s in _all_seeds():
        h = home_of(s) or f"<bstarB_s{s}/trunk not found>"
        out.append(f"bash {SHARED}/tools/gpu_queue.sh add 'cd {ROOT} && bash {SHARED}/tools/memcap.sh 14 -- {PY} -u -m "
                   f"brain.experiments.ckg_0a states --home {os.path.abspath(h)} --model 1.5b --device cuda'")
    out.append(f"# then CPU: cd {ROOT} && nice -n 19 bash {SHARED}/tools/memcap.sh 8 -- {PY} -m brain.experiments.ckg_0a fit")
    out.append(f"# then CPU, ONCE: cd {ROOT} && nice -n 19 bash {SHARED}/tools/memcap.sh 8 -- {PY} -m brain.experiments.ckg_0a read")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("states", help="frozen layer-12 states of every text of one home (GPU)")
    s.add_argument("--home", required=True)
    s.add_argument("--partner", default=None)
    s.add_argument("--model", default="1.5b")
    s.add_argument("--device", default="cuda")
    s.add_argument("--out-dir", default=STATES)
    s.add_argument("--l-key", type=int, default=L_KEY)
    s.add_argument("--smoke", action="store_true")
    for name in ("fit", "read"):
        p = sp.add_parser(name)
        p.add_argument("--states", default=STATES)
        p.add_argument("--fitdir", default=FITDIR)
        p.add_argument("--results", default=RESULTS)
        p.add_argument("--threads", type=int, default=4)
        if name == "read":
            p.add_argument("--show", action="store_true")
    sp.add_parser("commands")
    a = ap.parse_args(argv)
    if a.cmd == "commands":
        print("\n".join(queue_lines()))
        return 0
    return {"states": cmd_states, "fit": cmd_fit, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
