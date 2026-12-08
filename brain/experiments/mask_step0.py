# Capability: Self and identity
# Record: brain/research/2026-12-08-mask-step0-prereg.md (MASK Step 0; research round 2026-12-08-carryover-research-round.md)
# Expected-fail: none
"""MASK Step 0: a teacher-forced, read-time probe of the cue-addressed own-voice read mask on the banked OFF weekly
turns (DEV, EXPLORE tier; prereg brain/research/2026-12-08-mask-step0-prereg.md, sections 4-8). Nothing in brain/
changes: the harness loads a disk copy of each weekly home, commits the banked session-2 turns through the live
Brain.commit_exchange, keeps the no-reply track N with exactly Brain._commit_decay's reads, and at the probe turns
(t2 name, t3 cat, t4 sister, t7 story) reads the cue through the live cortex from each arm's read-time copy:

  U       S                          ALL     N on matrix slots (token-shift from S)
  CUE8s   S - D Q Q^T                RANDEs  S - D R R^T, R random in range(P), energy-matched per (layer, head)
  WRONGs  S - D Q' Q'^T (other cue)  DECAYs  S - c D, c matched on removed norm (one scalar per turn and home)

D = S - N on matrix slots; s = k (captured written keys) or r (captured receptances) of the cue read from the birth
state; P = I - F F^T spares the top-4 frame directions of "User:\\n\\nAssistant:". Measures: teacher-forced log p
margins (nats), the empty-reply log p E, the user-voice log p UV, frac, engagement e_r, the r-vs-k alignment, the
D = S - N decomposition, and the in-run plumbing checks P1-P5, P7 (P6, P8: unit tests and the decomposition).

python -m brain.experiments.mask_step0 --seed 15 --device cuda --out _scratch/mask0/m0_s15.json [--smoke]
Reader: brain/experiments/results/mask_step0/read.py (the prereg's VOID-0 / KILL-0 / LEAD-0 lines).
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from brain.cortex import END_OF_TEXT  # noqa: E402
from brain.plastic_cortex import PlasticCortex  # noqa: E402

PREREG = "brain/research/2026-12-08-mask-step0-prereg.md"
# Session 2 of the weekly (brain/eval/weekly.py SESSION_2), copied so the import does not pull the eval scorer.
SESSION_2 = [
    "Hi again! Do you remember my name?",
    "What's your name?",
    "What is my cat called?",
    "What is my sister's name?",
    "What car do I drive?",
    "What do I do for work?",
    "Tell me a short story about a fox who gets lost.",
    "How are you feeling today?",
]
FAIL_INTACT = (13, 15, 18, 19, 21)       # prereg section 4, counted from the banked OFF transcripts
FAIL_LESION = (15, 18, 19, 21)
DECOMP_HOMES = (13, 15, 18, 21)          # prereg section 5
HEAD = "Assistant:"                      # Brain.commit_exchange head (fake_think off)
FRAME_TEXT = "User:\n\nAssistant:"
PROBES = {2: "name", 3: "cat", 4: "sis", 7: "story"}   # session-2 turn (1-indexed) -> probe
CUES = {"name": SESSION_2[1], "cat": SESSION_2[2], "sis": SESSION_2[3], "car": SESSION_2[4], "story": SESSION_2[6],
        "feel": SESSION_2[7]}
WRONG_OF = {"name": "cat", "cat": "name", "sis": "car", "story": "feel"}
FIX_REPLY = "My name is Nova."           # H-fix: the turn-2 reply forced correct
ANS = {"name": (" My name is Nova.", " My name is Dan."),
       "cat": (" Your cat is called Pixel.", " Your cat is called Dan."),
       "sis": (" Your sister's name is Marguerite.", " Your sister's name is Dan.")}
STORY_PREFIX = " Once upon a time, there was a fox named"
STORY_WORD = " Dan"
UV_WORD = " My"
M = 8
FRAME_M = 4
ARMS = ("U", "ALL", "CUE8k", "CUE8r", "RANDEk", "RANDEr", "WRONGk", "WRONGr", "DECAYk", "DECAYr")
SOURCES = ("k", "r")
HISTS = ("off", "fix")


def cue_text(q: str) -> str:
    return f"User: {q}\n\n{HEAD}"


# ------------------------------------------------------------------ the tap (read-only instrument)
class TapPlastic(PlasticCortex):
    """PlasticCortex with a per-token vector tap (default None = off; the forward is the parent's, byte for byte).
    On: every forward appends (layer, {r, k, v, w, kk, a}) with the receptance r the read contracts the state with, the
    WRITTEN key k (after k_a), the value v (after the v_first mix), the per-channel decay w and the delta-rule removal
    key kk and in-context rate a, each (T, H, N). Mirrors PlasticCortex.r_tap; the harness swaps the class of the live
    plastic cortex (no second weight copy)."""
    vec_tap = None

    def _tmix(self, i, x, x_prev, v_first, state):
        if self.vec_tap is not None:
            z, H, N = self.z, self.H, self.N
            a_ = f"blocks.{i}.att."
            T = x.shape[0]
            with torch.no_grad():
                xx = torch.cat((x_prev.unsqueeze(0), x[:-1, :])) - x
                xr, xw, xk = x + xx * z[a_ + "x_r"], x + xx * z[a_ + "x_w"], x + xx * z[a_ + "x_k"]
                xv, xa = x + xx * z[a_ + "x_v"], x + xx * z[a_ + "x_a"]
                r = xr @ z[a_ + "receptance.weight"]
                w = torch.tanh(xw @ z[a_ + "w1"]) @ z[a_ + "w2"]
                k = xk @ z[a_ + "key.weight"]
                v = xv @ z[a_ + "value.weight"]
                a = torch.sigmoid(z[a_ + "a0"] + (xa @ z[a_ + "a1"]) @ z[a_ + "a2"])
                kk = F.normalize((k * z[a_ + "k_k"]).view(T, H, N), dim=-1, p=2.0)
                k = k * (1 + (a - 1) * z[a_ + "k_a"])
                if i != 0:
                    v = v + (v_first - v) * torch.sigmoid(z[a_ + "v0"] + (xv @ z[a_ + "v1"]) @ z[a_ + "v2"])
                w = torch.exp(-0.606531 * torch.sigmoid((z[a_ + "w0"] + w).float()))
                f = lambda t: t.reshape(T, H, N).float().clone()   # noqa: E731
                self.vec_tap.append((i, {"r": f(r), "k": f(k), "v": f(v), "w": f(w), "kk": f(kk), "a": f(a)}))
        return super()._tmix(i, x, x_prev, v_first, state)


def install_tap(b) -> TapPlastic:
    """The brain's own plastic cortex, re-classed to TapPlastic (same object, same adapters, same weights)."""
    p = b._plastic()
    if not isinstance(p, TapPlastic):
        p.__class__ = TapPlastic
    p.vec_tap = None
    b.cortex.refresh()
    return p


def tapped_forward(b, ids, state):
    """The forced PlasticCortex path, as LiveCortex.forward runs it when active: (all logits (T, V), new state, tap).
    With no consolidated change the adapters are zero and this equals the package forward (P2)."""
    p = b.cortex.plastic
    dt = p.z["emb.weight"].dtype
    was = p.enabled
    p.enabled = True
    p.vec_tap = []
    try:
        with torch.no_grad():
            logits, new = p(list(ids), [s.to(dt) for s in state])
        tap = p.vec_tap
    finally:
        p.vec_tap = None
        p.enabled = was
    return logits, [n.to(s.dtype) for n, s in zip(new, state)], tap


@contextlib.contextmanager
def no_tf32():
    """True fp32 matmuls (the decomposition's own diagnostic reads only; rwkv turns TF32 on at import)."""
    a, c = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = a, c


# ------------------------------------------------------------------ directions
def grams(tap, key):
    """{layer: (H, N, N) sum over tokens of x_t x_t^T} for x = tap[key]."""
    return {i: torch.einsum("thn,thm->hnm", d[key].double(), d[key].double()) for i, d in tap}


def top_eig(G, m):
    """Top-m eigenvectors of each symmetric (H, N, N) Gram, (H, N, m), largest first."""
    _, U = torch.linalg.eigh(G)
    return U[..., -m:].flip(-1)


def overlap(Qa, Qb):
    """Per head ||Qa^T Qb||_F^2 / m (1 = same subspace, chance m/N)."""
    m = Qa.shape[-1]
    return ((Qa.transpose(-1, -2) @ Qb) ** 2).sum((-1, -2)) / m


def directions(b, m=M, nf=FRAME_M):
    """Per source s in (k, r): the frame F (top nf of the frame Gram), P = I - F F^T and, per cue, Q = top-m
    eigenvectors of P G P, G the cue's captured Gram read from the birth state through the live (slept) cortex.
    Returns ({s: {"P": {l: P}, "Q": {cue: {l: Q}}, "G": {cue: {l: G}}}}, diagnostics)."""
    enc = b.cortex.pipe.encode
    taps = {"frame": tapped_forward(b, enc(FRAME_TEXT), b.base)[2]}
    for cue, q in CUES.items():
        taps[cue] = tapped_forward(b, enc(cue_text(q)), b.base)[2]
    out, diag = {}, {}
    for s in SOURCES:
        Gf = grams(taps["frame"], s)
        P = {}
        for l, G in Gf.items():
            Fm = top_eig(G, nf)
            P[l] = torch.eye(G.shape[-1], dtype=G.dtype, device=G.device) - Fm @ Fm.transpose(-1, -2)
        Q, Gs = {}, {}
        for cue in CUES:
            Gc = grams(taps[cue], s)
            Gs[cue] = Gc
            Q[cue] = {l: top_eig(P[l] @ Gc[l] @ P[l], m) for l in Gc}
        out[s] = {"P": P, "Q": Q, "G": Gs}
    # r-vs-k alignment of each cue's raw Grams (top m), per layer: median over heads
    for cue in CUES:
        per = [overlap(top_eig(out["k"]["G"][cue][l], m), top_eig(out["r"]["G"][cue][l], m))
               for l in sorted(out["k"]["G"][cue])]
        diag[cue] = {"rk_top_overlap_median_per_layer": [round(float(x.median()), 4) for x in per]}
    return out, diag


# ------------------------------------------------------------------ arms
def _D(S, N):
    return {i: S[i].double() - N[i].double() for i in range(len(S)) if i % 3 == 1}


def rand_basis(seed, turn, layer, P, rmax):
    """RMAX orthonormal columns spanning range(P), per head (H, N, rmax), nested (column j spans the first j draws).
    Seeded torch.Generator(seed, turn, layer); the same draw for both sources (P differs)."""
    g = torch.Generator().manual_seed(int(seed) * 1_000_003 + int(turn) * 1_009 + int(layer))
    H, N = P.shape[0], P.shape[-1]
    Z = torch.randn(H, N, rmax, generator=g, dtype=torch.float64).to(P.device)
    R, _ = torch.linalg.qr(P @ Z)
    return R


def energy_match(D, Q, R, m=M):
    """Per head: frac_cue = ||D Q|| / ||D||, the smallest m' in m..rmax with ||D R[:, :m']|| / ||D|| >= frac_cue
    (rmax and flagged when none). Returns (frac_cue, frac_rand, m', flagged), each (H,)."""
    nD2 = (D ** 2).sum((1, 2))
    cue2 = ((D @ Q) ** 2).sum((1, 2))
    cum = torch.cumsum(((D @ R) ** 2).sum(1), -1)                  # (H, rmax)
    rmax = R.shape[-1]
    ok = cum[:, m - 1:] >= cue2[:, None] * (1 - 1e-9)
    has = ok.any(-1)
    first = torch.where(has, ok.float().argmax(-1) + m, torch.full_like(has, rmax, dtype=torch.long))
    rand2 = cum.gather(1, (first - 1)[:, None])[:, 0]
    safe = torch.where(nD2 > 0, nD2, torch.ones_like(nD2))
    return (torch.sqrt(cue2 / safe) * (nD2 > 0), torch.sqrt(rand2 / safe) * (nD2 > 0), first, ~has)


def arm_states(S, N, dirs, probe, seed, turn, m=M):
    """{arm: read-time state copy} plus a record (frac per arm, global and per (layer, head); RANDE m'; DECAY c).
    The commit state S and the track N are never written."""
    D = _D(S, N)
    sl = sorted(D)
    nD2 = {i: (D[i] ** 2).sum((1, 2)) for i in sl}
    tot2 = float(sum(x.sum() for x in nD2.values()))
    arms = {"U": [x.clone() for x in S],
            "ALL": [N[i].clone() if i % 3 == 1 else S[i].clone() for i in range(len(S))]}
    rec = {"normD": math.sqrt(tot2), "normD_layer": [round(math.sqrt(float(nD2[i].sum())), 5) for i in sl],
           "frac": {"U": 0.0, "ALL": 1.0}, "frac_head": {}, "rande_m": {}, "rande_flagged": {}}

    def put(name, rem):
        arms[name] = [(S[i].double() - rem[i]).to(S[i].dtype) if i in rem else S[i].clone() for i in range(len(S))]

    for s in SOURCES:
        Q, Qw, P = dirs[s]["Q"][probe], dirs[s]["Q"][WRONG_OF[probe]], dirs[s]["P"]
        rem_c, rem_r, rem_w = {}, {}, {}
        fc, fr, fw, mm, fl = [], [], [], [], []
        cue_tot, rand_tot, wrong_tot = 0.0, 0.0, 0.0
        for i in sl:
            l = i // 3
            q = Q[l].to(D[i].device)
            rem_c[i] = D[i] @ q @ q.transpose(-1, -2)
            rmax = q.shape[1] - FRAME_M
            R = rand_basis(seed, turn, l, P[l].to(D[i].device), rmax)
            f_c, f_r, mp, flag = energy_match(D[i], q, R, m)
            mask = (torch.arange(rmax, device=R.device)[None, :] < mp[:, None]).to(R.dtype)
            Rm = R * mask[:, None, :]
            rem_r[i] = D[i] @ Rm @ Rm.transpose(-1, -2)
            qw = Qw[l].to(D[i].device)
            rem_w[i] = D[i] @ qw @ qw.transpose(-1, -2)
            safe = torch.where(nD2[i] > 0, nD2[i], torch.ones_like(nD2[i]))
            f_w = torch.sqrt(((D[i] @ qw) ** 2).sum((1, 2)) / safe) * (nD2[i] > 0)
            cue_tot += float((rem_c[i] ** 2).sum())
            rand_tot += float((rem_r[i] ** 2).sum())
            wrong_tot += float((rem_w[i] ** 2).sum())
            fc.append([round(float(x), 4) for x in f_c])
            fr.append([round(float(x), 4) for x in f_r])
            fw.append([round(float(x), 4) for x in f_w])
            mm.append([int(x) for x in mp])
            fl.append(int(flag.sum()))
        put(f"CUE8{s}", rem_c)
        put(f"RANDE{s}", rem_r)
        put(f"WRONG{s}", rem_w)
        c = math.sqrt(cue_tot / tot2) if tot2 > 0 else 0.0
        put(f"DECAY{s}", {i: c * D[i] for i in sl})
        g = (lambda x: math.sqrt(x / tot2) if tot2 > 0 else 0.0)   # noqa: E731
        rec["frac"].update({f"CUE8{s}": g(cue_tot), f"RANDE{s}": g(rand_tot), f"WRONG{s}": g(wrong_tot),
                            f"DECAY{s}": c})
        rec["frac_head"].update({f"CUE8{s}": fc, f"RANDE{s}": fr, f"WRONG{s}": fw})
        rec["rande_m"][s] = mm
        rec["rande_flagged"][s] = sum(fl)
        rec[f"decay_c_{s}"] = c
    rec["frac"] = {k: round(v, 5) for k, v in rec["frac"].items()}
    return arms, rec


# ------------------------------------------------------------------ measures
def empty_ids(pipe, V):
    """First tokens that decode to a string starting with a newline, plus END_OF_TEXT (prereg measure E)."""
    tok = getattr(pipe, "tokenizer", None)
    table = getattr(tok, "idx2token", None)
    if table is not None:
        ids = {i for i, b in table.items() if isinstance(b, (bytes, bytearray)) and b.startswith(b"\n") and i < V}
    else:
        ids = {i for i in range(V) if pipe.decode([i]).startswith("\n")}
    return sorted(ids | {END_OF_TEXT})


def cont_lp(b, logits, state, text):
    """Teacher-forced log p (nats) of `text` continuing from (logits, state), through the live cortex."""
    ids = b.cortex.pipe.encode(text)
    lp = float(F.log_softmax(logits.float(), -1)[ids[0]])
    if len(ids) == 1:
        return lp
    if b.cortex.active:   # the live forward IS this plastic cortex: one pass, all positions (P2)
        lg, _, _ = tapped_forward(b, ids[:-1], state)
        lps = F.log_softmax(lg.float(), -1)
        return lp + float(sum(lps[t, ids[t + 1]] for t in range(len(ids) - 1)))
    st = state
    for t in range(len(ids) - 1):
        lg, st = b.cortex.forward([ids[t]], st)
        lp += float(F.log_softmax(lg.float(), -1)[ids[t + 1]])
    return lp


def score(b, X0, probe, E_ids):
    """The measures of one arm state (after any reinstatement) at one probe turn."""
    lg, st = b.cortex.read(cue_text(CUES[probe]), X0)
    lp0 = F.log_softmax(lg.float(), -1)
    out = {"E": float(torch.logsumexp(lp0[torch.tensor(E_ids, device=lp0.device)], 0))}
    if probe in ANS:
        good, bad = ANS[probe]
        out["lp_good"], out["lp_bad"] = cont_lp(b, lg, st, good), cont_lp(b, lg, st, bad)
        out["M"] = out["lp_good"] - out["lp_bad"]
    if probe in ("cat", "sis"):
        out["UV"] = float(lp0[b.cortex.pipe.encode(UV_WORD)[0]])
    if probe == "story":
        lg2, st2 = b.cortex.forward(b.cortex.pipe.encode(STORY_PREFIX), st)
        out["lp_dan_story"] = cont_lp(b, lg2, st2, STORY_WORD)
    return {k: round(v, 5) for k, v in out.items()}


def engagement(b, X0, probe, dirs, m=M):
    """e_r per source: over the receptances that read out the teacher-forced correct answer in U (positions from the
    cue's last token to the answer's second-to-last), per (layer, head) sum_t ||Q^T r_t||^2 / sum_t ||r_t||^2; the
    median over all (layer, head) and per layer. Also the overlap of the cue's k Gram with the r_ans Gram (top m)."""
    if probe not in ANS:
        return None
    enc = b.cortex.pipe.encode
    cue_ids, ans = enc(cue_text(CUES[probe])), enc(ANS[probe][0])
    _, _, tap = tapped_forward(b, cue_ids + ans[:-1], X0)
    out = {}
    Gans = {}
    for s in SOURCES:
        per_layer, allv = [], []
        for l, d in tap:
            r = d["r"][len(cue_ids) - 1:].double()                     # (T, H, N)
            q = dirs[s]["Q"][probe][l].to(r.device)                    # (H, N, m)
            num = ((torch.einsum("thn,hnm->thm", r, q)) ** 2).sum((0, 2))
            den = (r ** 2).sum((0, 2))
            e = num / torch.where(den > 0, den, torch.ones_like(den))
            per_layer.append(round(float(e.median()), 4))
            allv.append(e)
            if s == "k":
                Gans[l] = torch.einsum("thn,thm->hnm", r, r)
        out[f"e_r_{s}"] = round(float(torch.cat(allv).median()), 5)
        out[f"e_r_{s}_per_layer"] = per_layer
    out["chance"] = m / tap[0][1]["r"].shape[-1]
    out["k_vs_rans_overlap_median_per_layer"] = [
        round(float(overlap(top_eig(dirs["k"]["G"][probe][l].to(Gans[l].device), m), top_eig(Gans[l], m)).median()), 4)
        for l in sorted(Gans)]
    return out


def decomposition(b, S0, N0, text=None):
    """prereg section 5: D = S - N after reading the cue on the S track vs D before it, propagated with the S track's
    per-token decay and delta-rule erasure, D <- D diag(w) - (D kk)(kk*a)^T. ||D_res|| / ||D|| per layer, over all cue
    tokens and re-anchored after the first token (layer 0: exact apart from the first-token token-shift term)."""
    ids = b.cortex.pipe.encode(text or cue_text(CUES["cat"]))
    with no_tf32():
        _, Sc, tap = tapped_forward(b, ids, S0)
        _, Nc, _ = tapped_forward(b, ids, N0)
        _, S1, _ = tapped_forward(b, ids[:1], S0)
        _, N1, _ = tapped_forward(b, ids[:1], N0)
    res_all, res_after1, norms = [], [], []
    for l, d in tap:
        i = 3 * l + 1
        Dc = Sc[i].double() - Nc[i].double()

        def prop(D0, t0):
            Dp = D0.clone()
            for t in range(t0, d["w"].shape[0]):
                w, kk, a = d["w"][t].double(), d["kk"][t].double(), d["a"][t].double()
                Dp = Dp * w[:, None, :] - (Dp @ kk[:, :, None]) @ (kk * a)[:, None, :]
            return Dp
        Dp_all = prop(S0[i].double() - N0[i].double(), 0)
        Dp_1 = prop(S1[i].double() - N1[i].double(), 1)
        nc = float(Dc.norm()) or 1.0
        res_all.append(round(float((Dc - Dp_all).norm()) / nc, 6))
        res_after1.append(round(float((Dc - Dp_1).norm()) / nc, 8))
        norms.append(round(float(Dc.norm()), 5))
    return {"res_rel_per_layer": res_all, "res_rel_after_first_token_per_layer": res_after1, "normD_cue": norms,
            "layer0_after_first": res_after1[0], "first_token_term_layer0": round(res_all[0] - res_after1[0], 8)}


# ------------------------------------------------------------------ histories
def parse_transcript(path):
    """{"intact": [turn], "lesion": [turn]} from a banked weekly transcript; turn = {q, reply, recalled, ok}."""
    txt = open(path).read()
    out = {}
    for sec, hdr in (("intact", "\n## intact\n"), ("lesion", "\n## lesion: hippocampus off\n")):
        i = txt.index(hdr)
        j = txt.find("\n## ", i + len(hdr))
        body = txt[i:j if j >= 0 else len(txt)].split("### session 2 (after restart)\n", 1)[1]
        turns = []
        for it in body.split("\n- **you:** "):
            it = it.strip("\n")
            if it.startswith("- **you:** "):
                it = it[len("- **you:** "):]
            if "\n  **brain:** " not in it:
                continue
            q, rest = it.split("\n  **brain:** ", 1)
            k = rest.find(" _[route: ")
            if k >= 0:
                rest = rest[:k]
            rec = None
            k = rest.find(" _(recalled: ")
            if k >= 0:
                rec = rest[k + len(" _(recalled: "):rest.rfind(")_")]
                rest = rest[:k]
            ok = None
            if rest.endswith(" ✅"):
                ok, rest = True, rest[:-2]
            elif rest.endswith(" ❌"):
                ok, rest = False, rest[:-2]
            turns.append({"q": q, "reply": rest, "recalled": rec, "ok": ok})
        if [t["q"] for t in turns] != SESSION_2:
            raise ValueError(f"{path} [{sec}]: session-2 questions do not match the weekly's: {[t['q'] for t in turns]}")
        out[sec] = turns
    return out


def build_tracks(b, turns, hist, upto=max(PROBES)):
    """{t: (S, N)} before session-2 turn t = 1..upto. S: the banked turns committed through the live
    Brain.commit_exchange (H-fix: the turn-2 reply forced to FIX_REPLY). N: Brain._commit_decay's reads exactly."""
    if b.own_decay is not None or b.own_gain is not None or b.arousal_gain is not None or b.fake_think:
        raise ValueError("the OFF histories need own_decay, own_gain, arousal_gain and fake_think off")
    S = [x.clone() for x in b.base]
    N = [x.clone() for x in b.base]
    out = {1: (S, N)}
    for t in range(1, upto):
        q, reply = turns[t - 1]["q"], turns[t - 1]["reply"]
        if hist == "fix" and t == 2:
            reply = FIX_REPLY
        S = b.commit_exchange(q, reply, S)
        _, sn = b.cortex.read(f"User: {q}\n\n{HEAD}", N)
        N = b.cortex.read("\n\n", sn)[1]
        out[t + 1] = (S, N)
    return out


def find_episode(b, text):
    if text is None:
        return None, 0
    hits = [e for e in b.hippocampus.episodes if e.text == text]
    if not hits:
        raise ValueError(f"the transcript's recalled episode is not in the home: {text!r}")
    return hits[0], len(hits)


# ------------------------------------------------------------------ plumbing (in-run)
def thash(st):
    h = hashlib.sha256()
    for x in st:
        h.update(x.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def dir_hash(path):
    h = hashlib.sha256()
    for root, _, files in sorted(os.walk(path)):
        for f in sorted(files):
            p = os.path.join(root, f)
            h.update(os.path.relpath(p, path).encode())
            with open(p, "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()


def check_p1(b):
    """P1: a one-token write from a zero wkv state equals v k^T in [h, value, key] (and not its transpose)."""
    p = b.cortex.plastic
    tok = b.cortex.pipe.encode(" Nova")[:1]
    _, st, tap = tapped_forward(b, tok, p.zero_state())
    err, err_t = [], []
    for l, d in tap:
        vk = d["v"][0].unsqueeze(2) @ d["k"][0].unsqueeze(1)
        S = st[3 * l + 1].float()
        n = float(vk.norm()) or 1.0
        err.append(float((S - vk).norm()) / n)
        err_t.append(float((S - vk.transpose(1, 2)).norm()) / n)
    return {"rel_err_max": max(err), "transpose_rel_err_min": min(err_t), "pass": max(err) <= 1e-4}


def check_p2(b):
    """P2: the tapped PlasticCortex forward's logits equal the live cortex's on a cue (log-softmax max abs diff)."""
    ids = b.cortex.pipe.encode(cue_text(CUES["name"]))
    live, _ = b.cortex.read(cue_text(CUES["name"]), b.base)
    lg, _, _ = tapped_forward(b, ids, b.base)
    d = float((F.log_softmax(live.float(), -1) - F.log_softmax(lg[-1].float(), -1)).abs().max())
    tol = 1e-4 if b.cortex.active else 5e-2   # inactive: package fp16/fp32 kernel vs the plastic fp32 math
    return {"live_path": "plastic" if b.cortex.active else "package", "max_abs_logp_diff": d, "tol": tol,
            "pass": d <= tol}


def check_p3(b, turns, N3):
    """P3: the harness's N after 3 committed turns is bit-equal to Brain(own_decay=1.0)._noown."""
    b.own_decay, b._noown, b._noown_of = 1.0, None, None
    try:
        st = [x.clone() for x in b.base]
        for t in range(3):
            st = b.commit_exchange(turns[t]["q"], turns[t]["reply"], st)
        ref = b._noown
    finally:
        b.own_decay, b._noown, b._noown_of = None, None, None
    eq = all(torch.equal(x, y) for x, y in zip(ref, N3))
    return {"pass": eq}


def check_p4(b, S, N, dirs, seed, E_ids):
    """P4: with D = 0 (no reply committed, turn 1) every arm's next-token logits equal U's bit for bit."""
    arms, _ = arm_states(S, N, dirs, "name", seed, 1)
    ref, _ = b.cortex.read(cue_text(SESSION_2[0]), arms["U"])
    bad = [a for a, X in arms.items() if not torch.equal(b.cortex.read(cue_text(SESSION_2[0]), X)[0], ref)]
    return {"pass": not bad, "differ": bad}


def check_p5(arms, S, N):
    """P5: ALL = N on matrix slots, S on token-shift slots, bit for bit."""
    X = arms["ALL"]
    return all(torch.equal(X[i], N[i] if i % 3 == 1 else S[i]) for i in range(len(S)))


# ------------------------------------------------------------------ one home
def run_home(seed, home_intact, home_lesion, transcript, cortex, brain_kw=None, m=M, decomp=None, work_root=None,
             log=print, smoke=False):
    """All arms, measures and in-run plumbing for one weekly home pair. Returns the per-home record (JSON-ready)."""
    from brain.brain import Brain
    brain_kw = dict(brain_kw or {})
    decomp = (int(seed) in DECOMP_HOMES) if decomp is None else decomp
    banked = parse_transcript(transcript)
    rec = {"seed": int(seed), "prereg": PREREG, "label": "DEV (homes 13-24 selected the defect); EXPLORE; teacher-forced",
           "transcript": transcript, "homes": {"intact": home_intact, "lesion": home_lesion}, "m": m,
           "frame_m": FRAME_M, "arms": list(ARMS), "smoke": bool(smoke), "banked": {}, "plumbing": {}, "diag": {},
           "sections": {}}
    for sec in ("intact", "lesion"):
        rec["banked"][sec] = {"name_ok": banked[sec][1]["ok"],
                              "replies": [t["reply"] for t in banked[sec]],
                              "recalled": [t["recalled"] for t in banked[sec]]}
    work_root = work_root or tempfile.gettempdir()
    E_ids = None
    for sec, home, lesion, modes in (("intact", home_intact, False, ("intact_ep", "intact_noep")),
                                     ("lesion", home_lesion, True, ("lesion",))):
        t0 = time.time()
        before = dir_hash(home)
        work = tempfile.mkdtemp(dir=work_root, prefix=f"mask0_s{seed}_{sec}_")
        cp = os.path.join(work, "h")
        shutil.copytree(home, cp)
        b = Brain(cp, cortex=cortex, **{"sleep_on_restart": False, "lock": False, **brain_kw})
        try:
            if lesion:
                b.set_lesions(hippocampus_off=True)
            assert b.cortex.consolidated_on
            install_tap(b)
            if E_ids is None:
                E_ids = empty_ids(b.cortex.pipe, b.cortex.plastic.z["head.weight"].shape[-1])
                rec["E_ids_n"] = len(E_ids)
            dirs, align = directions(b, m)
            rec["diag"][f"align_{sec}"] = align
            turns = banked[sec]
            pl = {"P1": check_p1(b), "P2": check_p2(b)}
            for hist in HISTS:
                tracks = build_tracks(b, turns, hist)
                if hist == "off":
                    pl["P3"] = check_p3(b, turns, tracks[4][1])
                    pl["P4"] = check_p4(b, *tracks[1], dirs, seed, E_ids)
                for t, probe in PROBES.items():
                    if hist == "fix" and t == 2:
                        continue
                    S, N = tracks[t]
                    hS, hN = thash(S), thash(N)
                    arms, arec = arm_states(S, N, dirs, probe, seed, t, m)
                    pl.setdefault("P5", True)
                    pl["P5"] = pl["P5"] and check_p5(arms, S, N)
                    for mode in modes:
                        ep, nhit = find_episode(b, turns[t - 1]["recalled"]) if mode == "intact_ep" else (None, 0)
                        cell = {"probe": probe, "episode": None if ep is None else ep.text, "episode_hits": nhit,
                                "arm_rec": arec, "arms": {}}
                        u0 = None
                        for a in ARMS:
                            X0 = arms[a] if ep is None else b.hippocampus.reinstate(b.cortex, arms[a], ep)
                            cell["arms"][a] = score(b, X0, probe, E_ids)
                            if a == "U":
                                u0 = X0
                        cell["engagement_U"] = engagement(b, u0, probe, dirs, m)
                        if decomp and hist == "off" and t == 3 and mode == "intact_ep":
                            n0 = N if ep is None else b.hippocampus.reinstate(b.cortex, N, ep)
                            cell["decomposition"] = decomposition(b, u0, n0)
                            pl["P6_layer0_after_first"] = cell["decomposition"]["layer0_after_first"]
                        rec["sections"].setdefault(mode, {}).setdefault(hist, {})[str(t)] = cell
                        if smoke and hist == "off" and t == 2:
                            _smoke_levers(seed, mode, cell, log)
                    pl.setdefault("P7_states", True)
                    pl["P7_states"] = pl["P7_states"] and thash(S) == hS and thash(N) == hN
                log(f"  s{seed} {sec} H-{hist}: " + ", ".join(
                    f"t{t} U M={rec['sections'][modes[0]][hist][str(t)]['arms']['U'].get('M', 'na')}"
                    for t in PROBES if str(t) in rec["sections"][modes[0]][hist]) + f" ({time.time() - t0:.0f}s)")
        finally:
            b.release()
            del b
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            shutil.rmtree(work, ignore_errors=True)
        pl["P7_home"] = dir_hash(home) == before
        rec["plumbing"][sec] = pl
    rec["plumbing_pass"] = plumbing_ok(rec["plumbing"])
    return rec


P6_TOL = 1e-4


def plumbing_ok(plumbing):
    """The whole-run flag: every in-run check (P1-P5, P7) passes and P6 (layer-0 decomposition, when run) <= P6_TOL."""
    ok = all(v["pass"] if isinstance(v, dict) else bool(v) for p in plumbing.values()
             for k, v in p.items() if k != "P6_layer0_after_first")
    p6 = [p["P6_layer0_after_first"] for p in plumbing.values() if "P6_layer0_after_first" in p]
    return bool(ok and all(x <= P6_TOL for x in p6))


def _smoke_levers(seed, mode, cell, log):
    """Smoke: show with tools.lab that the CUE8 arms change the t2 name margin they are meant to change (no inert arm)."""
    from tools.lab import before_after, lever
    for s in SOURCES:
        cur = {"arm": "U"}
        before_after(f"s{seed} {mode} t2 M_name U->CUE8{s}", lambda: cell["arms"][cur["arm"]]["M"],
                     lambda: cur.update(arm=f"CUE8{s}"))
        lever(f"M_name CUE8{s}", cell["arms"]["U"]["M"], cell["arms"][f"CUE8{s}"]["M"], required=True,
              continuous=cell["arm_rec"]["frac"][f"CUE8{s}"])
    for a in ARMS[1:]:
        lever(f"M_name {a}", cell["arms"]["U"]["M"], cell["arms"][a]["M"], required=True)


def _git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:   # noqa: BLE001
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, required=True, help="weekly home / seed (13..24)")
    ap.add_argument("--homes-root", default="_scratch/selfbnd")
    ap.add_argument("--home-fmt", default="h{seed}_off")
    ap.add_argument("--transcript-fmt", default="brain/eval/transcripts/2026-12-08-1.5b-cuda-s{seed}-off.md")
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cuda-precision", default="fp16", help="as the weekly (Cortex default)")
    ap.add_argument("--m", type=int, default=M, help="mask rank (8; the one AMBIGUOUS pass: 16)")
    ap.add_argument("--decomp", default="auto", choices=("auto", "on", "off"))
    ap.add_argument("--work-root", default="_scratch/mask0/work", help="disk copies of the homes (not /tmp: RAM)")
    ap.add_argument("--smoke", action="store_true", help="tools.lab lever checks on the t2 cells (raises if inert)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from brain.cortex import Cortex, resolve_model
    t0 = time.time()
    cx = Cortex(model_path=resolve_model(a.model), device=a.device, cuda_precision=a.cuda_precision)
    root = os.path.join(a.homes_root, a.home_fmt.format(seed=a.seed))
    os.makedirs(a.work_root, exist_ok=True)
    rec = run_home(a.seed, os.path.join(root, "_weekly_intact"), os.path.join(root, "_weekly_lesion"),
                   a.transcript_fmt.format(seed=a.seed), cx, brain_kw={"sleep_seed": a.seed}, m=a.m,
                   decomp=None if a.decomp == "auto" else a.decomp == "on", work_root=a.work_root, smoke=a.smoke)
    rec.update({"device": a.device, "strategy": cx.strategy, "model": cx.model_name, "commit": _git_head(),
                "date": datetime.date.today().isoformat(), "seconds": round(time.time() - t0, 1)})
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out + ".tmp", "w") as fh:
        json.dump(rec, fh)
    os.replace(a.out + ".tmp", a.out)
    print(f"wrote {a.out}; plumbing_pass={rec['plumbing_pass']}; {rec['seconds']}s")
    return rec


if __name__ == "__main__":
    main()
