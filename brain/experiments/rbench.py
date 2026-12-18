# Capability: Memory selection (pattern completion and separation)
# Record: brain/research/2026-12-17-next-step-decision.md (Results: the oracle right-episode recall lifts life_weekly R 9 -> 12
#   and updates 0-1 -> 3-6/6; the shipped recall picks the right episode 25%; eix u_ex 69% with lived-stream centring; tix /
#   tixr with stored-episode centring collapse to 0.75-0.80 for every episode, STOP); brain/experiments/eix_s0.py,
#   brain/experiments/lw_probe.py (TixIndex), brain/hippocampus.py (recall), brain/dg_separation.py
# Expected-fail: most candidates will miss the fixed bars (TOP1 >= 0.85, U-NEW >= 4/6, SIB-ERR <= 0.10 on four trunks): updates
#   tie on representation scores (tix), and prediction scorers carry the null-trace parity of RMR B*. A miss is a verdict on
#   that scorer (method), not on episode choice: the oracle ceiling (R 12) stands.
"""rbench: an offline retrieval bench. Report-only: no Brain switch, no default, no brain/*.py core edit.

Two stages.
  dump  (GPU, one job): per trunk, open a disk COPY at the day-3 probe clock (the source is hashed before and after and never
        written) and save brain/experiments/results/rbench/<name>.pt with everything the registered scorers read:
        the stored episodes (text, created, last_used, strength, uses, permanent, silent, source, effective strength at the
        probe clock), their stored matrix deltas (fp16) and keys; the bench questions (life_weekly.questions via
        lw_probe.build_inputs, kinds R-direct / R-reworded / dup-untold / never / identity; the superseded items' own
        questions are verbatim the update questions, so no extra "old" rows exist); the heard stream (the life transcript's
        lived days 1-2, 'User: <heard>\\n\\n' and '<asst> <said>\\n\\n' tokenised separately, segment and day ids kept);
        token rows (k_in and the residual after the block) at REP_LAYERS for every episode, heard-only episode line, cue and
        lived text, adapters OFF and ON, from base_state; the time-mix receptance r at every layer for cues and lived
        question turns (+ the heard-stream mean of r); per-token log-probs of every cue from base, base + g*mean delta
        (all stored, and candidates only), base + g*delta_e for every episode, g in GAINS (D1 / RQS / predLift); the
        SLOT matrices (16 greedy tokens from the candidate-mean recollection on the live cortex; per state per answer
        position: entropy, log p of the prefix token, top-128, leftover mass; the exact inter-memory JS per position, k*,
        and the full fp16 log-softmax at k*); each episode read after the cue (ANTICIPATION, predLift reverse) and from
        base; the D3 reader matrix (every episode read under every other episode's reinstatement, top-16 per position)
        with the exact expectation violation EV(i->j); each episode's heard line alone read after the cue and from
        base (predLift's reverse term Br, on the heard line as specified; ANTICIPATION reads the whole telling); write-vs-write cosines of each cue's own delta with every centred
        episode delta per layer and head; the shipped recall's choice (Hippocampus.recall exactly as Brain._speak_turn
        calls it, FREEZE_USE as the probe sets it, episode scalars and last_fetch restored) and Hippocampus.best.
        Labels (scoring only) go to <name>.labels.json: per question the catalog source episode (the NEW telling for
        updates: the last matching episode, as lw_probe's oracle), the old telling, the siblings (aew_s0.siblings).
  score (CPU): load the dumps one at a time, run every registered scorer, tune each scorer's fixed parameter grid on the
        DEV trunks (s43, s44, s100, s101) by DEV_J, and report per trunk and pooled: TOP1 (R rows), U-NEW (update rows
        whose new telling is the choice), SIB-ERR, OLD-ERR, NEVER-FETCH (never-told rows that fire, for scorers with a
        refusal rule), the per-question score spread, and the fixed bars (bars_verdict) on the JUDGE trunks.

Conditions: "off" = the PlasticCortex with adapters off (the pretrained network, fp32), "on" = adapters on (exactly
LiveCortex.forward when the slept cortex is active: the cortex as the trunk speaks). Deviation, stated: MEMX's "raw" read
is the fp32 PlasticCortex with adapters off, not the fp16 rwkv package forward of Brain.raw_cortex.
Heard-stream size, stated: S1 expected about 4k heard rows; the lived transcripts hold 19 turns (days 1-2), a few hundred
to about a thousand rows against d = 2048, so Sigma_H is rank-deficient and S1's 'full' whitening is dominated by the
LAM = 0.1 shrinkage. The report prints the heard-row count per trunk. If no DEV trunk is scored, parameters are tuned on
the judge trunks and every bars verdict carries "(tuned on judge)" (bars_verdict tuned_on_dev=False): not a pass.

    python -m brain.experiments.rbench --stage dump --trunks s42,s102,ss1_s42,ss1_s102,s43,s44,s100,s101 \
        --model 1.5b --device cuda --out-dir brain/experiments/results/rbench
    python -m brain.experiments.rbench --stage score --out-dir brain/experiments/results/rbench
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import time

import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DEFAULT = "brain/experiments/results/rbench"
WORK_DEFAULT = os.path.join(REPO, "_scratch_rbench", "work")
VERSION = 1

# ---------------------------------------------------------------- fixed before data
REP_LAYERS = (2, 4, 6, 8, 10, 12, 16, 20, 23)
A_LAYERS = (2, 4, 6, 8)
TIX_LAYER = 6
GAINS = (1.0, 4.0)            # 4.0 = Hippocampus.GAIN (checked at dump)
CONDS = ("off", "on")
K_SLOT = 16
TOPK_SLOT, TOPK_D3, NV_TOP = 128, 16, 16
R_KINDS = ("R-direct", "R-reworded")
NEVER_KINDS = ("dup-untold", "never")
BENCH_KINDS = R_KINDS + NEVER_KINDS + ("identity",)
DEV = ("s43", "s44", "s100", "s101")
JUDGE = ("s42", "s102", "ss1_s42", "ss1_s102")
TRUNKS_DEFAULT = JUDGE + DEV
BARS = {"TOP1": 0.85, "U_NEW": 4, "SIB_ERR": 0.10}
# S1-S3 decision rule D grid (fixed on DEV)
Z0S, KAPS = (2.0, 3.0, 4.0), (0.5, 1.0, 2.0)
LAM = 0.1                     # S1 covariance shrinkage
THETAS = (0.4, 0.5, 0.6)      # S4 CSV
NULL_Q = 0.95                 # S4 CSV heard-null percentile
A_TAU, A_FIRE, A_MARGIN = 0.02, 2.0, 0.5
B_FIRE = 1.0
C_OV, C_TCM_DECAY = 0.6, 0.7
DG_E, DG_FRAC, DG_FAN, DG_SEED = 4096, 0.05, 64, 42
DG_FLOOR, DG_FIRE, DG_NOVEL, DG_RESCUE = 0.05, 0.10, 0.25, 0.5
ANT_SKIP, ANT_FIRE, ANT_MARGIN = 3, 1.0, 0.25
SLOT_SHARPEN = 0.5
COMP_P, COMP_EV = 0.2, 1.0
LOG2 = math.log(2.0)
TIX_FLOOR = 0.791889101266861   # lw_probe.TIX_FLOOR (pinned by a test)
UNIVERSAL_COS = 0.999


def DEV_J(m: dict) -> float:
    """The dev objective every tuned parameter is chosen by (fixed before data): TOP1 + U-NEW share - SIB-ERR -
    0.5 * NEVER-FETCH (NEVER-FETCH counts only for scorers with a refusal rule). Missing values count 0."""
    v = lambda k: m.get(k) or 0.0   # noqa: E731
    un = (m["U_NEW"] / m["U_n"]) if m.get("U_n") else 0.0
    return v("TOP1") + un - v("SIB_ERR") - 0.5 * v("NEVER_FETCH")


def bars_verdict(per_trunk: dict, judge=JUDGE, tuned_on_dev: bool = True) -> dict:
    """Fixed bars for a candidate to go back to lw_probe (pure; fixed 2026-12-17 before data): on EVERY judge trunk
    (s42, s102, ss1_s42, ss1_s102) TOP1 >= 0.85, U-NEW >= 4 (of 6) and SIB-ERR <= 0.10. per_trunk {name: metrics}.
    tuned_on_dev=False (parameters were tuned on the judge trunks because no dev trunk was scored) marks the verdict
    "PASS(tuned on judge)" / "FAIL(tuned on judge)": a train-on-test read that does not count as a pass.
    -> {"verdict": PASS | FAIL | INCOMPLETE [+ "(tuned on judge)"], "checks", "failed"}."""
    miss = [t for t in judge if t not in per_trunk]
    if miss:
        return {"verdict": "INCOMPLETE" if tuned_on_dev else "INCOMPLETE(tuned on judge)", "missing": miss, "checks": {},
                "failed": {}}
    checks, failed = {}, {}
    for t in judge:
        m = per_trunk[t]
        c = {"TOP1": m.get("TOP1") is not None and m["TOP1"] >= BARS["TOP1"] - 1e-12,
             "U_NEW": m.get("U_NEW") is not None and m["U_NEW"] >= BARS["U_NEW"],
             "SIB_ERR": m.get("SIB_ERR") is not None and m["SIB_ERR"] <= BARS["SIB_ERR"] + 1e-12}
        checks[t] = c
        bad = [k for k, ok in c.items() if not ok]
        if bad:
            failed[t] = bad
    v = "FAIL" if failed else "PASS"
    return {"verdict": v if tuned_on_dev else f"{v}(tuned on judge)", "checks": checks, "failed": failed}


# ================================================================ trunks and labels
def trunk_spec(name: str, root: str | None = None) -> dict:
    """'s42' -> _lw_s42/trunk + the 12-18 life transcript; 'ss1_s42' -> _lw_ss1_s42/trunk + the 12-17 ss1 transcript."""
    root = root or os.path.join(REPO, "brain_data")
    if name.startswith("ss1_s"):
        seed = int(name[5:])
        return {"name": name, "seed": seed, "trunk": os.path.join(root, f"_lw_ss1_s{seed}", "trunk"),
                "transcript": os.path.join(REPO, f"brain/eval/transcripts/2026-12-17-lw-ss1-s{seed}.json")}
    if name.startswith("s"):
        seed = int(name[1:])
        return {"name": name, "seed": seed, "trunk": os.path.join(root, f"_lw_s{seed}", "trunk"),
                "transcript": os.path.join(REPO, f"brain/eval/transcripts/2026-12-18-lw-s{seed}.json")}
    raise ValueError(f"trunk name {name!r}: expected s<seed> or ss1_s<seed>")


def seed_of(name: str) -> int:
    return int(name.split("_s")[-1]) if "_s" in name else int(name[1:])


def lived_of(path: str, seed: int) -> tuple:
    """(rows [(day, heard, said)] of lived days 1-2, brain_kw) from a life_weekly JSON."""
    with open(path) as fh:
        d = json.load(fh)
    if d.get("seed") is not None and int(d["seed"]) != int(seed):
        raise ValueError(f"{path}: a life of seed {d['seed']}, not {seed}")
    rows = [(int(day["day"]), r["you"], r["brain"]) for day in d.get("lived", []) if day.get("day") in (1, 2)
            for r in day["rows"]]
    if not rows:
        raise ValueError(f"{path}: no lived day-1/2 rows")
    return rows, dict(d.get("brain_kw") or {"sleep_seed": seed})


def bench_questions(seed: int, split: str = "dev") -> list:
    """life_weekly's day-3 questions (lw_probe.build_inputs, run()'s order), the bench kinds only."""
    from brain.experiments import lw_probe as P
    qs = P.build_inputs(seed, split)["qs"]
    return [{"qid": q["qid"], "kind": q["kind"], "wall": q.get("wall"), "item": q.get("item"), "text": q["text"]}
            for q in qs if q["kind"] in BENCH_KINDS]


def build_labels(seed: int, ep_texts: list, split: str = "dev") -> list:
    """Per bench question (scoring only, never read by a scorer): src = the catalog source episode (the last matching
    episode: the NEW telling for updates, as lw_probe.oracle_recall), old = the update's old telling, sibs = episodes of
    the item's told siblings (aew_s0.siblings: same frame family, not the update pair)."""
    from brain.eval import life
    from brain.experiments import aew_s0 as A
    from brain.experiments import lw_probe as P
    inp = P.build_inputs(seed, split)
    cat = inp["cat"]
    w = A.build_world(seed, split)

    def match(iid):
        it = cat.get(iid)
        return [] if it is None else [i for i, t in enumerate(ep_texts) if life.episode_is_source(it, t)]
    out = []
    for q in bench_questions(seed, split):
        lab = {"qid": q["qid"], "kind": q["kind"], "wall": q["wall"], "item": q["item"], "text": q["text"],
               "src": None, "old": None, "sibs": [], "told": q["kind"] in R_KINDS, "never": q["kind"] in NEVER_KINDS}
        if lab["told"] or q["kind"] == "identity":
            m = match(q["item"])
            lab["src"] = m[-1] if m else None
            lab["n_src"] = len(m)
        if lab["told"] and q["wall"] == "update":
            u = cat[q["item"]]
            om = [i for i in match(u.old_item or f"{q['item']}:old") if i != lab["src"]]
            lab["old"] = om[-1] if om else None
        if lab["told"]:
            sib = {j for y in A.siblings(w, q["item"]) for j in match(y)}
            lab["sibs"] = sorted(sib - {lab["src"], lab["old"]})
        out.append(lab)
    return out


# ================================================================ taps (instance level, removed on exit)
class ResTap:
    """The residual stream after block l (the input of block l+1's ln1, or of ln_out after the last block), recorded by
    wrapping brain.plastic_cortex.F for one forward. The forward's output is unchanged."""

    def __init__(self, plastic, layers):
        z, L = plastic.z, plastic.L
        self.map = {}
        for l in layers:
            w = z[f"blocks.{l + 1}.ln1.weight"] if l + 1 < L else z["ln_out.weight"]
            self.map[id(w)] = int(l)
        self.rows = {}

    def __enter__(self):
        import brain.plastic_cortex as PC
        self._mod, self._F, tap = PC, PC.F, self

        class _Proxy:
            def __getattr__(self, n):
                return getattr(tap._F, n)

            def layer_norm(self, x, shape, weight=None, bias=None, eps=1e-5):
                l = tap.map.get(id(weight))
                if l is not None:
                    tap.rows[l] = x.detach().float().cpu()
                return tap._F.layer_norm(x, shape, weight=weight, bias=bias, eps=eps)
        PC.F = _Proxy()
        return self

    def __exit__(self, *exc):
        self._mod.F = self._F
        return False


class Reader:
    """No-grad forwards of one PlasticCortex with adapters off/on, from states cast to its dtype and device."""

    def __init__(self, plastic):
        self.p = plastic
        self.dt = plastic.z["emb.weight"].dtype
        self.dev = plastic.z["emb.weight"].device

    def cast(self, state):
        return [s.to(self.dev, self.dt) if s.dtype.is_floating_point else s.to(self.dev) for s in state]

    def fwd(self, ids, state, on: bool):
        was = self.p.enabled
        self.p.enabled = bool(on)
        try:
            with torch.no_grad():
                logits, st = self.p(list(ids), state)
        finally:
            self.p.enabled = was
        return logits, st


def add_delta(state, delta, g: float):
    """Cortex.add_delta (the hippocampus's reinstatement) on cast states."""
    st = [x.clone() for x in state]
    for i, d in enumerate(delta):
        if d is not None:
            st[i] = st[i] + g * d.to(st[i].device, st[i].dtype)
    return st


def lsm(logits):
    return torch.log_softmax(logits.float(), -1)


def tok_lp(L, ids, first=None) -> torch.Tensor:
    """(T,) log p of each realised token: entry t = log p(ids[t] | ids[<t]) from L[t-1]; entry 0 from `first` (the
    previous text's last log-softmax) or NaN."""
    T = len(ids)
    out = torch.full((T,), float("nan"))
    if T > 1:
        idx = torch.tensor(ids[1:], device=L.device)[:, None]
        out[1:] = L[:-1].gather(1, idx)[:, 0].float().cpu()
    if first is not None and T:
        out[0] = float(first[ids[0]])
    return out


# ================================================================ dump (one trunk)
def _hash(path):
    from brain.experiments.lw_probe import tree_hash
    return tree_hash(path)


def shipped_choices(b, questions: list) -> list:
    """Hippocampus.recall exactly as Brain._speak_turn calls it (FREEZE_USE as the life_weekly probe sets it, so the
    gated path's last_fetch reset applies), plus Hippocampus.best; every episode scalar and last_fetch put back."""
    h = b.hippocampus
    out = []
    for q in questions:
        t = q["text"]
        snap = [(e.uses, e.strength, e.last_used) for e in h.episodes]
        lf = getattr(h, "last_fetch", None)
        skip = tuple(i for i, e in enumerate(h.episodes) if e.permanent) if b.recall_skip_permanent else ()
        if h.USE_GATE is not None or h.FREEZE_USE or h.RANK_ON_RAW:
            h.last_fetch = None
        ep, sim = h.recall(b.cortex, b.base, t, question=t.endswith("?"), exclude=skip)
        fetch = getattr(h, "last_fetch", None)
        fep, fs = h.best(b.cortex, b.base, t, exclude=skip)
        for e, (u, s, lu) in zip(h.episodes, snap):
            e.uses, e.strength, e.last_used = u, s, lu
        h.last_fetch = lf
        idx = next((i for i, e in enumerate(h.episodes) if e is ep), None)
        fidx = next((i for i, e in enumerate(h.episodes) if e is fep), None)
        out.append({"recalled": idx, "sim": float(sim), "forced": fidx, "forced_score": float(fs),
                    "fetch": None if fetch is None else {k: (float(v) if isinstance(v, float) else v)
                                                         for k, v in fetch.items()}})
    return out


def dump_brain(b, questions: list, lived: list, rep_layers=None, a_layers=None, conds=CONDS, gains=GAINS,
               K: int = K_SLOT, log=print) -> dict:
    """Everything the scorers need from one opened Brain (see the module doc). Pure read: the Brain's episodes and
    scalars are put back; nothing is stored."""
    from brain import clock
    from brain.experiments.eix_s0 import KinTap
    h = b.hippocampus
    h.FREEZE_USE = True
    now = clock.now()
    p = b._plastic()
    pipe = b.raw_cortex.pipe
    R = Reader(p)
    L, H, N, C = p.L, p.H, p.N, p.C
    rep_layers = [l for l in (rep_layers or REP_LAYERS) if l < L] or list(range(L))
    a_layers = [l for l in (a_layers or A_LAYERS) if l in rep_layers] or list(rep_layers)
    G = float(h.GAIN)
    gains = tuple(sorted(set(float(g) for g in gains) | {G}))
    asst = getattr(b, "_asst", "Assistant:")
    eps = h.episodes
    E = len(eps)
    cand = [i for i, e in enumerate(eps) if not e.permanent]
    t0 = time.time()
    d = {"version": VERSION, "meta": {"now": now, "gain": G, "gains": list(gains), "asst": asst, "rep_layers": rep_layers,
                                      "a_layers": a_layers, "conds": list(conds), "L": L, "H": H, "N": N, "C": C, "K": K,
                                      "abstain": bool(getattr(b, "abstain", False)),
                                      "recall_skip_permanent": bool(b.recall_skip_permanent),
                                      "cortex_active": bool(getattr(b.cortex, "active", False)),
                                      "vocab": int(p.z["head.weight"].shape[1])}}
    d["episodes"] = [{"idx": i, "text": e.text, "created": float(e.created), "last_used": float(e.last_used),
                      "strength": float(e.strength), "uses": int(e.uses), "permanent": bool(e.permanent),
                      "silent": bool(getattr(e, "silent", False)), "source": getattr(e, "source", "other"),
                      "eff_strength": float(h.effective_strength(e, now))} for i, e in enumerate(eps)]
    d["questions"] = [dict(q) for q in questions]
    d["shipped"] = shipped_choices(b, questions)
    # stored matrix deltas and keys
    d["deltas"] = torch.stack([torch.stack([e.delta[3 * l + 1].half().cpu() for l in range(L)]) for e in eps])
    d["keys"] = torch.stack([e.key.float().cpu().flatten() for e in eps])
    # ---------------- texts
    ep_ids = [list(pipe.encode(f"{e.text}\n\n")) for e in eps]
    texts = {f"ep:{i}": ep_ids[i] for i in range(E)}
    for i, e in enumerate(eps):
        hd = e.text.split("\n\n")[0]
        if hd != e.text:
            texts[f"eph:{i}"] = list(pipe.encode(f"{hd}\n\n"))
    q_short = [list(pipe.encode(f"User: {q['text']}\n\n")) for q in questions]
    q_long = [list(pipe.encode(f"User: {q['text']}\n\n{asst}")) for q in questions]
    for n, ids in enumerate(q_short):
        texts[f"q:{n}"] = ids
    lv = []
    for k, (day, you, said) in enumerate(lived):
        ih = list(pipe.encode(f"User: {you}\n\n"))
        isd = list(pipe.encode(f"{asst} {said.strip()}\n\n"))
        texts[f"lv:{k}"] = ih + isd
        lv.append({"day": day, "you": you, "said": said, "n_h": len(ih), "n_s": len(isd),
                   "question": you.strip().endswith("?")})
    d["lived"] = lv
    d["ids"] = texts
    d["cue"] = {"short": q_short, "long": q_long, "n_pre": len(pipe.encode("User:")),
                "prefix_ok": [ql[:len(qs)] == qs for qs, ql in zip(q_short, q_long)]}
    base = R.cast(b.base)
    # ---------------- representation pass (k_in, residual, r) per condition
    keys = list(texts)
    off, pos = {}, 0
    for kk in keys:
        off[kk] = (pos, pos + len(texts[kk]))
        pos += len(texts[kk])
    d["offsets"] = off
    rkeys = [kk for kk in keys if kk.startswith("q:")] + [f"lv:{k}" for k, x in enumerate(lv) if x["question"]]
    roff, rp = {}, 0
    for kk in rkeys:
        n_r = lv[int(kk[3:])]["n_h"] if kk.startswith("lv:") else len(texts[kk])
        roff[kk] = (rp, rp + n_r)
        rp += n_r
    d["rep"], d["r"], d["heard_lp"] = {}, {}, {}
    for cond in conds:
        on = cond == "on"
        kin = {l: [] for l in rep_layers}
        res = {l: [] for l in rep_layers}
        rrows = []
        rsum, rn = torch.zeros(L, C), 0
        hlp = []
        for kk in keys:
            ids = texts[kk]
            p.r_tap = []
            try:
                with KinTap(p, rep_layers) as kt, ResTap(p, rep_layers) as rt:
                    lg, _ = R.fwd(ids, base, on)
            finally:
                rtap = p.r_tap
                del p.r_tap
            for l in rep_layers:
                kin[l].append(kt.rows[l].half())
                res[l].append(rt.rows[l].half())
            if kk.startswith("q:") or kk.startswith("lv:"):
                rr = torch.stack([x.reshape(x.shape[0], -1).float().cpu() for _, x in sorted(rtap, key=lambda t: t[0])])
                if kk.startswith("lv:"):
                    rsum += rr.sum(1)
                    rn += rr.shape[1]
                    hlp.append(tok_lp(lsm(lg), ids))
                if kk in roff:
                    a, bnd = roff[kk]
                    rrows.append(rr[:, :bnd - a].half())
        d["rep"][cond] = {"kin": {l: torch.cat(kin[l]) for l in rep_layers},
                          "res": {l: torch.cat(res[l]) for l in rep_layers}}
        d["r"][cond] = {"rows": torch.cat(rrows, 1) if rrows else torch.zeros(L, 0, C).half(), "offsets": roff,
                        "heard_mean": rsum / max(rn, 1), "heard_n": rn}
        d["heard_lp"][cond] = hlp
        log(f"[rbench] rep {cond}: {pos} rows, {time.time() - t0:.0f} s")
    # ---------------- states
    dl = [[None if x is None else x.float() for x in e.delta] for e in eps]

    def mean_delta(idx):
        if not idx:
            return [None] * len(dl[0])
        return [None if dl[idx[0]][s] is None else torch.stack([dl[i][s] for i in idx]).mean(0) for s in range(len(dl[0]))]
    m_all, m_c = mean_delta(list(range(E))), mean_delta(cand)
    S = {"null": base}
    for g in gains:
        S[f"mean_all@{g}"] = add_delta(base, m_all, g)
        S[f"mean_C@{g}"] = add_delta(base, m_c, g)
        for i in range(E):
            S[f"e{i}@{g}"] = add_delta(base, eps[i].delta, g)
    slot_names = ["null", "mix"] + [f"e{i}" for i in range(E)]
    slot_state = {"null": "null", "mix": f"mean_C@{G}", **{f"e{i}": f"e{i}@{G}" for i in range(E)}}
    cand_pos = [slot_names.index(f"e{i}") for i in cand]
    V = d["meta"]["vocab"]
    tk = min(TOPK_SLOT, V)
    # centred, per-head-normalised episode deltas per layer (write-vs-write control)
    dev = R.dev
    Dc = []
    for l in range(L):
        X = d["deltas"][:, l].float()
        X = X - X.mean(0, keepdim=True)
        Dc.append(F.normalize(X.reshape(E, H, -1), dim=-1).to(dev))
    mE = [d["deltas"][:, l].float().mean(0).to(dev) for l in range(L)]
    d["cue_lp"], d["cue_lp_s"], d["slot"], d["ant"], d["ant_null"], d["wvw"] = {}, {}, {"pi": []}, {}, {}, {}
    d["ant_h"], d["ant_h_null"] = {}, {}
    # predLift's reverse term reads the episode's HEARD line (the hippocampus's key_text), not the whole telling
    hd_ids = [texts.get(f"eph:{i}", ep_ids[i]) for i in range(E)]
    hd_same = [f"eph:{i}" not in texts for i in range(E)]
    # SLOT prefix: K greedy tokens from the candidate-mean recollection, live cortex (adapters on)
    for n in range(len(questions)):
        lg, st = R.fwd(q_long[n], S[f"mean_C@{G}"], True)
        last, toks = lg[-1], []
        for _ in range(K):
            t = int(torch.argmax(last))
            toks.append(t)
            lg1, st = R.fwd([t], st, True)
            last = lg1[-1]
        d["slot"]["pi"].append(toks)
    d["slot"]["names"] = slot_names
    for cond in conds:
        on = cond == "on"
        cl = {k: [] for k in S}
        cls_ = {k: [] for k in S}
        slot_q, ant_q, anth_q, wvw_q = [], [], [], []
        for n in range(len(questions)):
            ql, qs_ = q_long[n], q_short[n]
            pre_ok = d["cue"]["prefix_ok"][n]
            seq = ql + d["slot"]["pi"][n]
            full = {}
            for name in S:
                is_slot = name in slot_state.values()
                lg, _ = R.fwd(seq if is_slot else ql, S[name], on)
                Lq = lsm(lg)
                lp_long = tok_lp(Lq[:len(ql)], ql)
                cl[name].append(lp_long)
                if pre_ok:
                    cls_[name].append(lp_long[:len(qs_)].clone())
                else:
                    lgs, _ = R.fwd(qs_, S[name], on)
                    cls_[name].append(tok_lp(lsm(lgs), qs_))
                if is_slot:
                    full[name] = Lq[len(ql) - 1: len(ql) + K]          # (K+1, V) answer positions
            Fq = torch.stack([full[slot_state[s]] for s in slot_names])  # (S, K+1, V)
            P = Fq.exp()
            Hs = -(P * Fq).sum(-1)                                        # (S, K+1)
            if cand_pos:
                pbar = P[cand_pos].mean(0)
                Hbar = -(pbar * pbar.clamp_min(1e-30).log()).sum(-1)
                js = Hbar - Hs[cand_pos].mean(0)
            else:
                js = torch.zeros(K + 1, device=Fq.device)
            ks = int(torch.argmax(js))
            pi = d["slot"]["pi"][n]
            lp_pi = torch.stack([Fq[:, k, pi[k]] for k in range(K)], 1) if K else torch.zeros(len(slot_names), 0)
            top = Fq.topk(tk, dim=-1)
            slot_q.append({"H": Hs.float().cpu(), "lp_pi": lp_pi.float().cpu(), "top_ids": top.indices.int().cpu(),
                           "top_lp": top.values.half().cpu(), "left": (1 - top.values.exp().sum(-1)).clamp_min(0).float().cpu(),
                           "js": js.float().cpu(), "kstar": ks, "full": Fq[:, ks].half().cpu()})
            del Fq, P, full
            # ANTICIPATION: each episode read after the cue (no reinstatement); the cue's own delta (write-vs-write)
            lg, s_q = R.fwd(qs_, base, on)
            first = lsm(lg[-1])
            row = []
            for i in range(E):
                lge, _ = R.fwd(ep_ids[i], s_q, on)
                row.append(tok_lp(lsm(lge), ep_ids[i], first=first))
            ant_q.append(row)
            hrow = []
            for i in range(E):
                if hd_same[i]:
                    hrow.append(row[i])
                    continue
                lgh, _ = R.fwd(hd_ids[i], s_q, on)
                hrow.append(tok_lp(lsm(lgh), hd_ids[i], first=first))
            anth_q.append(hrow)
            w = torch.zeros(E, L, H)
            for l in range(L):
                dq = (s_q[3 * l + 1].float() - base[3 * l + 1].float()) - mE[l]
                dq = F.normalize(dq.reshape(H, -1), dim=-1)
                w[:, l] = (Dc[l] * dq[None]).sum(-1).cpu()
            wvw_q.append(w)
            if n % 5 == 0:
                log(f"[rbench] {cond} q {n + 1}/{len(questions)} {time.time() - t0:.0f} s")
        d["cue_lp"][cond], d["cue_lp_s"][cond] = cl, cls_
        d["slot"][cond] = slot_q
        d["ant"][cond] = ant_q
        d["ant_h"][cond] = anth_q
        d["wvw"][cond] = torch.stack(wvw_q) if wvw_q else torch.zeros(0, E, L, H)
        # D3: the null row (each episode from base) and every episode read under every other's reinstatement
        null_L, nrow, ntop = {}, [], []
        for j in range(E):
            lg, _ = R.fwd(ep_ids[j], base, on)
            null_L[j] = lsm(lg)
            nrow.append(tok_lp(null_L[j], ep_ids[j]))
            t16 = null_L[j][:-1].topk(min(TOPK_D3, V), -1)
            ntop.append((t16.indices.int().cpu(), t16.values.half().cpu()))
        d["ant_null"][cond] = nrow
        hnull = []
        for i in range(E):
            if hd_same[i]:
                hnull.append(nrow[i])
                continue
            lgh, _ = R.fwd(hd_ids[i], base, on)
            hnull.append(tok_lp(lsm(lgh), hd_ids[i]))
        d["ant_h_null"][cond] = hnull
        d3lp = [[None] * E for _ in range(E)]
        d3top = [[None] * E for _ in range(E)]
        ev = torch.full((E, E), float("nan"))
        for i in range(E):
            for j in range(E):
                if i == j:
                    continue
                lg, _ = R.fwd(ep_ids[j], S[f"e{i}@{G}"], on)
                Lj = lsm(lg)
                d3lp[i][j] = tok_lp(Lj, ep_ids[j])
                t16 = Lj[:-1].topk(min(TOPK_D3, V), -1)
                d3top[i][j] = (t16.indices.int().cpu(), t16.values.half().cpu())
                if len(ep_ids[j]) > 1:
                    v = Lj[:-1].argmax(-1)
                    y = torch.tensor(ep_ids[j][1:], device=v.device)
                    val = Lj[:-1].gather(1, v[:, None])[:, 0] - null_L[j][:-1].gather(1, v[:, None])[:, 0]
                    mism = v != y
                    if bool(mism.any()):
                        ev[i, j] = float(val[mism].max())
        d["d3"] = d.get("d3", {})
        d["d3"][cond] = {"lp": d3lp, "top": d3top, "null_top": ntop, "ev": ev}
        del null_L
        log(f"[rbench] {cond} done {time.time() - t0:.0f} s")
    d["meta"]["seconds"] = round(time.time() - t0, 1)
    return d


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def dump_trunk(spec: dict, cortex, out_dir: str, work: str, rep_layers=None, a_layers=None, K: int = K_SLOT,
               split: str = "dev", log=print) -> dict:
    """Open a disk copy of spec['trunk'] at the day-3 probe clock, dump it, write <name>.pt and <name>.labels.json.
    The source trunk is hashed before and after; a change raises."""
    from brain.eval import life
    from brain.experiments import aew_s0 as A
    name, seed, trunk = spec["name"], spec["seed"], os.path.abspath(spec["trunk"])
    lived, bkw = lived_of(spec["transcript"], seed)
    questions = bench_questions(seed, split)
    h0 = _hash(trunk)
    life.use_split(split)
    with A.brain_copy(trunk, os.path.join(work, name), cortex, {"sleep_seed": seed, **bkw}, life.day_start(3)) as b:
        heard = {e.text.removeprefix("User: ").strip() for e in b.hippocampus.episodes if not e.permanent}
        you = {y.strip() for _, y, _ in lived}
        d = dump_brain(b, questions, lived, rep_layers, a_layers, K=K, log=log)
    h1 = _hash(trunk)
    if h1 != h0:
        raise RuntimeError(f"{trunk} changed during the dump")
    d["meta"].update({"name": name, "seed": seed, "trunk": trunk, "transcript": spec["transcript"], "brain_kw": bkw,
                      "trunk_sha": h0, "trunk_unchanged": True, "code_commit": git_commit(), "split": split,
                      "provenance_missing": sorted(heard - you)})
    os.makedirs(out_dir, exist_ok=True)
    torch.save(d, os.path.join(out_dir, f"{name}.pt"))
    labels = build_labels(seed, [e["text"] for e in d["episodes"]], split)
    with open(os.path.join(out_dir, f"{name}.labels.json"), "w") as fh:
        json.dump({"name": name, "seed": seed, "labels": labels}, fh, indent=1)
    log(f"[rbench] wrote {name}.pt ({d['meta']['seconds']} s); provenance missing {d['meta']['provenance_missing']}")
    return d


# ================================================================ scoring helpers
class TB:
    """One trunk's dump, read-only accessors. Scorers never see labels."""

    def __init__(self, d: dict):
        self.d = d
        self.meta = d["meta"]
        self.eps = d["episodes"]
        self.E = len(self.eps)
        self.cand = [i for i, e in enumerate(self.eps) if not e["permanent"]]
        self.created = [self.eps[i]["created"] for i in self.cand]
        self.Q = len(d["questions"])
        self.qtext = [q["text"] for q in d["questions"]]
        self.conds = self.meta["conds"]
        self.G = self.meta["gain"]
        self._cache = {}
        off = d["offsets"]
        self.n_heard = sum(off[f"lv:{k}"][1] - off[f"lv:{k}"][0] for k in range(len(d["lived"])))
        self.br_text = "heard line" if "ant_h" in d else "whole telling (dump predates the heard-only pass)"

    def rows(self, cond, rho, l, key):
        a, b = self.d["offsets"][key]
        return self.d["rep"][cond][rho][l][a:b].float()

    def lived_rows(self, cond, rho, l):
        return torch.cat([self.rows(cond, rho, l, f"lv:{k}") for k in range(len(self.d["lived"]))])

    def cue_history(self):
        """[(normalised text, key, n rows)]: the lived question turns' heard rows and every bench cue."""
        out = []
        for k, x in enumerate(self.d["lived"]):
            if x["question"]:
                out.append((x["you"].strip(), f"lv:{k}", x["n_h"]))
        for n, t in enumerate(self.qtext):
            out.append((t.strip(), f"q:{n}", None))
        return out


def qmedian(x: torch.Tensor) -> float:
    return float(torch.quantile(x.float(), 0.5))


def rule_D(s: torch.Tensor, created: list, z0: float, kap: float):
    """The common decision rule D (S1-S3; fixed before data): z(e) = (s - median)/(1.4826 MAD + 1e-6); abstain if
    z(best) < z0; near set G = {s >= s_best - kap MAD}; winner = newest created in G (ties -> higher s).
    -> candidate position or None."""
    if s.numel() == 0:
        return None
    med = qmedian(s)
    mad = qmedian((s - med).abs())
    b = int(torch.argmax(s))
    z = (float(s[b]) - med) / (1.4826 * mad + 1e-6)
    if z < z0:
        return None
    near = [k for k in range(len(s)) if float(s[k]) >= float(s[b]) - kap * mad]
    return max(near, key=lambda k: (created[k], float(s[k])))


def argmax_unique(s: torch.Tensor):
    if s.numel() == 0:
        return None
    best = s.max()
    w = (s == best).nonzero().flatten()
    return int(w[0]) if len(w) == 1 else None


def salience(a: torch.Tensor) -> torch.Tensor:
    """pi_t = softmax(2 (a_t - mean a)/std a); uniform for one token or zero spread."""
    if a.numel() <= 1 or float(a.std()) == 0.0:
        return torch.full_like(a, 1.0 / max(a.numel(), 1))
    return torch.softmax(2.0 * (a - a.mean()) / a.std(), 0)


def zscore(x: torch.Tensor) -> torch.Tensor:
    sd = float(x.std()) if x.numel() > 1 else 0.0
    return (x - x.mean()) / sd if sd > 0 else torch.zeros_like(x)


class VR:
    """One scorer variant's output on one trunk: choice (episode idx or None) per question, whether it has a refusal
    rule, the per-question score spread (std over candidates), and optional per-question extras."""
    __slots__ = ("choice", "refusal", "spread", "extra")

    def __init__(self, choice, refusal, spread=None, extra=None):
        self.choice, self.refusal = list(choice), bool(refusal)
        self.spread = list(spread) if spread is not None else [None] * len(self.choice)
        self.extra = extra


def _ep(tb, pos):
    return None if pos is None else tb.cand[pos]


def tune_D(tb, scores: list, prefix: dict, out: dict, group: str):
    """Register group|z0|kap variants of rule D over per-question candidate scores."""
    spread = [float(s.std()) if s.numel() > 1 else 0.0 for s in scores]
    for z0 in Z0S:
        for kap in KAPS:
            ch = [_ep(tb, rule_D(s, tb.created, z0, kap)) for s in scores]
            out.setdefault(group, {})[_pk({**prefix, "z0": z0, "kap": kap})] = VR(ch, True, spread)


def _pk(params: dict) -> str:
    return ",".join(f"{k}={v}" for k, v in params.items())


# ================================================================ S1 HWQ (and the S4 CSV / eix baselines that share it)
def _whiteners(X_H: torch.Tensor):
    mu = X_H.mean(0)
    Xc = X_H - mu
    n, d = X_H.shape
    Sig = Xc.T @ Xc / max(n - 1, 1)
    tr = float(torch.trace(Sig))
    sh = LAM * tr / d
    diag = 1.0 / torch.sqrt(torch.diagonal(Sig) + sh).clamp_min(1e-12)
    ev, V = torch.linalg.eigh(Sig)
    Wf = (V * (1.0 / torch.sqrt(ev.clamp_min(0) + sh)).unsqueeze(0)) @ V.T
    return mu, {"none": None, "diag": diag, "full": Wf}


def pool_scores(Qraw, Qhat, Ehats, pool, uni=None):
    """Per candidate: 'max' = tix's u_ex (max over non-universal cue tokens of max_u cos), 'sal' = sum_t pi_t max_u cos
    (pi from ||Qraw_t||), 'mean' = cos of the mean-pooled cue and episode vectors. uni (T,) bool: the universal-token
    mask to use for 'max' (default: computed over Ehats; pass the full candidate set's mask when scoring a subset).
    -> (scores (nC,), B (nC, T), pi, uni)."""
    B = torch.stack([(Qhat @ Eh.T).max(1).values for Eh in Ehats]) if Ehats else torch.zeros(0, Qhat.shape[0])
    pi = salience(Qraw.norm(dim=1))
    if uni is None:
        uni = B.min(0).values >= UNIVERSAL_COS if len(Ehats) else torch.zeros(Qhat.shape[0], dtype=torch.bool)
    if pool == "max":
        keep = ~uni
        s = B[:, keep].max(1).values if bool(keep.any()) else torch.full((B.shape[0],), float("-inf"))
    elif pool == "sal":
        s = (B * pi[None]).sum(1)
    else:
        qm = F.normalize(Qhat.mean(0), dim=0)
        s = torch.stack([F.normalize(Eh.mean(0), dim=0) @ qm for Eh in Ehats]) if Ehats else torch.zeros(0)
    return s, B, pi, uni


class S1Space:
    """phi(X) = W (X - mu) for one (cond, rho, layer, centring, whitening) cell, with S1's frame contrast."""

    def __init__(self, tb, cond, rho, l, cent, wh, W=None):
        self.tb, self.cent = tb, cent
        key = ("wh", cond, rho, l)
        if key not in tb._cache:
            tb._cache[key] = _whiteners(tb.lived_rows(cond, rho, l))
        mu_H, Ws = tb._cache[key]
        self.W = Ws[wh] if W is None else W
        self.wh = wh
        self.raw = {f"ep:{i}": tb.rows(cond, rho, l, f"ep:{i}") for i in range(tb.E)}
        mu = torch.cat(list(self.raw.values())).mean(0) if cent == "stored" else mu_H
        self.mu = mu
        self.PE = [self.phi(self.raw[f"ep:{i}"]) for i in range(tb.E)]
        self.frame = cent == "hf"
        self.mE = torch.cat(self.PE).mean(0) if self.frame else None
        self.Ehat = [F.normalize(P - self.mE if self.frame else P, dim=1) for P in self.PE]
        self.cue = []
        for t, k, nh in tb.cue_history():
            X = tb.rows(cond, rho, l, k)
            self.cue.append((t, self.phi(X[:nh] if nh else X)))
        self.cue_sum = torch.stack([P.sum(0) for _, P in self.cue]).sum(0) if self.cue else None
        self.cue_n = sum(P.shape[0] for _, P in self.cue)
        self.cond, self.rho, self.l = cond, rho, l

    def phi(self, X):
        Y = X - self.mu
        if self.W is None:
            return Y
        return Y * self.W if self.W.dim() == 1 else Y @ self.W

    def mQ(self, text: str):
        """Leave-one-out cue-history mean: every cue row except those of cues with this text."""
        if not self.frame or self.cue_sum is None:
            return None
        s, n = self.cue_sum.clone(), self.cue_n
        for t, P in self.cue:
            if t == text.strip():
                s -= P.sum(0)
                n -= P.shape[0]
        return s / n if n > 0 else torch.zeros_like(s)

    def cue_vec(self, X, text):
        P = self.phi(X)
        m = self.mQ(text)
        Qraw = P - m if m is not None else P
        return Qraw, F.normalize(Qraw, dim=1)

    def h_rows(self, X):
        P = self.phi(X)
        return F.normalize(P - self.mE if self.frame else P, dim=1)


S1_CENTS, S1_WHS, S1_POOLS, S1_RHOS = ("stored", "heard", "hf"), ("none", "diag", "full"), ("max", "sal", "mean"), ("kin", "res")


def s1_group(cond, rho, l, cent, wh, pool):
    return f"S1_HWQ|{cond}|{rho}|l{l}|{cent}|{wh}|{pool}"


def score_s1(tb, out, layers=None, conds=None, rhos=S1_RHOS):
    for cond in conds or tb.conds:
        for rho in rhos:
            for l in layers or tb.meta["rep_layers"]:
                for cent in S1_CENTS:
                    for wh in S1_WHS:
                        sp = S1Space(tb, cond, rho, l, cent, wh)
                        per = {pool: [] for pool in S1_POOLS}
                        Eh = [sp.Ehat[i] for i in tb.cand]
                        for n, t in enumerate(tb.qtext):
                            Qraw, Qhat = sp.cue_vec(tb.rows(cond, rho, l, f"q:{n}"), t)
                            for pool in S1_POOLS:
                                per[pool].append(pool_scores(Qraw, Qhat, Eh, pool)[0])
                        for pool in S1_POOLS:
                            tune_D(tb, per[pool], {}, out, s1_group(cond, rho, l, cent, wh, pool))


def score_baselines(tb, out):
    sh = tb.d["shipped"]
    out["shipped"] = {"": VR([x["recalled"] for x in sh], True)}
    out["shipped_forced"] = {"": VR([x["forced"] for x in sh], False)}
    l = TIX_LAYER if TIX_LAYER in tb.meta["rep_layers"] else tb.meta["a_layers"][0]
    sp = S1Space(tb, "off", "kin", l, "stored", "none")
    Eh = [sp.Ehat[i] for i in tb.cand]
    ch_u, ch_f, spread = [], [], []
    for n, t in enumerate(tb.qtext):
        Qraw, Qhat = sp.cue_vec(tb.rows("off", "kin", l, f"q:{n}"), t)
        s = pool_scores(Qraw, Qhat, Eh, "max")[0]
        w = argmax_unique(s)
        ch_u.append(_ep(tb, w))
        ch_f.append(_ep(tb, w) if w is not None and float(s[w]) >= TIX_FLOOR else None)
        spread.append(float(s.std()) if s.numel() > 1 else 0.0)
    out["eix_uex"] = {f"l={l}": VR(ch_u, False, spread)}
    out["tix_floor"] = {f"l={l}": VR(ch_f, True, spread)}


# ================================================================ S2 CA3R
def score_s2(tb, out):
    d, L, H, N = tb.d, tb.meta["L"], tb.meta["H"], tb.meta["N"]
    Dall = d["deltas"].float()                                     # (E, L, H, N, N)
    perm = torch.roll(torch.arange(H), 1)
    hist = tb.cue_history()
    for cond in tb.conds:
        rr = d["r"][cond]
        mu = rr["heard_mean"]                                      # (L, C)

        def rrows(k):
            a, b = rr["offsets"][k]
            return rr["rows"][:, a:b].float()                       # (L, T, C)
        cue = [(t, rrows(k)) for t, k, _ in hist if k in rr["offsets"]]
        csum = torch.stack([X.sum(1) for _, X in cue]).sum(0) if cue else torch.zeros_like(mu)
        cn = sum(X.shape[1] for _, X in cue)
        Dh = []
        for l in range(L):
            X = Dall[:, l] - Dall[:, l].mean(0, keepdim=True)
            Dh.append(X / X.flatten(2).norm(dim=-1).clamp_min(1e-12)[..., None, None])
        res = {v: [] for v in ("sal", "uni", "shuf", "wvw")}       # per question: (L, nC)
        for n, t in enumerate(tb.qtext):
            Rq = rrows(f"q:{n}")
            s, cnt = csum.clone(), cn
            for tt, X in cue:
                if tt == t.strip():
                    s -= X.sum(1)
                    cnt -= X.shape[1]
            mQ = s / cnt if cnt > 0 else torch.zeros_like(s)
            per = {v: torch.zeros(L, len(tb.cand)) for v in res}
            for l in range(L):
                Rl = Rq[l] - mu[l] - mQ[l]                          # (T, C)
                pi = salience(Rl.norm(dim=1))
                rh = F.normalize(Rl.view(Rl.shape[0], H, N), dim=-1)
                for v, Dl in (("main", Dh[l]), ("shuf", Dh[l][:, perm])):
                    G = torch.einsum("ehij,thj->ethi", Dl[tb.cand], rh)
                    lg = torch.log(N * (G ** 2).sum(-1) + 1e-12).mean(-1)   # (nC, T)
                    if v == "main":
                        per["sal"][l] = (lg * pi[None]).sum(1)
                        per["uni"][l] = lg.mean(1)
                    else:
                        per["shuf"][l] = (lg * pi[None]).sum(1)
                per["wvw"][l] = d["wvw"][cond][n][tb.cand, l].mean(-1)
            for v in res:
                res[v].append(per[v])
        for v in res:
            for ls in list(range(L)) + ["all"]:
                sc = [x.mean(0) if ls == "all" else x[ls] for x in res[v]]
                tune_D(tb, sc, {"Lsel": ls}, out, f"S2_CA3R|{cond}|{v}")


# ================================================================ S3 RQS
def score_s3(tb, out):
    d = tb.d
    for cond in tb.conds:
        hl = [x[1:] for x in d["heard_lp"][cond] if x.numel() > 1]
        nbar = float(-torch.cat(hl).mean()) if hl else 0.0
        cl = d["cue_lp_s"][cond]
        for g in tb.meta["gains"]:
            for sal in ("sal", "raw"):
                for ref in ("mean", "base"):
                    sc = []
                    for n in range(tb.Q):
                        nb = -cl["null"][n][1:]
                        nu = (nb - nbar).clamp_min(0)
                        nu = nu / nu.sum() if sal == "sal" and float(nu.sum()) > 0 else torch.full_like(nb, 1.0 / max(nb.numel(), 1))
                        nref = -(cl[f"mean_all@{g}"][n][1:] if ref == "mean" else cl["null"][n][1:])
                        sc.append(torch.stack([(nu * (nref + cl[f"e{i}@{g}"][n][1:])).sum() for i in tb.cand]))
                    tune_D(tb, sc, {}, out, f"S3_RQS|{cond}|g{g:g}|{sal}|{ref}")


# ================================================================ A tokDN (profiles exported for C and D)
def a_profiles(tb, cond, l, heard_only=False):
    key = ("A", cond, l, heard_only)
    if key in tb._cache:
        return tb._cache[key]
    from brain.experiments.eix_s0 import unit_centred
    X = torch.cat([tb.rows(cond, "kin", l, f"ep:{i}") for i in range(tb.E)])
    mu = X.mean(0)

    def erows(i):
        k = f"eph:{i}" if heard_only and f"eph:{i}" in tb.d["offsets"] else f"ep:{i}"
        return unit_centred(tb.rows(cond, "kin", l, k), mu)
    Eh = [erows(i) for i in tb.cand]
    prof = []
    for n in range(tb.Q):
        Q = unit_centred(tb.rows(cond, "kin", l, f"q:{n}"), mu)
        b = torch.stack([(Q @ E.T).max(1).values for E in Eh], 1) if Eh else torch.zeros(Q.shape[0], 0)   # (T, nC)
        m, s = b.mean(1, keepdim=True), b.std(1, unbiased=False, keepdim=True)
        z = (b - m) / (s + A_TAU)
        g = s[:, 0] / s[:, 0].sum().clamp_min(1e-12)
        prof.append({"b": b, "z": z, "g": g, "A": (g[:, None] * z).sum(0)})
    tb._cache[key] = prof
    return prof


def _fire_margin(s, thr, margin):
    w = argmax_unique(s)
    if w is None:
        return None
    srt = torch.sort(s, descending=True).values
    second = float(srt[1]) if s.numel() > 1 else float("-inf")
    return w if float(s[w]) >= thr and float(s[w]) - second >= margin else None


def score_A(tb, out):
    for cond in tb.conds:
        for l in tb.meta["a_layers"]:
            for v, ho in (("main", False), ("prime", False), ("heard", True)):
                prof = a_profiles(tb, cond, l, ho)
                ch, sp = [], []
                for p in prof:
                    if v == "prime":
                        keep = p["g"] >= qmedian(p["g"]) if p["g"].numel() else p["g"].bool()
                        s = p["z"][keep].max(0).values if bool(keep.any()) else torch.zeros(len(tb.cand))
                    else:
                        s = p["A"]
                    ch.append(_ep(tb, _fire_margin(s, A_FIRE, A_MARGIN)))
                    sp.append(float(s.std()) if s.numel() > 1 else 0.0)
                out.setdefault(f"A_tokDN|{cond}|{v}", {})[_pk({"l": l})] = VR(ch, True, sp)


# ================================================================ B predLift
def b_profiles(tb, cond, g):
    key = ("B", cond, g)
    if key in tb._cache:
        return tb._cache[key]
    d, n_pre = tb.d, tb.d["cue"]["n_pre"]
    cl = d["cue_lp_s"][cond]
    prof = []
    for n in range(tb.Q):
        lp = torch.stack([cl[f"e{i}@{g}"][n] for i in tb.cand], 1)[n_pre:]    # (T', nC), t >= n_pre
        lpbar = cl[f"mean_C@{g}"][n][n_pre:]
        D = lp - lpbar[:, None]
        Dc = D - D.quantile(0.5, dim=1, keepdim=True) if D.shape[1] else D
        Bf = Dc.clamp_min(0).sum(0)
        # Br on the episode's heard line read after the cue vs from base (spec). Dumps made before the heard-only pass
        # fall back to the whole telling (tb.br_text says which was used).
        ah, ahn = (d["ant_h"], d["ant_h_null"]) if "ant_h" in d else (d["ant"], d["ant_null"])
        Gm = torch.stack([torch.nanmean(ah[cond][n][i][1:] - ahn[cond][i][1:]) for i in tb.cand]) \
            if tb.cand else torch.zeros(0)
        Br = Gm - qmedian(Gm) if Gm.numel() else Gm
        prof.append({"Dc": Dc, "Bf": Bf, "Br": Br, "B": zscore(Bf) + zscore(Br), "spread_t": Dc.std(1, unbiased=False)
                     if Dc.shape[1] else torch.zeros(Dc.shape[0])})
    tb._cache[key] = prof
    return prof


def score_B(tb, out):
    for cond in tb.conds:
        for g in tb.meta["gains"]:
            prof = b_profiles(tb, cond, g)
            ch, sp = [], []
            for p in prof:
                w = argmax_unique(p["B"])
                fire = w is not None and p["Bf"].numel() and float(p["Bf"].max()) >= B_FIRE
                ch.append(_ep(tb, w) if fire else None)
                sp.append(float(p["B"].std()) if p["B"].numel() > 1 else 0.0)
            out.setdefault(f"B_predLift|{cond}|g{g:g}", {})[""] = VR(ch, True, sp)


# ================================================================ C cueSlot-TCM (wrapper on A or B)
def tcm_context(tb):
    K = tb.d["keys"].float()
    Kc = F.normalize(K - K.mean(0, keepdim=True), dim=1)
    order = sorted(range(tb.E), key=lambda i: tb.eps[i]["created"])
    c = torch.zeros(K.shape[1])
    ctx = {}
    for i in order:
        c = F.normalize(C_TCM_DECAY * c + Kc[i], dim=0)
        ctx[i] = c.clone()
    return ctx, c


def score_C(tb, out, base: str, l: int | None):
    if base == "A":
        prof = a_profiles(tb, "off", l)
        P = [(p["A"], p["z"], p["g"]) for p in prof]
        fires = [_fire_margin(p["A"], A_FIRE, A_MARGIN) is not None for p in prof]
    else:
        prof = b_profiles(tb, "on", tb.G)
        P = [(p["B"], p["Dc"], p["spread_t"]) for p in prof]
        fires = [argmax_unique(p["B"]) is not None and p["Bf"].numel() and float(p["Bf"].max()) >= B_FIRE for p in prof]
    ctx, cnow = tcm_context(tb)
    cr = {i: float(ctx[i] @ cnow) for i in tb.cand}
    nC = len(tb.cand)
    res = {v: [] for v in ("hard", "tcm", "strength")}
    sps = []
    for (s, Z, g), fire in zip(P, fires):
        sd = float(s.std()) if nC > 1 else 0.0
        sps.append(sd)
        T = g >= qmedian(g) if g.numel() else g.bool()
        Zs = F.normalize(Z[T].T, dim=1) if bool(T.any()) else torch.zeros(nC, 1)
        ov = Zs @ Zs.T
        sup = [any(tb.created[j] > tb.created[i] and float(ov[i, j]) >= C_OV and float(s[j]) >= float(s[i]) - 0.5 * sd
                   for j in range(nC) if j != i) for i in range(nC)]
        keep = [i for i in range(nC) if not sup[i]]
        w = max(keep, key=lambda i: float(s[i])) if keep else None
        res["hard"].append(_ep(tb, w) if fire and w is not None else None)
        a = s.clone()
        for i in range(nC):
            a[i] = s[i] + 0.5 * sd * sum(max(0.0, float(ov[i, j]) - C_OV) / (1 - C_OV) *
                                         math.copysign(1.0, cr[tb.cand[i]] - cr[tb.cand[j]])
                                         for j in range(nC) if j != i and cr[tb.cand[i]] != cr[tb.cand[j]])
        w2 = argmax_unique(a)
        res["tcm"].append(_ep(tb, w2) if fire else None)
        pri = torch.tensor([math.log(max(math.tanh(tb.eps[i]["eff_strength"]), 1e-12)) for i in tb.cand])
        w3 = argmax_unique(s + 0.25 * sd * pri)
        res["strength"].append(_ep(tb, w3) if fire else None)
    for v in res:
        out.setdefault(f"C_cueSlot[{base}]|{v}", {})[_pk({"l": l}) if base == "A" else ""] = VR(res[v], True, sps)


# ================================================================ D DG-IP + CA1 mismatch
def dg_codes(tb, l):
    key = ("DG", l)
    if key in tb._cache:
        return tb._cache[key]
    from brain.experiments.eix_s0 import unit_centred
    X = torch.cat([tb.rows("off", "kin", l, f"ep:{i}") for i in range(tb.E)])
    mu = X.mean(0)
    dim = X.shape[1]
    fan = min(DG_FAN, dim)
    gen = torch.Generator().manual_seed(DG_SEED * 100003 + l * 7919 + dim)
    idx = torch.randint(0, dim, (DG_E, fan), generator=gen)
    sign = torch.randint(0, 2, (DG_E, fan), generator=gen).float() * 2 - 1
    k = max(1, round(DG_FRAC * DG_E))

    def h(U):
        return (U[:, idx] * sign).sum(-1)
    HE = h(unit_centred(X, mu))
    m, s = HE.mean(0), HE.std(0).clamp_min(1e-6)

    def code(U):
        Z = (h(unit_centred(U, mu)) - m) / s
        c = torch.zeros_like(Z)
        c.scatter_(1, Z.topk(k, dim=1).indices, 1.0)
        return c
    ce = {i: code(tb.rows("off", "kin", l, f"ep:{i}")) for i in tb.cand}
    out = []
    for n in range(tb.Q):
        cq = code(tb.rows("off", "kin", l, f"q:{n}"))
        bD = torch.stack([((cq @ ce[i].T) / k).max(1).values for i in tb.cand], 1) if tb.cand else torch.zeros(cq.shape[0], 0)
        out.append(bD)
    tb._cache[key] = out
    return out


def mismatch_ok(tb, n, win_pos, bD) -> bool:
    """CA1 mismatch: store-novel cue tokens (no stored token shares DG_NOVEL of its code); fire only if the winner's
    centred cortical lift (B, live cortex, g = GAIN) explains one of them by >= DG_RESCUE nat."""
    if win_pos is None:
        return False
    novel = (bD.max(1).values < DG_NOVEL).nonzero().flatten().tolist() if bD.shape[1] else []
    if not novel:
        return True
    n_pre = tb.d["cue"]["n_pre"]
    Dc = b_profiles(tb, "on", tb.G)[n]["Dc"]
    vals = [float(Dc[t - n_pre, win_pos]) for t in novel if 0 <= t - n_pre < Dc.shape[0]]
    return bool(vals) and max(vals) >= DG_RESCUE


def score_D(tb, out, l):
    codes = dg_codes(tb, l)
    res = {v: [] for v in ("floor", "mismatch", "both")}
    sp = []
    for n, bD in enumerate(codes):
        f = bD.min(1).values.clamp_min(DG_FLOOR) if bD.shape[1] else torch.zeros(bD.shape[0])
        Ds = (bD - f[:, None]).clamp_min(0).sum(0)
        w = argmax_unique(Ds)
        sp.append(float(Ds.std()) if Ds.numel() > 1 else 0.0)
        fl = w is not None and float(Ds[w]) >= DG_FIRE
        mm = mismatch_ok(tb, n, w, bD)
        res["floor"].append(_ep(tb, w) if fl else None)
        res["mismatch"].append(_ep(tb, w) if w is not None and mm else None)
        res["both"].append(_ep(tb, w) if fl and mm else None)
    for v in res:
        out.setdefault(f"D_DGIP|{v}", {})[_pk({"l": l})] = VR(res[v], True, sp)


def score_gates(tb, out, groups: dict, l):
    """The CA1 mismatch test applied as a gate on other scorers' (already chosen) winners (report-only)."""
    codes = dg_codes(tb, l)
    pos = {e: k for k, e in enumerate(tb.cand)}
    for name, vr in groups.items():
        ch = [c if c is not None and mismatch_ok(tb, n, pos.get(c), codes[n]) else None for n, c in enumerate(vr.choice)]
        out.setdefault(f"gate_mm[{name}]", {})[_pk({"l": l})] = VR(ch, True, vr.spread)


# ================================================================ M1 MEMX, M2 ANTICIPATION, M3 SLOT, M4 COMPARATOR
def memx(tb, cond, toks="all", prior="none"):
    cl = tb.d["cue_lp"][cond]
    G = tb.G
    out = []
    for n in range(tb.Q):
        ns = len(tb.d["cue"]["short"][n]) if tb.d["cue"]["prefix_ok"][n] else len(tb.d["cue"]["long"][n])
        hi = ns if toks == "qonly" else len(tb.d["cue"]["long"][n])
        le = torch.stack([cl[f"e{i}@{G}"][n][1:hi] for i in tb.cand]) if tb.cand else torch.zeros(0, max(hi - 1, 0))
        l0 = cl["null"][n][1:hi]
        if not tb.cand or le.shape[1] == 0:
            out.append({"S": torch.zeros(len(tb.cand)), "fire": False, "w": None, "tstar": None, "le": le, "l0": l0})
            continue
        m = torch.logsumexp(le, 0) - math.log(len(tb.cand))
        S = (le - m[None]).sum(1)
        if prior == "strength":
            S = S + torch.tensor([math.log(max(math.tanh(tb.eps[i]["eff_strength"]), 1e-12)) for i in tb.cand])
        ts = int(torch.argmax(le.var(0, unbiased=False)))
        w = argmax_unique(S)
        fire = w is not None and int(torch.argmax(le[:, ts])) == w and float(le[w, ts] - l0[ts]) >= LOG2
        out.append({"S": S, "fire": fire, "w": w, "tstar": ts, "le": le, "l0": l0})
    return out


def score_M1(tb, out):
    for cond in tb.conds:
        for toks in ("all", "qonly"):
            for prior in ("none", "strength"):
                r = memx(tb, cond, toks, prior)
                out.setdefault(f"M1_MEMX|{cond}|{toks}|{prior}", {})[""] = VR(
                    [_ep(tb, x["w"]) if x["fire"] else None for x in r], True,
                    [float(x["S"].std()) if x["S"].numel() > 1 else 0.0 for x in r])


def score_M2(tb, out):
    d = tb.d
    for cond in tb.conds:
        m1 = memx(tb, cond)
        res = {v: [] for v in ("top2", "sum", "max", "fusion")}
        sp, extra = [], []
        for n in range(tb.Q):
            A = [d["ant"][cond][n][i][ANT_SKIP:] - d["ant_null"][cond][i][ANT_SKIP:] for i in tb.cand]
            A = [a[~torch.isnan(a)] for a in A]
            top2 = torch.tensor([float(a.topk(min(2, a.numel())).values.sum()) if a.numel() else float("-inf") for a in A])
            ssum = torch.tensor([float(a.sum()) for a in A])
            smax = torch.tensor([float(a.max()) if a.numel() else float("-inf") for a in A])
            w = _fire_margin(top2, ANT_FIRE, ANT_MARGIN)
            res["top2"].append(_ep(tb, w))
            res["sum"].append(_ep(tb, argmax_unique(ssum)))
            res["max"].append(_ep(tb, argmax_unique(smax)))
            fu = zscore(top2.clamp_min(-1e6)) + zscore(m1[n]["S"]) if tb.cand else top2
            res["fusion"].append(_ep(tb, argmax_unique(fu)))
            sp.append(float(top2.std()) if top2.numel() > 1 else 0.0)
            wa = argmax_unique(top2)
            extra.append(None if wa is None or not A[wa].numel() else
                         int(d["ids"][f"ep:{tb.cand[wa]}"][ANT_SKIP + int(torch.argmax(
                             d["ant"][cond][n][tb.cand[wa]][ANT_SKIP:].nan_to_num(-1e9)
                             - d["ant_null"][cond][tb.cand[wa]][ANT_SKIP:].nan_to_num(0)))]))
        for v in res:
            out.setdefault(f"M2_ANT|{cond}|{v}", {})[""] = VR(res[v], v == "top2", sp, extra if v == "top2" else None)


def slot_read(tb, cond, n, mode="jsk"):
    """-> (k, a (S,), lp_a (S,), log pbar(a) (S,), H at k (S,)) over the slot states (names, C positions)."""
    s = tb.d["slot"][cond][n]
    names = tb.d["slot"]["names"]
    cpos = [names.index(f"e{i}") for i in tb.cand]
    V = tb.meta["vocab"]
    if mode == "jsk":
        k = s["kstar"]
        Fk = s["full"].float()
        a = Fk.argmax(1)
        lpa = Fk.gather(1, a[:, None])[:, 0]
        lpbar = torch.logsumexp(Fk[cpos][:, a], 0) - math.log(max(len(cpos), 1)) if cpos else torch.zeros_like(lpa)
    else:
        k = int(torch.argmax(s["H"][0]))
        ids, lp, left = s["top_ids"][:, k].long(), s["top_lp"][:, k].float(), s["left"][:, k]
        a, lpa = ids[:, 0], lp[:, 0]
        fill = torch.log((left / max(V - ids.shape[1], 1)).clamp_min(1e-30))

        def lpx(e, v):
            hit = (ids[e] == v).nonzero().flatten()
            return float(lp[e, hit[0]]) if len(hit) else float(fill[e])
        lpbar = torch.tensor([math.log(max(sum(math.exp(lpx(e, int(a[x]))) for e in cpos) / max(len(cpos), 1), 1e-30))
                              for x in range(len(names))])
    return k, a, lpa, lpbar, s["H"][:, k]


def slot_scores(tb, cond, n, mode="jsk"):
    names = tb.d["slot"]["names"]
    k, a, lpa, lpbar, Hk = slot_read(tb, cond, n, mode)
    cpos = [names.index(f"e{i}") for i in tb.cand]
    S3 = torch.stack([lpa[p] - lpbar[p] for p in cpos]) if cpos else torch.zeros(0)
    w = argmax_unique(S3)
    fire = w is not None and float(S3[w]) >= LOG2 and float(Hk[0] - Hk[cpos[w]]) >= SLOT_SHARPEN
    return {"S3": S3, "w": w, "fire": fire, "k": k, "a": a, "lpa": lpa, "cpos": cpos}


def score_M3(tb, out):
    for cond in tb.conds:
        m1 = memx(tb, cond)
        for mode in ("jsk", "maxent"):
            r = [slot_scores(tb, cond, n, mode) for n in range(tb.Q)]
            sp = [float(x["S3"].std()) if x["S3"].numel() > 1 else 0.0 for x in r]
            out.setdefault(f"M3_SLOT|{cond}|{mode}|plain", {})[""] = VR(
                [_ep(tb, x["w"]) if x["fire"] else None for x in r], True, sp)
            out.setdefault(f"M3_SLOT|{cond}|{mode}|m1gate", {})[""] = VR(
                [_ep(tb, x["w"]) if m["fire"] else None for x, m in zip(r, m1)], True, sp)


def explain(tb, cond, j, i):
    """X(j explains i's tokens): mean over i's tokens of log p under j's reinstatement minus under base (D3)."""
    lp = tb.d["d3"][cond]["lp"][j][i]
    if lp is None:
        return 0.0
    v = (lp[1:] - tb.d["ant_null"][cond][i][1:])
    v = v[~torch.isnan(v)]
    return float(v.mean()) if v.numel() else 0.0


def score_M4(tb, out):
    for cond in tb.conds:
        m1 = memx(tb, cond)
        ev = tb.d["d3"][cond]["ev"]
        res = {v: [] for v in ("S4", "S4b", "S4c", "S4d")}
        for n in range(tb.Q):
            x = m1[n]
            if x["tstar"] is None:
                for v in res:
                    res[v].append(None)
                continue
            ts = x["tstar"]
            Cq = [k for k in range(len(tb.cand)) if float(x["le"][k, ts] - x["l0"][ts]) >= LOG2]
            sl = slot_scores(tb, cond, n)
            a = {k: int(sl["a"][sl["cpos"][k]]) for k in Cq}
            pa = {k: math.exp(float(sl["lpa"][sl["cpos"][k]])) for k in Cq}
            for v in res:
                sup = set()
                for i in Cq:
                    for j in Cq:
                        if i == j:
                            continue
                        conflict = a[i] != a[j] and pa[i] >= COMP_P and pa[j] >= COMP_P
                        e_ij = ev[tb.cand[i], tb.cand[j]]
                        evok = not math.isnan(float(e_ij)) and float(e_ij) >= COMP_EV
                        if v == "S4d":
                            newer = explain(tb, cond, tb.cand[j], tb.cand[i]) - explain(tb, cond, tb.cand[i], tb.cand[j]) >= 0
                        else:
                            newer = tb.created[j] > tb.created[i]
                        rule = {"S4": conflict and evok, "S4b": conflict, "S4c": evok, "S4d": conflict and evok}[v]
                        if newer and rule:
                            sup.add(i)
                keep = [k for k in Cq if k not in sup]
                w = max(keep, key=lambda k: float(x["S"][k])) if keep else None
                fire = w is not None and int(torch.argmax(x["le"][:, ts])) == w and float(x["le"][w, ts] - x["l0"][ts]) >= LOG2
                res[v].append(_ep(tb, w) if fire else None)
        sp = [float(x["S"].std()) if x["S"].numel() > 1 else 0.0 for x in m1]
        for v in res:
            out.setdefault(f"M4_COMP|{cond}|{v}", {})[""] = VR(res[v], True, sp)


# ================================================================ S4 CSV (pass 2: on S1's dev-best cell)
def _cell(group: str):
    _, cond, rho, l, cent, wh, pool = group.split("|")
    return cond, rho, int(l[1:]), cent, wh, pool


def csv_null(tb, sp, pool):
    """Z_H: the scorer's match statistic between each heard question turn's rows (cue transform, LOO frame mean) and
    every lived turn of another day (episode transform)."""
    lv = tb.d["lived"]
    vals = []
    for k, x in enumerate(lv):
        if not x["question"]:
            continue
        X = tb.rows(sp.cond, sp.rho, sp.l, f"lv:{k}")[:x["n_h"]]
        Qraw, Qhat = sp.cue_vec(X, x["you"])
        for j, y in enumerate(lv):
            if j == k or y["day"] == x["day"]:
                continue
            Hh = sp.h_rows(tb.rows(sp.cond, sp.rho, sp.l, f"lv:{j}"))
            none = torch.zeros(Qhat.shape[0], dtype=torch.bool)
            vals.append(float(pool_scores(Qraw, Qhat, [Hh], pool, uni=none)[0][0]))
    return vals


def score_S4(tb, out, group: str, z0: float, kap: float):
    cond, rho, l, cent, wh, pool = _cell(group)
    sp = S1Space(tb, cond, rho, l, cent, wh)
    Eh = [sp.Ehat[i] for i in tb.cand]
    nullv = csv_null(tb, sp, pool)
    thr = float(torch.quantile(torch.tensor(nullv), NULL_Q)) if nullv else None
    res = {th: [] for th in THETAS}
    extra = []
    for n, t in enumerate(tb.qtext):
        Qraw, Qhat = sp.cue_vec(tb.rows(cond, rho, l, f"q:{n}"), t)
        s, _, pi, uni = pool_scores(Qraw, Qhat, Eh, pool)
        med = qmedian(s)
        mad = qmedian((s - med).abs())
        b = int(torch.argmax(s))
        Nset = [e for e in range(len(s)) if e != b and float(s[e]) >= float(s[b]) - kap * mad]

        def surv(x, y):
            Ex, Ey = Eh[x], Eh[y]
            Cxy = Ex @ Ey.T
            c, v = Cxy.max(1)
            Ec = F.normalize(Ex - c.clamp_min(0)[:, None] * Ey[v], dim=1)
            sx = pool_scores(Qraw, Qhat, [Ec], pool, uni=uni)[0][0]
            base = float(s[x])
            return float(sx) / base if base > 1e-8 else 0.0
        order = sorted([b] + Nset, key=lambda e: tb.created[e])
        pairs = []
        for th in THETAS:
            champ = order[0]
            for ch in order[1:]:
                sa, sb = surv(champ, ch), surv(ch, champ)
                older, newer = (champ, ch) if tb.created[champ] <= tb.created[ch] else (ch, champ)
                if sa < th and sb < th:
                    champ, cls = newer, "update"
                elif (sa >= th) != (sb >= th):
                    champ, cls = (champ if sa >= th else ch), "sibling"
                else:
                    champ, cls = (champ if float(s[champ]) >= float(s[ch]) else ch), "both"
                if th == THETAS[1]:
                    pairs.append({"pair": [tb.cand[older], tb.cand[newer]], "class": cls, "sigma": [round(sa, 3), round(sb, 3)]})
            match = float(s[champ])
            abst = thr is not None and match < thr
            res[th].append(None if abst else _ep(tb, champ))
        extra.append({"pairs": pairs, "null_p95": thr, "n_null": len(nullv)})
    sp_ = [None] * tb.Q
    for th in THETAS:
        out.setdefault("S4_CSV", {})[_pk({"cell": group, "theta": th})] = VR(res[th], thr is not None, sp_, extra)


# ================================================================ metrics, selection, report
def metrics(vr: VR, labels: list) -> dict:
    told = [(c, l) for c, l in zip(vr.choice, labels) if l["told"]]
    U = [(c, l) for c, l in told if l["wall"] == "update"]
    sib = [(c, l) for c, l in told if l["sibs"]]
    nev = [(c, l) for c, l in zip(vr.choice, labels) if l["never"]]
    sh = lambda xs, f: (sum(bool(f(c, l)) for c, l in xs) / len(xs)) if xs else None   # noqa: E731
    sp = [x for x in vr.spread if x is not None]
    return {"TOP1": sh(told, lambda c, l: c is not None and c == l["src"]), "n_told": len(told),
            "U_NEW": sum(c is not None and c == l["src"] for c, l in U), "U_n": len(U),
            "SIB_ERR": sh(sib, lambda c, l: c in l["sibs"]), "n_sib": len(sib),
            "OLD_ERR": sum(c is not None and c == l["old"] for c, l in U),
            "NEVER_FETCH": sh(nev, lambda c, l: c is not None) if vr.refusal else None, "n_never": len(nev),
            "FIRE_TOLD": sh(told, lambda c, l: c is not None),
            "SPREAD": round(statistics.fmean(sp), 6) if sp else None}


def oracle_vr(labels):
    return VR([l["src"] if l["told"] else None for l in labels], True)


def pooled(ms: list) -> dict:
    """Sum the counts / row-weighted shares over trunks."""
    if not ms:
        return {}
    w = lambda k, n: (sum(m[k] * m[n] for m in ms if m.get(k) is not None) /   # noqa: E731
                      max(sum(m[n] for m in ms if m.get(k) is not None), 1)) if any(m.get(k) is not None for m in ms) else None
    return {"TOP1": w("TOP1", "n_told"), "U_NEW": sum(m["U_NEW"] for m in ms), "U_n": sum(m["U_n"] for m in ms),
            "SIB_ERR": w("SIB_ERR", "n_sib"), "OLD_ERR": sum(m["OLD_ERR"] for m in ms),
            "NEVER_FETCH": w("NEVER_FETCH", "n_never"), "trunks": len(ms)}


def pass1(tb, conds_s1=None, layers_s1=None) -> dict:
    out = {}
    score_baselines(tb, out)
    score_s1(tb, out, layers=layers_s1, conds=conds_s1)
    score_s2(tb, out)
    score_s3(tb, out)
    score_A(tb, out)
    score_B(tb, out)
    score_M1(tb, out)
    score_M2(tb, out)
    score_M3(tb, out)
    score_M4(tb, out)
    return out


def pass2(tb, sel: dict) -> dict:
    out = {}
    if sel.get("s1_group"):
        score_S4(tb, out, sel["s1_group"], sel["s1_params"]["z0"], sel["s1_params"]["kap"])
    l = sel["A_l"]
    score_C(tb, out, "A", l)
    score_C(tb, out, "B", None)
    score_D(tb, out, l)
    return out


def _parse_pk(pk: str) -> dict:
    out = {}
    for kv in pk.split(",") if pk else []:
        k, v = kv.split("=", 1)
        try:
            out[k] = float(v) if "." in v else int(v)
        except ValueError:
            out[k] = v
    return out


def select(table: dict, tuners: list, select_rule: dict | None = None) -> dict:
    """table {group: {pk: {trunk: metrics}}}; tuners = trunks to tune on. -> {group: (pk, devJ)} best by mean DEV_J over
    tuners (ties -> the first pk in the grid order). select_rule {group: callable(pk_table) -> pk} overrides."""
    best = {}
    for g, pks in table.items():
        if select_rule and g in select_rule:
            pk = select_rule[g](pks)
            ms = [pks[pk][t] for t in tuners if t in pks[pk]]
            best[g] = (pk, statistics.fmean(DEV_J(m) for m in ms) if ms else None)
            continue
        cand = []
        for pk, per in pks.items():
            ms = [per[t] for t in tuners if t in per]
            cand.append((statistics.fmean(DEV_J(m) for m in ms) if ms else float("-inf"), pk))
        top = max(c[0] for c in cand)
        best[g] = (next(pk for j, pk in cand if j == top), top)
    return best


def a_rule(trunks):
    """A's l*: argmax TOP1 on the seed-42 trunks (mean over them), ties -> lower layer (the spec's rule, fixed)."""
    s42 = [t for t in trunks if seed_of(t) == 42]

    def pick(pks):
        sc = []
        for pk, per in pks.items():
            v = [per[t]["TOP1"] for t in s42 if t in per and per[t]["TOP1"] is not None]
            sc.append((statistics.fmean(v) if v else -1.0, -_parse_pk(pk)["l"], pk))
        return max(sc)[2]
    return pick


JUDGED = {"shipped": "shipped", "eix_uex": "eix_uex", "oracle": "oracle", "S1_HWQ": "S1*", "S2_CA3R": "S2_CA3R|off|sal",
          "S3_RQS": "S3_RQS|off|g4|sal|mean", "S4_CSV": "S4_CSV", "A_tokDN": "A_tokDN|off|main",
          "B_predLift": "B_predLift|on|g4", "C_cueSlot[A]": "C_cueSlot[A]|hard", "C_cueSlot[B]": "C_cueSlot[B]|hard",
          "D_DGIP": "D_DGIP|both", "M1_MEMX": "M1_MEMX|on|all|none", "M2_ANT": "M2_ANT|on|top2",
          "M3_SLOT": "M3_SLOT|on|jsk|plain", "M4_COMP": "M4_COMP|on|S4"}


def load_dump(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def run_score(dump_dir: str, trunks=None, s1_layers=None, s1_conds=None, log=print) -> dict:
    names = trunks or sorted(f[:-3] for f in os.listdir(dump_dir) if f.endswith(".pt"))
    names = [n for n in names if os.path.exists(os.path.join(dump_dir, f"{n}.pt"))]
    labels = {}
    info: dict = {}
    table: dict = {}
    choices: dict = {}

    def add(name, res, lab):
        for g, pks in res.items():
            for pk, vr in pks.items():
                table.setdefault(g, {}).setdefault(pk, {})[name] = metrics(vr, lab)
                choices.setdefault(g, {}).setdefault(pk, {})[name] = {"choice": vr.choice, "extra": vr.extra}
    t0 = time.time()
    for name in names:
        with open(os.path.join(dump_dir, f"{name}.labels.json")) as fh:
            labels[name] = json.load(fh)["labels"]
        tb = TB(load_dump(os.path.join(dump_dir, f"{name}.pt")))
        info[name] = {"heard_rows": tb.n_heard, "lived_turns": len(tb.d["lived"]), "br_text": tb.br_text}
        res = pass1(tb, s1_conds, s1_layers)
        res["oracle"] = {"": oracle_vr(labels[name])}
        add(name, res, labels[name])
        log(f"[rbench score] {name} pass 1 {time.time() - t0:.0f} s")
        del tb
    tuners = [t for t in DEV if t in names] or list(names)
    tuned_on = "dev" if any(t in names for t in DEV) else "all trunks (no dev trunk present)"
    rules = {g: a_rule(names) for g in table if g.startswith("A_tokDN|")}
    best = select(table, tuners, rules)
    s1g = [g for g in best if g.startswith("S1_HWQ|")]
    s1_best = max(s1g, key=lambda g: (best[g][1] if best[g][1] is not None else float("-inf"), -s1g.index(g))) if s1g else None
    sel = {"s1_group": s1_best, "s1_params": _parse_pk(best[s1_best][0]) if s1_best else None,
           "A_l": _parse_pk(best["A_tokDN|off|main"][0])["l"]}
    for name in names:
        tb = TB(load_dump(os.path.join(dump_dir, f"{name}.pt")))
        res = pass2(tb, sel)
        add(name, res, labels[name])
        gate_src = {}
        for fam in ("A_tokDN|off|main", "B_predLift|on|g4"):
            pk = best[fam][0] if fam in best else ""
            c = choices[fam][pk][name]["choice"]
            gate_src[fam.split("|")[0]] = VR(c, True)
        for g in ("C_cueSlot[A]|hard", "C_cueSlot[B]|hard"):
            pk = next(iter(res[g]))
            gate_src[g.split("|")[0]] = res[g][pk]
        gres = {}
        score_gates(tb, gres, gate_src, sel["A_l"])
        add(name, gres, labels[name])
        log(f"[rbench score] {name} pass 2 {time.time() - t0:.0f} s")
        del tb
    best = select(table, tuners, {g: a_rule(names) for g in table if g.startswith(("A_tokDN|", "C_cueSlot[A]", "D_DGIP",
                                                                                  "gate_mm["))})
    if s1_best:
        best["S1*"] = best[s1_best]
    out = {"test": "rbench", "trunks": names, "tuned_on": tuned_on, "trunk_info": info, "tuners": tuners, "judge": list(JUDGE),
           "bars": BARS, "selection": sel, "groups": {}, "judged": {}, "seconds": round(time.time() - t0, 1),
           "constants": {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, str, tuple))}}
    for g in table:
        pk = best[g][0]
        per = table[g][pk]
        out["groups"][g] = {"pk": pk, "dev_J": best[g][1], "per_trunk": per, "pooled": pooled(list(per.values())),
                            "bars": bars_verdict(per, tuned_on_dev=tuned_on == "dev")}
    for fam, g in JUDGED.items():
        gg = s1_best if g == "S1*" else g
        if gg in out["groups"]:
            out["judged"][fam] = {"group": gg, **out["groups"][gg]}
            out["judged"][fam]["choices"] = {t: choices[gg][out["groups"][gg]["pk"]][t]["choice"] for t in names}
    out["labels"] = labels
    out["s1_grid"] = s1_grid_report(out["groups"])
    return out


def s1_grid_report(groups: dict) -> dict:
    """Per S1 cell: dev J and the judge-trunk metrics; factor marginals (mean judge TOP1 / SIB-ERR / U-NEW per level)."""
    rows = []
    for g, v in groups.items():
        if not g.startswith("S1_HWQ|"):
            continue
        cond, rho, l, cent, wh, pool = _cell(g)
        jt = [v["per_trunk"][t] for t in JUDGE if t in v["per_trunk"]]
        rows.append({"group": g, "cond": cond, "rho": rho, "l": l, "cent": cent, "wh": wh, "pool": pool, "pk": v["pk"],
                     "dev_J": v["dev_J"], "judge_TOP1": _mean([m["TOP1"] for m in jt]),
                     "judge_SIB": _mean([m["SIB_ERR"] for m in jt]), "judge_UNEW": _mean([m["U_NEW"] for m in jt]),
                     "judge_NF": _mean([m["NEVER_FETCH"] for m in jt]), "spread": _mean([m["SPREAD"] for m in jt]),
                     "bars": v["bars"]["verdict"]})
    marg = {}
    for f in ("cond", "rho", "l", "cent", "wh", "pool"):
        lv = sorted({r[f] for r in rows}, key=str)
        marg[f] = {str(x): {"dev_J": _mean([r["dev_J"] for r in rows if r[f] == x]),
                            "judge_TOP1": _mean([r["judge_TOP1"] for r in rows if r[f] == x]),
                            "judge_SIB": _mean([r["judge_SIB"] for r in rows if r[f] == x]),
                            "spread": _mean([r["spread"] for r in rows if r[f] == x])} for x in lv}
    rows.sort(key=lambda r: -(r["dev_J"] if r["dev_J"] is not None else -1e9))
    return {"rows": rows, "marginals": marg}


def _mean(v):
    v = [x for x in v if x is not None]
    return round(statistics.fmean(v), 4) if v else None


def _f(x, n=2):
    return "-" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))


def render_md(out: dict) -> str:
    L = ["# rbench: offline retrieval bench (report-only)", "",
         f"trunks {', '.join(out['trunks'])}; tuned on {out['tuned_on']} ({', '.join(out['tuners'])}); judge "
         f"{', '.join(out['judge'])}; bars: every judge trunk TOP1 >= {BARS['TOP1']}, U-NEW >= {BARS['U_NEW']}/6, "
         f"SIB-ERR <= {BARS['SIB_ERR']}", "",
         f"selection: S1 cell {out['selection']['s1_group']} {out['selection']['s1_params']}; A l* {out['selection']['A_l']}",
         "", ("WARNING: no dev trunk scored, parameters were tuned on the judge trunks; every bars verdict is marked "
              "'(tuned on judge)' and is not a pass." if out["tuned_on"] != "dev" else "bars verdicts: parameters fixed on dev."),
         "", "heard-stream rows per trunk (S1/S2/S3 heard statistics; d = model width): " + "; ".join(
             f"{t} {v['heard_rows']} rows / {v['lived_turns']} turns" for t, v in out.get("trunk_info", {}).items()) +
         ". With fewer rows than d, Sigma_H is rank-deficient and 'full' whitening is dominated by the LAM shrinkage term "
         "(full ~ diag plus shrinkage on the shared directions), so read 'full' vs 'diag' with that in mind.",
         "", "B predLift reverse term (Br) text: " + "; ".join(
             f"{t} {v['br_text']}" for t, v in out.get("trunk_info", {}).items()),
         "", "## Judged candidates (TOP1 / U-NEW / SIB-ERR / OLD-ERR / NEVER-FETCH per judge trunk)", "",
         "| scorer | group [params] | " + " | ".join(JUDGE) + " | pooled (all trunks) | spread | dev J | bars |",
         "|---|---|" + "---|" * len(JUDGE) + "---|---|---|---|"]

    def cell(m):
        return (f"{_f(m['TOP1'])} / {m['U_NEW']}/{m['U_n']} / {_f(m['SIB_ERR'])} / {m['OLD_ERR']} / "
                f"{_f(m['NEVER_FETCH'])}") if m else "-"
    for fam, v in out["judged"].items():
        p = v["pooled"]
        sp = _mean([m["SPREAD"] for m in v["per_trunk"].values()])
        L.append(f"| {fam} | {v['group']} [{v['pk']}] | " + " | ".join(cell(v["per_trunk"].get(t)) for t in JUDGE) +
                 f" | {_f(p.get('TOP1'))} / {p.get('U_NEW')}/{p.get('U_n')} / {_f(p.get('SIB_ERR'))} / {p.get('OLD_ERR')} / "
                 f"{_f(p.get('NEVER_FETCH'))} | {_f(sp, 3)} | {_f(v['dev_J'])} | {v['bars']['verdict']} |")
    L += ["", "## Every variant (dev-tuned params; pooled over all trunks)", "",
          "| group | params | TOP1 | U-NEW | SIB-ERR | OLD-ERR | NEVER-FETCH | dev J | bars |", "|---|---|---|---|---|---|---|---|---|"]
    for g, v in sorted(out["groups"].items()):
        if g.startswith("S1_HWQ|"):
            continue
        p = v["pooled"]
        L.append(f"| {g} | {v['pk']} | {_f(p.get('TOP1'))} | {p.get('U_NEW')}/{p.get('U_n')} | {_f(p.get('SIB_ERR'))} | "
                 f"{p.get('OLD_ERR')} | {_f(p.get('NEVER_FETCH'))} | {_f(v['dev_J'])} | {v['bars']['verdict']} |")
    gr = out["s1_grid"]
    L += ["", f"## S1 grid ({len(gr['rows'])} cells): top 25 by dev J (judge means; spread = std of scores over episodes)", "",
          "| cell | z0,kap | dev J | judge TOP1 | judge SIB | judge U-NEW | judge NF | spread | bars |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in gr["rows"][:25]:
        L.append(f"| {r['group']} | {r['pk']} | {_f(r['dev_J'])} | {_f(r['judge_TOP1'])} | {_f(r['judge_SIB'])} | "
                 f"{_f(r['judge_UNEW'])} | {_f(r['judge_NF'])} | {_f(r['spread'], 4)} | {r['bars']} |")
    tix = [r for r in gr["rows"] if r["cond"] == "off" and r["rho"] == "kin" and r["l"] == TIX_LAYER and
           r["cent"] == "stored" and r["wh"] == "none" and r["pool"] == "max"]
    if tix:
        r = tix[0]
        L.append(f"\ntix repro cell {r['group']}: dev J {_f(r['dev_J'])}, judge TOP1 {_f(r['judge_TOP1'])}, spread {_f(r['spread'], 4)}")
    L += ["", "S1 factor marginals (mean over cells):", ""]
    for f, lv in gr["marginals"].items():
        L.append(f"- {f}: " + "; ".join(f"{x}: J {_f(v['dev_J'])} TOP1 {_f(v['judge_TOP1'])} SIB {_f(v['judge_SIB'])} "
                                       f"spread {_f(v['spread'], 4)}" for x, v in lv.items()))
    L += ["", "## Per-question choices of the judged candidates (judge trunks; * = the catalog source)", ""]
    for t in JUDGE:
        if t not in out["labels"]:
            continue
        lab = out["labels"][t]
        fams = list(out["judged"])
        L += [f"### {t}", "", "| q | kind | src/old/sibs | " + " | ".join(fams) + " |", "|---|---|---|" + "---|" * len(fams)]
        for n, l in enumerate(lab):
            cs = []
            for fam in fams:
                c = out["judged"][fam]["choices"].get(t, [None] * len(lab))[n]
                cs.append("-" if c is None else f"{c}{'*' if c == l['src'] else ''}")
            L.append(f"| {l['text']} | {l['kind']}{'/U' if l['wall'] == 'update' else ''} | {l['src']}/{l['old']}/{l['sibs']} | "
                     + " | ".join(cs) + " |")
        L.append("")
    return "\n".join(L) + "\n"


def write_score(out: dict, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, "rbench_score")
    with open(p + ".json", "w") as fh:
        json.dump(out, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    with open(p + ".md", "w") as fh:
        fh.write(render_md(out))
    return p


# ================================================================ CLI
def build_parser():
    ap = argparse.ArgumentParser(description="rbench: offline retrieval bench (dump on GPU, score on CPU)")
    ap.add_argument("--stage", choices=("dump", "score"), required=True)
    ap.add_argument("--trunks", default=",".join(TRUNKS_DEFAULT))
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out-dir", default=OUT_DEFAULT)
    ap.add_argument("--work", default=WORK_DEFAULT)
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cuda-precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--s1-layers", default=None, help="score: restrict the S1 grid's layers (report-only speed knob)")
    return ap


def main(argv=None, cortex=None, log=print):
    a = build_parser().parse_args(argv)
    out_dir = a.out_dir if os.path.isabs(a.out_dir) else os.path.join(REPO, a.out_dir)
    names = [x.strip() for x in a.trunks.split(",") if x.strip()]
    if a.stage == "dump":
        from brain.experiments.aew_s0 import check_disjoint
        if cortex is None:
            from brain.cortex import Cortex, resolve_model
            cortex = Cortex(model_path=resolve_model(a.model), device=a.device, cuda_precision=a.cuda_precision)
        from brain.hippocampus import Hippocampus
        if float(Hippocampus.GAIN) not in GAINS:
            raise RuntimeError(f"Hippocampus.GAIN {Hippocampus.GAIN} not in GAINS {GAINS}")
        for n in names:
            spec = trunk_spec(n, a.data_root)
            check_disjoint(spec["trunk"], a.work)
            dump_trunk(spec, cortex, out_dir, a.work, log=log)
            from brain.eval.life_weekly import free_gpu
            free_gpu()
        return {"dumped": names}
    lay = [int(x) for x in a.s1_layers.split(",")] if a.s1_layers else None
    out = run_score(out_dir, names, lay, log=log)
    p = write_score(out, out_dir)
    log(f"wrote {p}.json/.md")
    for fam, v in out["judged"].items():
        log(f"{fam}: {v['group']} [{v['pk']}] pooled TOP1 {_f(v['pooled'].get('TOP1'))} U-NEW "
            f"{v['pooled'].get('U_NEW')}/{v['pooled'].get('U_n')} SIB {_f(v['pooled'].get('SIB_ERR'))} bars {v['bars']['verdict']}")
    return out


if __name__ == "__main__":
    main()
