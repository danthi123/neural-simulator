# Capability: Episodic recall
# Record: brain/research/2026-12-17-next-step-decision.md (last section: retrieval bench + HWQ EXPLORE PASS)
"""Brain(recall_choice='hwq' | 'hwq_abs' | 'hwq_led'): the hippocampal episode choice of rbench's bench winner S1_HWQ +
rule D, run by the brain itself with statistics it keeps ONLINE (switch, default OFF = None: nothing here is constructed and
Hippocampus.recall is the shipped code).

The read (shared with brain/experiments/rbench.py and lw_probe.py, which import it from here): the residual stream after
block LAYER (8), adapters OFF, of a text read from the brain's birth base, rounded to fp16 as rbench's dump stores it.
Adapters off and a fixed base mean a text's rows never change over a life, so the read can be cached per text.

What the brain keeps (RecallStats; saved in <home>/recall_stats.pt, a home without the file starts empty):
  * mu_H  = the running mean of every LIVED turn's rows. A lived turn is what hear() processed, read as rbench's dump
            reads a lived row: the ids of 'User: <heard>\\n\\n' followed by the ids of '<asst> <reply>\\n\\n' (tokenised
            separately), one forward from the base. Sum (float64) and count.
  * the cue history = per heard QUESTION turn ('?' ending, stripped text): the sum (float64) and count of its HEARD rows
            (the first n_h rows of that read = the rows of 'User: <heard>\\n\\n', the model is causal), grouped by text.
  The update runs after the reply (the turn is only lived once it is spoken), so a question never sees itself in the
  history; it is the deployable 'past' history of lw_probe (HWQ_HISTORY = 'past').

Centring (the online definition): the cue-history rows are kept RAW and centred on mu_H AT THE TIME OF USE,
    mQ(t) = mean over history rows whose text != t of (X - mu_H)  =  mean_X(others) - mu_H.
At the end of the lived stream this is exactly rbench's / lw_probe's definition (phi = X - final mu_H); in exact
arithmetic mu_H then cancels from both the cue contrast (Qraw = Xq - mean_X(others)) and the episode frame
(Ehat = normalize(X_ep - mean over all stored episode rows)), so it only enters when the leave-one-out history is empty
(Qraw = Xq - mu_H; mu_H = 0 before the first lived turn). Parity drift on the saved dumps: tests/test_recall_choice.py.

The choice on a question turn ('?' ending): salience-pooled cosine of the contrasted cue rows against every candidate's
frame-centred episode rows (candidates: stored, not permanent, not excluded), rule D (robust z of the best >= Z0, else
abstain; among near-ties within KAP * MAD of the best, the newest created). Chosen -> that episode, similarity = its
pooled score, the shipped use update (unless FREEZE_USE). Abstain -> 'hwq': the shipped recall runs; 'hwq_abs': the
shipped recall runs, and its winner is kept only if PERMANENT (the taught self-knowledge, never an HWQ candidate: an
identity question stays answerable as shipped); a lived winner is dropped with no use trace -> no episode (None, best
pooled score). No candidate -> the shipped recall in
both modes. Non-question turns: the shipped recall, unchanged.

Mode 'hwq_led' (hippocampus-led speech; brain/research/2026-12-18-leak-research-round.md section 2 + the CPU check at
its end): the same cell, salience pooling, rule D and newest near-tie, but the candidates are ALL stored episodes, the
PERMANENT ones included (the CPU check: the cell picks a permanent episode on 16/16 identity rows, 0/120 told, 0/48
never/dup). The outcome sets which cortex speaks the reply (Brain._speak_turn): took 'permanent' -> that episode, slept
adapters ON (self-knowledge lives in the consolidated store); took 'lived' -> that episode, the reply (and, with the
blend, its draft) spoken with the slept adapters OFF (Brain.cortex.consolidated_on False for _say only, restored by
_say's finally; the birth cortex speaks with the reinstated episode); took 'abstain' (rule D abstains, or no candidate)
-> the shipped recall, adapters as configured. last["adapters_on"] = the reply's actual setting. Non-question turns:
the shipped path. 'hwq' / 'hwq_abs' are unchanged.

Scope: the choice runs only while the chooser is `active`, which Brain.hear sets around its own speaking turn. Every
other Hippocampus.recall caller (the night's dream-question recall, any experiment) gets the shipped recall.

Permanent episodes in mode 'hwq' (as lw_probe's measured hwq arm, whose R 9->12 lift includes it): they enter the frame
mean mE but are never candidates, so a non-abstaining HWQ pick (z >= Z0) answers an identity question with a lived
episode (12-18 lw_probe s42 / s102: "What's your name?" -> a lived 'name' telling at z 8 / 13; the identity rows were
still judged ok). Read identity rows separately when judging a run (life_weekly recall_choice_engagement 'identity').

The birth inquiry lesson (Brain._live_inquiry_at_birth) is rewound from the statistics as from the turn count: the
rbench dumps / lw_probe's lived stream never contain it.

Cost: `cost` counts the online update (observe: one adapters-off forward of the lived turn + the float64 sums) and the
row reads of the choice (episodes on the first question after a Brain opens, then new episodes and new cues); hear()
puts the turn's milliseconds in info['recall_choice_ms']. Per question, decide() is O(all stored episode rows): with E
episodes of R rows in all, a cue of T rows and width C it centres every episode row on mu_H and the frame mean mE
(O(R C)) and scores every candidate (T x R_i cosines, O(T R C) in all), so the choice grows linearly with the store
(the read of an uncached text is one adapters-off forward of that text). The row cache (`_rows`, text -> fp16 rows) is
bounded at ROW_CACHE_MAX texts (512) and SCAN-RESISTANT (choose() reads every stored episode in stored order on every
question, a cyclic scan under which an LRU above the cap would hit nothing and cost E forwards per question): below the
cap nothing is dropped and the choice and its reads are exactly the unbounded cache's (a text's rows never change, so a
text read again gives the same rows; tested). When a new text arrives at a full cache, the texts no longer live (not a
stored episode of this choice, nor its cue: forgotten episodes, old cues) are dropped once per choice (cost evicted_n);
if the cache is still full, the new text is read but not kept (cost uncached_n), so a stable subset of at most
ROW_CACHE_MAX texts keeps hitting and a question costs about (E - ROW_CACHE_MAX + 1) forwards, not E. The first time the
cache is full, a warning says so (cost cache_full True).

Bootstrap (HwqChooser.bootstrap; Brain.__init__ when <home>/recall_stats.pt is missing): an old home lived with the
switch off, or a fresh home, has no saved statistics. They are rebuilt from the brain's own stored LIVED (non-permanent)
episodes in stored order, each read as a lived turn is (from the birth base, adapters off, layer LAYER): an episode stored
in the lived format '<heard>\n\nAssistant: <reply>' as that exchange (lived_ids), a telling stored as text as its heard
rows only ('User: <text>\n\n'). The stored text's speaker tag ('User: ', Hippocampus.store) is stripped first, so the
heard text and its cue key are the ones observe() sees live (an all-lived-format store gives exactly the live
statistics; tested). Deterministic (forwards only, no RNG). A fresh home has no lived episode: nothing is
read and the statistics stay empty (exactly the pre-bootstrap state). The record is `bootstrapped` = {episodes, rows,
cues}, also kept in the statistics (RecallStats.bootstrapped, saved in recall_stats.pt only when an episode was read), so
every choice record of those statistics, after a reopen too, carries stats_bootstrapped True. Brain runs it BEFORE a
restart night (whose save then writes the bootstrapped statistics).

Assembly-resolved tie (Brain(recall_assembly_tie=True), default off: HwqChooser.tie None and RecallStats.assembly None,
the code paths and the saved file exactly as without it): choose() hands rule D's outcome to the tie
(brain/assembly_tie.py, design 2), which may replace an abstention by the newest of a linked lived pair; recall() adds the
tie's per-cue record as last['asm'] (and superseded True on a fire). RecallStats.assembly is the pair table the last
night built, saved in recall_stats.pt only when set.
"""
from __future__ import annotations

import os
import time

import torch
import torch.nn.functional as F

MODES = ("hwq", "hwq_abs", "hwq_led")
LAYER = 8          # rbench selection S1_HWQ|off|res|l8|hf|none|sal (lw_probe.HWQ_CELL; pinned by a test)
Z0, KAP = 2.0, 1.0
POOL = "sal"
UNIVERSAL_COS = 0.999
STATS_FILE = "recall_stats.pt"
STATS_VERSION = 1
EPISODE_SPEAKER = "User: "   # the speaker tag Hippocampus.store puts before a lived episode's text (stripped on bootstrap)
ROW_CACHE_MAX = 512   # the chooser's row cache: at most this many texts (scan-resistant); host constant, a memory bound only


# ================================================================ the read (moved from rbench; rbench re-exports it)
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


def read_rows(plastic, base, ids, layer: int, cast_base=None) -> torch.Tensor:
    """(T, C) residual rows after block `layer` of token ids read from `base`, adapters OFF, rounded to fp16 (then
    float) as rbench's dump stores them. cast_base: `base` already cast by Reader.cast (saves the cast per read)."""
    R = Reader(plastic)
    st = cast_base if cast_base is not None else R.cast(base)
    with ResTap(plastic, [layer]) as rt:
        R.fwd(ids, st, False)
    return rt.rows[layer].half().float()


# ================================================================ rbench's S1 pieces (moved; rbench re-exports them)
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


def salience(a: torch.Tensor) -> torch.Tensor:
    """pi_t = softmax(2 (a_t - mean a)/std a); uniform for one token or zero spread."""
    if a.numel() <= 1 or float(a.std()) == 0.0:
        return torch.full_like(a, 1.0 / max(a.numel(), 1))
    return torch.softmax(2.0 * (a - a.mean()) / a.std(), 0)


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


# ================================================================ online statistics
def lived_ids(encode, heard: str, said: str, asst: str = "Assistant:") -> tuple:
    """(ids, n_h) of one lived turn, exactly as rbench.dump_brain / lw_probe.hwq_keys encode an 'lv:' row."""
    ih = list(encode(f"User: {heard}\n\n"))
    return ih + list(encode(f"{asst} {said.strip()}\n\n")), len(ih)


class RecallStats:
    """The brain's own running statistics of its lived stream (see the module doc). float64 sums, CPU."""

    def __init__(self, layer: int = LAYER):
        self.layer = int(layer)
        self.mu_sum = None          # (C,) float64
        self.mu_n = 0
        self.turns = 0
        self.cue = {}               # stripped question text -> [sum (C,) float64, n rows, occurrences]
        self.bootstrapped = None    # {episodes, rows, cues} when these statistics began as a bootstrap (module doc)
        # Brain(recall_assembly_tie): the pair table the last night built (brain.assembly_tie.night_build; plain lists and
        # floats). None = none built (always so with the switch off: the saved file is then unchanged)
        self.assembly = None
        # Brain(recall_schema): the night's schema links (brain.recall_schema.night_links; plain lists). None = none built
        # (always so with the switch off: the saved file is then unchanged)
        self.schema = None

    def add(self, rows: torch.Tensor, n_h: int, heard: str, asked=None):
        """One lived turn: rows = its (T, C) read (heard + said), n_h = its heard rows."""
        X = rows.double()
        s = X.sum(0)
        self.mu_sum = s if self.mu_sum is None else self.mu_sum + s
        self.mu_n += int(X.shape[0])
        self.turns += 1
        t = heard.strip()
        if (t.endswith("?") if asked is None else asked):
            h = X[:n_h].sum(0)
            if t in self.cue:
                c = self.cue[t]
                c[0], c[1], c[2] = c[0] + h, c[1] + int(n_h), c[2] + 1
            else:
                self.cue[t] = [h, int(n_h), 1]

    def mu(self, C: int | None = None) -> torch.Tensor:
        """mu_H (float32); zeros before the first lived turn (C needed then)."""
        if self.mu_n == 0:
            return torch.zeros(C if C is not None else 0)
        return (self.mu_sum / self.mu_n).float()

    def mQ(self, text: str, mu: torch.Tensor):
        """Leave-one-out cue-history mean in the centred space (every history row whose text != text), centred on `mu`
        (mu_H now). None when the history is empty; zeros when only this text is in it (S1Space.mQ's convention)."""
        if not self.cue:
            return None
        t = text.strip()
        s, n = None, 0
        for k, (cs, cn, _) in self.cue.items():
            if k == t:
                continue
            s = cs if s is None else s + cs
            n += cn
        if n == 0:
            return torch.zeros_like(mu)
        return (s / n).float() - mu

    def copy(self) -> "RecallStats":
        o = RecallStats(self.layer)
        o.mu_sum = None if self.mu_sum is None else self.mu_sum.clone()
        o.mu_n, o.turns = self.mu_n, self.turns
        o.cue = {k: [v[0].clone(), v[1], v[2]] for k, v in self.cue.items()}
        o.bootstrapped = None if self.bootstrapped is None else dict(self.bootstrapped)
        o.assembly = self.assembly   # never mutated in place (a night replaces it whole)
        o.schema = self.schema       # likewise
        return o

    def state(self) -> dict:
        return {"version": STATS_VERSION, "layer": self.layer, "mu_sum": self.mu_sum, "mu_n": self.mu_n,
                "turns": self.turns, "cue": [{"text": k, "sum": v[0], "n": v[1], "count": v[2]} for k, v in self.cue.items()],
                # the bootstrap's record, only when it read an episode (a never-bootstrapped file is unchanged)
                **({"bootstrapped": dict(self.bootstrapped)} if self.bootstrapped else {}),
                # the night's pair table (Brain(recall_assembly_tie) only; a file without it is unchanged)
                **({"assembly": self.assembly} if self.assembly is not None else {}),
                # the night's schema links (Brain(recall_schema) only; a file without it is unchanged)
                **({"schema": self.schema} if self.schema is not None else {})}

    @classmethod
    def from_state(cls, d: dict) -> "RecallStats":
        if int(d.get("version", 0)) != STATS_VERSION:
            raise ValueError(f"recall stats version {d.get('version')!r}, expected {STATS_VERSION}")
        o = cls(int(d["layer"]))
        o.mu_sum = None if d["mu_sum"] is None else d["mu_sum"].double()
        o.mu_n, o.turns = int(d["mu_n"]), int(d["turns"])
        o.cue = {c["text"]: [c["sum"].double(), int(c["n"]), int(c["count"])] for c in d["cue"]}
        o.bootstrapped = dict(d["bootstrapped"]) if d.get("bootstrapped") else None
        o.assembly = d.get("assembly")
        o.schema = d.get("schema")
        return o

    def save(self, home: str):
        tmp = os.path.join(home, STATS_FILE + ".tmp")
        torch.save(self.state(), tmp)
        os.replace(tmp, os.path.join(home, STATS_FILE))

    @classmethod
    def load(cls, home: str, layer: int = LAYER) -> "RecallStats":
        """The home's saved statistics, or empty ones when the home has none."""
        p = os.path.join(home, STATS_FILE)
        if not os.path.exists(p):
            return cls(layer)
        o = cls.from_state(torch.load(p, weights_only=False))
        if o.layer != int(layer):
            raise ValueError(f"{p}: statistics of layer {o.layer}, the chooser reads layer {layer}")
        return o


# ================================================================ the choice
def decide(stats: RecallStats, ep_rows: list, created: list, cand: list, Xq: torch.Tensor, text: str,
           z0: float = Z0, kap: float = KAP, want_rank: bool = False) -> tuple:
    """The S1_HWQ choice for one cue from the online statistics. ep_rows: (T_i, C) rows of EVERY stored episode (the
    frame mean mE is over all of them, as rbench); created: every episode's created time; cand: candidate indices.
    -> (episode index or None, info)."""
    info = {"n_cand": len(cand), "z": None, "near": None, "score": None, "second": None, "argmax": None,
            "mu_rows": stats.mu_n, "history_rows": sum(v[1] for v in stats.cue.values())}
    if not cand:
        return None, {**info, "why": "no candidate episode"}
    mu = stats.mu(Xq.shape[1])
    PE = [X - mu for X in ep_rows]
    mE = torch.cat(PE).mean(0)
    Ehat = [F.normalize(PE[i] - mE, dim=1) for i in cand]
    P = Xq - mu
    m = stats.mQ(text, mu)
    Qraw = P - m if m is not None else P
    s, _, _, _ = pool_scores(Qraw, F.normalize(Qraw, dim=1), Ehat, POOL)
    cr = [created[i] for i in cand]
    pos = rule_D(s, cr, z0, kap)
    med = qmedian(s)
    mad = qmedian((s - med).abs())
    b = int(torch.argmax(s))
    ranked = sorted((float(x) for x in s), reverse=True)
    near_idx = [cand[k] for k in range(len(s)) if float(s[k]) >= ranked[0] - kap * mad]   # rule D's near-tie set G
    info.update(z=(ranked[0] - med) / (1.4826 * mad + 1e-6), near=len(near_idx),
                score=ranked[0], second=ranked[1] if len(ranked) > 1 else None, argmax=cand[b], near_idx=near_idx)
    if want_rank:   # Brain(recall_seq_k): the candidates by pooled score, best first (stable; only with the switch on)
        order = sorted(range(len(s)), key=lambda k: (-float(s[k]), k))
        info["ranked"] = [cand[k] for k in order]
    if pos is None:
        return None, {**info, "why": "abstain"}
    return cand[pos], {**info, "why": None, "score": float(s[pos])}


def supersession(eps: list, j, near_idx) -> dict:
    """The brain-native supersession signal (hwq_led records it on every choice; Brain(recall_sup_gain) reads it): rule
    D's near-tie set G already says that several stored episodes compete for this cue. n_near_lived = the LIVED (not
    permanent) episodes in G; superseded = a lived winner that is the newest of >= 2 lived episodes in G (a later telling
    of what an older lived episode also answers). An abstention or a permanent winner is never superseded."""
    lived = [i for i in near_idx if not eps[i].permanent]
    sup = j is not None and not eps[j].permanent and len(lived) >= 2 and j in lived \
        and all(eps[j].created >= eps[i].created for i in lived)
    return {"n_near_lived": len(lived), "superseded": bool(sup)}


def chain_head(eps: list, a: int, near_idx) -> tuple:
    """Co-reference version chain (Brain(corefer_supersede), r1_math2): follow the 'supersedes' edges (ep.supersedes,
    [{"idx", ...}], written at the telling's store) from episode `a` to the newest superseder INSIDE the near set G
    (`near_idx`). Several superseders in G: the newest created. -> (head, path); with no edge inside G, (a, [a])."""
    G = [i for i in (near_idx or ())]
    path, cur = [a], a
    while True:
        nxt = [i for i in G if i not in path and any(x.get("idx") == cur for x in (getattr(eps[i], "supersedes", None) or []))]
        if not nxt:
            return cur, path
        cur = max(nxt, key=lambda i: (eps[i].created, i))
        path.append(cur)


class HwqChooser:
    """The Hippocampus.recall hook (Hippocampus.choice) of Brain(recall_choice=...). Holds the online statistics, a
    cache of episode / cue rows by text (adapters off from the fixed birth base: a text's rows never change), and the
    last question turn's engagement record (`last`)."""

    def __init__(self, mode: str, plastic_of, encode, asst: str = "Assistant:", stats: RecallStats | None = None,
                 layer: int | None = None, z0: float = Z0, kap: float = KAP):
        if mode not in MODES:
            raise ValueError(f"recall_choice must be None or one of {MODES}, not {mode!r}")
        self.mode, self.plastic_of, self.encode, self.asst = mode, plastic_of, encode, asst
        self.layer = LAYER if layer is None else int(layer)
        self.stats = stats if stats is not None else RecallStats(self.layer)
        self.z0, self.kap = float(z0), float(kap)
        self._rows = {}              # text -> fp16 rows (episodes and cues), bounded at cache_max texts (scan-resistant)
        self.cache_max = ROW_CACHE_MAX
        self._live, self._pruned = None, False   # choose(): the texts this choice reads; dropped once per choice
        self.bootstrapped = None     # Brain sets it via bootstrap(): {episodes, rows, cues} (None = statistics loaded)
        self.chain = False           # Brain(corefer_supersede): resolve a fired choice to its version-chain head (choose)
        self.last = None
        self.active = False  # Brain.hear sets it around its own speaking turn; Hippocampus.recall consults it
        self.stats_missing = False   # Brain sets it: a lived home (turns > 0) opened without saved statistics
        # Brain(recall_assembly_tie): a brain.assembly_tie.AssemblyTie resolving rule-D abstentions (None = off: choose()
        # and recall() are exactly the code without it, and no record gains 'asm')
        self.tie = None
        self._asm_last = None
        self.schema = False          # Brain(recall_schema): schema-relative contrast on a fired choice (False = off: choose() unchanged)
        self._schema_last = None
        self.seq_k = None            # Brain(recall_seq_k): when set, decide() also ranks the candidates (record 'seq_ranked')
        self.cost = {"observe_n": 0, "observe_s": 0.0, "read_n": 0, "read_s": 0.0, "choose_n": 0, "choose_s": 0.0}

    def _read(self, base, text: str) -> torch.Tensor:
        r = self._rows.get(text)
        if r is None:
            t0 = time.perf_counter()
            r = read_rows(self.plastic_of(), base, list(self.encode(text)), self.layer).half()
            self._keep(text, r)
            self.cost["read_n"] += 1
            self.cost["read_s"] += time.perf_counter() - t0
        return r.float()

    def _keep(self, text: str, r: torch.Tensor):
        """Scan-resistant bound (module doc, Cost): below the cap, keep; at the cap, drop the texts no longer live
        (once per choice), then keep only if there is room, else read uncached (a stable subset keeps hitting)."""
        if len(self._rows) >= self.cache_max and self._live is not None and not self._pruned:
            self._pruned = True
            for k in [k for k in self._rows if k not in self._live]:
                del self._rows[k]
                self.cost["evicted_n"] = self.cost.get("evicted_n", 0) + 1
        if len(self._rows) < self.cache_max:
            self._rows[text] = r
            return
        self.cost["uncached_n"] = self.cost.get("uncached_n", 0) + 1
        if not self.cost.get("cache_full"):
            import warnings
            self.cost["cache_full"] = True
            warnings.warn(f"recall_choice: the row cache is full ({self.cache_max} live texts); texts past it are read "
                          f"uncached (one adapters-off forward each, every question)")

    def bootstrap(self, base, texts: list) -> dict:
        """Statistics from the brain's own stored lived episodes (texts, in stored order) when no saved statistics
        exist (module doc, Bootstrap). Adds to self.stats; -> and sets self.bootstrapped = {episodes, rows, cues}."""
        sep = "\n\nAssistant: "
        for text in texts:
            # Episode.text is stored as f"{speaker}: {text}" (Hippocampus.store; every lived episode is the user's):
            # the speaker tag is stripped so the read and the cue key are the live ones (observe(heard=the raw text))
            text = text.removeprefix(EPISODE_SPEAKER)
            heard, cut, said = text.partition(sep)
            if cut:
                ids, n_h = lived_ids(self.encode, heard, said, self.asst)
            else:
                heard = text.strip()
                ids = list(self.encode(f"User: {heard}\n\n"))
                n_h = len(ids)
            self.stats.add(read_rows(self.plastic_of(), base, ids, self.layer), n_h, heard)
        self.bootstrapped = {"episodes": len(texts), "rows": self.stats.mu_n, "cues": len(self.stats.cue)}
        if texts:   # kept with the statistics (recall_stats.pt), so a reopened home still says they began as a bootstrap
            self.stats.bootstrapped = dict(self.bootstrapped)
        return self.bootstrapped

    def observe(self, base, heard: str, said: str, asked=None):
        """The online update after one lived turn (hear() calls it after the reply)."""
        t0 = time.perf_counter()
        ids, n_h = lived_ids(self.encode, heard, said, self.asst)
        rows = read_rows(self.plastic_of(), base, ids, self.layer)
        self.stats.add(rows, n_h, heard, **({} if asked is None else {"asked": asked}))
        dt = time.perf_counter() - t0
        self.cost["observe_n"] += 1
        self.cost["observe_s"] += dt
        return dt

    def choose(self, hippo, base, cue_text: str, speaker: str = "User", exclude=()) -> tuple:
        eps = hippo.episodes
        ex = set(exclude or ())
        led = self.mode == "hwq_led"   # hippocampus-led speech: the permanent self-knowledge competes too
        cand = [i for i, e in enumerate(eps) if (led or not e.permanent) and i not in ex]
        if not cand:
            return None, {"why": "no candidate episode", "n_cand": 0, "z": None, "near": None, "score": None}
        texts = [f"{e.text}\n\n" for e in eps]
        cue = f"{speaker}: {cue_text}\n\n"
        self._live, self._pruned = set(texts) | {cue}, False
        try:
            ep_rows = [self._read(base, t) for t in texts]
            Xq = self._read(base, cue)
        finally:
            self._live = None
        j, info = decide(self.stats, ep_rows, [float(e.created) for e in eps], cand, Xq, cue_text, self.z0, self.kap,
                         **({} if self.seq_k is None else {"want_rank": True}))
        if self.schema:
            self._schema_last = None
        if self.schema and j is not None:   # Brain(recall_schema): stage 2 of schema-relative contrast on a fired choice
            from brain import recall_schema as _rs
            srec = _rs.stage2(self.stats, ep_rows, [float(e.created) for e in eps], cand, Xq, cue_text, info,
                              _rs.neighbours(self.stats.schema, eps), [bool(e.permanent) for e in eps], self.kap)
            srec["stage1"] = j
            if srec["engaged"]:
                srec["moved"] = srec["winner"] != j
                j = srec["winner"]
            self._schema_last = srec
        if self.tie is not None:   # Brain(recall_assembly_tie): a rule-D abstention on a linked lived pair -> its newest
            rec = self._asm_last = self.tie.consider(self, hippo, base, cue_text, speaker, exclude, j, info)
            if rec["fired"]:
                j, info = rec["winner"], {**info, "why": None, "score": rec["winner_score"]}
        if self.chain and j is not None and info.get("argmax") is not None:   # co-reference chain (default OFF: not run)
            head, path = chain_head(eps, info["argmax"], info.get("near_idx"))
            info = {**info, "chain": {"argmax": info["argmax"], "head": head, "path": path, "rule_d": j,
                                      "moved": len(path) > 1 and head != j}}
            if len(path) > 1:
                j = head
        return j, info

    def recall(self, hippo, cortex, base, cue_text: str, speaker: str = "User", exclude=(), question: bool = True):
        """-> (episode, similarity) / (None, score) to return from Hippocampus.recall, or None = run the shipped recall."""
        from brain import clock
        t0 = time.perf_counter()
        self._asm_last = None
        self._schema_last = None
        j, info = self.choose(hippo, base, cue_text, speaker, exclude)
        self.cost["choose_n"] += 1
        self.cost["choose_s"] += time.perf_counter() - t0
        abst = info["why"] == "abstain"
        if self.mode == "hwq_led":   # which memory system leads the reply (Brain._speak_turn reads took)
            took = ("permanent" if hippo.episodes[j].permanent else "lived") if j is not None else "abstain"
        else:
            took = "chosen" if j is not None else ("none" if abst and self.mode == "hwq_abs" else "original")
        self.last = {"q": cue_text, "mode": self.mode, "chosen": j, "abstained": abst, "took": took,
                     "text": hippo.episodes[j].text if j is not None else None,
                     **{k: info.get(k) for k in ("why", "z", "near", "score", "second", "argmax", "n_cand", "mu_rows",
                                                 "history_rows")}}
        if self.chain:   # Brain(corefer_supersede): the chain record of this choice (key only with the switch on)
            self.last["chain"] = info.get("chain")
        if self.mode == "hwq_led":   # the request; Brain._speak_turn overwrites it with the reply's actual setting
            self.last.update(supersession(hippo.episodes, j, info.get("near_idx") or ()))
            self.last["adapters_on"] = took != "lived"
        if self.seq_k is not None:   # r2_math1: the pooled-score ranking of this cue's candidates (key only with the switch on)
            self.last["seq_ranked"] = info.get("ranked")
        if self.schema:   # Brain(recall_schema): the stage-2 record of this choice (key only with the switch on)
            self.last["schema"] = self._schema_last
        if self.stats_missing:
            self.last["stats_missing"] = True
        if (self.bootstrapped and self.bootstrapped["episodes"]) or self.stats.bootstrapped:
            self.last["stats_bootstrapped"] = True
        if self.tie is not None:   # Brain(recall_assembly_tie): the per-cue record (fired, G, pair z, mutual_nn, winner)
            rec = self._asm_last
            self.last["asm"] = rec
            if rec is not None and rec["fired"] and rec["pick"] == "newest":
                self.last["superseded"] = True
        if took == "none":   # hwq_abs: the self-knowledge (never a candidate) answers when the shipped recall would
            snap = [(e.uses, e.strength, e.last_used) for e in hippo.episodes]
            fetch = getattr(hippo, "last_fetch", None)
            self.active = False
            try:
                ep, sim = hippo.recall(cortex, base, cue_text, speaker, question, exclude)
            finally:
                self.active = True
            if ep is not None and ep.permanent:
                self.last.update(took="self", text=ep.text,   # 'chosen' stays the HWQ choice (None)
                                 self_episode=next(i for i, e in enumerate(hippo.episodes) if e is ep))
                return ep, sim
            for e, (u, st, lu) in zip(hippo.episodes, snap):   # a lived winner is not fetched: no use trace
                e.uses, e.strength, e.last_used = u, st, lu
            if hasattr(hippo, "last_fetch"):
                hippo.last_fetch = fetch
        if j is not None:
            ep = hippo.episodes[j]
            if not hippo.FREEZE_USE:      # the shipped use update of a fetch
                ep.uses += 1
                ep.strength += hippo.USE_BOOST
                ep.last_used = clock.now()
            return ep, float(info["score"])
        if took == "none":
            return None, float(info["score"])
        return None                       # fall through: the shipped recall runs
