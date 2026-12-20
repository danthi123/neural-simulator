# Capability: Episodic recall
# Record: brain/research/2026-12-19-corrected-facts-round.md (section 5, mode B: assembly-resolved tie; Step 0c arms)
# Expected-fail: CONFIRM pending (brain/research/2026-12-19-asm-confirm-prereg.md); sibling pairs pass the assembly test
# (DG separation prerequisite, PREREQUISITES D.12); no default
"""Assembly-resolved tie (mode B of the corrected-facts round): when rule D abstains on a near tie of exactly two LIVED
tellings that the store itself links (mutual nearest neighbours under trace-to-trace completion, pair robust z >= Z0),
the abstention is resolved to one member of the pair.

Two users, both default OFF:
  * Brain(recall_assembly_tie=True) (switch; needs recall_choice 'hwq' / 'hwq_led', else off with a recorded reason):
    design 2 ('asm', newest), set on the chooser as HwqChooser.tie; brain/brain.py imports this module only when the
    switch is on. The pair table is built at the END OF EACH NIGHT from the brain's own store (night_build) and kept in
    the recall statistics (RecallStats.assembly, saved in recall_stats.pt); waking looks it up by the store's key. When
    there is no night table, or the store changed since the night (a telling heard after it), the table is built lazily
    from the current store, exactly as the probe arms do, and every record says which (record 'table').
  * the lw_probe arms 'asm' / 'asm3' / 'asm_old' (lw_probe.asm_patch, around HwqChooser.choose / recall). They read
    trunks read-only and always build lazily (use_night False), so a probe arm on a trunk lived with the switch is an
    independent rebuild of the night's table (the Brain-vs-probe parity test rests on it).

The arithmetic is asm0b's (the Step 0b held-out firing check), moved here unchanged:
  * trace_matrix   = _scratch_cf/s0/asm0b_read.py's (= _scratch_cf/ee.py): each stored episode's layer-8 rows, centred on
                     mu_H and the frame mean mE over every stored episode (permanent included), sal-pooled as the cue
                     against every OTHER episode's frame-centred rows -> M[i][k] (diagonal NaN).
  * pair_table     = _scratch_cf/s0/asm0b_gate.py pair_table (= pairz.py / rules.py asm()): lived episodes only,
                     symmetric strength 0.5 (M[a][b] + M[b][a]), robust z over ALL lived pairs (median / 1.4826 MAD, no
                     epsilon), mutual NN (each member's highest-M lived partner is the other); an assembly = mnn and z >= Z0.
  * collapsed_z    = asm0b_gate's zc: (best score - median of the scores outside G) / (1.4826 MAD of those + 1e-6).
  * fire           = design 2 (d2): rule D abstains, |G| == 2, both lived, G is an assembly. design 3 (d3): d2 and
                     zc >= Z0. The winner is rule D's tie-break, the newest in G (max (created, score)); 'old' picks the
                     other (older) member of G (the asm_old control).
Z0 is rule D's (recall_choice.Z0 = 2.0): no new constant.

The pair table is a pure function of the stored episodes (mu_H cancels from both the cue and the frame up to rounding); the
probe computes it once per store at its first use (at the probe's first question, from the trunk's own statistics, as
asm0b read it) and caches it by the store's texts. Plan 5 has it "built in the night and cached in recall_stats": the
Brain switch does that (night_build), with the lazy build as the fallback above.
"""
from __future__ import annotations

import hashlib
import math
import time

import torch
import torch.nn.functional as F

from brain import recall_choice as RC

Z0 = RC.Z0
DESIGNS = ("asm", "asm3", "asm_old")
NIGHT_VERSION = 1   # the persisted night table's layout (RecallStats.assembly)


# ================================================================ asm0b's statistics (python floats, as asm0b_gate)
def med(x) -> float:
    x = sorted(x)
    n = len(x)
    return x[n // 2] if n % 2 else 0.5 * (x[n // 2 - 1] + x[n // 2])


def med_mad(v) -> tuple:
    m = med(v)
    return m, med([abs(a - m) for a in v])


def _rz(x: float, m: float, mad: float) -> float:
    """asm0b's pair z, (x - m) / (1.4826 MAD) with no epsilon; a zero MAD (never on real stores) gives +-inf / 0."""
    if mad == 0:
        return math.inf if x > m else (-math.inf if x < m else 0.0)
    return (x - m) / (1.4826 * mad)


# ================================================================ the store's own trace-to-trace completion
def trace_matrix(ep_rows: list, mu: torch.Tensor) -> list:
    """asm0b_read's M: Qraw_i = (X_i - mu) - mE, sal pooling against every other Ehat_k (mE over every stored episode).
    ep_rows: (T_i, C) rows of every stored episode; mu: mu_H (C,). -> E x E list of floats, diagonal NaN."""
    PE = [X - mu for X in ep_rows]
    mE = torch.cat(PE).mean(0)
    Eh = [F.normalize(P_ - mE, dim=1) for P_ in PE]
    E = len(ep_rows)
    M = [[float("nan")] * E for _ in range(E)]
    for i in range(E):
        Qr = PE[i] - mE
        others = [k for k in range(E) if k != i]
        if not others:
            continue
        sc = RC.pool_scores(Qr, F.normalize(Qr, dim=1), [Eh[k] for k in others], "sal")[0]
        for kk, k in enumerate(others):
            M[i][k] = float(sc[kk])
    return M


def pair_table(M: list, perm: list, z0: float = Z0) -> tuple:
    """asm0b_gate.pair_table: -> (tab {frozenset(a, b): {a, b, strength, z, mnn}}, assemblies {frozenset}, nn {i: j})."""
    L = [i for i in range(len(M)) if not perm[i]]
    sym = {(a, b): 0.5 * (M[a][b] + M[b][a]) for a in L for b in L if a < b}
    if not sym:
        return {}, set(), {}
    m, mad = med_mad(list(sym.values()))
    nn = {i: max((j for j in L if j != i), key=lambda j: M[i][j]) for i in L}
    tab = {}
    for (a, b), x in sym.items():
        tab[frozenset((a, b))] = {"a": a, "b": b, "strength": x, "z": _rz(x, m, mad),
                                  "mnn": nn[a] == b and nn[b] == a}
    asm = {k for k, v in tab.items() if v["mnn"] and v["z"] >= z0}
    return tab, asm, nn


def collapsed_z(s_ep: dict, G) -> float:
    """asm0b_gate's zc over the candidate scores s_ep {episode index: pooled score}: the best score against the
    median / MAD of the scores OUTSIDE G (+1e-6, as rule D)."""
    rest = [v for k, v in s_ep.items() if k not in G]
    if not rest:
        return math.inf
    mr, madr = med_mad(rest)
    return (max(s_ep.values()) - mr) / (1.4826 * madr + 1e-6)


def full_scores(stats, ep_rows: list, cand: list, Xq: torch.Tensor, text: str) -> list:
    """recall_choice.decide's pooled score of every candidate (same arithmetic; decide does not return the vector)."""
    if not cand:
        return []
    mu = stats.mu(Xq.shape[1])
    PE = [X - mu for X in ep_rows]
    mE = torch.cat(PE).mean(0)
    Ehat = [F.normalize(PE[i] - mE, dim=1) for i in cand]
    P = Xq - mu
    m = stats.mQ(text, mu)
    Qraw = P - m if m is not None else P
    s = RC.pool_scores(Qraw, F.normalize(Qraw, dim=1), Ehat, RC.POOL)[0]
    return [float(x) for x in s]


def fire(abstain: bool, G, perm: list, created: list, s_ep: dict, tab: dict, asm: set, z0: float = Z0) -> dict:
    """The design 2 / design 3 columns of asm0b_gate for one cue. -> {G_lived, pair (or None), d2, d3, zc, newest, older}."""
    G = list(G or ())
    Gl = [g for g in G if not perm[g]]
    key = frozenset(G) if len(G) == 2 else None
    p = tab.get(key) if key is not None and len(Gl) == 2 else None
    d2 = bool(abstain and len(G) == 2 and len(Gl) == 2 and key in asm)
    zc = collapsed_z(s_ep, G) if s_ep else None
    d3 = bool(d2 and zc is not None and zc >= z0)
    newest = older = None
    if len(G) == 2 and all(g in s_ep for g in G):
        newest = max(G, key=lambda g: (created[g], s_ep[g]))
        older = next(g for g in G if g != newest)
    return {"G_lived": len(Gl), "pair": None if p is None else {"z": p["z"], "mnn": p["mnn"], "strength": p["strength"]},
            "d2": d2, "d3": d3, "zc": zc, "newest": newest, "older": older}


def store_key(texts: list, perm: list) -> str:
    """The store a pair table belongs to: sha256 over every stored episode's read text and permanent flag, in order."""
    h = hashlib.sha256()
    for t, p in zip(texts, perm):
        h.update(b"P" if p else b"L")
        h.update(t.encode())
        h.update(b"\x00")
    return h.hexdigest()


def _store(eps) -> tuple:
    """(texts, perm, created) of a store, as the chooser reads it (texts = the read text f"{e.text}\n\n")."""
    return [f"{e.text}\n\n" for e in eps], [bool(e.permanent) for e in eps], [float(e.created) for e in eps]


def pack(t: tuple, key: str, z0: float, n_eps: int, night, build_s: float) -> dict:
    """A pair table (tab, asm, nn) as plain lists / floats, for RecallStats.assembly (recall_stats.pt)."""
    tab, _, nn = t
    return {"version": NIGHT_VERSION, "rule": "d2", "z0": float(z0), "key": key, "n_episodes": int(n_eps),
            "night": night, "build_s": round(float(build_s), 4),
            "pairs": [[int(v["a"]), int(v["b"]), float(v["strength"]), float(v["z"]), bool(v["mnn"])]
                      for v in tab.values()],
            "nn": [[int(i), int(j)] for i, j in nn.items()]}


def unpack(d: dict) -> tuple:
    """RecallStats.assembly -> (tab, asm, nn), the values pair_table returned (assemblies recomputed with d's z0)."""
    tab = {frozenset((a, b)): {"a": a, "b": b, "strength": x, "z": z, "mnn": m} for a, b, x, z, m in d["pairs"]}
    asm = {k for k, v in tab.items() if v["mnn"] and v["z"] >= d["z0"]}
    return tab, asm, {int(i): int(j) for i, j in d["nn"]}


def store_table(chooser, eps, base, z0: float = Z0) -> tuple:
    """The pair table of a non-empty store as it stands, from the brain's own reads (chooser._read: adapters off, the
    birth base, cached) and statistics (mu_H). No RNG, no state change beyond the chooser's row cache.
    -> (texts, perm, created, (tab, asm, nn)). Shared by night_build (end of night) and Brain(sleep_assembly_replay)
    (start of night)."""
    texts, perm, created = _store(eps)
    ep_rows = [chooser._read(base, t) for t in texts]
    mu = chooser.stats.mu(ep_rows[0].shape[1])
    return texts, perm, created, pair_table(trace_matrix(ep_rows, mu), perm, z0)


def newer_members(tab: dict, asm: set, created: list) -> list:
    """Brain(sleep_assembly_replay): for each assembly (mutual-NN lived pair, z >= Z0) its NEWER member by created time
    (ties: the higher store index, the later write) and its older partner. Mutual NN makes the assemblies disjoint, so an
    episode is boosted at most once. -> [(newer, older, pair z)] in store order of the newer member."""
    out = []
    for k in asm:
        v = tab[k]
        a, b = v["a"], v["b"]
        new, old = (a, b) if (created[a], a) > (created[b], b) else (b, a)
        out.append((new, old, float(v["z"])))
    return sorted(out)


class AssemblyTie:
    """One design ('asm' = d2 + newest, 'asm3' = d3 + newest, 'asm_old' = d2 + older) over an HwqChooser's choice.
    consider() is called after the chooser's own choice; it reads only the chooser's cached rows and statistics (adapters
    off, no RNG, no state) and returns the per-cue record (fired -> the winner replaces the abstention).
    use_night: look the table up in the chooser's statistics first (RecallStats.assembly, the night's; the Brain switch).
    keep: at most this many lazily built tables are cached (None = unbounded, the probe's one store per arm)."""

    def __init__(self, design: str, z0: float = Z0, use_night: bool = False, keep: int | None = None):
        if design not in DESIGNS:
            raise ValueError(f"assembly tie design must be one of {DESIGNS}, not {design!r}")
        self.design, self.z0 = design, float(z0)
        self.use_night, self.keep = bool(use_night), keep
        self._tables = {}   # store key (texts, permanent flags) -> (tab, asm, nn)
        self.built = 0
        self.last_source = None   # the last table()'s source: 'night' | 'lazy: <why>' (built) | 'lazy cached'

    def table(self, chooser, ep_rows: list, texts: list, perm: list) -> tuple:
        nt = getattr(chooser.stats, "assembly", None) if self.use_night else None
        if nt is not None and nt.get("version") == NIGHT_VERSION and float(nt["z0"]) == self.z0 \
                and nt["key"] == store_key(texts, perm):
            self.last_source = "night"
            return unpack(nt)
        key = (tuple(texts), tuple(perm))
        t = self._tables.get(key)
        if t is None:
            mu = chooser.stats.mu(ep_rows[0].shape[1])
            t = pair_table(trace_matrix(ep_rows, mu), perm, self.z0)
            if self.keep is not None:
                while self._tables and len(self._tables) >= self.keep:
                    del self._tables[next(iter(self._tables))]
            self._tables[key] = t
            self.built += 1
            why = ("no night table" if nt is None else "store changed since the night") if self.use_night else "probe"
            self.last_source = f"lazy: {why}"
        else:
            self.last_source = "lazy cached"
        return t

    def night_build(self, chooser, hippo, base, night=None) -> dict:
        """Brain(recall_assembly_tie), at the end of a night: the pair table of the store as it stands, from the brain's
        own reads (chooser._read: adapters off, the birth base, cached) and statistics; kept in chooser.stats.assembly
        (saved with recall_stats.pt). No RNG, no state change beyond the row cache. -> its record (no pairs)."""
        t0 = time.perf_counter()
        eps = hippo.episodes
        if not eps:
            chooser.stats.assembly = None
            return {"night": night, "n_episodes": 0, "pairs": 0, "assemblies": 0}
        texts, perm, _, t = store_table(chooser, eps, base, self.z0)
        d = pack(t, store_key(texts, perm), self.z0, len(eps), night, time.perf_counter() - t0)
        chooser.stats.assembly = d
        return {"night": night, "n_episodes": len(eps), "pairs": len(t[0]), "assemblies": len(t[1]),
                "build_s": d["build_s"], "key": d["key"][:12]}

    def consider(self, chooser, hippo, base, cue_text: str, speaker: str, exclude, j, info: dict) -> dict:
        eps = hippo.episodes
        G = list(info.get("near_idx") or ())
        abst = info.get("why") == "abstain"
        rec = {"design": self.design, "rule_d_abstained": abst, "rule_d_chosen": j, "z": info.get("z"), "G": G,
               "G_lived": None, "pair_z": None, "pair_strength": None, "mutual_nn": None, "zc": None,
               "d2": False, "d3": False, "fired": False, "pick": None, "winner": None, "winner_text": None,
               "winner_score": None, "table": None}
        if info.get("z") is None or not eps:
            return rec
        ex = set(exclude or ())
        led = chooser.mode == "hwq_led"
        cand = [i for i, e in enumerate(eps) if (led or not e.permanent) and i not in ex]
        texts, perm, created = _store(eps)
        ep_rows = [chooser._read(base, t) for t in texts]           # cached by choose(): no new forward
        Xq = chooser._read(base, f"{speaker}: {cue_text}\n\n")
        s = full_scores(chooser.stats, ep_rows, cand, Xq, cue_text)
        s_ep = {cand[k]: s[k] for k in range(len(cand))}
        tab, asm, _ = self.table(chooser, ep_rows, texts, perm)
        rec["table"] = self.last_source
        f = fire(abst, G, perm, created, s_ep, tab, asm, self.z0)
        p = f["pair"]
        rec.update(G_lived=f["G_lived"], pair_z=None if p is None else p["z"],
                   pair_strength=None if p is None else p["strength"], mutual_nn=None if p is None else p["mnn"],
                   zc=f["zc"], d2=f["d2"], d3=f["d3"])
        fired = f["d3"] if self.design == "asm3" else f["d2"]
        if fired:
            w = f["older"] if self.design == "asm_old" else f["newest"]
            rec.update(fired=True, pick="older" if self.design == "asm_old" else "newest", winner=w,
                       winner_text=eps[w].text, winner_score=s_ep[w])
        return rec
