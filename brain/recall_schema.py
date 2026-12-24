# Capability: Episodic recall
# Record: _scratch_mn/R2_DESIGN.md (A1 SRC) + _scratch_mn/R2_SRC.md (operational definitions fixed before any read)
# Expected-fail: not yet judged (Step 0 pending); no default
"""Schema-relative contrast (SRC; Brain(recall_schema=True), default OFF).

Two stages. At NIGHT every stored lived episode is replayed as a cue against the whole store (the chooser's own layer-8
adapters-off rows, the 'sal' pool: assembly_tie.trace_matrix) and linked to the lived episodes whose robust z in its row is
at least rule D's Z0 (2.0); only MUTUAL links are kept (the schema of an episode = its mutual neighbours N(e)). The table is
rebuilt whole every night and lives in RecallStats.schema (saved in recall_stats.pt only when set).

On a question turn stage 1 is today's decide() unchanged (argmax b, rule D's outcome j0, near set G). If it abstains, or b is
permanent, or b has no link, the result is returned as is (byte-identical to the switch off). Otherwise stage 2: S = {b} + N(b);
mu_S = mean of the frame-centred rows (X - mu_H - mE) of S; mu_S is subtracted from the cue rows (salience recomputed, so it moves
off what the schema shares, the entity, onto what it does not explain, the relation) and from the rows of every candidate in
S + G; the candidates are rescored with the same pool and rule D's newest-near-tie (KAP, MAD over the stage-2 candidates) picks
the winner. No second abstention test, no new constant, no new read.
"""
from __future__ import annotations

import hashlib
import time

import torch
import torch.nn.functional as F

from brain import assembly_tie as AT
from brain import recall_choice as RC

VERSION = 1


def ep_id(created: float, text: str) -> str:
    """A stable key of one stored episode (its created time and text), so the night's links survive store changes."""
    return f"{float(created)!r}|{hashlib.sha1(text.encode()).hexdigest()[:10]}"


def links_from_matrix(M: list, perm: list, z0: float = RC.Z0) -> dict:
    """Mutual links from the trace matrix M (E x E, diagonal NaN). -> {e: sorted [k, ...]} for lived e with >= 1 link."""
    E = len(M)
    lived = [i for i in range(E) if not perm[i]]
    out = {}
    for e in lived:
        row = [M[e][k] for k in range(E) if k != e]
        if len(row) < 2:
            continue
        m, mad = AT.med_mad(row)
        out[e] = {k for k in lived if k != e and AT._rz(M[e][k], m, mad) >= z0}
    nb = {}
    for e, ks in out.items():
        mut = sorted(k for k in ks if e in out.get(k, ()))
        if mut:
            nb[e] = mut
    return nb


def night_links(chooser, hippo, base, night=None, z0: float = RC.Z0) -> dict:
    """At the end of a night: the store's links from the brain's own reads and statistics (no RNG, no state change beyond the
    row cache). Kept in chooser.stats.schema. -> the night record (counts, size distribution, seconds)."""
    t0 = time.perf_counter()
    eps = hippo.episodes
    lived = [i for i, e in enumerate(eps) if not e.permanent]
    if len(eps) < 3:
        chooser.stats.schema = None
        return {"night": night, "n_episodes": len(eps), "n_lived": len(lived), "n_with_link": 0, "n_links": 0}
    texts = [f"{e.text}\n\n" for e in eps]
    perm = [bool(e.permanent) for e in eps]
    ep_rows = [chooser._read(base, t) for t in texts]
    M = AT.trace_matrix(ep_rows, chooser.stats.mu(ep_rows[0].shape[1]))
    nb = links_from_matrix(M, perm, z0)
    ids = [ep_id(e.created, e.text) for e in eps]
    sizes = sorted(len(v) for v in nb.values())
    chooser.stats.schema = {"version": VERSION, "z0": float(z0), "night": night, "n_episodes": len(eps),
                            "links": [[ids[e], [ids[k] for k in ks]] for e, ks in sorted(nb.items())]}
    dist = {}
    for s in sizes:
        dist[s] = dist.get(s, 0) + 1
    return {"night": night, "n_episodes": len(eps), "n_lived": len(lived), "n_with_link": len(nb),
            "n_links": sum(sizes) // 2, "size_dist": {str(k): v for k, v in sorted(dist.items())},
            "max_size": sizes[-1] if sizes else 0, "build_s": round(time.perf_counter() - t0, 3)}


def neighbours(table: dict, eps) -> dict:
    """The night's table mapped onto the current store: {episode index: [index, ...]} (links to forgotten episodes drop)."""
    if not table or table.get("version") != VERSION:
        return {}
    where = {ep_id(e.created, e.text): i for i, e in enumerate(eps)}
    out = {}
    for a, ks in table["links"]:
        if a in where:
            idx = [where[k] for k in ks if k in where]
            if idx:
                out[where[a]] = sorted(idx)
    return out


def stage2(stats, ep_rows: list, created: list, cand: list, Xq: torch.Tensor, text: str, info: dict, nb: dict,
           perm: list, kap: float = RC.KAP) -> dict:
    """Stage 2 of SRC from decide()'s own outputs. -> a record {engaged, ...}; engaged -> 'winner' (an episode index)."""
    b = info.get("argmax")
    rec = {"engaged": False, "b": b, "n_links": 0, "S": None, "C": None, "winner": None, "moved": False, "why": None}
    if b is None:
        rec["why"] = "no argmax"
        return rec
    if perm[b]:
        rec["why"] = "argmax permanent"
        return rec
    cset = set(cand)
    N = [k for k in nb.get(b, ()) if k in cset]
    rec["n_links"] = len(N)
    if not N:
        rec["why"] = "no link"
        return rec
    S = [b] + N
    G = list(info.get("near_idx") or ())
    C = sorted(set(S) | set(G))
    mu = stats.mu(Xq.shape[1])
    PE = [X - mu for X in ep_rows]
    mE = torch.cat(PE).mean(0)
    muS = torch.cat([PE[i] - mE for i in S]).mean(0)
    Ehat = [F.normalize(PE[i] - mE - muS, dim=1) for i in C]
    P = Xq - mu
    m = stats.mQ(text, mu)
    Qraw = P - m if m is not None else P
    Qp = Qraw - muS
    s = RC.pool_scores(Qp, F.normalize(Qp, dim=1), Ehat, RC.POOL)[0]
    if len(C) >= 3:
        med = RC.qmedian(s)
        mad = RC.qmedian((s - med).abs())
    else:
        mad = 0.0
    top = float(s.max())
    near = [k for k in range(len(C)) if float(s[k]) >= top - kap * mad]
    w = C[max(near, key=lambda k: (created[C[k]], float(s[k])))]
    rec.update(engaged=True, S=len(S), C=len(C), winner=w, near=len(near), mad=mad)
    return rec
