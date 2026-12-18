# Capability: Memory selection (pattern completion and separation)
# Scope: EIX Step 0, a usage-weighted token-level hippocampal index read against today's Hippocampus.recall on the same question rows; report-only, no Brain switch, no default, no core edit (brain/*.py untouched)
# Record: brain/research/2026-12-17-entity-key-design-round.md (sections 10-11: WRB STOP-A with report-only C3 at the entity token, ELW KILL); brain/research/2026-12-17-interference-research-round.md (SQ result: the key is the wall); 2026-12-15-rmr-gate-0a-result.md (RMR B* CLOSE); 2026-12-15-ckg-0a-result.md (CKG KILL)
# Expected-fail: plausible STOP-EIX on E1 (TOP1 >= 0.80): several reworded questions share no word with their telling ("Which car do I own?" vs "...now I drive a green Fiat"; "In which town is my home?" vs "...I live in Inverness now"), so a token max-match can reach them only through the cortex's own context mixing; FALSE may also fail where a never-told D question's entity ("dog") sits near a told one ("cat"). A STOP is a verdict on THIS index (k_in token rows, max-match, inverse-usage weight at these taus), not on hippocampal item binding
"""EIX Step 0 (dev split, seeds 42 and 43). Report-only: no brain default changes, no Brain switch, no core edit.

WHY. The slept cortical write cannot separate same-frame siblings (its key is the frame: AEW geo, WRB, ELW, SQ). The
entity token's own channel-mix input does separate them (WRB report-only C3, s42 WIN 0.87). Complementary learning
systems put fast item binding in the hippocampus, but today hippocampus-off ~= intact: the hippocampus adds nothing at
recall. Hypothesis EIX: an index of TOKEN-level centred k_in rows of each stored episode, with each question token
weighted by the brain's own usage statistics (a row that is common in the lived stream, a frame word, weighs little; a
rare row, an entity word, weighs much), retrieves the episode that told the item, also for reworded and sibling cases.

WHAT IS NEW VS THE RECORD (checked: tools/before_you_build.sh; git log --grep RMR / CKG / key):
  S_all / S0 (Hippocampus, KeyedHippocampus "S<l>"/"S_all"): ONE vector per episode, the whole turn's matrix-memory
      change; frame dominated for same-frame siblings (SBL K2: reworded 'work' -> S_all top-1 Volvo). EIX keeps every
      token row and matches max over token pairs: no whole-turn summary.
  KeyedHippocampus pool/last/att/ffn/learned (11-03): pooled or last-token residual reads; "learned" is a contrastive
      low-rank correction trained offline. None is token-level, none weighs a row by how common it is in the life.
  RMR B* (recollection.bstar; 12-15 CLOSE, null-trace told 60/96 vs own 62/96): re-ranks the S0 top-K by rho, the
      pretrained cortex's log-prob lift of a GENERATED answer under each reinstated delta. EIX generates nothing.
  CKG (12-15 KILL, own-open 22/48, frame-sharing false 25/51): per-fact cue-key groups at frozen layer 12, a threshold
      trained at sleep. EIX trains nothing and has no sleep step; its only statistic is a count over the lived stream.
  WRB C3 (12-17, report-only): k_in at the catalog-located entity token, k-WTA coded. EIX drops the catalog locator: the
      usage weight must find the informative token by itself (the catalog labels are used ONLY to score and to report
      the weight's distribution, never at read time).
  Known-technique analogue, stated so it is not mistaken for the mechanism: max-over-token-pairs is ColBERT-style late
  interaction, and an inverse-frequency weight is IDF. Here the "frequency" is the brain's own lived token stream in its
  cortex's k_in space (a homeostatic / metaplastic threshold: units that fire often in the life barely drive recall).
  This is a measurement of whether such an index exists in the brain's own rows; the build, if any, is later.

READ (per seed, per home H in {lw: <root>/_lw_rp_loss_s<seed>/trunk, uon: <root>/_uon_s<seed>/pre_night2}, on a DISK COPY
(aew_s0.brain_copy), the fp32 PlasticCortex, no grad, no RNG):
  (1) USAGE. The home's lived stream, as sq_s0 builds mu: every day-1 and day-2 turn "User: <heard>\\n\\n<asst> <said>\\n\\n"
      (lw: brain/eval/transcripts/2026-12-17-lw-rp-loss-s<seed>.json "lived"; uon: update_oracle_night.json
      seeds[s].lived), read adapters OFF from base_state. Per layer l in LAYERS the k_in rows (the channel-mix key input,
      x + (x_prev - x) * x_k: wrb_s0's C0 / C3 signal), mu_l = their mean, rows centred on mu_l and L2-normalised.
      n_sim(q) = # lived rows r with cos(q, r) >= tau; w(q) = 1 / (1 + n_sim(q)); tau in TAUS (0.8 judged).
      Provenance: every heard non-permanent episode of the home is a lived 'you' line (else VOID).
  (2) INDEX. Every stored NON-permanent episode: f"{ep.text}\\n\\n" read adapters OFF from base_state, every token row's
      centred unit k_in. (Report-only variant ON: episodes and questions read with the home's adapters ON; usage
      statistics unchanged. Adapters OFF is the encoding condition of every day-1 episode; a deployed index would
      capture its rows at encoding.)
  (3) SCORE for a question (read as the hippocampus reads a cue, f"User: <q>\\n\\n", same condition), episode e:
        S_w(e)    = max over question tokens t and episode tokens u of w(t) cos(t, u)   (judged)
        S_u(e)    = max cos(t, u)                                                      (control: no usage weight)
        S_top2(e) = the sum of the two largest per-token values w(t) max_u cos(t, u)    (report)
        S_u_ex(e) = S_u over the question tokens that are not universal (report): a token whose best match is
                    >= 0.999 in EVERY indexed episode (the shared "User:" prefix, read from the same state in every
                    turn) puts S_u at ~1 for all episodes, so S_u's top-1 is a tie (a loss) or a float-noise winner
                    (texts are read one forward each, so 1.0000001 vs 0.9999999 decides): S_u TOP1 is ~chance. E4 is
                    judged on S_u as fixed and is therefore mechanically easy; S_u_ex shows what an unweighted max does
                    once that universal match is removed (read from the index alone, no text). CAVEAT (report-only,
                    in the verdict JSON and the md head): E4_ex = TOP1_w >= TOP1_u_ex + 0.10; a GO is not read as
                    proof that the usage weight does the work unless E4_ex also holds.
        S_w_loo(e) = S_w with n_sim counted WITHOUT the lived turns whose 'you' line is the question itself or the
                    row's own telling (report-only): the lived stream holds every telling and some question strings
                    verbatim ("What is my cat called?"), so told rows' tokens self-count (w <= 0.5 at the entity)
                    while never-told D entities have n_sim 0 (w 1). The judged rule keeps the full stream (fixed
                    before data); w_loo shows how much TOP1 and FALSE move without that self-count.
      Top-1 = the unique argmax; a tie at the top loses (no unique winner).
  (4) ROWS. told: every told item's direct and reworded question except items an update superseded (their question is
      the new item's: those are "old" rows, report-only); the episode that told it = the non-permanent episode whose text
      contains its telling; siblings = aew 'sibling' pairs (same frame family, not an update pair). identity: the
      identity questions (report-only; their episodes are permanent and not indexed). d_frame: the never-told D items'
      questions (should retrieve nothing above the familiarity floor).
  (5) TODAY. Hippocampus.recall(b.cortex, b.base, q, question=q.endswith("?"), exclude=permanent if
      recall_skip_permanent), called exactly as Brain._speak_turn calls it (its `gated` last_fetch reset kept), every
      episode's uses / strength / last_used and last_fetch put back after each row. Report-only beside it: the forced
      top-1 (Hippocampus.best, same exclude). TODAY calls recall with known=True, as Brain.hear does when abstain is
      OFF (the default); a home with abstain ON would gate some rows out before _speak_turn, so TODAY can only fire
      more often than the live brain (conservative for E5: it favours today). The home's abstain flag is recorded.
METRICS per seed, home, layer, tau (S_w), and for S_u, S_top2 and TODAY:
  TOP1     share of told rows whose top-1 is the episode that told the item (TODAY: recall returned it)
  SIB-ERR  share of told rows of items with >= 1 sibling episode whose top-1 is a sibling's telling (a top tie that
           includes a sibling counts)
  FALSE    share of d_frame rows whose best score >= the median told-row best score (TODAY: recall fired at all)
  UPD      report-only: share of new-item rows where the new telling outscores the old one
FIXED RULES (before data; pure functions, tests per branch):
  l* = argmax over LAYERS of S_w TOP1 at tau 0.8 on s42 (mean over the s42 homes; ties -> the lower layer).
  At l*, tau 0.8, on every (seed, home) of BOTH seeds:
    E1 TOP1_w >= 0.80   E2 SIB-ERR_w <= 0.10   E3 FALSE_w <= 0.25
    E4 TOP1_w >= TOP1_u + 0.10 (the usage weight does the work)   E5 TOP1_w >= TOP1_today + 0.20
  GO-EIX iff all hold; STOP-EIX otherwise (the failed rules are named); VOID if an engagement check fails (lived source
  does not cover the home, a told item's episode not found, no lived row); INCOMPLETE if l* or a seed / home is missing.
ENGAGEMENT: rows indexed, episodes, lived texts and rows, |mu|, the weight distribution at the catalog-labelled entity
token (wrb_s0.entity_word, located in the question) vs every other question token, and how often the winning question
token is that entity token (report only: it shows whether the weight does what it claims).
Two seeds: a Step-0 read, no generalisation claim. Nothing here changes a Brain default.

    python -m brain.experiments.eix_s0 --seeds 42 43 --model 1.5b --device cuda --out brain/experiments/results/eix_s0/
GPU (1.5B; budget, unmeasured): per (seed, home) one Brain open + ~19 lived + 14 episode x 2 + ~32 question x 2 short
no-grad forwards + ~32 recalls -> ~1 min; 4 homes + model load ~5-6 min. From the worktree, after tools/mem_ok.sh:
    bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash /home/dant123/Projects/sim/tools/memcap.sh 20 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.eix_s0 --seeds 42 43 --model 1.5b --device cuda --out brain/experiments/results/eix_s0/'
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import tempfile
import time
import types

import torch
import torch.nn.functional as F

from brain.experiments import aew_s0 as A
from brain.experiments import wrb_s0 as W
from brain.plastic_cortex import PlasticCortex

SEEDS = (42, 43)
SELECT_SEED = 42
REPO = A.REPO
RECORD = ("brain/research/2026-12-17-entity-key-design-round.md (sections 10-11); "
          "brain/research/2026-12-17-interference-research-round.md (SQ result)")
OUT_DEFAULT = "brain/experiments/results/eix_s0/"
NAME = "eix_s0"
WORK_DEFAULT = os.path.join(REPO, "_scratch_eix", "work")
# fixed before data
LAYERS = (2, 4, 6, 8)
TAUS = (0.7, 0.8, 0.9)
TAU = 0.8
E1_TOP1, E2_SIB, E3_FALSE, E4_GAIN_U, E5_GAIN_H = 0.80, 0.10, 0.25, 0.10, 0.20
HOMES = {"lw": "_lw_rp_loss_s{seed}/trunk", "uon": "_uon_s{seed}/pre_night2"}
HOME_KW = {"lw": {"replay_priority": "loss"}, "uon": {}}
LIVED = {"lw": "brain/eval/transcripts/2026-12-17-lw-rp-loss-s{seed}.json",
         "uon": "brain/experiments/results/update_oracle_night/update_oracle_night.json"}
VARIANTS = ("w", "u", "top2", "u_ex", "w_loo")
UNIVERSAL_COS = 0.999   # report-only u_ex control (add_u_ex)
RULES = {"l*": f"argmax over LAYERS of S_w TOP1 at tau {TAU} on s{SELECT_SEED} (mean over its homes); ties -> lower",
         "E1": f"TOP1_w >= {E1_TOP1}", "E2": f"SIB-ERR_w <= {E2_SIB}", "E3": f"FALSE_w <= {E3_FALSE}",
         "E4": f"TOP1_w >= TOP1_u + {E4_GAIN_U} (the usage weight does the work)",
         "E5": f"TOP1_w >= TOP1_today + {E5_GAIN_H} (today = Hippocampus.recall as _speak_turn calls it)",
         "GO-EIX": "E1-E5 at l*, tau 0.8, on every home of both seeds; else STOP-EIX (failed rules named)",
         "E4_ex (caveat, report-only)": f"TOP1_w >= TOP1_u_ex + {E4_GAIN_U}: E4 is mechanically easy (S_u ~1 for every "
                                        "episode through the shared prefix); read a GO as the weight's work only if "
                                        "E4_ex also holds"}


# ================================================================ the lived stream
def lived_rows(path: str, seed: int) -> list:
    """[(heard, said)] of the seed's lived days 1 and 2. Reads either a results JSON with seeds[s].lived
    (update_oracle_night) or one life's JSON with top-level seed and lived (life_weekly transcripts)."""
    with open(path) as fh:
        d = json.load(fh)
    if "seeds" in d:
        sd = (d.get("seeds") or {}).get(str(seed)) or {}
    else:
        if d.get("seed") is not None and int(d["seed"]) != int(seed):
            raise ValueError(f"{path}: a life of seed {d['seed']}, not {seed}")
        sd = d
    rows = [(r["you"], r["brain"]) for day in sd.get("lived", []) if day.get("day") in (1, 2) for r in day["rows"]]
    if not rows:
        raise ValueError(f"{path}: no lived day-1/2 rows for seed {seed}")
    return rows


def lived_texts(rows: list, asst: str = "Assistant:") -> list:
    return [f"User: {you}\n\n{asst} {said.strip()}\n\n" for you, said in rows]


# ================================================================ the k_in tap (instance-level, removed on exit)
class KinTap:
    """Installed on ONE PlasticCortex: rows[l] = (T, C) float CPU k_in (the channel-mix key input) for the layers asked;
    the forward returns the class method's own output (wrb_s0.Tap's C0 without the time-mix copy)."""

    def __init__(self, plastic, layers):
        self.p, self.layers, self.rows = plastic, set(int(l) for l in layers), {}

    def __enter__(self):
        p, tap = self.p, self
        if "_cmix" in p.__dict__:
            raise RuntimeError("a tap is already installed on this plastic")

        def _cmix(self_, i, x, x_prev):
            out = PlasticCortex._cmix(self_, i, x, x_prev)
            if i in tap.layers:
                xx = torch.cat((x_prev.unsqueeze(0), x[:-1, :])) - x
                tap.rows[i] = (x + xx * self_.z[f"blocks.{i}.ffn.x_k"]).detach().float().cpu()
            return out
        p._cmix = types.MethodType(_cmix, p)
        return self

    def __exit__(self, *exc):
        if "_cmix" in self.p.__dict__:
            delattr(self.p, "_cmix")
        return False


def kin_reads(plastic, state, pipe, texts, layers, on: bool) -> dict:
    """{text: {"ids", "rows": {layer: (T, C)}}}, adapters `on`, from `state` (cast to the plastic's dtype); no grad;
    plastic.enabled put back."""
    bad = [l for l in layers if l >= plastic.L]
    if bad:
        raise ValueError(f"layer(s) {bad} outside the cortex's {plastic.L} layers")
    dt = plastic.z["emb.weight"].dtype
    was = plastic.enabled
    out = {}
    try:
        plastic.enabled = bool(on)
        with torch.no_grad(), KinTap(plastic, layers) as tap:
            for t in dict.fromkeys(texts):
                tap.rows = {}
                ids = list(pipe.encode(t))
                plastic(ids, [s.to(dt).clone() for s in state])
                out[t] = {"ids": ids, "rows": tap.rows}
    finally:
        plastic.enabled = was
    return out


# ================================================================ the index (pure)
def unit_centred(X: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    return F.normalize(X.float() - mu.float(), dim=1)


def n_sim(Q: torch.Tensor, Lv: torch.Tensor, tau: float, keep: torch.Tensor | None = None) -> torch.Tensor:
    """Q (m, d), Lv (n, d) unit-centred rows -> (m,) # lived rows with cos >= tau (only rows where keep (n,) is True,
    if given: the report-only w_loo count)."""
    hit = Q @ Lv.T >= tau
    if keep is not None:
        hit = hit & keep.bool().unsqueeze(0)
    return hit.sum(1)


def loo_keep(seg: torch.Tensor, lived_you: list, drop: set) -> torch.Tensor:
    """seg (n,) the lived text index of each lived row, lived_you [the 'you' line of each lived text], drop {strings} ->
    (n,) bool: False for the rows of a lived text whose 'you' line (stripped) is in drop."""
    if not lived_you:
        return torch.ones(seg.shape[0], dtype=torch.bool)
    bad = torch.tensor([y.strip() in drop for y in lived_you], dtype=torch.bool)
    return ~bad[seg]


def loo_drop(row: dict, eps: dict) -> set:
    """The lived 'you' lines a row's w_loo count leaves out: its own question, and its own telling's heard line."""
    d = {row["q"].strip()}
    if row.get("own") is not None and row["own"] in eps:
        d.add(eps[row["own"]].removeprefix("User: ").strip())
    return d


def usage_weight(n) -> torch.Tensor:
    """w = 1 / (1 + n_sim): 1 for a row the life never produced, -> 0 for a row it produces all the time."""
    return 1.0 / (1.0 + torch.as_tensor(n, dtype=torch.float32))


def episode_scores(Q: torch.Tensor, w: torch.Tensor, E: torch.Tensor) -> dict:
    """Q (m, d) question rows, w (m,) their weights, E (k, d) one episode's rows (all unit-centred) ->
    {"w": max_t,u w(t) cos, "u": max cos, "top2": sum of the 2 largest w(t) max_u cos(t, u), "t": winning question token
    (weighted), "u_tok": its best episode token}."""
    C = Q @ E.T                                 # (m, k)
    best, arg = C.max(1)                        # per question token: its best episode token
    wv = w * best
    t = int(wv.argmax())
    return {"w": float(wv[t]), "u": float(best.max()), "top2": float(torch.topk(wv, min(2, len(wv))).values.sum()),
            "t": t, "u_tok": int(arg[t]), "_best": best}


def add_u_ex(sc: dict, eps: float = UNIVERSAL_COS) -> dict:
    """sc {episode: episode_scores} for ONE question -> each gets "u_ex": the unweighted max over the question tokens
    that are NOT universal (a universal token matches every indexed episode at cos >= eps: the shared conversation
    prefix, identical in every turn read from the same state, which ties S_u at 1). Read from the index alone, no text.
    -> the universal token mask (m,)."""
    B = torch.stack([d["_best"] for d in sc.values()])          # (episodes, m)
    uni = B.min(0).values >= eps
    for d in sc.values():
        keep = d["_best"][~uni]
        d["u_ex"] = float(keep.max()) if keep.numel() else float("-inf")
    return uni


def top1(scores: dict) -> tuple:
    """scores {episode idx: score} -> (unique winner or None on a top tie, [the tied winners])."""
    if not scores:
        return None, []
    best = max(scores.values())
    win = sorted(j for j, s in scores.items() if s == best)
    return (win[0] if len(win) == 1 else None), win


def classify(row: dict, winner, winners: list) -> str:
    """own / sibling / old / new / other / tie / none for one row's top-1."""
    if not winners:
        return "none"
    if winner is None:
        return "tie"
    if winner == row.get("own"):
        return "own"
    if winner in row.get("sibs", ()):
        return "sibling"
    if winner == row.get("old"):
        return "old"
    if winner == row.get("new"):
        return "new"
    return "other"


def summarise(rows: list, scores: list) -> dict:
    """rows (see build_rows), scores[i] {episode idx: score} -> TOP1, SIB-ERR, FALSE, UPD and per-row classes."""
    told = [(r, s) for r, s in zip(rows, scores) if r["kind"] == "told"]
    per = []
    for r, s in zip(rows, scores):
        win, wins = top1(s)
        per.append({"cls": classify(r, win, wins), "best": max(s.values()) if s else None,
                    "own": s.get(r.get("own")) if r.get("own") is not None else None,
                    "sib_hit": any(j in r.get("sibs", ()) for j in wins) and win != r.get("own")})
    tp = [p for r, p in zip(rows, per) if r["kind"] == "told"]
    sib = [p for r, p in zip(rows, per) if r["kind"] == "told" and r.get("sibs")]
    med = statistics.median([p["best"] for p in tp]) if tp else None
    d = [p for r, p in zip(rows, per) if r["kind"] == "d_frame"]
    upd = [(s.get(r["own"]), s.get(r["old"])) for r, s in told if r.get("old") is not None and r.get("own") is not None]
    upd = [a > b for a, b in upd if a is not None and b is not None]
    out = {"n_told": len(tp), "n_sib_rows": len(sib), "n_d": len(d), "n_upd": len(upd),
           "top1": sum(p["cls"] == "own" for p in tp) / len(tp) if tp else None,
           "sib_err": sum(p["sib_hit"] for p in sib) / len(sib) if sib else None,
           "told_best_median": med,
           "false": (sum(p["best"] >= med for p in d) / len(d)) if d and med is not None else None,
           "upd_new_over_old": sum(upd) / len(upd) if upd else None, "rows": per}
    for tag in ("direct", "reworded"):
        sub = [p for r, p in zip(rows, per) if r["kind"] == "told" and r["tag"] == tag]
        out[f"top1_{tag}"] = sum(p["cls"] == "own" for p in sub) / len(sub) if sub else None
    for flag in (True, False):
        sub = [p for r, p in zip(rows, per) if r["kind"] == "told" and r.get("shared_word") is flag]
        out[f"top1_shared_word_{str(flag).lower()}"] = sum(p["cls"] == "own" for p in sub) / len(sub) if sub else None
    return out


def summarise_today(rows: list, recalled: list, forced: list) -> dict:
    """TODAY (Hippocampus.recall as _speak_turn calls it): recalled[i] episode idx or None; forced[i] Hippocampus.best."""
    per = [{"cls": classify(r, j, [] if j is None else [j]), "fired": j is not None,
            "forced_cls": classify(r, f, [] if f is None else [f])} for r, j, f in zip(rows, recalled, forced)]
    tp = [p for r, p in zip(rows, per) if r["kind"] == "told"]
    sib = [p for r, p in zip(rows, per) if r["kind"] == "told" and r.get("sibs")]
    d = [p for r, p in zip(rows, per) if r["kind"] == "d_frame"]
    share = lambda xs, f: (sum(f(x) for x in xs) / len(xs)) if xs else None   # noqa: E731
    return {"n_told": len(tp), "n_sib_rows": len(sib), "n_d": len(d),
            "top1": share(tp, lambda p: p["cls"] == "own"), "sib_err": share(sib, lambda p: p["cls"] == "sibling"),
            "false": share(d, lambda p: p["fired"]), "fired_told": share(tp, lambda p: p["fired"]),
            "forced_top1": share(tp, lambda p: p["forced_cls"] == "own"),
            "forced_sib_err": share(sib, lambda p: p["forced_cls"] == "sibling"), "rows": per}


# ================================================================ verdict (pure; fixed before data)
def pick_layer(top1_by_layer: dict):
    """{layer: TOP1 or None} -> the argmax layer (ties -> the lower), None if nothing is defined."""
    ok = {int(l): v for l, v in top1_by_layer.items() if v is not None}
    if not ok:
        return None
    best = max(ok.values())
    return min(l for l, v in ok.items() if v == best)


def eix_checks(m: dict) -> dict:
    """m {"top1_w", "top1_u", "top1_h", "sib_err", "false"} -> {E1..E5: bool} (a missing value fails)."""
    g = lambda k: m.get(k)   # noqa: E731
    ok = lambda *v: all(x is not None for x in v)   # noqa: E731
    return {"E1": ok(g("top1_w")) and g("top1_w") >= E1_TOP1,
            "E2": ok(g("sib_err")) and g("sib_err") <= E2_SIB,
            "E3": ok(g("false")) and g("false") <= E3_FALSE,
            "E4": ok(g("top1_w"), g("top1_u")) and g("top1_w") >= g("top1_u") + E4_GAIN_U - 1e-12,
            "E5": ok(g("top1_w"), g("top1_h")) and g("top1_w") >= g("top1_h") + E5_GAIN_H - 1e-12}


def eix_verdict(lstar, per: dict, void: dict | None = None, seeds=SEEDS, homes=tuple(HOMES)) -> dict:
    """per {seed: {home: m at l*, tau 0.8}}; void {"<seed>/<home>": [why]} -> INCOMPLETE / VOID / STOP-EIX / GO-EIX."""
    base = {"rules": RULES, "l*": lstar}
    void = {k: v for k, v in (void or {}).items() if v}
    if void:
        return {**base, "verdict": "VOID", "why": f"engagement failed: {void}"}
    miss = [f"{s}/{h}" for s in seeds for h in homes if (per.get(str(s)) or {}).get(h) is None]
    if lstar is None or miss:
        return {**base, "verdict": "INCOMPLETE", "why": f"l* {lstar}; missing {miss}"}
    checks = {f"{s}/{h}": eix_checks(per[str(s)][h]) for s in seeds for h in homes}
    failed = {k: [r for r, v in c.items() if not v] for k, c in checks.items()}
    failed = {k: v for k, v in failed.items() if v}
    if failed:
        return {**base, "checks": checks, "verdict": "STOP-EIX", "why": f"failed {failed}"}
    return {**base, "checks": checks, "verdict": "GO-EIX"}


def e4_ex_caveat(per: dict, cav: dict) -> dict:
    """Report-only (never changes the verdict): per {seed: {home: judged m}}, cav {seed: {home: {"top1_u_ex", ...}}} ->
    {"E4_ex": {"<s>/<h>": bool or None}, "gain_w_over_u_ex": {...}, "w_loo": {...}, "note"}. E4 is mechanically easy
    (S_u ~1 everywhere through the shared prefix); the weight is credited only where E4_ex holds."""
    ex, gain, loo = {}, {}, {}
    for s, hs in per.items():
        for h, m in hs.items():
            c = (cav.get(s) or {}).get(h) or {}
            k, tw, tx = f"{s}/{h}", m.get("top1_w"), c.get("top1_u_ex")
            gain[k] = None if tw is None or tx is None else tw - tx
            ex[k] = None if gain[k] is None else gain[k] >= E4_GAIN_U - 1e-12
            loo[k] = {"top1_w_loo": c.get("top1_w_loo"), "false_w_loo": c.get("false_w_loo")}
    vals = [v for v in ex.values() if v is not None]
    return {"E4_ex": ex, "gain_w_over_u_ex": gain, "w_loo": loo, "E4_ex_all": bool(vals) and all(vals),
            "note": "E4 is mechanically easy; read a GO as the usage weight's work only if E4_ex holds everywhere"}


# ================================================================ rows (world + the home's episodes; catalog = scoring only)
def _words(text: str) -> set:
    return {x for x in W._words(text) if len(x) >= 3}


def episode_of(w: dict, iid: str, eps: dict) -> list:
    """Indices of the indexed episodes whose text contains the item's telling."""
    tell = getattr(w["cat"][iid], "telling", None)
    return [j for j, t in eps.items() if tell and tell in t]


def build_rows(w: dict, eps: dict) -> list:
    """[{kind, item, tag, q, own, own_n, sibs, old, new, shared_word}] (see the module doc, ROWS). eps {idx: text} of
    the indexed (non-permanent) episodes."""
    superseded = {w["old_of"][u] for u in w["upd"]}
    sib = {}
    for p in w["pairs"]:
        if p["kind"] == "sibling":
            sib.setdefault(p["a"], []).append(p["b"])
            sib.setdefault(p["b"], []).append(p["a"])
    first = lambda i: (episode_of(w, i, eps) or [None])[0]   # noqa: E731
    rows = []

    def add(kind, iid, **kw):
        it = w["cat"][iid]
        for tag in ("direct", "reworded"):
            q = getattr(it, tag, None)
            if not q:
                continue
            tell = getattr(it, "telling", None) or ""
            rows.append({"kind": kind, "item": iid, "tag": tag, "q": q.strip(),
                         "shared_word": bool(_words(q) & _words(tell)) if tell else None, **kw})
    for i in w["told"]:
        own = episode_of(w, i, eps)
        if i in superseded:
            new = next(u for u in w["upd"] if w["old_of"][u] == i)
            add("old", i, own=own[0] if own else None, own_n=len(own), sibs=[], old=None, new=first(new))
            continue
        sibs = sorted({j for y in sib.get(i, ()) for j in episode_of(w, y, eps)})
        old = first(w["old_of"][i]) if i in w["upd"] else None
        add("told", i, own=own[0] if own else None, own_n=len(own), sibs=sibs, old=old, new=None)
    for i in w["identity"]:
        add("identity", i, own=None, own_n=0, sibs=[], old=None, new=None)
    for i in w["untold"]:
        add("d_frame", i, own=None, own_n=0, sibs=[], old=None, new=None)
    return rows


def cue_text(q: str) -> str:
    return f"User: {q}\n\n"   # the text Hippocampus.similarities reads for a cue


# ================================================================ TODAY: the hippocampus as _speak_turn calls it
def today_rows(b, rows: list) -> tuple:
    """Per row: Hippocampus.recall exactly as Brain._speak_turn calls it (known=True, no route) and the forced top-1
    (Hippocampus.best, same exclude); every episode's scalars and last_fetch put back after each row.
    -> (recalled idx list, forced idx list, record list)."""
    if b.owner_recall is not None or b.recollection_boundary is not None:
        raise ValueError("TODAY reads the default recall path only (no owner_recall, no recollection boundary)")
    h = b.hippocampus
    rec, got, forced = [], [], []
    for r in rows:
        snap = [(e.uses, e.strength, e.last_used) for e in h.episodes]
        lf = getattr(h, "last_fetch", None)
        q = r["q"]
        skip = tuple(i for i, e in enumerate(h.episodes) if e.permanent) if b.recall_skip_permanent else ()
        if h.USE_GATE is not None or h.FREEZE_USE or h.RANK_ON_RAW:   # _speak_turn's `gated` reset
            h.last_fetch = None
        ep, sim = h.recall(b.cortex, b.base, q, question=q.endswith("?"), exclude=skip)
        for e, (u, st, lu) in zip(h.episodes, snap):
            e.uses, e.strength, e.last_used = u, st, lu
        fep, fs = h.best(b.cortex, b.base, q, exclude=skip)
        h.last_fetch = lf
        idx = next((i for i, e in enumerate(h.episodes) if e is ep), None)
        fidx = next((i for i, e in enumerate(h.episodes) if e is fep), None)
        got.append(idx)
        forced.append(fidx)
        rec.append({"item": r["item"], "tag": r["tag"], "question_flag": q.endswith("?"), "recalled": idx,
                    "similarity": float(sim), "forced": fidx, "forced_score": float(fs)})
    return got, forced, rec


# ================================================================ one home
def _open(cortex, seed, home, root, work, bkw):
    src = os.path.join(root, HOMES[home].format(seed=seed))
    life = A._lazy()[0]
    at = life.day_start(3) if home == "lw" else A._evening2()
    return A.brain_copy(src, os.path.join(work, f"{home}_s{seed}"), cortex,
                        {"sleep_seed": seed, **HOME_KW[home], **(bkw or {})}, at), src


def read_home(cortex, seed, home, root, work, lived_path, layers, w, df, bkw=None) -> dict:
    """Everything a home gives: lived rows, the index, question rows (OFF and ON) and TODAY. Tensors kept under '_'."""
    rows_l = lived_rows(lived_path, seed)
    cm, src = _open(cortex, seed, home, root, work, bkw)
    with cm as b:
        plastic, pipe = b._plastic(), b.raw_cortex.pipe
        base = [s.float() for s in b.base]
        eps = {j: e.text for j, e in enumerate(b.hippocampus.episodes) if not e.permanent}
        heard = [t.removeprefix("User: ").strip() for t in eps.values()]
        rows = build_rows(w, eps)
        recalled, forced, trec = today_rows(b, rows)
        ltexts = lived_texts(rows_l, b._asst)
        lv = kin_reads(plastic, base, pipe, ltexts, layers, on=False)
        etexts = {j: f"{t}\n\n" for j, t in eps.items()}
        qtexts = [cue_text(r["q"]) for r in rows]
        reads = {on: kin_reads(plastic, base, pipe, list(etexts.values()) + qtexts, layers, on=on) for on in (False, True)}
        cortex_active = bool(getattr(b.cortex, "active", False))
        abstain = bool(getattr(b, "abstain", False))
    lv_you = {t: y for t, (y, _) in zip(ltexts, rows_l)}
    you = {r[0].strip() for r in rows_l}
    miss = [x for x in heard if x not in you]
    for r in rows:
        r["pos"] = W.q_positions(pipe, w, r["item"], cue_text(r["q"]), r["q"], reads[False][cue_text(r["q"])]["ids"], df) \
            if r["kind"] == "told" and getattr(w["cat"][r["item"]], "telling", None) else {"entity": None}
        r["entity_word"] = W.entity_word(w, r["item"], df) if r["kind"] == "told" else None
    return {"src": src, "rows": rows, "eps": eps, "recalled": recalled, "forced": forced, "today_rec": trec,
            "lived": {"n_texts": len(ltexts), "n_rows": sum(len(v["ids"]) for v in lv.values()),
                      "heard_episodes": len(heard), "missing_from_lived": miss, "matches_home": not miss and bool(heard),
                      "source": lived_path},
            "cortex_active": cortex_active, "abstain": abstain, "_lv": lv, "_lv_you": lv_you, "_reads": reads, "_etexts": etexts, "_pipe": pipe}


def layer_metrics(h: dict, l: int, on: bool = False) -> dict:
    """Every variant's metrics at layer l (taus for S_w and S_top2), plus the weight distribution and the winning
    tokens at tau 0.8. Reads from read_home's tensors."""
    lvl = list(h["_lv"].items())
    lvX = torch.cat([v["rows"][l] for _, v in lvl])
    seg = torch.cat([torch.full((v["rows"][l].shape[0],), k, dtype=torch.long) for k, (_, v) in enumerate(lvl)])
    you_l = [h.get("_lv_you", {}).get(t, "") for t, _ in lvl]
    mu = lvX.mean(0)
    Lv = unit_centred(lvX, mu)
    reads, rows = h["_reads"][on], h["rows"]
    E = {j: unit_centred(reads[t]["rows"][l], mu) for j, t in h["_etexts"].items()}
    out = {"mu_norm": float(mu.norm()), "n_lived_rows": int(Lv.shape[0]),
           "rows_indexed": int(sum(x.shape[0] for x in E.values())), "episodes": len(E), "tau": {}}
    Qs = [unit_centred(reads[cue_text(r["q"])]["rows"][l], mu) for r in rows]
    keeps = [loo_keep(seg, you_l, loo_drop(r, h["eps"])) for r in rows]
    out["loo_dropped_rows"] = [int((~k).sum()) for k in keeps]
    for tau in TAUS:
        ws = [usage_weight(n_sim(Q, Lv, tau)) for Q in Qs]
        wl = [usage_weight(n_sim(Q, Lv, tau, k)) for Q, k in zip(Qs, keeps)]
        sc = [{j: episode_scores(Q, wq, Ej) for j, Ej in E.items()} for Q, wq in zip(Qs, ws)]
        for d, Q, wq in zip(sc, Qs, wl):
            for j, Ej in E.items():
                d[j]["w_loo"] = episode_scores(Q, wq, Ej)["w"]
        uni = [add_u_ex(d) for d in sc]
        rec = {v: summarise(rows, [{j: s[v] for j, s in d.items()} for d in sc]) for v in VARIANTS}
        ent, frame, win_ent, n_ent = [], [], 0, 0
        for r, wq, d in zip(rows, ws, sc):
            if r["kind"] != "told":
                continue
            p = r["pos"].get("entity")
            for k, x in enumerate(wq.tolist()):
                (ent if k == p else frame).append(x)
            if p is not None:
                n_ent += 1
                jw, _ = top1({j: s["w"] for j, s in d.items()})
                win_ent += jw is not None and d[jw]["t"] == p
        q = lambda xs: {"n": len(xs), "median": statistics.median(xs) if xs else None,   # noqa: E731
                        "mean": statistics.fmean(xs) if xs else None,
                        "p90": float(torch.quantile(torch.tensor(xs, dtype=torch.float64), 0.9)) if xs else None}
        rec["weights"] = {"entity": q(ent), "frame": q(frame), "rows_with_entity": n_ent,
                          "universal_tokens_per_row": q([int(u.sum()) for u in uni]),
                          "winning_token_is_entity": (win_ent / n_ent) if n_ent else None}
        if tau == TAU:
            pipe = h["_pipe"]
            dec = lambda ids, k: pipe.decode([ids[k]]) if ids and 0 <= k < len(ids) else None   # noqa: E731
            rec["winners"] = []
            for r, d in zip(rows, sc):
                jw, _ = top1({j: s["w"] for j, s in d.items()})
                qi = reads[cue_text(r["q"])]["ids"]
                rec["winners"].append(None if jw is None else {
                    "episode": jw, "q_token": dec(qi, d[jw]["t"]),
                    "e_token": dec(reads[h["_etexts"][jw]]["ids"], d[jw]["u_tok"])})
            rec["_weights_rows"] = [wq.tolist() for wq in ws]
        out["tau"][str(tau)] = rec
    return out


def engagement_void(h: dict) -> list:
    why = []
    if not h["lived"]["matches_home"]:
        why.append(f"the lived source does not cover the home's heard episodes ({h['lived']['missing_from_lived'][:3]})")
    if not h["lived"]["n_rows"]:
        why.append("no lived row")
    lost = [f"{r['item']}:{r['tag']}" for r in h["rows"] if r["kind"] == "told" and r["own"] is None]
    if lost:
        why.append(f"told item episode not found: {lost}")
    return why


# ================================================================ the run
def run(cortex, seeds, homes, root, work, lived: dict, layers=LAYERS, log=print, bkw=None) -> dict:
    layers = tuple(int(l) for l in layers)
    res = {"layers": list(layers), "homes": list(homes), "seeds": {}, "constants": _constants(), "record": RECORD}
    eng, void, top1_sel = {"seeds": {}}, {}, {}
    for s in seeds:
        w = A.build_world(s)
        df = W.catalog_df(w)
        sd = res["seeds"][str(s)] = {}
        for home in homes:
            lp = lived[home].format(seed=s)
            lp = lp if os.path.isabs(lp) else os.path.join(REPO, lp)
            h = read_home(cortex, s, home, root, work, lp, layers, w, df, bkw)
            m = {str(l): {"off": layer_metrics(h, l, False), "on": layer_metrics(h, l, True)} for l in layers}
            today = summarise_today(h["rows"], h["recalled"], h["forced"])
            v = engagement_void(h)
            if v:
                void[f"{s}/{home}"] = v
            sd[home] = {"home": h["src"], "rows": [{k: r[k] for k in ("kind", "item", "tag", "q", "own", "own_n", "sibs",
                                                                       "old", "new", "shared_word", "entity_word")}
                                                   for r in h["rows"]],
                        "episodes": {str(j): t[:120] for j, t in h["eps"].items()}, "layers": m, "today": today,
                        "today_record": h["today_rec"]}
            eng["seeds"].setdefault(str(s), {})[home] = {
                "lived": h["lived"], "cortex_active": h["cortex_active"], "abstain": h["abstain"], "void": v,
                "rows": {k: sum(r["kind"] == k for r in h["rows"]) for k in ("told", "old", "identity", "d_frame")},
                "per_layer": {l: {k: m[l]["off"][k] for k in ("rows_indexed", "episodes", "n_lived_rows", "mu_norm")}
                              for l in m},
                "weights_tau_0.8": {l: m[l]["off"]["tau"][str(TAU)]["weights"] for l in m}}
            if s == SELECT_SEED:
                for l in layers:
                    top1_sel.setdefault(l, []).append(m[str(l)]["off"]["tau"][str(TAU)]["w"]["top1"])
            log(f"[eix s{s} {home}] today TOP1 {_r(today['top1'])} | " + "; ".join(
                f"L{l} TOP1 w {_r(m[str(l)]['off']['tau'][str(TAU)]['w']['top1'])} u "
                f"{_r(m[str(l)]['off']['tau'][str(TAU)]['u']['top1'])}" for l in layers))
    sel = {l: (statistics.fmean(v) if v and all(x is not None for x in v) else None) for l, v in top1_sel.items()}
    lstar = pick_layer(sel)
    res["l*_scores"] = {str(l): v for l, v in sel.items()}
    res["l*"] = lstar
    per, cav = {}, {}
    if lstar is not None:
        for s, sd in res["seeds"].items():
            for home, hd in sd.items():
                t = hd["layers"][str(lstar)]["off"]["tau"][str(TAU)]
                per.setdefault(s, {})[home] = {"top1_w": t["w"]["top1"], "top1_u": t["u"]["top1"],
                                               "top1_h": hd["today"]["top1"], "sib_err": t["w"]["sib_err"],
                                               "false": t["w"]["false"]}
                cav.setdefault(s, {})[home] = {"top1_u_ex": t["u_ex"]["top1"], "top1_w_loo": t["w_loo"]["top1"],
                                               "false_w_loo": t["w_loo"]["false"]}
    res["judged"] = per
    res["verdict"] = eix_verdict(lstar, per, void, seeds=tuple(seeds), homes=tuple(homes))
    res["verdict"]["caveat"] = e4_ex_caveat(per, cav)
    if set(seeds) != set(SEEDS):
        res["verdict"]["note"] = f"seeds run {list(seeds)} (the rule needs {list(SEEDS)})"
    res["engaged"] = eng
    return res


def _constants():
    return {"LAYERS": list(LAYERS), "TAUS": list(TAUS), "TAU": TAU, "SELECT_SEED": SELECT_SEED,
            "E": [E1_TOP1, E2_SIB, E3_FALSE, E4_GAIN_U, E5_GAIN_H], "HOMES": HOMES, "LIVED": LIVED}


def _r(x, n=3):
    return None if x is None else round(x, n)


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


# ================================================================ outputs
def _f(x):
    return f"{x:.3g}" if isinstance(x, float) else str(x)


def _caveat_line(c) -> str:
    if not c:
        return "CAVEAT: E4 is mechanically easy (S_u ~1 for every episode through the shared prefix); no E4_ex read.\n"
    g = ", ".join(f"{k} {_f(x)}" for k, x in c.get("gain_w_over_u_ex", {}).items())
    lo = ", ".join(f"{k} TOP1 {_f(x.get('top1_w_loo'))} FALSE {_f(x.get('false_w_loo'))}" for k, x in c.get("w_loo", {}).items())
    return (f"CAVEAT: E4 is mechanically easy; weighted vs u_ex gain = {g} (E4_ex holds everywhere: "
            f"{c.get('E4_ex_all')}). A GO is read as the usage weight's work only if E4_ex holds. "
            f"Without the self-count (w_loo, report-only): {lo}\n")


def render_md(res: dict) -> str:
    v = res.get("verdict", {})
    L = [f"# EIX Step 0 (usage-weighted token index vs today's recall), {res.get('date')}",
         f"\n_report-only; cortex {res.get('model')}; device {res.get('device')}; seeds {res.get('seeds_run')}; data root "
         f"{res.get('data_root')}; commit {res.get('code_commit')}_\n",
         f"**Verdict: {v.get('verdict')}**" + (f" ({v.get('why')})" if v.get("why") else "") + f"; l* = {res.get('l*')}",
         "\nRules: " + "; ".join(f"{k}: {t}" for k, t in RULES.items()),
         f"\nl* scores (s{SELECT_SEED} S_w TOP1 at tau {TAU}, mean over homes): {json.dumps(res.get('l*_scores'))}\n",
         f"Judged at l*: {json.dumps(res.get('judged'))}\n",
         _caveat_line(v.get("caveat")),
         "## Per home, adapters OFF (judged condition)\n",
         "| seed | home | layer | tau | TOP1 w | TOP1 u | TOP1 u_ex | TOP1 top2 | TOP1 w_loo / FALSE w_loo | TOP1 today | dir / rew (w) | SIB-ERR w / u / today | "
         "FALSE w / u / today | UPD new>old w | TOP1 ON w | w entity med | w frame med | win tok = entity |",
         "|---" * 18 + "|"]
    tl = []
    for s, sd in res["seeds"].items():
        for home, hd in sd.items():
            td = hd["today"]
            for l, d in hd["layers"].items():
                for tau, t in d["off"]["tau"].items():
                    wq = t["weights"]
                    on = d["on"]["tau"][tau]["w"]["top1"]
                    L.append(f"| {s} | {home} | {l} | {tau} | {_f(t['w']['top1'])} | {_f(t['u']['top1'])} | "
                             f"{_f(t['u_ex']['top1'])} | {_f(t['top2']['top1'])} | {_f(t['w_loo']['top1'])} / {_f(t['w_loo']['false'])} | "
                             f"{_f(td['top1'])} | {_f(t['w']['top1_direct'])} / "
                             f"{_f(t['w']['top1_reworded'])} | {_f(t['w']['sib_err'])} / {_f(t['u']['sib_err'])} / "
                             f"{_f(td['sib_err'])} | {_f(t['w']['false'])} / {_f(t['u']['false'])} / {_f(td['false'])} | "
                             f"{_f(t['w']['upd_new_over_old'])} | {_f(on)} | {_f(wq['entity']['median'])} | "
                             f"{_f(wq['frame']['median'])} | {_f(wq['winning_token_is_entity'])} |")
            tl.append(f"- s{s} {home} today: fired on told {_f(td['fired_told'])}, forced top-1 TOP1 "
                      f"{_f(td['forced_top1'])} SIB-ERR {_f(td['forced_sib_err'])}; told rows {td['n_told']}, sibling "
                      f"rows {td['n_sib_rows']}, D rows {td['n_d']}")
    L += ["", *tl, ""]
    ls = res.get("l*")
    if ls is not None:
        L.append(f"\n## Rows at l* = {ls}, tau {TAU}, adapters OFF\n")
        L += ["| seed | home | kind | item | tag | shared word | w class | u class | today | best w | own w | q token -> "
              "episode token |", "|---" * 12 + "|"]
        for s, sd in res["seeds"].items():
            for home, hd in sd.items():
                t = hd["layers"][str(ls)]["off"]["tau"][str(TAU)]
                for r, pw, pu, pt, win in zip(hd["rows"], t["w"]["rows"], t["u"]["rows"], hd["today"]["rows"],
                                              t["winners"]):
                    tok = f"{win['q_token']!r} -> {win['e_token']!r} (ep {win['episode']})" if win else "tie"
                    L.append(f"| {s} | {home} | {r['kind']} | {r['item']} | {r['tag']} | {r['shared_word']} | "
                             f"{pw['cls']} | {pu['cls']} | {pt['cls']} | {_f(pw['best'])} | {_f(pw['own'])} | {tok} |")
    L.append("\nNotes: the catalog (entity words, item labels, shared-word flags) is used only to score and to report; "
             "the index reads no text. ON = episodes and questions read with the home's adapters, usage statistics "
             "unchanged (report-only). TODAY calls recall with known=True (Brain.hear with abstain OFF, the default); a "
             "home with abstain ON would gate rows out first, so TODAY can only fire more often than the live brain "
             "(conservative for E5). Usage-stream bias (rule fixed before data, kept): the lived stream holds every "
             "telling and some question strings verbatim, so told rows' tokens self-count (entity w <= 0.5) while "
             "never-told D entities have n_sim 0 (w 1); this inflates FALSE and handicaps told rows. w_loo (report-only) "
             "drops the row's own question and telling turns from n_sim.\n")
    L.append(f"\n## Engaged\n\n```\n{json.dumps(_strip(res.get('engaged')), default=str)[:6000]}\n```")
    return "\n".join(L) + "\n"


def write_out(res: dict, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, NAME)
    with open(base + ".json", "w") as fh:
        json.dump(_strip(res), fh, indent=1, default=lambda o: o.tolist() if torch.is_tensor(o) else str(o))
    with open(base + ".md", "w") as fh:
        fh.write(render_md(res))
    return base


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="EIX Step 0: usage-weighted token index vs today's recall (report-only)")
    ap.add_argument("--seeds", nargs="+", default=["42", "43"], help="e.g. --seeds 42 43 (or 42,43)")
    ap.add_argument("--homes", nargs="+", default=list(HOMES), choices=list(HOMES))
    ap.add_argument("--layers", default=",".join(str(l) for l in LAYERS),
                    help="the fixed grid (tests / smoke on a small cortex only)")
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--data-root", default=None, help="brain_data root (default: the worktree's, else the main checkout's)")
    ap.add_argument("--work", default=WORK_DEFAULT, help="disk scratch for home copies (not /tmp, never a saved home)")
    ap.add_argument("--lived-lw", default=LIVED["lw"], help="the lw homes' lived JSON ({seed} formatted)")
    ap.add_argument("--lived-uon", default=LIVED["uon"], help="the uon homes' lived JSON ({seed} formatted)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cuda-precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--brain-kw", default=None, help="JSON dict of extra Brain(...) args for every copy (tests / smoke)")
    a = ap.parse_args(argv)
    a.seeds = [int(x) for s in a.seeds for x in str(s).split(",") if x.strip()]
    a.layers = tuple(int(x) for x in a.layers.split(",") if x.strip())
    a.brain_kw = json.loads(a.brain_kw) if a.brain_kw else None
    if not a.layers:
        ap.error("--layers is empty")
    return a


def main(argv=None, cortex=None, log=print):
    a = parse_args(argv)
    root = A.resolve_data_root(a.data_root)
    work = os.path.abspath(a.work)
    for s in a.seeds:
        for h in a.homes:
            A.check_disjoint(os.path.join(root, HOMES[h].format(seed=s)), work)
    os.makedirs(work, exist_ok=True)
    work = tempfile.mkdtemp(prefix="eix_", dir=work)   # a fresh run dir: cleanup never touches what --work held
    t0 = time.time()
    if cortex is None:
        from brain.cortex import Cortex, resolve_model
        cortex = Cortex(model_path=resolve_model(a.model), device=a.device, cuda_precision=a.cuda_precision)
    load_s = round(time.time() - t0, 1)
    try:
        res = run(cortex, a.seeds, a.homes, root, work, {"lw": a.lived_lw, "uon": a.lived_uon}, a.layers, log,
                  a.brain_kw)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    res = A._header(res, a, root, load_s)
    res["record"] = RECORD
    res["total_s"] = round(time.time() - t0, 1)
    if res.get("code_commit"):
        res["engaged"]["harness_commit"] = res["code_commit"]
    p = write_out(res, a.out)
    log(f"EIX-S0 {res['verdict']['verdict']} (l* {res['l*']}) -> {p}.json")
    return res["verdict"]["verdict"]


if __name__ == "__main__":
    main()
