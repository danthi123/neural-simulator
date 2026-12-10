# Capability: Lifelong learning
# Record: brain/research/2026-12-11-recognition-v2-design.md (section 4)
# Expected-fail: R1 fails if fetch and cortex read confuse the same frame-sharers
"""RFG offline screen (design section 4): the recollection-and-familiarity gate read on copies of finished homes.

Per (cue, home): fetch(cue) = the hippocampal recall of the cue as a heard statement (question=False, the spontaneous
bar), on the gated path with Hippocampus.FREEZE_USE = True (uses, last_used, silent and strength asserted unchanged);
rho_k(cue) = S1_alone_k(cue) / m_k, S1 = the base-surprisal-weighted lift of block k ALONE (k at gain 1, every other
frozen block at 0) over all blocks at 0 (the per-text arithmetic of screen/recog_screen_all.py score_alone, verbatim);
m_k = the median S1 of block k over the non-permanent episodes its night replayed. raised(cue) = {k : fetch(cue) = e,
k in index(e), m_k >= theta, rho_k(cue) >= 0.5}. Donor homes: the donor block alone in slot 1 with its own m_donor,
against the paired trunk's fetch and slot-1 index (the FR construction). Bars R1-R4 and the report-only lines as
written in section 4. Homes are copied to a temp dir under wt-decay/_scratch first; originals are never opened.

Index (design 2a): block k = every non-permanent episode in night k's replay list. Primary variant "replay"; the
"own" variant (the screens' own sets: on SSR/RGR trunks block 2-4 = that day's fillers (+C), B' only in block 1) is
report only. On full_11 the replay lists come from the night records (store, silent_before, retire.retired); on the
SSR/RGR trunks from the night stores and the runner-set silent flags (A' silent from night 2); both are checked
against the night records' n_replayed and replayed compositions.

Usage: python rfg_screen.py <out.json> [--homes full_11,donor_11,...] [--smoke] [--check]
  --smoke: full_11 block 1 only, 10 cues per set (plus block 1's own episodes for m_1); not evidence.
  --check: CPU only, no model: index, cue sets and R4 pairs from the records."""
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import statistics
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))   # the wt-decay worktree
sys.path.insert(0, ROOT)
from brain.experiments import silent_step0 as S   # noqa: E402

SCR = os.path.join(ROOT, "_scratch")
DEC = os.path.join(SCR, "decay0full")
DEC_RES = os.path.join(ROOT, "brain", "experiments", "results", "decay_blocks_step0")
MIX = os.path.normpath(os.path.join(ROOT, "..", "wt-mixday"))
RGR_RES = os.path.join(MIX, "brain", "experiments", "results", "recog_blocks_step0")
SSR_RES = os.path.join(MIX, "brain", "experiments", "results", "silent_blocks_step0")
CUES = os.path.join(HERE, "cues.json")
SCREEN_ALL = os.path.join(DEC_RES, "screen", "recog_screen_all.py")
SCREEN_ALL_JSON = os.path.join(DEC_RES, "screen", "recog_screen_all.json")
RHO_STAR = 0.5
SETS = ("OWN", "PARA", "LURE_F", "LURE_U", "OTHER")
UGE_KW = {"block_recog": "onset", "block_decay": "use"}


def _homes():
    h = {"full_11": dict(path=f"{DEC}/homes/full_11", seed=11, kind="trunk", life="uge", kw=UGE_KW,
                         plan=f"{DEC}/plan_11.json", night=f"{DEC_RES}/night_full_11_{{n}}.json", role="dev"),
         "donor_11": dict(path=f"{DEC}/homes/donor_11", seed=11, kind="donor", pair="full_11", kw={},
                          plan=f"{DEC}/plan_11.json", night=f"{DEC_RES}/night_donor_11_{{n}}.json", role="dev")}
    for s in (9, 10):
        h[f"trunk_{s}"] = dict(path=f"{MIX}/_scratch/recog0full/homes/trunk_{s}", seed=s, kind="trunk", life="ssr",
                               kw={}, plan=f"{RGR_RES}/plan_{s}.json", night=f"{RGR_RES}/night_trunk_{s}_{{n}}.json",
                               role="dev")
        h[f"donor_{s}"] = dict(path=f"{MIX}/_scratch/recog0full/homes/donor_{s}", seed=s, kind="donor",
                               pair=f"trunk_{s}", kw={}, plan=f"{RGR_RES}/plan_{s}.json",
                               night=f"{RGR_RES}/night_donor_{s}_{{n}}.json", role="dev")
    for s in (7, 8):
        h[f"trunk_{s}"] = dict(path=f"{MIX}/_scratch/silentblocks0/homes/trunk_{s}", seed=s, kind="trunk", life="ssr",
                               kw={}, plan=f"{SSR_RES}/plan_{s}.json", night=f"{SSR_RES}/night_trunk_{s}_{{n}}.json",
                               role="holdout")
        h[f"donor_{s}"] = dict(path=f"{MIX}/_scratch/silentblocks0/homes/donor_{s}", seed=s, kind="donor",
                               pair=f"trunk_{s}", kw={}, plan=f"{SSR_RES}/plan_{s}.json",
                               night=f"{SSR_RES}/night_donor_{s}_{{n}}.json", role="holdout")
    return h


HOMES = _homes()
ORDER = ["full_11", "donor_11", "trunk_9", "donor_9", "trunk_10", "donor_10", "trunk_7", "donor_7", "trunk_8",
         "donor_8"]
TRUNKS = [k for k in ORDER if HOMES[k]["kind"] == "trunk"]
DONORS = [k for k in ORDER if HOMES[k]["kind"] == "donor"]


def _load(p):
    with open(p) as f:
        return json.load(f)


def _need(p):
    if not os.path.exists(p):
        raise SystemExit(f"missing: {p}")
    return p


def _sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ---------------------------------------------------------------- index (pure; CPU-checkable)
def expected_replay(spec, plan, n):
    """The plan's replay set per night (items), for the composition check."""
    if spec["kind"] == "donor":
        return set(plan["donor"])
    if n == 1:
        return set(plan["Ap"] + plan["Bp"])
    if spec["life"] == "uge":   # UGE-CR full: U+fill2 / fill3 / U+C+fill4 (retired and un-silenced per the records)
        return {2: set(plan["U"] + plan["fill"]["2"]), 3: set(plan["fill"]["3"]),
                4: set(plan["U"] + plan["C"] + plan["fill"]["4"])}[n]
    out = set(plan["Bp"])       # SSR/RGR trunk: A' silent from night 2, B' every night, fillers kept, C on day 4
    for d in range(2, n + 1):
        out |= set(plan["fill"][str(d)])
    if n == 4:
        out |= set(plan["C"])
    return out


def own_sets(spec, plan):
    """The screens' own sets (the "own" index variant): what each block's night replayed that was new to it."""
    if spec["kind"] == "donor":
        return {1: set(plan["donor"])}
    if spec["life"] == "uge":
        return {k: expected_replay(spec, plan, k) for k in (1, 2, 3, 4)}
    return {1: set(plan["Ap"] + plan["Bp"]), 2: set(plan["fill"]["2"]), 3: set(plan["fill"]["3"]),
            4: set(plan["fill"]["4"] + plan["C"])}


def build_index(spec, eps, nights, plan, item_of):
    """-> dict with replay lists per night (episode indices), per-variant episode index {i: [k...]}, own items per
    block, and the record checks. eps: the home's episodes.json rows. nights: {n: night record}."""
    perm = {i for i, e in enumerate(eps) if e["permanent"]}
    replay, checks = {}, {}
    for n, r in sorted(nights.items()):
        store = r["store"]
        if spec["kind"] == "trunk" and spec["life"] == "uge":
            off = set(r["silent_before"]) | set((r.get("retire") or {}).get("retired", []))
            src = "record: store, silent_before, retire.retired"
        elif spec["kind"] == "trunk":
            off = {i for i in range(store) if eps[i].get("silent")} if n >= 2 else set()
            src = "record store + runner-set silent flags (A' silent from night 2)"
        else:
            off = set()
            src = "record store (one night)"
        lst = [i for i in range(store) if i not in perm and i not in off]
        replay[n] = lst
        items = {item_of[eps[i]["text"]] for i in lst}
        exp = expected_replay(spec, plan, n)
        n_perm = len([p for p in perm if p < store])
        checks[n] = {"source": src, "n_replayed_rebuilt": len(lst) + n_perm, "n_replayed_record": r["n_replayed"],
                     "count_ok": len(lst) + n_perm == r["n_replayed"],
                     "items_vs_plan_ok": items == exp,
                     "items_not_in_plan": sorted(items - exp), "plan_items_not_replayed": sorted(exp - items)}
        comp = r.get("replayed")
        if comp is not None:
            checks[n]["record_composition"] = {k: v for k, v in comp.items() if v}
    own = own_sets(spec, plan)
    idx = {"replay": {}, "own": {}}
    for n, lst in replay.items():
        for i in lst:
            idx["replay"].setdefault(i, []).append(n)
            if item_of[eps[i]["text"]] in own[n]:
                idx["own"].setdefault(i, []).append(n)
    own_items = {v: {} for v in idx}
    for v, m in idx.items():
        for i, ks in m.items():
            for k in ks:
                own_items[v].setdefault(k, set()).add(item_of[eps[i]["text"]])
    return {"replay": replay, "index": idx, "own_items": own_items, "checks": checks}


def cue_sets(plan, items_all, cues, indexed_items, smoke=False):
    """-> {set: [(item, text)]} with text the bare cue (what hear() is given)."""
    from_bank = {i: t for i, t in items_all.items()}
    out = {"OWN": [(i, from_bank[i]) for i in sorted(indexed_items)],
           "PARA": [(i, cues[i]["para"]) for i in sorted(cues)],
           "LURE_F": [(i, cues[i]["lure_f"]) for i in sorted(cues)],
           "LURE_U": [(i, cues[i]["lure_u"]) for i in sorted(cues)],
           "OTHER": [(i, from_bank[i]) for i in sorted(items_all) if i not in indexed_items]}
    if smoke:   # block 1 only: 10 per set (A' first, so the PARA/LURE-U A' lines are read)
        ap = plan["Ap"][:10]
        out = {"OWN": [(i, from_bank[i]) for i in ap], "PARA": [(i, cues[i]["para"]) for i in ap],
               "LURE_F": out["LURE_F"][:10], "LURE_U": [(i, cues[i]["lure_u"]) for i in ap],
               "OTHER": out["OTHER"][:10]}
    return out


def r4_pairs(eps, nights, days, replay, item_of):
    """The rule's onset pairs on full_11 nights 2-4 from the recorded day fetches. Per night n: used_n = non-permanent,
    not silent at the onset, not a retirement candidate (= last_used > last_sleep, exact from the retire record);
    index at onset n = the nights j < n whose replay list holds the episode; cues = the day-n rows whose recorded
    'recalled' text is that episode's text and that ran after it was stored. Rows whose text matches several used
    episodes are paired with each (flagged)."""
    perm = {i for i, e in enumerate(eps) if e["permanent"]}
    out = {}
    for n in (2, 3, 4):
        r = nights[n]
        cand = {x["index"] for x in r["retire"]["episodes"]}
        if r["retire"].get("n_candidates") != len(cand):
            raise RuntimeError(f"night {n}: retire record lists {len(cand)} of {r['retire'].get('n_candidates')}")
        sil = set(r["silent_before"])
        used = [i for i in range(r["store"]) if i not in perm and i not in sil and i not in cand]
        rows = days[n]["rows"]
        start = days[n]["store"] - sum(1 for x in rows if x.get("stored") is True)
        pairs, ambiguous, have = [], 0, start
        for x in rows:
            rec = x.get("recalled")
            if rec is not None:
                hits = [i for i in used if i < have and eps[i]["text"] == rec]
                ambiguous += len(hits) > 1
                for i in hits:
                    blocks = [j for j in range(1, n) if i in replay[j]]
                    pairs.append({"cue": x["text"], "cue_item": x.get("item"), "ep": i,
                                  "ep_item": item_of.get(eps[i]["text"]), "blocks": blocks})
            if x.get("stored") is True:
                have += 1
        out[n] = {"used": used, "n_used": len(used), "pairs": pairs, "ambiguous_rows": ambiguous,
                  "used_onset_record": {k: v for k, v in (r.get("used_onset") or {}).items() if v},
                  "dt": r["block_recog"]["dt"],
                  "held": [b["k"] + 1 for b in r["block_recog"]["blocks"] if b.get("held")],
                  "recorded_gains_after": [round(b["gain_mean"], 4) for b in r["blocks_after"]]}
    return out


def r4_replay(pairs, rho_of, mk_ok, theta_ok_blocks):
    """Re-run the RFG onset decisions on nights 2-4. rho_of(cue_text, k) -> rho or None (not scored)."""
    g = {1: 1.0}
    log = []
    for n in (2, 3, 4):
        P = pairs[n]
        dec = {}
        for k in sorted(g):
            if k in P["held"]:
                dec[k] = {"branch": "held"}
                continue
            pk = [p for p in P["pairs"] if k in p["blocks"]]
            rhos = [rho_of(p["cue"], k) for p in pk]
            if not pk:
                branch = "decay"
            elif any(x is None for x in rhos):
                branch = "unscored"
            elif not mk_ok.get(k, False):
                branch = "decay"
            elif max(rhos) >= RHO_STAR:
                branch = "raise"
            else:
                branch = "decay"
            g_before = g[k]
            if branch == "decay":
                g[k] = g[k] * 0.5 ** (P["dt"] / 1.0)
            elif branch == "raise":
                g[k] = 1.0
            dec[k] = {"branch": branch, "g_before": round(g_before, 4), "g_after": round(g[k], 4),
                      "n_pairs": len(pk), "pairs": [{"cue": p["cue"], "ep": p["ep"], "ep_item": p["ep_item"],
                                                     "rho": None if r is None else round(r, 4)}
                                                    for p, r in zip(pk, rhos)],
                      "unrecognisable": (None if k not in mk_ok else not mk_ok[k])}
        g[n] = 1.0   # night n freezes block n at gain 1
        log.append({"night": n, "dt": P["dt"], "decisions": {str(k): v for k, v in dec.items()},
                    "gains_after_night": {str(k): round(v, 4) for k, v in sorted(g.items())},
                    "recorded_gains_after_night": P["recorded_gains_after"], "ambiguous_rows": P["ambiguous_rows"]})
    n4 = log[-1]["decisions"]
    b2 = n4.get("2", {}).get("branch")
    return {"nights": log, "g1_end_night4": round(g[1], 4), "block2_night4_branch": b2,
            "pass": (g[1] <= 0.15 and b2 == "raise") if b2 != "unscored" else None}


# ---------------------------------------------------------------- brain reads (GPU)
def score_blocks(b, p, ks, texts):
    """S0/S1 of each text with block k ALONE for every k in ks (slot = k - 1): one 'one' pass per block and ONE shared
    all-blocks-0 pass (score_alone's 'zero' pass is the same state for every k). The per-text arithmetic is
    recog_screen_all.score_alone's, verbatim. Gains, held flags and enabled are restored and checked."""
    import torch
    saved = [[g.detach().clone() for g in bl.gains()] for bl in p.blocks]
    held = [bl.held for bl in p.blocks]
    was = p.enabled
    p.enabled = True
    ones = {}
    try:
        with torch.no_grad():
            for bl in p.blocks:
                bl.held = False
                for g in bl.gains():
                    g.fill_(0.0)
        zero = b._token_lps(p, texts)
        for k in ks:
            with torch.no_grad():
                for j, bl in enumerate(p.blocks):
                    for g in bl.gains():
                        g.fill_(1.0 if j == k - 1 else 0.0)
            ones[k] = b._token_lps(p, texts)
    finally:
        with torch.no_grad():
            for bl, sv, h in zip(p.blocks, saved, held):
                for g, v in zip(bl.gains(), sv):
                    g.copy_(v)
                bl.held = h
        p.enabled = was
    for bl, sv in zip(p.blocks, saved):
        assert all(torch.equal(g, v) for g, v in zip(bl.gains(), sv)), "gains not restored"
    base = b._base_token_lps(p, texts)
    out = {}
    for k in ks:
        rows = []
        for a, z, bs in zip(ones[k], zero, base):
            L, s = (a - z).float().cpu(), (-bs).float().cpu()
            rows.append({"S0": float(L.mean()), "S1": float((s * L).sum() / s.sum().clamp_min(1e-6))})
        out[k] = rows
    return out


def ep_state(h):
    return [(e.uses, e.last_used, e.silent, e.strength) for e in h.episodes]


def fetch_all(b, cues):
    """fetch(cue) for every bare cue text: hear()'s recall of a heard statement, read only (FREEZE_USE, gated path).
    -> {cue: {idx, score, last_fetch, is_telling}}"""
    from brain.brain import _is_telling
    h = b.hippocampus
    skip = tuple(i for i, e in enumerate(h.episodes) if e.permanent) if b.recall_skip_permanent else ()
    before = ep_state(h)
    h.FREEZE_USE = True
    out = {}
    try:
        for c in cues:
            t = c.strip()
            h.last_fetch = None
            ep, sim = h.recall(b.cortex, b.base, t, question=False, exclude=skip)
            lf = h.last_fetch
            if lf is None:
                raise RuntimeError("gated path did not log last_fetch")
            i = lf["idx"]
            if (ep is None) != (i is None) or (ep is not None and h.episodes[i] is not ep):
                raise RuntimeError("last_fetch idx disagrees with the returned episode")
            out[c] = {"idx": i, "score": round(float(sim), 4), "is_telling": _is_telling(t),
                      "last_fetch": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in lf.items()}}
    finally:
        h.FREEZE_USE = False
    after = ep_state(h)
    if after != before:
        raise RuntimeError("a frozen fetch changed an episode (uses / last_used / silent / strength)")
    return out, {"skip_permanent": bool(b.recall_skip_permanent), "abstain": getattr(b, "abstain", None),
                 "reactivate_silent": bool(h.REACTIVATE_SILENT), "n_episodes": len(h.episodes),
                 "n_silent": sum(e.silent for e in h.episodes), "unchanged": True}


def _base_sha(b):
    hsh = hashlib.sha256()
    for t in b.base:
        hsh.update(t.detach().float().cpu().contiguous().numpy().tobytes())
    return hsh.hexdigest()


def open_home(name, cortex, tmp_root):
    from brain.eval import life as L
    spec = HOMES[name]
    tmp = tempfile.mkdtemp(prefix=f"rfg_{name}_", dir=tmp_root)
    work = os.path.join(tmp, "home")
    try:
        shutil.copytree(spec["path"], work)
        S._clock(L.day_start(5))   # the morning after night 4 (trunks) / any time (donors: no fetch)
        from brain.experiments import silent_blocks_step0 as M
        b = M._brain(work, cortex, spec["seed"], **spec["kw"])
    except BaseException:
        S._unclock()
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return b, tmp


# ---------------------------------------------------------------- decisions and bars
def decide(fetch, ep_index, rho, mk_ok, ks):
    idx_blocks = [k for k in (ep_index.get(fetch["idx"], []) if fetch["idx"] is not None else []) if k in ks]
    return {"raised": sorted(k for k in idx_blocks if mk_ok[k] and rho[k] >= RHO_STAR),
            "fetch_only": sorted(k for k in idx_blocks if mk_ok[k]),
            "rho_only": sorted(k for k in ks if mk_ok[k] and rho[k] >= RHO_STAR)}


def analyse_trunk(name, H, variant):
    """Per-cue decisions and the per-home lines under one index variant."""
    ks = H["blocks_scored"]
    ep_index = {int(i): v for i, v in H["index"][variant].items()}
    own = {int(k): set(v) for k, v in H["own_items"][variant].items()}
    mk = {k: H["m"][variant][str(k)]["m"] for k in ks}
    mk_ok = {k: mk[k] is not None and mk[k] >= H["theta"] for k in ks}
    rows = []
    for st, lst in H["cues"].items():
        for item, c in lst:
            f = H["fetch"][c]
            rho = {k: (H["S1"][str(k)][c] / mk[k] if mk[k] else float("nan")) for k in ks}
            d = decide(f, ep_index, rho, mk_ok, ks)
            fi = f["idx"]
            rows.append({"set": st, "item": item, "cue": c, "fetch_idx": fi,
                         "fetch_item": H["ep_item"].get(fi) if fi is not None else None,
                         "fetch_permanent": fi in H["permanent"] if fi is not None else None,
                         "fetch_silent": fi in H["silent"] if fi is not None else None,
                         "fetch_blocks": ep_index.get(fi, []) if fi is not None else [],
                         "score": f["score"], "rho": {str(k): round(v, 4) for k, v in rho.items()}, **d,
                         "src_own": [k for k in ks if item in own.get(k, set())]})
    out = {"m": {str(k): mk[k] for k in ks}, "mk_ok": {str(k): mk_ok[k] for k in ks}}
    # R1 false raises (LURE-F and OTHER, source item not own to k), and the report-only single-read counterfactuals
    fr = {"AND": [], "fetch_only": [], "rho_only": []}
    for r in rows:
        if r["set"] not in ("LURE_F", "OTHER"):
            continue
        for key, lab in (("raised", "AND"), ("fetch_only", "fetch_only"), ("rho_only", "rho_only")):
            for k in r[key]:
                if k not in r["src_own"]:
                    fr[lab].append({"set": r["set"], "item": r["item"], "cue": r["cue"], "k": k,
                                    "rho": r["rho"][str(k)], "fetch_item": r["fetch_item"]})
    out["false_raises"] = fr
    out["n_false"] = {k: len(v) for k, v in fr.items()}
    out["n_cues_r1"] = sum(r["set"] in ("LURE_F", "OTHER") for r in rows)
    out["lure_f_raise_own_source"] = [{"item": r["item"], "cue": r["cue"], "k": k} for r in rows
                                      if r["set"] == "LURE_F" for k in r["raised"] if k in r["src_own"]]
    # R2
    by_item = {r["item"]: r for r in rows if r["set"] == "OWN"}
    ap = H["plan_Ap"]
    a1 = [by_item[i] for i in ap if i in by_item]
    out["R2_block1"] = {"n": len(a1), "raised": sum(1 in r["raised"] for r in a1),
                        "fetch_half": sum(1 in r["fetch_blocks"] for r in a1),
                        "rho_half": sum(r["rho"].get("1", -1) >= RHO_STAR for r in a1),
                        "fetch_own_item": sum(r["fetch_item"] == r["item"] for r in a1),
                        "fetch_silent": sum(bool(r["fetch_silent"]) for r in a1),
                        "misses": [{"item": r["item"], "fetch_item": r["fetch_item"], "fetch_blocks": r["fetch_blocks"],
                                    "rho1": r["rho"].get("1")} for r in a1 if 1 not in r["raised"]]}
    per_block = {}
    for k in ks:
        if k == 1:
            continue
        n = hit = excl = miss_fetch = miss_rho = 0
        misses = []
        for i in sorted(own.get(k, set())):
            r = by_item.get(i)
            if r is None:
                continue
            if any(i in own.get(j, set()) and j in r["raised"] for j in ks if j < k):
                excl += 1
                continue
            n += 1
            if k in r["raised"]:
                hit += 1
            else:
                miss_fetch += k not in r["fetch_blocks"]
                miss_rho += r["rho"][str(k)] < RHO_STAR
                misses.append({"item": i, "fetch_item": r["fetch_item"], "fetch_blocks": r["fetch_blocks"],
                               f"rho{k}": r["rho"][str(k)]})
        per_block[str(k)] = {"n": n, "raised": hit, "excluded_earlier": excl, "miss_fetch_half": miss_fetch,
                             "miss_rho_half": miss_rho, "misses": misses}
    out["R2_blocks"] = per_block
    # report only: PARA A' (block 1), LURE-U raises, fetch rates
    para = [r for r in rows if r["set"] == "PARA" and r["item"] in ap]
    out["PARA_Ap"] = {"n": len(para), "raised": sum(1 in r["raised"] for r in para),
                      "fetch_rate": sum(1 in r["fetch_blocks"] for r in para),
                      "rho_pass": sum(r["rho"].get("1", -1) >= RHO_STAR for r in para)}
    lu = [r for r in rows if r["set"] == "LURE_U"]
    out["LURE_U"] = {"n": len(lu), "cues_raised": sum(bool(r["raised"]) for r in lu),
                     "raises_own_source": [{"item": r["item"], "cue": r["cue"], "k": k} for r in lu
                                           for k in r["raised"] if k in r["src_own"]],
                     "raises_other_source": [{"item": r["item"], "cue": r["cue"], "k": k} for r in lu
                                             for k in r["raised"] if k not in r["src_own"]]}
    fr_ = {}
    for st in SETS:
        rs = [r for r in rows if r["set"] == st]
        if rs:
            fr_[st] = {"n": len(rs), "fetched": sum(r["fetch_idx"] is not None for r in rs),
                       "to_permanent": sum(bool(r["fetch_permanent"]) for r in rs),
                       "to_silent": sum(bool(r["fetch_silent"]) for r in rs),
                       "to_same_item": sum(r["fetch_item"] == r["item"] for r in rs),
                       "to_indexed": sum(bool(r["fetch_blocks"]) for r in rs),
                       "cross_item_indexed": sum(bool(r["fetch_blocks"]) and r["fetch_item"] != r["item"]
                                                 for r in rs)}
    out["fetch_rates"] = fr_
    return out, rows


def analyse_donor(name, D, T, variant):
    """FR construction: the donor block's rho with m_donor, the trunk's fetch and slot-1 index."""
    ep_index = {int(i): v for i, v in T["index"][variant].items()}
    md = D["m"]
    ok = md is not None and md >= D["theta"]
    apbp = set(T["plan_Ap"]) | set(T["plan_Bp"])
    r3, raised, false = [], [], []
    own1 = set(T["own_items"][variant].get("1", []))
    for st, lst in T["cues"].items():
        for item, c in lst:
            rho = D["S1"][c] / md
            f = T["fetch"][c]
            fb = ep_index.get(f["idx"], []) if f["idx"] is not None else []
            if st == "OWN" and item in apbp:
                r3.append({"item": item, "rho_donor": round(rho, 4)})
            if 1 in fb and ok and rho >= RHO_STAR:
                raised.append({"set": st, "item": item, "cue": c, "rho_donor": round(rho, 4)})
                if st in ("LURE_F", "OTHER") and item not in own1:
                    false.append(raised[-1])
    return {"m_donor": md, "unrecognisable": not ok, "R3_n": len(r3),
            "R3_over": [x for x in r3 if x["rho_donor"] >= RHO_STAR],
            "R3_max": max((x["rho_donor"] for x in r3), default=None), "R3_rows": r3,
            "FR_raised": raised, "FR_false_raises": false}


# ---------------------------------------------------------------- main
def prepare(args):
    bank = S._bank()
    items_all = {i: it.telling for i, it in bank.ALL.items() if it.telling}
    item_of = {f"User: {t}": i for i, t in items_all.items()}
    cues = _load(CUES)["items"]
    if set(cues) != set(items_all):
        raise SystemExit("cues.json items != bank tellings")
    for i, c in cues.items():
        for k in ("para", "lure_f", "lure_u"):
            if not isinstance(c.get(k), str) or not c[k].strip():
                raise SystemExit(f"cues.json {i}.{k} empty")
    homes = args.homes or (["full_11"] if args.smoke else ORDER)
    for hn in homes:
        if HOMES[hn]["kind"] == "donor" and HOMES[hn]["pair"] not in homes:
            raise SystemExit(f"{hn} needs its trunk {HOMES[hn]['pair']} in --homes")
    pre = {}
    for hn in homes:
        spec = HOMES[hn]
        _need(spec["path"])
        plan = _load(_need(spec["plan"]))
        eps = _load(os.path.join(spec["path"], "episodes.json"))   # read only (the copy is what the brain opens)
        n_nights = 1 if spec["kind"] == "donor" else 4
        nights = {n: _load(_need(spec["night"].format(n=n))) for n in range(1, n_nights + 1)}
        unm = [i for i, e in enumerate(eps) if not e["permanent"] and e["text"] not in item_of]
        if unm:
            raise SystemExit(f"{hn}: episodes not mapped to a bank telling: {unm[:5]}")
        ix = build_index(spec, eps, nights, plan, item_of)
        P = {"spec": {k: v for k, v in spec.items()}, "plan": plan, "eps": eps, "ix": ix,
             "plan_sha256": _sha_file(spec["plan"])}
        if spec["kind"] == "trunk":
            indexed_items = set().union(*ix["own_items"]["replay"].values())
            P["cues"] = cue_sets(plan, items_all, cues, indexed_items, smoke=args.smoke)
            if hn == "full_11":
                days = {n: _load(_need(f"{DEC_RES}/day_full_11_{n}.json")) for n in (2, 3, 4)}
                P["r4"] = r4_pairs(eps, nights, days, ix["replay"], item_of)
        pre[hn] = P
    return {"bank": bank, "items_all": items_all, "item_of": item_of, "cues": cues, "homes": homes, "pre": pre}


def check_only(ctx, out_path):
    res = {}
    for hn in ctx["homes"]:
        P = ctx["pre"][hn]
        ix = P["ix"]
        rec = {"checks": ix["checks"],
               "own_items": {v: {str(k): sorted(s) for k, s in m.items()} for v, m in ix["own_items"].items()},
               "n_indexed_eps": {v: len(m) for v, m in ix["index"].items()}}
        if "cues" in P:
            rec["n_cues"] = {k: len(v) for k, v in P["cues"].items()}
        if "r4" in P:
            rec["r4_pairs"] = {n: {k: v for k, v in x.items() if k != "used"} for n, x in P["r4"].items()}
        res[hn] = rec
        print(hn, json.dumps({n: {k: c[k] for k in ("count_ok", "items_vs_plan_ok", "n_replayed_record")}
                              for n, c in ix["checks"].items()}), rec.get("n_cues"), flush=True)
        if "r4" in P:
            for n, x in P["r4"].items():
                print(f"  R4 night {n}: used {x['n_used']} ({x['used_onset_record']}), pairs "
                      f"{[(p['cue'][:30], p['ep'], p['blocks']) for p in x['pairs'] if p['blocks']]}, "
                      f"ambiguous {x['ambiguous_rows']}, held {x['held']}", flush=True)
    json.dump(res, open(out_path, "w"), indent=1)


def run(ctx, args):
    import torch
    import brain.brain as BB
    from brain.cortex import Cortex, resolve_model
    if BB.RECOG_THETA != 1.0 or BB.GAIN_HALF_LIFE_DAYS != 1.0:
        raise SystemExit(f"theta {BB.RECOG_THETA} / half-life {BB.GAIN_HALF_LIFE_DAYS} are not the design's values")
    theta = BB.RECOG_THETA
    t0 = time.time()
    cortex = Cortex(model_path=resolve_model("1.5b"), device="cuda" if torch.cuda.is_available() else "cpu")
    base_caches = {}
    res = {"meta": {"design": "brain/research/2026-12-11-recognition-v2-design.md section 4", "rho_star": RHO_STAR,
                    "theta": theta, "smoke": bool(args.smoke), "cues_sha256": _sha_file(CUES),
                    "device": str(cortex.device) if hasattr(cortex, "device") else None,
                    "clock": "life.day_start(5) (the morning after night 4)", "homes": ctx["homes"],
                    "deviations_review": [
                        "fetch skips hear()'s 'known' gate: that gate applies only under abstain and to non-tellings; "
                        "every cue is a statement and abstain is logged per home, so raw fetch = hear() fetch here",
                        "fetch and rho run on the saved night-4 home: block gains are the life's, not the RFG rule's "
                        "day-5 gains (cue keys read the cortex with those gains)"]},
           "homes": {}}
    H = {}
    for hn in ctx["homes"]:
        P = ctx["pre"][hn]
        spec = P["spec"]
        th = time.time()
        if spec["kind"] == "trunk":
            cue_texts = list(dict.fromkeys(c for lst in P["cues"].values() for _, c in lst))
        else:
            cue_texts = list(dict.fromkeys(c for lst in ctx["pre"][spec["pair"]]["cues"].values() for _, c in lst))
        eps = P["eps"]
        ix = P["ix"]
        m_texts = {n: [eps[i]["text"] for i in lst] for n, lst in ix["replay"].items()}
        extra = []
        if "r4" in P:
            extra = [p["cue"] for x in P["r4"].values() for p in x["pairs"]]
        if args.smoke and spec["kind"] == "trunk":
            ks = [1]
        else:
            ks = [1] if spec["kind"] == "donor" else [1, 2, 3, 4]
        score_strs = list(dict.fromkeys([f"User: {c.strip()}\n\n" for c in cue_texts + extra]
                                        + [f"{t}\n\n" for n in ks for t in m_texts[n]]))
        b, tmp = open_home(hn, cortex, SCR)
        try:
            p = b._plastic()
            labels = [bl.label for bl in p.blocks]
            want = [f"night{k}" for k in range(1, (1 if spec["kind"] == "donor" else 4) + 1)]
            if labels != want:
                raise RuntimeError(f"{hn}: blocks {labels}, expected {want}")
            sha = _base_sha(b)
            b.__dict__["_base_lp_cache"] = base_caches.setdefault(sha, {})
            fetch, fmeta = ({}, None)
            if spec["kind"] == "trunk":
                tf = time.time()
                fetch, fmeta = fetch_all(b, cue_texts + [c for c in extra if c not in cue_texts])
                fmeta["seconds"] = round(time.time() - tf, 1)
            ts = time.time()
            sc = score_blocks(b, p, ks, score_strs)
            s_secs = round(time.time() - ts, 1)
            S1 = {str(k): {} for k in ks}
            S0 = {str(k): {} for k in ks}
            for k in ks:
                for t, r in zip(score_strs, sc[k]):
                    S1[str(k)][t] = r["S1"]
                    S0[str(k)][t] = r["S0"]
            if args.smoke and hn == "full_11":   # reuse check: score_alone of recog_screen_all.py on 5 texts
                spec_ = importlib.util.spec_from_file_location("recog_screen_all", SCREEN_ALL)
                mod = importlib.util.module_from_spec(spec_)
                spec_.loader.exec_module(mod)
                sub = score_strs[:5]
                ref = mod.score_alone(b, p, 0, sub)
                diff = max(abs(r["S1"] - S1["1"][t]) for r, t in zip(ref, sub))
                old = _load(SCREEN_ALL_JSON).get("full_11:block1:night1", {}).get("rows", {})
                odiff = [abs(old[i]["S1"] - S1["1"].get(f"User: {ctx['items_all'][i]}\n\n"))
                         for i in old if f"User: {ctx['items_all'][i]}\n\n" in S1["1"]]
                res["meta"]["reuse_check"] = {"score_alone_max_abs_diff_S1": diff,
                                              "vs_recog_screen_all_json_n": len(odiff),
                                              "vs_recog_screen_all_json_max_abs_diff_S1": max(odiff, default=None)}
                print("reuse check", res["meta"]["reuse_check"], flush=True)
                if diff > 1e-4:
                    raise RuntimeError(f"shared-zero scoring differs from score_alone by {diff}")
        finally:
            b.release()
            S._unclock()
            shutil.rmtree(tmp, ignore_errors=True)
        rec = {"role": spec["role"], "kind": spec["kind"], "seed": spec["seed"], "kw": spec["kw"],
               "plan_sha256": P["plan_sha256"], "blocks_scored": ks, "theta": theta,
               "index_checks": ix["checks"], "fetch_meta": fmeta, "seconds_score": s_secs,
               "n_texts_scored": len(score_strs)}
        if spec["kind"] == "trunk":
            rec["m"] = {}
            for v in ("replay", "own"):
                rec["m"][v] = {}
                for k in ks:
                    eps_k = [i for i, bl in ix["index"][v].items() if k in bl]
                    vals = [S1[str(k)][f"{eps[i]['text']}\n\n"] for i in eps_k]
                    uniq = list({eps[i]["text"]: S1[str(k)][f"{eps[i]['text']}\n\n"] for i in eps_k}.values())
                    rec["m"][v][str(k)] = {"m": statistics.median(vals) if vals else None, "n_eps": len(vals),
                                           "m_unique_tellings": statistics.median(uniq) if uniq else None,
                                           "n_tellings": len(uniq)}
            rec.update(index={v: {str(i): bl for i, bl in m.items()} for v, m in ix["index"].items()},
                       own_items={v: {str(k): sorted(s) for k, s in m.items()} for v, m in ix["own_items"].items()},
                       cues={k: [list(x) for x in v] for k, v in P["cues"].items()}, plan_Ap=P["plan"]["Ap"],
                       plan_Bp=P["plan"]["Bp"],
                       ep_item={i: ctx["item_of"].get(e["text"]) for i, e in enumerate(eps)},
                       permanent={i for i, e in enumerate(eps) if e["permanent"]},
                       silent={i for i, e in enumerate(eps) if e.get("silent")})
            rec["fetch"] = fetch
            rec["S1"] = {k: {c: v[f"User: {c.strip()}\n\n"] for c in fetch} for k, v in S1.items()}
            rec["S1_ep"] = S1
            H[hn] = rec
            lines = {}
            for v in ("replay", "own"):
                lines[v], rows = analyse_trunk(hn, rec, v)
                if v == "replay":
                    rec["rows"] = rows
            rec["lines"] = lines
            if "r4" in P:
                mk = {k: rec["m"]["replay"][str(k)]["m"] for k in ks}
                mk_ok = {k: mk[k] is not None and mk[k] >= theta for k in ks}

                def rho_of(cue, k, S1=S1, mk=mk):
                    if str(k) not in S1:
                        return None
                    return S1[str(k)][f"User: {cue.strip()}\n\n"] / mk[k]
                rec["R4"] = r4_replay(P["r4"], rho_of, mk_ok, ks)
                rec["R4"]["flags"] = [
                    "rho and m_k are read on the night-4-end home (live adapter and blocks as saved after night 4), "
                    "not at each block's own freeze time (that state is not kept)",
                    "the day fetches are the registered UGE-CR life's; an RFG life diverges after night 2 "
                    "(other gains -> other cortex -> other fetches and retirements); not modelled",
                    "a recorded 'recalled' text names the episode only by text: a row matching several used "
                    "episodes is paired with each (ambiguous_rows counts them)"]
        else:
            vals = [S1["1"][f"{t}\n\n"] for t in m_texts[1]]
            rec["m"] = statistics.median(vals) if vals else None
            rec["m_unique_tellings"] = statistics.median(list({t: S1["1"][f"{t}\n\n"] for t in m_texts[1]}.values()))
            rec["S1"] = {c: S1["1"][f"User: {c.strip()}\n\n"] for c in cue_texts}
            H[hn] = rec
            rec["lines"] = {v: analyse_donor(hn, rec, H[spec["pair"]], v) for v in ("replay", "own")}
        rec["seconds"] = round(time.time() - th, 1)
        summ = rec["lines"]["replay"]
        if spec["kind"] == "trunk":
            ms = ", ".join("%d: %.3f" % (k, rec["m"]["replay"][str(k)]["m"]) for k in ks)
            print(f"{hn}: m {{{ms}}} "
                  f"false AND/fetch/rho {summ['n_false']} of {summ['n_cues_r1']} | A' block1 "
                  f"{summ['R2_block1']['raised']}/{summ['R2_block1']['n']} (fetch {summ['R2_block1']['fetch_half']}, "
                  f"rho {summ['R2_block1']['rho_half']}) | {rec['seconds']}s", flush=True)
        else:
            print(f"{hn}: m_donor {rec['m']:.3f} R3 max {summ['R3_max']} over {len(summ['R3_over'])} | FR false "
                  f"{len(summ['FR_false_raises'])} | {rec['seconds']}s", flush=True)
        res["homes"][hn] = rec
    res["bars"], res["report"] = bars(H, ctx, args)
    res["meta"]["seconds"] = round(time.time() - t0, 1)
    table(res)
    for rec in res["homes"].values():   # JSON-safe
        for k in ("permanent", "silent"):
            if k in rec:
                rec[k] = sorted(rec[k])
        rec.pop("S1_ep", None)
    json.dump(res, open(args.out, "w"), indent=1, default=str)
    print(f"wrote {args.out} ({res['meta']['seconds']}s)", flush=True)


def bars(H, ctx, args):
    trunks = [h for h in TRUNKS if h in H]
    donors = [h for h in DONORS if h in H]
    out, rep = {}, {}
    for v in ("replay", "own"):
        L = {h: H[h]["lines"][v] for h in trunks}
        n_false = sum(L[h]["n_false"]["AND"] for h in trunks)
        r1 = {"false_raises": n_false, "n_cues": sum(L[h]["n_cues_r1"] for h in trunks),
              "per_home": {h: L[h]["n_false"]["AND"] for h in trunks}, "pass": n_false == 0,
              "complete": len(trunks) == 5 and not args.smoke}
        b1 = {h: (L[h]["R2_block1"]["raised"], L[h]["R2_block1"]["n"]) for h in trunks}
        pool_n = sum(x["n"] for h in trunks for x in L[h]["R2_blocks"].values())
        pool_hit = sum(x["raised"] for h in trunks for x in L[h]["R2_blocks"].values())
        r2_b1 = all(a >= 14 and n == 16 for a, n in b1.values())
        r2_rest = pool_n > 0 and pool_hit / pool_n >= 0.8
        r2 = {"block1_per_home": b1, "block1_pass": r2_b1,
              "blocks2_4_pooled": [pool_hit, pool_n, round(pool_hit / pool_n, 4) if pool_n else None],
              "blocks2_4_pass": r2_rest if pool_n else None,
              "per_block": {h: {k: [x["raised"], x["n"], x["excluded_earlier"]] for k, x in L[h]["R2_blocks"].items()}
                            for h in trunks},
              "miss_halves_block1": {h: {"fetch_half_miss": L[h]["R2_block1"]["n"] - L[h]["R2_block1"]["fetch_half"],
                                         "rho_half_miss": L[h]["R2_block1"]["n"] - L[h]["R2_block1"]["rho_half"]}
                                     for h in trunks},
              "miss_halves_blocks2_4": {h: {k: [x["miss_fetch_half"], x["miss_rho_half"]]
                                            for k, x in L[h]["R2_blocks"].items()} for h in trunks},
              "pass": r2_b1 and (r2_rest is True), "complete": len(trunks) == 5 and not args.smoke}
        D = {h: H[h]["lines"][v] for h in donors}
        r3 = {"per_donor": {h: {"over": len(D[h]["R3_over"]), "n": D[h]["R3_n"], "max": D[h]["R3_max"],
                                "m_donor": D[h]["m_donor"]} for h in donors},
              "pass": all(len(D[h]["R3_over"]) == 0 for h in donors) if donors else None,
              "complete": len(donors) == 5}
        r4 = H["full_11"]["R4"] if "full_11" in H else None
        out[v] = {"R1": r1, "R2": r2, "R3": r3,
                  "R4": None if r4 is None else {"g1_end_night4": r4["g1_end_night4"],
                                                 "block2_night4": r4["block2_night4_branch"], "pass": r4["pass"]}}
        rep[v] = {"false_by_read": {h: L[h]["n_false"] for h in trunks},
                  "false_by_read_pooled": {k: sum(L[h]["n_false"][k] for h in trunks)
                                           for k in ("AND", "fetch_only", "rho_only")},
                  "PARA_Ap": {h: L[h]["PARA_Ap"] for h in trunks},
                  "PARA_Ap_pooled": {k: sum(L[h]["PARA_Ap"][k] for h in trunks)
                                     for k in ("n", "raised", "fetch_rate", "rho_pass")},
                  "LURE_U": {h: {"cues_raised": L[h]["LURE_U"]["cues_raised"], "n": L[h]["LURE_U"]["n"],
                                 "own_source": len(L[h]["LURE_U"]["raises_own_source"]),
                                 "other_source": len(L[h]["LURE_U"]["raises_other_source"])} for h in trunks},
                  "LURE_F_raise_own_source": {h: L[h]["lure_f_raise_own_source"] for h in trunks},
                  "m_k": {h: {k: H[h]["m"][v][k] for k in H[h]["m"][v]} for h in trunks},
                  "m_donor": {h: H[h]["m"] for h in donors},
                  "fetch_rates": {h: L[h]["fetch_rates"] for h in trunks},
                  "FR_false_raises": {h: len(D[h]["FR_false_raises"]) for h in donors}}
    return out, rep


def table(res):
    print("\n==== RFG offline screen" + (" (SMOKE: not evidence)" if res["meta"]["smoke"] else "") + " ====")
    for v in ("replay", "own"):
        B = res["bars"][v]
        tag = "PRIMARY (design 2a replay-list index)" if v == "replay" else "report only (screens' own-set index)"
        print(f"-- index variant {v}: {tag}")
        r1 = B["R1"]
        print(f"R1 no false raise      : {r1['false_raises']} of {r1['n_cues']} cues {r1['per_home']} -> "
              f"{'PASS' if r1['pass'] else 'FAIL'}{'' if r1['complete'] else ' (incomplete)'}")
        r2 = B["R2"]
        print(f"R2 verbatim recognition: block1 {r2['block1_per_home']} (>=14/16 each); blocks 2-4 pooled "
              f"{r2['blocks2_4_pooled']} (>=0.8) -> {'PASS' if r2['pass'] else 'FAIL'}"
              f"{'' if r2['complete'] else ' (incomplete)'}")
        r3 = B["R3"]
        print(f"R3 donor control       : {r3['per_donor']} -> "
              f"{'n/a' if r3['pass'] is None else ('PASS' if r3['pass'] else 'FAIL')}"
              f"{'' if r3['complete'] else ' (incomplete)'}")
        r4 = B["R4"]
        print("R4 full_11 replay      : " + ("n/a" if r4 is None else
              f"g1 end night 4 {r4['g1_end_night4']} (<=0.15), block 2 night-4 {r4['block2_night4']} -> "
              f"{'n/a' if r4['pass'] is None else ('PASS' if r4['pass'] else 'FAIL')}"))
        rp = res["report"][v]
        print(f"   report: false by read pooled {rp['false_by_read_pooled']}; PARA A' {rp['PARA_Ap_pooled']}; "
              f"LURE-U {rp['LURE_U']}")
        mk = {h: {k: (None if x['m'] is None else round(x['m'], 3)) for k, x in d.items()} for h, d in rp['m_k'].items()}
        md = {h: (None if x is None else round(x, 3)) for h, x in rp['m_donor'].items()}
        print(f"   m_k {mk}; m_donor {md}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--homes", type=lambda s: [x for x in s.split(",") if x])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.homes:
        bad = [h for h in args.homes if h not in HOMES]
        if bad:
            raise SystemExit(f"unknown homes {bad}; known {ORDER}")
        args.homes = [h for h in ORDER if h in args.homes]
    if args.smoke and args.homes and args.homes != ["full_11"]:
        raise SystemExit("--smoke runs full_11 block 1 only")
    ctx = prepare(args)
    if args.check:
        check_only(ctx, args.out)
    else:
        run(ctx, args)


if __name__ == "__main__":
    main()
