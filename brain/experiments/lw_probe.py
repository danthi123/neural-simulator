# Capability: Episodic recall
# Record: brain/research/2026-12-17-next-step-decision.md (section 1: one probe harness, probe-only arms on existing trunks)
# Expected-fail: report-only measurement (oracle episode choice, B*-gated blend, the eix token-index choice); no switch, no
# default, no core edit. tix may STOP: eix_s0 found the told episode on ~0.69 of told rows (u_ex), and the floor (fixed
# before data) also drops some told rows whose best u_ex sits below the never-told median.
"""life_weekly day-3 probe on an existing finished trunk, with report-only arms:

    repro    the banked probe (no patch): must reproduce the banked R/E or the run is VOID
    bl       + inner_recollection blend {"mode":"blend","lam":1.0,"gain":0.5,"gate":"bstar"}
    orc      oracle recall: the R/U question's source episode (the NEW telling for updates) forced, similarity 1.0
    orc_bl   oracle + blend
    tix      brain-native token index (eix_s0's u_ex score; no catalog, no text matching): for every question turn ('?'
             ending, whatever its row kind) Hippocampus.recall returns the unique u_ex argmax over the stored non-permanent
             episodes, similarity = its score, if that score >= TIX_FLOOR; otherwise the original recall runs. Rows read
             adapters OFF at layer TIX_LAYER from the brain's base state, centred on mu = the mean over every token row of
             every stored episode (the brain's own experience; no lived-stream file at deploy time).
    tix_bl   tix + blend
    hwq      rbench's bench winner, live (brain/experiments/results/rbench/rbench_score.md): S1_HWQ|off|res|l8|hf|none|sal +
             rule D (z0 2.0, kap 1.0). On every question turn ('?' ending) Hippocampus.recall reads, adapters OFF, the
             residual stream after block 8 (rbench's Reader / ResTap, imported) from the probe's base state: every stored
             episode, the trunk's own lived days 1-2 (the life transcript rbench's dump used for that trunk, read once per
             arm) and the bench cues; mu_H = the lived-stream mean, mE = the stored-episode mean, cue contrast = cue rows
             minus the leave-one-out cue-history mean, salience pooling, rule D with the episodes' created times (rbench's
             S1Space / pool_scores / rule_D, imported). Rule D abstains -> the original recall runs (logged).
    hwq_bl   hwq + blend
    hwq_abs  hwq, but a rule-D abstention fetches nothing (the brain answers with no recalled episode)
    hled     the deployed Brain(recall_choice='hwq_led') (hippocampus-led speech) over the base --brain-kw: the HWQ choice
             over all episodes; a lived winner's reply is spoken with the slept adapters off. With a base --brain-kw that
             holds the blend, hled keeps it (= hwq_led + blend).
    hled_bl  hled + blend
    mmlog    LOG-ONLY (brain/research/2026-12-19-dont-know-design-round.md section 4 Step 0a): the DEFAULT stack
             (recall_choice 'hwq_led', recall_led_gain 0.5, the B*-gated blend; parts the base --brain-kw does not set
             are set to DEFAULT_STACK's) with replies byte-identical to repro's, plus one engagement row per question
             turn ('?' ending, the chooser ran) in <out>.mmlog.jsonl: took, winner, score, z, t*, cov8, lex2, acc, hlift,
             k*, m (D2b onset read), fpers and fired (the round's fixed rule, MM_*). Every read is a side computation
             AFTER the turn's reply (no state, no RNG: checked per row, rng_ok / state_ok). mu2_H (lex2's layer-2 lived
             mean) is rebuilt from the trunk's own lived stream (its life_weekly transcript, --mmlog-lived; default
             brain/eval/transcripts/c6/<trunk dir>.json), checked against the trunk's saved layer-8 statistics.
    sup      the DEFAULT stack (parts the base --brain-kw does not set are DEFAULT_STACK's) + Brain(recall_sup_gain=
             SUP_GAIN): a lived-winner reply whose winner supersedes (the newest of >= 2 lived episodes in rule D's
             near-tie set; HwqChooser.last superseded) is spoken at slept gain SUP_GAIN instead of the led gain.
    sup_sham the same, but the SAME NUMBER of lived-winner question turns is lowered to SUP_GAIN, chosen among the
             NON-superseded ones: a first pass (the run's own 'sup' arm, else its 'repro' arm, which must come earlier in
             --arms) counts the superseded lived-winner turns n spoken at the led gain, and the sham lowers the n
             non-superseded lived-winner turns (led gain applied) with the smallest sha256(qid) (deterministic, seeded by
             qid only). Exact counts (not a hash-fraction rate): the probe hears every question from a restored
             snapshot and the choice reads adapters off, so the first pass's lived / superseded turns are the sham's.
             The seam is Brain._sup_lower, patched for this arm only (restored on exit). REPORT-ONLY since the
             2026-12-19 amendment (its picks fall mostly on non-update rows).
    sup_sham2 the judged sham (amendment 2026-12-19): per superseded lived-winner turn of the run's 'sup' arm (which must
             come earlier in --arms), lowers the non-superseded lived-winner turn of the SAME row kind and wall with the
             smallest sha256(qid) not yet used; a stratum short of turns -> void flag stratum_short.
    asm      the DEFAULT stack + the assembly-resolved tie, design 2 (brain/assembly_tie.py; brain/research/
             2026-12-19-corrected-facts-round.md section 5 and the 0b ruling): on a rule-D abstention whose near set G
             holds exactly two LIVED episodes that are mutual nearest neighbours under the store's trace-to-trace
             completion with pair robust z >= Z0 (2.0), the winner is the newest in G, spoken as a lived winner at the
             led gain (0.5), recorded superseded=True. Every other turn is the default stack's.
    asm3     the same, design 3: also needs the collapsed z (the best score against the scores outside G) >= Z0.
    asm_old  the control: design 2's firing rows, but the OLDER member of G, same speech path.
             The seam is HwqChooser.choose / recall, patched for the arm only (restored on exit). Every question turn's
             chooser record gains 'asm' (z, G, pair z, mutual_nn, zc, d2, d3, fired, winner); a run with 'asm' and
             'asm_old' VOIDs asm_old unless both fired on the identical turns; asm3's turns must be a subset of asm's.

--split test2 (added 2026-12-19 for mmlog): life_weekly's registered guards run first (life.registered_guard: a clean
brain/ tree; check_weekly_bank: the frozen update bank; life.use_split: the frozen life bank), then the inputs are built
exactly as life_weekly.run builds them for test2.

Every arm is a delta over the PRE-FLIP default: a default-stack part (brain/brain.py DEFAULT_STACK) that neither the arm
nor --brain-kw sets is passed as None (PRE_FLIP_ABSENT), so repro and every arm mean what they meant before the
2026-12-18 flip; probe a trunk lived with the default stack by giving the stack in --brain-kw. The result json records
host, code commit and brain_tree_dirty (out["provenance"], life.provenance's fields).

qs and ctx are built by life_weekly's own functions in run()'s order; each arm is LW.probe_arm(trunk, ..., 'intact', ...) on a
fresh disk copy of the trunk (the trunk is hashed before and after and never written); scored with LW.headline (A1 included).

    python -m brain.experiments.lw_probe --seed 42 --trunk brain_data/_lw_s42/trunk --arms repro,orc,orc_bl \
        --expect-r 9 --expect-e 14 --out brain/eval/transcripts/2026-12-18-lwprobe-s42
    python -m brain.experiments.lw_probe --seed 42 --trunk brain_data/_lw_s42/trunk --arms repro,tix,tix_bl \
        --expect-r 9 --expect-e 14 --out brain/eval/transcripts/2026-12-18-lwprobe-tix-s42
    python -m brain.experiments.lw_probe --seed 42 --trunk brain_data/_lw_s42/trunk --arms repro,hwq,hwq_bl,hwq_abs \
        --expect-r 9 --expect-e 14 --out brain/eval/transcripts/2026-12-18-lwprobe-hwq-s42
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import os
import socket
import sys
import time

from brain import clock
from brain.brain import DEFAULT_STACK, PRE_FLIP_ABSENT
from brain.eval import life
from brain.eval import life_weekly as LW
from brain.eval import life_weekly_bank as WB

ARMS = ("repro", "bl", "orc", "orc_bl", "tix", "tix_bl", "tixr", "tixr_bl", "hwq", "hwq_bl", "hwq_abs", "hled", "hled_bl", "hledg",
        "mmlog", "sup", "sup_sham", "sup_sham2", "asm", "asm3", "asm_old")
# sup / sup_sham (2026-12-19, the supersession signal; fixed before any sup data): the slept gain a superseding
# lived-winner reply is spoken at (the default stack's led gain is 0.5).
SUP_GAIN = 0.2
# hledg (2026-12-18, after the CONFIRM-3 skeptics found pretrained-persona refusals when lived-winner replies are spoken
# with the slept adapters fully OFF): hwq_led with recall_led_gain HLEDG_GAIN (adapters scaled, not silenced). Fixed
# before any hledg data.
HLEDG_GAIN = 0.5
# hled (added 2026-12-18, Method 1 of brain/research/2026-12-18-leak-research-round.md, before any hled data): the
# DEPLOYED switch Brain(recall_choice='hwq_led') (hippocampus-led speech), set over the base --brain-kw (whatever else it
# holds, e.g. the blend, is kept); hled_bl adds the blend. No recall patch: the Brain's own chooser runs.
# tixr (added 2026-12-17 night, after the tix read and BEFORE any tixr data): tix showed the old and new tellings of an
# update tie on u_ex (e.g. 0.761 vs 0.760) and its floor (calibrated on another mu) sent told rows below it. tixr drops
# the floor and resolves near-ties by recency: among candidates with u_ex >= best - TIXR_DELTA, the most recently
# created episode wins (a temporal-context / recency prior in hippocampal retrieval). TIXR_DELTA fixed now.
TIXR_DELTA = 0.02
BLEND = {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}
ORACLE_SHARE_MIN = 0.95
# Decision doc bands (R, E) per seed; E-in-band is the A2 reference.
BANDS = {42: {"R": (8, 9), "E": (12, 14)}, 102: {"R": (8, 9), "E": (11, 13)}}
# PASS-s42 / KILL thresholds for the loss trunk gate (arm bl).
GATE_E_MAX, GATE_R_MIN = 11, 8
# tix: eix_s0's l* (6) and a floor fixed 2026-12-17 BEFORE any tix data: the median u_ex best score of the never-told
# d_frame rows in eix_s0.json, seed 42, home lw (the life_weekly trunk kind these probes run on), layer 6, adapters off
# (u_ex does not depend on tau). tix_floor_from_eix() re-derives it; a test pins the two together.
TIX_LAYER = 6
EIX_JSON = "brain/experiments/results/eix_s0/eix_s0.json"
TIX_FLOOR = 0.791889101266861
TIX_FLOOR_SOURCE = (f"median u_ex best score of the 6 never-told d_frame rows, {EIX_JSON} seeds/42/lw/layers/6/off "
                    "(tau-independent); fixed 2026-12-17 before tix data (uon home median 0.7957, not used)")
NEVER_TOLD_KINDS = ("dup-untold", "never")
# hwq (added 2026-12-17 after rbench scored, BEFORE any hwq probe data): the cell and rule-D parameters rbench selected on
# its DEV trunks (rbench_score.json "selection"; a test pins the two together).
HWQ_CELL = {"cond": "off", "rho": "res", "l": 8, "cent": "hf", "wh": "none", "pool": "sal"}
HWQ_Z0, HWQ_KAP = 2.0, 1.0
RBENCH_SCORE_JSON = "brain/experiments/results/rbench/rbench_score.json"


# The default stack flip (2026-12-18, brain/brain.py DEFAULT_STACK): every arm here is defined over the PRE-FLIP default,
# so a stack part neither the arm nor the base --brain-kw sets is passed as None (recall_choice / recall_led_gain off;
# inner_recollection None = what the trunk's home stored, else off: the pre-flip meaning of 'absent'). repro therefore
# still reproduces the banked probe of a trunk lived before the flip; a trunk lived WITH the default stack is probed with
# the stack in --brain-kw (or its repro R/E will not match and the run is VOID).


def arm_brain_kw(arm: str, seed: int, base_kw: dict | None) -> dict:
    kw = {"sleep_seed": seed, **(base_kw or {})}
    if has_hled(arm):
        kw["recall_choice"] = "hwq_led"
        if arm == "hledg":
            kw["recall_led_gain"] = HLEDG_GAIN
    if arm.endswith("bl"):
        kw["inner_recollection"] = dict(BLEND)
    if arm == "mmlog" or has_sup(arm) or has_asm(arm):   # the default stack: a part the base --brain-kw does not set is DEFAULT_STACK's
        for k, v in DEFAULT_STACK.items():
            kw.setdefault(k, copy.deepcopy(v))
    if has_sup(arm):
        kw["recall_sup_gain"] = SUP_GAIN
    for k, v in PRE_FLIP_ABSENT.items():
        kw.setdefault(k, v)
    return kw


def has_hled(arm: str) -> bool:
    return arm.startswith("hled")


def has_sup(arm: str) -> bool:
    return arm in ("sup", "sup_sham", "sup_sham2")


def has_asm(arm: str) -> bool:
    return arm in ("asm", "asm3", "asm_old")


@contextlib.contextmanager
def asm_patch(design: str):
    """asm / asm3 / asm_old: HwqChooser.choose resolves a rule-D abstention by the assembly-resolved tie
    (brain/assembly_tie.py); HwqChooser.recall adds the per-cue record ('asm') to the chooser's record and, for a fired
    newest pick, superseded=True. Yields the AssemblyTie. Restored on exit, also on an exception."""
    from brain import assembly_tie as AT
    from brain import recall_choice as RC
    tie = AT.AssemblyTie(design)
    oc, orc = RC.HwqChooser.choose, RC.HwqChooser.recall

    def choose(self, hippo, base, cue_text, speaker="User", exclude=()):
        if getattr(self, "tie", None) is not None:
            raise RuntimeError("lw_probe asm arms patch the chooser; do not also pass Brain(recall_assembly_tie=True)")
        j, info = oc(self, hippo, base, cue_text, speaker, exclude)
        rec = tie.consider(self, hippo, base, cue_text, speaker, exclude, j, info)
        self._asm_last = rec
        if rec["fired"]:
            j, info = rec["winner"], {**info, "why": None, "score": rec["winner_score"]}
        return j, info

    def recall(self, hippo, cortex, base, cue_text, speaker="User", exclude=(), question=True):
        self._asm_last = None
        got = orc(self, hippo, cortex, base, cue_text, speaker, exclude, question)
        rec = self._asm_last
        if rec is not None and self.last is not None:
            self.last["asm"] = rec
            if rec["fired"] and rec["pick"] == "newest":
                self.last["superseded"] = True
        return got
    RC.HwqChooser.choose, RC.HwqChooser.recall = choose, recall
    try:
        yield tie
    finally:
        RC.HwqChooser.choose, RC.HwqChooser.recall = oc, orc


def asm_engagement(rows: list) -> dict:
    """Per asm arm: the question turns the chooser logged, the ones carrying the asm record, rule-D abstentions, the
    d2 / d3 columns and the fired turns (qid, winner, pick)."""
    T = [r for r in rows if r.get("recall_choice")]
    A = [r for r in T if r["recall_choice"].get("asm") is not None]
    f = [r for r in A if r["recall_choice"]["asm"]["fired"]]
    return {"logged_rows": len(T), "asm_rows": len(A),
            "abstained": sum(bool(r["recall_choice"]["asm"]["rule_d_abstained"]) for r in A),
            "d2": sorted(r["qid"] for r in A if r["recall_choice"]["asm"]["d2"]),
            "d3": sorted(r["qid"] for r in A if r["recall_choice"]["asm"]["d3"]),
            "fired": len(f), "fired_qids": sorted(r["qid"] for r in f),
            "fired_rows": [{"qid": r["qid"], "winner": r["recall_choice"]["asm"]["winner"],
                            "pick": r["recall_choice"]["asm"]["pick"], "took": r["recall_choice"].get("took"),
                            "led_gain": r["recall_choice"].get("led_gain")} for r in f]}


def asm_cross_void(arms: dict) -> dict:
    """Cross-arm checks of one run: asm_old must fire on asm's turns exactly; asm3's turns must be a subset of asm's.
    -> {arm: [flags]}."""
    out = {}
    a = (arms.get("asm") or {}).get("asm")
    if a is None:
        return out
    fa = set(a["fired_qids"])
    o = (arms.get("asm_old") or {}).get("asm")
    if o is not None and set(o["fired_qids"]) != fa:
        out.setdefault("asm_old", []).append(f"asm_old: fired {sorted(o['fired_qids'])} != asm's {sorted(fa)}")
    t = (arms.get("asm3") or {}).get("asm")
    if t is not None and not set(t["fired_qids"]) <= fa:
        out.setdefault("asm3", []).append(f"asm3: fired {sorted(set(t['fired_qids']) - fa)} outside asm's turns")
    return out


def _qhash(qid: str) -> str:
    return hashlib.sha256(str(qid).encode()).hexdigest()


def _led_on(rc: dict) -> bool:
    """A lived-winner question turn spoken at an expression gain (the led gain path ran: led_gain recorded)."""
    return bool(rc) and rc.get("took") == "lived" and rc.get("led_gain") is not None


def sup_engagement(rows: list) -> dict:
    """Per arm: the lived-winner turns spoken at a gain, the superseded ones, and the ones spoken at the lowered gain."""
    T = [r for r in rows if r.get("recall_choice")]
    on = [r for r in T if _led_on(r["recall_choice"])]
    sup = [r["qid"] for r in on if r["recall_choice"].get("superseded")]
    low = [r["qid"] for r in on if r["recall_choice"].get("sup_applied")]
    return {"logged_rows": len(T), "lived_on": len(on), "superseded_lived": len(sup), "superseded_qids": sup,
            "lowered": len(low), "lowered_qids": low,
            "superseded_any": sum(bool(r["recall_choice"].get("superseded")) for r in T),
            "gains": sorted({r["recall_choice"]["led_gain"] for r in on})}


def sup_sham_plan(first: dict, source: str) -> dict:
    """sup_sham's turns from the first pass (an earlier arm's rows): n = the superseded lived-winner turns spoken at a
    gain; the sham lowers the n non-superseded lived-winner turns with the smallest sha256(qid)."""
    on = [r for r in first["rows"] if _led_on(r.get("recall_choice"))]
    n = sum(bool(r["recall_choice"].get("superseded")) for r in on)
    pool = sorted((r for r in on if not r["recall_choice"].get("superseded")), key=lambda r: _qhash(r["qid"]))
    pick = pool[:n]
    return {"source": source, "target": n, "candidates": len(pool), "planned": len(pick),
            "qids": [r["qid"] for r in pick], "texts": [r["you"].strip() for r in pick],
            "rule": "the n non-superseded lived-winner turns (led gain applied) with the smallest sha256(qid)"}


def sup_sham2_plan(first: dict, source: str, qs: list = None) -> dict:
    """sup_sham2's turns (amendment 2026-12-19, written before any sup result was read; brain/research/
    2026-12-19-supersession-step0.md): for EACH superseded lived-winner turn of the first pass (row kind K, wall W, joined
    on qid via qs, else the row's own fields) lower the non-superseded lived-winner turn (led gain applied) of the SAME
    kind and wall with the smallest sha256(qid) not yet used. A stratum with fewer such turns than superseded ones is
    recorded in 'short' and the plan is VOID (stratum_short)."""
    meta = {q["qid"]: (q.get("kind"), q.get("wall")) for q in (qs or [])}

    def stratum(r):
        return meta.get(r["qid"], (r.get("kind"), r.get("wall")))
    on = [r for r in first["rows"] if _led_on(r.get("recall_choice"))]
    sups = sorted((r for r in on if r["recall_choice"].get("superseded")), key=lambda r: _qhash(r["qid"]))
    pools = {}
    for r in sorted((r for r in on if not r["recall_choice"].get("superseded")), key=lambda r: _qhash(r["qid"])):
        pools.setdefault(stratum(r), []).append(r)
    assign, pick, short, strata = [], [], [], {}
    for r in sups:
        k = stratum(r)
        st = strata.setdefault(f"{k[0]}|{k[1]}", {"superseded": 0, "candidates": len(pools.get(k, [])), "picked": []})
        st["superseded"] += 1
        if pools.get(k):
            m = pools[k].pop(0)
            pick.append(m)
            st["picked"].append(m["qid"])
            assign.append({"superseded": r["qid"], "sham": m["qid"], "kind": k[0], "wall": k[1]})
        else:
            short.append({"superseded": r["qid"], "kind": k[0], "wall": k[1]})
    return {"source": source, "target": len(sups), "planned": len(pick), "qids": [r["qid"] for r in pick],
            "texts": [r["you"].strip() for r in pick], "assign": assign, "strata": strata, "short": short,
            "stratum_short": bool(short),
            "superseded_on_update_rows": sum(1 for r in sups if stratum(r)[1] == "update"),
            "rule": "per superseded lived-winner turn: the unused non-superseded lived-winner turn of the same kind and "
                    "wall with the smallest sha256(qid); a stratum short of turns -> VOID (stratum_short)"}


@contextlib.contextmanager
def sup_sham_patch(texts):
    """sup_sham: Brain._sup_lower lowers the planned NON-superseded turns (by question text) instead of the superseded
    ones. Restored on exit, also on an exception."""
    from brain.brain import Brain
    want = {t.strip() for t in texts}
    orig = Brain._sup_lower

    def lower(self, rec):
        return (not rec.get("superseded")) and str(rec.get("q") or "").strip() in want
    Brain._sup_lower = lower
    try:
        yield
    finally:
        Brain._sup_lower = orig


def hled_engagement(rows: list) -> dict:
    """Brain(recall_choice='hwq_led') per arm: what each question turn took (permanent / lived / abstain) and with which
    synapses the reply was spoken, overall and per row kind."""
    T = [r for r in rows if r.get("recall_choice")]
    took, off, by_kind = {}, 0, {}
    for r in T:
        rc = r["recall_choice"]
        t = rc.get("took")
        took[t] = took.get(t, 0) + 1
        off += rc.get("adapters_on") is False
        k = by_kind.setdefault(r["kind"], {"rows": 0, "permanent": 0, "lived": 0, "abstain": 0, "adapters_off": 0})
        k["rows"] += 1
        if t in k:
            k[t] += 1
        k["adapters_off"] += rc.get("adapters_on") is False
    return {"logged_rows": len(T), "took": took, "adapters_off": off, "by_kind": by_kind}


def has_oracle(arm: str) -> bool:
    return arm.startswith("orc")


def has_tix(arm: str) -> bool:
    return arm.startswith("tix")


def has_hwq(arm: str) -> bool:
    return arm.startswith("hwq")


def build_inputs(seed: int, split: str = "dev", guarded: bool = False) -> dict:
    """qs / ctx exactly as life_weekly.run() builds them (same calls, same order). test2 only with guarded=True, which
    run_arms passes after life_weekly's registered guards (registered_guard_split) have run."""
    if split == "test2" and not guarded:
        raise ValueError("lw_probe runs test2 only through run_arms, after life_weekly's registered guards "
                         "(life.registered_guard: clean brain/ tree; check_weekly_bank: frozen update bank)")
    if split not in ("dev", "test2"):
        raise ValueError(f"lw_probe split must be dev or test2, not {split!r}")
    bank = life.use_split(split)
    ups = WB.updates(split)
    dr = LW.draws(seed, bank)
    cat = LW.catalog(bank, ups)
    sched = LW.build_days(seed, split, bank, ups, dr)
    ledger = LW.build_ledger(sched, cat)
    qs = LW.questions(seed, bank, ups, dr, "seed")
    ctx = LW.context(cat, ledger, ups, dr)
    return {"qs": qs, "ctx": ctx, "cat": cat, "ledger": ledger}


@contextlib.contextmanager
def oracle_recall(qs: list, cat: dict):
    """Hippocampus.recall returns the source episode (last match, similarity 1.0) for R/U questions and falls through to
    the original for every other row. Restored on exit, also on an exception. Yields the log of forced calls."""
    from brain.hippocampus import Hippocampus
    forced_q = {q["text"]: cat[q["item"]] for q in qs if q["kind"] in LW.R_KINDS}
    orig = Hippocampus.recall
    log = []

    def recall(self, cortex_, base, cue_text, speaker="User", question=True, exclude=()):
        it = forced_q.get(cue_text)
        if it is not None and self.enabled:
            src = [e for e in self.episodes if life.episode_is_source(it, e.text)]
            log.append({"q": cue_text, "found": bool(src)})
            if src:
                return src[-1], 1.0
        return orig(self, cortex_, base, cue_text, speaker, question, exclude)
    Hippocampus.recall = recall
    try:
        yield log
    finally:
        Hippocampus.recall = orig


# ================================================================ tix: the brain-native token-index episode choice
def tix_floor_from_eix(path: str = EIX_JSON, seed: int = 42, home: str = "lw", layer: int = 6, default: float = 0.5):
    """(floor, source): the median u_ex best score of the never-told d_frame rows of eix_s0.json at (seed, home, layer,
    adapters off); (default, why) if that is not recorded there."""
    import statistics
    full = path if os.path.isabs(path) else os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), path)
    try:
        with open(full) as fh:
            d = json.load(fh)
        hd = d["seeds"][str(seed)][home]
        t = hd["layers"][str(layer)]["off"]["tau"]
        u = t.get("0.8", next(iter(t.values())))["u_ex"]["rows"]
        v = [p["best"] for r, p in zip(hd["rows"], u) if r["kind"] == "d_frame" and p.get("best") is not None]
    except (OSError, KeyError, ValueError, StopIteration):
        v = []
    if not v:
        return default, f"{path}: no s{seed}/{home} l{layer} d_frame u_ex best recorded; default {default}"
    return float(statistics.median(v)), f"{path} seeds/{seed}/{home}/layers/{layer}/off u_ex d_frame median (n {len(v)})"


class TixIndex:
    """The u_ex chooser (eix_s0's functions, imported). Reads only the hippocampus's own stored episodes and the cue,
    through the cortex: no catalog, no bank, no text matching. Token rows are cached per text for one arm (the base
    state does not move inside a probe)."""

    def __init__(self, layer: int = TIX_LAYER, floor: float = TIX_FLOOR, recency_delta: float | None = None):
        self.layer, self.floor, self._rows = int(layer), float(floor), {}
        self.recency_delta = recency_delta

    def _read(self, plastic, base, pipe, texts):
        from brain.experiments import eix_s0 as EX
        new = [t for t in dict.fromkeys(texts) if t not in self._rows]
        if new:
            got = EX.kin_reads(plastic, base, pipe, new, [self.layer], on=False)
            for t in new:
                self._rows[t] = got[t]["rows"][self.layer].float()
        return {t: self._rows[t] for t in texts}

    def choose(self, hippo, cortex_, base, cue_text: str, speaker: str = "User", exclude=()) -> tuple:
        """-> (episode index or None, info). None = fall through to the original recall (info["why"])."""
        import torch
        from brain.experiments import eix_s0 as EX
        info = {"episode": None, "score": None, "second": None, "fell_through": True, "why": None, "n_cand": 0,
                "mu_rows": 0, "mu_episodes": 0}
        plastic = getattr(cortex_, "plastic", None)
        if plastic is None:
            info["why"] = "no plastic cortex"
            return None, info
        eps = hippo.episodes
        ex = set(exclude or ())
        cand = [i for i, e in enumerate(eps) if not e.permanent and i not in ex]
        info["n_cand"] = len(cand)
        if not cand:
            info["why"] = "no candidate episode"
            return None, info
        etx = [f"{e.text}\n\n" for e in eps]
        q = f"{speaker}: {cue_text}\n\n"
        R = self._read(plastic, base, cortex_.pipe, etx + [q])
        X = torch.cat([R[t] for t in etx])
        mu = X.mean(0)
        info["mu_rows"], info["mu_episodes"] = int(X.shape[0]), len(etx)
        Q = EX.unit_centred(R[q], mu)
        ones = torch.ones(Q.shape[0])
        sc = {i: EX.episode_scores(Q, ones, EX.unit_centred(R[etx[i]], mu)) for i in cand}
        EX.add_u_ex(sc)
        s = {i: d["u_ex"] for i, d in sc.items()}
        win, wins = EX.top1(s)
        ranked = sorted(s.values(), reverse=True)
        info["score"] = ranked[0]
        info["second"] = ranked[1] if len(ranked) > 1 else None
        info["top"] = wins
        if self.recency_delta is not None:   # tixr: recency among near-ties, no floor
            near = [i for i in cand if s[i] >= ranked[0] - self.recency_delta]
            win = max(near, key=lambda i: (eps[i].created, i))
            info.update(episode=win, fell_through=False, text=eps[win].text, near=len(near), score=s[win])
            return win, info
        if win is None:
            info["why"] = "no unique winner"
            return None, info
        if not ranked[0] >= self.floor:
            info["why"] = "below floor"
            return None, info
        info.update(episode=win, fell_through=False, text=eps[win].text)
        return win, info


@contextlib.contextmanager
def tix_recall(layer: int = TIX_LAYER, floor: float = TIX_FLOOR, recency_delta: float | None = None):
    """Hippocampus.recall for every question turn ('?' ending; the row kind is never consulted): the TixIndex choice,
    similarity = its u_ex score; the original recall on a fall-through and on every other turn. Restored on exit, also
    on an exception. Yields the log (one entry per question-turn call)."""
    from brain.hippocampus import Hippocampus
    orig = Hippocampus.recall
    idx = TixIndex(layer, floor, recency_delta)
    log = []

    def recall(self, cortex_, base, cue_text, speaker="User", question=True, exclude=()):
        if self.enabled and self.episodes and cue_text.strip().endswith("?"):
            j, info = idx.choose(self, cortex_, base, cue_text, speaker, exclude)
            log.append({"q": cue_text, **info})
            if j is not None:
                return self.episodes[j], float(info["score"])
        return orig(self, cortex_, base, cue_text, speaker, question, exclude)
    Hippocampus.recall = recall
    try:
        yield log
    finally:
        Hippocampus.recall = orig


HWQ_LOG_EXTRA = ("z", "near", "abstained", "took", "argmax")


def attach_tix(rows: list, log: list, cat: dict, key: str = "tix") -> None:
    """Scoring only (after the probe): each row gets `key` from the first log entry of its question text (in order), and
    for R/U rows whether the chosen episode is the item's source (for update rows also whether it is the OLD telling;
    the catalog is read HERE, never in the chooser)."""
    pending = list(log)
    for r in rows:
        k = next((n for n, x in enumerate(pending) if x["q"].strip() == r["you"].strip()), None)
        if k is None:
            r[key] = None
            continue
        x = pending.pop(k)
        t = {"episode": x["episode"], "score": x["score"], "second": x["second"], "fell_through": x["fell_through"],
             "why": x["why"], "mu_rows": x["mu_rows"], "mu_episodes": x["mu_episodes"], "n_cand": x["n_cand"]}
        t.update({f: x[f] for f in HWQ_LOG_EXTRA if f in x})
        if r["kind"] in LW.R_KINDS and r.get("item") in cat:
            it = cat[r["item"]]
            t["source"] = (not x["fell_through"]) and life.episode_is_source(it, x.get("text"))
            if r.get("wall") == "update":
                old = cat.get(getattr(it, "old_item", None) or f"{r['item']}:old")
                t["old"] = (not x["fell_through"]) and old is not None and life.episode_is_source(old, x.get("text"))
        r[key] = t


def tix_engagement(rows: list, key: str = "tix") -> dict:
    """Source share of the tix (or hwq: key) choice on R/U rows, and its fetch rate on never-told rows (dup-untold +
    never)."""
    share = lambda a, b: round(a / b, 3) if b else None   # noqa: E731
    R = [r for r in rows if r["kind"] in LW.R_KINDS]
    U = [r for r in R if r.get("wall") == "update"]
    T = lambda xs: [r[key] for r in xs if r.get(key)]   # noqa: E731
    src = lambda xs: sum(bool(t.get("source")) for t in T(xs))   # noqa: E731
    chose = lambda xs: sum(not t["fell_through"] for t in T(xs))   # noqa: E731
    out = {"logged_rows": len(T(rows)), "rows": len(rows),
           "R_rows": len(R), "R_chosen": chose(R), "R_source": src(R), "share": share(src(R), len(R)),
           "R_source_of_chosen": share(src(R), chose(R)),
           "U_rows": len(U), "U_source": src(U), "U_share": share(src(U), len(U)), "never_told": {}}
    nt = [r for r in rows if r["kind"] in NEVER_TOLD_KINDS]
    out["never_told"]["all"] = {"rows": len(nt), "fetched": chose(nt), "rate": share(chose(nt), len(nt))}
    for k in NEVER_TOLD_KINDS:
        sub = [r for r in rows if r["kind"] == k]
        out["never_told"][k] = {"rows": len(sub), "fetched": chose(sub), "rate": share(chose(sub), len(sub))}
    why = {}
    for t in T(rows):
        why[t["why"] or "chosen"] = why.get(t["why"] or "chosen", 0) + 1
    out["why"] = why
    mus = sorted({(t["mu_rows"], t["mu_episodes"]) for t in T(rows) if t["mu_rows"]})
    out["mu_rows"] = [m[0] for m in mus]
    out["mu_episodes"] = [m[1] for m in mus]
    return out


# ================================================================ hwq: rbench's S1 winner, computed live
def hwq_mode(arm: str) -> str | None:
    """'fallthrough' (hwq, hwq_bl: rule D abstains -> the original recall runs), 'none' (hwq_abs: abstains -> no recall),
    None for a non-hwq arm."""
    if arm == "hwq_abs":
        return "none"
    return "fallthrough" if arm in ("hwq", "hwq_bl") else None


def hwq_name_of(trunk: str) -> str | None:
    """brain_data/_lw_s42/trunk -> 's42'; brain_data/_lw_ss1_s102/trunk -> 'ss1_s102' (rbench's trunk names)."""
    d = os.path.basename(os.path.dirname(os.path.abspath(trunk)))
    return d[len("_lw_"):] if d.startswith("_lw_") else None


def hwq_lived_path(trunk: str) -> str:
    """The trunk's own lived stream, as rbench resolves it (trunk_spec: the life transcript JSON of that trunk)."""
    from brain.experiments import rbench as RB
    name = hwq_name_of(trunk)
    if name is None:
        raise ValueError(f"{trunk}: not a brain_data/_lw_<name>/trunk path; pass hwq_lived (--hwq-lived) explicitly")
    return RB.trunk_spec(name)["transcript"]


def hwq_keys(ep_texts: list, lived: list, questions: list, asst: str, encode) -> dict:
    """{key: token ids} exactly as rbench.dump_brain encodes them: 'ep:i' = '<text>\\n\\n'; 'q:n' = 'User: <q>\\n\\n';
    'lv:k' = 'User: <heard>\\n\\n' ids + '<asst> <said>\\n\\n' ids (tokenised separately). -> (ids, lived meta)."""
    ids = {f"ep:{i}": list(encode(f"{t}\n\n")) for i, t in enumerate(ep_texts)}
    for n, q in enumerate(questions):
        ids[f"q:{n}"] = list(encode(f"User: {q['text']}\n\n"))
    lv = []
    for k, (day, you, said) in enumerate(lived):
        ih = list(encode(f"User: {you}\n\n"))
        isd = list(encode(f"{asst} {said.strip()}\n\n"))
        ids[f"lv:{k}"] = ih + isd
        lv.append({"day": day, "you": you, "said": said, "n_h": len(ih), "n_s": len(isd),
                   "question": you.strip().endswith("?")})
    return ids, lv


def hwq_read(plastic, base, ids: dict, layer: int) -> dict:
    """{key: (T, C) residual rows after block `layer`}, adapters OFF, each text read from `base`, through rbench's own
    Reader / ResTap (brain/recall_choice.py, the read Brain(recall_choice) runs); rounded to fp16 as the rbench dump
    stores them (then float)."""
    from brain import recall_choice as RC
    st = RC.Reader(plastic).cast(base)
    return {k: RC.read_rows(plastic, base, x, layer, cast_base=st) for k, x in ids.items()}


def hwq_tb(eps: list, lived_meta: list, questions: list, rows: dict, layer: int):
    """A rbench.TB over supplied rows (live reads, or a dump's rows for the parity test): eps [{'text', 'created',
    'permanent'}], lived_meta as hwq_keys returns it, rows {key: (T, C)} for every ep:/q:/lv: key."""
    import torch
    from brain.experiments import rbench as RB
    keys = [f"ep:{i}" for i in range(len(eps))] + [f"q:{n}" for n in range(len(questions))] + \
           [f"lv:{k}" for k in range(len(lived_meta))]
    off, pos = {}, 0
    for k in keys:
        off[k] = (pos, pos + rows[k].shape[0])
        pos += rows[k].shape[0]
    d = {"meta": {"conds": ["off"], "gain": None, "rep_layers": [layer]},
         "episodes": [{"idx": i, "text": e["text"], "created": float(e["created"]), "permanent": bool(e["permanent"])}
                      for i, e in enumerate(eps)],
         "questions": [dict(q) for q in questions], "lived": [dict(x) for x in lived_meta], "offsets": off,
         "rep": {"off": {"res": {layer: torch.cat([rows[k].float() for k in keys])}}}}
    return RB.TB(d)


# Cue history (added 2026-12-17 night, before any hwq GPU data): rbench's S1 history is transductive (it includes every
# day-3 bench cue). The deployable brain has only its PAST questions, so the live arms use "past" = the lived question
# turns only. CPU check on the saved dumps (_scratch_hwq/past_only.py): judge-trunk metrics identical to "trans".
HWQ_HISTORY = "past"


def hwq_space(tb, layer: int, history: str = None):
    """rbench's S1 cell: S1Space(tb, 'off', 'res', layer, 'hf', 'none') (mu_H over the lived stream, mE over every
    stored episode's rows, leave-one-out cue-history contrast). history 'past' (default HWQ_HISTORY) = the lived
    question turns only; 'trans' = rbench's (lived + every bench cue)."""
    from brain.experiments import rbench as RB
    history = HWQ_HISTORY if history is None else history
    if history == "past":
        tb.cue_history = lambda: [(x["you"].strip(), f"lv:{k}", x["n_h"]) for k, x in enumerate(tb.d["lived"])
                                  if x["question"]]
    elif history != "trans":
        raise ValueError(f"unknown hwq history {history!r}")
    return RB.S1Space(tb, HWQ_CELL["cond"], HWQ_CELL["rho"], layer, HWQ_CELL["cent"], HWQ_CELL["wh"])


def hwq_decide(sp, tb, Xq, text: str, z0: float = None, kap: float = None, cand=None) -> tuple:
    """The S1 choice for one cue: salience-pooled scores over the candidates' episode rows, rule D (rbench.rule_D decides;
    z and the near-set size are re-derived for the log only). -> (episode index or None, info)."""
    import torch
    from brain.experiments import rbench as RB
    z0 = HWQ_Z0 if z0 is None else z0
    kap = HWQ_KAP if kap is None else kap
    cand = list(tb.cand if cand is None else cand)
    info = {"n_cand": len(cand), "z": None, "near": None, "score": None, "second": None}
    if not cand:
        return None, {**info, "why": "no candidate episode"}
    Qraw, Qhat = sp.cue_vec(Xq, text)
    s, _, _, _ = RB.pool_scores(Qraw, Qhat, [sp.Ehat[i] for i in cand], HWQ_CELL["pool"])
    created = [tb.eps[i]["created"] for i in cand]
    pos = RB.rule_D(s, created, z0, kap)
    med = RB.qmedian(s)
    mad = RB.qmedian((s - med).abs())
    b = int(torch.argmax(s))
    ranked = sorted((float(x) for x in s), reverse=True)
    info.update(z=(ranked[0] - med) / (1.4826 * mad + 1e-6), near=sum(float(x) >= ranked[0] - kap * mad for x in s),
                score=ranked[0], second=ranked[1] if len(ranked) > 1 else None, argmax=cand[b])
    if pos is None:
        return None, {**info, "why": "abstain"}
    return cand[pos], {**info, "why": None, "score": float(s[pos])}


class HwqIndex:
    """rbench's S1_HWQ|off|res|l8|hf|none|sal + rule D (z0 2.0, kap 1.0), live. Reads, once per arm (per episode set):
    every stored episode, the trunk's lived days 1-2 (rbench's lived stream for that trunk) and the bench cues (the cue
    history, as rbench), all adapters off at `layer` from the probe's base state; then each question turn's cue. No
    catalog, no labels, no text matching (the leave-one-out cue-history mean drops the cue's own text, as rbench)."""

    def __init__(self, lived: list, questions: list, asst: str = "Assistant:", layer: int = None, z0: float = None,
                 kap: float = None):
        self.lived, self.questions, self.asst = list(lived), [dict(q) for q in questions], asst
        self.layer = HWQ_CELL["l"] if layer is None else int(layer)
        self.z0 = HWQ_Z0 if z0 is None else float(z0)
        self.kap = HWQ_KAP if kap is None else float(kap)
        self._key, self._tb, self._sp, self._cue = None, None, None, {}
        self.provenance_missing = ()

    def _space(self, hippo, plastic, base, pipe):
        eps = [{"text": e.text, "created": float(e.created), "permanent": bool(e.permanent)} for e in hippo.episodes]
        key = tuple((e["text"], e["created"], e["permanent"]) for e in eps)
        if key != self._key:
            ids, lv = hwq_keys([e["text"] for e in eps], self.lived, self.questions, self.asst, pipe.encode)
            rows = hwq_read(plastic, base, ids, self.layer)
            self._tb = hwq_tb(eps, lv, self.questions, rows, self.layer)
            self._sp = hwq_space(self._tb, self.layer)
            self._key, self._cue = key, {}
            heard = {e["text"].removeprefix("User: ").strip() for e in eps if not e["permanent"]}
            self.provenance_missing = tuple(sorted(heard - {y.strip() for _, y, _ in self.lived}))
        return self._tb, self._sp

    def choose(self, hippo, cortex_, base, cue_text: str, speaker: str = "User", exclude=()) -> tuple:
        """-> (episode index or None, info); info['why'] is None (chosen), 'abstain' (rule D), or a reason no choice ran."""
        info = {"episode": None, "fell_through": True, "why": None, "n_cand": 0, "z": None, "near": None,
                "score": None, "second": None, "mu_rows": 0, "mu_episodes": 0}
        plastic = getattr(cortex_, "plastic", None)
        if plastic is None:
            return None, {**info, "why": "no plastic cortex"}
        tb, sp = self._space(hippo, plastic, base, cortex_.pipe)
        ex = set(exclude or ())
        cand = [i for i in tb.cand if i not in ex]
        t = f"{speaker}: {cue_text}\n\n"
        if t not in self._cue:
            self._cue[t] = hwq_read(plastic, base, {t: list(cortex_.pipe.encode(t))}, self.layer)[t]
        j, d = hwq_decide(sp, tb, self._cue[t], cue_text, self.z0, self.kap, cand)
        info.update(d, mu_rows=tb.n_heard, mu_episodes=tb.E, prov_missing=self.provenance_missing)
        if j is not None:
            info.update(episode=j, fell_through=False, text=hippo.episodes[j].text)
        return j, info


@contextlib.contextmanager
def hwq_recall(lived: list, questions: list, mode: str = "fallthrough", asst: str = "Assistant:", layer: int = None,
               z0: float = None, kap: float = None):
    """Hippocampus.recall on every question turn ('?' ending; the row kind is never consulted): the HwqIndex choice,
    similarity = its pooled score. Rule D abstains -> mode 'fallthrough': the original recall (the shipped behaviour);
    mode 'none': (None, best pooled score), no episode fetched. No plastic cortex / no candidate -> the original recall
    in both modes. Every other turn: the original. Restored on exit, also on an exception. Yields the log."""
    from brain.hippocampus import Hippocampus
    if mode not in ("fallthrough", "none"):
        raise ValueError(f"hwq mode {mode!r}")
    orig = Hippocampus.recall
    idx = HwqIndex(lived, questions, asst, layer, z0, kap)
    log = []

    def recall(self, cortex_, base, cue_text, speaker="User", question=True, exclude=()):
        if self.enabled and self.episodes and cue_text.strip().endswith("?"):
            j, info = idx.choose(self, cortex_, base, cue_text, speaker, exclude)
            took = "chosen" if j is not None else ("none" if info["why"] == "abstain" and mode == "none" else "original")
            log.append({"q": cue_text, **info, "abstained": info["why"] == "abstain", "took": took})
            if j is not None:
                return self.episodes[j], float(info["score"])
            if took == "none":
                return None, float(info["score"])
        return orig(self, cortex_, base, cue_text, speaker, question, exclude)
    Hippocampus.recall = recall
    try:
        yield log
    finally:
        Hippocampus.recall = orig


def hwq_provenance(log: list) -> list:
    """Stored (non-permanent) episode heard lines absent from the lived stream (rbench's provenance check; [] = the
    lived stream is the trunk's own)."""
    return sorted({t for x in log for t in x.get("prov_missing", ())})


def hwq_engagement(rows: list) -> dict:
    """tix_engagement on the 'hwq' row field, plus rule D's abstentions and what each turn took."""
    out = tix_engagement(rows, key="hwq")
    T = [r["hwq"] for r in rows if r.get("hwq")]
    R = [r["hwq"] for r in rows if r.get("hwq") and r["kind"] in LW.R_KINDS]
    out["abstained"] = sum(bool(t.get("abstained")) for t in T)
    out["R_abstained"] = sum(bool(t.get("abstained")) for t in R)
    out["R_old"] = sum(bool(t.get("old")) for t in R)
    took = {}
    for t in T:
        took[t.get("took")] = took.get(t.get("took"), 0) + 1
    out["took"] = took
    return out


# ================================================================ mmlog: the don't-know round's log-only record (Step 0a)
# brain/research/2026-12-19-dont-know-design-round.md sections 3-4 (the D1a reads as its design text fixes them, steps
# 1-6; D2b's onset read m). Every bar here was fixed in that doc before any mmlog data; none is refit.
MM_LEX_LAYER = 2          # lex2: the layer-2 tap (item identity); the chooser's layer (RC.LAYER, 8) is the context read
MM_K = 16                 # hlift: the first 16 tokens of the hwq_led draft
MM_SCORE_FLOOR = 0.40     # the hwq pooled score floor (the domain, not the separator)
MM_ACC_BAR = 0.70         # acc = max(cov8, lex2) < 0.70
MM_HLIFT_BAR = 1.5        # hlift < 1.5 nats
MM_ROW_FIELDS = ("life", "qid", "q", "took", "winner", "argmax", "score", "z", "tstar", "tstar_tok", "tstar_pi",
                 "n_heard", "cov8", "lex2", "acc", "hlift", "kstar", "hlift_tok", "js_max", "draft_from",
                 "draft_tokens", "m", "fpers", "fired", "rng_ok", "state_ok", "replica_ok", "cue_tap_ok")


def mm_fire(took, score, acc, hlift) -> bool:
    """The round's fixed rule: took 'lived' AND score >= 0.40 AND acc < 0.70 AND hlift < 1.5 (a missing read: no fire)."""
    return (took == "lived" and score is not None and score >= MM_SCORE_FLOOR and acc is not None
            and acc < MM_ACC_BAR and hlift is not None and hlift < MM_HLIFT_BAR)


def mm_spans(decode, ids: list) -> tuple:
    """(decoded text, [(start, end)] char span of each token), from prefix decodes. A token that ends inside a
    multi-byte character (a prefix that does not decode) gets an empty span; the next token carries the character."""
    spans, prev = [], 0
    for k in range(len(ids)):
        try:
            n = len(decode(list(ids[:k + 1])))
        except (UnicodeDecodeError, ValueError):
            n = prev
        spans.append((prev, max(n, prev)))
        prev = max(n, prev)
    try:
        full = decode(list(ids))
    except (UnicodeDecodeError, ValueError):
        full = ""
    return full, spans


def mm_positions(decode, ids: list, lo: int, hi: int) -> list:
    """Token positions whose char span overlaps [lo, hi) and is not whitespace only (positional: the speaker tag before
    lo and the trailing newlines after hi are excluded by position, never by a word list)."""
    full, spans = mm_spans(decode, ids)
    return [k for k, (a, b) in enumerate(spans) if b > a and a < hi and b > lo and full[a:b].strip()]


def mm_read_layers(plastic, base, ids: list, layers) -> dict:
    """{layer: (T, C) residual rows}, ONE adapters-off forward of ids from base (recall_choice's Reader / ResTap, the
    chooser's read), fp16-rounded as read_rows (then float)."""
    from brain import recall_choice as RC
    R = RC.Reader(plastic)
    with RC.ResTap(plastic, list(layers)) as rt:
        R.fwd(list(ids), R.cast(base), False)
    return {int(l): rt.rows[int(l)].half().float() for l in layers}


def mm_js(lp, lq) -> float:
    """Jensen-Shannon divergence (nats) of two distributions given as log-probabilities over the full vocabulary."""
    import torch
    lp, lq = lp.double(), lq.double()
    p, q = lp.exp(), lq.exp()
    lm = torch.log(0.5 * (p + q))
    kl = lambda a, la: float(torch.where(a > 0, a * (la - lm), torch.zeros_like(a)).sum())   # noqa: E731
    return 0.5 * kl(p, lp) + 0.5 * kl(q, lq)


def mm_hlift(raw, prompt_ids: list, y: list, st_w, st_0, K: int = None) -> dict:
    """D1a step 5 (live definition): the birth cortex (raw = the pretrained cortex, slept adapters OFF) reads the prompt
    then the draft tokens y from st_w (the winner reinstated) and from st_0 (nothing reinstated). Position k (1-based,
    k <= K) is the next-token distribution before draft token k. k* = argmax_k JS(P_w,k || P_0,k), a = argmax P_w,k*,
    hlift = log P_w,k*(a) - log P_0,k*(a). States are deep-copied (Cortex.read; the step loop owns its copies)."""
    import torch
    import torch.nn.functional as F
    K = MM_K if K is None else int(K)
    y = list(y)[:K]
    if not y:
        return {"hlift": None, "kstar": None, "hlift_tok": None, "js_max": None, "draft_tokens": 0}
    lw, sw = raw.forward(list(prompt_ids), copy.deepcopy(st_w))
    l0, s0 = raw.forward(list(prompt_ids), copy.deepcopy(st_0))
    best = None
    for k in range(len(y)):
        Lw, L0 = F.log_softmax(lw.float().reshape(-1), -1), F.log_softmax(l0.float().reshape(-1), -1)
        js = mm_js(Lw, L0)
        if best is None or js > best[0]:
            a = int(torch.argmax(Lw))
            best = (js, k + 1, a, float(Lw[a]) - float(L0[a]))
        if k + 1 < len(y):
            lw, sw = raw.forward([y[k]], sw)
            l0, s0 = raw.forward([y[k]], s0)
    return {"hlift": best[3], "kstar": best[1], "hlift_tok": best[2], "js_max": best[0], "draft_tokens": len(y)}


def mm_rng_same(a, b) -> bool:
    import numpy as np
    import torch
    if a[0] != b[0] or not torch.equal(a[2], b[2]):
        return False
    na, nb = a[1], b[1]
    if na[0] != nb[0] or not np.array_equal(na[1], nb[1]) or tuple(na[2:]) != tuple(nb[2:]):
        return False
    if (a[3] is None) != (b[3] is None):
        return False
    return a[3] is None or all(torch.equal(x, y) for x, y in zip(a[3], b[3]))


def mm_lived_path(trunk: str) -> str:
    """brain_data/<name>/trunk -> brain/eval/transcripts/c6/<name>.json (the life_weekly transcript of that trunk)."""
    from brain.experiments import rbench as RB
    name = os.path.basename(os.path.dirname(os.path.abspath(trunk)))
    return os.path.join(RB.REPO, "brain/eval/transcripts/c6", f"{name}.json")


class MmLog:
    """The side reads of one mmlog arm (one per probe arm; caches live for that arm only: the probe's base never moves).
    compute() runs after a question turn's reply, from what the chooser held at its choice (captured by mm_log)."""

    def __init__(self, lived: list, life_name: str = None, lex_layer: int = None, K: int = None):
        self.lived = list(lived)            # [(day, heard, said)] of the trunk's lived days 1-2
        self.life = life_name
        self.lex_layer = MM_LEX_LAYER if lex_layer is None else int(lex_layer)
        self.K = MM_K if K is None else int(K)
        self._ep2 = {}                       # episode text -> layer-2 rows
        self.mu2 = None
        self.parity = None
        self._encode = None

    def _mu2(self, rc, plastic, base, stats):
        """mu2_H from the trunk's own lived stream, read as observe() reads a lived turn (lived_ids, one forward, layers
        lex and the chooser's); the stream's layer-8 sum is checked against the chooser's saved statistics."""
        import torch
        from brain import recall_choice as RC
        if self.mu2 is not None:
            return self.mu2
        s2 = s8 = None
        n = 0
        for _, heard, said in self.lived:
            ids, _ = RC.lived_ids(rc.encode, heard.strip(), said, rc.asst)
            r = mm_read_layers(plastic, base, ids, (self.lex_layer, rc.layer))
            a, b = r[self.lex_layer].double().sum(0), r[rc.layer].double().sum(0)
            s2, s8 = (a, b) if s2 is None else (s2 + a, s8 + b)
            n += int(r[rc.layer].shape[0])
        if not n:
            raise ValueError("mmlog: the lived stream is empty (no mu2_H)")
        mu8 = (s8 / n).float()
        diff = float((mu8 - stats.mu(mu8.shape[0])).abs().max()) if stats.mu_n else None
        self.parity = {"stream_turns": len(self.lived), "stream_rows": n, "stats_turns": stats.turns,
                       "stats_rows": stats.mu_n, "mu8_max_abs_diff": diff,
                       "ok": n == stats.mu_n and len(self.lived) == stats.turns}
        self.mu2 = (s2 / n).float()
        return self.mu2

    def _ep2_rows(self, plastic, base, text: str):
        r = self._ep2.get(text)
        if r is None:
            r = mm_read_layers(plastic, base, list(self._encode(text)), (self.lex_layer,))[self.lex_layer]
            self._ep2[text] = r
        return r

    def compute(self, b, cap: dict, text: str, reply: str, info: dict, st0) -> dict:
        import torch
        import torch.nn.functional as F
        from brain import recall_choice as RC
        rc = cap["rc"]
        self._encode = rc.encode
        plastic, base, stats = rc.plastic_of(), cap["base"], cap["stats"]
        last = info.get("recall_choice") or {}
        eps, perm, cand = cap["eps"], cap["perm"], cap["cand"]
        texts = [f"{e.text}\n\n" for e in eps]
        ep_rows = [r.float() if r is not None else
                   mm_read_layers(plastic, base, list(rc.encode(t)), (rc.layer,))[rc.layer]
                   for r, t in zip(cap["ep_rows"], texts)]
        cue = f"{cap['speaker']}: {cap['q']}\n\n"
        cue_ids = list(rc.encode(cue))
        tap = mm_read_layers(plastic, base, cue_ids, (self.lex_layer, rc.layer))
        Xq = cap["Xq"].float() if cap["Xq"] is not None else tap[rc.layer]
        cue_tap_ok = bool(torch.equal(tap[rc.layer], Xq))
        # (1)-(2) decide()'s own arithmetic on the statistics it used, then t* over heard-text positions only
        mu = stats.mu(Xq.shape[1])
        PE = [X - mu for X in ep_rows]
        mE = torch.cat(PE).mean(0)
        Ehat = [F.normalize(PE[i] - mE, dim=1) for i in cand]
        mQ = stats.mQ(cap["q"], mu)
        Qraw = (Xq - mu) - mQ if mQ is not None else (Xq - mu)
        s, B, pi, _ = RC.pool_scores(Qraw, F.normalize(Qraw, dim=1), Ehat, RC.POOL)
        lo = len(cap["speaker"]) + 2
        dec = b.raw_cortex.pipe.decode   # the pipe whose encode the chooser reads with (Brain: raw_cortex.pipe.encode)
        heard = mm_positions(dec, cue_ids, lo, lo + len(cap["q"])) or list(range(len(cue_ids)))
        tstar = max(heard, key=lambda t: float(pi[t]))
        w = last.get("chosen") if last.get("chosen") is not None else last.get("argmax")
        # the replica must give the chooser's own argmax and the recorded score (the winner's, or the best on abstain)
        replica_ok = bool(len(cand)) and w in cand and cand[int(torch.argmax(s))] == last.get("argmax") and \
            last.get("score") is not None and abs(float(s[cand.index(w)]) - float(last["score"])) < 1e-5
        cov8 = float(B[cand.index(w), tstar]) if w is not None and w in cand else None
        # (3) lex2: the layer-2 tap of the same cue read, centred on mu2_H, against every stored LIVED episode's rows
        mu2 = self._mu2(rc, plastic, base, stats)
        v = F.normalize(tap[self.lex_layer][tstar] - mu2, dim=0)
        lived_i = [i for i in range(len(eps)) if not perm[i]]
        lex2 = max((float((F.normalize(self._ep2_rows(plastic, base, texts[i]) - mu2, dim=1) @ v).max())
                    for i in lived_i), default=None)
        acc = cov8 if lex2 is None else (lex2 if cov8 is None else max(cov8, lex2))
        # (6) fpers (logged only): cos(mean over heard rows of (X8 - mu_H), decide()'s mE)
        fpers = float(F.cosine_similarity((Xq[heard] - mu).mean(0), mE, 0))
        # D2b m: the 'Assistant:' onset rows of 'User: <q>\n\n<asst>' (layer 8, adapters off, base), centred on mu_H,
        # against the stored lived episodes' mean row (centred)
        joint = f"{cap['speaker']}: {cap['q']}\n\n{rc.asst}"
        j_ids = list(rc.encode(joint))
        jr = mm_read_layers(plastic, base, j_ids, (rc.layer,))[rc.layer]
        on_pos = mm_positions(dec, j_ids, len(joint) - len(rc.asst), len(joint)) or [len(j_ids) - 1]
        m = None
        if lived_i:
            mL = torch.cat([ep_rows[i] for i in lived_i]).mean(0) - mu
            m = float(F.cosine_similarity(jr[on_pos].mean(0) - mu, mL, 0))
        # (5) hlift: only when the lived winner led the reply; the hwq_led draft = the blend's pass-1 draft, else the reply
        ir = info.get("inner_recollection") or {}
        draft, draft_from = (ir["draft"], "draft") if ir.get("fired") and ir.get("draft") is not None else (reply, "reply")
        hl = {"hlift": None, "kstar": None, "hlift_tok": None, "js_max": None, "draft_tokens": 0}
        took = last.get("took")
        if took == "lived" and last.get("chosen") is not None and draft.strip():
            ep = eps[last["chosen"]]
            st_w = b.hippocampus.reinstate(b.cortex, st0, ep)
            prompt = list(b.raw_cortex.pipe.encode(f"User: {text.strip()}\n\n{b._asst}"))
            y = list(b.raw_cortex.pipe.encode(" " + draft.strip()))
            hl = mm_hlift(b.raw_cortex, prompt, y, st_w, st0, self.K)
        try:
            ttok = dec([cue_ids[tstar]])
        except (UnicodeDecodeError, ValueError):
            ttok = None
        row = {"life": self.life, "qid": None, "q": cap["q"], "took": took, "winner": last.get("chosen"),
               "argmax": last.get("argmax"), "score": last.get("score"), "z": last.get("z"), "tstar": int(tstar),
               "tstar_tok": ttok, "tstar_pi": float(pi[tstar]), "n_heard": len(heard), "cov8": cov8, "lex2": lex2,
               "acc": acc, **hl, "draft_from": draft_from if took == "lived" else None, "m": m, "fpers": fpers,
               "replica_ok": replica_ok, "cue_tap_ok": cue_tap_ok}
        row["fired"] = mm_fire(took, row["score"], acc, row["hlift"])
        return row


@contextlib.contextmanager
def mm_log(lived: list, life_name: str = None, lex_layer: int = None, K: int = None):
    """Log-only hooks for one mmlog arm: HwqChooser.choose records what the choice used (its statistics, episode and
    cue rows: copies and references, no read, no draw); Brain.hear, after the reply, runs MmLog.compute on that record
    and checks that the side reads left the RNG states and the conversation state unchanged. Restored on exit, also on
    an exception. Yields the log: one entry per hear() call, {"q", "row" (None: no chooser record this turn)}."""
    from brain import recall_choice as RC
    from brain.brain import Brain, _rng_get
    mm = MmLog(lived, life_name, lex_layer, K)
    orig_choose, orig_hear = RC.HwqChooser.choose, Brain.hear
    cap, log = {}, []

    def choose(self, hippo, base, cue_text, speaker="User", exclude=()):
        j, inf = orig_choose(self, hippo, base, cue_text, speaker, exclude)
        eps = list(hippo.episodes)
        ex = set(exclude or ())
        cap.clear()
        cap.update(rc=self, q=cue_text, speaker=speaker, j=j, base=base, eps=eps, perm=[bool(e.permanent) for e in eps],
                   cand=[i for i, e in enumerate(eps) if (self.mode == "hwq_led" or not e.permanent) and i not in ex],
                   ep_rows=[self._rows.get(f"{e.text}\n\n") for e in eps],
                   Xq=self._rows.get(f"{speaker}: {cue_text}\n\n"), stats=self.stats.copy())
        return j, inf

    def hear(self, text):
        import torch
        st0 = [x.clone() for x in self.state]
        cap.clear()
        reply, info = orig_hear(self, text)
        entry = {"q": text.strip(), "row": None}
        if cap and info.get("recall_choice") and cap["q"] == info["recall_choice"].get("q"):
            r0, s_before = _rng_get(), [x.clone() for x in self.state]
            row = mm.compute(self, dict(cap), text, reply, info, st0)
            row["rng_ok"] = mm_rng_same(r0, _rng_get())
            row["state_ok"] = len(s_before) == len(self.state) and all(torch.equal(a, b)
                                                                       for a, b in zip(s_before, self.state))
            entry["row"] = row
        cap.clear()
        log.append(entry)
        return reply, info
    RC.HwqChooser.choose, Brain.hear = choose, hear
    try:
        yield log, mm
    finally:
        RC.HwqChooser.choose, Brain.hear = orig_choose, orig_hear


def mm_stack_ok(kw: dict) -> bool:
    """The arm ran the default stack (the blend's 'bar' may be given: a size-less test cortex needs it)."""
    ir = kw.get("inner_recollection")
    want = DEFAULT_STACK["inner_recollection"]
    return (kw.get("recall_choice") == DEFAULT_STACK["recall_choice"]
            and kw.get("recall_led_gain") == DEFAULT_STACK["recall_led_gain"]
            and isinstance(ir, dict) and all(ir.get(k) == v for k, v in want.items()))


def mm_attach(log: list, qs: list) -> tuple:
    """(rows with qid, problems): the hear() log zipped with the probe's questions in order (probe_arm hears each once)."""
    probs = []
    if len(log) != len(qs):
        probs.append(f"mmlog: {len(log)} hear() calls for {len(qs)} questions")
    rows = []
    for q, e in zip(qs, log):
        if e["q"] != q["text"].strip():
            probs.append(f"mmlog: hear order mismatch at {q['qid']}")
        if e["row"] is not None:
            rows.append({**e["row"], "qid": q["qid"]})
        elif q["text"].strip().endswith("?"):
            probs.append(f"mmlog: no chooser record on question {q['qid']}")
    return rows, probs


def mm_summary(rows: list, mm: MmLog, kw: dict) -> dict:
    took = {}
    for r in rows:
        took[r["took"]] = took.get(r["took"], 0) + 1
    return {"rows": len(rows), "fired": sum(r["fired"] for r in rows), "took": took,
            "hlift_rows": sum(r["hlift"] is not None for r in rows), "rng_ok": all(r["rng_ok"] for r in rows),
            "state_ok": all(r["state_ok"] for r in rows), "replica_bad": sum(not r["replica_ok"] for r in rows),
            "cue_tap_bad": sum(not r["cue_tap_ok"] for r in rows), "mu2_parity": mm.parity,
            "stack_ok": mm_stack_ok(kw), "lex_layer": mm.lex_layer, "K": mm.K,
            "rule": {"score_floor": MM_SCORE_FLOOR, "acc_bar": MM_ACC_BAR, "hlift_bar": MM_HLIFT_BAR, "took": "lived"}}


def mm_void(rec: dict, repro_rows) -> list:
    flags = list(rec.get("mmlog_problems") or [])
    s = rec.get("mmlog") or {}
    if not s.get("rows"):
        flags.append("mmlog: no engagement row")
    if not s.get("stack_ok"):
        flags.append("mmlog: the arm did not run the default stack")
    if not s.get("rng_ok", False):
        flags.append("mmlog: a side read changed an RNG state")
    if not s.get("state_ok", False):
        flags.append("mmlog: a side read changed the conversation state")
    if s.get("replica_bad"):
        flags.append(f"mmlog: decide() replica differs from the chooser on {s['replica_bad']} rows")
    par = s.get("mu2_parity")
    if par is not None and not par.get("ok"):
        flags.append(f"mmlog: lived stream != the trunk's statistics {par}")
    if repro_rows is not None:
        ch = _flag_changed(rec["rows"], repro_rows)
        if ch or len(rec["rows"]) != len(repro_rows):
            flags.append(f"mmlog: replies differ from repro on {len(ch)} rows")
    return flags


def registered_guard_split(split: str, prov: dict):
    """test2: life_weekly's registered guards before anything is read (dev: no-op): a clean brain/ tree
    (life.registered_guard) and the frozen update bank (check_weekly_bank); the life bank's freeze is checked by
    life.use_split inside build_inputs."""
    if split == "test2":
        life.registered_guard(split, prov)
        LW.check_weekly_bank(split)


def tree_hash(path: str) -> str:
    h = hashlib.sha256()
    for root, dirs, files in os.walk(path):
        dirs.sort()
        for f in sorted(files):
            p = os.path.join(root, f)
            h.update(os.path.relpath(p, path).encode())
            with open(p, "rb") as fh:
                h.update(hashlib.sha256(fh.read()).digest())
    return h.hexdigest()


def engagement(rows: list) -> dict:
    """Share of R/U rows whose recalled episode is the item's source (NEW telling for update rows)."""
    R = [r for r in rows if r["kind"] in LW.R_KINDS]
    U = [r for r in R if r.get("wall") == "update"]
    n_ok = sum(bool(r.get("right_episode")) for r in R)
    u_ok = sum(bool(r.get("right_episode")) for r in U)
    return {"R_rows": len(R), "source": n_ok, "share": round(n_ok / len(R), 3) if R else None,
            "U_rows": len(U), "U_source": u_ok, "U_share": round(u_ok / len(U), 3) if U else None}


def verdict_s42loss(R: int, E: int) -> str:
    """Plan C s42 gate on the loss trunk's bl arm: PASS-s42 if E <= 11 and R >= 8; KILL if R < 8 or E >= 12."""
    if R < GATE_R_MIN or E > GATE_E_MAX:
        return "KILL"
    return "PASS-s42"


def verdict_a2(seed: int, R: int, E: int) -> str | None:
    """Plan A per seed: PASS if R > R band max with E in band, or E below the E band min with R >= R band min.
    Otherwise STOP. None for a seed without a band."""
    b = BANDS.get(seed)
    if b is None:
        return None
    rlo, rhi = b["R"]
    elo, ehi = b["E"]
    if (R > rhi and elo <= E <= ehi) or (E < elo and R >= rlo):
        return "PASS"
    return "STOP"


def void_flags(arm: str, rec: dict, expect_r, expect_e) -> list:
    flags = []
    if arm == "repro":
        s = rec["headline"]
        if expect_r is None or expect_e is None:
            flags.append("repro: --expect-r/--expect-e not given")
        elif s["LW_R"] != expect_r or s["LW_E"] != expect_e:
            flags.append(f"repro R/E {s['LW_R']}/{s['LW_E']} != expected {expect_r}/{expect_e}")
    if has_oracle(arm):
        sh = rec["engagement"]["share"]
        if sh is None or sh < ORACLE_SHARE_MIN:
            flags.append(f"oracle source share {sh} < {ORACLE_SHARE_MIN}")
    if has_tix(arm):
        te = rec.get("tix") or {}
        if not te.get("logged_rows"):
            flags.append("tix: the chooser never ran on a question turn")
        elif set(te.get("why", {})) == {"no plastic cortex"}:
            flags.append("tix: no plastic cortex on any question turn (no index read)")
    if has_hwq(arm):
        he = rec.get("hwq") or {}
        if not he.get("logged_rows"):
            flags.append("hwq: the chooser never ran on a question turn")
        elif set(he.get("why", {})) == {"no plastic cortex"}:
            flags.append("hwq: no plastic cortex on any question turn (no index read)")
        if rec.get("hwq_provenance_missing"):
            flags.append(f"hwq: stored episodes not in the lived stream {rec['hwq_provenance_missing']}")
    if has_hled(arm):
        he = rec.get("hled") or {}
        if rec.get("brain_kw", {}).get("recall_choice") != "hwq_led":
            flags.append("hled: the arm did not run Brain(recall_choice='hwq_led')")
        if not he.get("logged_rows"):
            flags.append("hled: the chooser never ran on a question turn")
    if has_sup(arm):
        se, bk = rec.get("sup") or {}, rec.get("brain_kw", {})
        if bk.get("recall_choice") != "hwq_led" or bk.get("recall_sup_gain") != SUP_GAIN or bk.get("recall_led_gain") is None:
            flags.append("sup: the arm did not run hwq_led + recall_led_gain + recall_sup_gain SUP_GAIN")
        if not se.get("logged_rows"):
            flags.append("sup: the chooser never ran on a question turn")
        if arm == "sup" and se.get("lowered") != se.get("superseded_lived"):
            flags.append(f"sup: lowered {se.get('lowered')} != superseded lived turns {se.get('superseded_lived')}")
        if arm == "sup_sham2":
            pl = rec.get("sup_sham_plan") or {}
            if pl.get("stratum_short"):
                flags.append(f"sup_sham2: stratum_short {pl.get('short')}")
        if arm in ("sup_sham", "sup_sham2"):
            pl = rec.get("sup_sham_plan") or {}
            if se.get("lowered") != pl.get("planned") or sorted(se.get("lowered_qids", [])) != sorted(pl.get("qids", [])):
                flags.append(f"sup_sham: lowered {se.get('lowered_qids')} != planned {pl.get('qids')}")
    if has_asm(arm):
        ae, bk = rec.get("asm") or {}, rec.get("brain_kw", {})
        if bk.get("recall_choice") != "hwq_led" or bk.get("recall_led_gain") is None or bk.get("recall_sup_gain") is not None:
            flags.append("asm: the arm did not run hwq_led + recall_led_gain (and no recall_sup_gain)")
        if not ae.get("logged_rows"):
            flags.append("asm: the chooser never ran on a question turn")
        elif ae.get("asm_rows") != ae.get("logged_rows"):
            flags.append(f"asm: {ae.get('asm_rows')} of {ae.get('logged_rows')} question turns carry the asm record")
        bad = [x["qid"] for x in ae.get("fired_rows", []) if x["took"] != "lived" or x["led_gain"] is None]
        if bad:
            flags.append(f"asm: fired turns not spoken as a lived winner at the led gain {bad}")
    return flags


def run_provenance(cortex) -> dict:
    """Where and from which code a result json was made (life.provenance's fields: code_commit, brain_tree_dirty, the
    torch / device stack, + host). Record-only: reads no RNG."""
    dev = "cuda" if str(getattr(cortex, "strategy", "") or "").startswith("cuda") else "cpu"
    p = {"host": socket.gethostname(), **life.provenance(cortex, dev)}
    p.setdefault("code_commit", None)
    if "brain_tree_dirty" not in p:   # always recorded (None = no git)
        p["brain_tree_dirty"] = life._git_dirty()
    return p


def run_arms(trunk: str, cortex, seed: int, arms, brain_kw: dict | None, split: str = "dev", work: str | None = None,
             expect_r=None, expect_e=None, gate: str | None = None, log=print, tix_layer: int = TIX_LAYER,
             tix_floor: float = TIX_FLOOR, hwq_lived: str | None = None, hwq_layer: int | None = None,
             mmlog_lived: str | None = None) -> dict:
    trunk = os.path.abspath(trunk)
    prov = run_provenance(cortex)
    registered_guard_split(split, prov)   # test2: life_weekly's registered guards, before anything is read
    inp = build_inputs(seed, split, guarded=True)
    qs, ctx, cat = inp["qs"], inp["ctx"], inp["cat"]
    work = work or os.path.join(os.path.dirname(trunk), "probes_lwprobe")
    os.makedirs(work, exist_ok=True)
    sha0 = tree_hash(trunk)
    out = {"test": "lw-probe", "seed": seed, "split": split, "trunk": trunk, "brain_kw": brain_kw or {},
           "expect": {"R": expect_r, "E": expect_e}, "gate": gate, "trunk_sha_before": sha0,
           "provenance": prov, "arms": {}}
    if split == "test2":
        out["registered"] = {"brain_tree_dirty": prov.get("brain_tree_dirty"), "weekly_bank": "frozen (checked)",
                             "life_bank": "frozen (life.use_split checked)"}
    mm_lived = None
    if "mmlog" in arms:
        from brain.experiments import rbench as RB
        lp = mmlog_lived or mm_lived_path(trunk)
        if not os.path.exists(lp):
            raise ValueError(f"mmlog: the trunk's life transcript {lp} is missing; pass --mmlog-lived")
        mm_lived, _ = RB.lived_of(lp, seed)
        out["mmlog"] = {"lived": os.path.abspath(lp), "lived_turns": len(mm_lived), "lex_layer": MM_LEX_LAYER,
                        "K": MM_K, "rule": "took 'lived' and score >= 0.40 and acc < 0.70 and hlift < 1.5",
                        "record": "brain/research/2026-12-19-dont-know-design-round.md section 4 Step 0a"}
    if any(has_tix(a) for a in arms):
        out["tix"] = {"layer": tix_layer, "floor": tix_floor, "floor_source": TIX_FLOOR_SOURCE if tix_floor == TIX_FLOOR
                      else "set by the caller (not the fixed TIX_FLOOR)", "score": "eix_s0 u_ex (add_u_ex, cos 0.999)",
                      "mu": "mean over every token row of every stored episode (permanent included), adapters off",
                      "applies_to": "every question turn ('?' ending)",
                      "floor_caveat": "the floor was calibrated in eix_s0 with mu = the lived stream (heard + said "
                                      "turns); tix centres on mu = stored-episode rows, so the score scale may shift; "
                                      "read the never-told fetch rate and the R/U source share before trusting the floor"}
    hwq = None
    if any(has_hwq(a) for a in arms):
        from brain.experiments import rbench as RB
        lp = hwq_lived or hwq_lived_path(trunk)
        lived, lkw = RB.lived_of(lp, seed)
        hq = RB.bench_questions(seed, split)
        hwq = {"cell": RB.s1_group(HWQ_CELL["cond"], HWQ_CELL["rho"], HWQ_CELL["l"] if hwq_layer is None else hwq_layer,
                                   HWQ_CELL["cent"], HWQ_CELL["wh"], HWQ_CELL["pool"]),
               "layer": HWQ_CELL["l"] if hwq_layer is None else int(hwq_layer), "z0": HWQ_Z0, "kap": HWQ_KAP,
               "lived": os.path.abspath(lp), "lived_turns": len(lived), "lived_brain_kw": lkw, "bench_cues": len(hq),
               "applies_to": "every question turn ('?' ending)",
               "abstain": {"hwq": "original recall", "hwq_bl": "original recall", "hwq_abs": "no recall"},
               "mE": "mean over every stored episode's rows (permanent included), as rbench's S1Space",
               "cue_history": f"{HWQ_HISTORY}: 'past' = the lived question turns' heard rows only (deployable); 'trans' = + every bench cue (rbench parity)",
               "rows": "fp16-rounded as the rbench dump stores them"}
        out["hwq"] = hwq
    for arm in arms:
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r} (arms: {', '.join(ARMS)})")
        kw = arm_brain_kw(arm, seed, brain_kw)
        sim = life.SimClock()
        clock.set(sim.now)
        t0 = time.time()
        try:
            log(f"[lwprobe s{seed}] arm {arm}")
            tlog = hlog = None
            if has_oracle(arm):
                with oracle_recall(qs, cat) as forced:
                    p = LW.probe_arm(trunk, cortex, "intact", qs, ctx, sim, seed, kw, work)
            elif has_tix(arm):
                forced = []
                rd = TIXR_DELTA if arm.startswith("tixr") else None
                with tix_recall(tix_layer, tix_floor, rd) as tlog:
                    p = LW.probe_arm(trunk, cortex, "intact", qs, ctx, sim, seed, kw, work)
            elif has_hwq(arm):
                forced = []
                asst = "Assistant: <think></think" if kw.get("fake_think") else "Assistant:"
                with hwq_recall(lived, hq, hwq_mode(arm), asst, hwq["layer"]) as hlog:
                    p = LW.probe_arm(trunk, cortex, "intact", qs, ctx, sim, seed, kw, work)
            elif arm in ("sup_sham", "sup_sham2"):
                forced = []
                if arm == "sup_sham2":
                    src = "sup" if "sup" in out["arms"] else None
                    if src is None:
                        raise ValueError("sup_sham2 needs an earlier 'sup' arm in --arms (its superseded turns)")
                    plan = sup_sham2_plan(out["arms"][src], src, qs)
                else:
                    src = next((a for a in ("sup", "repro") if a in out["arms"]), None)
                    if src is None:
                        raise ValueError("sup_sham needs an earlier 'sup' or 'repro' arm in --arms (its first pass)")
                    plan = sup_sham_plan(out["arms"][src], src)
                with sup_sham_patch(plan["texts"]):
                    p = LW.probe_arm(trunk, cortex, "intact", qs, ctx, sim, seed, kw, work)
            elif has_asm(arm):
                forced = []
                with asm_patch(arm) as tie:
                    p = LW.probe_arm(trunk, cortex, "intact", qs, ctx, sim, seed, kw, work)
            elif arm == "mmlog":
                forced = []
                life_name = os.path.basename(os.path.dirname(trunk))
                with mm_log(mm_lived, life_name) as (mlog, mm):
                    p = LW.probe_arm(trunk, cortex, "intact", qs, ctx, sim, seed, kw, work)
            else:
                forced = []
                p = LW.probe_arm(trunk, cortex, "intact", qs, ctx, sim, seed, kw, work)
        finally:
            clock.set(None)
        h = LW.headline({"intact": p})
        rec = {"brain_kw": kw, "headline": h, "summary": p["summary"], "rows": p["rows"], "seconds": round(time.time() - t0, 1),
               "engagement": engagement(p["rows"]), "forced_calls": len(forced), "forced_found": sum(f["found"] for f in forced),
               "dropped_probe_episodes": p["dropped_probe_episodes"]}
        if tlog is not None:
            attach_tix(p["rows"], tlog, cat)
            rec["tix"] = tix_engagement(p["rows"])
            rec["tix_calls"] = len(tlog)
        if hlog is not None:
            attach_tix(p["rows"], hlog, cat, key="hwq")
            rec["hwq"] = hwq_engagement(p["rows"])
            rec["hwq_calls"] = len(hlog)
            rec["hwq_provenance_missing"] = hwq_provenance(hlog)
        if has_hled(arm):
            rec["hled"] = hled_engagement(p["rows"])
            rec["recall_choice"] = p.get("recall_choice")
        if has_sup(arm):
            rec["sup"] = sup_engagement(p["rows"])
            rec["recall_choice"] = p.get("recall_choice")
            if arm in ("sup_sham", "sup_sham2"):
                rec["sup_sham_plan"] = plan
        if has_asm(arm):
            rec["asm"] = asm_engagement(p["rows"])
            rec["asm"]["pair_tables_built"] = tie.built
            rec["recall_choice"] = p.get("recall_choice")
        if p.get("assembly_tie") is not None:   # Brain(recall_assembly_tie) given in --brain-kw (else no key)
            rec["assembly_tie"] = p["assembly_tie"]
            rec["recall_choice"] = p.get("recall_choice")
        if arm == "mmlog":
            rec["recall_choice"] = p.get("recall_choice")
            rec["mmlog_rows"], rec["mmlog_problems"] = mm_attach(mlog, qs)
            rec["mmlog"] = mm_summary(rec["mmlog_rows"], mm, kw)
        rec["void"] = void_flags(arm, rec, expect_r, expect_e)
        out["arms"][arm] = rec
    for a_, fl in asm_cross_void(out["arms"]).items():
        out["arms"][a_]["void"] += fl
    if "mmlog" in out["arms"]:   # log-only: the replies must be repro's, byte for byte
        rp = out["arms"].get("repro")
        out["arms"]["mmlog"]["void"] += mm_void(out["arms"]["mmlog"], rp["rows"] if rp else None)
    out["trunk_sha_after"] = tree_hash(trunk)
    out["trunk_unchanged"] = out["trunk_sha_after"] == sha0
    out["provenance"]["brain_tree_dirty_after"] = life._git_dirty()   # an edit during the run shows here
    if not os.listdir(work):
        os.rmdir(work)
    out["verdicts"] = verdicts(out)
    return out


def verdicts(out: dict) -> dict:
    v = {}
    arms = out["arms"]
    repro_void = bool(arms.get("repro", {}).get("void"))
    for arm, rec in arms.items():
        if arm == "repro":
            continue
        h = rec["headline"]
        R, E = h["LW_R"], h["LW_E"]
        if rec["void"] or (repro_void and "repro" in arms) or not out.get("trunk_unchanged", True):
            v[arm] = "VOID"
        elif arm == "mmlog":
            v[arm] = "log-only"
        elif out.get("gate") == "s42loss":
            v[arm] = verdict_s42loss(R, E) if arm == "bl" else "report-only"
        else:
            v[arm] = verdict_a2(out["seed"], R, E) or "no-band"
    return v


def _flag_changed(rows, base_rows):
    base = {r["qid"]: r["brain"] for r in base_rows}
    return [r["qid"] for r in rows if base.get(r["qid"]) is not None and base[r["qid"]] != r["brain"]]


def render_md(out: dict) -> str:
    L = [f"# lw_probe seed {out['seed']} (report-only)", "",
         f"trunk `{out['trunk']}`; unchanged: {out.get('trunk_unchanged')}; brain_kw {json.dumps(out['brain_kw'])}; "
         f"expected repro R/E {out['expect']['R']}/{out['expect']['E']}; gate {out.get('gate')}", "",
         "| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm, rec in out["arms"].items():
        h, s, e = rec["headline"], rec["summary"], rec["engagement"]
        L.append(f"| {arm} | {h['LW_R']}/{h['LW_R_n']} | {h['LW_E']}/{h['LW_E_max']} | {s['H']}/{s['H_n']} | "
                 f"{s['update']}/{s['update_n']} | {s['E_stale']} | {s['E_open']} | {s['open_floor']['short']} "
                 f"(ok {s['open_floor']['ok']}) | {e['share']} | {e['U_share']} | {'; '.join(rec['void']) or '-'} | "
                 f"{out['verdicts'].get(arm, 'baseline')} |")
    if out.get("tix"):
        t = out["tix"]
        L += ["", f"tix: layer {t['layer']}, floor {t['floor']:.4f} ({t['floor_source']}); score {t['score']}; mu {t['mu']}",
              f"tix floor caveat: {t.get('floor_caveat', '-')}"]
        for arm, rec in out["arms"].items():
            te = rec.get("tix")
            if te:
                nt = te["never_told"]["all"]
                L.append(f"- {arm}: R/U chosen {te['R_chosen']}/{te['R_rows']}, source {te['R_source']} (share {te['share']}, "
                         f"of chosen {te['R_source_of_chosen']}), U source {te['U_source']}/{te['U_rows']}; never-told fetch "
                         f"{nt['fetched']}/{nt['rows']} ({nt['rate']}); outcomes {te['why']}; mu rows {te['mu_rows']}")
    if out.get("hwq"):
        w = out["hwq"]
        L += ["", f"hwq: {w['cell']} rule D z0 {w['z0']} kap {w['kap']}; lived stream `{w['lived']}` ({w['lived_turns']} "
                  f"turns); cue history {w['cue_history'].split(':')[0]} ({w['bench_cues']} bench cues read); mE {w['mE']}; abstain {w['abstain']}"]
        for arm, rec in out["arms"].items():
            he = rec.get("hwq")
            if he:
                nt = he["never_told"]["all"]
                L.append(f"- {arm}: R/U chosen {he['R_chosen']}/{he['R_rows']}, source {he['R_source']} (share {he['share']}, "
                         f"of chosen {he['R_source_of_chosen']}), U source {he['U_source']}/{he['U_rows']}, R old telling "
                         f"{he['R_old']}; never-told fetch {nt['fetched']}/{nt['rows']} ({nt['rate']}); abstained "
                         f"{he['abstained']} (R/U {he['R_abstained']}); took {he['took']}")
    for arm, rec in out["arms"].items():
        he = rec.get("hled")
        if he:
            L += ["", f"- {arm} (hippocampus-led speech): took {he['took']}; replies spoken adapters OFF "
                      f"{he['adapters_off']}/{he['logged_rows']} question turns"]
    for arm, rec in out["arms"].items():
        se = rec.get("sup")
        if se:
            pl = rec.get("sup_sham_plan")
            L += ["", f"- {arm} (supersession gain {SUP_GAIN}): lived-winner turns at a gain {se['lived_on']}, superseded "
                      f"{se['superseded_lived']}, lowered {se['lowered']} {se['lowered_qids']}; gains {se['gains']}"
                  + ("" if not pl else f"; sham plan from {pl['source']}: target {pl['target']}, candidates "
                     f"{pl.get('candidates', 'per stratum')}, planned {pl.get('planned')}")]
    for arm, rec in out["arms"].items():
        ae = rec.get("asm")
        if ae:
            L += ["", f"- {arm} (assembly-resolved tie): question turns {ae['logged_rows']}, rule-D abstentions "
                      f"{ae['abstained']}, d2 {ae['d2']}, d3 {ae['d3']}, fired {ae['fired']} {ae['fired_qids']}"]
    for arm, rec in out["arms"].items():
        s_ = rec.get("mmlog")
        if s_:
            L += ["", f"- {arm} (log-only engagement record, {out.get('mmlog', {}).get('rule')}): {s_['rows']} rows, "
                      f"fired {s_['fired']}, took {s_['took']}, hlift read on {s_['hlift_rows']}; rng_ok {s_['rng_ok']}, "
                      f"state_ok {s_['state_ok']}, replica_bad {s_['replica_bad']}, mu2 parity {s_['mu2_parity']}"]
    base = out["arms"].get("repro")
    for arm, rec in out["arms"].items():
        mmq = {x["qid"]: x for x in rec.get("mmlog_rows") or []}
        L += ["", f"## {arm}", ""]
        changed = _flag_changed(rec["rows"], base["rows"]) if base and arm != "repro" else []
        if arm != "repro":
            L.append(f"Replies changed vs repro: {len(changed)}")
            L.append("")
        for r in rec["rows"]:
            tag = "OK" if r.get("ok") else "--"
            ch = " CHANGED" if r["qid"] in changed else ""
            tx = r.get("tix")
            ts = "" if not tx else (f" [tix fall-through: {tx['why']}, best {tx['score'] if tx['score'] is None else round(tx['score'], 3)}]"
                                    if tx["fell_through"] else f" [tix ep {tx['episode']} {tx['score']:.3f}"
                                    f"{'' if 'source' not in tx else (' source' if tx['source'] else ' NOT source')}]")
            hx = r.get("hwq")
            if hx:
                zs = "-" if hx.get("z") is None else f"{hx['z']:.2f}"
                src = "" if "source" not in hx else (" source" if hx["source"] else (" OLD" if hx.get("old") else " NOT source"))
                ts += (f" [hwq abstain z {zs} near {hx.get('near')} -> {hx.get('took')}]" if hx.get("abstained") else
                       f" [hwq {hx['why']} -> {hx.get('took')}]" if hx["fell_through"] else
                       f" [hwq ep {hx['episode']} z {zs} near {hx.get('near')}{src}]")
            rc = r.get("recall_choice") if has_hled(arm) else None
            if rc:
                ts += f" [hled {rc.get('took')} ep {rc.get('chosen')} adapters {'on' if rc.get('adapters_on') else 'OFF'}]"
            rc = r.get("recall_choice") if has_sup(arm) else None
            if rc:
                ts += (f" [sup {rc.get('took')} ep {rc.get('chosen')} near-lived {rc.get('n_near_lived')}"
                       f"{' SUPERSEDED' if rc.get('superseded') else ''} g {rc.get('led_gain')}]")
            ax = (r.get("recall_choice") or {}).get("asm") if has_asm(arm) else None
            if ax:
                f2 = lambda v: "-" if v is None else f"{v:.2f}"   # noqa: E731
                ts += (f" [asm z {f2(ax['z'])} G {ax['G']} pair z {f2(ax['pair_z'])} mnn {ax['mutual_nn']} zc "
                       f"{f2(ax['zc'])}{' d2' if ax['d2'] else ''}{' d3' if ax['d3'] else ''}"
                       f"{' FIRED ' + str(ax['pick']) + ' ep ' + str(ax['winner']) if ax['fired'] else ''}]")
            x = mmq.get(r["qid"])
            if x:
                f3 = lambda v: "-" if v is None else f"{v:.2f}"   # noqa: E731
                ts += (f" [mm {x['took']} s {f3(x['score'])} cov8 {f3(x['cov8'])} lex2 {f3(x['lex2'])} hlift "
                       f"{f3(x['hlift'])} m {f3(x['m'])}{' FIRED' if x['fired'] else ''}]")
            L.append(f"- [{tag}{ch}] {r['kind']} {r.get('item')}: {r['you']} => {r['brain']}{ts}")
    return "\n".join(L) + "\n"


def write_outputs(out: dict, prefix: str):
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    with open(prefix + ".json", "w") as fh:
        json.dump(out, fh, indent=1)
    with open(prefix + ".md", "w") as fh:
        fh.write(render_md(out))
    mm = (out["arms"].get("mmlog") or {}).get("mmlog_rows")
    if mm is not None:   # the engagement record: one row per question turn (kind is joined by the evaluator, by qid)
        with open(prefix + ".mmlog.jsonl", "w") as fh:
            for r in mm:
                fh.write(json.dumps({k: r.get(k) for k in MM_ROW_FIELDS}) + "\n")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--trunk", required=True)
    ap.add_argument("--arms", default="repro")
    ap.add_argument("--brain-kw", default=None, help="JSON merged into every arm (e.g. sleep_seed, replay_priority)")
    ap.add_argument("--expect-r", type=int, default=None)
    ap.add_argument("--expect-e", type=int, default=None)
    ap.add_argument("--gate", default=None, choices=("s42loss",))
    ap.add_argument("--split", default="dev", choices=("dev", "test2"),
                    help="test2 runs life_weekly's registered guards first (clean brain/ tree, frozen banks)")
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cuda-precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--hwq-lived", default=None,
                    help="hwq arms: the trunk's life transcript JSON (default: rbench.trunk_spec of the _lw_<name> dir)")
    ap.add_argument("--mmlog-lived", default=None,
                    help="mmlog arm: the trunk's life transcript JSON (default brain/eval/transcripts/c6/<trunk dir>.json)")
    ap.add_argument("--out", required=True)
    return ap


def main(argv=None, cortex=None):
    a = build_parser().parse_args(argv)
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    bad = [x for x in arms if x not in ARMS]
    if bad:
        build_parser().error(f"unknown arm(s) {bad}; arms: {', '.join(ARMS)}")
    kw = json.loads(a.brain_kw) if a.brain_kw else {}
    if not isinstance(kw, dict):
        build_parser().error("--brain-kw must be a JSON object")
    if cortex is None:
        from brain.cortex import Cortex, resolve_model
        cortex = Cortex(model_path=resolve_model(a.model), device=a.device, cuda_precision=a.cuda_precision)
    out = run_arms(a.trunk, cortex, a.seed, arms, kw, a.split, None, a.expect_r, a.expect_e, a.gate,
                   hwq_lived=a.hwq_lived, mmlog_lived=a.mmlog_lived)
    write_outputs(out, a.out)
    print(f"wrote {a.out}.json/.md")
    for arm, rec in out["arms"].items():
        h = rec["headline"]
        tx = rec.get("tix")
        tx = "" if not tx else f" tix share {tx['share']} never-told fetch {tx['never_told']['all']['rate']}"
        hx = rec.get("hwq")
        tx += "" if not hx else (f" hwq share {hx['share']} U {hx['U_source']}/{hx['U_rows']} never-told fetch "
                                 f"{hx['never_told']['all']['rate']} abstained {hx['abstained']}")
        print(f"{arm}: R {h['LW_R']}/{h['LW_R_n']} E {h['LW_E']}/{h['LW_E_max']} share {rec['engagement']['share']}{tx} "
              f"void {rec['void']} verdict {out['verdicts'].get(arm, 'baseline')}")
    return out


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
