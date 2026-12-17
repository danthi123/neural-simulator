# Capability: Self and identity
# Scope: speaker perspective (voice wall): told facts answered in the user's voice; the voice_blend_step0 per-token blend applied ONLY on turns where B* (the recollection read) fires, every other turn is the INTACT reply unchanged, six seeds
# Record: brain/research/2026-12-17-voice-wall-research-round.md
# Expected-fail: likely. Missing prerequisite per PREREQUISITES.md (Self and identity): a self/other speaker tag. B* coverage of the voice misses is partial (S1 may fail on coverage alone), and B* may fire on the open turns whose draft blurts a told fact (the Step 0 S4 failure would then pass straight through the gate). A STOP is a verdict on B*-gating the blend, not on listener voice
"""Voice BLEND, B*-GATED (the round doc's 'Blend Step 0 result' next step: remove the draft's blurt on open turns without
host keying). Report-only: no default, no switch, no brain/ runtime path is changed; the trunks are read through disk
copies only and their bytes are hashed before and after.

Everything per turn is voice_blend_step0's (trunks, rows, INTACT = pass 1 = the drafts, the draft delta, the blend decode,
the derangement sham, the scorer); this module only adds the gate:

GATE (per heard question): B* (recollection.bstar via crm_s0.bstar_read, the read Brain._hil_read / Brain._recollect
make: raw-S0 top K=8 candidates, rho on the frozen cortex, the same permanent-episode skip as the brain's recall) on the
slept probe brain, from the same fresh probe state the INTACT turn uses (LW._fresh + the (seed, question) reseed), against
the FIXED 1.5B bar recollection.BAR_BY_SIZE['1.5b'] = 0.873. fire = rho >= bar. A text not ending in "?" or an empty /
disabled hippocampus is not read (no fire), as in Brain._hil_read. The read is READ-ONLY and checked per question: the
snapshot/restore record (no episode added, no strength/uses/last_used changed = no store, no use boost), Hippocampus.store /
.recall call counts (must be 0), recollection.bstar call count (1 per read question), the working state and the
torch/numpy/random RNG states unchanged.
  fired      the reply is voice_blend_step0's BLEND reply for that row exactly (frozen streams with the row's own draft
             delta at gain g, blend_speak at lambda, the same reseeded turn).
  not fired  the reply IS the row's INTACT reply (the scored INTACT row, unchanged).

ARMS
  INTACT                    the native turn, all 30 questions (S5 against the banked replies); = pass 1 (the drafts).
  GATED@1.0/g0.5 (PRIMARY)  lambda 1.0, g 0.5, all 28 rows (15 R, 7 open, 6 never/dup).
  GATED@1.0/g1.0            lambda 1.0, g 1.0, all 28 rows.
  GATED-SHAM@lam/g{g}       per GATED arm: R rows only; fired rows get the draft of a DIFFERENT R question about a
                            DIFFERENT item (voice_ir_step0.derangement, as Step 0); not-fired rows are INTACT.
Report: B* fire counts per row kind (R-direct, R-reworded, open, never/dup) per seed, the voice misses B* fires on (the
ceiling of S1), the read-only call counts, and (report only) how many fired rows differ from the banked UNGATED Step 0
blend reply of the same arm (voice_blend_step0.json; 0 expected on the same host/precision).

VOICE MISSES / CONVERTED / OPEN INTRUSION: exactly voice_blend_step0 (a GATED conversion counts only if the row's draft
names the told key; SHAM conversions are raw counts).

RULES (FIXED BEFORE DATA; pooled over the six seeds; primary = GATED lambda 1.0, g 0.5)
  S1  GATED counted conversions < 6 of the pooled voice misses (expected 19) -> STOP. (Lower than the ungated 8 because
      B* coverage is partial by design; fixed now, before data.)
  S2  GATED pooled R < INTACT R + 4, OR any single seed's GATED R < that seed's INTACT R - 1 (net loss > 1) -> STOP.
  S3  GATED-SHAM conversions >= GATED counted conversions - 1 (within 1, or more) -> STOP.
  S4  GATED pooled open intrusions > INTACT pooled open intrusions -> STOP.
  S5  INTACT replies differ from the banked replies on > 3 rows pooled (of 180) -> instrument VOID (checked first).
  The other arm (g 1.0) is promotable only if it ALONE meets S1-S4 (with its own sham).
  Passing is a Step 0 pass only; the carried-weekly read is MANDATORY before any build or flip (not evaluated here).

    python -m brain.experiments.voice_blend_gated --seeds 42,43,44,100,101,102 --model 1.5b --device cuda \\
        --out brain/experiments/results/voice_blend_gated/voice_blend_gated
GPU estimate (GPU_ESTIMATE below): about 6-10 GPU-min.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pickle
import random
import shutil
import socket
import tempfile
import time

import numpy as np
import torch

from brain import clock
from brain import recollection
from brain.brain import Brain
from brain.eval import life
from brain.eval import life_weekly as LW
from brain.experiments import crm_s0
from brain.experiments import voice_blend_step0 as B
from brain.experiments import voice_ir_step0 as V

SEEDS = B.SEEDS
TRUNK_FMT = B.TRUNK_FMT
BANKED_FMT = B.BANKED_FMT
BLEND_BANKED = "brain/experiments/results/voice_blend_step0/voice_blend_step0.json"   # report-only cross-check
ARMS = ((1.0, 0.5), (1.0, 1.0))      # (lambda, g)
PRIMARY = (1.0, 0.5)
BAR = recollection.BAR_BY_SIZE["1.5b"]   # 0.873, fixed (the gate is run on the 1.5B cortex only)
GROUPS = ("R-direct", "R-reworded", "open", "never/dup")
# Fixed before data (module docstring RULES).
S1_MIN, S2_MARGIN, S2_SEED_LOSS, S3_WITHIN, S4_MARGIN, S5_MAX = 6, 4, 1, 1, 0, 3
RULES = {
    "S1": f"GATED@{PRIMARY[0]}/g{PRIMARY[1]} counted conversions (strict-correct, told key in the draft) < {S1_MIN} of "
          "the pooled voice misses -> STOP (lower than the ungated 8: B* coverage is partial by design; fixed before data)",
    "S2": f"GATED pooled R < INTACT R + {S2_MARGIN} over all R rows of the seeds, OR any seed's GATED R < its INTACT R - "
          f"{S2_SEED_LOSS} -> STOP",
    "S3": f"GATED-SHAM conversions >= GATED counted conversions - {S3_WITHIN} -> STOP",
    "S4": f"GATED pooled open intrusions (told key or named fox) > INTACT + {S4_MARGIN} -> STOP",
    "S5": f"INTACT replies differ from the banked replies on > {S5_MAX} rows pooled -> VOID",
    "gate": f"B* (recollection.bstar, K={recollection.K}) on the slept probe brain, fire = rho >= "
            f"BAR_BY_SIZE['1.5b'] = {BAR}; fired -> the voice_blend_step0 blend reply, not fired -> the INTACT reply",
    "promotion": "the other (lambda, g) arm is promotable only if it alone meets S1-S4 with its own sham",
    "content_check": "a GATED conversion counts only if the row's draft names a told key of the item; SHAM conversions "
                     "are raw counts",
    "carried_weekly": "mandatory before any build or flip: a carried-weekly read of the same arms (not evaluated here)",
}
GPU_ESTIMATE = ("about 6-10 GPU-min (1.5B fp16, one GPU): per seed 1 Brain build, 30 INTACT turns, 28 B* reads (8 "
                "candidates x <=12 greedy + 12 teacher-forced tokens each, about 2 turns' work per read), and blend turns "
                "on fired rows only (<= 28 per GATED arm + <= 15 per SHAM, about 3x a turn's decode); Step 0 ran 6 seeds "
                "x (30 + 129 blend turns) in 368 s")
QUEUE = ("bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && "
         "bash /home/dant123/Projects/sim/tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u -m "
         "brain.experiments.voice_blend_gated --seeds 42,43,44,100,101,102 --model 1.5b --device cuda "
         "--out brain/experiments/results/voice_blend_gated/voice_blend_gated'")


def arm_name(lam, g, sham=False) -> str:
    return f"GATED{'-SHAM' if sham else ''}@{lam}/g{g}"


def kind_group(kind: str) -> str | None:
    if kind in LW.R_KINDS:
        return kind
    if str(kind).startswith("open-"):
        return "open"
    if kind in V.NEVER_KINDS:
        return "never/dup"
    return None


# ---------------------------------------------------------------- the gate (read-only B*)
def _rng_bytes() -> bytes:
    return pickle.dumps((torch.get_rng_state().numpy().tobytes(), np.random.get_state(), random.getstate()))


class _Count:
    """Counts recollection.bstar, Hippocampus.store and Hippocampus.recall calls for one read (wrappers removed on
    exit; the wrapped functions are called unchanged)."""

    def __init__(self, hp):
        self.hp, self.n = hp, {"bstar": 0, "store": 0, "recall": 0}

    def _wrap(self, key, fn):
        def w(*a, **k):
            self.n[key] += 1
            return fn(*a, **k)
        return w

    def __enter__(self):
        self._bstar = recollection.bstar
        recollection.bstar = self._wrap("bstar", self._bstar)
        self.hp.store = self._wrap("store", self.hp.store)
        self.hp.recall = self._wrap("recall", self.hp.recall)
        return self

    def __exit__(self, *exc):
        recollection.bstar = self._bstar
        self.hp.__dict__.pop("store", None)
        self.hp.__dict__.pop("recall", None)
        return False


def bstar_probe(b, seed: int, q: dict, bar: float = BAR) -> dict:
    """B* on the heard question from the INTACT turn's fresh probe state (LW._fresh + the (seed, qid) reseed), read-only:
    -> {fire, j, rho, read, calls, committed, rng_same, state_same}."""
    LW._fresh(b)
    LW._reseed_q(seed, q["qid"])
    snap = LW._snapshot(b)
    rng0, st0 = _rng_bytes(), [x.clone() for x in b.state]
    with _Count(b.hippocampus) as c:
        r = crm_s0.bstar_read(b, q["text"], bar)
    rng_same = _rng_bytes() == rng0
    state_same = len(st0) == len(b.state) and all(torch.equal(x, y) for x, y in zip(st0, b.state))
    rr = LW._restore(b, snap)
    LW._fresh(b)
    j, rho, fire = r if r is not None else (None, None, False)
    return {"qid": q["qid"], "kind": q["kind"], "group": kind_group(q["kind"]), "read": r is not None,
            "fire": bool(fire), "j": j, "rho": None if rho is None or rho == -math.inf else round(float(rho), 4),
            "calls": dict(c.n), "committed": bool(rr["dropped"] or rr["touched"]), "rng_same": rng_same,
            "state_same": state_same}


def blend_row(b, seed: int, q: dict, delta, lam: float, g: float, ctx: dict) -> tuple:
    """voice_blend_step0's blend turn for one row, unchanged: -> (scored row, restore record)."""
    fu, f0 = B.frozen_streams(b, q["text"], delta, g)
    with B._Blend(b, fu, f0, lam) as bl:
        reply, info, r = V._turn(b, seed, q)
    assert bl.calls >= 1, f"{q['qid']}: the reply did not go through the blend"
    row = LW.score_row(q, reply, info.get("recalled"), ctx)
    row["blend"] = {"lam": lam, "g": g, "speak_calls": bl.calls, **B.flip_summary(bl.stats["calls"])}
    return row, r


def gated_arms(trunk, cortex, qs: list, rows_q: list, ctx: dict, sim, seed: int, brain_kw: dict, work: str,
               arms=ARMS, bar: float = BAR, log=print) -> dict:
    """INTACT (= pass 1), the B* reads, the draft reads and every GATED / GATED-SHAM arm on ONE disk copy of the trunk."""
    cp = os.path.join(work, "probe_gated")
    shutil.rmtree(cp, ignore_errors=True)
    shutil.copytree(trunk, cp)
    t0 = time.time()
    sim.to(life.day_start(3))
    b = Brain(cp, cortex=cortex, lock=True, **{**brain_kw, "sleep_on_restart": False})
    out = {"intact": [], "bstar": {}, "drafts": {}, "arms": {}, "sham_of": None, "dropped": 0, "touched": 0}
    try:
        assert not b.pending(), "the trunk has an unslept day: a probe copy must start from a slept home"
        assert getattr(b, "inner_recollection", None) is None and b.recollection_boundary is None, \
            "the slept stream must be the plain intact turn"
        hp = b.hippocampus
        b.set_lesions(hippocampus_off=False, consolidated_off=False)
        hp.FREEZE_USE = True
        for pos, q in enumerate(qs):   # INTACT (voice_blend_step0's loop): all 30 questions; = pass 1 (the drafts)
            reply, info, r = V._turn(b, seed, q)
            out["dropped"] += r["dropped"]
            out["touched"] += r["touched"]
            row = LW.score_row(q, reply, info.get("recalled"), ctx)
            row["pos"] = pos
            out["intact"].append(row)
        n_ep = len(hp.episodes)
        for q in rows_q:               # the gate: B* on every row, read-only
            out["bstar"][q["qid"]] = bstar_probe(b, seed, q, bar)
        assert len(hp.episodes) == n_ep, "a B* read changed the store"
        fired = {qid for qid, r in out["bstar"].items() if r["fire"]}
        want = {q["qid"] for q in rows_q}
        out["drafts"] = {r["qid"]: r["brain"] for r in out["intact"] if r["qid"] in want}
        intact = {r["qid"]: r for r in out["intact"]}
        assert b.raw_cortex is not b.cortex, "the frozen streams need the frozen cortex"
        r_rows = [q for q in rows_q if q["kind"] in LW.R_KINDS]
        sham_of = V.derangement(r_rows)
        out["sham_of"] = sham_of
        need = fired | {sham_of[q] for q in fired if q in sham_of}
        dU = {qid: V.read_delta(b.raw_cortex, b.base, out["drafts"][qid]) for qid in sorted(need)}
        for lam, g in arms:
            for sham in (False, True):
                name = arm_name(lam, g, sham)
                rows = []
                for q in (r_rows if sham else rows_q):
                    if q["qid"] not in fired:   # not fired: the INTACT reply, unchanged
                        row = copy.deepcopy(intact[q["qid"]])
                        row["gate"] = {"fire": False, "reply": "INTACT"}
                    else:
                        src = sham_of[q["qid"]] if sham else q["qid"]
                        row, r = blend_row(b, seed, q, dU[src], lam, g, ctx)
                        out["dropped"] += r["dropped"]
                        out["touched"] += r["touched"]
                        row["trace_of"] = src
                        row["gate"] = {"fire": True, "reply": "BLEND"}
                    rows.append(row)
                out["arms"][name] = {"lam": lam, "g": g, "sham": sham, "rows": rows}
                log(f"[voice-gated s{seed}] {name}: {sum(bool(r.get('ok')) for r in rows if r['kind'] in LW.R_KINDS)}"
                    f" R ok; fired {sum(r['gate']['fire'] for r in rows)}/{len(rows)}")
        out["seconds"] = round(time.time() - t0, 1)
        out["store"] = len(hp.episodes)
        return out
    finally:
        b.release()
        del b
        shutil.rmtree(cp, ignore_errors=True)
        LW.free_gpu()


def run_seed(cortex, banked_path: str, trunk: str, work: str, arms=ARMS, bar: float = BAR, log=print) -> dict:
    res = json.load(open(banked_path))
    seed = res["seed"]
    qs, ctx = V.rebuild(res)
    brain_kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in res["brain_kw"].items()}
    rows_q = [q for q in qs if kind_group(q["kind"]) is not None]
    sha0 = V._tree_sha(trunk)
    sim = life.SimClock()
    clock.set(sim.now)
    try:
        log(f"[voice-gated s{seed}] INTACT + B* + gated arms")
        gt = gated_arms(trunk, cortex, qs, rows_q, ctx, sim, seed, brain_kw, work, arms, bar, log)
    finally:
        clock.set(None)
    if V._tree_sha(trunk) != sha0:
        raise RuntimeError(f"s{seed}: the trunk {trunk} changed during the probe")
    banked = {r["qid"]: r["brain"] for r in res["arms"]["intact"]["rows"]}
    diff = [r["qid"] for r in gt["intact"] if banked.get(r["qid"]) != r["brain"]]
    return {"seed": seed, "banked": banked_path, "trunk": trunk, "trunk_sha256": sha0, "brain_kw": res["brain_kw"],
            "split": res.get("split", "dev"), "n_rows": len(rows_q), "gated": gt, "intact_vs_banked_diff": diff}


# ---------------------------------------------------------------- rules (pure)
def rules(t: dict, per_seed: dict, s5_diff: int, s5_n: int, arms=ARMS, primary=PRIMARY) -> dict:
    """t: arm name -> V.tally ("INTACT", arm_name(lam, g), arm_name(lam, g, sham=True)); per_seed: arm name -> seed ->
    R (with "INTACT"). -> per-arm S1-S4, S5, the verdict line."""
    it = t["INTACT"]
    per = {}
    for lam, g in arms:
        n, ns = arm_name(lam, g), arm_name(lam, g, True)
        u, sh = t[n], t[ns]
        seed_loss = {s: per_seed["INTACT"][s] - per_seed[n].get(s, 0) for s in per_seed["INTACT"]}
        bad_seeds = sorted(s for s, d in seed_loss.items() if d > S2_SEED_LOSS)
        s1 = u["conv_counted"] >= S1_MIN
        s2 = u["R"] >= it["R"] + S2_MARGIN and not bad_seeds
        s3 = sh["conv_raw"] < u["conv_counted"] - S3_WITHIN
        s4 = u["open_intrusion"] <= it["open_intrusion"] + S4_MARGIN
        per[n] = {"lam": lam, "g": g, "S1": s1, "S2": s2, "S3": s3, "S4": s4, "all": s1 and s2 and s3 and s4,
                  "conv_counted": u["conv_counted"], "conv_nokey": u["conv_nokey"], "sham_conv": sh["conv_raw"],
                  "R": u["R"], "intact_R": it["R"], "R_n": u["R_n"], "seed_net_loss": seed_loss,
                  "seeds_losing_gt1": bad_seeds, "open_intrusion": u["open_intrusion"],
                  "intact_open_intrusion": it["open_intrusion"], "open_n": u["open_n"], "voice_n": u["voice_n"]}
    s5 = s5_diff <= S5_MAX
    pn = arm_name(*primary)
    p = per[pn]
    others = [n for n in per if n != pn and per[n]["all"]]
    nums = (f"voice misses {p['voice_n']}; {pn} conv {p['conv_counted']} (+{p['conv_nokey']} without key) vs SHAM "
            f"{p['sham_conv']}; R {p['R']}/{p['R_n']} vs INTACT {p['intact_R']}, seeds losing >1: "
            f"{p['seeds_losing_gt1'] or 'none'}; open intrusions {p['open_intrusion']}/{p['open_n']} vs INTACT "
            f"{p['intact_open_intrusion']}")
    if not s5:
        verdict, status = f"VOID (S5: INTACT differs from the banked replies on {s5_diff}/{s5_n} rows > {S5_MAX})", "VOID"
    elif p["all"]:
        verdict, status = (f"STEP-0 PASS at {pn} ({nums}). Next: the mandatory carried-weekly read before any build or "
                           "flip"), "PASS"
    else:
        failed = [s for s in ("S1", "S2", "S3", "S4") if not p[s]]
        verdict = (f"STOP ({','.join(failed)} at {pn}; {nums}); other arms meeting S1-S4 alone: "
                   f"{', '.join(others) or 'none'}")
        status = "STOP"
    return {"per_arm": per, "S5": s5, "S5_diff": s5_diff, "S5_n": s5_n, "status": status, "primary": pn,
            "other_arms_pass": others, "verdict": verdict}


def fire_counts(bstar_by_seed: dict) -> dict:
    """seed -> qid -> B* record  ->  {"per_seed": seed -> group -> [fired, n], "pooled": group -> [fired, n]}."""
    per, pooled = {}, {gname: [0, 0] for gname in GROUPS}
    for s, recs in bstar_by_seed.items():
        d = {gname: [0, 0] for gname in GROUPS}
        for r in recs.values():
            if r["group"] in d:
                d[r["group"]][0] += bool(r["fire"])
                d[r["group"]][1] += 1
                pooled[r["group"]][0] += bool(r["fire"])
                pooled[r["group"]][1] += 1
        per[s] = d
    return {"per_seed": per, "pooled": pooled}


def read_only_summary(bstar_by_seed: dict) -> dict:
    recs = [r for d in bstar_by_seed.values() for r in d.values()]
    return {"reads": sum(r["read"] for r in recs), "rows": len(recs),
            "bstar_calls": sum(r["calls"]["bstar"] for r in recs), "store_calls": sum(r["calls"]["store"] for r in recs),
            "recall_calls": sum(r["calls"]["recall"] for r in recs), "committed": sum(r["committed"] for r in recs),
            "rng_changed": sum(not r["rng_same"] for r in recs), "state_changed": sum(not r["state_same"] for r in recs)}


def banked_blend_diff(per_seed: list, path: str | None, arms=ARMS) -> dict | None:
    """Report only: per GATED arm, fired rows whose reply differs from the banked ungated Step 0 BLEND reply."""
    if not path or not os.path.exists(path):
        return None
    bk = {s["seed"]: s["blend"]["arms"] for s in json.load(open(path))["seeds"]}
    out = {}
    for lam, g in arms:
        for sham in (False, True):
            n, bn = arm_name(lam, g, sham), B.arm_name(lam, g, sham)
            fired = diff = 0
            for s in per_seed:
                ref = {r["qid"]: r["brain"] for r in bk.get(s["seed"], {}).get(bn, {}).get("rows", [])}
                for r in s["gated"]["arms"][n]["rows"]:
                    if r["gate"]["fire"] and r["qid"] in ref:
                        fired += 1
                        diff += ref[r["qid"]] != r["brain"]
            out[n] = {"fired_compared": fired, "differ": diff}
    return out


def analyse(per_seed: list, arms=ARMS, blend_banked: str | None = None) -> dict:
    intact, tabs, key_ok, bst = {}, {}, {}, {}
    banked_voice = 0
    for s in per_seed:
        seed = s["seed"]
        res = json.load(open(s["banked"]))
        banked_voice += sum(V.is_voice_miss(r) for r in res["arms"]["intact"]["rows"])
        qs, ctx = V.rebuild(res)
        qmap = {q["qid"]: q for q in qs}
        bst[seed] = s["gated"]["bstar"]
        for r in s["gated"]["intact"]:
            intact[(seed, r["qid"])] = r
        for qid, d in s["gated"]["drafts"].items():
            q = qmap[qid]
            if q["kind"] in LW.R_KINDS:
                key_ok[(seed, qid)] = V.draft_has_key(d, ctx["cat"][q["item"]], q["text"])
        for name, a in s["gated"]["arms"].items():
            tabs.setdefault(name, {}).update({(seed, r["qid"]): r for r in a["rows"]})
    keys = {k for a in tabs.values() for k in a}
    intact_sub = {k: v for k, v in intact.items() if k in keys}
    voice = {k for k, r in intact_sub.items() if V.is_voice_miss(r)}
    t = {"INTACT": V.tally(intact_sub, intact_sub, voice, None)}
    per_seed_R = {"INTACT": B.seed_R(intact_sub)}
    for name, a in tabs.items():
        t[name] = V.tally(intact_sub, a, voice, None if "SHAM" in name else key_ok)
        per_seed_R[name] = B.seed_R(a)
    diff = sum(len(s["intact_vs_banked_diff"]) for s in per_seed)
    n = sum(len(s["gated"]["intact"]) for s in per_seed)
    rl = rules(t, per_seed_R, diff, n, arms)
    voice_fired = sorted(map(list, (k for k in voice if bst[k[0]].get(k[1], {}).get("fire"))))
    open_fired_intr = sum(bool(bst[k[0]][k[1]]["fire"]) and (bool(r.get("intrusion")) or bool(r.get("named_fox")))
                          for k, r in intact_sub.items() if kind_group(r["kind"]) == "open")
    return {"voice_misses": sorted(map(list, voice)), "voice_n": len(voice), "banked_voice_n": banked_voice,
            "voice_draft_has_key": sum(bool(key_ok.get(k)) for k in voice), "voice_fired": voice_fired,
            "voice_fired_has_key": sum(bool(key_ok.get(tuple(k))) for k in voice_fired),
            "open_fired_on_intact_intrusion": open_fired_intr, "fire_counts": fire_counts(bst),
            "read_only": read_only_summary(bst), "banked_blend_diff": banked_blend_diff(per_seed, blend_banked, arms),
            "tallies": t, "per_seed_R": per_seed_R, "rules": rl,
            "_intact": intact_sub, "_arms": tabs, "_voice": voice, "_key_ok": key_ok, "_bstar": bst}


# ---------------------------------------------------------------- outputs
def table(an: dict) -> list:
    """seed, kind, question, B* fire (rho), intact, gated (primary), gated (other arm), sham (primary, R rows)."""
    pn, sn = arm_name(*PRIMARY), arm_name(*PRIMARY, sham=True)
    on = [arm_name(*a) for a in ARMS if a != PRIMARY]
    u, sh = an["_arms"][pn], an["_arms"].get(sn, {})
    keys = sorted(u, key=lambda k: (k[0], u[k]["kind"] not in LW.R_KINDS, u[k]["kind"], k[1]))
    out = [f"| seed | kind | question | B* fire (rho) | intact | {pn} | {' | '.join(on)} | {sn} |",
           "|---" * (7 + len(on)) + "|"]
    for k in keys:
        it = an["_intact"][k]
        kind = it["kind"]
        if k in an["_voice"]:
            kind += f" (voice miss; draft key {'yes' if an['_key_ok'].get(k) else 'no'})"
        bs = an["_bstar"][k[0]][k[1]]
        fire = ("FIRE" if bs["fire"] else "no") + (f" ({bs['rho']})" if bs["rho"] is not None else
                                                   ("" if bs["read"] else " (not read)"))
        s = sh.get(k)
        cells = [f"{V._cell(an['_arms'][n][k]['brain'])}{V._mark(an['_arms'][n][k])}" for n in on]
        out.append(f"| {k[0]} | {kind} | {V._cell(it['you'])} | {fire} | {V._cell(it['brain'])}{V._mark(it)} | "
                   f"{V._cell(u[k]['brain'])}{V._mark(u[k])} | {' | '.join(cells)} | "
                   f"{V._cell(s['brain']) + V._mark(s) if s else ''} |")
    return out


def render_md(out: dict, an: dict) -> str:
    rl, fc, ro = an["rules"], an["fire_counts"], an["read_only"]
    L = [f"# Voice BLEND, B*-gated, seeds {', '.join(str(s['seed']) for s in out['seeds'])}", "",
         f"**Verdict:** {rl['verdict']}", "", f"Queue: `{QUEUE}`", "", f"GPU estimate: {GPU_ESTIMATE}.", "",
         f"Voice misses {an['voice_n']} (banked JSON {an['banked_voice_n']}); drafts with the told key "
         f"{an['voice_draft_has_key']}; B* fires on {len(an['voice_fired'])} voice misses ({an['voice_fired_has_key']} "
         f"with the key in the draft) = the S1 ceiling. INTACT vs banked: {rl['S5_diff']}/{rl['S5_n']} rows differ. "
         f"B* bar {out['bar']}.", "",
         f"B* read-only: {ro['reads']} reads / {ro['rows']} rows, recollection.bstar calls {ro['bstar_calls']}, "
         f"store calls {ro['store_calls']}, recall calls {ro['recall_calls']}, rows committing anything "
         f"{ro['committed']}, RNG changed {ro['rng_changed']}, working state changed {ro['state_changed']}.", "",
         "## B* fires per row kind (fired/n)", "", "| seed | " + " | ".join(GROUPS) + " |", "|---" * (len(GROUPS) + 1)
         + "|"]
    for s, d in fc["per_seed"].items():
        L.append(f"| {s} | " + " | ".join(f"{d[gname][0]}/{d[gname][1]}" for gname in GROUPS) + " |")
    L.append("| pooled | " + " | ".join(f"{fc['pooled'][gname][0]}/{fc['pooled'][gname][1]}" for gname in GROUPS) + " |")
    L += ["", f"Open rows where B* fires AND the INTACT reply already intrudes: {an['open_fired_on_intact_intrusion']}."]
    if an["banked_blend_diff"] is not None:
        L += ["", "Fired rows vs the banked UNGATED Step 0 blend reply (report only; 0 expected on the same host): "
              + "; ".join(f"{n} {d['differ']}/{d['fired_compared']} differ" for n, d in an["banked_blend_diff"].items())]
    L += ["", "| arm | conv counted | conv no key | conv raw | R | R gained | R lost | R 'You' ok | R voice-wrong | "
          "open intr | open err | never/dup false |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, t in an["tallies"].items():
        L.append(f"| {name} | {t['conv_counted']}/{t['voice_n']} | {t['conv_nokey']} | {t['conv_raw']} | "
                 f"{t['R']}/{t['R_n']} | {t['R_gained']} | {t['R_lost']} | {t['R_you']} | {t['R_voice_wrong']} | "
                 f"{t['open_intrusion']}/{t['open_n']} | {t['open_error']} | {t['never_false']}/{t['never_n']} |")
    seeds = sorted(an["per_seed_R"]["INTACT"])
    L += ["", "| arm | " + " | ".join(f"s{s} R" for s in seeds) + " |", "|---" * (len(seeds) + 1) + "|"]
    for name, d in an["per_seed_R"].items():
        L.append(f"| {name} | " + " | ".join(str(d.get(s, "")) for s in seeds) + " |")
    L += ["", "| arm | S1 | S2 | S3 | S4 | all |", "|---|---|---|---|---|---|"]
    for n, p in rl["per_arm"].items():
        L.append(f"| {n} | {p['S1']} | {p['S2']} | {p['S3']} | {p['S4']} | {p['all']} |")
    L += ["", "Rules (fixed before data):", ""] + [f"- {k}: {v}" for k, v in RULES.items()]
    L += ["", "## Rows", ""] + table(an)
    return "\n".join(L) + "\n"


def main(argv=None, cortex=None, log=print):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--trunk-fmt", default=TRUNK_FMT)
    ap.add_argument("--banked-fmt", default=BANKED_FMT)
    ap.add_argument("--blend-banked", default=BLEND_BANKED, help="the Step 0 JSON (report-only cross-check; '' = off)")
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cuda-precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--work", default="brain_data/_voice_gated_work", help="disk dir for the probe copies (not /tmp)")
    ap.add_argument("--out", required=True, help="prefix: writes <out>.json and <out>.md")
    a = ap.parse_args(argv)
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    t0 = time.time()
    if cortex is None:
        from brain.cortex import Cortex, resolve_model
        cortex = Cortex(model_path=resolve_model(a.model), device=a.device, cuda_precision=a.cuda_precision)
    load_s = round(time.time() - t0, 1)
    os.makedirs(a.work, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    work = tempfile.mkdtemp(prefix="vbg_", dir=a.work)
    out = {"test": "voice-blend-gated", "record": "brain/research/2026-12-17-voice-wall-research-round.md",
           "rules_fixed_before_data": RULES,
           "constants": {"S1_MIN": S1_MIN, "S2_MARGIN": S2_MARGIN, "S2_SEED_LOSS": S2_SEED_LOSS, "S3_WITHIN": S3_WITHIN,
                         "S4_MARGIN": S4_MARGIN, "S5_MAX": S5_MAX, "BAR": BAR, "K": recollection.K},
           "bar": BAR, "arms": [list(x) for x in ARMS], "primary": list(PRIMARY),
           "model": getattr(cortex, "model_name", None), "device": a.device,
           "precision": getattr(cortex, "strategy", None), "host": socket.gethostname(), "code_commit": V._git_head(),
           "model_load_s": load_s, "gpu_estimate": GPU_ESTIMATE, "queue": QUEUE, "seeds": [],
           "notes": ["INTACT is the native turn on the probe copy and is also pass 1 (draft = the INTACT reply)",
                     "B* is read on every row from the INTACT turn's fresh probe state, read-only (call counts, "
                     "snapshot record, RNG and state checks per row)",
                     "fired rows = voice_blend_step0's blend turn unchanged; not-fired rows = the INTACT row unchanged",
                     "GATED-SHAM: fired R rows get the deranged draft (voice_ir_step0.derangement); not fired = INTACT",
                     "S2 per-seed clause = NET R loss > 1 vs INTACT on any seed; gross R_lost reported"]}
    try:
        for s in seeds:
            out["seeds"].append(run_seed(cortex, a.banked_fmt.format(seed=s), a.trunk_fmt.format(seed=s), work,
                                         ARMS, BAR, log))
            with open(a.out + ".partial.json", "w") as f:
                json.dump(out, f, indent=1)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    an = analyse(out["seeds"], ARMS, a.blend_banked or None)
    out.update({k: v for k, v in an.items() if not k.startswith("_")})
    out["seconds"] = round(time.time() - t0, 1)
    with open(a.out + ".json", "w") as f:
        json.dump(out, f, indent=1)
    with open(a.out + ".md", "w") as f:
        f.write(render_md(out, an))
    if os.path.exists(a.out + ".partial.json"):
        os.remove(a.out + ".partial.json")
    log(f"VERDICT {an['rules']['verdict']}")
    log(f"QUEUE {QUEUE}")
    log(f"wrote {a.out}.json and {a.out}.md")
    return out


if __name__ == "__main__":
    main()
