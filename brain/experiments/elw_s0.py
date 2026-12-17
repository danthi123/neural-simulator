# Capability: Lifelong learning
# Scope: interference wall, ELW (entity-locus write) Step 0: a 30-step mechanistic mini-night whose slept adapter credit is masked to the ENTITY-token rows of each replayed telling (VAL, ENT-RAND, ONES and U beside); report-only, no Brain switch, no default, no core edit
# Record: brain/research/2026-12-17-interference-design-round.md (section 4, AEW S0 result: the value-token key is frame-dominated), brain/research/2026-12-17-entity-key-design-round.md (section 10: report-only C3, k_in at the entity token separates siblings on s42)
# Expected-fail: plausible STOP-TRANSFER (credit at the entity row only reaches the value token through the frozen time mix; WRB Stage A found the frame's receptance reads the state back as frame at the value token, so the entity-row write may not carry the fact to the question) or KILL (the entity row's output gradient is itself the value-token loss sent back through the time mix, so siblings may still share the write); a STOP is a verdict on entity-locus credit as a method, not on the separation capability
"""ELW Step 0 (dev split, seeds 42 and 43). Report-only: no brain default changes, no new Brain switch, no core edit.
brain/sleep.py and brain/plastic_cortex.py are untouched. The credit hook is aew_s0.CreditHook in its "mask" mode (an
instance-level _cmix and forward on ONE PlasticCortex for one sleep() call, removed on exit): the forward and the loss
are the plain ones; only the weight credit changes. For each adapter (A_k, B_k, A_v, B_v), dL/dW = c^T g with
c = x * m for the A path and c = (x A) * m for the B path, m a 0/1 row mask; dL/dx = g W^T is unchanged (straight
through, exactly like aew's centring). m = 1 everywhere is the plain credit (brain/tests/test_elw_s0.py: bit for bit).

Machinery reused from aew_s0 (not copied): the world (build_world, siblings), the disk copy (brain_copy, never a saved
home), the mini-night (mini_night: a fresh copy of <root>/_uon_s<seed>/pre_night2, Brain(replay_priority="loss"),
--steps (default 30) Brain.sleep() steps under the hook, Adam only, the same sleep_seed and replay draws for every
arm: the hook draws no RNG), the reads (mini_read / mini_metrics: dlog p of each day-2 NEW value's first tokens at its
own told prefix OWN-T, its own question prefixes OWN-Q, its siblings' told and question prefixes TRANSFER-SIB and the
identity prefixes TRANSFER-ID; TRANSFER = both), engagement_void. From wrb_s0: the C3 entity locator (catalog_df,
entity_word, value_positions: the token covering the last char of the item's entity word in its telling).

MASKS, per replayed episode (unique replay text f"{episode.text}\\n\\n"). A TOLD episode = one containing the telling of
a catalog told item (aew world["told"]: the ledger's items told on day 1 or 2, identity excluded) whose entity row the
C3 locator finds (S = those items). Every other episode (no told item, or none located) has m = 1 everywhere (its
credit unchanged) in every arm.
  U         plain (hook "off": the replay draws are logged, nothing else changes)
  ONES      mask mode with m = 1 everywhere (engagement: must equal U bit for bit)
  ENT       told episodes: m = 1 only at the entity rows of S, 0 elsewhere
  VAL       told episodes: m = 1 only at the value-predicting rows of S (the current frame locus), 0 elsewhere
  ENT-RAND  told episodes: as many rows as ENT, at random rows that are neither an entity nor a value row of any told
            item in the episode, nor the last row (no target); N_RAND seeded draws (own torch.Generator), metrics
            averaged
  PLAIN     Brain.sleep with no hook at all (engagement: U must equal it bit for bit)
FIXED RULES (before data; elw_verdict, tested branch by branch). Ratios are arm / U on the pooled means (mean of the
seed means) and per seed. "Sibling transfer" = TRANSFER-SIB (the combined TRANSFER is reported beside, not judged).
  E1 ENT TRANSFER-SIB <= 0.4 x U's      E2 ENT OWN-Q >= 0.5 x U's      E3 ENT OWN-T >= 0.5 x U's
  E4 ENT-RAND OWN-Q <= 0.5 x ENT's OR ENT-RAND TRANSFER-SIB >= 0.75 x U's (the locus matters, not sparsity)
  GO-ELW iff E1-E4 pooled AND E1-E3 on each seed (else UNSTABLE, a STOP)
  KILL if E1 fails; STOP-TRANSFER if E1 holds and E2 fails (the entity locus does not carry the fact to the question:
  the next method must give the value token a read of the entity, i.e. plastic time-mix); STOP-OWN-T if E1, E2 hold
  and E3 fails; STOP-SPARSE if E1-E3 hold and E4 fails
  UNDEFINED if U's pooled TRANSFER-SIB, OWN-Q or OWN-T <= 0; VOID if U, ENT or ENT-RAND failed engagement (steps,
  draws = steps and = U's, masked forwards = draws, kept rows = the masks' expected count, every day-2 item located)
  VAL is a diagnostic (does the current locus alone reproduce U's transfer?), never judged. Absolute nats for every arm.
Two seeds: a Step-0 gate, no generalisation claim. Nothing here changes a Brain default.

    python -m brain.experiments.elw_s0 --seeds 42 43 --model 1.5b --device cuda --out brain/experiments/results/elw_s0/
GPU (1.5B fp16 cortex, fp32 plastic; unmeasured): per seed one bank open + 8 mini-nights of 30 steps (PLAIN, U, ONES,
ENT, VAL, 3 ENT-RAND; ~30-45 s each incl. the copy and open) -> ~12-15 min both seeds. Run as a module. From the
worktree, after tools/mem_ok.sh:
    bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash /home/dant123/Projects/sim/tools/memcap.sh 20 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.elw_s0 --seeds 42 43 --model 1.5b --device cuda --out brain/experiments/results/elw_s0/'
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import statistics
import time

import torch

from brain.experiments import aew_s0 as A
from brain.experiments import wrb_s0 as W

REPO = A.REPO
RECORD = ("brain/research/2026-12-17-interference-design-round.md (section 4); "
          "brain/research/2026-12-17-entity-key-design-round.md (section 10)")
OUT_DEFAULT = "brain/experiments/results/elw_s0/"
WORK_DEFAULT = os.path.join(REPO, "_scratch_elw", "work")
STEPS_DEFAULT = 30
# fixed before data
E1_SIB_MAX, E2_OWNQ_MIN, E3_OWNT_MIN, E4_RAND_OWNQ_MAX, E4_RAND_SIB_MIN = 0.4, 0.5, 0.5, 0.5, 0.75
N_RAND = 3
RAND_SEED_OFFSET = 70204111          # prime; ENT-RAND rows use their own torch.Generator (no global RNG)
MASK_ARMS = ("ONES", "ENT", "VAL") + tuple(f"RAND-{d + 1}" for d in range(N_RAND))
VERDICT_ARMS = ("U", "ENT", "ENT-RAND")
JUDGED = ("transfer_sib", "own_q", "own_told")
REPORTED = ("own_told", "own_q", "transfer_sib", "transfer_id", "transfer")


# ================================================================ masks (pure)
def episode_positions(pipe, w: dict, text: str, df: dict) -> dict:
    """The told items whose telling is in this replay text, with their value row and C3 entity row (None = the
    locator found no entity word). -> {"ids", "T", "items": {iid: {"value", "entity", "entity_word"}}}."""
    ids = list(pipe.encode(text))
    pos = W.value_positions(pipe, w, w["told"], {text: {"ids": ids}}, [text], df)
    return {"ids": ids, "T": len(ids), "items": {i: {k: p[k] for k in ("value", "entity", "entity_word")}
                                                   for i, p in pos.items() if p is not None}}


def rand_rows(T: int, n: int, exclude, g: torch.Generator) -> list:
    """n distinct rows of [0, T - 2] (the last row has no target) not in exclude, drawn with g (fewer if short)."""
    cand = [r for r in range(T - 1) if r not in set(exclude)]
    if not cand or n <= 0:
        return []
    return sorted(cand[k] for k in torch.randperm(len(cand), generator=g)[:n].tolist())


def build_masks(pipe, w: dict, texts, df: dict, seed: int, n_rand: int = N_RAND) -> dict:
    """{"eps": [per unique replay text: ids, T, items, located, unlocated, told, ent_rows, val_rows, rand_rows,
    kept {arm: n}], "masks": {arm: [(T,) float 0/1 per episode]}}. Pure function of (pipe, w, texts, df, seed)."""
    gens = [torch.Generator().manual_seed(RAND_SEED_OFFSET + 1000 * int(seed) + d) for d in range(n_rand)]
    arms = ("ONES", "ENT", "VAL") + tuple(f"RAND-{d + 1}" for d in range(n_rand))
    eps, masks = [], {a: [] for a in arms}
    for text in dict.fromkeys(texts):
        p = episode_positions(pipe, w, text, df)
        T, items = p["T"], p["items"]
        located = [i for i, v in items.items() if v["entity"] is not None]
        ent = sorted({items[i]["entity"] for i in located})
        val = sorted({items[i]["value"] for i in located})
        told = bool(located)
        excl = set(ent) | {v["value"] for v in items.values()} | {v["entity"] for v in items.values()
                                                                   if v["entity"] is not None}
        rnd = [rand_rows(T, len(ent), excl, g) if told else [] for g in gens]
        rows = {"ENT": ent, "VAL": val, **{f"RAND-{d + 1}": r for d, r in enumerate(rnd)}}
        ep = {"text": text, "ids": p["ids"], "T": T, "items": items, "located": located,
              "unlocated": [i for i in items if i not in located], "told": told, "ent_rows": ent, "val_rows": val,
              "rand_rows": rnd, "kept": {}}
        for a in arms:
            if a == "ONES" or not told:
                m = torch.ones(T)
            else:
                m = torch.zeros(T)
                m[rows[a]] = 1.0
            masks[a].append(m)
            ep["kept"][a] = int(m.sum())
        eps.append(ep)
    return {"eps": eps, "masks": masks, "arms": list(arms)}


def mask_specs(mk: dict, arm: str, layers) -> dict:
    """aew CreditHook "mask" specs for one arm: {ids tuple: {layer: {"k": m, "v": m}}} (episode order kept)."""
    return {tuple(ep["ids"]): {int(l): {"k": m, "v": m} for l in layers}
            for ep, m in zip(mk["eps"], mk["masks"][arm])}


def day2_unlocated(w: dict, mk: dict) -> list:
    """Day-2 new items whose telling is replayed with no located entity row (ENT would not engage on a read item)."""
    loc = {i for ep in mk["eps"] for i in ep["located"]}
    return [x for x in w["day2"] if x not in loc]


# ================================================================ verdict (pure; fixed before data)
def _ratios(m: dict, d: dict, keys=REPORTED) -> dict:
    return {k: (m[k] / d[k] if m.get(k) is not None and d.get(k) not in (None, 0) else None) for k in keys}


def _e123(ent: dict, u: dict) -> dict:
    """E1-E3 for one (ENT, U) pair; None for a rule whose ratio is undefined (U's value <= 0 or missing)."""
    ok = all(u.get(k) is not None and u[k] > 0 and ent.get(k) is not None for k in JUDGED)
    if not ok:
        return {"E1": None, "E2": None, "E3": None, "defined": False}
    r = {k: ent[k] / u[k] for k in JUDGED}
    return {"E1": r["transfer_sib"] <= E1_SIB_MAX, "E2": r["own_q"] >= E2_OWNQ_MIN, "E3": r["own_told"] >= E3_OWNT_MIN,
            "defined": True, "ratios": r, "reversal": r["transfer_sib"] < -E1_SIB_MAX}


def elw_verdict(pooled: dict, per_seed: dict, void: dict | None = None) -> dict:
    """pooled {arm: {"transfer_sib", "own_q", "own_told", ...}} (arms U, ENT, ENT-RAND = the mean over its draws, VAL
    optional); per_seed {seed: {arm: same}}; void {arm: [reasons]} (an engagement failure of U, ENT or ENT-RAND -> VOID).
    GO-ELW / KILL / STOP-TRANSFER / STOP-OWN-T / STOP-SPARSE / UNSTABLE / UNDEFINED / INCOMPLETE / VOID."""
    rules = {"E1": f"ENT TRANSFER-SIB <= {E1_SIB_MAX} x U's (KILL if not)",
             "E2": f"ENT OWN-Q >= {E2_OWNQ_MIN} x U's (STOP-TRANSFER if E1 holds and E2 fails)",
             "E3": f"ENT OWN-T >= {E3_OWNT_MIN} x U's (STOP-OWN-T if E1, E2 hold and E3 fails)",
             "E4": f"ENT-RAND OWN-Q <= {E4_RAND_OWNQ_MAX} x ENT's OR ENT-RAND TRANSFER-SIB >= {E4_RAND_SIB_MIN} x U's "
                   "(STOP-SPARSE if not)",
             "seeds": "E1-E3 on each seed, else UNSTABLE (a STOP)",
             "ratios": "arm / U on the pooled means (mean of the seed means) and per seed; sibling transfer = "
                       "TRANSFER-SIB (TRANSFER = sib + identity reported, not judged)",
             "UNDEFINED": "U's pooled TRANSFER-SIB, OWN-Q or OWN-T <= 0",
             "VOID": "U, ENT or ENT-RAND failed engagement", "VAL": "diagnostic only"}
    bad = {k: v for k, v in (void or {}).items() if v and k in VERDICT_ARMS}
    if bad:
        return {"verdict": "VOID", "rules": rules, "void_arms": bad,
                "why": f"arm(s) {sorted(bad)} failed engagement: the instrument, not entity-locus credit, is in question"}
    u, ent, rnd = pooled.get("U"), pooled.get("ENT"), pooled.get("ENT-RAND")
    if u is None or ent is None or rnd is None or any(x.get(k) is None for x in (u, ent, rnd) for k in JUDGED):
        return {"verdict": "INCOMPLETE", "rules": rules, "why": "U, ENT or ENT-RAND not read"}
    if any(not (u[k] > 0) for k in JUDGED):
        return {"verdict": "UNDEFINED", "rules": rules, "U": u,
                "why": "U's TRANSFER-SIB, OWN-Q or OWN-T <= 0: no ratio is defined"}
    e = _e123(ent, u)
    r_own_q_vs_ent = rnd["own_q"] / ent["own_q"] if ent["own_q"] > 0 else None
    r_sib_vs_u = rnd["transfer_sib"] / u["transfer_sib"]
    e4a = r_own_q_vs_ent is not None and r_own_q_vs_ent <= E4_RAND_OWNQ_MAX
    e4b = r_sib_vs_u >= E4_RAND_SIB_MIN
    seeds = {}
    for s, arms in per_seed.items():
        if arms.get("U") is None or arms.get("ENT") is None:
            seeds[str(s)] = {"E1": None, "E2": None, "E3": None, "defined": False, "pass": False, "why": "not read"}
            continue
        es = _e123(arms["ENT"], arms["U"])
        es["pass"] = bool(es["defined"] and es["E1"] and es["E2"] and es["E3"])
        if not es["defined"]:
            es["why"] = "U's TRANSFER-SIB, OWN-Q or OWN-T <= 0 on this seed"
        seeds[str(s)] = es
    checks = {"E1": e["E1"], "E2": e["E2"], "E3": e["E3"], "E4": e4a or e4b, "E4a": e4a, "E4b": e4b,
              "seeds": bool(seeds) and all(v["pass"] for v in seeds.values())}
    base = {"rules": rules, "U": u, "ratios": {"ENT": _ratios(ent, u), "ENT-RAND": _ratios(rnd, u)},
            "rand_own_q_vs_ent": r_own_q_vs_ent, "rand_sib_vs_u": r_sib_vs_u, "checks": checks, "per_seed_checks": seeds,
            "reversal": e["reversal"]}
    if pooled.get("VAL") is not None:
        base["ratios"]["VAL"] = _ratios(pooled["VAL"], u)
        v = base["ratios"]["VAL"]["transfer_sib"]
        base["val_diagnostic"] = {"transfer_sib_vs_U": v, "own_q_vs_U": base["ratios"]["VAL"]["own_q"],
                                  "reproduces_U_transfer (>= 0.75, report only)": v is not None and v >= E4_RAND_SIB_MIN}
    if not e["E1"]:
        return {"verdict": "KILL", **base, "why": "E1 fails: the entity-locus write still transfers to siblings"}
    if not e["E2"]:
        return {"verdict": "STOP-TRANSFER", **base,
                "why": "E1 holds, E2 fails: the entity locus does not carry the fact to the question (next: give the "
                       "value token a read of the entity, i.e. plastic time-mix)"}
    if not e["E3"]:
        return {"verdict": "STOP-OWN-T", **base, "why": "E1, E2 hold, E3 fails: the own told-prefix gain is lost"}
    if not checks["E4"]:
        return {"verdict": "STOP-SPARSE", **base,
                "why": "E4 fails: random non-entity rows do as well (sparsity, not the locus)"}
    if not checks["seeds"]:
        return {"verdict": "UNSTABLE", **base, "why": "pooled E1-E4 hold but E1-E3 fail on a seed (a STOP)",
                "failed_seeds": [s for s, v in seeds.items() if not v["pass"]]}
    return {"verdict": "GO-ELW", **base}


# ================================================================ engagement (pure)
def expected_kept(mk: dict, arm: str, draws: list, n_layers: int) -> dict:
    """Rows the hook must see kept / masked per path over the night: per draw, the episode's kept rows x layers."""
    kept = sum(mk["eps"][d]["kept"][arm] for d in draws) * n_layers
    tot = sum(mk["eps"][d]["T"] for d in draws) * n_layers
    return {"kept": kept, "masked": tot - kept}


def arm_void(rec: dict, mode: str, steps: int, u_draws: list | None, exp: dict | None) -> list:
    """aew engagement_void + draws equal U's + (mask arms) the kept and masked row counts equal the masks'."""
    why = A.engagement_void({**rec["engaged"], "steps_run": rec["steps_run"]}, mode, steps)
    if u_draws is not None and rec["engaged"]["draws"] != u_draws:
        why.append("replay draws differ from U's")
    if mode == "mask" and exp is not None:
        rp = rec["engaged"].get("rows_projected", {})
        rm = rec["engaged"].get("rows_masked", {})
        for p in ("k", "v"):
            if rp.get(p) != exp["kept"] or rm.get(p, 0) != exp["masked"]:
                why.append(f"{p} path: kept/masked rows {rp.get(p)}/{rm.get(p, 0)} != the masks' "
                           f"{exp['kept']}/{exp['masked']}")
    return why


def snap_diff(a: dict, b: dict) -> float:
    """max |a - b| over the adapter snapshots (0.0 = bit for bit)."""
    return max(float((a[k] - b[k]).abs().max()) if a[k].numel() else 0.0 for k in a)


# ================================================================ Brain glue (disk copies only)
@contextlib.contextmanager
def mini_steps(n: int):
    """aew_s0.mini_night runs A.MINI_STEPS sleep() steps: set it for this run, restore on exit."""
    old = A.MINI_STEPS
    A.MINI_STEPS = int(n)
    try:
        yield
    finally:
        A.MINI_STEPS = old


def seed_bank(cortex, seed, root, work, bkw: dict | None = None) -> dict:
    """The night's replay texts, pipe and adapter layers, from a disk copy of pre_night2 (no forward)."""
    pre = os.path.join(root, A.PRE_FMT.format(seed=seed))
    with A.brain_copy(pre, os.path.join(work, f"bank_s{seed}"), cortex,
                      {"sleep_seed": seed, "replay_priority": "loss", **(bkw or {})}, A._evening2()) as b:
        if not b.pending():
            raise RuntimeError(f"{pre} has no pending day: not a pre-night-2 home")
        texts = A._texts_of(b)
        layers = sorted(int(k) for k in b._plastic().A_k)
        pipe = b.raw_cortex.pipe
    if not layers:
        raise ValueError("no adapter layer: nothing to credit")
    return {"texts": texts, "layers": layers, "pipe": pipe, "home": pre}


def plain_night(cortex, seed, root, work, steps, bkw: dict | None = None) -> dict:
    """Brain.sleep with no hook at all on a fresh copy (the U == plain engagement read)."""
    pre = os.path.join(root, A.PRE_FMT.format(seed=seed))
    with A.brain_copy(pre, os.path.join(work, f"mini_s{seed}_PLAIN"), cortex,
                      {"sleep_seed": seed, "replay_priority": "loss", **(bkw or {})}, A._evening2()) as b:
        plastic = b._plastic()
        s0 = A.adapter_snapshot(plastic)
        losses = b.sleep(steps=steps)
        s1 = A.adapter_snapshot(plastic)
    return {"arm": "PLAIN", "steps_run": len(losses), "losses": losses, "_snaps": (s0, s1)}


def _arm_bank(bank: dict, specs: dict) -> dict:
    return {"texts": bank["texts"], "specs": specs, "pools": {}, "shuf": []}


def run_seed(cortex, seed, root, work, steps, log=print, bkw=None) -> dict:
    w = A.build_world(seed)
    df = W.catalog_df(w)
    bank = seed_bank(cortex, seed, root, work, bkw)
    mk = build_masks(bank["pipe"], w, bank["texts"], df, seed)
    layers = bank["layers"]
    recs = {"PLAIN": plain_night(cortex, seed, root, work, steps, bkw)}
    with mini_steps(steps):
        recs["U"] = A.mini_night(cortex, seed, root, work, w, _arm_bank(bank, mask_specs(mk, "ONES", layers)), "U",
                                 "off", log=log, bkw=bkw)
        for arm in mk["arms"]:
            recs[arm] = A.mini_night(cortex, seed, root, work, w, _arm_bank(bank, mask_specs(mk, arm, layers)), arm,
                                     "mask", log=log, bkw=bkw)
    return {"world": w, "bank": bank, "masks": mk, "recs": recs}


def summarise_seed(sr: dict, steps: int) -> dict:
    """Metrics (absolute nats) per arm + ENT-RAND mean, engagement, void reasons, bit-exact reads."""
    w, mk, recs, layers = sr["world"], sr["masks"], sr["recs"], sr["bank"]["layers"]
    u = recs["U"]
    u_draws = u["engaged"]["draws"]
    metrics, eng, void = {}, {}, {}
    for arm in ["U"] + mk["arms"]:
        a = recs[arm]
        exp = expected_kept(mk, arm, a["engaged"]["draws"], len(layers)) if a["mode"] == "mask" else None
        why = arm_void(a, a["mode"], steps, None if arm == "U" else u_draws, exp)
        if arm == "ENT":
            miss = day2_unlocated(w, mk)
            if miss:
                why.append(f"day-2 item(s) {miss} have no located entity row")
        if why:
            void[arm] = why
        m = {k: a["metrics"].get(k) for k in REPORTED}
        m["n_transfer"] = a["metrics"].get("n_transfer")
        du, da = u["_delta"], a["_delta"]
        m["cos_update_vs_U"] = float(du @ da / (du.norm() * da.norm())) if du.norm() > 0 and da.norm() > 0 else None
        m["update_norm_ratio"] = float(da.norm() / du.norm()) if du.norm() > 0 else None
        m["items"] = a["metrics"].get("items")
        metrics[arm] = m
        eng[arm] = {"mode": a["mode"], "steps_run": a["steps_run"], "n_draws": a["engaged"]["n_draws"],
                    "centred_forwards": a["engaged"]["centred_forwards"],
                    "rows_kept": a["engaged"]["rows_projected"], "rows_masked": a["engaged"].get("rows_masked"),
                    "expected": exp, "draws_equal_U": a["engaged"]["draws"] == u_draws,
                    "before_max_diff_vs_U": max((abs(a["before"][k][x] - u["before"][k][x]) for k in u["before"]
                                                 for x in u["before"][k] if abs(u["before"][k][x]) != float("inf")),
                                                default=None),
                    "void": why}
    rn = [metrics[f"RAND-{d + 1}"] for d in range(N_RAND)]
    metrics["ENT-RAND"] = {k: statistics.fmean(x[k] for x in rn) if all(x.get(k) is not None for x in rn) else None
                           for k in REPORTED}
    metrics["ENT-RAND"]["n_draws"] = len(rn)
    rv = [why for d in range(N_RAND) for why in void.get(f"RAND-{d + 1}", [])]
    if rv:
        void["ENT-RAND"] = rv
    plain = recs["PLAIN"]
    d_plain = snap_diff(plain["_snaps"][1], u["_snaps"][1])
    d_ones = snap_diff(recs["ONES"]["_snaps"][1], u["_snaps"][1])
    exact = {"U_vs_PLAIN_max_abs": d_plain, "U_equals_PLAIN": d_plain == 0.0,
             "U_first_last_loss_equal_PLAIN": ([plain["losses"][0], plain["losses"][-1]] == u["loss_first_last"]
                                               if plain["losses"] else None),
             "PLAIN_steps_run": plain["steps_run"], "ONES_vs_U_max_abs": d_ones, "ONES_equals_U": d_ones == 0.0}
    if d_ones > 0.0 and d_plain == 0.0:
        # a deterministic platform (U reproduces PLAIN exactly) on which the masked path with m = 1 is not U: the hook
        # changed more than the credit; every mask arm is then in question
        for arm in mk["arms"]:
            void.setdefault(arm, []).append(f"ONES differs from U by {d_ones:.3g} on a deterministic night")
        void.setdefault("ENT-RAND", []).append("ONES differs from U")
    eps = [{"i": n, "text": ep["text"][:90], "T": ep["T"], "told": ep["told"], "located": ep["located"],
            "unlocated": ep["unlocated"], "entity_words": {i: v["entity_word"] for i, v in ep["items"].items()},
            "ent_rows": ep["ent_rows"], "val_rows": ep["val_rows"], "rand_rows": ep["rand_rows"],
            "ent_tokens": [sr["bank"]["pipe"].decode([ep["ids"][r]]) for r in ep["ent_rows"]],
            "val_tokens": [sr["bank"]["pipe"].decode([ep["ids"][r]]) for r in ep["val_rows"]],
            "kept": ep["kept"], "masked": {a: ep["T"] - k for a, k in ep["kept"].items()}}
           for n, ep in enumerate(mk["eps"])]
    return {"metrics": metrics, "engaged": eng, "void": void, "bit_exact": exact, "episodes": eps,
            "day2": w["day2"], "siblings": {x: A.siblings(w, x) for x in w["day2"]}, "layers": layers,
            "replay_texts": len(sr["bank"]["texts"]), "unique_episodes": len(mk["eps"]),
            "told_episodes": sum(ep["told"] for ep in mk["eps"]),
            "arms": {k: {kk: vv for kk, vv in A._strip(v).items() if kk not in ("before", "after")}
                     for k, v in sr["recs"].items()}}


def run_elw(cortex, seeds, root, work, steps=STEPS_DEFAULT, log=print, bkw=None) -> dict:
    res = {"stage": "ELW-S0", "seeds": {}, "constants": {
        "steps": steps, "E1_SIB_MAX": E1_SIB_MAX, "E2_OWNQ_MIN": E2_OWNQ_MIN, "E3_OWNT_MIN": E3_OWNT_MIN,
        "E4_RAND_OWNQ_MAX": E4_RAND_OWNQ_MAX, "E4_RAND_SIB_MIN": E4_RAND_SIB_MIN, "N_RAND": N_RAND,
        "RAND_SEED_OFFSET": RAND_SEED_OFFSET, "replay_priority": "loss", "optimiser": "Adam (sleep.py's)"}}
    per_seed, voids = {}, {}
    for s in seeds:
        t0 = time.time()
        sr = run_seed(cortex, s, root, work, steps, log, bkw)
        sm = summarise_seed(sr, steps)
        sm["seconds"] = round(time.time() - t0, 1)
        res["seeds"][str(s)] = sm
        per_seed[str(s)] = {k: v for k, v in sm["metrics"].items() if k in ("U", "ENT", "ENT-RAND", "VAL")}
        for arm, why in sm["void"].items():
            voids.setdefault(arm, []).extend(f"s{s}: {x}" for x in why)
        log(f"[elw s{s}] " + "; ".join(f"{a} sib {_fmt(m.get('transfer_sib'))} q {_fmt(m.get('own_q'))} "
                                       f"t {_fmt(m.get('own_told'))}" for a, m in sm["metrics"].items()))
    pooled = {arm: A.pool_metrics(per_seed, arm) for arm in ("U", "ENT", "ENT-RAND", "VAL")}
    res["pooled"] = pooled
    res["void_arms"] = voids
    v = elw_verdict({k: x for k, x in pooled.items() if x is not None}, per_seed, voids)
    v["per_seed"] = {s: elw_verdict(per_seed[s], {s: per_seed[s]},
                                    {a: [x for x in why if x.startswith(f"s{s}:")] for a, why in voids.items()})
                     for s in per_seed}
    res["verdict"] = v
    res["engaged"] = {s: {"arms": sd["engaged"], "bit_exact": sd["bit_exact"], "told_episodes": sd["told_episodes"],
                          "unique_episodes": sd["unique_episodes"]} for s, sd in res["seeds"].items()}
    return res


# ================================================================ outputs
def _fmt(x):
    return f"{x:.4g}" if isinstance(x, float) else str(x)


def render_md(res: dict) -> str:
    v = res.get("verdict", {})
    L = [f"# ELW Step 0 (entity-locus write), {res.get('date')}",
         f"\n_report-only; cortex {res.get('model')}; device {res.get('device')}; seeds {res.get('seeds_run')}; "
         f"steps {res.get('constants', {}).get('steps')}; data root {res.get('data_root')}; commit "
         f"{res.get('code_commit')}_\n",
         f"**Verdict: {v.get('verdict')}**" + (f" ({v.get('why')})" if v.get("why") else ""),
         "\nPer seed: " + ", ".join(f"s{s} {x.get('verdict')}" for s, x in (v.get("per_seed") or {}).items()),
         "\n## Rules (fixed before data)\n"]
    L += [f"- {k}: {t}" for k, t in v.get("rules", {}).items()]
    L.append(f"\nChecks (pooled): {json.dumps(v.get('checks'))}; ENT-RAND OWN-Q / ENT {_fmt(v.get('rand_own_q_vs_ent'))}, "
             f"ENT-RAND TRANSFER-SIB / U {_fmt(v.get('rand_sib_vs_u'))}; reversal {v.get('reversal')}")
    if v.get("val_diagnostic"):
        L.append(f"\nVAL diagnostic (report only): {json.dumps(v['val_diagnostic'])}")
    L += ["\n## Absolute gains (nats, dlog p after - before) and ratios vs U\n",
          "| seed | arm | OWN-T | OWN-Q | TRANSFER-SIB | TRANSFER-ID | TRANSFER | OWN-T/U | OWN-Q/U | SIB/U | "
          "cos(dW, dW_U) | norm/U |", "|---" * 12 + "|"]
    rows = [(s, sd["metrics"]) for s, sd in res["seeds"].items()] + [("pooled", res.get("pooled") or {})]
    for s, ms in rows:
        u = ms.get("U") or {}
        for arm, m in ms.items():
            if m is None:
                continue
            r = _ratios(m, u)
            L.append(f"| {s} | {arm} | {_fmt(m.get('own_told'))} | {_fmt(m.get('own_q'))} | "
                     f"{_fmt(m.get('transfer_sib'))} | {_fmt(m.get('transfer_id'))} | {_fmt(m.get('transfer'))} | "
                     f"{_fmt(r['own_told'])} | {_fmt(r['own_q'])} | {_fmt(r['transfer_sib'])} | "
                     f"{_fmt(m.get('cos_update_vs_U'))} | {_fmt(m.get('update_norm_ratio'))} |")
    L.append(f"\nVOID arms (engagement): {json.dumps(res.get('void_arms') or {})}")
    L.append("\n## Engagement\n")
    for s, sd in res["seeds"].items():
        L.append(f"s{s}: bit-exact {json.dumps(sd['bit_exact'])}; told episodes {sd['told_episodes']} of "
                 f"{sd['unique_episodes']} unique ({sd['replay_texts']} replay texts); layers {sd['layers']}\n")
        L += ["| arm | mode | steps | draws | masked fwds | kept rows k/v | masked rows k/v | expected kept/masked | "
              "draws = U |", "|---" * 9 + "|"]
        for arm, e in sd["engaged"].items():
            rk, rm = e.get("rows_kept") or {}, e.get("rows_masked") or {}
            L.append(f"| {arm} | {e['mode']} | {e['steps_run']} | {e['n_draws']} | {e['centred_forwards']} | "
                     f"{rk.get('k')}/{rk.get('v')} | {rm.get('k')}/{rm.get('v')} | "
                     f"{(e.get('expected') or {}).get('kept')}/{(e.get('expected') or {}).get('masked')} | "
                     f"{e['draws_equal_U']} |")
        L += ["\n| ep | T | told | located (entity word) | ENT rows (tokens) | VAL rows (tokens) | RAND rows | "
              "kept per arm |", "|---" * 8 + "|"]
        for ep in sd["episodes"]:
            if not ep["told"] and not ep["unlocated"]:
                continue
            loc = ", ".join(f"{i} ({ep['entity_words'].get(i)})" for i in ep["located"])
            L.append(f"| {ep['i']} | {ep['T']} | {ep['told']} | {loc}"
                     f"{' unlocated ' + str(ep['unlocated']) if ep['unlocated'] else ''} | "
                     f"{ep['ent_rows']} {ep['ent_tokens']!r} | {ep['val_rows']} {ep['val_tokens']!r} | "
                     f"{ep['rand_rows']} | {json.dumps(ep['kept'])} |")
        L.append("")
    return "\n".join(L) + "\n"


def write_out(res: dict, out_dir: str, name: str = "elw_s0") -> str:
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, name)
    with open(base + ".json", "w") as fh:
        json.dump(res, fh, indent=1, default=lambda o: o.tolist() if torch.is_tensor(o) else str(o))
    with open(base + ".md", "w") as fh:
        fh.write(render_md(res))
    return base


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="ELW Step 0: entity-locus credit mini-night (report-only)")
    ap.add_argument("--seeds", nargs="+", default=["42", "43"], help="e.g. --seeds 42 43 (or 42,43)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cuda-precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--data-root", default=None, help="brain_data root (default: the worktree's, else the main checkout's)")
    ap.add_argument("--out", default=OUT_DEFAULT, help="output directory")
    ap.add_argument("--work", default=WORK_DEFAULT, help="disk scratch for home copies (not /tmp, never a saved home)")
    ap.add_argument("--steps", type=int, default=STEPS_DEFAULT, help="sleep() steps per mini-night")
    ap.add_argument("--brain-kw", default=None, help="JSON dict of extra Brain(...) args for every copy (tests / smoke)")
    a = ap.parse_args(argv)
    a.seeds = [int(x) for s in a.seeds for x in str(s).split(",") if x.strip()]
    a.brain_kw = json.loads(a.brain_kw) if a.brain_kw else None
    if a.steps < 1:
        ap.error("--steps must be >= 1")
    return a


def main(argv=None, cortex=None, log=print):
    a = parse_args(argv)
    root = A.resolve_data_root(a.data_root)
    work = os.path.abspath(a.work)
    for s in a.seeds:
        A.check_disjoint(os.path.join(root, A.PRE_FMT.format(seed=s)), work)
    t0 = time.time()
    if cortex is None:
        from brain.cortex import Cortex, resolve_model
        cortex = Cortex(model_path=resolve_model(a.model), device=a.device, cuda_precision=a.cuda_precision)
    load_s = round(time.time() - t0, 1)
    try:
        res = run_elw(cortex, a.seeds, root, work, a.steps, log, a.brain_kw)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    res = A._header(res, a, root, load_s)
    res["record"] = RECORD
    p = write_out(res, a.out)
    log(f"ELW-S0: {res['verdict']['verdict']} -> {p}.json")
    return res["verdict"]["verdict"]


if __name__ == "__main__":
    main()
