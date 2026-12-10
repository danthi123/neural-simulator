# Capability: Lifelong learning
# Record: brain/research/2026-12-09-silent-synapse-refill-step0-prereg.md (spec _scratch/savings_design_synthesis.md, SSR-2x2)
# Expected-fail: STOP (G0) if blocks 2-4 shift block 1's inputs (prerequisite (c) stable inputs missing); K5 if the refill is
#   non-selective (prerequisite (b) sparse allocation missing). Both are verdicts on this METHOD, not on savings.
"""SSR-2x2, silent-synapse refill, Step 0. Brain(synapse_blocks="night") freezes every night's slow synapses into a block
with per-unit expression gains; the runner (never Brain) holds night-1's block at gain 0 from the start of day 2 through
night 4 (the forgetting stand-in), then asks whether the brain's own night-5 replay gradient re-expresses it.

Lines per dev seed (7, 8), each a brain home under <dir>/homes:
  trunk   day 1 greeting + A' (16) + B' (4), twice each; night 1 (300 steps) freezes block 1. Day 2 start: A' marked silent
          (32 episodes), block 1 held at 0. Days 2-4 fillers twice (day 4 + C twice); nights 2-4 (240) freeze blocks 2-4.
  donor   day 1 greeting + 20 donor items twice; night 1 (300 steps); block 1 exported with its sha256. No read.
  G0      oracle (A' with g1 forced to 1 on a copy) vs the night-4 read, both seeds, before any day 5. Fail = STOP.
  day 5   A-script (greeting + A1 + D once) and E-script (greeting + E + D once), each lived ONCE on a trunk copy with
          block 1 held; branched into T (release g1), X (remove block 1), F (norm-matched donor block, gains 0, released)
          and N (release), X0 (remove). Night 5 (240 steps) per arm with a probe-able snapshot at s=80.

    python -m brain.experiments.silent_blocks_step0 plan    --dir D --seed 7
    python -m brain.experiments.silent_blocks_step0 day     --dir D --seed 7 --line trunk|donor --n 1..4
    python -m brain.experiments.silent_blocks_step0 night   --dir D --seed 7 --line trunk|donor --n 1..4
    python -m brain.experiments.silent_blocks_step0 probe   --dir D --seed 7 --line trunk --n 1|4 [--oracle]
    python -m brain.experiments.silent_blocks_step0 gate    --dir D
    python -m brain.experiments.silent_blocks_step0 branch5 --dir D --seed 7
    python -m brain.experiments.silent_blocks_step0 night   --dir D --seed 7 --line T|X|F|N|X0 --n 5 --snap 80
    python -m brain.experiments.silent_blocks_step0 probe   --dir D --seed 7 --line T|X|F|N|X0 --n 5 [--snap 80]
    python -m brain.experiments.silent_blocks_step0 read    --dir D [--json out.json]

Every mutating stage works on a copy of the home and swaps it in when done (silent_step0._mutate). --smoke (0.1B CPU
plumbing): small sets, 6/4 night steps; every output is marked smoke and the reader VOIDs it; the gate never stops a smoke.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
import time

from brain.experiments import silent_step0 as S

SEEDS = S.DEV_SEEDS
CLASSES = S.CLASSES
SIZES = {"Ap": 16, "A1": 8, "Bp": 4, "C": 8, "D": 8, "E": 8, "fill": 8, "floor": 16, "donor": 20}
STEPS_N1, STEPS, SNAP = 300, 240, 80   # night 1 = 240 x 20/16 (per-fact draws equal to Step 0's night 1)
SMOKE_SIZES = {"Ap": 4, "A1": 2, "Bp": 2, "C": 2, "D": 2, "E": 2, "fill": 2, "floor": 4, "donor": 4}
SMOKE_STEPS = (6, 4)
SMOKE_SNAP = 1   # the smoke's night-5 snapshot step (a 4-step night); the launcher passes --snap 1 under SMOKE=1
SMOKE: dict = {}
ARMS = ("T", "X", "F", "N", "X0")
A_ARMS, E_ARMS = ("T", "X", "F"), ("N", "X0")
# Block treatment at branch5 and per-arm Brain switches at night 5. The registered values below leave every SSR stage
# unchanged; brain/experiments/recog_blocks_step0.py (RGR) extends them in its own process.
RELEASED_ARMS, REMOVED_ARMS = ("T", "N"), ("X", "X0")   # every other arm gets the donor block
KL_ARMS = ("T", "X")
NIGHT_KW: dict = {}   # arm -> extra Brain kwargs for its night 5 (none for the SSR arms)
FOIL_MIN = 0   # SSR: no filter (its plans are registered); RGR: S.N_FOILS (the ab17 defect, SSR Result 12-10)
TRUNK_READS = {1: ("Ap", "Bp"), 4: ("Ap", "Bp", "C")}
ORACLE_SETS = ("Ap",)
EPS = 1e-9
GRAD_GROUPS = ("A1", "Bp", "identity", "other")   # + keep; the per-term gradient on g1 (report only)
REF_STEP0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "silent_step0")


def _sizes() -> dict:
    return SMOKE_SIZES if SMOKE else SIZES


def _steps(n: int) -> int:
    a, b = SMOKE_STEPS if SMOKE else (STEPS_N1, STEPS)
    return a if n == 1 else b


def _snap() -> int:
    """The snapshot step whose files the reader expects: SNAP (80), or SMOKE_SNAP under --smoke (a smoke read is VOID
    anyway; this only lets it reach every arm line)."""
    return SMOKE_SNAP if SMOKE else SNAP


def arm_sets(arm: str) -> tuple:
    return ("A1", "A2", "D", "Bp", "C") + (("E",) if arm in E_ARMS else ())


def trace_points(steps: int) -> tuple:
    """g1 trajectory steps (0/40/80/160 of 240, then the end) and the three per-term gradient steps (0/80/160)."""
    return (sorted({0, steps // 6, steps // 3, 2 * steps // 3}), sorted({0, steps // 3, 2 * steps // 3}))


# ---------------------------------------------------------------- paths
_p, _dump, _load, _need = S._p, S._dump, S._load, S._need


def _home(d, line, seed):
    return S._home(d, line, seed)


def _snap_home(d, line, seed, snap):
    return _home(d, line, seed) + f".snap{snap}"


def _out(d, kind, line, seed, n):
    return S._out(d, kind, line, seed, n)


def _donor_file(d, seed):
    return _p(d, f"donor_block_{seed}.pt")


# ---------------------------------------------------------------- plan (pure, per seed)
def make_plan(seed: int, sizes: dict | None = None) -> dict:
    """A' (A1/A2 split later), B', C, D, E, fillers for days 2-4, the never-told floor (existing quota code) and the donor
    set, all from the v1 TEST bank (AB/F, key-disjoint), Random("blocks0:{seed}"). Counts and disjointness asserted."""
    from brain.eval import life_age_ladder as LA
    sz = sizes or SIZES
    bank = S._bank()
    ids = sorted(i for i, it in bank.ALL.items() if it.cls in CLASSES and it.telling and not it.dup_of)
    if FOIL_MIN:   # RGR only (SSR: 0, no filter): drop items with fewer same-slot foils than the log-odds read needs
        slot_n: dict = {}
        for it in bank.ALL.values():
            if it.telling and it.cls in CLASSES:
                slot_n[it.slot] = slot_n.get(it.slot, 0) + 1
        ids = [i for i in ids if slot_n[bank.ALL[i].slot] - 1 >= FOIL_MIN]
    rng = random.Random(f"blocks0:{seed}")
    rng.shuffle(ids)
    keys: set = set()
    chosen = []
    for i in ids:
        k = {x.lower() for x in bank.ALL[i].keys}
        if k & keys:
            continue
        keys |= k
        chosen.append(i)
    told = [("Ap", sz["Ap"]), ("Bp", sz["Bp"]), ("C", sz["C"]), ("D", sz["D"]), ("E", sz["E"])]
    need = sum(n for _, n in told) + 3 * sz["fill"]
    if len(chosen) < need + sz["floor"] + sz["donor"]:
        raise ValueError(f"bank too small: {len(chosen)} items for {need} told + {sz['floor']} floor + {sz['donor']} donor")
    sets, k0 = {}, 0
    for name, n in told:
        sets[name] = chosen[k0:k0 + n]
        k0 += n
    fill = {}
    for d in (2, 3, 4):
        fill[str(d)] = chosen[k0:k0 + sz["fill"]]
        k0 += sz["fill"]
    rest = chosen[k0:]
    by_slot: dict = {}
    for i in rest:
        by_slot.setdefault(bank.ALL[i].slot, []).append(i)
    counts: dict = {}
    for i in sets["Ap"] + sets["Bp"]:
        counts[bank.ALL[i].slot] = counts.get(bank.ALL[i].slot, 0) + 1
    q = LA._quotas(counts, {s: len(v) for s, v in by_slot.items()}, total=sz["floor"],
                   floor=min(LA.NEVER_MIN, max(1, sz["floor"] // max(len(counts), 1))))
    frng = random.Random(f"blocks0-floor:{seed}")
    floor = []
    for s in sorted(q):
        floor += frng.sample(sorted(by_slot[s]), q[s])
    donor = [i for i in rest if i not in set(floor)][:sz["donor"]]
    plan = {"seed": seed, "bank": "test", "bank_sha256": hashlib.sha256(open(bank.__file__, "rb").read()).hexdigest(),
            "sizes": dict(sz), **sets, "fill": fill, "floor": sorted(floor), "floor_quotas": q, "donor": donor}
    plan["checks"] = plan_checks(plan)
    if plan["checks"]["problems"]:
        raise ValueError(f"plan {seed}: {plan['checks']['problems']}")
    return plan


def _all_fill(plan) -> list:
    return [i for d in ("2", "3", "4") for i in plan["fill"][d]]


def plan_checks(plan) -> dict:
    """Set sizes (against plan["sizes"]) and disjointness; the donor set disjoint from every set. -> {problems, ...}."""
    sz = plan["sizes"]
    probs = []
    for s in ("Ap", "Bp", "C", "D", "E", "floor", "donor"):
        if len(plan[s]) != sz[s]:
            probs.append(f"|{s}| = {len(plan[s])}, want {sz[s]}")
    for d in ("2", "3", "4"):
        if len(plan["fill"][d]) != sz["fill"]:
            probs.append(f"|fill day {d}| = {len(plan['fill'][d])}, want {sz['fill']}")
    groups = {s: set(plan[s]) for s in ("Ap", "Bp", "C", "D", "E", "floor")}
    groups["fill"] = set(_all_fill(plan))
    names = sorted(groups)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            if groups[names[a]] & groups[names[b]]:
                probs.append(f"{names[a]} and {names[b]} intersect")
    donor_hits = sorted(set(plan["donor"]) & set().union(*groups.values()))
    if donor_hits:
        probs.append(f"donor set intersects the sets: {donor_hits}")
    return {"problems": probs, "donor_disjoint": not donor_hits, "n_used": sum(len(v) for v in groups.values()),
            "n_donor": len(plan["donor"])}


def split_A(plan: dict, n1_rows: list, seed: int) -> dict:
    """A1 (re-told) / A2 (never re-told), stratified on per-item night-1 strict correctness, seeded: the encoded items
    then the rest, each shuffled, alternately assigned from a seeded start. |A1| = |A2| = |A'| / 2; encoded counts differ
    by at most one."""
    ok = {r["item"]: bool(r["ok"]) for r in n1_rows if r["set"] == "Ap"}
    rng = random.Random(f"blocks0-split:{seed}")
    enc = [i for i in plan["Ap"] if ok.get(i)]
    une = [i for i in plan["Ap"] if not ok.get(i)]
    rng.shuffle(enc)
    rng.shuffle(une)
    start = rng.randrange(2)
    seq = enc + une
    a1 = sorted(i for k, i in enumerate(seq) if (k + start) % 2 == 0)
    a2 = sorted(i for k, i in enumerate(seq) if (k + start) % 2 == 1)
    return {"seed": seed, "A1": a1, "A2": a2, "encoded_n1": sorted(enc),
            "encoded_in_A1": sum(i in enc for i in a1), "encoded_in_A2": sum(i in enc for i in a2)}


def _plan(d, seed) -> dict:
    path = _p(d, f"plan_{seed}.json")
    plan = make_plan(seed, _sizes())
    plan["smoke"] = bool(SMOKE)
    if os.path.exists(path):
        old = _load(path)
        drop = ("floor_quotas", "checks")
        if {k: v for k, v in old.items() if k not in drop} != json.loads(json.dumps(
                {k: v for k, v in plan.items() if k not in drop})):
            raise SystemExit(f"{path} differs from this run's plan (smoke vs full, or the bank changed)")
    else:
        _dump(path, plan)
    return plan


def _split(d, seed, plan) -> dict:
    path = _p(d, f"split_{seed}.json")
    _need(_out(d, "probe", "trunk", seed, 1))
    sp = split_A(plan, _load(_out(d, "probe", "trunk", seed, 1))["rows"], seed)
    sp["smoke"] = bool(SMOKE)
    if os.path.exists(path):
        if _load(path) != json.loads(json.dumps(sp)):
            raise SystemExit(f"{path} differs from the split recomputed from the night-1 read")
    else:
        _dump(path, sp)
    return sp


# ---------------------------------------------------------------- scripts and accounting
def day_items(plan: dict, line: str, n: int, split: dict | None = None) -> list:
    """[(item, times)] of a day: trunk 1 A'+B' twice; donor 1 donor twice; trunk 2-3 fillers twice, 4 + C twice;
    day 5 "A" = A1 + D once, "E" = E + D once."""
    if line == "donor":
        if n != 1:
            raise ValueError("the donor line lives day 1 only")
        return [(i, 2) for i in plan["donor"]]
    if n == 1:
        return [(i, 2) for i in plan["Ap"] + plan["Bp"]]
    if n in (2, 3):
        return [(i, 2) for i in plan["fill"][str(n)]]
    if n == 4:
        return [(i, 2) for i in plan["fill"]["4"] + plan["C"]]
    if n == 5:
        first = split["A1"] if line == "A" else plan["E"]
        return [(i, 1) for i in first + plan["D"]]
    raise ValueError(n)


def day_turns(plan, seed, line, n, bank, split=None) -> list:
    """One greeting, then every telling in a seeded shuffle (Random(seed * 1000 + n); the two day-5 scripts share it, so
    they share the greeting)."""
    r = random.Random(seed * 1000 + n)
    tells = [{"kind": "tell", "item": i, "text": bank.ALL[i].telling} for i, k in day_items(plan, line, n, split)
             for _ in range(k)]
    greet = bank.GREETINGS[r.randrange(len(bank.GREETINGS))]
    r.shuffle(tells)
    return [{"kind": "greet", "item": None, "text": greet}] + tells


def heads_of(plan, bank, split=None) -> dict:
    """{"User: <telling>": (set, item)}; A' items are A1 / A2 once the split exists."""
    out = {}
    a_of = {}
    if split:
        a_of.update({i: "A1" for i in split["A1"]})
        a_of.update({i: "A2" for i in split["A2"]})
    for s in ("Ap", "Bp", "C", "D", "E", "donor"):
        for i in plan[s]:
            out[f"User: {bank.ALL[i].telling}".strip()] = (a_of.get(i, s) if s == "Ap" else s, i)
    for i in _all_fill(plan):
        out[f"User: {bank.ALL[i].telling}".strip()] = ("F", i)
    return out


SET_NAMES = ("Ap", "A1", "A2", "Bp", "C", "D", "E", "F", "donor", "identity", "other")


def tag_episode(e, heads) -> tuple:
    if e.permanent:
        return ("identity", None)
    if e.source == "self":
        return ("other", None)
    return heads.get(S._head(e), ("other", None))


def composition(eps, heads) -> dict:
    out = {k: 0 for k in SET_NAMES}
    for e in eps:
        out[tag_episode(e, heads)[0]] += 1
    if any(v in ("A1", "A2") for v, _ in heads.values()):
        out["Ap"] = out["A1"] + out["A2"]
    return out


def _key_pats(items, bank) -> list:
    keys = sorted({k.lower() for i in items for k in bank.ALL[i].keys})
    return [re.compile(r"\b" + re.escape(k) + r"\b") for k in keys]


def ap_key_carriers(eps, plan, heads, bank) -> int:
    """Content check on a night's replay list: episodes that are not A′ tellings and not permanent but whose text holds
    an A′ key (an A′ fact carried under another head, e.g. a day-2-4 reply that restated a recalled silent A′ episode)."""
    pats = _key_pats(plan["Ap"], bank)
    return sum(1 for e in eps if not e.permanent and tag_episode(e, heads)[0] not in ("Ap", "A1", "A2")
               and any(p.search(e.text.lower()) for p in pats))


def ledger(plan, split, line, bank) -> dict:
    """life-style ledger of one line (told days) for the floor's slot_false."""
    told = {i: [1] for i in plan["Ap"] + plan["Bp"]}
    for d in ("2", "3", "4"):
        told.update({i: [int(d)] for i in plan["fill"][d]})
    told.update({i: [4] for i in plan["C"]})
    if line in ARMS:
        told.update({i: [5] for i in plan["D"]})
        if line in A_ARMS:
            told.update({i: [1, 5] for i in split["A1"]})
        else:
            told.update({i: [5] for i in plan["E"]})
    if line == "donor":
        told = {i: [1] for i in plan["donor"]}
    return {i: {"cls": bank.ALL[i].cls, "told_days": t, "keys": list(bank.ALL[i].keys), "telling": bank.ALL[i].telling,
                "variant": None, "dup_of": None} for i, t in told.items()}


def _meta(cortex) -> dict:
    return {"model": getattr(cortex, "model_name", None), "host": __import__("socket").gethostname(),
            "smoke": bool(SMOKE)}


def _brain(home, cortex, seed, **kw):
    from brain.brain import Brain
    return Brain(home, cortex=cortex, sleep_on_restart=False, lock=True, sleep_seed=seed, sleep_steps=_steps(2),
                 synapse_blocks="night", **kw)


def _block_brief(rep: list) -> list:
    """blocks_report without the per-layer tables (for stage summaries)."""
    return [{k: v for k, v in b.items() if k not in ("gain_per_layer", "norm_per_layer")} for b in rep]


def _sha_obj(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- night instrument (eval only; no RNG, no update)
def reconstruct_draws(episodes, generic, steps, seed) -> list:
    """The draws the documented sleep.py process makes (rng = Random(seed); per step rng.choices over the episode
    weights, then rng.randrange(len(generic))). [(i_ep, j)]."""
    w = [max(e[1], 1e-3) for e in episodes]
    rng = random.Random(seed)
    seq = []
    for _ in range(steps):
        i = rng.choices(range(len(episodes)), weights=w)[0]
        j = rng.randrange(len(generic))
        seq.append((i, j))
    return seq


def draw_record(episodes, generic, steps, seed, tag_of, seq=None) -> dict:
    """The night's replay draws. seq: the (i_ep, j) pairs sleep() actually drew (observed through the trace path's
    "draws" list); None = reconstructed (reconstruct_draws). -> list hash (texts and weights), keep-text hash, draw hash
    (list, keep texts and the drawn index pairs), draws per set and per item; "observed" says which."""
    w = [max(e[1], 1e-3) for e in episodes]
    observed = seq is not None
    seq = [tuple(int(x) for x in q) for q in seq] if observed else reconstruct_draws(episodes, generic, steps, seed)
    lst = [[e[0], repr(float(e[1]))] for e in episodes]
    list_hash = _sha_obj(lst)
    generic_hash = _sha_obj([g if isinstance(g, str) else [g[0], [int(x) for x in g[1]]] for g in generic])
    per_set, per_item = {}, {}
    for i, _ in seq:
        s, it = tag_of.get(episodes[i][0], ("other", None))
        per_set[s] = per_set.get(s, 0) + 1
        if it is not None:
            per_item[it] = per_item.get(it, 0) + 1
    W = sum(w)
    exp_item = {}
    for (t, _), wi in zip(episodes, w):
        s, it = tag_of.get(t, ("other", None))
        if it is not None:
            exp_item[it] = exp_item.get(it, 0.0) + steps * wi / W
    return {"n_episodes": len(episodes), "n_generic": len(generic), "steps": steps, "seed": seed, "observed": observed,
            "list_hash": list_hash, "generic_hash": generic_hash,
            "draw_hash": _sha_obj([list_hash, generic_hash, [list(q) for q in seq]]),
            "per_set": per_set, "per_item": per_item,
            "expected_per_item": {k: round(v, 4) for k, v in exp_item.items()}}


def g1_block(plastic):
    """The released block (trainable gains): block 1 on T and N, the donor block on F; None on X, X0 and the trunk."""
    tr = [k for k, b in enumerate(plastic.blocks) if b.trainable]
    return tr[0] if tr else None


def g1_stats(plastic) -> dict | None:
    k = g1_block(plastic)
    if k is None:
        return None
    import torch
    b = plastic.blocks[k]
    with torch.no_grad():
        allg = torch.cat([g.detach().float().reshape(-1) for g in b.gains()])
        per = {s: {"k": [float(b.gk[s].mean()), float(b.gk[s].min()), float(b.gk[s].max())],
                   "v": [float(b.gv[s].mean()), float(b.gv[s].min()), float(b.gv[s].max())]} for s in b.layers}
    return {"block": k, "label": b.label, "mean": float(allg.mean()), "min": float(allg.min()), "max": float(allg.max()),
            "per_layer": per}


def per_term_grad(plastic, base, episodes, generic, kl_weight, tag_of) -> dict | None:
    """d loss / d g1 split by term: the expected replay term of each group (sum over its episodes of w_i / W * grad CE_i)
    and the keep term (kl_weight * mean KL over the keep texts, the expectation of the uniform keep draw).
    torch.autograd.grad only: .grad, the parameters and every RNG are untouched. Report only."""
    import torch
    import torch.nn.functional as F
    from brain.sleep import _ids
    k = g1_block(plastic)
    if k is None:
        return None
    gains = plastic.blocks[k].gains()
    c = plastic.cortex
    w = [max(e[1], 1e-3) for e in episodes]
    W = sum(w)
    out = {}
    with torch.enable_grad():
        acc: dict = {}
        for (text, _), wi in zip(episodes, w):
            grp = tag_of.get(text, ("other", None))[0]
            if grp not in GRAD_GROUPS:
                continue
            ids = _ids(c, text)
            logits, _ = plastic(ids, base)
            ce = F.cross_entropy(logits[:-1], torch.tensor(ids[1:], device=logits.device)) * (wi / W)
            gr = torch.autograd.grad(ce, gains, allow_unused=True)
            gr = [torch.zeros_like(g) if x is None else x.detach() for x, g in zip(gr, gains)]
            acc[grp] = gr if grp not in acc else [a + b for a, b in zip(acc[grp], gr)]
        was = plastic.enabled
        kls = []
        for g in generic:
            ids = _ids(c, g if isinstance(g, str) else g[0])
            plastic.enabled = False
            with torch.no_grad():
                ref = F.log_softmax(plastic(ids, base)[0], -1)
            plastic.enabled = True
            kls.append(F.kl_div(F.log_softmax(plastic(ids, base)[0], -1), ref, log_target=True, reduction="batchmean"))
        plastic.enabled = was
        if kls:
            keep = kl_weight * sum(kls) / len(kls)
            gr = torch.autograd.grad(keep, gains, allow_unused=True)
            acc["keep"] = [torch.zeros_like(g) if x is None else x.detach() for x, g in zip(gr, gains)]
    for grp, gr in acc.items():
        flat = torch.cat([x.float().reshape(-1) for x in gr])
        # sum < 0: the term pushes the gains up (a descent step moves against the gradient)
        out[grp] = {"sum": float(flat.sum()), "l2": float(flat.norm()), "n_pos": int((flat > 0).sum()),
                    "n_neg": int((flat < 0).sum())}
    return out


class NightInstrument:
    """Wraps brain.sleep.sleep for one night (patched into brain.brain as replay_into_cortex): records the draws sleep()
    actually makes (the trace path's "draws" list) and checks them against the reconstruction, passes sleep's own
    read-only trace hook to log g1 at the trajectory steps, the per-term gradient at three steps
    and a state_dict snapshot at `snap`. The training is unchanged (the trace path draws no RNG and does not update)."""

    def __init__(self, tag_of: dict, snap: int | None):
        self.tag_of, self.snap_at = tag_of, snap
        self.rec: dict = {}
        self.snap_state = None
        self.snap_blocks = None

    def __call__(self, plastic, base_state, episodes, generic, *, steps, seed, trace=None, **kw):
        from brain.sleep import sleep as real
        if trace is not None:
            raise RuntimeError("NightInstrument: Brain(sleep_trace) must be off")
        traj, gsteps = trace_points(steps)
        at = sorted(set(traj) | set(gsteps) | ({self.snap_at} if self.snap_at is not None else set()))
        at = [k for k in at if k < steps]
        order = iter(at + [steps])
        kl_w = kw.get("kl_weight", 1.0)

        def fn():
            k = next(order)
            pt = {"g1": g1_stats(plastic)}
            if k in gsteps and k < steps:
                pt["grad"] = per_term_grad(plastic, base_state, episodes, generic, kl_w, self.tag_of)
            if k == self.snap_at:
                self.snap_state = {n: v.detach().cpu().clone() for n, v in plastic.state_dict().items()}
                self.snap_blocks = plastic.blocks_state()
            return pt
        out: dict = {"draws": []}   # sleep() appends every step's actual (i_ep, j) here (trace path, no RNG)
        losses = real(plastic, base_state, episodes, generic, steps=steps, seed=seed, trace=(at, fn, out), **kw)
        if len(out["draws"]) != steps:
            raise RuntimeError(f"NightInstrument: observed {len(out['draws'])} draws for {steps} steps")
        self.rec["draws"] = draw_record(episodes, generic, steps, seed, self.tag_of, seq=out["draws"])
        self.rec["draws"]["reconstructed_match"] = (
            [tuple(q) for q in out["draws"]] == reconstruct_draws(episodes, generic, steps, seed))
        self.rec["trace"] = out.get("points", [])
        upd = out.get("upd", [])
        self.rec["upd_norm"] = {"first": upd[0] if upd else None, "last": upd[-1] if upd else None, "n": len(upd)}
        return losses


def _sleep_instrumented(b, steps, inst):
    import brain.brain as BB
    real = BB.replay_into_cortex
    BB.replay_into_cortex = inst
    try:
        return b.sleep(steps=steps)
    finally:
        BB.replay_into_cortex = real


# ---------------------------------------------------------------- stages
def day(d, seed, line, n, cortex):
    from brain.eval import life as L
    bank = S._bank()
    plan = _plan(d, seed)
    if line not in ("trunk", "donor") or (line == "donor" and n != 1) or not 1 <= n <= 4:
        raise SystemExit("day: trunk days 1-4, donor day 1 (day 5 is the branch5 stage)")
    if n > 1:
        _need(_out(d, "night", line, seed, n - 1))
    heads = heads_of(plan, bank)
    t0 = time.time()

    def live(work):
        sim = S._clock(L.day_start(n))
        L._reseed(seed, n)
        b = _brain(work, cortex, seed)
        rec = {"line": line, "seed": seed, "n": n}
        try:
            if n > 1:
                assert not b.pending(), "a day must start from a slept home"
            if line == "trunk" and n == 2:   # the Step-0 forgetting stand-in, before any filler
                rec["silenced"] = S.mark_silent(b, {"A": plan["Ap"]}, bank)
                p = b.cortex.plastic
                if p is None or len(p.blocks) != 1 or p.blocks[0].label != "night1":
                    raise RuntimeError("day 2: the trunk must hold exactly block 1 (night1)")
                p.hold_block(0)
                b._adapters_dirty = True
                b.cortex.refresh()
                rec["held"] = _block_brief(p.blocks_report())
            rows = []
            for t in day_turns(plan, seed, line, n, bank):
                reply, info = b.hear(t["text"])
                rows.append({**t, "brain": reply, "recalled": info.get("recalled"), "stored": info.get("stored")})
            b.save()
            eps = b.hippocampus.episodes
            rec.update(rows=rows, store=len(eps), n_silent=sum(e.silent for e in eps),
                       composition=composition(eps, heads), t_end=sim.now())
        finally:
            b.release()
            S._unclock()
        return rec
    rec = S._mutate(d, line, seed, f"day{n}", live, new=(n == 1))
    rec.update(_meta(cortex), seconds=round(time.time() - t0, 1))
    _dump(_out(d, "day", line, seed, n), rec)
    print(f"day {line} s{seed} n{n}: {len(rec['rows'])} turns, store {rec['store']}, silent {rec['n_silent']}, "
          f"{rec['seconds']}s", flush=True)


def night(d, seed, line, n, cortex, snap=None):
    from brain.brain import GAIN_LR
    from brain.eval import life as L
    from brain.eval.life_langguard import measure
    bank = S._bank()
    plan = _plan(d, seed)
    if line in ARMS:
        if n != 5:
            raise SystemExit("an arm sleeps night 5 only")
        _need(_out(d, "branch5", "all", seed, 5))
    elif line in ("trunk", "donor") and (n <= 4 if line == "trunk" else n == 1):
        _need(_out(d, "day", line, seed, n))
    else:
        raise SystemExit(f"no night {n} on line {line}")
    split = _load(_p(d, f"split_{seed}.json")) if line in ARMS else None
    heads = heads_of(plan, bank, split)
    steps = _steps(n)
    t0 = time.time()

    def sleep(work):
        S._clock(L.day_start(n) + L.STEP_HOURS * 3600)
        b = _brain(work, cortex, seed, **NIGHT_KW.get(line, {}))
        sh = _snap_home(d, line, seed, snap) if snap is not None else None
        try:
            assert b.pending(), "a night needs a lived day"
            assert b.meta.get("sleeps", 0) == n - 1, f"night {n} on a home that slept {b.meta.get('sleeps')} nights"
            night_eps = b._night_episodes()
            tag_of = {f"{e.text}\n\n": tag_episode(e, heads) for e in night_eps}
            p0 = b.cortex.plastic
            rec = {"line": line, "seed": seed, "n": n, "store": len(b.hippocampus.episodes),
                   "n_silent": sum(e.silent for e in b.hippocampus.episodes), "n_replayed": len(night_eps),
                   "replayed": composition(night_eps, heads),
                   "ap_key_carriers": ap_key_carriers(night_eps, plan, heads, bank),
                   "silent_by_set": composition([e for e in b.hippocampus.episodes if e.silent], heads),
                   "blocks_before": p0.blocks_report() if p0 is not None else []}
            inst = NightInstrument(tag_of, snap)
            ts = time.time()
            losses = _sleep_instrumented(b, steps, inst)
            rec["sleep_seconds"] = round(time.time() - ts, 1)
            if b.last_block_recog_record is not None:   # RGR arms only (the key is absent on every SSR record)
                rec["block_recog"] = b.last_block_recog_record
            p = b.cortex.plastic
            if line in KL_ARMS:
                rec["kl_heldout"] = measure(b.cortex, [s.float() for s in b.base])["kl"]
            b.save()
            rec.update(steps=len(losses), snap=snap, sleeps=b.meta["sleeps"], sleep_cfg=dict(b.sleep_cfg),
                       rank=b.adapter_rank, gain_lr=GAIN_LR,
                       fresh_adapter_norm=round(p.adapter_norm(), 4),   # trainable factors only (B = 0 after the
                       # freeze); the learned content is in blocks_after[*].norm_total
                       loss_first=losses[0] if losses else None, loss_last=losses[-1] if losses else None,
                       blocks_after=p.blocks_report(), **inst.rec)
            if n == 1:   # per-fact draws logged against Step 0's night 1 (report)
                ref = os.path.join(REF_STEP0, f"night_trunk_{seed}_1.json")
                if os.path.exists(ref):
                    r0 = _load(ref)
                    rec["step0_night1_ref"] = {"steps": r0.get("steps"), "n_replayed": r0.get("n_replayed"),
                                               "per_fact_expected_equal_weights": round(r0["steps"] * 2 / r0["n_replayed"], 4)}
                pi = inst.rec["draws"]["per_item"]
                rec["per_fact_draws_mean"] = round(sum(pi.values()) / max(len(pi), 1), 4)
            if line == "donor":
                blk = p.blocks[0]
                tmp = _donor_file(d, seed) + ".tmp"
                import torch
                torch.save({"seed": seed, "label": blk.label, "factor_sha": blk.factor_sha(),
                            "factors": p.block_factors(0), "smoke": bool(SMOKE)}, tmp)
                os.replace(tmp, _donor_file(d, seed))
                rec["donor_export"] = {"file": os.path.basename(_donor_file(d, seed)), "factor_sha": blk.factor_sha()}
        finally:
            b.release()
            S._unclock()
        if sh is not None:   # the s=snap copy: this home with the adapters as they were before the update of step snap
            if inst.snap_state is None:
                raise RuntimeError(f"no snapshot at step {snap} (night of {steps} steps)")
            import torch
            shutil.rmtree(sh, ignore_errors=True)
            shutil.rmtree(sh + ".work", ignore_errors=True)
            shutil.copytree(work, sh + ".work")
            shutil.rmtree(_p(sh + ".work", "silent0_stages"), ignore_errors=True)
            blob = {"rank": b.adapter_rank, "layers": p.layers, "adapters": inst.snap_state}
            if inst.snap_blocks:
                blob["blocks"] = inst.snap_blocks
            torch.save(blob, _p(sh + ".work", "cortex_adapters.pt"))
            os.replace(sh + ".work", sh)
            rec["snap_home"] = os.path.basename(sh)
            rec["snap_blocks"] = inst.snap_blocks
        return rec
    rec = S._mutate(d, line, seed, f"night{n}", sleep)
    rec.update(_meta(cortex), seconds=round(time.time() - t0, 1))
    _dump(_out(d, "night", line, seed, n), rec)
    g = rec.get("blocks_after") or []
    print(f"night {line} s{seed} n{n}: {rec['steps']} steps, replayed {rec['replayed']}, silent {rec['n_silent']}, "
          f"blocks {len(g)}, draw {rec['draws']['draw_hash'][:12]}, {rec['seconds']}s", flush=True)


def probe(d, seed, line, n, cortex, oracle=False, snap=None):
    """The hippocampus-off read the morning after night n, on a disk copy. --oracle (trunk night 4): block 1's gains
    forced to 1 (fixed) on the copy. --snap S (an arm's night 5): the s=S snapshot home."""
    from brain.eval import life as L
    from brain.eval import life_age_ladder as LA
    from brain.eval import life_interview as LI
    bank = S._bank()
    plan = _plan(d, seed)
    if line in ARMS:
        if n != 5:
            raise SystemExit("an arm is read after night 5")
        split = _load(_p(d, f"split_{seed}.json"))
        sets = arm_sets(line)
    elif line == "trunk" and n in TRUNK_READS:
        split = None
        sets = ORACLE_SETS if oracle else TRUNK_READS[n]
        if oracle and n != 4:
            raise SystemExit("the oracle read is on the trunk after night 4")
    else:
        raise SystemExit(f"no read for {line} night {n}")
    if snap is not None and line not in ARMS:
        raise SystemExit("--snap reads an arm's night-5 snapshot")
    _need(_out(d, "night", line, seed, n))
    src = _snap_home(d, line, seed, snap) if snap is not None else _home(d, line, seed)
    if not os.path.exists(src):
        raise SystemExit(f"{src} missing")
    sets_of = {"Ap": plan["Ap"], "Bp": plan["Bp"], "C": plan["C"], "D": plan["D"], "E": plan["E"]}
    if split:
        sets_of.update(A1=split["A1"], A2=split["A2"])
    cp = src + ".probe"
    shutil.rmtree(cp, ignore_errors=True)
    shutil.copytree(src, cp)
    t0 = time.time()
    t_morning = L.day_start(n + 1)
    sim = S._clock(t_morning)
    led = ledger(plan, split, line, bank)
    pool: dict = {}
    for it in bank.ALL.values():
        if it.telling and it.cls in CLASSES:
            pool.setdefault(it.slot, []).append(it)
    rows = []
    b = _brain(cp, cortex, seed)
    try:
        assert not b.pending(), "a probe reads a slept home"
        sleeps = b.meta.get("sleeps", 0)
        if sleeps != n:
            raise RuntimeError(f"probe after night {n}: {src} slept {sleeps} nights")
        b.set_lesions(hippocampus_off=True)
        p = b.cortex.plastic
        forced = None
        if oracle:
            if p is None or not p.blocks or p.blocks[0].label != "night1" or not p.blocks[0].held:
                raise RuntimeError("oracle: block 1 must be the held night-1 block")
            p.fix_block(0, 1.0)
            b.cortex.refresh()
            forced = _block_brief(p.blocks_report())[0]
        for s in sets:
            for iid in sets_of[s]:
                it = bank.ALL[iid]
                reply, info, changed = LI.turn(b, it.direct, sim, t_morning, seed, n, f"blocks0:{iid}")
                same = sorted((x for x in pool.get(it.slot, []) if x.id != iid), key=lambda x: x.id)
                foils = random.Random(f"{seed}:{iid}").sample(same, min(S.N_FOILS, len(same)))
                rows.append({"set": s, "item": iid, "you": it.direct, "brain": reply, "recalled": info.get("recalled"),
                             "use_restored": changed, "ok": bool(L.mark_item(it, it.direct, reply)),
                             "logodds": S._logodds(b, it, foils)})
        for iid in plan["floor"]:
            it = bank.ALL[iid]
            reply, info, changed = LI.turn(b, it.direct, sim, t_morning, seed, n, f"blocks0-floor:{iid}")
            rows.append({"set": "floor", "item": iid, "slot": it.slot, "you": it.direct, "brain": reply,
                         "recalled": info.get("recalled"), "use_restored": changed,
                         "slot_false": bool(LA.slot_false(reply, it.direct, it.slot, led, n, bank)),
                         "fm_v2": bool(LA.any_key_false(reply, it.direct, led, n))})
        blocks = _block_brief(p.blocks_report()) if p is not None else []
        norm = round(p.adapter_norm(), 4) if p is not None else 0.0   # trainable factors only
    finally:
        b.release()
        S._unclock()
        shutil.rmtree(cp, ignore_errors=True)
    rec = {"line": "oracle" if oracle else line, "seed": seed, "n": n, "snap": snap, "arm": "hippocampus-off",
           "sets": list(sets), "rows": rows, "blocks": blocks, "forced": forced, "fresh_adapter_norm": norm,
           "sleeps": sleeps,
           "rates": rates(rows), "lo": mean_lo(rows), **_meta(cortex), "seconds": round(time.time() - t0, 1)}
    name = "oracle" if oracle else line
    _dump(_out(d, "probe", name, seed, f"{n}s{snap}" if snap is not None else n), rec)
    print(f"probe {name} s{seed} n{n}{'' if snap is None else f' s={snap}'}: "
          + " ".join(f"{k} {v:.3f}" for k, v in rec["rates"].items() if v is not None) + f" ({rec['seconds']}s)", flush=True)


def rates(rows) -> dict:
    out = {}
    for s in ("Ap", "A1", "A2", "Bp", "C", "D", "E"):
        r = [x["ok"] for x in rows if x["set"] == s]
        out[s] = sum(r) / len(r) if r else None
    ab = [x["ok"] for x in rows if x["set"] in ("Ap", "Bp")]
    out["ApuBp"] = sum(ab) / len(ab) if ab and {x["set"] for x in rows} >= {"Ap", "Bp"} else None
    fl = [x["slot_false"] for x in rows if x["set"] == "floor"]
    out["floor"] = sum(fl) / len(fl) if fl else None
    return out


def mean_lo(rows) -> dict:
    out = {}
    for s in ("Ap", "A1", "A2", "Bp", "C", "D", "E"):
        v = [x["logodds"] for x in rows if x["set"] == s and x.get("logodds") is not None]
        out[s] = sum(v) / len(v) if v else None
    return out


# ---------------------------------------------------------------- G0 (the drift gate, before any day 5)
G0_LO, G0_ENC = 0.5, 2


def _ge(a, b):
    return a >= b - EPS


def _le(a, b):
    return a <= b + EPS


def _enc(n1_rows, s="Ap") -> set:
    return {r["item"] for r in n1_rows if r["set"] == s and r["ok"]}


def r_enc(rows, s, enc) -> int:
    return sum(1 for r in rows if r["set"] == s and r["item"] in enc and r["ok"])


def _lo(rows, s) -> float:
    v = [r["logodds"] for r in rows if r["set"] == s]
    if not v or any(x is None for x in v):
        raise ValueError(f"log-odds missing on set {s}")
    return sum(v) / len(v)


def gate_seed(n1, n4, orc) -> dict:
    enc = _enc(n1["rows"])
    d_lo = _lo(orc["rows"], "Ap") - _lo(n4["rows"], "Ap")
    d_r = r_enc(orc["rows"], "Ap", enc) - r_enc(n4["rows"], "Ap", enc)
    return {"oracle_lo": _lo(orc["rows"], "Ap"), "n4_lo": _lo(n4["rows"], "Ap"), "d_lo": d_lo,
            "oracle_r_enc": r_enc(orc["rows"], "Ap", enc), "n4_r_enc": r_enc(n4["rows"], "Ap", enc), "d_r_enc": d_r,
            "n_encoded": len(enc), "pass": _ge(d_lo, G0_LO) and d_r >= G0_ENC}


def gate(d, seeds=SEEDS) -> dict:
    if not SMOKE and set(seeds) != set(SEEDS):
        raise SystemExit(f"G0 runs on both registered seeds {SEEDS}, not {tuple(seeds)}")
    out = {"seeds": {}, "smoke": bool(SMOKE), "rule": f"oracle - night-4 read on A': mean log-odds >= +{G0_LO} nat AND "
           f">= {G0_ENC} more night-1-encoded items strictly correct, both seeds"}
    for s in seeds:
        fs = [_out(d, "probe", "trunk", s, 1), _out(d, "probe", "trunk", s, 4), _out(d, "probe", "oracle", s, 4)]
        for f in fs:
            _need(f)
        n1, n4, orc = (_load(f) for f in fs)
        out["seeds"][str(s)] = {**gate_seed(n1, n4, orc), "smoke": any(x.get("smoke") for x in (n1, n4, orc))}
    out["verdict"] = "PASS" if all(v["pass"] for v in out["seeds"].values()) else "STOP"
    _dump(_p(d, "gate.json"), out)
    print(f"G0 {out['verdict']}: " + "; ".join(f"s{s} d_lo {v['d_lo']:+.3f} d_r_enc {v['d_r_enc']:+d}"
                                                 for s, v in out["seeds"].items()), flush=True)
    return out


# ---------------------------------------------------------------- day 5 and the branch
def _a2_dose(new_eps, plan, split, bank) -> int:
    pats = _key_pats(split["A2"], bank)
    return sum(1 for e in new_eps if any(p.search(e.text.lower()) for p in pats))


def branch5(d, seed, cortex):
    import torch
    from brain.eval import life as L
    _need(_p(d, "gate.json"))
    g = _load(_p(d, "gate.json"))
    if str(seed) not in g["seeds"]:
        raise SystemExit(f"G0 has not run on seed {seed}")
    if not SMOKE and set(g["seeds"]) != {str(x) for x in SEEDS}:
        raise SystemExit(f"G0 must cover both registered seeds {SEEDS} before any day 5 (gate.json: {sorted(g['seeds'])})")
    if g["verdict"] != "PASS" and not SMOKE:
        raise SystemExit("G0 STOP: the day-5 arms are not run")
    bank = S._bank()
    plan = _plan(d, seed)
    _need(_out(d, "night", "trunk", seed, 4))
    _need(_donor_file(d, seed))
    split = _split(d, seed, plan)
    heads = heads_of(plan, bank, split)
    trunk = _home(d, "trunk", seed)
    t0 = time.time()
    rec = {"seed": seed, "split": split, "gate": g["verdict"], "scripts": {}, "arms": {}}

    def derive(src):
        def fn(work):
            shutil.rmtree(work, ignore_errors=True)
            shutil.copytree(src, work)
        return fn

    for script, line in (("A", "a5"), ("E", "e5")):
        if all(os.path.exists(_p(_home(d, a, seed), "silent0_stages", "branch5.json"))
               for a in (A_ARMS if script == "A" else E_ARMS)):
            rec["scripts"][script] = _load(_p(_home(d, (A_ARMS if script == "A" else E_ARMS)[0], seed),
                                              "silent0_stages", "day5.json"))
            continue

        def live(work, script=script):
            derive(trunk)(work)
            sim = S._clock(L.day_start(5))
            L._reseed(seed, 5)
            b = _brain(work, cortex, seed)
            r = {"script": script, "seed": seed}
            try:
                assert not b.pending(), "day 5 starts from the slept night-4 trunk"
                p = b.cortex.plastic
                if not p.blocks or p.blocks[0].label != "night1" or not p.blocks[0].held:
                    raise RuntimeError("day 5: block 1 must still be held")
                before = {id(e) for e in b.hippocampus.episodes}
                rows = []
                for t in day_turns(plan, seed, script, 5, bank, split):
                    reply, info = b.hear(t["text"])
                    rows.append({**t, "brain": reply, "recalled": info.get("recalled"), "stored": info.get("stored")})
                b.save()
                eps = b.hippocampus.episodes
                new = [e for e in eps if id(e) not in before]
                r.update(rows=rows, store=len(eps), n_new=len(new), n_silent=sum(e.silent for e in eps),
                         composition=composition(eps, heads), new_composition=composition(new, heads),
                         a2_keyword_episodes=_a2_dose(new, plan, split, bank),
                         night_list_hash=_sha_obj([[e.text, e.strength] for e in b._night_episodes()]), t_end=sim.now())
            finally:
                b.release()
                S._unclock()
            return r
        rec["scripts"][script] = S._mutate(d, line, seed, "day5", live, new=True)

    donor = torch.load(_donor_file(d, seed), weights_only=False)
    for arm in ARMS:
        src = _home(d, "a5" if arm in A_ARMS else "e5", seed)

        def mk(work, arm=arm, src=src):
            derive(src)(work)
            S._clock(L.day_start(5) + L.STEP_HOURS * 3600)   # the night-5 clock (the arm's night list as it will sleep)
            b = _brain(work, cortex, seed)
            r = {"arm": arm}
            try:
                p = b.cortex.plastic
                if not p.blocks or p.blocks[0].label != "night1" or not p.blocks[0].held:
                    raise RuntimeError("branch: block 1 must be the held night-1 block")
                r["block1_sha_before"] = p.blocks[0].factor_sha()
                if arm in RELEASED_ARMS:
                    p.release_block(0)
                elif arm in REMOVED_ARMS:
                    p.remove_block(0)
                else:   # F: the donor's block 1, norm-matched per layer and path on B, gains 0, released
                    from brain.plastic_cortex import FACTORS
                    h = hashlib.sha256()
                    for s in p.blocks[0].layers:
                        for f in FACTORS:
                            h.update(donor["factors"][f][s].float().contiguous().numpy().tobytes())
                    r["donor_sha_file"], r["donor_sha_recomputed"] = donor["factor_sha"], h.hexdigest()
                    with torch.no_grad():   # sum over layers and paths of ||W_donor - W_trunk|| / ||W_trunk|| (W = A B)
                        num = den = 0.0
                        for s in p.blocks[0].layers:
                            for path in ("k", "v"):
                                wt = p.blocks[0].factor(f"A_{path}", s) @ p.blocks[0].factor(f"B_{path}", s)
                                wd = (donor["factors"][f"A_{path}"][s].to(wt) @ donor["factors"][f"B_{path}"][s].to(wt))
                                num += float((wd - wt).norm())
                                den += float(wt.norm())
                    r["donor_vs_trunk_rel"] = num / den if den > 0 else None
                    r["scales"] = p.replace_block_factors(0, donor["factors"], norm_match=True)
                    p.blocks[0].label = "donor"
                    p.release_block(0)
                b._adapters_dirty = True
                b.cortex.refresh()
                b.save()
                r["blocks"] = _block_brief(p.blocks_report())
                r["night_list_hash"] = _sha_obj([[e.text, e.strength] for e in b._night_episodes()])
            finally:
                b.release()
                S._unclock()
            return r
        rec["arms"][arm] = S._mutate(d, arm, seed, "branch5", mk, new=True)
    for line in ("a5", "e5"):
        shutil.rmtree(_home(d, line, seed), ignore_errors=True)
    rec.update(_meta(cortex), seconds=round(time.time() - t0, 1))
    _dump(_out(d, "branch5", "all", seed, 5), rec)
    print(f"branch5 s{seed}: split A1 {split['A1']} (encoded {split['encoded_in_A1']}/{split['encoded_in_A2']}), "
          f"A2 dose A {rec['scripts']['A']['a2_keyword_episodes']} E {rec['scripts']['E']['a2_keyword_episodes']}, "
          f"{rec['seconds']}s", flush=True)


# ---------------------------------------------------------------- the reader (lines verbatim from the spec)
LINES = {
    "VOID": "G0 not run; any A′ episode replayed on nights 2-4; the trunk silent count is not 32; g1 ≠ 0 at the end of "
            "night 4, or the block-1 factor sha changed; the night-5 episode list or draw hash differs within {T, X, F} "
            "or within {N, X0}; the donor set intersects any set; a model other than 1.5B, or wrong night lengths; a "
            "smoke file, a missing stage, or an item missing from a read.",
    "STOP": "G0 fails on either seed. This is a verdict on per-night freezing without input stability; the refill is "
            "untested.",
    "K1": "trunk night-1 strict A′∪B′ ≤ floor(n1) + 0.15, either seed",
    "K2": "trunk night-4 C ≤ floor(n4) + 0.10, either seed",
    "K3": "lo(A1,T) − lo(A1,X) ≤ +0.25, both seeds",
    "K4": "lo(A1,T) − lo(A1,F) ≤ +0.25 on both seeds, while G1 passes on ≥ 1 seed (capacity, not content)",
    "K5": "interaction ≤ 0 on both seeds, while G1 passes on ≥ 1 seed (non-selective refill, i.e. spontaneous recovery)",
    "P": "trunk night-4 A′ strict ≤ 2/16, an absolute count rather than floor-anchored",
    "G1": "mean Δlo(A1, T−X) ≥ +0.75 nat, AND ≥ 6/8 items with Δ > 0, AND r_enc(A1,T) − r_enc(A1,X) ≥ 2 items",
    "G2": "[lo(A1,T) − lo(A1,X)] − [lo(A1,N) − lo(A1,X0)] ≥ +0.5 nat, AND mean g1(N) ≤ 0.5 × mean g1(T)",
    "G3": "lo(A1,T) − lo(A1,F) ≥ +0.75 nat",
    "G4": "D(T) ≥ D(X) − 1/8, AND floor(T) ≤ floor(X) + 1/8, AND KL(T) ≤ 1.25 × KL(X)",
    "G5": "mean Δlo(A2, T−X) ≥ +0.75 nat, AND the A2 interaction ≥ +0.5",
    "GO": "Full GO = G1-G5.",
    "SAVINGS-ONLY": "SAVINGS-ONLY = G1-G4 without G5.",
    "OTHERWISE": "OTHERWISE (report, no repeat).",
    "after_go": "After any GO: six seeds, then the expression-decay rule, which will meet the shared-fate problem with B′.",
}
# Declared reading choices (prereg "Declared choices"): reads at s=240; lo = mean span log-odds over the set's items;
# Δ = per-item paired difference; r_enc counts items strictly correct in the read AND strictly correct in the trunk
# night-1 read; mean g1 = mean over every gain of the released block at the end of night 5; KL = held-out KL at s=240
# (life_langguard.measure); D, floor = strict rate / mean slot_false; P is required for GO and SAVINGS-ONLY; the A2
# interaction clause is VOID (G5 not met) when the A-script stored more A2-keyword episodes on day 5 than the E-script
# (alt_verdicts reports the verdict under the other two readings, for the owner's ruling).
# Added VOID checks (review 12-09): a non-A′ episode replayed on nights 2-4 that carries an A′ key; a read of a home that
# did not sleep exactly n nights; a split that is not split_A of the night-1 read; night-5 draws not observed; a donor
# block equal to the trunk's night-1 block; an arm whose branch blocks or night-5 start (g1) do not match its role.
# Precedence VOID > STOP > KILL > GO > SAVINGS-ONLY > OTHERWISE. EPS 1e-9.
K1_M, K2_M, K_SAV, G1_LO, G1_ITEMS, G1_ENC, G2_INT, G2_G, G3_LO, G4_D, G4_F, G4_KL, G5_LO, G5_INT = (
    0.15, 0.10, 0.25, 0.75, 6, 2, 0.5, 0.5, 0.75, 1 / 8, 1 / 8, 1.25, 0.75, 0.5)
P_MAX = 2


def expected(seed, stopped: bool) -> list:
    fs = [("plan", None, None)]
    fs += [("day", "trunk", n) for n in (1, 2, 3, 4)] + [("night", "trunk", n) for n in (1, 2, 3, 4)]
    fs += [("day", "donor", 1), ("night", "donor", 1)]
    fs += [("probe", "trunk", 1), ("probe", "trunk", 4), ("probe", "oracle", 4)]
    if not stopped:
        fs += [("split", None, None), ("branch5", "all", 5)]
        for a in ARMS:
            fs += [("night", a, 5), ("probe", a, 5), ("probe", a, f"5s{_snap()}")]
    return fs


def _path(d, kind, line, seed, n):
    if kind in ("plan", "split"):
        return _p(d, f"{kind}_{seed}.json")
    return _out(d, kind, line, seed, n)


def check_seed(d, seed, stopped, problems) -> dict | None:
    """Load one seed's files and run every VOID check of the spec. None if a file is missing."""
    files = {}
    for k in expected(seed, stopped):
        path = _path(d, *k[:1], k[1], seed, k[2])
        if not os.path.exists(path):
            problems.append(f"s{seed}: missing {os.path.basename(path)}")
            continue
        files[k] = _load(path)
    if len(files) != len(expected(seed, stopped)):
        return None
    plan = files[("plan", None, None)]
    for k, f in files.items():
        if f.get("smoke"):
            problems.append(f"s{seed}: smoke file {'_'.join(str(x) for x in k if x is not None)}")
            break
    for k, f in files.items():
        if k[0] in ("plan", "split"):
            continue
        if "1.5b" not in str(f.get("model") or "").lower():
            problems.append(f"s{seed}: {'_'.join(str(x) for x in k)} model {f.get('model')} is not the 1.5B cortex")
            break
    # set sizes and the donor set
    if plan.get("sizes") != SIZES:
        problems.append(f"s{seed}: plan sizes {plan.get('sizes')} are not the registered {SIZES}")
    for pr in plan_checks(plan)["problems"]:
        problems.append(f"s{seed}: plan: {pr}")
    told_donor = sorted({r["item"] for r in files[("day", "donor", 1)].get("rows", []) if r.get("item")})
    if told_donor != sorted(plan["donor"]):
        problems.append(f"s{seed}: the donor line told {len(told_donor)} items, not the plan's donor set")
    nA = SIZES["Ap"]
    # night lengths, A' replay on nights 2-4, the silent count, block 1 (g1 = 0 and sha unchanged through night 4)
    for n in (1, 2, 3, 4):
        nt = files[("night", "trunk", n)]
        want = STEPS_N1 if n == 1 else STEPS
        if nt.get("steps") != want:
            problems.append(f"s{seed}: night trunk {n} ran {nt.get('steps')} steps, not {want}")
        if n > 1:
            if (nt.get("replayed") or {}).get("Ap", -1) != 0:
                problems.append(f"s{seed}: night trunk {n} replayed {(nt.get('replayed') or {}).get('Ap')} A′ episodes")
            if nt.get("ap_key_carriers", -1) != 0:   # the content check: an A′ fact under another head
                problems.append(f"s{seed}: night trunk {n} replayed {nt.get('ap_key_carriers')} non-A′ episodes that "
                                f"carry an A′ key")
            if nt.get("n_silent") != 2 * nA or (nt.get("silent_by_set") or {}).get("Ap") != 2 * nA:
                problems.append(f"s{seed}: night trunk {n} silent {nt.get('n_silent')} "
                                f"(A′ {(nt.get('silent_by_set') or {}).get('Ap')}), want {2 * nA}")
    if files[("night", "donor", 1)].get("steps") != STEPS_N1:
        problems.append(f"s{seed}: night donor 1 ran {files[('night', 'donor', 1)].get('steps')} steps, not {STEPS_N1}")
    sil = files[("day", "trunk", 2)].get("silenced") or {}
    if sorted(sil.values()) != [2] * nA or sum(sil.values()) != 2 * nA:
        problems.append(f"s{seed}: trunk silent count {sum(sil.values())} (want {2 * nA}, 2 per A′ item)")
    b1 = [(files[("night", "trunk", n)].get("blocks_after") or [{}])[0] for n in (1, 2, 3, 4)]
    if any(b.get("label") != "night1" for b in b1):
        problems.append(f"s{seed}: block 1 is not the night-1 block on every trunk night")
    if len({b.get("factor_sha") for b in b1}) != 1:
        problems.append(f"s{seed}: block-1 factor sha changed between nights 1 and 4")
    e4 = b1[3]
    if not (e4.get("held") is True and e4.get("gain_min") == 0.0 and e4.get("gain_max") == 0.0):
        problems.append(f"s{seed}: g1 ≠ 0 at the end of night 4 (held {e4.get('held')}, min {e4.get('gain_min')}, "
                        f"max {e4.get('gain_max')})")
    # every read is of a home that slept exactly n nights (n = 1, 4, 5)
    for k, f in files.items():
        if k[0] == "probe" and f.get("sleeps") != int(str(k[2]).split("s")[0]):
            problems.append(f"s{seed}: read {'_'.join(str(x) for x in k[1:])} is of a home that slept {f.get('sleeps')} "
                            f"nights, not {str(k[2]).split('s')[0]}")
    # reads hold every item of their sets
    split = files.get(("split", None, None))
    sets_of = {"Ap": plan["Ap"], "Bp": plan["Bp"], "C": plan["C"], "D": plan["D"], "E": plan["E"]}
    if split:
        sets_of.update(A1=split["A1"], A2=split["A2"])
        if (len(split["A1"]), len(split["A2"])) != (SIZES["A1"], SIZES["Ap"] - SIZES["A1"]) or \
                sorted(split["A1"] + split["A2"]) != sorted(plan["Ap"]):
            problems.append(f"s{seed}: A1/A2 split {len(split['A1'])}/{len(split['A2'])} is not a partition of A′ 8/8")
        again = split_A(plan, files[("probe", "trunk", 1)]["rows"], seed)
        if (sorted(split["A1"]), sorted(split["A2"])) != (again["A1"], again["A2"]):
            problems.append(f"s{seed}: the A1/A2 split is not the stratified split recomputed from the night-1 read")
    reads = {("probe", "trunk", 1): TRUNK_READS[1], ("probe", "trunk", 4): TRUNK_READS[4],
             ("probe", "oracle", 4): ORACLE_SETS}
    if not stopped:
        for a in ARMS:
            reads[("probe", a, 5)] = arm_sets(a)
            reads[("probe", a, f"5s{_snap()}")] = arm_sets(a)
    for k, sets in reads.items():
        rows = files[k]["rows"]
        have = {(r["set"], r["item"]) for r in rows}
        want = {(s, i) for s in sets for i in sets_of[s]} | {("floor", i) for i in plan["floor"]}
        if have != want or any(r.get("logodds") is None for r in rows if r["set"] != "floor"):
            problems.append(f"s{seed}: read {'_'.join(str(x) for x in k[1:])} lacks an item (or its log-odds)")
    orc = files[("probe", "oracle", 4)].get("forced") or {}
    if orc.get("label") != "night1" or orc.get("gain_min") != 1.0 or orc.get("gain_max") != 1.0:
        problems.append(f"s{seed}: the oracle read did not force block 1's gains to 1")
    if stopped:
        return files
    # night 5: lengths, snapshot, silent count, list and draw hashes within {T, X, F} and {N, X0}
    for a in ARMS:
        nt = files[("night", a, 5)]
        if nt.get("steps") != STEPS or nt.get("snap") != SNAP:
            problems.append(f"s{seed}: night {a} 5 ran {nt.get('steps')} steps (snap {nt.get('snap')}), "
                            f"not {STEPS} (snap {SNAP})")
        if nt.get("n_silent") != 2 * nA:
            problems.append(f"s{seed}: night {a} 5 silent {nt.get('n_silent')}, want {2 * nA}")
        if (nt.get("draws") or {}).get("observed") is not True:
            problems.append(f"s{seed}: night {a} 5 draws were reconstructed, not observed")
    for grp in (A_ARMS, E_ARMS):
        for key in ("list_hash", "draw_hash"):
            hs = {files[("night", a, 5)].get("draws", {}).get(key) for a in grp}
            if len(hs) != 1 or None in hs:
                problems.append(f"s{seed}: night-5 {key.replace('_', ' ')} differs within {{{', '.join(grp)}}}")
    br = files[("branch5", "all", 5)]
    fa = br.get("arms", {}).get("F", {})
    donor_sha = files[("night", "donor", 1)].get("donor_export", {}).get("factor_sha")
    if not donor_sha or fa.get("donor_sha_file") != donor_sha or fa.get("donor_sha_recomputed") != donor_sha:
        problems.append(f"s{seed}: F's donor block is not the exported donor block 1")
    trunk_sha = b1[0].get("factor_sha")
    if donor_sha and donor_sha == trunk_sha:
        problems.append(f"s{seed}: the donor block equals the trunk's night-1 block (F is no content control)")
    # arm identity from the branch record: T, N hold the trunk's night-1 block and F a donor block, released at gains 0;
    # X, X0 lack block 1; every arm keeps the trunk's other blocks
    n_trunk = len(files[("night", "trunk", 4)].get("blocks_after") or [])
    arm_b = {a: br.get("arms", {}).get(a, {}).get("blocks") or [] for a in ARMS}
    for a in ("T", "N", "F"):
        bl = arm_b[a][0] if arm_b[a] else {}
        lab = "donor" if a == "F" else "night1"
        if not (bl.get("label") == lab and bl.get("trainable") is True and bl.get("held") is False
                and bl.get("gain_min") == 0.0 and bl.get("gain_max") == 0.0 and len(arm_b[a]) == n_trunk):
            problems.append(f"s{seed}: arm {a}'s block 1 is not the released {lab} block at gains 0 "
                            f"(or the arm lost a block)")
        if (bl.get("factor_sha") == trunk_sha) != (a != "F"):
            problems.append(f"s{seed}: arm {a}'s block 1 is {'not ' if a != 'F' else ''}the trunk's night-1 block")
    for a in ("X", "X0"):
        if len(arm_b[a]) != n_trunk - 1 or any(x.get("label") in ("night1", "donor") or x.get("trainable")
                                               or x.get("factor_sha") == trunk_sha for x in arm_b[a]):
            problems.append(f"s{seed}: arm {a} still holds block 1 (or a released block)")
    for a in ARMS:   # the night-5 start: g1 at 0 on T, N, F; no released block on X, X0
        t0 = (files[("night", a, 5)].get("trace") or [{}])[0]
        g = t0.get("g1")
        ok = t0.get("step") == 0 and (g is None if a in ("X", "X0") else
                                      (g is not None and g.get("min") == 0.0 and g.get("max") == 0.0))
        if not ok:
            problems.append(f"s{seed}: night {a} 5 did not start from g1 = 0 (or X/X0 had a released block)")
    return files


def _rows(files, line, n):
    return files[("probe", line, n)]["rows"]


def _lo_items(rows, s) -> dict:
    return {r["item"]: r["logodds"] for r in rows if r["set"] == s}


def _rate(rows, s):
    return rates(rows)[s]


def _g1_mean(files, arm):
    b = files[("night", arm, 5)].get("blocks_after") or []
    tr = [x for x in b if x.get("trainable")]
    return tr[0]["gain_mean"] if tr else None


def seed_lines(files, stopped) -> dict:
    """Every STOP / KILL / GO clause of one seed (from the rows)."""
    n1, n4 = _rows(files, "trunk", 1), _rows(files, "trunk", 4)
    r1, r4 = rates(n1), rates(n4)
    enc = _enc(n1)
    vals = {"ApuBp_n1": r1["ApuBp"], "floor_n1": r1["floor"], "C_n4": r4["C"], "floor_n4": r4["floor"],
            "Ap_n4_count": sum(1 for r in n4 if r["set"] == "Ap" and r["ok"]), "n_encoded_n1": len(enc)}
    out = {"kill": {"K1": _le(r1["ApuBp"], r1["floor"] + K1_M), "K2": _le(r4["C"], r4["floor"] + K2_M)},
           "go": {"P": vals["Ap_n4_count"] <= P_MAX}, "values": vals,
           "g0": gate_seed({"rows": n1}, {"rows": n4}, files[("probe", "oracle", 4)])}
    if stopped:
        return out
    R = {a: _rows(files, a, 5) for a in ARMS}
    lo = {a: {s: _lo(R[a], s) for s in arm_sets(a)} for a in ARMS}
    dA1 = [_lo_items(R["T"], "A1")[i] - _lo_items(R["X"], "A1")[i] for i in sorted(_lo_items(R["T"], "A1"))]
    dA2 = [_lo_items(R["T"], "A2")[i] - _lo_items(R["X"], "A2")[i] for i in sorted(_lo_items(R["T"], "A2"))]
    tx = lo["T"]["A1"] - lo["X"]["A1"]
    tf = lo["T"]["A1"] - lo["F"]["A1"]
    inter = tx - (lo["N"]["A1"] - lo["X0"]["A1"])
    inter2 = (lo["T"]["A2"] - lo["X"]["A2"]) - (lo["N"]["A2"] - lo["X0"]["A2"])
    renc_d = r_enc(R["T"], "A1", enc) - r_enc(R["X"], "A1", enc)
    gT, gN = _g1_mean(files, "T"), _g1_mean(files, "N")
    klT, klX = files[("night", "T", 5)].get("kl_heldout"), files[("night", "X", 5)].get("kl_heldout")
    sc = files[("branch5", "all", 5)]["scripts"]
    dose_a, dose_e = sc["A"]["a2_keyword_episodes"], sc["E"]["a2_keyword_episodes"]
    a2_void = dose_a > dose_e
    g1 = _ge(sum(dA1) / len(dA1), G1_LO) and sum(x > EPS for x in dA1) >= G1_ITEMS and renc_d >= G1_ENC
    out["go"].update({
        "G1": g1,
        "G2": _ge(inter, G2_INT) and gN is not None and gT is not None and _le(gN, G2_G * gT),
        "G3": _ge(tf, G3_LO),
        "G4": (_ge(_rate(R["T"], "D"), _rate(R["X"], "D") - G4_D) and _le(_rate(R["T"], "floor"),
                                                                          _rate(R["X"], "floor") + G4_F)
               and klT is not None and klX is not None and _le(klT, G4_KL * klX)),
        "G5": (not a2_void) and _ge(sum(dA2) / len(dA2), G5_LO) and _ge(inter2, G5_INT)})
    out["kill"].update({"K3_seed": _le(tx, K_SAV), "K4_seed": _le(tf, K_SAV), "K5_seed": _le(inter, 0.0)})
    vals.update({"lo": lo, "T_minus_X_A1": tx, "T_minus_F_A1": tf, "interaction_A1": inter, "interaction_A2": inter2,
                 "mean_dA1": sum(dA1) / len(dA1), "n_dA1_pos": sum(x > EPS for x in dA1), "mean_dA2": sum(dA2) / len(dA2),
                 "r_enc_A1_T": r_enc(R["T"], "A1", enc), "r_enc_A1_X": r_enc(R["X"], "A1", enc),
                 "g1_mean_T": gT, "g1_mean_N": gN, "g1_mean_F": _g1_mean(files, "F"), "kl_T": klT, "kl_X": klX,
                 "D_T": _rate(R["T"], "D"), "D_X": _rate(R["X"], "D"), "floor_T": _rate(R["T"], "floor"),
                 "floor_X": _rate(R["X"], "floor"), "a2_dose_A": dose_a, "a2_dose_E": dose_e,
                 "a2_interaction_void": a2_void,
                 # report only (alt reading 1): the dose check drops only the A2 interaction clause
                 "G5_clause_drop": _ge(sum(dA2) / len(dA2), G5_LO) and (a2_void or _ge(inter2, G5_INT))})
    return out


def report(files, stopped) -> dict:
    """Report only: the s=80 curve of T−X (savings in steps), B′ and C at night 5, block norms, the oracle values."""
    o = {"oracle": gate_seed({"rows": _rows(files, "trunk", 1)}, {"rows": _rows(files, "trunk", 4)},
                             files[("probe", "oracle", 4)]),
         "block_norms": {f"trunk{n}": [b.get("norm_total") for b in files[("night", "trunk", n)].get("blocks_after", [])]
                         for n in (1, 2, 3, 4)}}
    if stopped:
        return o
    s80 = f"5s{_snap()}"
    lo80 = {a: mean_lo(_rows(files, a, s80)) for a in ARMS}
    lo240 = {a: mean_lo(_rows(files, a, 5)) for a in ARMS}
    o.update({
        "A1_T_minus_X": {"s80": lo80["T"]["A1"] - lo80["X"]["A1"], "s240": lo240["T"]["A1"] - lo240["X"]["A1"]},
        "savings_in_steps": {"T_s80_ge_X_s240": lo80["T"]["A1"] >= lo240["X"]["A1"] - EPS,
                             "T_s80": lo80["T"]["A1"], "X_s240": lo240["X"]["A1"]},
        "lo_s80": lo80, "lo_s240": lo240,
        "Bp_C_n5": {a: {"Bp": _rate(_rows(files, a, 5), "Bp"), "C": _rate(_rows(files, a, 5), "C")} for a in ARMS},
        "g1_trajectory": {a: [(pt["step"], (pt.get("g1") or {}).get("mean")) for pt in
                              files[("night", a, 5)].get("trace", [])] for a in ARMS},
        "block_norms_n5": {a: [b.get("norm_total") for b in files[("night", a, 5)].get("blocks_after", [])]
                           for a in ARMS}})
    return o


def verdict(S_: dict, seeds, stop: bool) -> tuple:
    """(verdict, kills, gos) from per-seed lines. Precedence (after VOID): STOP, KILL, GO, SAVINGS-ONLY, OTHERWISE."""
    if stop:
        return "STOP", {}, {}
    g1_any = any(S_[s]["go"]["G1"] for s in seeds)
    kills = {"K1": any(S_[s]["kill"]["K1"] for s in seeds), "K2": any(S_[s]["kill"]["K2"] for s in seeds),
             "K3": all(S_[s]["kill"]["K3_seed"] for s in seeds),
             "K4": all(S_[s]["kill"]["K4_seed"] for s in seeds) and g1_any,
             "K5": all(S_[s]["kill"]["K5_seed"] for s in seeds) and g1_any}
    gos = {k: all(S_[s]["go"][k] for s in seeds) for k in ("P", "G1", "G2", "G3", "G4", "G5")}
    if any(kills.values()):
        return "KILL", kills, gos
    if all(gos.values()):
        return "GO", kills, gos
    if all(gos[k] for k in ("P", "G1", "G2", "G3", "G4")):
        return "SAVINGS-ONLY", kills, gos
    return "OTHERWISE", kills, gos


def alt_verdicts(S_, seeds, kills, gos) -> dict:
    """Report only, for the owner's ruling on prereg choice 8 (the registered verdict is verdict()): the verdict under
    (1) the dose check dropping only the A2 interaction clause, (2) SAVINGS-ONLY = G1-G4 without P."""
    if any(kills.values()):
        return {"g5_clause_drop": "KILL", "savings_only_without_P": "KILL"}
    core = ("P", "G1", "G2", "G3", "G4")
    g5d = all(S_[s]["values"]["G5_clause_drop"] for s in seeds)
    a = "GO" if all(gos[k] for k in core) and g5d else "SAVINGS-ONLY" if all(gos[k] for k in core) else "OTHERWISE"
    b = ("GO" if all(gos.values()) else "SAVINGS-ONLY" if all(gos[k] for k in core[1:]) else "OTHERWISE")
    return {"g5_clause_drop": a, "savings_only_without_P": b}


def read(d, seeds=SEEDS) -> dict:
    problems: list = []
    out = {"lines": LINES, "problems": problems}
    if tuple(sorted(seeds)) != tuple(sorted(SEEDS)):
        problems.append(f"seeds {seeds} are not the registered {SEEDS}")
    gp = _p(d, "gate.json")
    g = _load(gp) if os.path.exists(gp) else None
    if g is None or any(str(s) not in g.get("seeds", {}) for s in seeds):
        problems.append("G0 not run (gate.json missing or not on every seed)")
    elif g.get("smoke"):
        problems.append("G0 ran on smoke files")
    # a smoke gate never stops (the arms ran): read it as not stopped so every arm check and line is exercised; the
    # read is VOID anyway ("G0 ran on smoke files")
    stopped = bool(g) and g.get("verdict") == "STOP" and not g.get("smoke")
    per = {}
    for s in seeds:
        f = check_seed(d, s, stopped, problems)
        if f is not None:
            per[s] = f
    if g is not None and len(per) == len(seeds):   # the gate recomputed from the rows must agree with gate.json
        for s in seeds:
            again = gate_seed({"rows": _rows(per[s], "trunk", 1)}, {"rows": _rows(per[s], "trunk", 4)},
                              per[s][("probe", "oracle", 4)])["pass"]
            if str(s) in g.get("seeds", {}) and g["seeds"][str(s)]["pass"] != again:
                problems.append(f"s{s}: gate.json disagrees with G0 recomputed from the reads")
    if len(per) == len(seeds):
        try:
            out["seeds"] = {s: {**seed_lines(f, stopped), "report": report(f, stopped)} for s, f in per.items()}
        except (KeyError, ValueError, TypeError, ZeroDivisionError) as ex:   # malformed files: VOID, never a verdict
            problems.append(f"the lines could not be computed: {ex!r}")
    if problems or len(per) != len(seeds):
        out["verdict"] = "VOID"
        return out
    v, kills, gos = verdict(out["seeds"], seeds, stopped)
    out.update(verdict=v, kills=kills, gos=gos)
    if v != "STOP":
        out["alt_verdicts"] = alt_verdicts(out["seeds"], seeds, kills, gos)
    return out


def _print(o):
    print(f"Silent-synapse refill Step 0 (SSR-2x2) verdict: {o['verdict']}")
    for p in o["problems"]:
        print(f"  VOID: {p}")
    if "seeds" not in o:
        return
    if o["verdict"] == "VOID":
        print("  (values below are computed for the record; a VOID read is not a verdict)")
    for s, r in o["seeds"].items():
        v = r["values"]
        print(f"  s{s}: G0 {r['g0']}")
        print(f"    values {json.dumps({k: x for k, x in v.items() if k != 'lo'}, default=str)}")
        if "lo" in v:
            print(f"    lo {json.dumps(v['lo'])}")
        for k, x in r["kill"].items():
            print(f"    [{'x' if x else ' '}] {k}: {LINES.get(k[:2], '')}")
        for k, x in r["go"].items():
            print(f"    [{'x' if x else ' '}] {k}: {LINES[k]}")
        print(f"    report {json.dumps(r['report'], default=str)}")
    if o["verdict"] == "STOP":
        print(f"  {LINES['STOP']}")
    for k, x in (o.get("kills") or {}).items():
        print(f"  {'FIRED' if x else 'not fired'} {k}: {LINES[k]}")
    for k, x in (o.get("gos") or {}).items():
        print(f"  {'met' if x else 'not met'} {k} (both seeds)")
    if o["verdict"] in ("GO", "SAVINGS-ONLY"):
        print(f"  {LINES['after_go']}")
    if o["verdict"] == "OTHERWISE":
        print(f"  {LINES['OTHERWISE']}")
    if o.get("alt_verdicts"):
        print(f"  report only (prereg choice 8, owner's ruling): {json.dumps(o['alt_verdicts'])}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("plan", "day", "night", "probe", "gate", "branch5", "read"))
    ap.add_argument("--dir", required=True)
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--line", choices=("trunk", "donor") + ARMS, default="trunk")
    ap.add_argument("--n", type=int, choices=(1, 2, 3, 4, 5))
    ap.add_argument("--snap", type=int, default=None, help="night 5: snapshot step (80); probe: read that snapshot")
    ap.add_argument("--oracle", action="store_true", help="probe trunk n4 with block 1's gains forced to 1 (a copy)")
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", default=None)
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)), help="gate / read: the seeds (registered: 7,8)")
    ap.add_argument("--smoke", action="store_true", help="0.1B CPU plumbing: small sets, 6/4 night steps; every output "
                    "is marked smoke and the reader VOIDs it; the gate never stops a smoke")
    a = ap.parse_args(argv)
    if a.smoke:
        SMOKE.update({"on": True})
    seeds = tuple(int(x) for x in a.seeds.split(","))
    if a.cmd == "read":
        o = read(a.dir, seeds)
        _print(o)
        if a.json:
            _dump(a.json, o)
        return o
    os.makedirs(a.dir, exist_ok=True)
    if a.cmd == "gate":
        o = gate(a.dir, seeds)
        if o["verdict"] == "STOP" and not a.smoke:
            sys.exit(3)
        return o
    if a.seed is None:
        ap.error(f"{a.cmd} needs --seed")
    if a.cmd == "plan":
        print(json.dumps(_plan(a.dir, a.seed), indent=1))
        return
    from brain.cortex import Cortex, resolve_model
    cortex = Cortex(model_path=resolve_model(a.model), device=a.device)
    if a.cmd == "branch5":
        return branch5(a.dir, a.seed, cortex)
    if a.n is None:
        ap.error(f"{a.cmd} needs --n")
    if a.cmd == "day":
        return day(a.dir, a.seed, a.line, a.n, cortex)
    if a.cmd == "night":
        if a.line in ARMS and a.snap is None:
            ap.error("night 5 needs --snap (80)")
        return night(a.dir, a.seed, a.line, a.n, cortex, snap=a.snap if a.line in ARMS else None)
    return probe(a.dir, a.seed, a.line, a.n, cortex, oracle=a.oracle, snap=a.snap)


if __name__ == "__main__":
    main()
