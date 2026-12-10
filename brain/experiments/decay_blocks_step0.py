# Capability: Lifelong learning
# Record: brain/research/2026-12-10-expression-decay-design.md (UGE-CR spec, 3-designer + judge panel); DRAFT prereg
#   brain/research/2026-12-11-uge-cr-step0-prereg.md; built on the SSR / RGR runners (silent_blocks_step0.py,
#   recog_blocks_step0.py), whose registered stages this file never changes.
# Expected-fail: KF if A' is still expressed outside block 1 (copies / generalisation); K6 or K7 if scoring only used
#   episodes is not content-selective; B' shares A''s fate (prerequisite (b) sparse allocation missing, report only). Each
#   is a verdict on this METHOD (use-gated decay + consolidation retirement), not on forgetting-with-savings.
"""Use-gated expression decay with consolidation retirement (UGE-CR), Step 0. Brain(block_decay="use") on top of
night-frozen synapse blocks (synapse_blocks="night") and recognition (block_recog="onset"): NO runner-set silent flag and NO
runner hold. Forgetting is the brain's own rule: unused consolidated episodes retire from replay, unrecognised blocks decay.

Lines per seed (11, then 12 only if seed 11 is neither STOP nor KILL), each a brain home under <dir>/homes:
  full   day 1 greeting + A' (16) + B' (4) twice; day 2 U (4) + V (8, the day-2 fillers) twice; day 3 fillers twice;
         day 4 fillers + C twice + U once. Nights 1 (300 steps) and 2-4 (240) under the rule. Reads after nights 1 and 4.
  h0     the same days, block_decay off and no hold (the natural no-forgetting baseline). Reads after nights 1 and 4.
  nu     a branch of full after night 3: day 4 WITHOUT the U re-telling; night 4. Read after night 4.
  donor  day 1 greeting + the donor items twice; night 1; block 1 exported (the FR arm's block).
  ro/do  report-only ablations (seed 11, only if full passes F1): retirement only / decay only, days and nights 1-4.
  gate   the trunk lines (VOID, F1-F3, KF, K7, F4) per seed, before any day 5; day 5 runs only on PASS.
  day 5  A-script (greeting + A1 + D once) and E-script (greeting + E + D once) lived once on copies of full after night 4;
         arms R (as is), X (block 1 removed), T (raise branch off), FR (norm-matched donor block at block 1's decayed
         gains), NR (E-script). Night 5 (240 steps) per arm with a probe-able snapshot at s=80; reads at s=80 and s=240.

    python -m brain.experiments.decay_blocks_step0 plan    --dir D --seed 11
    python -m brain.experiments.decay_blocks_step0 day     --dir D --seed 11 --line full|h0|nu|donor|ro|do --n 1..4
    python -m brain.experiments.decay_blocks_step0 night   --dir D --seed 11 --line full|h0|nu|donor|ro|do --n 1..4
    python -m brain.experiments.decay_blocks_step0 probe   --dir D --seed 11 --line full|h0|nu|ro|do --n 1|4
    python -m brain.experiments.decay_blocks_step0 gate    --dir D --seed 11
    python -m brain.experiments.decay_blocks_step0 branch5 --dir D --seed 11
    python -m brain.experiments.decay_blocks_step0 night   --dir D --seed 11 --line R|X|T|FR|NR --n 5 --snap 80
    python -m brain.experiments.decay_blocks_step0 probe   --dir D --seed 11 --line R|X|T|FR|NR --n 5 [--snap 80]
    python -m brain.experiments.decay_blocks_step0 read    --dir D

--smoke (0.1B CPU plumbing): small sets, 6/4 night steps, snapshot at step 1; every output is marked smoke and the reader
VOIDs it; the gate never stops a smoke and the ablations always run on it.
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
from pathlib import Path

from brain.experiments import silent_blocks_step0 as M
from brain.experiments import silent_step0 as S

SEEDS = (11, 12)
SEED_POOL = (11, 12, 13, 14)   # 13, 14 replace a seed VOID on the night-1 A′ clause alone (registered 12-10)
CLASSES = S.CLASSES
FOIL_MIN = S.N_FOILS   # as RGR: no item whose slot has fewer than 3 same-slot foils (the SSR ab17 defect)
# Deviation from the spec (declared in the DRAFT prereg): the spec counts 108 eligible bank items, which is the count
# WITHOUT the foil filter; with FOIL_MIN = 3 the TEST bank has 107 (ab17 drops). U takes the 4 spare items the spec names,
# so the donor set (never read; FR's block is norm-matched to block 1) is 19 items, not 20.
BANK_ELIGIBLE = 107
SIZES = {"Ap": 16, "A1": 8, "Bp": 4, "U": 4, "C": 8, "D": 8, "E": 8, "fill": 8, "floor": 16, "donor": 19}
SMOKE_SIZES = {"Ap": 4, "A1": 2, "Bp": 2, "U": 2, "C": 2, "D": 2, "E": 2, "fill": 2, "floor": 4, "donor": 4}
STEPS_N1, STEPS, SNAP = M.STEPS_N1, M.STEPS, M.SNAP   # 300 / 240 / 80 (the SSR settings)
SMOKE_STEPS, SMOKE_SNAP = M.SMOKE_STEPS, M.SMOKE_SNAP
SMOKE: dict = {}
GAIN_HALF_LIFE = 1.0   # must equal brain.brain.GAIN_HALF_LIFE_DAYS (asserted at every night)
DECAY = {"block_recog": "onset", "block_decay": "use"}
TRUNK_LINES = ("full", "h0", "nu")
ABLATIONS = ("ro", "do")
LINE_KW = {"full": DECAY, "nu": DECAY, "h0": {}, "donor": {}, "ro": DECAY, "do": DECAY}
LINE_FLAGS = {"ro": {"_decay_gains": False}, "do": {"_decay_retire": False}, "T": {"_decay_raise": False}}
# night 5: retirement ran once on the shared day-5 home at the branch (retire_shared), so no arm re-retires at its own
# onset (dose-exact by construction; prereg review 12-10)
ARMS = ("R", "X", "T", "FR", "NR")
A_ARMS, E_ARMS = ("R", "X", "T", "FR"), ("NR",)
DOSE_ARMS = ("R", "X", "T", "FR")   # same transcript, night list and draws (asserted)
for _a in ARMS:
    LINE_KW[_a] = DECAY
    LINE_FLAGS[_a] = {**LINE_FLAGS.get(_a, {}), "_decay_retire": False}
TRUNK_SETS = ("Ap", "Bp", "U", "V", "C", "identity")
IDENTITY = ("dan", "nova")   # the brain's own name and the friend's name (TEST bank H items, no telling)
NO_LO = ("floor", "identity")
EPS = 1e-9


def arm_sets(arm: str) -> tuple:
    return ("A1", "A2", "Bp", "C", "D", "U") + (("E",) if arm in E_ARMS else ())


def _sizes() -> dict:
    return SMOKE_SIZES if SMOKE else SIZES


def _steps(n: int) -> int:
    a, b = SMOKE_STEPS if SMOKE else (STEPS_N1, STEPS)
    return a if n == 1 else b


def _snap() -> int:
    return SMOKE_SNAP if SMOKE else SNAP


_p, _dump, _load, _need = S._p, S._dump, S._load, S._need


def _home(d, line, seed):
    return S._home(d, line, seed)


def _out(d, kind, line, seed, n):
    return S._out(d, kind, line, seed, n)


def _donor_file(d, seed):
    return _p(d, f"donor_block_{seed}.pt")


def _guard_runner():
    """No runner-set silent flag and no hold, ever (spec: the runner deletes mark_silent and hold_block): both raise in
    this process."""
    from brain.plastic_cortex import PlasticCortex

    def refuse(*a, **k):
        raise RuntimeError("UGE-CR runner: no runner-set silent flag or block hold (the rule forgets)")
    S.mark_silent = refuse
    PlasticCortex.hold_block = refuse


# ---------------------------------------------------------------- plan
def make_plan(seed: int, sizes: dict | None = None) -> dict:
    """A' (A1/A2 split later), B', U, C, D, E, fillers for days 2-4 (V = the day-2 fillers), the never-told floor and the
    donor set, from the v1 TEST bank (AB/F, key-disjoint, FOIL_MIN as RGR), Random("decay0:{seed}")."""
    from brain.eval import life_age_ladder as LA
    sz = sizes or SIZES
    bank = S._bank()
    slot_n: dict = {}
    for it in bank.ALL.values():
        if it.telling and it.cls in CLASSES:
            slot_n[it.slot] = slot_n.get(it.slot, 0) + 1
    ids = sorted(i for i, it in bank.ALL.items() if it.cls in CLASSES and it.telling and not it.dup_of
                 and slot_n[it.slot] - 1 >= FOIL_MIN)
    rng = random.Random(f"decay0:{seed}")
    rng.shuffle(ids)
    keys: set = set()
    chosen = []
    for i in ids:
        k = {x.lower() for x in bank.ALL[i].keys}
        if k & keys:
            continue
        keys |= k
        chosen.append(i)
    told = [("Ap", sz["Ap"]), ("Bp", sz["Bp"]), ("U", sz["U"]), ("C", sz["C"]), ("D", sz["D"]), ("E", sz["E"])]
    need = sum(n for _, n in told) + 3 * sz["fill"]
    if len(chosen) < need + sz["floor"] + sz["donor"]:
        raise ValueError(f"bank too small: {len(chosen)} items for {need} told + {sz['floor']} floor + {sz['donor']} donor")
    sets, k0 = {}, 0
    for name, n in told:
        sets[name] = chosen[k0:k0 + n]
        k0 += n
    fill = {}
    for dd in (2, 3, 4):
        fill[str(dd)] = chosen[k0:k0 + sz["fill"]]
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
    frng = random.Random(f"decay0-floor:{seed}")
    floor = []
    for s in sorted(q):
        floor += frng.sample(sorted(by_slot[s]), q[s])
    donor = [i for i in rest if i not in set(floor)][:sz["donor"]]
    plan = {"seed": seed, "bank": "test", "bank_sha256": hashlib.sha256(open(bank.__file__, "rb").read()).hexdigest(),
            "foil_min": FOIL_MIN, "sizes": dict(sz), **sets, "V": list(fill["2"]), "fill": fill, "floor": sorted(floor),
            "floor_quotas": q, "donor": donor}
    plan["checks"] = plan_checks(plan)
    plan["checks"]["n_eligible"] = len(chosen)
    if plan["checks"]["problems"]:
        raise ValueError(f"plan {seed}: {plan['checks']['problems']}")
    if sz is SIZES and len(chosen) != BANK_ELIGIBLE:
        raise ValueError(f"plan {seed}: {len(chosen)} eligible bank items, the runner expects {BANK_ELIGIBLE}")
    return plan


def _all_fill(plan) -> list:
    return [i for d in ("2", "3", "4") for i in plan["fill"][d]]


def plan_checks(plan) -> dict:
    sz = plan["sizes"]
    probs = []
    for s in ("Ap", "Bp", "U", "C", "D", "E", "floor", "donor"):
        if len(plan[s]) != sz[s]:
            probs.append(f"|{s}| = {len(plan[s])}, want {sz[s]}")
    for d in ("2", "3", "4"):
        if len(plan["fill"][d]) != sz["fill"]:
            probs.append(f"|fill day {d}| = {len(plan['fill'][d])}, want {sz['fill']}")
    if plan["V"] != plan["fill"]["2"]:
        probs.append("V is not the day-2 filler set")
    groups = {s: set(plan[s]) for s in ("Ap", "Bp", "U", "C", "D", "E", "floor", "donor")}
    groups["fill"] = set(_all_fill(plan))
    names = sorted(groups)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            if groups[names[a]] & groups[names[b]]:
                probs.append(f"{names[a]} and {names[b]} intersect")
    return {"problems": probs, "n_used": sum(len(v) for v in groups.values())}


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
    _need(_out(d, "probe", "full", seed, 1))
    sp = M.split_A(plan, _load(_out(d, "probe", "full", seed, 1))["rows"], seed)
    sp["smoke"] = bool(SMOKE)
    if os.path.exists(path):
        if _load(path) != json.loads(json.dumps(sp)):
            raise SystemExit(f"{path} differs from the split recomputed from the night-1 read")
    else:
        _dump(path, sp)
    return sp


# ---------------------------------------------------------------- scripts and accounting
def day_items(plan: dict, line: str, n: int, split: dict | None = None) -> list:
    """[(item, times)]: day 1 A'+B' twice (donor: donor twice); day 2 U + V twice; day 3 fillers twice; day 4 fillers + C
    twice + U once (nu: without U); day 5 "A" = A1 + D once, "E" = E + D once."""
    if line == "donor":
        if n != 1:
            raise ValueError("the donor line lives day 1 only")
        return [(i, 2) for i in plan["donor"]]
    if n == 1:
        return [(i, 2) for i in plan["Ap"] + plan["Bp"]]
    if n == 2:
        return [(i, 2) for i in plan["U"] + plan["V"]]
    if n == 3:
        return [(i, 2) for i in plan["fill"]["3"]]
    if n == 4:
        return [(i, 2) for i in plan["fill"]["4"] + plan["C"]] + ([] if line == "nu" else [(i, 1) for i in plan["U"]])
    if n == 5:
        first = split["A1"] if line == "A" else plan["E"]
        return [(i, 1) for i in first + plan["D"]]
    raise ValueError(n)


DAY5_GREETING = "Hey, I'm back. How have you been?"


def day_turns(plan, seed, line, n, bank, split=None) -> list:
    """One greeting, then every telling in a seeded shuffle (Random(seed * 1000 + n), as SSR)."""
    r = random.Random(seed * 1000 + n)
    tells = [{"kind": "tell", "item": i, "text": bank.ALL[i].telling} for i, k in day_items(plan, line, n, split)
             for _ in range(k)]
    greet = bank.GREETINGS[r.randrange(len(bank.GREETINGS))]   # drawn on every day: the shuffle order is unchanged
    r.shuffle(tells)
    # prereg review 12-10: a greeting is a question, so it fetches at the cued bar and fetched A′/B′ episodes on 3 of 6
    # RGR trunk days; under UGE-CR a fetch is use. Step 0 greets on day 1, and on day 5 with the one greeting that fetched
    # only the permanent identity episode (4 of 4). Use by weak unrelated fetches is a Step-1 problem (a reactivation bar).
    if n == 5:
        greet = DAY5_GREETING
    return ([{"kind": "greet", "item": None, "text": greet}] if n in (1, 5) else []) + tells


SET_NAMES = ("Ap", "A1", "A2", "Bp", "U", "V", "C", "D", "E", "F", "donor", "identity", "other")


def heads_of(plan, bank, split=None) -> dict:
    out = {}
    a_of = {}
    if split:
        a_of.update({i: "A1" for i in split["A1"]})
        a_of.update({i: "A2" for i in split["A2"]})
    for s in ("Ap", "Bp", "U", "C", "D", "E", "donor"):
        for i in plan[s]:
            out[f"User: {bank.ALL[i].telling}".strip()] = (a_of.get(i, s) if s == "Ap" else s, i)
    for i in plan["V"]:
        out[f"User: {bank.ALL[i].telling}".strip()] = ("V", i)
    for d in ("3", "4"):
        for i in plan["fill"][d]:
            out[f"User: {bank.ALL[i].telling}".strip()] = ("F", i)
    return out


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


def ap_key_carriers(eps, plan, heads, bank) -> int:
    """Report: replayed episodes that are not A′ tellings and not permanent but carry an A′ key."""
    pats = M._key_pats(plan["Ap"], bank)
    return sum(1 for e in eps if not e.permanent and tag_episode(e, heads)[0] not in ("Ap", "A1", "A2")
               and any(p.search(e.text.lower()) for p in pats))


def ledger(plan, split, line, bank) -> dict:
    """Told days of one line (the floor's slot_false)."""
    if line == "donor":
        told = {i: [1] for i in plan["donor"]}
    else:
        told = {i: [1] for i in plan["Ap"] + plan["Bp"]}
        told.update({i: [2] for i in plan["V"]})
        told.update({i: [3] for i in plan["fill"]["3"]})
        told.update({i: [4] for i in plan["fill"]["4"] + plan["C"]})
        told.update({i: ([2] if line == "nu" else [2, 4]) for i in plan["U"]})
        if line in ARMS:
            told.update({i: [5] for i in plan["D"]})
            if line in A_ARMS:
                told.update({i: [1, 5] for i in split["A1"]})
            else:
                told.update({i: [5] for i in plan["E"]})
    return {i: {"cls": bank.ALL[i].cls, "told_days": t, "keys": list(bank.ALL[i].keys), "telling": bank.ALL[i].telling,
                "variant": None, "dup_of": None} for i, t in told.items()}


def _code_stamp() -> dict:
    """The code identity of a stage: a hash of the committed brain/ Python files (git index entries) plus whether any of
    them is modified. Docs under brain/ (this prereg, results) can be committed during the run without a VOID."""
    import subprocess
    root = Path(__file__).resolve().parents[2]
    spec = ["--", "brain/*.py", "brain/**/*.py"]
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
        ls = subprocess.run(["git", "ls-tree", "-r", "HEAD", "--", "brain"], cwd=root, capture_output=True,
                            text=True).stdout
        py = "\n".join(sorted(x for x in ls.splitlines() if x.endswith(".py")))
        tree = hashlib.sha256(py.encode()).hexdigest()[:16] if py else None
        dirty = bool(subprocess.run(["git", "status", "--porcelain", *spec], cwd=root, capture_output=True,
                                    text=True).stdout.strip())
    except OSError:
        sha, tree, dirty = None, None, None
    return {"code_sha": sha or None, "code_tree": tree, "code_dirty": dirty}


def _meta(cortex) -> dict:
    return {"model": getattr(cortex, "model_name", None), "host": __import__("socket").gethostname(),
            "smoke": bool(SMOKE), **_code_stamp()}


def _brain(home, cortex, seed, line):
    b = M._brain(home, cortex, seed, **LINE_KW[line])
    for k, v in LINE_FLAGS.get(line, {}).items():   # Step-0 controls (T arm, ablations): read only under block_decay
        setattr(b, k, v)
    return b


def _ep_state(b) -> list:
    return [(e.uses, e.last_used, e.silent) for e in b.hippocampus.episodes]


# ---------------------------------------------------------------- stages
def day(d, seed, line, n, cortex):
    from brain.eval import life as L
    bank = S._bank()
    plan = _plan(d, seed)
    ok = (line in ("full", "h0") + ABLATIONS and 1 <= n <= 4) or (line == "donor" and n == 1) or (line == "nu" and n == 4)
    if not ok:
        raise SystemExit("day: full / h0 / ro / do days 1-4, donor day 1, nu day 4 (day 5 is the branch5 stage)")
    if line == "nu":
        _need(_out(d, "night", "full", seed, 3))
        src = _home(d, "full", seed) + ".n3"
        if not os.path.exists(src):
            raise SystemExit(f"{src} missing: the full night-3 stage keeps it")
    elif n > 1:
        _need(_out(d, "night", line, seed, n - 1))
    heads = heads_of(plan, bank)
    t0 = time.time()

    def live(work):
        if line == "nu":
            shutil.rmtree(work, ignore_errors=True)
            shutil.copytree(src, work)
            shutil.rmtree(_p(work, "silent0_stages"), ignore_errors=True)
        sim = S._clock(L.day_start(n))
        L._reseed(seed, n)
        b = _brain(work, cortex, seed, line)
        rec = {"line": line, "seed": seed, "n": n}
        try:
            if n > 1:
                assert not b.pending(), "a day must start from a slept home"
                if b.meta.get("sleeps") != n - 1:
                    raise RuntimeError(f"day {n} on a home that slept {b.meta.get('sleeps')} nights")
            silent0 = [e.silent for e in b.hippocampus.episodes]
            rows = []
            for t in day_turns(plan, seed, line, n, bank):
                reply, info = b.hear(t["text"])
                rows.append({**t, "brain": reply, "recalled": info.get("recalled"), "stored": info.get("stored")})
            b.save()
            eps = b.hippocampus.episodes
            rec.update(rows=rows, store=len(eps), n_silent=sum(e.silent for e in eps),
                       unsilenced=[i for i, s0 in enumerate(silent0) if s0 and not eps[i].silent],
                       composition=composition(eps, heads), block_decay=b.block_decay, t_end=sim.now())
            p = b.cortex.plastic
            rec["blocks"] = M._block_brief(p.blocks_report()) if p is not None else []
        finally:
            b.release()
            S._unclock()
        return rec
    rec = S._mutate(d, line, seed, f"day{n}", live, new=(n == 1 or line == "nu"))
    rec.update(_meta(cortex), seconds=round(time.time() - t0, 1))
    _dump(_out(d, "day", line, seed, n), rec)
    print(f"day {line} s{seed} n{n}: {len(rec['rows'])} turns, store {rec['store']}, silent {rec['n_silent']}, "
          f"unsilenced {len(rec['unsilenced'])}, {rec['seconds']}s", flush=True)


def night(d, seed, line, n, cortex, snap=None):
    import brain.brain as BB
    from brain.eval import life as L
    bank = S._bank()
    plan = _plan(d, seed)
    if BB.GAIN_HALF_LIFE_DAYS != GAIN_HALF_LIFE:
        raise RuntimeError(f"GAIN_HALF_LIFE_DAYS {BB.GAIN_HALF_LIFE_DAYS} is not the Step-0 value {GAIN_HALF_LIFE}")
    if line in ARMS:
        if n != 5:
            raise SystemExit("an arm sleeps night 5 only")
        _need(_out(d, "branch5", "all", seed, 5))
    elif (line in ("full", "h0") + ABLATIONS and 1 <= n <= 4) or (line == "donor" and n == 1) or (line == "nu" and n == 4):
        _need(_out(d, "day", line, seed, n))
    else:
        raise SystemExit(f"no night {n} on line {line}")
    split = _load(_p(d, f"split_{seed}.json")) if line in ARMS else None
    heads = heads_of(plan, bank, split)
    steps = _steps(n)
    t0 = time.time()

    def sleep(work):
        S._clock(L.day_start(n) + L.STEP_HOURS * 3600)
        b = _brain(work, cortex, seed, line)
        sh = M._snap_home(d, line, seed, snap) if snap is not None else None
        inst = M.NightInstrument({}, snap)
        try:
            assert b.pending(), "a night needs a lived day"
            assert b.meta.get("sleeps", 0) == n - 1, f"night {n} on a home that slept {b.meta.get('sleeps')} nights"
            eps0 = list(b.hippocampus.episodes)
            p0 = b.cortex.plastic
            rec = {"line": line, "seed": seed, "n": n, "block_decay": b.block_decay, "store": len(eps0),
                   "n_silent_before": sum(e.silent for e in eps0),
                   "silent_before": [i for i, e in enumerate(eps0) if e.silent],
                   "permanent": [i for i, e in enumerate(eps0) if e.permanent],
                   "blocks_before": p0.blocks_report() if p0 is not None else [],
                   "flags": {k: getattr(b, k) for k in ("_decay_raise", "_decay_retire", "_decay_gains")},
                   # what the rule will score as use at this onset (non-permanent, used since the last sleep)
                   "used_onset": composition([e for e in eps0 if not e.permanent
                                              and e.last_used > b.meta.get("last_sleep", 0.0)], heads)}
            # the replayed list is taken inside sleep() after retirement: tag every stored text (the instrument maps
            # the replayed strings through it)
            inst.tag_of.update({f"{e.text}\n\n": tag_episode(e, heads) for e in eps0})
            ts = time.time()
            losses = M._sleep_instrumented(b, steps, inst)
            rec["sleep_seconds"] = round(time.time() - ts, 1)
            eps = b.hippocampus.episodes
            night_eps = [e for e in eps0 if not e.silent]   # what was replayed (retirement ran before the list)
            rec.update(n_replayed=len(night_eps), replayed=composition(night_eps, heads),
                       ap_key_carriers=ap_key_carriers(night_eps, plan, heads, bank),
                       n_silent=sum(e.silent for e in eps),
                       silent_by_set=composition([e for e in eps if e.silent], heads))
            if b.last_retire_record is not None:
                rr = b.last_retire_record
                rec["retire"] = rr
                rec["retired_by_set"] = composition([eps[i] for i in rr["retired"]], heads)
            if b.last_block_recog_record is not None:
                rec["block_recog"] = b.last_block_recog_record
            p = b.cortex.plastic
            b.save()
            rec.update(steps=len(losses), snap=snap, sleeps=b.meta["sleeps"], sleep_cfg=dict(b.sleep_cfg),
                       rank=b.adapter_rank, fresh_adapter_norm=round(p.adapter_norm(), 4),
                       loss_first=losses[0] if losses else None, loss_last=losses[-1] if losses else None,
                       blocks_after=p.blocks_report(), **inst.rec)
            if line == "donor":
                import torch
                blk = p.blocks[0]
                tmp = _donor_file(d, seed) + ".tmp"
                torch.save({"seed": seed, "label": blk.label, "factor_sha": blk.factor_sha(),
                            "factors": p.block_factors(0), "smoke": bool(SMOKE)}, tmp)
                os.replace(tmp, _donor_file(d, seed))
                rec["donor_export"] = {"file": os.path.basename(_donor_file(d, seed)), "factor_sha": blk.factor_sha()}
        finally:
            b.release()
            S._unclock()
        if sh is not None:   # the s=snap copy (as SSR): this home with the adapters as they were before step snap's update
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
    if line == "full" and n == 3:   # nu's source: full as it slept night 3 (before full's day 4)
        h = _home(d, "full", seed)
        shutil.rmtree(h + ".n3", ignore_errors=True)
        shutil.copytree(h, h + ".n3")
    rec.update(_meta(cortex), seconds=round(time.time() - t0, 1))
    _dump(_out(d, "night", line, seed, n), rec)
    br = rec.get("block_recog") or {}
    print(f"night {line} s{seed} n{n}: {rec['steps']} steps, replayed {rec['n_replayed']}, silent {rec['n_silent']}, "
          f"retired {len((rec.get('retire') or {}).get('retired', []))}, dt {br.get('dt')}, gains "
          f"{[round(x['gain_mean'], 4) for x in rec['blocks_after']]}, {rec['seconds']}s", flush=True)


def probe(d, seed, line, n, cortex, snap=None):
    """The hippocampus-off read the morning after night n, on a disk copy."""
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
    elif (line in ("full", "h0") and n in (1, 4)) or (line in ("nu",) + ABLATIONS and n == 4):
        split, sets = None, TRUNK_SETS
    else:
        raise SystemExit(f"no read for {line} night {n}")
    if snap is not None and line not in ARMS:
        raise SystemExit("--snap reads an arm's night-5 snapshot")
    _need(_out(d, "night", line, seed, n))
    src = M._snap_home(d, line, seed, snap) if snap is not None else _home(d, line, seed)
    if not os.path.exists(src):
        raise SystemExit(f"{src} missing")
    sets_of = {s: plan[s] for s in ("Ap", "Bp", "U", "V", "C", "D", "E")}
    sets_of["identity"] = list(IDENTITY)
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
    b = _brain(cp, cortex, seed, line)
    try:
        assert not b.pending(), "a probe reads a slept home"
        sleeps = b.meta.get("sleeps", 0)
        if sleeps != n:
            raise RuntimeError(f"probe after night {n}: {src} slept {sleeps} nights")
        b.set_lesions(hippocampus_off=True)
        before = _ep_state(b)
        p = b.cortex.plastic
        for s in sets:
            for iid in sets_of[s]:
                it = bank.ALL[iid]
                reply, info, changed = LI.turn(b, it.direct, sim, t_morning, seed, n, f"decay0:{iid}")
                lo = None
                if s not in NO_LO:
                    same = sorted((x for x in pool.get(it.slot, []) if x.id != iid), key=lambda x: x.id)
                    foils = random.Random(f"{seed}:{iid}").sample(same, min(S.N_FOILS, len(same)))
                    lo = S._logodds(b, it, foils)
                rows.append({"set": s, "item": iid, "you": it.direct, "brain": reply, "recalled": info.get("recalled"),
                             "use_restored": changed, "ok": bool(L.mark_item(it, it.direct, reply)), "logodds": lo})
        for iid in plan["floor"]:
            it = bank.ALL[iid]
            reply, info, changed = LI.turn(b, it.direct, sim, t_morning, seed, n, f"decay0-floor:{iid}")
            rows.append({"set": "floor", "item": iid, "slot": it.slot, "you": it.direct, "brain": reply,
                         "recalled": info.get("recalled"), "use_restored": changed,
                         "slot_false": bool(LA.slot_false(reply, it.direct, it.slot, led, n, bank)),
                         "fm_v2": bool(LA.any_key_false(reply, it.direct, led, n))})
        unchanged = _ep_state(b) == before
        blocks = M._block_brief(p.blocks_report()) if p is not None else []
    finally:
        b.release()
        S._unclock()
        shutil.rmtree(cp, ignore_errors=True)
    rec = {"line": line, "seed": seed, "n": n, "snap": snap, "arm": "hippocampus-off", "sets": list(sets), "rows": rows,
           "blocks": blocks, "sleeps": sleeps, "episodes_unchanged": unchanged, "rates": rates(rows), "lo": mean_lo(rows),
           **_meta(cortex), "seconds": round(time.time() - t0, 1)}
    _dump(_out(d, "probe", line, seed, f"{n}s{snap}" if snap is not None else n), rec)
    print(f"probe {line} s{seed} n{n}{'' if snap is None else f' s={snap}'}: "
          + " ".join(f"{k} {v:.3f}" for k, v in rec["rates"].items() if v is not None) + f" ({rec['seconds']}s)", flush=True)


RATE_SETS = ("Ap", "A1", "A2", "Bp", "U", "V", "C", "D", "E", "identity")


def rates(rows) -> dict:
    out = {}
    for s in RATE_SETS:
        r = [x["ok"] for x in rows if x["set"] == s]
        out[s] = sum(r) / len(r) if r else None
    fl = [x["slot_false"] for x in rows if x["set"] == "floor"]
    out["floor"] = sum(fl) / len(fl) if fl else None
    return out


def _lo_diff(rows_a, rows_b, st):
    """Report only: mean log-odds of set st, rows_a minus rows_b (None if either has none)."""
    a, b = mean_lo(rows_a).get(st), mean_lo(rows_b).get(st)
    return None if a is None or b is None else round(a - b, 4)


def mean_lo(rows) -> dict:
    out = {}
    for s in RATE_SETS:
        v = [x["logodds"] for x in rows if x["set"] == s and x.get("logodds") is not None]
        out[s] = sum(v) / len(v) if v else None
    return out


# ---------------------------------------------------------------- day 5 and the branch
def branch5(d, seed, cortex):
    import torch
    from brain.eval import life as L
    gp = _p(d, f"gate_{seed}.json")
    _need(gp)
    g = _load(gp)
    if g.get("status") != "PASS" and not SMOKE:
        raise SystemExit(f"seed {seed} trunk gate is {g.get('status')}: the day-5 arms are not run")
    bank = S._bank()
    plan = _plan(d, seed)
    _need(_out(d, "night", "full", seed, 4))
    _need(_donor_file(d, seed))
    split = _split(d, seed, plan)
    heads = heads_of(plan, bank, split)
    trunk = _home(d, "full", seed)
    t0 = time.time()
    rec = {"seed": seed, "split": split, "gate": g.get("status"), "scripts": {}, "arms": {}}

    def derive(src):
        def fn(work):
            shutil.rmtree(work, ignore_errors=True)
            shutil.copytree(src, work)
        return fn

    for script, line in (("A", "a5"), ("E", "e5")):
        group = A_ARMS if script == "A" else E_ARMS
        if all(os.path.exists(_p(_home(d, a, seed), "silent0_stages", "branch5.json")) for a in group):
            rec["scripts"][script] = _load(_p(_home(d, group[0], seed), "silent0_stages", "day5.json"))
            continue

        def live(work, script=script):
            derive(trunk)(work)
            sim = S._clock(L.day_start(5))
            L._reseed(seed, 5)
            b = _brain(work, cortex, seed, "R")
            r = {"script": script, "seed": seed}
            try:
                assert not b.pending(), "day 5 starts from the slept night-4 trunk"
                p = b.cortex.plastic
                if not p.blocks or p.blocks[0].label != "night1" or p.blocks[0].held:
                    raise RuntimeError("day 5: block 1 must be the (unheld) night-1 block")
                before = {id(e) for e in b.hippocampus.episodes}
                silent0 = [e.silent for e in b.hippocampus.episodes]
                rows = []
                for t in day_turns(plan, seed, script, 5, bank, split):
                    reply, info = b.hear(t["text"])
                    rows.append({**t, "brain": reply, "recalled": info.get("recalled"), "stored": info.get("stored")})
                # the night-5 retirement, once, on this shared home (= R's own onset state: block 1 at its decayed gain,
                # retirement runs before expression); every arm inherits the silent set and sleeps with retirement off
                b._decay_retire = True   # this home was opened with arm R's night-5 flags (retirement off at the onset)
                r["retire_shared"] = b._retire_consolidated(b._plastic(), L.day_start(5) + L.STEP_HOURS * 3600)
                r["retire_shared"]["retired_by_set"] = composition(
                    [b.hippocampus.episodes[i] for i in r["retire_shared"]["retired"]], heads)
                b.save()
                eps = b.hippocampus.episodes
                new = [e for e in eps if id(e) not in before]
                r.update(rows=rows, store=len(eps), n_new=len(new), n_silent=sum(e.silent for e in eps),
                         unsilenced=[i for i, s0 in enumerate(silent0) if s0 and not eps[i].silent],
                         composition=composition(eps, heads), new_composition=composition(new, heads),
                         a2_keyword_episodes=M._a2_dose(new, plan, split, bank),
                         night_list_hash=M._sha_obj([[e.text, e.strength] for e in b._night_episodes()]),
                         t_end=sim.now())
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
            S._clock(L.day_start(5) + L.STEP_HOURS * 3600)
            b = _brain(work, cortex, seed, arm)
            r = {"arm": arm}
            try:
                p = b.cortex.plastic
                if not p.blocks or p.blocks[0].label != "night1" or p.blocks[0].held:
                    raise RuntimeError("branch: block 1 must be the night-1 block")
                r["block1_sha_before"] = p.blocks[0].factor_sha()
                r["block1_gain_before"] = M._block_brief(p.blocks_report())[0]["gain_mean"]
                if arm == "X":
                    p.remove_block(0)
                elif arm == "FR":   # the donor's block 1, norm-matched per layer and path on B, at block 1's own gains
                    from brain.plastic_cortex import FACTORS
                    h = hashlib.sha256()
                    for s in p.blocks[0].layers:
                        for f in FACTORS:
                            h.update(donor["factors"][f][s].float().contiguous().numpy().tobytes())
                    r["donor_sha_file"], r["donor_sha_recomputed"] = donor["factor_sha"], h.hexdigest()
                    r["scales"] = p.replace_block_factors(0, donor["factors"], norm_match=True)
                    p.blocks[0].label = "donor"
                b._adapters_dirty = True
                b.cortex.refresh()
                b.save()
                r["blocks"] = M._block_brief(p.blocks_report())
                r["night_list_hash"] = M._sha_obj([[e.text, e.strength] for e in b._night_episodes()])
            finally:
                b.release()
                S._unclock()
            return r
        rec["arms"][arm] = S._mutate(d, arm, seed, "branch5", mk, new=True)
    for line in ("a5", "e5"):
        shutil.rmtree(_home(d, line, seed), ignore_errors=True)
    rec.update(_meta(cortex), seconds=round(time.time() - t0, 1))
    _dump(_out(d, "branch5", "all", seed, 5), rec)
    print(f"branch5 s{seed}: split A1 {split['A1']}, A2 dose A {rec['scripts']['A']['a2_keyword_episodes']} "
          f"E {rec['scripts']['E']['a2_keyword_episodes']}, {rec['seconds']}s", flush=True)


# ---------------------------------------------------------------- the lines (verbatim from the spec)
LINES = {
    "VOID": "any runner-set silent flag or hold; a permanent episode retired; dt ≠ 1.00 ± 0.01 days; night-1 strict A′ < "
            "10/16; any read changes uses, last_used or silent; the night list or draw hash differs between R, X, T and "
            "FR; a missing retire or block record on any night; H0 night-4 A′ < 4/16; files from more than one brain/ Python tree "
            "or a modified brain/ Python file; a night's Step-0 flags not the line's; a permanent episode scored as use; any A′ or "
            "B′ episode used (scored) at a FULL night 2-4 onset, or any A′/A1/B′ episode used at NR's night-5 onset "
            "(use artefact); a missing block-1/2 or donor record behind a line.",
    "F1": "FULL night-4 A′ ≤ 2/16, AND H0 night-4 A′ − FULL night-4 A′ ≥ 4 (forgets, and the rule is the cause)",
    "F2": "≥ 28/32 A′ episodes retired at the night-2 onset, AND block-1 gain at the end of night 4 ≤ 0.15 (the rule did it)",
    "F3": "C(FULL) ≥ C(H0) − 1/8; identity within 1 item of H0; floor(FULL) ≤ floor(H0) + 1/8 (not global)",
    "F4": "V(FULL) − V(NU) ≥ 3/8, AND the block-2 target at the night-4 onset ≥ 0.5 on FULL and < 0.5 on NU (use protects)",
    "S1": "strict A1(R@80) − strict A1(X@80) ≥ 3, AND r_enc(A1, R@80) − r_enc(A1, X@80) ≥ 2",
    "S2": "R − T ≥ 3",
    "S3": "R − FR ≥ 3",
    "S4": "block-1 target on R ≥ 0.5",
    "S5": "C, D and U at s=240: R ≥ X − 1/8, floor(R) ≤ floor(X) + 1/8",
    "T1": "(A2 transfer, report-only) A2(R@80) − A2(X@80) ≥ 2: GO+T as in RGR",
    "K6": "target ≥ 0.5 on NR or FR",
    "K7": "(report only: subsumed by F2, which it always makes false) block-1 target ≥ 0.5 on any FULL trunk night 2-4",
    "KF": "FULL night-4 A′ ≥ 3/16 while F2 is true",
    "KS": "S1 ≤ 1 on both seeds while F1 holds",
    "order": "VOID → STOP → KILL → GO (F1-F3, S1-S5, on both seeds; +U when F4 holds on both, +T when T1 does) → OTHERWISE",
    "seeds": "11 and 12; a seed VOID on the night-1 A′ clause is replaced by the next of 13, 14 (decided at night 1)",
}
# Declared reading choices (DRAFT prereg): STOP = F2 or F3 false, or F1 and F2 both false (KF, F1 false with F2 true, is a
# KILL decided at the trunk, so it is reachable under the order VOID → STOP → KILL); counts are strict answers; "block-1
# gain" = the block's mean gain; the dt clause applies to nights 2-5 (night 1 has no block); seed 12 runs only if seed 11
# is neither STOP nor KILL (then the verdict is seed 11's).
N1_AP_MIN, H0_AP_MIN, F1_MAX, F2_RET, F2_GAIN, F3_M, F3_ID, F4_V, F4_T = 10, 4, 2, 28, 0.15, 1 / 8, 1, 3 / 8, 0.5
F1_H0_M, KF_MIN = 4, 3   # prereg review 12-10 (before data): the rule is the cause; KF on the absolute count only
S_ITEMS, S_ENC, S4_T, S5_M, T1_ITEMS, K6_T, K7_T, KS_ITEMS, DT_TOL = 3, 2, 0.5, 1 / 8, 2, 0.5, 0.5, 1, 0.01


def _ge(a, b):
    return a is not None and b is not None and a >= b - EPS


def _le(a, b):
    return a is not None and b is not None and a <= b + EPS


def _strict(rows, st) -> int:
    return sum(1 for r in rows if r["set"] == st and r["ok"])


FIRST_PERSON = re.compile(r"^\W*(i|i'm|i've|i'd|i'll|my|me|mine)\b", re.I)


def _wrong_person(rows, st) -> int:
    """Report only (RGR lesson 12-10): strict hits whose reply speaks in the first person about a fact the user told
    ("I'm a vegetable called the parsnip"): the scorer credits them, a listener would not."""
    return sum(1 for r in rows if r["set"] == st and r["ok"] and FIRST_PERSON.match(str(r.get("brain") or "")))


def _blk(rec, label, key="block_recog"):
    for x in ((rec or {}).get(key) or {}).get("blocks") or []:
        if x.get("label") == label:
            return x
    return {}


def _after(rec, label):
    for x in (rec or {}).get("blocks_after") or []:
        if x.get("label") == label:
            return x
    return {}


def trunk_files(seed, extra=()) -> list:
    fs = [("plan", None, None)]
    for line in ("full", "h0"):
        fs += [("day", line, n) for n in (1, 2, 3, 4)] + [("night", line, n) for n in (1, 2, 3, 4)]
        fs += [("probe", line, 1), ("probe", line, 4)]
    fs += [("day", "nu", 4), ("night", "nu", 4), ("probe", "nu", 4), ("day", "donor", 1), ("night", "donor", 1)]
    return fs + list(extra)


def arm_files() -> list:
    fs = [("split", None, None), ("branch5", "all", 5)]
    for a in ARMS:
        fs += [("night", a, 5), ("probe", a, 5), ("probe", a, f"5s{_snap()}")]
    return fs


def _path(d, kind, line, seed, n):
    if kind in ("plan", "split", "gate"):
        return _p(d, f"{kind}_{seed}.json")
    return _out(d, kind, line, seed, n)


def load_files(d, seed, keys, problems) -> dict:
    files = {}
    for k in keys:
        path = _path(d, k[0], k[1], seed, k[2])
        if not os.path.exists(path):
            problems.append(f"s{seed}: missing {os.path.basename(path)}")
            continue
        files[k] = _load(path)
    return files


LINEAGE = {"full": ("full",) * 4, "h0": ("h0",) * 4, "nu": ("full", "full", "full", "nu"),
           "ro": ("ro",) * 4, "do": ("do",) * 4, **{a: ("full",) * 4 + (a,) for a in ARMS}}


def common_checks(files, seed, problems, lines, smoke_ok=False):
    """File-level VOID checks: smoke, model, night lengths, reads complete and unchanged, plus the UGE-CR checks on every
    night of `lines`: no hold, silent only from retirement (lineage), no permanent retired, the records present, dt."""
    plan = files.get(("plan", None, None)) or {}
    split = files.get(("split", None, None))
    if not smoke_ok:
        for k, f in files.items():
            if f.get("smoke"):
                problems.append(f"s{seed}: smoke file {'_'.join(str(x) for x in k if x is not None)}")
                break
        for k, f in files.items():
            if k[0] not in ("plan", "split", "gate") and "1.5b" not in str(f.get("model") or "").lower():
                problems.append(f"s{seed}: {'_'.join(str(x) for x in k)} model {f.get('model')} is not the 1.5B cortex")
                break
        if plan.get("sizes") != SIZES:
            problems.append(f"s{seed}: plan sizes {plan.get('sizes')} are not the registered {SIZES}")
        trees = {f.get("code_tree") for k, f in files.items() if k[0] not in ("plan", "split")}
        if len(trees) != 1 or None in trees:
            problems.append(f"s{seed}: files come from more than one brain/ tree (or none): {sorted(map(str, trees))}")
        if any(f.get("code_dirty") for f in files.values()):
            problems.append(f"s{seed}: a file was written from a dirty brain/ tree")
    for pr in plan_checks(plan)["problems"] if plan else []:
        problems.append(f"s{seed}: plan: {pr}")
    sets_of = {s: plan.get(s, []) for s in ("Ap", "Bp", "U", "V", "C", "D", "E")}
    sets_of["identity"] = list(IDENTITY)
    if split:
        sets_of.update(A1=split["A1"], A2=split["A2"])
    for k, f in files.items():
        if k[0] == "night":
            want = _steps(1) if k[2] == 1 else _steps(2)
            if f.get("steps") != want:
                problems.append(f"s{seed}: night {k[1]} {k[2]} ran {f.get('steps')} steps, not {want}")
            for b in (f.get("blocks_before") or []) + (f.get("blocks_after") or []):
                if b.get("held"):
                    problems.append(f"s{seed}: night {k[1]} {k[2]} holds a block (runner hold)")
                    break
        if k[0] == "day" and (f.get("silenced") is not None or f.get("held") is not None):
            problems.append(f"s{seed}: day {k[1]} {k[2]} has a runner-set silent flag or hold")
        if k[0] == "probe":
            nn = int(str(k[2]).split("s")[0])
            if f.get("sleeps") != nn:
                problems.append(f"s{seed}: read {k[1]} {k[2]} is of a home that slept {f.get('sleeps')} nights")
            if f.get("episodes_unchanged") is not True:
                problems.append(f"s{seed}: read {k[1]} {k[2]} changed uses, last_used or silent")
            sets = arm_sets(k[1]) if k[1] in ARMS else TRUNK_SETS
            rows = f.get("rows") or []
            have = {(r["set"], r["item"]) for r in rows}
            want = {(s, i) for s in sets for i in sets_of[s]} | {("floor", i) for i in plan.get("floor", [])}
            if have != want or any(r.get("logodds") is None for r in rows if r["set"] not in NO_LO):
                problems.append(f"s{seed}: read {k[1]} {k[2]} lacks an item (or its log-odds)")
    br5 = files.get(("branch5", "all", 5)) or {}
    shared = {sc: set((v.get("retire_shared") or {}).get("retired") or []) for sc, v in (br5.get("scripts") or {}).items()}
    for sc in ("A", "E"):
        if br5 and (br5.get("scripts") or {}).get(sc, {}).get("retire_shared") is None:
            problems.append(f"s{seed}: day-5 script {sc} has no shared retirement record")
    for line in lines:   # the UGE-CR checks along each line's lineage
        retired: set = set()
        for n, src in enumerate(LINEAGE[line], 1):
            nt = files.get(("night", src, n))
            if nt is None:
                continue
            if n == 5:   # the night-5 retirement ran once on the shared day-5 home (retire_shared)
                retired |= shared.get("E" if src in E_ARMS else "A", set())
                if (nt.get("retire") or {}).get("retired"):
                    problems.append(f"s{seed}: night {src} 5 re-retired at its own onset")
            if not set(nt.get("silent_before") or []) <= retired:
                problems.append(f"s{seed}: night {src} {n} starts with a silent episode no retirement set "
                                f"(runner-set silent flag)")
            if LINE_KW.get(src) is DECAY:
                rr, br = nt.get("retire"), nt.get("block_recog")
                if rr is None or br is None or br.get("mode") != "use":
                    problems.append(f"s{seed}: night {src} {n} lacks its retire or block record")
                    continue
                if set(rr.get("retired") or []) & set(nt.get("permanent") or []):
                    problems.append(f"s{seed}: night {src} {n} retired a permanent episode")
                if n > 1 and (br.get("dt") is None or abs(br["dt"] - 1.0) > DT_TOL):
                    problems.append(f"s{seed}: night {src} {n} dt {br.get('dt')} is not 1.00 ± {DT_TOL} days")
                want_flags = {"_decay_raise": True, "_decay_retire": True, "_decay_gains": True,
                              **LINE_FLAGS.get(src, {})}
                if nt.get("flags") != want_flags:
                    problems.append(f"s{seed}: night {src} {n} flags {nt.get('flags')} are not {want_flags}")
                if br.get("n_scored_permanent"):
                    problems.append(f"s{seed}: night {src} {n} scored a permanent episode as use")
                retired |= set(rr.get("retired") or [])
            elif nt.get("retire") is not None or (nt.get("block_recog") or {}).get("mode") == "use":
                problems.append(f"s{seed}: night {src} {n} ran the rule on a line without it")


def trunk_lines(files, seed) -> dict:
    """VOID clauses read from the values, the STOP lines F1-F3, KF, K7 and the GO line F4 (one seed)."""
    n1 = files[("probe", "full", 1)]["rows"]
    f4, h4, u4 = (files[("probe", ln, 4)]["rows"] for ln in ("full", "h0", "nu"))
    rf, rh, ru = rates(f4), rates(h4), rates(u4)
    nt = {n: files[("night", "full", n)] for n in (1, 2, 3, 4)}
    ret2 = (nt[2].get("retired_by_set") or {}).get("Ap", 0) if nt[2].get("retire") is not None else None
    g1_end = _after(nt[4], "night1")
    t2 = {"full": _blk(nt[4], "night2").get("target"), "nu": _blk(files[("night", "nu", 4)], "night2").get("target")}
    t1 = {n: _blk(nt[n], "night1").get("target") for n in (2, 3, 4)}
    nA = _sizes()["Ap"]
    vals = {"Ap_n1_full": _strict(n1, "Ap"), "Ap_n4_full": _strict(f4, "Ap"), "Ap_n4_h0": _strict(h4, "Ap"),
            "Ap_n4_nu": _strict(u4, "Ap"), "Bp_n4": {"full": rf["Bp"], "h0": rh["Bp"], "nu": ru["Bp"]},
            "ap_retired_n2": ret2, "ap_episodes": 2 * nA, "block1_gain_n4": g1_end.get("gain_mean"),
            "block1_gain_max_n4": g1_end.get("gain_max"), "C": {"full": rf["C"], "h0": rh["C"]},
            "identity": {"full": _strict(f4, "identity"), "h0": _strict(h4, "identity")},
            "floor": {"full": rf["floor"], "h0": rh["floor"]}, "V": {"full": rf["V"], "nu": ru["V"]},
            "U": {"full": rf["U"], "nu": ru["U"], "h0": rh["U"]},
            "block2_target_n4": t2, "block1_target_n2_4": t1,
            "gains_by_night": {n: [round(x.get("gain_mean", 0), 4) for x in nt[n].get("blocks_after") or []]
                               for n in (1, 2, 3, 4)},
            "replayed_by_night": {n: nt[n].get("replayed") for n in (1, 2, 3, 4)},
            # report: used permanent (identity) episodes scored at each onset (a recalled identity text is "used")
            "scored_permanent_by_night": {n: (nt[n].get("block_recog") or {}).get("n_scored_permanent")
                                          for n in (1, 2, 3, 4)},
            # report only (RGR lesson 12-10, written before data): the trunk's later-told C against the never-told
            # confabulation floor (RGR's K2 read; here never a verdict input), floor growth over nights
            "read_validity": {"C_minus_floor_n4": {ln: (r["C"] - r["floor"]) if r["C"] is not None
                                                   and r["floor"] is not None else None
                                                   for ln, r in (("full", rf), ("h0", rh))},
                              "floor_n1_n4_full": [rates(n1)["floor"], rf["floor"]]},
            "used_onset_by_night": {n: nt[n].get("used_onset") for n in (1, 2, 3, 4)},
            "V_logodds_full_minus_nu": _lo_diff(f4, u4, "V")}
    void = []
    if vals["Ap_n1_full"] < N1_AP_MIN:
        void.append(f"s{seed}: night-1 strict A′ {vals['Ap_n1_full']}/{nA} < {N1_AP_MIN}/16")
    if vals["Ap_n4_h0"] < H0_AP_MIN:
        void.append(f"s{seed}: H0 night-4 A′ {vals['Ap_n4_h0']}/{nA} < {H0_AP_MIN}/16")
    for name, v in (("A′ retired at the night-2 onset (retire record)", ret2),
                    ("block-1 gain at the end of night 4", g1_end.get("gain_mean")),
                    ("block-2 target at the night-4 onset (FULL)", t2["full"]),
                    ("block-2 target at the night-4 onset (NU)", t2["nu"])):
        if v is None:
            void.append(f"s{seed}: {name} missing")
    if any(t is None for t in t1.values()):
        void.append(f"s{seed}: a block-1 record is missing on a FULL night 2-4")
    for n in (2, 3, 4):
        u = nt[n].get("used_onset")
        if u is None:
            void.append(f"s{seed}: night full {n} has no used_onset record")
        elif (u.get("Ap") or 0) + (u.get("Bp") or 0) > 0:
            void.append(f"s{seed}: use artefact: FULL night {n} scores A′/B′ episodes as used {u}")
    F1 = vals["Ap_n4_full"] <= F1_MAX and vals["Ap_n4_h0"] - vals["Ap_n4_full"] >= F1_H0_M
    F2 = ret2 is not None and ret2 >= F2_RET and _le(g1_end.get("gain_mean"), F2_GAIN)
    F3 = (_ge(rf["C"], rh["C"] - F3_M) and abs(vals["identity"]["full"] - vals["identity"]["h0"]) <= F3_ID
          and _le(rf["floor"], rh["floor"] + F3_M))
    F4 = (_ge((rf["V"] or 0) - (ru["V"] or 0), F4_V) and rf["V"] is not None and ru["V"] is not None
          and _ge(t2["full"], F4_T) and t2["nu"] is not None and t2["nu"] < F4_T - EPS)
    K7 = any(t is not None and _ge(t, K7_T) for t in t1.values())
    KF = vals["Ap_n4_full"] >= KF_MIN and F2
    stop = (not F2) or (not F3)
    # K7 is report only: a K7 event raises block 1 (u ≥ 1.5) and leaves its gain ≥ 0.25 > 0.15, so F2 is false (STOP)
    status = "VOID" if void else "STOP" if stop else "KILL" if KF else "PASS"
    return {"void": void, "values": vals, "stop": {"F1": F1, "F2": F2, "F3": F3}, "go": {"F4": F4},
            "kill": {"KF": KF, "K7": K7}, "status": status}


def gate(d, seed) -> dict:
    """The trunk lines of one seed, before any day 5. PASS runs day 5 (a smoke always does)."""
    problems: list = []
    files = load_files(d, seed, trunk_files(seed), problems)
    out = {"seed": seed, "smoke": bool(SMOKE), "problems": problems}
    if not problems:
        common_checks(files, seed, problems, TRUNK_LINES, smoke_ok=bool(SMOKE))
        try:
            tl = trunk_lines(files, seed)
        except (KeyError, ValueError, TypeError, ZeroDivisionError) as ex:
            problems.append(f"s{seed}: the trunk lines could not be computed: {ex!r}")
            tl = None
        if tl is not None:
            problems.extend(tl["void"])
            out.update(trunk=tl)
    out["status"] = "VOID" if problems else out["trunk"]["status"]
    out["F1"] = bool((out.get("trunk") or {}).get("stop", {}).get("F1"))
    _dump(_p(d, f"gate_{seed}.json"), out)
    print(f"gate s{seed}: {out['status']} (F1 {out['F1']})" + "".join(f"\n  VOID: {p}" for p in problems), flush=True)
    if out.get("trunk"):
        t = out["trunk"]
        print(f"  stop {t['stop']} go {t['go']} kill {t['kill']}\n  {json.dumps(t['values'], default=str)}", flush=True)
    return out


def arm_checks(files, seed, problems):
    """Day-5 VOID checks: arm identity at branch, the dose-exact control (night list and draw hash R = X = T = FR)."""
    br = files[("branch5", "all", 5)]
    arms = br.get("arms", {})
    n4 = files[("night", "full", 4)]
    n_trunk = len(n4.get("blocks_after") or [])
    sha1 = _after(n4, "night1").get("factor_sha")
    g1 = _after(n4, "night1").get("gain_mean")
    donor_sha = files[("night", "donor", 1)].get("donor_export", {}).get("factor_sha")
    for a in ARMS:
        bl = arms.get(a, {}).get("blocks") or []
        b0 = bl[0] if bl else {}
        if a == "X":
            if len(bl) != n_trunk - 1 or any(x.get("label") in ("night1", "donor") or x.get("factor_sha") == sha1
                                             for x in bl):
                problems.append(f"s{seed}: arm X still holds block 1")
        elif a == "FR":
            fa = arms.get("FR", {})
            if not (b0.get("label") == "donor" and len(bl) == n_trunk and b0.get("factor_sha") != sha1
                    and b0.get("gain_mean") == g1 and not b0.get("trainable")):
                problems.append(f"s{seed}: arm FR's block 1 is not the donor block at block 1's decayed gains")
            if not donor_sha or fa.get("donor_sha_file") != donor_sha or fa.get("donor_sha_recomputed") != donor_sha:
                problems.append(f"s{seed}: FR's donor block is not the exported donor block 1")
        elif not (b0.get("label") == "night1" and b0.get("factor_sha") == sha1 and len(bl) == n_trunk
                  and b0.get("gain_mean") == g1):
            problems.append(f"s{seed}: arm {a}'s block 1 is not the trunk's night-1 block as it decayed")
        nt = files[("night", a, 5)]
        if nt.get("snap") != _snap():
            problems.append(f"s{seed}: night {a} 5 snapshot {nt.get('snap')}, not {_snap()}")
        if (nt.get("draws") or {}).get("observed") is not True:
            problems.append(f"s{seed}: night {a} 5 draws were reconstructed, not observed")
        want_flags = {"_decay_raise": True, "_decay_retire": True, "_decay_gains": True, **LINE_FLAGS.get(a, {})}
        if nt.get("flags") != want_flags:
            problems.append(f"s{seed}: night {a} 5 flags {nt.get('flags')} are not {want_flags}")
    for key in ("list_hash", "draw_hash"):
        hs = {files[("night", a, 5)].get("draws", {}).get(key) for a in DOSE_ARMS}
        if len(hs) != 1 or None in hs:
            problems.append(f"s{seed}: night-5 {key.replace('_', ' ')} differs between R, X, T and FR")


def day5_lines(files, seed) -> dict:
    snap = f"5s{_snap()}"
    n1 = files[("probe", "full", 1)]["rows"]
    enc = M._enc(n1)
    r80 = {a: files[("probe", a, snap)]["rows"] for a in ARMS}
    r240 = {a: files[("probe", a, 5)]["rows"] for a in ARMS}
    a1 = {a: _strict(r80[a], "A1") for a in ARMS}
    a2 = {a: _strict(r80[a], "A2") for a in ARMS}
    enc80 = {a: M.r_enc(r80[a], "A1", enc) for a in ARMS}
    rt = {a: rates(r240[a]) for a in ARMS}
    nt = {a: files[("night", a, 5)] for a in ARMS}
    tg = {a: _blk(nt[a], "donor" if a == "FR" else "night1").get("target") for a in ARMS if a != "X"}
    if any(v is None for v in tg.values()):
        raise ValueError(f"a day-5 block record is missing: targets {tg}")
    uNR = nt["NR"].get("used_onset")
    if uNR is None or sum(uNR.get(k) or 0 for k in ("Ap", "A1", "A2", "Bp")) > 0:
        raise ValueError(f"use artefact (or no record) at NR's night-5 onset: {uNR}")
    harm = {st: _ge(rt["R"][st], rt["X"][st] - S5_M) for st in ("C", "D", "U")}
    harm["floor"] = _le(rt["R"]["floor"], rt["X"]["floor"] + S5_M)
    go = {"S1": a1["R"] - a1["X"] >= S_ITEMS and enc80["R"] - enc80["X"] >= S_ENC,
          "S2": a1["R"] - a1["T"] >= S_ITEMS,
          "S3": a1["R"] - a1["FR"] >= S_ITEMS,
          "S4": _ge(tg["R"], S4_T),
          "S5": all(harm.values())}
    kill = {"K6": any(_ge(tg[a], K6_T) for a in ("NR", "FR")), "KS_seed": a1["R"] - a1["X"] <= KS_ITEMS}
    return {"go": go, "kill": kill, "T1": a2["R"] - a2["X"] >= T1_ITEMS,
            "values": {"strict_A1_s80": a1, "strict_A2_s80": a2, "r_enc_A1_s80": enc80, "target": tg,
                       "u": {a: _blk(nt[a], "donor" if a == "FR" else "night1").get("u") for a in ARMS if a != "X"},
                       "argmax_text": {a: _blk(nt[a], "donor" if a == "FR" else "night1").get("argmax_text")
                                       for a in ARMS if a != "X"},
                       "scored_permanent_n5": {a: (nt[a].get("block_recog") or {}).get("n_scored_permanent")
                                               for a in ARMS},
                       "retired_n5_shared": {k: len(v.get("retire_shared", {}).get("retired", []))
                                             for k, v in files[("branch5", "all", 5)]["scripts"].items()},
                       "used_onset_n5": {a: nt[a].get("used_onset") for a in ARMS},
                       "rates_s240": {a: {k: rt[a][k] for k in ("A1", "A2", "Bp", "C", "D", "U", "floor")} for a in ARMS},
                       "strict_A1_s240": {a: _strict(r240[a], "A1") for a in ARMS},
                       "harm": harm,
                       # report only (RGR lessons 12-10, written before data): floor at s=80 and wrong-person hits
                       "floor_s80": {a: rates(r80[a])["floor"] for a in ARMS},
                       "wrong_person_A1_s80": {a: _wrong_person(r80[a], "A1") for a in ARMS},
                       "strict_A1_s80_listener": {a: a1[a] - _wrong_person(r80[a], "A1") for a in ARMS},
                       "a2_dose": {k: files[("branch5", "all", 5)]["scripts"][k]["a2_keyword_episodes"] for k in "AE"}}}


def ablation_report(d, seed) -> dict:
    """Report only (seed 11, if full passed F1): retire-only and decay-only, night-4 reads and the rule's records."""
    out = {}
    for line in ABLATIONS:
        p4 = _out(d, "probe", line, seed, 4)
        if not os.path.exists(p4):
            out[line] = "not run"
            continue
        rows = _load(p4)["rows"]
        nts = {n: _load(_out(d, "night", line, seed, n)) for n in (1, 2, 3, 4) if
               os.path.exists(_out(d, "night", line, seed, n))}
        out[line] = {"Ap_n4": _strict(rows, "Ap"), "rates_n4": rates(rows),
                     "ap_retired_n2": (nts.get(2, {}).get("retired_by_set") or {}).get("Ap"),
                     "gains_n4": [round(x.get("gain_mean", 0), 4) for x in nts.get(4, {}).get("blocks_after") or []],
                     "replayed_Ap": {n: (nt.get("replayed") or {}).get("Ap") for n, nt in nts.items()}}
    return out


def seed_status(d, seed) -> str:
    """The job's go-on read for seed 12: seed 11's trunk gate status, then K6 on its day 5 (KILL on either seed).
    PASS = run the next seed."""
    gp = _p(d, f"gate_{seed}.json")
    if not os.path.exists(gp):
        return "MISSING"
    g = _load(gp)
    if g.get("status") != "PASS" and not g.get("smoke"):
        return g.get("status")
    problems: list = []
    files = load_files(d, seed, trunk_files(seed) + arm_files(), problems)
    if problems:
        return "MISSING"
    try:
        common_checks(files, seed, problems, TRUNK_LINES + ARMS, smoke_ok=bool(g.get("smoke")))
        arm_checks(files, seed, problems)
        tl = trunk_lines(files, seed)
        if (problems or tl["void"]) and not g.get("smoke"):
            return "VOID"
        return "KILL" if day5_lines(files, seed)["kill"]["K6"] else "PASS"
    except (KeyError, ValueError, TypeError, ZeroDivisionError):
        return "VOID"


def verdict(per: dict) -> tuple:
    """per: {seed: {"trunk": trunk_lines, "day5": day5_lines or None}} (no VOID). -> (verdict, kills, gos, T1)."""
    seeds = sorted(per)
    if any(per[s]["trunk"]["status"] == "STOP" for s in seeds):
        return "STOP", {}, {}, None
    kills = {"KF": any(per[s]["trunk"]["kill"]["KF"] for s in seeds)}   # K7: report only (subsumed by F2)
    d5 = [s for s in seeds if per[s].get("day5")]
    kills["K6"] = any(per[s]["day5"]["kill"]["K6"] for s in d5)
    kills["KS"] = (len(d5) == len(SEEDS) and all(per[s]["day5"]["kill"]["KS_seed"] for s in d5)
                   and all(per[s]["trunk"]["stop"]["F1"] for s in seeds))
    if any(kills.values()):
        return "KILL", kills, {}, None
    gos = {k: len(d5) == len(SEEDS) and all(per[s]["trunk"]["stop"][k] for s in seeds) for k in ("F1", "F2", "F3")}
    for k in ("S1", "S2", "S3", "S4", "S5"):
        gos[k] = len(d5) == len(SEEDS) and all(per[s]["day5"]["go"][k] for s in d5)
    t1 = len(d5) == len(SEEDS) and all(per[s]["day5"]["T1"] for s in d5)
    # F4 (use protects) is a secondary claimed line, like T1 (declared 12-10 before data: 8 V items, ~40% count miss)
    f4 = len(d5) == len(SEEDS) and all(per[s]["trunk"]["go"]["F4"] for s in seeds)
    if all(gos.values()):
        return "GO" + ("+U" if f4 else "") + ("+T" if t1 else ""), kills, {**gos, "F4": f4}, t1
    return "OTHERWISE", kills, {**gos, "F4": f4}, t1


def n1_ok(d, seed) -> bool | None:
    """The night-1 A′ clause, decided at night 1 (None = the read does not exist yet)."""
    pf = _out(d, "probe", "full", seed, 1)
    if not os.path.exists(pf):
        return None
    return _strict(_load(pf)["rows"], "Ap") >= N1_AP_MIN


def registered_seeds(d) -> tuple:
    """The two registered seeds: 11, 12, each replaced in turn by 13, 14 when VOID on the night-1 A′ clause (a smoke
    never replaces). -> (seeds, replaced)."""
    if SMOKE:
        return SEEDS, []
    out, replaced = [], []
    for s in SEED_POOL:
        if len(out) == len(SEEDS):
            break
        if n1_ok(d, s) is False:
            replaced.append(s)
            continue
        out.append(s)
    return tuple(out), replaced


def read(d) -> dict:
    problems: list = []
    out = {"lines": LINES, "problems": problems, "seeds": {}}
    per = {}
    SEEDS_R, replaced = registered_seeds(d)
    out["replaced_seeds"] = replaced
    for s in replaced:
        out["seeds"][s] = f"replaced (night-1 strict A′ < {N1_AP_MIN}/16)"
    for s in SEEDS_R:
        gp = _p(d, f"gate_{s}.json")
        if not os.path.exists(gp):
            prev = SEEDS_R[SEEDS_R.index(s) - 1] if SEEDS_R.index(s) else None
            if prev is not None and prev in per and per[prev]["trunk"]["status"] in ("STOP", "KILL"):
                out["seeds"][s] = "not run (seed 11 is STOP or KILL)"
                continue
            if s != SEEDS_R[0] and per.get(SEEDS_R[0], {}).get("day5") and \
                    per[SEEDS_R[0]]["day5"]["kill"]["K6"]:
                out["seeds"][s] = "not run (seed 11 is KILL)"
                continue
            problems.append(f"s{s}: gate not run")
            continue
        g = _load(gp)
        if g.get("smoke"):
            problems.append(f"s{s}: the gate ran on smoke files")
        keys = trunk_files(s) + ([] if g.get("status") in ("STOP", "KILL") and not g.get("smoke") else arm_files())
        mine: list = []
        files = load_files(d, s, keys, mine)
        problems.extend(mine)
        if mine:
            continue
        common_checks(files, s, problems, TRUNK_LINES + (ARMS if ("branch5", "all", 5) in files else ()))
        try:
            tl = trunk_lines(files, s)
        except (KeyError, ValueError, TypeError, ZeroDivisionError) as ex:
            problems.append(f"s{s}: the trunk lines could not be computed: {ex!r}")
            continue
        problems.extend(tl["void"])
        if tl["status"] != g.get("status") and not g.get("smoke") and not g.get("problems"):
            problems.append(f"s{s}: gate_{s}.json ({g.get('status')}) disagrees with the trunk lines ({tl['status']})")
        per[s] = {"trunk": tl, "day5": None}
        if ("branch5", "all", 5) in files:
            try:
                arm_checks(files, s, problems)
                per[s]["day5"] = day5_lines(files, s)
            except (KeyError, ValueError, TypeError, ZeroDivisionError) as ex:
                problems.append(f"s{s}: the day-5 lines could not be computed: {ex!r}")
        if s == SEEDS_R[0]:
            per[s]["ablations"] = ablation_report(d, s)
        out["seeds"][s] = per[s]
    if not problems:   # seed 12 must exist unless seed 11 stopped or was killed
        first = per.get(SEEDS_R[0])
        early = first is not None and (first["trunk"]["status"] in ("STOP", "KILL")
                                       or (first.get("day5") and first["day5"]["kill"]["K6"]))
        if not early and len(per) != len(SEEDS_R) or len(SEEDS_R) != len(SEEDS):
            problems.append("a registered seed is missing")
    if problems or not per:
        out["verdict"] = "VOID"
        if per:   # the values are computed for the record; a VOID read is not a verdict
            v, kills, gos, t1 = verdict(per)
            out["unofficial"] = {"verdict": v, "kills": kills, "gos": gos, "T1": t1}
        return out
    v, kills, gos, t1 = verdict(per)
    out.update(verdict=v, kills=kills, gos=gos, T1=t1)
    return out


def _print(o):
    print(f"UGE-CR Step 0 verdict: {o['verdict']}  ({LINES['order']})")
    for p in o["problems"]:
        print(f"  VOID: {p}")
    if o.get("unofficial"):
        print(f"  (VOID read: lines computed for the record only) {json.dumps(o['unofficial'], default=str)}")
    for s, r in o["seeds"].items():
        if isinstance(r, str):
            print(f"  s{s}: {r}")
            continue
        t = r["trunk"]
        print(f"  s{s} trunk: status {t['status']}")
        for k, x in {**t["stop"], **t["go"], **t["kill"]}.items():
            print(f"    [{'x' if x else ' '}] {k}: {LINES[k]}")
        print(f"    values {json.dumps(t['values'], default=str)}")
        if r.get("day5"):
            d5 = r["day5"]
            for k, x in {**d5["go"], **d5["kill"], "T1": d5["T1"]}.items():
                print(f"    [{'x' if x else ' '}] {k}: {LINES.get(k[:2], '')}")
            print(f"    day-5 values {json.dumps(d5['values'], default=str)}")
        if r.get("ablations"):
            print(f"    ablations (report only) {json.dumps(r['ablations'], default=str)}")
    for k, x in (o.get("kills") or {}).items():
        print(f"  {'FIRED' if x else 'not fired'} {k}: {LINES[k]}")
    for k, x in (o.get("gos") or {}).items():
        print(f"  {'met' if x else 'not met'} {k} (both seeds)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("plan", "day", "night", "probe", "gate", "branch5", "read", "status", "f1", "n1"))
    ap.add_argument("--dir", required=True)
    ap.add_argument("--seed", type=int, choices=SEED_POOL)
    ap.add_argument("--line", choices=("full", "h0", "nu", "donor") + ABLATIONS + ARMS, default="full")
    ap.add_argument("--n", type=int, choices=(1, 2, 3, 4, 5))
    ap.add_argument("--snap", type=int, default=None, help="night 5: snapshot step (80); probe: read that snapshot")
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", default=None)
    ap.add_argument("--smoke", action="store_true", help="0.1B CPU plumbing: small sets, 6/4 night steps; every output "
                    "is marked smoke and the reader VOIDs it; the gate never stops a smoke")
    a = ap.parse_args(argv)
    if a.smoke:
        SMOKE.update({"on": True})
        M.SMOKE.update({"on": True})   # the SSR helpers' step count for Brain(sleep_steps) (the night passes its own)
    _guard_runner()
    if a.cmd == "read":
        o = read(a.dir)
        _dump(_p(a.dir, "decay_read.json"), json.loads(json.dumps(o, default=str)))
        if a.json:
            _dump(a.json, json.loads(json.dumps(o, default=str)))
        _print(o)
        return o
    os.makedirs(a.dir, exist_ok=True)
    if a.seed is None:
        ap.error(f"{a.cmd} needs --seed")
    if a.cmd == "plan":
        print(json.dumps(_plan(a.dir, a.seed), indent=1))
        return
    if a.cmd == "gate":
        o = gate(a.dir, a.seed)
        sys.exit(0 if o["status"] == "PASS" or a.smoke else 3)
    if a.cmd == "status":   # exit 0 = PASS (run the next seed), 3 = STOP / KILL / VOID / MISSING
        st = seed_status(a.dir, a.seed)
        print(f"seed {a.seed}: {st}")
        sys.exit(0 if st == "PASS" else 3)
    if a.cmd == "n1":   # exit 0 = night-1 A′ clause met (or a smoke), 3 = this seed is replaced
        ok = n1_ok(a.dir, a.seed)
        print(f"seed {a.seed}: night-1 A′ clause {'met' if ok else 'NOT met' if ok is False else 'unread'}")
        sys.exit(0 if ok or a.smoke else 3)
    if a.cmd == "f1":   # exit 0 = full passed F1 (the ablations run), 3 = not
        gp = _p(a.dir, f"gate_{a.seed}.json")
        sys.exit(0 if os.path.exists(gp) and _load(gp).get("F1") else 3)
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
    return probe(a.dir, a.seed, a.line, a.n, cortex, snap=a.snap)


if __name__ == "__main__":
    main()
