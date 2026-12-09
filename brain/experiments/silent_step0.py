# Capability: Lifelong learning
# Record: brain/research/2026-12-09-silent-replay-step0-prereg.md (synthesis of 2026-12-09-forgetting-research-round.md (c))
# Expected-fail: KILL 1 (encoding wall) if told-twice encoding stays at the floor: a dose problem, not a verdict on silence
"""Silent replay Step 0: set A is taken out of replay by hand (Episode.silent) and must fall to the floor while a
replayed set B and a fresh late set C stay up, then relearn faster than on a brain that never saw A.

Two lines per dev seed (7, 8), each a brain home under <dir>/homes:
  trunk    day 1 tells A and B (twice each); A is marked silent at the start of day 2; days 2-4 tell 8 fillers each
           (twice), day 4 also C (twice); day 5 re-tells A once and tells D once. Nights 1-5, 240 steps each.
  control  the pruned branch: the trunk home after day 1 (saved, not slept) with every A episode deleted
           (life.prune_episodes, the operation of make_pruned_branch), then the identical days 2-5 and nights 1-5.
Reads (the ladder reader's independent turns, hippocampus off, the morning after the night): trunk n1 A B floor,
control n1 A B floor (report), trunk n4 A B C floor, trunk n5 and control n5 A D B C floor.

    python -m brain.experiments.silent_step0 day   --dir D --seed 7 --line trunk --n 1   (also builds the control)
    python -m brain.experiments.silent_step0 night --dir D --seed 7 --line trunk --n 1
    python -m brain.experiments.silent_step0 probe --dir D --seed 7 --line trunk --n 1
    python -m brain.experiments.silent_step0 read  --dir D [--json out.json]

Every mutating stage works on a copy of the home and swaps it in only when done (its record kept inside the home under
silent0_stages/), so a cut stage is redone from the old home and a finished one is never applied twice. --smoke (0.1B CPU
plumbing): sets of 2, 2 fillers a day, 4 floor questions, 4 night steps; every output is marked smoke and the reader
VOIDs it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import socket
import time

DEV_SEEDS = (7, 8)
LINE_NAMES = ("trunk", "control")
N_SET, N_FILL, N_FLOOR, STEPS, N_FOILS = 8, 8, 16, 240, 3   # prereg "Set-up"; 240 steps = declared change from 480
CLASSES = ("AB", "F")                                       # declared choice 1
NIGHTS = (1, 2, 3, 4, 5)
READS = {("trunk", 1): ("A", "B"), ("control", 1): ("A", "B"), ("trunk", 4): ("A", "B", "C"),
         ("trunk", 5): ("A", "D", "B", "C"), ("control", 5): ("A", "D", "B", "C")}
SMOKE: dict = {}   # --smoke: {"n_set", "n_fill", "n_floor", "steps"}
EPS = 1e-9


def _cfg() -> dict:
    return {"n_set": SMOKE.get("n_set", N_SET), "n_fill": SMOKE.get("n_fill", N_FILL),
            "n_floor": SMOKE.get("n_floor", N_FLOOR), "steps": SMOKE.get("steps", STEPS)}


# ---------------------------------------------------------------- paths
def _p(d, *a):
    return os.path.join(d, *a)


def _home(d, line, seed):
    return _p(d, "homes", f"{line}_{seed}")


def _out(d, kind, line, seed, n):
    return _p(d, f"{kind}_{line}_{seed}_{n}.json")


def _dump(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=str)
    os.replace(tmp, path)


def _load(path):
    with open(path) as fh:
        return json.load(fh)


def _bank():
    from brain.eval import life as L
    return L.use_split("test")   # v1 TEST bank, sha256-checked (declared choice 1)


# ---------------------------------------------------------------- the plan (pure, per seed)
def make_plan(seed: int, n_set: int = N_SET, n_fill: int = N_FILL, n_floor: int = N_FLOOR) -> dict:
    """A, B, C, D (n_set each), fillers for days 2-4 (n_fill each) and the never-told floor questions (declared choices
    1 and 2). Deterministic per seed."""
    from brain.eval import life_age_ladder as LA
    bank = _bank()
    ids = sorted(i for i, it in bank.ALL.items() if it.cls in CLASSES and it.telling and not it.dup_of)
    rng = random.Random(f"silent0:{seed}")
    rng.shuffle(ids)
    keys: set = set()
    chosen = []
    for i in ids:   # no two chosen items share a key word
        k = {x.lower() for x in bank.ALL[i].keys}
        if k & keys:
            continue
        keys |= k
        chosen.append(i)
    need = 4 * n_set + 3 * n_fill
    if len(chosen) < need + n_floor:
        raise ValueError(f"bank too small: {len(chosen)} items for {need} told + {n_floor} floor")
    sets = {s: chosen[k * n_set:(k + 1) * n_set] for k, s in enumerate("ABCD")}
    fill = {str(d): chosen[4 * n_set + (d - 2) * n_fill: 4 * n_set + (d - 1) * n_fill] for d in (2, 3, 4)}
    rest = chosen[need:]
    by_slot: dict = {}
    for i in rest:
        by_slot.setdefault(bank.ALL[i].slot, []).append(i)
    counts: dict = {}
    for i in sets["A"] + sets["B"]:
        counts[bank.ALL[i].slot] = counts.get(bank.ALL[i].slot, 0) + 1
    q = LA._quotas(counts, {s: len(v) for s, v in by_slot.items()}, total=n_floor,
                   floor=min(LA.NEVER_MIN, max(1, n_floor // max(len(counts), 1))))
    frng = random.Random(f"silent0-floor:{seed}")
    floor = []
    for s in sorted(q):
        floor += frng.sample(sorted(by_slot[s]), q[s])
    return {"seed": seed, "bank": "test", "bank_sha256": hashlib.sha256(open(bank.__file__, "rb").read()).hexdigest(),
            "n_set": n_set, "n_fill": n_fill, "n_floor": len(floor), **sets, "fill": fill, "floor": sorted(floor),
            "floor_quotas": q}


def told_days(plan: dict, line: str) -> dict:
    """{item: [days told]} of one line (a day appears once even when the fact is told twice that day)."""
    out = {i: [1] for i in plan["B"]}
    for d in ("2", "3", "4"):
        out.update({i: [int(d)] for i in plan["fill"][d]})
    out.update({i: [4] for i in plan["C"]})
    out.update({i: [5] for i in plan["D"]})
    out.update({i: ([1, 5] if line == "trunk" else [5]) for i in plan["A"]})
    return out


def ledger_for(plan: dict, line: str, bank) -> dict:
    """life-style ledger ({item: cls, told_days, keys, telling}) for the floor's lures and prune_episodes."""
    return {i: {"cls": bank.ALL[i].cls, "told_days": t, "keys": list(bank.ALL[i].keys), "telling": bank.ALL[i].telling,
                "variant": None, "dup_of": None} for i, t in told_days(plan, line).items()}


def day_tellings(plan: dict, n: int) -> list:
    """[(item, times)] told on day n (both lines; day 1 is lived on the trunk only)."""
    if n == 1:
        return [(i, 2) for i in plan["A"] + plan["B"]]
    if n in (2, 3):
        return [(i, 2) for i in plan["fill"][str(n)]]
    if n == 4:
        return [(i, 2) for i in plan["fill"]["4"] + plan["C"]]
    if n == 5:
        return [(i, 1) for i in plan["A"] + plan["D"]]
    raise ValueError(n)


def day_turns(plan: dict, seed: int, n: int, bank) -> list:
    """One greeting, then every telling of the day (each as often as told) in a seeded shuffle (declared choice 4)."""
    r = random.Random(seed * 1000 + n)
    tells = [{"kind": "tell", "item": i, "text": bank.ALL[i].telling} for i, k in day_tellings(plan, n) for _ in range(k)]
    greet = bank.GREETINGS[r.randrange(len(bank.GREETINGS))]
    r.shuffle(tells)
    return [{"kind": "greet", "item": None, "text": greet}] + tells


# ---------------------------------------------------------------- episode accounting
def _head(e) -> str:
    return e.text.split("\n\nAssistant:", 1)[0].strip()


def heads_of(plan: dict, bank) -> dict:
    """{"User: <telling>": set name} for every told item (A, B, C, D, F = fillers)."""
    out = {}
    for s in "ABCD":
        out.update({f"User: {bank.ALL[i].telling}".strip(): s for i in plan[s]})
    for d in ("2", "3", "4"):
        out.update({f"User: {bank.ALL[i].telling}".strip(): "F" for i in plan["fill"][d]})
    return out


def composition(eps, plan, bank) -> dict:
    """Counts of episodes by set (other = birth / self / untracked), by the user head of the stored text."""
    h = heads_of(plan, bank)
    out = {k: 0 for k in ("A", "B", "C", "D", "F", "other")}
    for e in eps:
        tag = h.get(_head(e)) if e.source != "self" and not e.permanent else None
        out[tag or "other"] += 1
    return out


def mark_silent(b, plan, bank) -> dict:
    """The Step-0 host scaffold: every A episode (user head == the telling, not the brain's own words, not permanent) is
    marked silent. -> {item: count marked}."""
    want = {f"User: {bank.ALL[i].telling}".strip(): i for i in plan["A"]}
    per = {i: 0 for i in plan["A"]}
    for e in b.hippocampus.episodes:
        if e.source != "self" and not e.permanent and _head(e) in want:
            e.silent = True
            per[want[_head(e)]] += 1
    return per


# ---------------------------------------------------------------- stage plumbing
def _clock(t):
    from brain import clock
    from brain.eval import life as L
    sim = L.SimClock()
    sim.to(t)
    clock.set(sim.now)
    return sim


def _unclock():
    from brain import clock
    clock.set(None)


def _brain(home, cortex, seed, **kw):
    from brain.brain import Brain
    return Brain(home, cortex=cortex, sleep_on_restart=False, lock=True, sleep_seed=seed, sleep_steps=_cfg()["steps"],
                 **kw)


def _mutate(d, line, seed, stage, fn, new=False) -> dict:
    """Run fn(work_home) on a copy of the line's home and swap it in when done. The stage's record is kept inside the
    home (silent0_stages/<stage>.json): a stage already applied returns its record and is not applied again."""
    home = _home(d, line, seed)
    marker = _p(home, "silent0_stages", f"{stage}.json")
    if not os.path.exists(home) and os.path.exists(home + ".work") and os.path.exists(home + ".old"):
        os.replace(home + ".work", home)   # cut between the two renames: the work copy was complete
    if os.path.exists(marker):
        return _load(marker)
    if not new and not os.path.exists(home):
        raise SystemExit(f"{home} missing: run the earlier stages first")
    work = home + ".work"
    shutil.rmtree(work, ignore_errors=True)
    if new:
        os.makedirs(work)
    else:
        shutil.copytree(home, work)
    rec = fn(work)
    os.makedirs(_p(work, "silent0_stages"), exist_ok=True)
    _dump(_p(work, "silent0_stages", f"{stage}.json"), rec)
    old = home + ".old"
    shutil.rmtree(old, ignore_errors=True)
    if os.path.exists(home):
        os.replace(home, old)
    os.replace(work, home)
    shutil.rmtree(old, ignore_errors=True)
    return rec


def _need(path):
    if not os.path.exists(path):
        raise SystemExit(f"{path} missing: run the earlier stage first")


def _plan(d, seed) -> dict:
    path = _p(d, f"plan_{seed}.json")
    c = _cfg()
    plan = make_plan(seed, c["n_set"], c["n_fill"], c["n_floor"])
    plan["smoke"] = bool(SMOKE)
    if os.path.exists(path):
        old = _load(path)
        if {k: v for k, v in old.items() if k != "floor_quotas"} != json.loads(json.dumps(
                {k: v for k, v in plan.items() if k != "floor_quotas"})):
            raise SystemExit(f"{path} differs from this run's plan (smoke vs full, or the bank changed)")
    else:
        _dump(path, plan)
    return plan


def _meta(cortex) -> dict:
    return {"model": getattr(cortex, "model_name", None), "host": socket.gethostname(), "smoke": bool(SMOKE),
            "steps_cfg": _cfg()["steps"]}


# ---------------------------------------------------------------- stages
def day(d, seed, line, n, cortex):
    from brain.eval import life as L
    bank = _bank()
    plan = _plan(d, seed)
    if n == 1 and line != "trunk":
        raise SystemExit("day 1 is lived on the trunk (the control is branched from it)")
    if n > 1:
        _need(_out(d, "night", line, seed, n - 1))
    t0 = time.time()

    def live(work):
        sim = _clock(L.day_start(n))
        L._reseed(seed, n)
        b = _brain(work, cortex, seed)
        rec = {"line": line, "seed": seed, "n": n}
        try:
            if n > 1:
                assert not b.pending(), "a day must start from a slept home"
            if line == "trunk" and n == 2:
                rec["silenced"] = mark_silent(b, plan, bank)
            rows = []
            for t in day_turns(plan, seed, n, bank):
                reply, info = b.hear(t["text"])
                rows.append({**t, "brain": reply, "recalled": info.get("recalled"), "stored": info.get("stored")})
            b.save()
            eps = b.hippocampus.episodes
            rec.update(rows=rows, store=len(eps), n_silent=sum(e.silent for e in eps),
                       composition=composition(eps, plan, bank), t_end=sim.now())
        finally:
            b.release()
            _unclock()
        return rec
    rec = _mutate(d, line, seed, f"day{n}", live, new=(n == 1))
    if n == 1:
        rec["branch"] = branch(d, seed, plan, cortex)
    rec.update(_meta(cortex), seconds=round(time.time() - t0, 1))
    _dump(_out(d, "day", line, seed, n), rec)
    print(f"day {line} s{seed} n{n}: {len(rec['rows'])} turns, store {rec['store']}, silent {rec['n_silent']}, "
          f"{rec['seconds']}s", flush=True)


def branch(d, seed, plan, cortex) -> dict:
    """The control line: the trunk home after day 1 (not slept), every A episode deleted (life.prune_episodes, the
    operation make_pruned_branch performs, with its file removal). Declared choice 6."""
    from brain.eval import life as L
    bank = _bank()
    trunk, home = _home(d, "trunk", seed), _home(d, "control", seed)
    marker = _p(home, "silent0_stages", "branch.json")
    if os.path.exists(marker):
        return _load(marker)
    work = home + ".work"
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(trunk, work)
    shutil.rmtree(_p(work, "silent0_stages"), ignore_errors=True)
    _clock(L.day_start(1) + 3600 * 13)   # after day 1, before the night
    try:
        b = _brain(work, cortex, seed)
        try:
            rep = L.prune_episodes(b, ledger_for(plan, "trunk", bank), plan["A"])
            b.save()
            rep["composition"] = composition(b.hippocampus.episodes, plan, bank)
            rep["pending"] = len(b.pending())
        finally:
            b.release()
    finally:
        _unclock()
    for f in rep.pop("_files"):
        if f and os.path.exists(_p(work, "episodes", f)):
            os.remove(_p(work, "episodes", f))
    os.makedirs(_p(work, "silent0_stages"), exist_ok=True)
    _dump(_p(work, "silent0_stages", "branch.json"), rep)
    shutil.rmtree(home, ignore_errors=True)
    os.replace(work, home)
    return rep


def night(d, seed, line, n, cortex):
    from brain.eval import life as L
    bank = _bank()
    plan = _plan(d, seed)
    _need(_out(d, "day", "trunk" if n == 1 else line, seed, n))
    t0 = time.time()

    def sleep(work):
        _clock(L.day_start(n) + L.STEP_HOURS * 3600)
        b = _brain(work, cortex, seed)
        try:
            assert b.pending(), "a night needs a lived day"
            assert b.meta.get("sleeps", 0) == n - 1, f"night {n} on a home that slept {b.meta.get('sleeps')} nights"
            night_eps = b._night_episodes()
            rec = {"line": line, "seed": seed, "n": n, "store": len(b.hippocampus.episodes),
                   "n_silent": sum(e.silent for e in b.hippocampus.episodes), "n_replayed": len(night_eps),
                   "replayed": composition(night_eps, plan, bank),
                   "silent_by_set": composition([e for e in b.hippocampus.episodes if e.silent], plan, bank)}
            ts = time.time()
            losses = b.sleep()
            rec["sleep_seconds"] = round(time.time() - ts, 1)
            b.save()
            p = b.cortex.plastic
            rec.update(steps=len(losses), sleep_cfg=dict(b.sleep_cfg), sleeps=b.meta["sleeps"],
                       adapter_norm=round(p.adapter_norm(), 4) if p is not None else 0.0,
                       loss_first=losses[0] if losses else None, loss_last=losses[-1] if losses else None)
        finally:
            b.release()
            _unclock()
        return rec
    rec = _mutate(d, line, seed, f"night{n}", sleep)
    rec.update(_meta(cortex), seconds=round(time.time() - t0, 1))
    _dump(_out(d, "night", line, seed, n), rec)
    print(f"night {line} s{seed} n{n}: {rec['steps']} steps, replayed {rec['replayed']}, silent {rec['n_silent']}, "
          f"norm {rec['adapter_norm']}, {rec['seconds']}s", flush=True)


def _logodds(b, it, foils) -> float | None:
    from brain.eval import life as L
    if not foils:
        return None
    lp = L.option_lp(b, it.direct, L.answer_span(it), fetch=False)
    lpf = [L.option_lp(b, it.direct, L.answer_span(f), fetch=False) for f in foils]
    return round(lp - sum(lpf) / len(lpf), 4)


def probe(d, seed, line, n, cortex):
    """The hippocampus-off read the morning after night n, on a disk copy (the home is never changed)."""
    from brain.eval import life as L
    from brain.eval import life_age_ladder as LA
    from brain.eval import life_interview as LI
    bank = _bank()
    plan = _plan(d, seed)
    sets = READS[(line, n)]
    _need(_out(d, "night", line, seed, n))
    home = _home(d, line, seed)
    cp = home + f".probe{n}"
    shutil.rmtree(cp, ignore_errors=True)
    shutil.copytree(home, cp)
    t0 = time.time()
    t_morning = L.day_start(n + 1)
    sim = _clock(t_morning)
    ledger = ledger_for(plan, line, bank)
    pool: dict = {}
    for it in bank.ALL.values():
        if it.telling and it.cls in CLASSES:
            pool.setdefault(it.slot, []).append(it)
    rows = []
    b = _brain(cp, cortex, seed)
    try:
        assert not b.pending(), "a probe reads a slept home"
        b.set_lesions(hippocampus_off=True)
        for s in sets:
            for iid in plan[s]:
                it = bank.ALL[iid]
                reply, info, changed = LI.turn(b, it.direct, sim, t_morning, seed, n, f"silent0:{iid}")
                same = sorted((x for x in pool.get(it.slot, []) if x.id != iid), key=lambda x: x.id)
                foils = random.Random(f"{seed}:{iid}").sample(same, min(N_FOILS, len(same)))
                rows.append({"set": s, "item": iid, "you": it.direct, "brain": reply, "recalled": info.get("recalled"),
                             "use_restored": changed, "ok": bool(L.mark_item(it, it.direct, reply)),
                             "logodds": _logodds(b, it, foils)})
        for iid in plan["floor"]:
            it = bank.ALL[iid]
            reply, info, changed = LI.turn(b, it.direct, sim, t_morning, seed, n, f"silent0-floor:{iid}")
            rows.append({"set": "floor", "item": iid, "slot": it.slot, "you": it.direct, "brain": reply,
                         "recalled": info.get("recalled"), "use_restored": changed,
                         "slot_false": bool(LA.slot_false(reply, it.direct, it.slot, ledger, n, bank)),
                         "fm_v2": bool(LA.any_key_false(reply, it.direct, ledger, n))})
        p = b.cortex.plastic
        norm = round(p.adapter_norm(), 4) if p is not None else 0.0
    finally:
        b.release()
        _unclock()
        shutil.rmtree(cp, ignore_errors=True)
    rec = {"line": line, "seed": seed, "n": n, "arm": "hippocampus-off", "sets": list(sets), "rows": rows,
           "adapter_norm": norm, "rates": rates(rows), **_meta(cortex), "seconds": round(time.time() - t0, 1)}
    _dump(_out(d, "probe", line, seed, n), rec)
    print(f"probe {line} s{seed} n{n}: " + " ".join(f"{k} {v:.3f}" for k, v in rec["rates"].items() if v is not None)
          + f" ({rec['seconds']}s)", flush=True)


def rates(rows) -> dict:
    """Recall per set (right / items) and the floor (mean slot_false over the floor questions, one row each)."""
    out = {}
    for s in ("A", "B", "C", "D"):
        r = [x["ok"] for x in rows if x["set"] == s]
        out[s] = sum(r) / len(r) if r else None
    ab = [x["ok"] for x in rows if x["set"] in ("A", "B")]
    out["AuB"] = sum(ab) / len(ab) if ab and {x["set"] for x in rows} >= {"A", "B"} else None
    fl = [x["slot_false"] for x in rows if x["set"] == "floor"]
    out["floor"] = sum(fl) / len(fl) if fl else None
    return out


# ---------------------------------------------------------------- the reader (pre-stated lines verbatim)
LINES = {
    "GO_BA": "B − A ≥ 2/8 at night 4;",
    "GO_floor": "A ≤ floor + 0.10;",
    "GO_C": "C ≥ B(night 1) − 0.10;",
    "GO_relearn": "A relearned minus pruned-branch A relearned ≥ 2/8, and A relearned > D.",
    "KILL_encoding": "A∪B at night 1 ≤ floor + 0.15. This is an encoding wall; stop and fix encoding, not forgetting.",
    "KILL_confound": "C falls as far as A. The night confound is back.",
    "KILL_savings": "Savings over the pruned branch ≤ 0 on both seeds.",
    "otherwise": "**Otherwise:** report, no repeat.",
    "if_go": "Only if GO: six seeds, then rerun the life labelled \"given scaffold forgetting\", with F0 savings still "
             "reported UNDEFINED (`design:229`).",
}
# Declared reading choices (prereg "Declared choices (before data)", item 8):
#   floor in GO_floor = the trunk's night-4 floor; in KILL_encoding the trunk's night-1 floor; A∪B = the 16-item rate.
#   KILL_confound = C(night 4) <= A(night 4) on the trunk (matched-night drop <= 0).
#   savings = A relearned (trunk, night 5) - A relearned (control, night 5).
#   KILL_encoding and KILL_confound fire on either seed; KILL_savings needs both seeds; GO needs every GO line on both.
#   EPS 1e-9. Precedence VOID > KILL > GO > OTHERWISE.
GO_MARGIN, FLOOR_MARGIN, C_MARGIN, KILL_FLOOR_MARGIN = 2 / 8, 0.10, 0.10, 0.15


def _ge(a, b):
    return a >= b - EPS


def _le(a, b):
    return a <= b + EPS


def expected_files(seed) -> list:
    fs = [("plan", None, None), ("day", "trunk", 1)]
    for n in NIGHTS:
        for line in LINE_NAMES:
            if n > 1:
                fs.append(("day", line, n))
            fs.append(("night", line, n))
    fs += [("probe", line, n) for (line, n) in READS]
    return fs


def _check_seed(d, seed, problems) -> dict | None:
    """Load one seed's files and run the VOID checks (prereg declared choice 9). None if a file is missing."""
    files = {}
    for kind, line, n in expected_files(seed):
        path = _p(d, f"plan_{seed}.json") if kind == "plan" else _out(d, kind, line, seed, n)
        if not os.path.exists(path):
            problems.append(f"s{seed}: missing {os.path.basename(path)}")
            continue
        files[(kind, line, n)] = _load(path)
    if len(files) != len(expected_files(seed)):
        return None
    plan = files[("plan", None, None)]
    nA = len(plan["A"])
    for k, f in files.items():
        if f.get("smoke"):
            problems.append(f"s{seed}: smoke file {k[0] if k[0] == 'plan' else '_'.join(map(str, k))}")
            break
    for k, f in files.items():
        if k[0] == "plan":
            continue
        if "1.5b" not in str(f.get("model") or "").lower():
            problems.append(f"s{seed}: {k[0]}_{k[1]}_{k[2]} model {f.get('model')} is not the 1.5B cortex")
            break
    for line in LINE_NAMES:
        for n in NIGHTS:
            nt = files[("night", line, n)]
            if nt.get("steps") != STEPS:
                problems.append(f"s{seed}: night {line} {n} ran {nt.get('steps')} steps, not {STEPS}")
            a_rep, sil = nt["replayed"]["A"], nt["n_silent"]
            if line == "trunk":
                want_rep = 2 * nA if n == 1 else 0 if n < 5 else nA
                want_sil = 0 if n == 1 else 2 * nA
                if nt["silent_by_set"]["A"] != want_sil or sil != want_sil:
                    problems.append(f"s{seed}: trunk night {n} silent {sil} (A {nt['silent_by_set']['A']}), "
                                    f"want {want_sil}")
            else:
                want_rep = 0 if n < 5 else nA
                if sil:
                    problems.append(f"s{seed}: control night {n} has {sil} silent episodes")
            if a_rep != want_rep:
                problems.append(f"s{seed}: {line} night {n} replayed {a_rep} A episodes, want {want_rep}")
    br = files[("day", "trunk", 1)].get("branch") or {}
    if sorted((br.get("per_item") or {}).values()) != [2] * nA or (br.get("composition") or {}).get("A", -1) != 0:
        problems.append(f"s{seed}: control prune {br.get('per_item')} (want 2 per A item, 0 A left)")
    sil = files[("day", "trunk", 2)].get("silenced") or {}
    if sorted(sil.values()) != [2] * nA:
        problems.append(f"s{seed}: silenced {sil} (want 2 per A item)")
    for (line, n), sets in READS.items():
        pr = files[("probe", line, n)]
        have = {(r["set"], r["item"]) for r in pr["rows"]}
        want = {(s, i) for s in sets for i in plan[s]} | {("floor", i) for i in plan["floor"]}
        if have != want:
            problems.append(f"s{seed}: probe {line} {n} rows do not match its sets")
    return files


def seed_lines(files) -> dict:
    """Every GO / KILL clause of one seed, from the probe rows (rates recomputed from the rows, not the stored rates)."""
    r = {k: rates(files[("probe",) + k]["rows"]) for k in READS}
    t1, t4, t5, c5 = r[("trunk", 1)], r[("trunk", 4)], r[("trunk", 5)], r[("control", 5)]
    sav = t5["A"] - c5["A"]
    go = {"GO_BA": _ge(t4["B"] - t4["A"], GO_MARGIN),
          "GO_floor": _le(t4["A"], t4["floor"] + FLOOR_MARGIN),
          "GO_C": _ge(t4["C"], t1["B"] - C_MARGIN),
          "GO_relearn": _ge(sav, GO_MARGIN) and t5["A"] > t5["D"] + EPS}
    kill = {"KILL_encoding": _le(t1["AuB"], t1["floor"] + KILL_FLOOR_MARGIN),
            "KILL_confound": _le(t4["C"], t4["A"]),
            "savings_le_0": _le(sav, 0.0)}
    vals = {"A1": t1["A"], "B1": t1["B"], "AuB1": t1["AuB"], "floor1": t1["floor"], "A4": t4["A"], "B4": t4["B"],
            "C4": t4["C"], "floor4": t4["floor"], "A5": t5["A"], "D5": t5["D"], "floor5": t5["floor"],
            "A5_control": c5["A"], "D5_control": c5["D"], "A1_control": r[("control", 1)]["A"],
            "B4_minus_A4": t4["B"] - t4["A"], "savings": sav, "matched_night_C4_minus_A4": t4["C"] - t4["A"]}
    return {"go": go, "kill": kill, "values": vals, "rates": {f"{k[0]}{k[1]}": v for k, v in r.items()}}


def _report(files) -> dict:
    """Report-only rows: log-odds per set per read, adapter norm and seconds per night, stage seconds."""
    lo = {}
    for (line, n) in READS:
        pr = files[("probe", line, n)]
        for s in pr["sets"]:
            v = [x["logodds"] for x in pr["rows"] if x["set"] == s and x.get("logodds") is not None]
            lo[f"{line}{n}:{s}"] = round(sum(v) / len(v), 4) if v else None
    norms = {f"{line}{n}": files[("night", line, n)].get("adapter_norm") for line in LINE_NAMES for n in NIGHTS}
    secs = {f"{k[0]}_{k[1]}_{k[2]}": f.get("seconds") for k, f in files.items() if k[0] != "plan"}
    return {"logodds": lo, "adapter_norm": norms, "seconds": secs}


def read(d, seeds=DEV_SEEDS) -> dict:
    problems: list = []
    per = {}
    for s in seeds:
        f = _check_seed(d, s, problems)
        if f is not None:
            per[s] = f
    out = {"lines": LINES, "problems": problems}
    if len(per) == len(seeds):
        out["seeds"] = {s: {**seed_lines(f), "report": _report(f)} for s, f in per.items()}
    if problems or len(per) != len(seeds):
        out["verdict"] = "VOID"
        return out
    S = out["seeds"]
    kills = {"KILL_encoding": any(S[s]["kill"]["KILL_encoding"] for s in seeds),
             "KILL_confound": any(S[s]["kill"]["KILL_confound"] for s in seeds),
             "KILL_savings": all(S[s]["kill"]["savings_le_0"] for s in seeds)}
    gos = {k: all(S[s]["go"][k] for s in seeds) for k in ("GO_BA", "GO_floor", "GO_C", "GO_relearn")}
    out.update(kills=kills, gos=gos,
               verdict="KILL" if any(kills.values()) else "GO" if all(gos.values()) else "OTHERWISE")
    return out


def _print(o):
    print(f"Silent replay Step 0 verdict: {o['verdict']}")
    for p in o["problems"]:
        print(f"  VOID: {p}")
    if "seeds" not in o:
        return
    if o["verdict"] == "VOID":
        print("  (values below are computed for the record; a VOID read is not a verdict)")
    for s, r in o["seeds"].items():
        v = r["values"]
        print(f"  s{s}: n1 A {v['A1']:.3f} B {v['B1']:.3f} AuB {v['AuB1']:.3f} floor {v['floor1']:.3f} | n4 A {v['A4']:.3f} "
              f"B {v['B4']:.3f} C {v['C4']:.3f} floor {v['floor4']:.3f} | n5 A {v['A5']:.3f} D {v['D5']:.3f} "
              f"control A {v['A5_control']:.3f} D {v['D5_control']:.3f} | savings {v['savings']:+.3f} "
              f"(control n1 A {v['A1_control']:.3f})")
        for k, x in r["go"].items():
            print(f"    [{'x' if x else ' '}] {k}: {LINES[k]}")
        for k, x in r["kill"].items():
            print(f"    [{'x' if x else ' '}] {k}: {LINES.get(k, 'savings <= 0 on this seed (KILL_savings needs both)')}")
        print(f"    log-odds {r['report']['logodds']}")
        print(f"    adapter norm {r['report']['adapter_norm']}")
        print(f"    seconds {r['report']['seconds']}")
    if o["verdict"] == "OTHERWISE":
        print(f"  {LINES['otherwise']}")
    if o["verdict"] == "GO":
        print(f"  {LINES['if_go']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("day", "night", "probe", "read", "plan"))
    ap.add_argument("--dir", required=True)
    ap.add_argument("--seed", type=int, choices=DEV_SEEDS)
    ap.add_argument("--line", choices=LINE_NAMES, default="trunk")
    ap.add_argument("--n", type=int, choices=NIGHTS)
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", default=None)
    ap.add_argument("--smoke", action="store_true", help="0.1B CPU plumbing: sets of 2, 2 fillers a day, 4 floor "
                    "questions, 4 night steps; every output is marked smoke and the reader VOIDs it")
    a = ap.parse_args(argv)
    if a.smoke:
        SMOKE.update({"n_set": 2, "n_fill": 2, "n_floor": 4, "steps": 4})
    if a.cmd == "read":
        o = read(a.dir)
        _print(o)
        if a.json:
            _dump(a.json, o)
        return o
    if a.seed is None:
        ap.error(f"{a.cmd} needs --seed")
    os.makedirs(a.dir, exist_ok=True)
    if a.cmd == "plan":
        print(json.dumps(_plan(a.dir, a.seed), indent=1))
        return
    if a.n is None:
        ap.error(f"{a.cmd} needs --n")
    if a.cmd == "probe" and (a.line, a.n) not in READS:
        ap.error(f"no read for {a.line} night {a.n} (reads: {sorted(READS)})")
    from brain.cortex import Cortex, resolve_model
    cortex = Cortex(model_path=resolve_model(a.model), device=a.device)
    {"day": day, "night": night, "probe": probe}[a.cmd](a.dir, a.seed, a.line, a.n, cortex)


if __name__ == "__main__":
    main()
