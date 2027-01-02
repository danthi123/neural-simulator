# Capability: Self and identity
# Record: _scratch_bet/STUCK_0103.md option A (BET-0102); _scratch_rp/CHAT_DIAG.md (the who-is-speaking defects)
"""Overheard-replay sleep: before its first chat the brain sleeps on synthetic exchanges between NAMED THIRD PARTIES,
then on the SAME exchanges with itself as the listener, so that "I" binds to the speaker label and not to itself.

  python -m brain.overheard_sleep --out brain_data/_bet/overheard_home            # build once (GPU), reuse across seeds
  python -m brain.overheard_sleep --out brain_data/_bet/overheard_home_reader --reader brain_data/_tu_reader2_g1l15_s42

The night is the existing one (Brain.sleep: replay CE into the slow adapters under the ordinary-text KL guard). The
host supplies only the world: the exchanges, added to the replay through `Brain.sleep_extra` (they are never stored as
memories; declared in brain/SCAFFOLDS.md). The two forms of an exchange differ ONLY in their speaker labels: no
pronoun and no reply text is changed, no loss term is added and no negative is used.

The exchanges come from the repo's synthetic role bank (_scratch_tu/role_bank.py: user facts and third-person facts,
a telling, its acknowledgement, a question, its answer). Items whose reply would name the listener are left out (a
label-only recast could not carry them). No owner text. Functional read-outs only.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import random
import re
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROLE_BANK = os.path.join(REPO, "_scratch_tu", "role_bank.py")
SELF_LABELS = ("User", "Assistant")   # teller, listener: the frames the brain really hears and speaks in
PHASES = ("third", "self")
RECORD, BUILDING = "overheard.json", "overheard.building"
N_EXCHANGES = 160   # 160 texts per night against 480 steps at 1.5B: each text about 3 times (not tuned)
STRENGTH = 1.0      # replay weight of one exchange (a fresh permanent self episode has more; not tuned)
BANK_SEED = 20270103
KINDS = ("dog", "rabbit", "horse", "parrot", "city", "hometown", "instrument", "food", "study", "language", "bike")
USER_NAME_SHARE = 0.125


def _bank():
    spec = importlib.util.spec_from_file_location("overheard_role_bank", ROLE_BANK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pools(rb) -> dict:
    words, dropped = rb.collision_words(), []   # values that occur in the lives / the weekly script are left out
    names = rb.clean(rb.NAMES, words, "names", dropped)
    user = rb.clean(rb.USER_NAMES, words, "user", dropped)
    pets = rb.clean(rb.PETS, words, "pets", dropped)
    city = rb.clean(rb.CITIES, words, "city", dropped)
    return {"names": names, "user": user, "job": rb.JOBS, "city": city, "hometown": city, "instrument": rb.INSTR,
            "food": rb.FOODS, "study": rb.SUBJECTS, "language": rb.clean(rb.LANGS, words, "langs", dropped),
            "dog": pets, "horse": pets, "parrot": pets, "rabbit": pets, "bike": rb.BIKES}


def _word(name: str, text: str) -> bool:
    return bool(re.search(rf"\b{re.escape(name)}\b", text))


def exchanges(n: int = N_EXCHANGES, seed: int = BANK_SEED) -> list:
    """n synthetic exchanges {"turns": [("teller"|"listener", text)] x 4, "third": (teller name, listener name)}."""
    rb = _bank()
    pools, rng, out, seen = _pools(rb), random.Random(seed), [], set()
    labels = pools["names"] + pools["user"]
    an_job = re.compile(rf"\ba (?=(?:{'|'.join(j for j in rb.JOBS if j[0] in 'aeiou')})\b)")   # the bank writes "a accountant"
    for _ in range(50 * n):
        if len(out) == n:
            break
        r, told_name = rng.random(), None
        if r < USER_NAME_SHARE:   # the teller's own name (phrasings of role_bank.make_item)
            told_name = rng.choice(pools["user"])
            turns = [f"My name is {told_name}.", rng.choice(rb.ACKS2),
                     rng.choice(["Do you remember my name?", "What's my name?"]),
                     rng.choice([f"Yes, you're {told_name}.", f"You're {told_name}."])]
        elif r < 0.5:             # a third person ("my partner is called ...")
            d = rb.person_fact(rng, rng.choice(list(rb.PEOPLE)), rng.choice(pools["names"]), rng.choice(pools["job"]))
            k = rng.choice(["name", "job", "who"])
            turns = [d["tell"], rng.choice(rb.ACKS2), d[f"q_{k}"], d[f"a_{k}"]]
        else:                     # a fact about the teller
            kind = rng.choice(KINDS)
            v = (rng.choice(rb.COLORS), rng.choice(pools["bike"])) if kind == "bike" else rng.choice(pools[kind])
            d = rb.user_fact(rng, kind, v)
            turns = [d["tell"], rng.choice([d["ack"], rng.choice(rb.ACKS2)]), d["q"], d["a"]]
        turns = [an_job.sub("an ", t) for t in turns]
        text = "\n".join(turns)
        if text in seen or _word("Nova", text) or _word("Dan", text):
            continue
        free = [x for x in labels if not _word(x, text)]
        teller = told_name or rng.choice(free)
        listener = rng.choice([x for x in free if x != teller])
        seen.add(text)
        out.append({"turns": [("teller" if i % 2 == 0 else "listener", t) for i, t in enumerate(turns)],
                    "third": (teller, listener)})
    if len(out) != n:
        raise ValueError(f"only {len(out)} distinct exchanges, not {n}")
    return out


def recast(ex: dict, phase: str) -> str:
    """One exchange as replay text. "third": the named third parties; "self": the brain's own heard and speaking
    frames. Only the labels differ."""
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {PHASES}, not {phase!r}")
    teller, listener = ex["third"] if phase == "third" else SELF_LABELS
    names = {"teller": teller, "listener": listener}
    return "".join(f"{names[role]}: {text}\n\n" for role, text in ex["turns"])


def sleep_overheard(brain, items: list, phase: str, steps: int | None = None) -> list:
    """One night of the existing sleep with the recast exchanges added to the replay. -> the night's losses."""
    before = list(brain.sleep_extra)
    brain.sleep_extra = before + [(recast(ex, phase), STRENGTH) for ex in items]
    try:
        return brain.sleep(steps)
    finally:
        brain.sleep_extra = before


def read_record(home: str) -> dict | None:
    p = os.path.join(home, RECORD)
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return json.load(fh)


def build_home(home: str, phases=PHASES, n: int = N_EXCHANGES, steps: int | None = None, bank_seed: int = BANK_SEED,
               **brain_kw) -> dict:
    """A fresh brain home that has slept len(phases) nights on the exchanges, before any life. A finished home with the
    same settings is reused; a half-built one (BUILDING marker, no record) is renamed aside and built again; anything
    else in the way is refused."""
    from brain.brain import Brain
    items = exchanges(n, bank_seed)
    sha = hashlib.sha256("".join(recast(x, p) for p in PHASES for x in items).encode()).hexdigest()
    reader = brain_kw.get("reader_path")
    want = {"phases": list(phases), "n": n, "steps": steps, "bank_seed": bank_seed, "data_sha256": sha,
            "reader": None if reader is None else os.path.basename(os.path.normpath(reader))}
    have = read_record(home)
    if have is not None:
        diff = {k: (have.get(k), v) for k, v in want.items() if have.get(k) != v}
        if diff:
            raise ValueError(f"{home} was built with other settings {diff}; use another --out")
        return have
    if os.path.isdir(home) and os.listdir(home):
        if not os.path.exists(os.path.join(home, BUILDING)):
            raise ValueError(f"{home} exists and is not a half-built overheard home; use another --out")
        os.rename(home, f"{os.path.normpath(home)}.partial-{int(time.time())}")
    os.makedirs(home, exist_ok=True)
    open(os.path.join(home, BUILDING), "w").close()
    brain_kw.setdefault("name", "Nova")
    brain_kw.setdefault("friend", "Dan")
    b = Brain(home, sleep_on_restart=False, lock=True, **brain_kw)
    nights = []
    try:
        n_memories = len(b.hippocampus.episodes)
        for i, phase in enumerate(phases, 1):
            t0 = time.time()
            losses = sleep_overheard(b, items, phase, steps)
            b.save()
            k = max(1, len(losses) // 10)
            nights.append({"night": i, "phase": phase, "steps": len(losses), "seconds": round(time.time() - t0, 1),
                           "replay_first": round(sum(x[0] for x in losses[:k]) / k, 4),
                           "replay_last": round(sum(x[0] for x in losses[-k:]) / k, 4),
                           "keep_kl": round(sum(x[1] for x in losses) / len(losses), 4)})
            print(f"overheard night {i}/{len(phases)} {json.dumps(nights[-1])}", flush=True)
        if len(b.hippocampus.episodes) != n_memories:
            raise RuntimeError("the overheard nights changed the episode store")
        b.save()
        rec = {**want, "nights": nights, "cortex_model": b.cortex_model, "memories": n_memories}
    finally:
        b.release()
    _write(os.path.join(home, RECORD), rec)
    os.remove(os.path.join(home, BUILDING))
    return rec


def _write(path: str, obj) -> None:
    with open(path + ".tmp", "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(path + ".tmp", path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="the brain home to build (inside the repo: under brain_data/)")
    ap.add_argument("--phases", type=lambda s: () if s == "none" else tuple(s.split(",")), default=PHASES,
                    help="one night per entry: third, self; 'none' = the no-sleep control home")
    ap.add_argument("--n", type=int, default=N_EXCHANGES)
    ap.add_argument("--steps", type=int, default=None, help="per night (default: the cortex's SLEEP_DEFAULTS)")
    ap.add_argument("--reader", default=None)
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    from brain.cortex import Cortex, resolve_model
    from brain.eval.chat_replay import check_out
    out = check_out(a.out)
    kw = dict(cortex=Cortex(model_path=resolve_model(a.model), device=a.device), device=a.device)
    if a.reader:
        kw["reader_path"] = a.reader if os.path.isabs(a.reader) else os.path.join(REPO, a.reader)
    t0 = time.time()
    rec = build_home(out, phases=a.phases, n=a.n, steps=a.steps, **kw)
    print(f"overheard home {out} ready in {time.time() - t0:.0f}s: {json.dumps(rec['nights'])}", flush=True)


if __name__ == "__main__":
    main()
