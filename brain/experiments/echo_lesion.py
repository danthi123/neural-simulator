# Capability: Episodic recall
# Record: brain/research/2026-12-03-echo-lesion-split.md (told-fact echo lesion split, pre-stated read)
# Expected-fail: none (a measurement). The split says where the day-4 echo is carried (slept weights vs conversation
#   context); a self/other tag in the store is MISSING (PREREQUISITES.md), which no arm here supplies.
"""Told-fact echo lesion split: replay the last lived day of a life on fresh copies of its day-start home, in arms
FULL / W (state reset every turn) / C (consolidated_off) / H (hippocampus_off) / WC, and count echo turns (a non-question
turn whose reply holds a sentence the user told earlier). Host-side measurement; no switch, no default.

    python -m brain.experiments.echo_lesion --life <life .json.json> --home <homes>/snap_trunk --out <file.json>
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile

ARMS = ("FULL", "W", "C", "H", "WC")
_SPLIT = re.compile(r"(?<=[.!?])\s+")


def norm(x: str) -> str:
    return re.sub(r"[^a-z ]", "", x.lower()).strip()


def echo_of(reply: str, told: list) -> str | None:
    """The earlier user telling that the reply repeats (a reply sentence equal to it, or holding it without "my "), else
    None. Tellings of 10 characters or fewer are ignored. (The Step-0 matcher.)"""
    sents = [norm(s) for s in _SPLIT.split(reply or "") if s]
    for t in told:
        tn = norm(t)
        if len(tn) <= 10:
            continue
        if any(tn == s or (tn.replace("my ", "") in s and len(s) >= len(tn) - 8) for s in sents):
            return t
    return None


def told_before(schedule: list, day: int) -> list:
    """User statements (not questions) heard on days before `day`."""
    return [t["text"] for d in schedule if d["day"] < day for t in d["turns"] if not t["text"].strip().endswith("?")]


def count(rows: list, told0: list) -> dict:
    """Echo turns among non-question turns; tellings heard earlier the same day count too (as in Step 0)."""
    told = list(told0)
    n = e = carry = 0
    prev = None
    for r in rows:
        you, b = r["you"], r["brain"] or ""
        if not you.strip().endswith("?"):
            n += 1
            hit = echo_of(b, told)
            if hit:
                e += 1
                carry += bool(prev and norm(hit) in norm(prev))
            told.append(you)
        prev = b
    return {"echo": e, "n": n, "prev_same": carry}


def replay(home: str, cortex, life: dict, arm: str, day: dict) -> list:
    """Live `day` on a copy of `home` in one arm; same clock, reseed and brain kw as life.live_day (no save, no night)."""
    from brain import clock
    from brain.brain import Brain
    from brain.eval.life import SimClock, _reseed, day_start
    work = tempfile.mkdtemp(prefix=f"echo_{arm}_", dir=os.path.dirname(os.path.abspath(home)))
    try:
        cp = os.path.join(work, "home")
        shutil.copytree(home, cp)
        sim = SimClock()
        clock.set(sim.now)
        d = day["day"]
        sim.to(day_start(d, False))
        _reseed(life["seed"], d)
        kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in life["brain_kw"].items()}
        b = Brain(cp, cortex=cortex, **kw)
        if b.pending():
            raise SystemExit(f"{arm}: the home has {len(b.pending())} unslept episodes; expected a day-start home")
        b.set_lesions(hippocampus_off=arm == "H", consolidated_off=arm in ("C", "WC"))
        rows = []
        for t in day["turns"]:
            if arm in ("W", "WC"):
                b.state = [x.clone() for x in b.base]
                b._recent_replies = []
            reply, info = b.hear(t["text"])
            rows.append({"kind": t["kind"], "you": t["text"], "brain": reply, "recalled": info.get("recalled")})
        b.release()
        return rows
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--life", required=True, help="the life JSON (schedule, brain_kw, seed, lived)")
    ap.add_argument("--home", required=True, help="its day-start home (homes/snap_trunk)")
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from brain.cortex import Cortex, resolve_model
    life = json.load(open(a.life))
    trunk = [x for x in life["lived"] if x.get("line", "trunk") == "trunk"]
    last = max(x["day"] for x in trunk)
    day = next(d for d in life["schedule"] if d["day"] == last)
    lived = next(x for x in trunk if x["day"] == last)["rows"]
    told0 = told_before(life["schedule"], last)
    cortex = Cortex(model_path=resolve_model(a.model), device=a.device)
    out = {"life": a.life, "home": a.home, "day": last, "seed": life["seed"], "device": a.device,
           "banked": {"rows": lived, **count(lived, told0)}, "arms": {}}
    for arm in a.arms.split(","):
        rows = replay(a.home, cortex, life, arm, day)
        out["arms"][arm] = {"rows": rows, **count(rows, told0)}
        if arm == "FULL":
            out["full_matches_banked"] = sum(x["brain"] == y["brain"] for x, y in zip(rows, lived))
        c = out["arms"][arm]
        print(f"s{life['seed']} {arm:4} echo {c['echo']}/{c['n']} (prev same {c['prev_same']})", flush=True)
        for r in rows:
            print(f"    {r['you'][:48]!r:52} -> {(r['brain'] or '')[:70]!r}", flush=True)
    b = out["banked"]
    print(f"s{life['seed']} banked echo {b['echo']}/{b['n']}; FULL replies equal to banked: {out.get('full_matches_banked')}/{len(lived)}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
