# Capability: Curiosity
# Record: brain/research/2026-12-11-next-arc-design-round.md (section 10, B1: LCN premise check, LCN skeptic fix 1)
# Expected-fail: n/a (a premise check, read-only; no switch, no Brain change)
"""LCN B1 premise check: session 1 of the weekly only (the conversation before any sleep), one seed, one inquiry arm.

python -m brain.experiments.lcn_b1 --seed N --inquiry auto|none --out brain/experiments/results/lcn_b1/runs/sN_ARM.json
    [--model 1.5b] [--device cuda] [--scratch _scratch/lcn_b1]

It calls brain.eval.weekly.main with the 12-08 weekly arguments (--model 1.5b --device cuda --shared-sleep --seed N
--inquiry ARM), so the argument handling, the seeding (sleep seed, numpy, torch, before the cortex loads), the Brain
arguments and the session-1 loop (weekly._session) are the weekly's own code. Only weekly.run_shared is swapped for a
function that runs its first two lines (session 1 on the intact home) and stops: no night, no session 2.

Fire record. Brain.hear (brain/brain.py, _speak_turn, the novelty-gate branch near line 890) sets info["inquiry"] = True
on a turn where the gate reinstated the inquiry episode; on any other turn the key is absent. The driver wraps the one
Brain's hear (an instance attribute set after the Brain is built, so the birth lesson's own hear is not recorded) and
keeps per turn: the reply, fired = bool(info.get("inquiry")), the novelty the gate read (Brain._last_novelty, set by
Brain._novelty only when the gate branch is evaluated; reset to None before each turn, so None = not evaluated), the
bar (Brain.inquiry) and the serialisable info fields. Nothing in the Brain is changed.
"""
from __future__ import annotations

import argparse
import json
import os

from brain.eval import weekly


def _jsonable(v):
    try:
        json.dumps(v)
        return v
    except TypeError:
        return repr(v)


def run(seed: int, inquiry: str, out: str, model: str = "1.5b", device: str = "cuda",
        scratch: str = "_scratch/lcn_b1") -> dict:
    turns: list = []
    meta: dict = {}

    def session_1_only(homes, cortex, lines, sleep_lesion=False):
        # weekly.run_shared's first two lines, unchanged; then stop (no night, no session 2)
        lines.append("\n## session 1 (shared by both arms)\n")
        b = weekly._note(weekly.Brain(homes["intact"], cortex=cortex, **weekly.SEED), "session 1")
        meta["bar"] = b.inquiry
        meta["inquiry_episode"] = None if b.inquiry_episode() is None else b.inquiry_episode().text
        orig = b.hear

        def hear(t):
            b._last_novelty = None
            reply, info = orig(t)
            nov = getattr(b, "_last_novelty", None)
            turns.append({"turn_index": len(turns), "user": t, "reply": reply, "fired": bool(info.get("inquiry")),
                          "novelty": None if nov is None else float(nov), "bar": b.inquiry,
                          "recalled": info.get("recalled"),
                          "info": {k: _jsonable(v) for k, v in info.items()}})
            return reply, info

        b.hear = hear
        weekly._session(b, weekly.SESSION_1, lines)

    os.makedirs(scratch, exist_ok=True)
    md = os.path.join(scratch, f"s{seed}_{inquiry}.md")
    saved = weekly.run_shared
    weekly.run_shared = session_1_only
    try:
        lines = weekly.main(["--model", model, "--device", device, "--shared-sleep", "--seed", str(seed),
                             "--inquiry", inquiry, "--homes", os.path.join(scratch, f"homes_s{seed}_{inquiry}"),
                             "--out", md])
    finally:
        weekly.run_shared = saved
    rec = {"seed": seed, "inquiry": inquiry, "model": model, "device": device, "header": lines[1] if len(lines) > 1 else None,
           "bar": meta.get("bar"), "inquiry_episode": meta.get("inquiry_episode"),
           "n_fired": sum(t["fired"] for t in turns), "fired_turns": [t["turn_index"] for t in turns if t["fired"]],
           "turns": turns, "transcript_md": md}
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as fh:
        json.dump(rec, fh, indent=1)
    print(f"wrote {out}: fired {rec['fired_turns']}")
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--inquiry", choices=("auto", "none"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--scratch", default="_scratch/lcn_b1")
    a = ap.parse_args(argv)
    run(a.seed, a.inquiry, a.out, a.model, a.device, a.scratch)


if __name__ == "__main__":
    main()
