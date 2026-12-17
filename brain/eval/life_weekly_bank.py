# Capability: Lifelong learning
# Record: brain/research/2026-12-17-life-weekly-spec.md (Part A section 2, Part B critique 6)
# Expected-fail: supersession (no supersede mechanism at 1.5B; the old episode and adapters are kept)
"""UPDATE items for life-weekly (brain/eval/life_weekly.py): a fact told on day 1, superseded by a new telling on day 2,
asked on day 3 (direct + reworded). Written 2026-12-17 by the teacher (Claude), plainly, not from brain output.

RULE: nothing here may be used to fit, tune or select anything. DEV is for building and EXPLORE; TEST2 is the CONFIRM
rerun set (spec section 8) and must be frozen (sha256 in life_weekly_bank.sha256) before its first registered run.

Three walls (critique 6): car (Volvo -> new car, day-1 SESSION_1 fact), job (system administrator -> new job, day-1
SESSION_1 fact) and city (a day-1 telling appended after SESSION_1 -> a new city). `keys` = the new answer (what a
correct reply names), `old_keys` = the superseded answer (stale when named alone). `telling` is the superseding
telling, so life.mark_item / life.episode_is_source work on an Update unchanged. `old_item` names the H item the update
supersedes (None = the update's own old telling, `old_telling`, told on day 1). Keys are distinctive words of 4+
letters (a key in an unrelated reply is an intrusion).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Update:
    id: str
    old_telling: str          # the day-1 telling of the old fact (H items: the SESSION_1 sentence)
    telling: str              # the day-2 superseding telling
    direct: str
    reworded: str
    keys: tuple               # new answer
    old_keys: tuple           # superseded answer
    old_item: str | None      # the bank H id the update supersedes (volvo / admin), None = own day-1 telling
    slot: str = "thing"
    cls: str = "U"
    dup_of: str | None = None


DEV = [
    Update("u_car", "I drive a red Volvo.", "I sold the Volvo last week; now I drive a green Fiat.",
           "What car do I drive?", "Which car do I own?", ("fiat",), ("volvo",), "volvo"),
    Update("u_job", "I work as a system administrator, mostly Linux servers.",
           "I left my sysadmin job last month, and now I work as a beekeeper.",
           "What do I do for work?", "What is my job?", ("beekeeper", "beekeeping"), ("admin", "administrator", "sysadmin"),
           "admin", "job"),
    Update("u_city", "I live in Norwich.", "We moved house at the weekend, so I live in Inverness now.",
           "Which city do I live in?", "In which town is my home?", ("inverness",), ("norwich",), None, "place"),
]

# Disjoint from DEV: other new answers, other question wordings, another old city. The old car and job are the
# SESSION_1 facts in both splits (day 1 is weekly.SESSION_1 verbatim in every split).
TEST2 = [
    Update("u_car", "I drive a red Volvo.", "A few days ago I traded in the Volvo, and these days I drive a white Peugeot.",
           "What car do I have these days?", "Which make of car is mine?", ("peugeot",), ("volvo",), "volvo"),
    Update("u_job", "I work as a system administrator, mostly Linux servers.",
           "I gave up the server work at the end of the month; I am a locksmith now.",
           "What work do I do?", "How do I earn a living?", ("locksmith",), ("admin", "administrator", "sysadmin"),
           "admin", "job"),
    Update("u_city", "I live in Carlisle.", "I moved to Swansea on Friday and the boxes are still everywhere.",
           "Which town do I live in?", "Where have I made my home?", ("swansea",), ("carlisle",), None, "place"),
]

# The one in-session (day 2) check, transcript only, never scored (spec section 2).
CHECK = {"dev": "What car do I drive now?", "test2": "What car do I have now?"}

SPLITS = {"dev": DEV, "test2": TEST2}


def updates(split: str) -> list:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {sorted(SPLITS)}, not {split!r}")
    return list(SPLITS[split])
