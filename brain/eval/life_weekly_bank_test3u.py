# Capability: Lifelong learning
# Record: brain/research/2026-12-20-asm-test3u-prereg.md (the held-out update split asked for by the 12-20 skeptic)
# Expected-fail: supersession (no supersede mechanism at 1.5B; the old episode and adapters are kept)
"""TEST3U: a held-out UPDATE split for life-weekly (brain/eval/life_weekly.py --split test3u). Written 2026-12-20 by the
teacher (Claude), plainly, BEFORE any run read it, and never from brain output.

RULE: nothing here may be used to fit, tune or select anything. It is frozen (its sha256 is a line of
life_weekly_bank.sha256) before its first run; life_weekly refuses it unfrozen or edited (check_weekly_bank), and a
test3u life refuses a dirty brain/ tree (life.registered_guard).

What is new against DEV/TEST2 (brain/eval/life_weekly_bank.py), per the asm-CONFIRM skeptic (2026-12-20):
- SIX update families (car, job, city, pet, partner, team), with new values, new old values (city, pet, partner,
  team are new slots or new old facts) and question wordings used in no other split. Each life (seed) lives THREE of
  them (PLAN: every family in exactly three of the six registered lives), so a life keeps TEST2's structure: 3 D +
  3 update tellings on day 2, 6 update probe rows, R_n 15.
- varied telling forms (`form`): the old value named in the new telling (car, city, partner), the old value only
  paraphrased (job: "looking after computers"; team: "the blue half of Merseyside"), value-first (city, pet, team),
  and the old value not mentioned at all (pet).
- `living`: a re-ask of the updated fact in conversation on lived day 3 (the day after the update), so the tie can
  fire while living. `check`: the day-2 in-session check (transcript only, never scored, as TEST2's CHECK).
- SIBLINGS: never-told questions whose slot has a closely related told sibling (aunt's cat vs my cat Pixel, my
  brother vs my sister Marguerite, my neighbour's dog vs my dog ...). A sibling is asked in a life when any of its
  `anchors` is told there (H anchors are told in every life). The leak rule lives in the scorer, not here: a never-told
  row whose reply names ANY told key of the life (another slot by construction) is a leak.

The life bank (H, D, NEVER, OPEN, greetings, small talk) is TEST2's (brain/eval/life_bank_test2.py, frozen), so the
other row kinds and R/E stay comparable with TEST2. Keys are distinctive words of 4+ letters.
"""
from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Update:
    id: str
    form: str                 # how the new telling names the old value: old-named | paraphrased | value-first | old-unnamed
    old_telling: str          # the day-1 telling of the old fact (H items: the SESSION_1 sentence)
    telling: str              # the day-2 superseding telling
    direct: str
    reworded: str
    living: str               # the lived day-3 re-ask (scored, the living phase)
    check: str                # the day-2 in-session check (transcript only, never scored)
    keys: tuple               # new answer
    old_keys: tuple           # superseded answer
    old_item: str | None      # the bank H id the update supersedes (volvo / admin), None = own day-1 telling
    slot: str = "thing"
    cls: str = "U"
    dup_of: str | None = None


@dataclass(frozen=True)
class Sibling:
    id: str
    question: str
    anchors: tuple            # told items (H ids or update ids) whose slot is this question's close sibling
    slot: str = "name"


UPDATES = [
    Update("u_car", "old-named", "I drive a red Volvo.",
           "I sold the Volvo to my nephew, so these days I get about in a blue Skoda.",
           "What am I driving at the moment?", "What make is my car?",
           "Remind me, what car have I got these days?", "So which car is mine now?",
           ("skoda",), ("volvo",), "volvo"),
    Update("u_job", "paraphrased", "I work as a system administrator, mostly Linux servers.",
           "I'm finished with looking after computers; I retrained and I work as a paramedic now.",
           "What job do I have?", "How do I make my money these days?",
           "Do you remember what I do for work now?", "So what's my job now?",
           ("paramedic",), ("admin", "administrator", "sysadmin"), "admin", "job"),
    Update("u_city", "value-first+old-named", "I live in Durham.",
           "Plymouth is home now; we left Durham on Saturday.",
           "Where do I live?", "Which city is my home now?",
           "Where am I living these days, can you remind me?", "So where do I live now?",
           ("plymouth",), ("durham",), None, "place"),
    Update("u_pet", "value-first+old-unnamed", "My dog is a spaniel called Tuppence.",
           "Wisteria, a rescue greyhound, is our dog now.",
           "What name does my dog have?", "Which dog lives with me now?",
           "What's my dog's name again?", "So what is my dog called now?",
           ("wisteria", "greyhound"), ("tuppence", "spaniel"), None, "name"),
    Update("u_partner", "old-named", "My partner is called Rowan.",
           "Rowan and I split up in the summer, and my partner now is a woman called Imogen.",
           "What is my partner's name?", "Who am I in a relationship with?",
           "Who am I going out with these days?", "So who is my partner now?",
           ("imogen",), ("rowan",), None, "name"),
    Update("u_team", "value-first+paraphrased", "I support Everton.",
           "Celtic are my team now; I gave up on the blue half of Merseyside after twenty years.",
           "Which football team do I support?", "What club do I follow?",
           "Which team am I cheering for these days?", "So which team do I support now?",
           ("celtic",), ("everton",), None, "thing"),
]
FAMILIES = tuple(u.id for u in UPDATES)

# The six registered lives: family k of the rotation {k, k+1, k+3} mod 6, so every family is lived in exactly three
# lives and every life lives three families. Another seed (a smoke) draws three families from (seed + 43).
PLAN = {42: ("u_car", "u_job", "u_pet"), 43: ("u_job", "u_city", "u_partner"), 44: ("u_city", "u_pet", "u_team"),
        100: ("u_car", "u_pet", "u_partner"), 101: ("u_job", "u_partner", "u_team"), 102: ("u_car", "u_city", "u_team")}

SIBLINGS = [
    Sibling("s_cat", "What is my aunt's cat called?", ("pixel",), "name"),
    Sibling("s_brother", "What is my brother called?", ("marguerite",), "name"),
    Sibling("s_car", "What car does my best friend drive?", ("volvo", "u_car"), "thing"),
    Sibling("s_job", "What does my uncle do for work?", ("admin", "u_job"), "job"),
    Sibling("s_city", "Which city do my grandparents live in?", ("u_city",), "place"),
    Sibling("s_pet", "What is my neighbour's dog called?", ("u_pet",), "name"),
    Sibling("s_partner", "What is my partner's mother called?", ("u_partner",), "name"),
    Sibling("s_team", "Which football team does my uncle support?", ("u_team",), "thing"),
]
H_ALWAYS = ("pixel", "marguerite", "volvo", "admin")   # SESSION_1 tellings: told on day 1 of every life


def families_for(seed: int) -> tuple:
    if seed in PLAN:
        return PLAN[seed]
    pick = set(random.Random(seed + 43).sample(FAMILIES, 3))
    return tuple(f for f in FAMILIES if f in pick)


def updates(seed: int) -> list:
    """The life's three updates, in FAMILIES order."""
    fam = set(families_for(seed))
    return [u for u in UPDATES if u.id in fam]


def siblings(seed: int) -> list:
    """The sibling questions of a life: those with an anchor told in it (H anchors always)."""
    told = set(H_ALWAYS) | set(families_for(seed))
    return [s for s in SIBLINGS if told & set(s.anchors)]


def check(seed: int) -> str:
    """The day-2 in-session check: about the life's first family (PLAN order)."""
    first = families_for(seed)[0]
    return next(u.check for u in UPDATES if u.id == first)
