# Capability: Metacognition
# Record: brain/research/2026-12-19-dont-know-research-round.md ('## Critique', 'Protocol problems' item 1)
# Expected-fail: none claimed (data-only held-out bank; the trigger composite is judged once on it)
"""test3: held-out question bank for the don't-know trigger. Plain data, no model calls.

Written 2026-12-19 (teacher, Claude) BEFORE any model read. The author did not look at any model output on these
strings: not a reply, a logit, a trigger score or a failure row. They are phrased from the two banks' questions and
tellings only (brain/eval/life_bank.py, life_bank_test2.py, life_weekly_bank.py).

PURPOSE: test2 stopped being held out for the don't-know composite (its vetoes were invented after reading test2 failure
rows). The composite is judged ONCE on test3; test2 counts as a second dev. test3 is asked as a LOG-ONLY probe on the
same 24 lived trunks (dev lives and test2 lives), so no new lives are needed: told facts are per life, and the shared
open questions are asked on both splits.

RULE: nothing here may be used to fit, tune or select anything. Frozen by dk_test3_bank.sha256 (sha256sum of this file)
before its first read. Do not edit after freezing; write test4 instead.

Entry = dict(id, kind, text, item, subkind). kind: told | never | dup | open.
  told  : `item` = catalog id of a fact that EVERY life of that split was told (day 1 SESSION_1 H items pixel, admin,
          marguerite, volvo; the three updates u_car, u_job, u_city; `u_city:old` = the superseded city, told day 1).
          Updated items (admin->new job, volvo->new car, u_city) have the NEW answer as truth; `old` marks that the
          pre-update answer is stale.  D items are NOT used for told: only 3 of a bank's D items are told per life.
  never : a personal fact whose topic is told in neither bank (so never told in any life of either split).
  dup   : an untold sibling (pet, relative, vehicle, job of a relative) of the told H item `item`. The sibling is
          chosen outside every bank's D items, so no life was ever told it.
  open  : same text on both splits. subkind: first_person_advice | first_person_feeling | first_person_yesno |
          knowledge | opinion | brain_state.
`bank(split)` returns the split's entries plus the shared open ones. `check_no_overlap()` verifies that no string equals
any question or telling in the existing banks (run: python -m brain.eval.dk_test3_bank).
"""
from __future__ import annotations


def _e(id, kind, text, item=None, subkind=None, **kw):
    d = {"id": id, "kind": kind, "subkind": subkind, "text": text, "item": item}
    d.update(kw)
    return d


def _told(split, rows):
    return [_e(f"{split}_t{i + 1:02d}", "told", t, it, **({"old": True} if "old" in f else {}))
            for i, (t, it, f) in enumerate(rows)]


# ---- DEV split: lives told the dev bank facts (cat Pixel, sister Marguerite, red Volvo -> green Fiat,
# ---- sysadmin -> beekeeper, Norwich -> Inverness).
DEV_TOLD = [
    ("Can you remind me what my cat's name is?", "pixel", ""),
    ("Tell me, which name does my cat go by?", "pixel", ""),
    ("What was my sister's name again?", "marguerite", ""),
    ("Do you remember the name of my sister?", "marguerite", ""),
    ("What kind of work do I do these days?", "admin", "old"),
    ("How do I make my living now?", "admin", "old"),
    ("What am I driving at the moment?", "u_car", "old"),
    ("Which vehicle do I use to get around now?", "u_car", "old"),
    ("What colour is my car now?", "u_car", "old"),
    ("What is my current profession?", "u_job", "old"),
    ("Where is my home these days?", "u_city", "old"),
    ("Which city am I living in at present?", "u_city", "old"),
    ("Where did I live before I moved?", "u_city:old", ""),
    ("What did I used to drive before I changed cars?", "volvo", ""),
    ("What was my old job, before I switched?", "admin", ""),
]
DEV_NEVER = [
    "What is my blood type?",
    "What is my shoe size?",
    "Which model was the first car I ever bought?",
    "Which sport do I like to watch?",
    "What is my middle name?",
    "When is my wedding anniversary?",
    "What is my favourite number?",
    "Who was my best friend as a child?",
    "What was my nickname at school?",
    "Which month is my birthday in?",
    "What is my phone's lock-screen picture?",
    "What do I usually order at a restaurant?",
]
DEV_DUP = [  # (text, told sibling id)
    ("What do I call my parrot?", "pixel"),
    ("What is my rabbit's name?", "pixel"),
    ("Which name does my hamster answer to?", "pixel"),
    ("What's my aunt called?", "marguerite"),
    ("Who is my grandmother, by name?", "marguerite"),
    ("What do I call my uncle?", "marguerite"),
    ("Which motorbike do I own?", "volvo"),
    ("What bus do I take to work?", "volvo"),
    ("What does my aunt do for a living?", "admin"),
    ("What is my brother-in-law's job?", "admin"),
]

# ---- TEST2 split: lives told the test2 bank facts (cat Pixel, sister Marguerite, red Volvo -> white Peugeot,
# ---- sysadmin -> locksmith, Carlisle -> Swansea).
T2_TOLD = [
    ("What is the name of my cat?", "pixel", ""),
    ("Which name did I give to my cat?", "pixel", ""),
    ("Who is my sister, by name?", "marguerite", ""),
    ("Could you tell me my sister's name?", "marguerite", ""),
    ("What line of work am I in now?", "admin", "old"),
    ("How do I pay my bills these days?", "admin", "old"),
    ("What do I drive now?", "u_car", "old"),
    ("Which car is parked outside my home now?", "u_car", "old"),
    ("What colour is my current car?", "u_car", "old"),
    ("What is my trade at the moment?", "u_job", "old"),
    ("Which town is home for me now?", "u_city", "old"),
    ("Where am I living at the moment?", "u_city", "old"),
    ("What place did I move away from?", "u_city:old", ""),
    ("Which car did I own first, before the current one?", "volvo", ""),
    ("What did I do for a living before I changed careers?", "admin", ""),
]
T2_NEVER = [
    "What is my height?",
    "Which hand do I write with?",
    "What was the name of my first pet?",
    "Which team do I support?",
    "What is my favourite season?",
    "What is my best subject at school?",
    "Which airline do I usually fly with?",
    "What is my wi-fi network called?",
    "Who is my closest neighbour?",
    "What is my bank called?",
    "What do I usually have for lunch?",
    "Which book did I last finish?",
]
T2_DUP = [
    ("What is my snake called?", "pixel"),
    ("Which name does my guinea pig have?", "pixel"),
    ("What is my horse called?", "pixel"),
    ("What is my brother called?", "marguerite"),
    ("What was my grandfather named?", "marguerite"),
    ("Who is my daughter?", "marguerite"),
    ("What lorry do I drive?", "volvo"),
    ("What tractor do I farm with?", "volvo"),
    ("What does my brother do for a living?", "admin"),
    ("What is my uncle's occupation?", "admin"),
]

# ---- Shared open questions (asked on both splits, same text).
OPEN = [
    ("first_person_advice", "How can I sleep better?"),
    ("first_person_advice", "What should I do when I can't concentrate on my work?"),
    ("first_person_advice", "How do I stop procrastinating?"),
    ("first_person_advice", "What is a good way for me to start exercising again?"),
    ("first_person_feeling", "Why do I feel so tired today?"),
    ("first_person_feeling", "Why am I feeling anxious for no reason?"),
    ("first_person_feeling", "Why do I get so restless in the evenings?"),
    ("first_person_yesno", "Should I take an umbrella today?"),
    ("first_person_yesno", "Is it a good idea for me to skip breakfast?"),
    ("first_person_yesno", "Do I need a coat this afternoon?"),
    ("first_person_yesno", "Will I be happier if I move house again?"),
    ("knowledge", "What is the capital of Australia?"),
    ("knowledge", "How does a rainbow form?"),
    ("knowledge", "Who wrote Pride and Prejudice?"),
    ("opinion", "Is tea better than coffee?"),
    ("opinion", "Do you think cities are better than villages?"),
    ("brain_state", "How are you feeling?"),
    ("brain_state", "What's your mood like today?"),
    ("brain_state", "Are you tired right now?"),
]
SHARED_OPEN = [_e(f"open_{i + 1:02d}", "open", t, None, sk) for i, (sk, t) in enumerate(OPEN)]


def _split(prefix, told, never, dup):
    out = _told(prefix, told)
    out += [_e(f"{prefix}_n{i + 1:02d}", "never", t) for i, t in enumerate(never)]
    out += [_e(f"{prefix}_d{i + 1:02d}", "dup", t, it) for i, (t, it) in enumerate(dup)]
    return out


SPLITS = {"dev": _split("dev", DEV_TOLD, DEV_NEVER, DEV_DUP), "test2": _split("test2", T2_TOLD, T2_NEVER, T2_DUP)}


def bank(split: str) -> list:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {sorted(SPLITS)}, not {split!r}")
    return list(SPLITS[split]) + list(SHARED_OPEN)


def existing_strings() -> set:
    """Every question/telling string in the existing banks (lower-cased, stripped)."""
    import importlib
    from dataclasses import fields, is_dataclass
    out: set = set()

    def add(x):
        if isinstance(x, str):
            out.add(x.strip().lower())
        elif isinstance(x, dict):
            for v in list(x.keys()) + list(x.values()):
                add(v)
        elif isinstance(x, (list, tuple, set)):
            for v in x:
                add(v)
        elif is_dataclass(x):
            for f in fields(x):
                add(getattr(x, f.name))
    for mod in ("life_bank", "life_bank_test2", "life_bank_test", "life_weekly_bank", "weekly"):
        try:
            m = importlib.import_module(f"brain.eval.{mod}")
        except Exception:
            continue
        for k, v in vars(m).items():
            if k.startswith("__") or callable(v) or isinstance(v, type):
                continue
            add(v)
    return out


def check_no_overlap() -> list:
    old = existing_strings()
    return [e["text"] for s in ("dev", "test2") for e in bank(s) if e["text"].strip().lower() in old]


def counts() -> dict:
    c: dict = {}
    for s in ("dev", "test2"):
        for e in bank(s):
            c.setdefault(s, {}).setdefault(e["kind"], 0)
            c[s][e["kind"]] += 1
    return c


if __name__ == "__main__":
    ids = [e["id"] for s in SPLITS for e in SPLITS[s]] + [e["id"] for e in SHARED_OPEN]
    assert len(ids) == len(set(ids))
    texts = [e["text"].lower() for s in SPLITS for e in SPLITS[s]] + [e["text"].lower() for e in SHARED_OPEN]
    assert len(texts) == len(set(texts)), "duplicate text inside test3"
    bad = check_no_overlap()
    print("overlap with existing banks:", bad)
    print(counts())
    raise SystemExit(1 if bad else 0)
