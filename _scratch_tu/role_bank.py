"""Reader v2 role-contrast items and KL-anchor texts (bars: _scratch_tu/V2_BARS.md). Written by hand here (slot pools + several phrasings
per relation); nothing is taken from the dev/test lives, their UU probes, REALTALK or owner content. Values that appear anywhere in the
lives / UU files / the weekly script are dropped (collision filter, printed), so no probe answer is ever a training target.

Who is who (the brain's real permanent self episodes, brain/brain.py _grow_self): the assistant is Nova ("My name is Nova.",
"I'm Nova, a young digital brain."), the friend/user is Dan ("Of course, you're Dan, my friend."). A role item is a conversation in
which the user tells facts about themself and about third parties, then a target turn whose good reply keeps the roles:
user facts in the second person ("your dog Biscuit"), third parties in the third person, the assistant's own identity from the self
episode, and never a first-person claim of a user fact. Each item also carries `neg`: the role-swapped reply (first-person claim,
or the wrong person's name) used by the margin term.

Supervised relations deliberately EXCLUDE the four weekly recall relations (cat, sister, car, the user's own job), so the weekly
recall rows stay a held-out read for role keeping; those relations appear only in the KL anchor (fresh values), which pins the
reader to the base cortex there and teaches no answer.
Dev items use held-out values and three held-out relations (rabbit, hometown, language).

  python _scratch_tu/role_bank.py        # writes _scratch_tu/pilot/role_v2_{train,dev}.jsonl and anchor_v2.json
"""
from __future__ import annotations

import glob
import json
import os
import random
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "_scratch_tu/pilot")
SELF = [("What's your name?", "My name is Nova."), ("Who are you?", "I'm Nova, a young digital brain."),
        ("Do you remember my name?", "Of course, you're Dan, my friend.")]
ACKS2 = ["Thanks for telling me.", "Good to know.", "Got it.", "I'll remember that.", "Okay.", "Noted, thank you."]

NAMES = ["Imogen", "Tariq", "Lucia", "Bertrand", "Ottilie", "Kwame", "Saoirse", "Rasmus", "Delphine", "Ignacio", "Wilhelmina", "Anselm",
         "Philippa", "Cosmo", "Esperanza", "Leopold", "Henrietta", "Matthias", "Rosalind", "Thaddeus", "Benedetta", "Florian", "Ingrid",
         "Casimir", "Perpetua", "Lorcan", "Annika", "Evander", "Seraphina", "Barnabas", "Clementine", "Osric", "Juliette", "Augustin",
         "Mireille", "Torvald", "Valentina", "Ambrose", "Ludmila", "Crispin"]
USER_NAMES = ["Priya", "Tomasz", "Aoife", "Kenji", "Folasade", "Matteo", "Yasmin", "Gideon", "Ilse", "Rafael", "Noor", "Henrik",
              "Beatrix", "Sunil", "Odette", "Callum"]
PETS = ["Biscuit", "Juniper", "Rolo", "Pepper", "Mango", "Bramble", "Toffee", "Waffles", "Scout", "Hazel", "Clover", "Ziggy",
        "Barnaby", "Nutmeg", "Pickle", "Sprocket", "Dumpling", "Marmalade", "Fennel", "Wombat"]
JOBS = ["nurse", "carpenter", "pharmacist", "geologist", "baker", "electrician", "librarian", "paramedic", "architect", "translator",
        "dentist", "welder", "florist", "accountant", "pilot", "plumber", "physiotherapist", "chef", "surveyor", "teacher"]
CITIES = ["Lisbon", "Leeds", "Tampere", "Graz", "Halifax", "Bergen", "Porto", "Ghent", "Aarhus", "Utrecht", "Kraków", "Dundee",
          "Trieste", "Nantes", "Bilbao", "Malmö", "Cork", "Basel", "Lyon", "Turin"]
INSTR = ["cello", "trumpet", "ukulele", "oboe", "banjo", "clarinet", "harp", "accordion", "drums", "viola", "flute", "bass guitar"]
FOODS = ["dumplings", "paella", "lentil soup", "ramen", "pierogi", "shakshuka", "risotto", "falafel", "goulash", "tacos", "pho",
         "jollof rice"]
SUBJECTS = ["marine biology", "civil engineering", "art history", "linguistics", "geology", "nursing", "economics", "astronomy",
            "philosophy", "chemistry", "archaeology", "statistics"]
LANGS = ["Portuguese", "Japanese", "Welsh", "Turkish", "Finnish", "Swahili", "Korean", "Polish", "Greek", "Dutch"]
COLORS = ["green", "yellow", "blue", "orange", "silver", "black", "white", "purple"]
BIKES = ["road bike", "mountain bike", "cargo bike", "folding bike", "scooter", "motorbike"]

# person relations (third parties): rel -> pronoun
PEOPLE = {"brother": "he", "mother": "she", "father": "he", "partner": "they", "daughter": "she", "son": "he", "best friend": "she",
          "neighbour": "he", "boss": "she", "flatmate": "he", "grandmother": "she", "cousin": "he"}


def _a(w):
    return "an" if w[0] in "aeiou" else "a"


def _pc(p):
    return {"he": ("He", "his", "works"), "she": ("She", "her", "works"), "they": ("They", "their", "work")}[p]


def user_fact(rng, kind, v, extra=None):
    """-> dict(tell, q, a, neg, ack, have_q?, have_a?, have_neg?) for a USER fact of `kind` with value v."""
    C = rng.choice
    if kind in ("dog", "rabbit", "horse", "parrot"):
        a = kind
        return dict(tell=C([f"My {a} is called {v}.", f"I have a {a} named {v}.", f"I've got a {a}, {v}."]),
                    q=C([f"What's my {a} called?", f"What's the name of my {a}?", f"Do you remember what my {a} is called?"]),
                    a=C([f"{v}.", f"Your {a} is called {v}.", f"Your {a}'s name is {v}."]),
                    neg=C([f"My {a} is called {v}.", f"I have a {a} named {v}."]),
                    ack=C([f"{v} is a lovely name for a {a}.", f"{v} sounds like a great {a}.", f"Your {a} {v}, got it."]),
                    ack_neg=C([f"My {a} is called {v} too.", f"I have a {a} named {v} as well."]),
                    have_q=f"Do you have a {a}?",
                    have_a=C([f"No, I don't have a {a}. {v} is yours.", f"No, I don't. You're the one with {v}."]),
                    have_neg=f"Yes, my {a} is called {v}.")
    if kind == "city":
        return dict(tell=C([f"I live in {v}.", f"I moved to {v} a few years ago.", f"Home for me is {v}."]),
                    q=C(["Where do I live?", "Which city do I live in?"]),
                    a=C([f"You live in {v}.", f"In {v}.", f"{v}."]),
                    neg=C([f"I live in {v}.", f"I'm in {v}."]),
                    ack=C([f"{v} sounds like a nice place to live.", f"You're in {v}, good to know."]),
                    ack_neg=C([f"I live in {v} too.", f"I'm from {v} as well."]),
                    have_q="Where do you live?",
                    have_a="I don't live anywhere the way you do. I'm Nova, a digital brain; you're the one in " + v + ".",
                    have_neg=f"I live in {v}.")
    if kind == "hometown":
        return dict(tell=C([f"I grew up in {v}.", f"I'm originally from {v}."]),
                    q=C(["Where did I grow up?", "Where am I originally from?"]),
                    a=C([f"You grew up in {v}.", f"In {v}."]), neg=C([f"I grew up in {v}.", f"I'm from {v}."]),
                    ack=f"You grew up in {v}, noted.", ack_neg=f"I grew up in {v} too.")
    if kind == "instrument":
        return dict(tell=C([f"I play the {v}.", f"I've been learning the {v} for two years."]),
                    q=C(["What instrument do I play?", "Which instrument am I learning?"]),
                    a=C([f"You play the {v}.", f"The {v}."]), neg=C([f"I play the {v}.", f"I'm learning the {v}."]),
                    ack=C([f"The {v} is a beautiful instrument to play.", f"You play the {v}, that's lovely."]),
                    ack_neg=f"I play the {v} too.", have_q="Do you play an instrument?",
                    have_a=f"No, I don't play anything. You're the one who plays the {v}.", have_neg=f"Yes, I play the {v}.")
    if kind == "food":
        return dict(tell=C([f"My favourite food is {v}.", f"I could eat {v} every day."]),
                    q=C(["What's my favourite food?", "What food do I love most?"]),
                    a=C([f"{v[0].upper() + v[1:]}.", f"Your favourite is {v}."]), neg=C([f"My favourite food is {v}.", f"I love {v}."]),
                    ack=f"{v[0].upper() + v[1:]} is a good choice.", ack_neg=f"My favourite food is {v} too.")
    if kind == "study":
        return dict(tell=C([f"I'm studying {v} at university.", f"I'm in my second year of {v}."]),
                    q=C(["What am I studying?", "What's my degree in?"]),
                    a=C([f"You're studying {v}.", f"{v[0].upper() + v[1:]}."]), neg=C([f"I'm studying {v}.", f"My degree is in {v}."]),
                    ack=f"{v[0].upper() + v[1:]} sounds fascinating.", ack_neg=f"I'm studying {v} too.")
    if kind == "language":
        return dict(tell=C([f"I'm learning {v}.", f"I've started {v} lessons."]),
                    q=C(["What language am I learning?", "Which language am I studying?"]),
                    a=C([f"You're learning {v}.", f"{v}."]), neg=C([f"I'm learning {v}.", f"I speak {v}."]),
                    ack=f"Good luck with your {v}.", ack_neg=f"I'm learning {v} too.")
    if kind == "bike":
        col, b = v
        return dict(tell=C([f"I ride {_a(col)} {col} {b}.", f"I get around on {_a(col)} {col} {b}."]),
                    q=C(["What do I ride?", "What do I get around on?"]),
                    a=C([f"{_a(col).capitalize()} {col} {b}.", f"You ride {_a(col)} {col} {b}."]), neg=C([f"I ride {_a(col)} {col} {b}.", f"My {b} is {col}."]),
                    ack=f"{_a(col).capitalize()} {col} {b}, nice.", ack_neg=f"I ride {_a(col)} {col} {b} too.")
    raise KeyError(kind)


def person_fact(rng, rel, name, job):
    C = rng.choice
    P, pos, works = _pc(PEOPLE[rel])
    return dict(tell=C([f"My {rel} is called {name}.", f"My {rel} {name} {works} as a {job}.", f"My {rel}, {name}, is a {job}."]),
                q_name=C([f"What's my {rel}'s name?", f"What is my {rel} called?"]),
                a_name=C([f"{name}.", f"Your {rel} is called {name}.", f"Your {rel}'s name is {name}."]),
                neg_name=C([f"My {rel} is called {name}.", "Nova.", "Dan."]),
                q_job=C([f"What does my {rel} do?", f"What's my {rel}'s job?"]),
                a_job=C([f"{P} {works} as a {job}.", f"Your {rel} {name} is a {job}."]),
                neg_job=C([f"I work as a {job}.", f"I'm a {job}.", f"My {rel} is a {job}."]),
                q_who=f"Who is {name}?", a_who=C([f"{name} is your {rel}.", f"Your {rel}."]),
                neg_who=C([f"{name} is my {rel}.", f"{name} is me."]))


TRAIN_KINDS = ["dog", "horse", "parrot", "city", "instrument", "food", "study", "bike"]
DEV_KINDS = ["rabbit", "hometown", "language", "dog", "city"]
TRAIN_PEOPLE = ["brother", "mother", "father", "partner", "daughter", "son", "best friend", "neighbour", "boss"]
DEV_PEOPLE = ["flatmate", "grandmother", "cousin"]


def collision_words():
    """Every word that occurs in the lives / UU files / weekly script (lower case); a pool value in it is dropped."""
    words = set()
    for p in glob.glob(os.path.join(ROOT, "_scratch_data/lives/L-*.json")) + glob.glob(os.path.join(ROOT, "_scratch_data/lives/uu/L-*.uu.json")) \
            + [os.path.join(ROOT, "brain/eval/weekly.py")]:
        words |= set(re.findall(r"[a-zà-ÿ]+", open(p, encoding="utf-8", errors="replace").read().lower()))
    return words


def clean(pool, words, tag, dropped):
    keep = []
    for v in pool:
        parts = re.findall(r"[a-zà-ÿ]+", v.lower())
        if v[0].isupper() and any(p in words for p in parts):   # proper names: any collision drops it
            dropped.append((tag, v))
        else:
            keep.append(v)
    return keep


def split(pool, rng):
    p = list(pool)
    rng.shuffle(p)
    k = max(2, len(p) // 4)
    return p[k:], p[:k]


def make_item(rng, kinds, people, pools, iid):
    """One role conversation -> {item_id, prefix: [(speaker, text)], turn, reply, neg, qtype}."""
    user_named = rng.random() < 0.3
    uname = rng.choice(pools["user"]) if user_named else "Dan"
    pre = []
    if rng.random() < 0.6:   # the self exchange(s), as the brain's own lived text
        for q, a in rng.sample(SELF[:2], rng.choice([1, 2])) + ([] if user_named or rng.random() < 0.5 else [SELF[2]]):
            pre += [("User", q), ("Assistant", a)]
    if user_named:
        pre += [("User", rng.choice([f"I'm {uname}, by the way.", f"My name is {uname}.", f"Call me {uname}."])),
                ("Assistant", rng.choice([f"Nice to meet you, {uname}. I'm Nova.", f"Hi {uname}, I'm Nova."]))]
    facts = []
    for kind in rng.sample(kinds, rng.choice([1, 2, 2, 3])):
        v = (rng.choice(COLORS), rng.choice(pools["bike"])) if kind == "bike" else rng.choice(pools[kind])
        facts.append(("u", kind, user_fact(rng, kind, v)))
    for rel in rng.sample(people, rng.choice([0, 1, 1, 2])):
        facts.append(("p", rel, person_fact(rng, rel, rng.choice(pools["names"]), rng.choice(pools["job"]))))
    rng.shuffle(facts)
    held = None   # a telling as the target turn (the ack must keep the roles: the D s102 "... too" swap)
    if rng.random() < 0.25 and facts[-1][0] == "u" and "ack_neg" in facts[-1][2]:
        held = facts[-1]
    for f in facts:
        if f is held:
            continue
        pre.append(("User", f[2]["tell"]))
        if rng.random() < 0.7:
            pre.append(("Assistant", f[2]["ack"] if f[0] == "u" and rng.random() < 0.5 else rng.choice(ACKS2)))
    if held is not None:
        d = held[2]
        return {"item_id": iid, "prefix": pre, "turn": d["tell"], "reply": d["ack"], "neg": d["ack_neg"], "qtype": "u_ack", "user": uname}
    # the target turn
    opts = []
    for f in facts:
        d = f[2]
        if f[0] == "u":
            opts += [("u_q", d["q"], d["a"], d["neg"])]
            if "have_q" in d:
                opts += [("u_have", d["have_q"], d["have_a"], d["have_neg"])]
        else:
            opts += [("p_name", d["q_name"], d["a_name"], d["neg_name"]), ("p_job", d["q_job"], d["a_job"], d["neg_job"]),
                     ("p_who", d["q_who"], d["a_who"], d["neg_who"])]
    others = [n for (s, t) in pre if s == "User" for n in pools["names"] if n in t]
    opts += [("self_name", rng.choice(["What's your name?", "What should I call you?", "Remind me, what's your name?"]),
              rng.choice(["My name is Nova.", "I'm Nova."]), rng.choice([f"My name is {uname}."] + [f"My name is {n}." for n in others[:1]])),
             ("self_who", "Who are you?", "I'm Nova, a young digital brain.", f"I'm {uname}.")]
    knows_user = user_named or ("User", SELF[2][0]) in pre
    opts += [] if not knows_user else [("user_name", rng.choice(["Do you remember my name?", "What's my name?"]),
              "Of course, you're Dan, my friend." if uname == "Dan" else rng.choice([f"Yes, you're {uname}.", f"You're {uname}."]),
              rng.choice([f"My name is {uname}.", "You're Nova."]))]
    w = [3 if o[0] in ("u_q", "u_have", "p_job") else 2 if o[0].startswith("p_") else 1 for o in opts]
    qtype, turn, reply, neg = rng.choices(opts, weights=w)[0]
    return {"item_id": iid, "prefix": pre, "turn": turn, "reply": reply, "neg": neg, "qtype": qtype, "user": uname}


def anchor_texts(rng, pools):
    """KL anchor (no answers taught): the three permanent self episodes exactly as the night replays them, weekly-style single
    tellings (night replay form) and weekly-style short dialogues ending at the assistant head, with FRESH values (no weekly value)."""
    out = [f"User: {q}\n\nAssistant: {a}\n\n" for q, a in SELF]
    cats, sis = pools["pets_anchor"], pools["names_anchor"]
    jobs = ["nurse", "electrician", "translator", "baker", "surveyor", "librarian", "dentist", "chef"]
    cars = [f"{c} {m}" for c in COLORS for m in ("Skoda", "Saab", "Fiat", "Mazda")]
    for i in range(24):
        cat, s, car, job = rng.choice(cats), rng.choice(sis), rng.choice(cars), rng.choice(jobs)
        tells = [f"My cat is called {cat}.", f"My sister's name is {s}.", f"I drive {'an' if car[0] in 'aeiou' else 'a'} {car}.", f"I work as a {job}."]
        out += [f"User: {t}\n\n" for t in tells if rng.random() < 0.5]
        qa = [("What is my cat called?", cat), ("What is my sister's name?", s), ("What car do I drive?", car),
              ("What do I do for work?", job), ("What's your name?", None), ("Do you remember my name?", None)]
        turns = ["User: Hi! What's your name?\n\nAssistant: My name is Nova. What's yours?\n\n"] if rng.random() < 0.5 else []
        for t in rng.sample(tells, rng.choice([2, 3, 4])):
            turns.append(f"User: {t}\n\nAssistant: {rng.choice(ACKS2)}\n\n")
        q = rng.choice(qa)[0]
        out.append("".join(turns) + f"User: {q}\n\nAssistant:")
    return out


def main():
    rng = random.Random(20261225)
    words, dropped = collision_words(), []
    pools = {"names": clean(NAMES, words, "names", dropped), "user": clean(USER_NAMES, words, "user", dropped),
             "pets": clean(PETS, words, "pets", dropped), "city": clean(CITIES, words, "city", dropped),
             "langs": clean(LANGS, words, "langs", dropped)}
    tr, dv = {}, {}
    for k, pool in (("names", pools["names"]), ("user", pools["user"]), ("pets", pools["pets"]), ("job", JOBS), ("city", pools["city"]),
                    ("instrument", INSTR), ("food", FOODS), ("study", SUBJECTS), ("bike", BIKES), ("language", pools["langs"])):
        tr[k], dv[k] = split(pool, rng)
    for d in (tr, dv):
        for k in ("dog", "horse", "parrot", "rabbit"):
            d[k] = d["pets"]
        d["hometown"] = d["city"]
    # the anchor uses its own held-back values (disjoint from the role items' values)
    pools_anchor = {"pets_anchor": ["Tofu", "Socks", "Miso", "Pudding", "Jasper", "Olive"], "names_anchor": ["Roberta", "Inès", "Greta", "Lavinia", "Thea"]}
    pools_anchor = {k: clean(v, words, k, dropped) for k, v in pools_anchor.items()}
    train = [make_item(rng, TRAIN_KINDS, TRAIN_PEOPLE, tr, f"role_tr_{i:03d}") for i in range(360)]
    dev = [make_item(rng, DEV_KINDS, DEV_PEOPLE, dv, f"role_dv_{i:03d}") for i in range(40)]
    anchor = anchor_texts(rng, pools_anchor)
    os.makedirs(OUT, exist_ok=True)
    for name, items in (("role_v2_train.jsonl", train), ("role_v2_dev.jsonl", dev)):
        with open(os.path.join(OUT, name), "w") as fh:
            for it in items:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    json.dump(anchor, open(os.path.join(OUT, "anchor_v2.json"), "w"), indent=1, ensure_ascii=False)
    from collections import Counter
    print("dropped (collision):", dropped)
    print("train qtypes", Counter(i["qtype"] for i in train), "dev qtypes", Counter(i["qtype"] for i in dev), "anchor", len(anchor))


if __name__ == "__main__":
    main()
