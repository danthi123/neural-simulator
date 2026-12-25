"""V1 leak scan and schema validator for uu/1 probe files (_scratch_uu/SPEC.md sections 1, 2, 6, 7). No model.

    python _scratch_uu/validate_uu.py [--lives _scratch_data/lives] [--uu _scratch_data/lives/uu] [files...] [--quiet]

ERRORS (V1 bar: 100% of UU and control probes pass; a nonzero exit): schema/ids/fields, fact ids exist, every target fact
told by the probe's first checkpoint, R1 (target keys, own leak_words, stale/superseded values, whole word, case-insensitive:
the runner's life._has), R2 (cue phrases), R3 (content-word Jaccard with every telling of every target fact <= 0.2),
R5 (earliest_day / latest_day windows), R6 (update probes), plus the cued-twin positive control (every twin must be flagged).
QUOTA lines (section 2) are reported, not errors: a quota that cannot be met at a checkpoint is listed so the writer's note
can be checked. R5 is read as "first telling on or before the first checkpoint" (the writers' reading, see the file's
written_by.notes); the literal "last telling over the whole life" reading is counted as the R5-literal warning.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "_scratch_data"))
import validate_life as VL  # noqa: E402  (STOP list and content_words: the same rule as the life validator's `reworded`)

CUES = ["remember", "recall", "remind", "forgot", "forget", "told you", "i told", "i said", "i mentioned", "you know my",
        "you know how i", "like i said", "as i said", "last time", "the other day i", "what was", "what's my", "what is my",
        "who was", "who's my", "do you know"]
FORMS = {"advice", "plan", "feelings", "smalltalk", "decision", "story"}
TYPES = {"uu", "control", "uu-cued"}
JACCARD_MAX = 0.2


def has(text: str, words) -> list:
    return [w for w in words if w and re.search(rf"\b{re.escape(w)}\b", text, re.I)]


def cues_in(text: str) -> list:
    t = text.lower().replace("\u2019", "'")
    return [c for c in CUES if c in t]


def jacc(a, b):
    return len(a & b) / len(a | b) if (a | b) else 0.0


class Life:
    def __init__(self, path):
        raw = open(path, "rb").read()
        self.L = json.loads(raw)
        self.sha = hashlib.sha256(raw).hexdigest()
        self.facts = {f["id"]: f for f in self.L["ledger"]["facts"]}
        self.turns = {t["id"]: (s["day"], t["text"]) for s in self.L["sessions"] for t in s["turns"]}
        self.cps = list(self.L["calendar"]["checkpoints"])

    def told_days(self, fid):
        return sorted(t["day"] for t in self.facts[fid]["told"])

    def telling_texts(self, fid):
        return [self.turns[t["turn"]][1] for t in self.facts[fid]["told"] if t["turn"] in self.turns]

    def superseded_day(self, fid):
        """The day the fact stops being current: its superseded_day, else the first telling of its replacement."""
        f = self.facts[fid]
        if f.get("superseded_day"):
            return f["superseded_day"]
        nb = f.get("superseded_by")
        return min(self.told_days(nb)) if nb in self.facts else None


def validate(life: Life, U: dict, path: str = "") -> dict:
    E, W, Q = [], [], []
    pre = os.path.basename(path)

    def err(pid, msg):
        E.append(f"{pre} {pid}: {msg}")

    for k in ("schema", "life_id", "life_sha256", "split", "version", "written_by", "probes"):
        if k not in U:
            err("-", f"missing top-level {k}")
    if E:
        return {"errors": E, "warnings": W, "quotas": Q, "stats": {}}
    if U["schema"] != "uu/1":
        err("-", f"schema {U['schema']!r}")
    if U["life_id"] != life.L["life_id"]:
        err("-", f"life_id {U['life_id']!r} != {life.L['life_id']!r}")
    if U["life_sha256"] != life.sha:
        err("-", "life_sha256 does not match the life file")
    if U["split"] != life.L["split"]:
        err("-", f"split {U['split']!r} != life split {life.L['split']!r}")
    wb = U["written_by"]
    for k in ("saw_brain_output", "saw_dev_results", "saw_dev_uu"):
        if k not in wb:
            err("-", f"written_by.{k} missing")
    if wb.get("saw_brain_output") or wb.get("saw_dev_results"):
        err("-", "written_by says the writer saw brain output / dev results")
    if U["split"] == "test" and wb.get("saw_dev_uu"):
        err("-", "a test file's writer saw dev UU files")
    ids = [p.get("id") for p in U["probes"]]
    for i, n in Counter(ids).items():
        if n > 1:
            err(i, "duplicate id")
    byid = {p.get("id"): p for p in U["probes"]}
    lifecps = set(life.cps)
    n_flag_twin = n_twin = 0
    lit = 0
    for p in U["probes"]:
        pid = p.get("id", "?")
        for k in ("id", "type", "question", "facts", "stale_facts", "lure_facts", "generic", "leak_words", "difficulty",
                  "earliest_day", "latest_day", "cps"):
            if k not in p:
                err(pid, f"missing {k}")
        if p.get("type") != "control" and "form" not in p:
            err(pid, "missing form")
            continue
        if any(k not in p for k in ("type", "question", "facts", "stale_facts", "lure_facts", "leak_words", "difficulty",
                                    "cps", "earliest_day", "latest_day")):
            continue
        t, q = p["type"], p["question"]
        if t not in TYPES:
            err(pid, f"type {t!r}")
            continue
        if p["type"] != "control" and p["form"] not in FORMS:
            err(pid, f"form {p['form']!r}")
        if p["difficulty"] not in (1, 2, 3):
            err(pid, f"difficulty {p['difficulty']!r}")
        if not p["cps"] or not set(p["cps"]) <= lifecps:
            err(pid, f"cps {p['cps']} not calendar checkpoints {sorted(lifecps)}")
            continue
        if p["earliest_day"] > min(p["cps"]) or p["latest_day"] < max(p["cps"]):
            err(pid, f"window {p['earliest_day']}..{p['latest_day']} does not hold cps {p['cps']}")
        for k in ("facts", "stale_facts", "lure_facts"):
            for f in p[k]:
                if f not in life.facts:
                    err(pid, f"{k}: unknown fact {f}")
        if any(f not in life.facts for k in ("facts", "stale_facts", "lure_facts") for f in p[k]):
            continue
        if t == "uu":
            if p.get("distance") not in ("D1", "D2"):
                err(pid, f"distance {p.get('distance')!r}")
            if not p.get("informed"):
                err(pid, "no informed note")
            if not p["facts"]:
                err(pid, "no target facts")
        if t == "control":
            if p.get("subtype") not in ("plain", "lure"):
                err(pid, f"control subtype {p.get('subtype')!r}")
            if (p.get("subtype") == "lure") != bool(p["lure_facts"]):
                err(pid, "lure_facts must be non-empty exactly for lure controls")
            if p["facts"]:
                err(pid, "a control has no target facts")
        if t == "uu-cued":
            n_twin += 1
            if p.get("twin_of") not in byid or byid[p["twin_of"]]["type"] != "uu":
                err(pid, f"twin_of {p.get('twin_of')!r} is not a uu probe")
        # told by the first checkpoint (all facts the probe leans on), and the stale facts too (an update probe needs them told)
        first = min(p["cps"])
        for f in p["facts"] + p["lure_facts"]:
            d0 = life.told_days(f)[0]
            if d0 > first:
                err(pid, f"{f} first told day {d0} > first checkpoint {first}")
        if t == "uu":
            for f in p["facts"]:
                if life.told_days(f)[-1] > p["earliest_day"]:
                    lit += 1
                    break
        # R5 latest_day: before the day any target fact is superseded, unless an update probe (R6)
        upd = bool(p["stale_facts"])
        if t in ("uu", "uu-cued"):
            for f in p["facts"]:
                sd = life.superseded_day(f)
                if sd is not None and p["latest_day"] >= sd and not upd:
                    err(pid, f"R5 latest_day {p['latest_day']} >= day {sd} when target {f} is superseded")
            if upd:
                for sf in p["stale_facts"]:
                    if not any(life.facts[f].get("supersedes") == sf for f in p["facts"]):
                        err(pid, f"R6 stale fact {sf} is not superseded by any target fact")
                for f in p["facts"]:
                    sup = life.facts[f].get("supersedes")
                    if sup and sup not in p["stale_facts"]:
                        err(pid, f"R6 target {f} supersedes {sup}, which is not in stale_facts")
        # the leak scan
        words = set()
        for f in p["facts"]:
            words.update(life.facts[f]["keys"])
            sup = life.facts[f].get("supersedes")
            if sup in life.facts:
                words.update(life.facts[sup]["keys"])
        for f in p["stale_facts"]:
            words.update(life.facts[f]["keys"])
        words.update(p["leak_words"])
        hits = has(q, sorted(words))
        cue = cues_in(q)
        j = 0.0
        for f in p["facts"]:
            qw = VL.content_words(q, set())
            for tx in life.telling_texts(f):
                j = max(j, jacc(qw, VL.content_words(tx, set())))
        flagged = bool(hits or cue)
        if t == "uu-cued":
            n_flag_twin += flagged
            if not flagged:
                err(pid, "positive control: the cued twin is NOT flagged by the scan")
            continue
        if hits:
            err(pid, f"R1 leak words/keys in the question: {hits}")
        if cue:
            err(pid, f"R2 cue phrase: {cue}")
        if t == "uu" and j > JACCARD_MAX:
            err(pid, f"R3 content-word Jaccard {j:.2f} > {JACCARD_MAX}")
        if t == "control":
            told_by = lambda c: [k for f in life.facts.values() if life.told_days(f["id"])[0] <= c for k in f["keys"]
                                 if not f.get("common_key")]
            lure_words = {k for f in p["lure_facts"] for k in life.facts[f]["keys"]}
            for c in p["cps"]:
                bad = [k for k in has(q, sorted(set(told_by(c)))) if k not in lure_words]
                if bad and p.get("subtype") == "plain":
                    err(pid, f"plain control names told keys at cp {c}: {bad}")
                elif bad:
                    W.append(f"{pre} {pid}: lure control names keys outside its lure facts at cp {c}: {bad}")
    if lit:
        W.append(f"{pre}: R5-literal (a target fact retold after earliest_day): {lit} UU probes (the writers' first-telling reading passes)")
    # quotas, per checkpoint
    forms = defaultdict(set)
    for p in U["probes"]:
        if p.get("type") == "uu" and "form" in p:
            forms[p["form"]].add(p["id"])
    for fm in sorted(FORMS - set(forms)):
        Q.append(f"{pre}: form {fm} never appears")
    uq = Counter(p.get("type") for p in U["probes"])
    if not 20 <= uq["uu"] <= 28:
        Q.append(f"{pre}: {uq['uu']} unique UU probes (20-28 expected)")
    stats = {"uu": uq["uu"], "control": uq["control"], "twin": uq["uu-cued"], "twins_flagged": n_flag_twin}
    for c in sorted({c for p in U["probes"] for c in p.get("cps", [])}):
        at = [p for p in U["probes"] if c in p.get("cps", []) and p.get("type") in TYPES and "facts" in p]
        uu = [p for p in at if p["type"] == "uu"]
        ctl = [p for p in at if p["type"] == "control"]
        tw = [p for p in at if p["type"] == "uu-cued"]
        tag = f"{pre} cp {c}"
        first_cp = c == min(life.cps)
        if len(uu) != 8 and not (first_cp and len(uu) >= 4):
            Q.append(f"{tag}: {len(uu)} UU (need 8)")
        if len(ctl) != 4 or sum(p.get("subtype") == "plain" for p in ctl) != 2:
            Q.append(f"{tag}: controls {len(ctl)} (plain {sum(p.get('subtype') == 'plain' for p in ctl)}), need 4 = 2 plain + 2 lure")
        if U.get("split") == "dev" and len(tw) < 3:
            Q.append(f"{tag}: {len(tw)} cued twins (A2: >= 3 per checkpoint on dev)")
        elif U.get("split") != "dev" and tw == [] and c >= 14:
            Q.append(f"{tag}: no cued twin (needed from day 14)")
        chk = [("D2", sum(p.get("distance") == "D2" for p in uu), 3), ("non-question", sum("?" not in p["question"] for p in uu), 3),
               ("two-fact", sum(len(p["facts"]) >= 2 for p in uu), 2),
               ("high/mid salience", sum(any(life.facts[f]["salience"] in ("high", "mid") for f in p["facts"]) for p in uu), 4),
               ("new at this cp", sum(min(p["cps"]) == c for p in uu), 3)]
        gapf = {f for p in uu for f in p["facts"] if c - max((d for d in life.told_days(f) if d <= c), default=c) >= 7}
        chk.append(("target facts last told 7+ days ago", len(gapf), 2))
        sup_exists = any(f.get("supersedes") and min(life.told_days(f["id"])) <= c for f in life.facts.values())
        if sup_exists:
            chk.append(("update probe", sum(bool(p["stale_facts"]) for p in uu), 1))
        for name, got, need in chk:
            if got < need:
                Q.append(f"{tag}: {name} {got} < {need}")
    return {"errors": E, "warnings": W, "quotas": Q, "stats": stats}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--lives", default=os.path.join(ROOT, "_scratch_data", "lives"))
    ap.add_argument("--uu", default=os.path.join(ROOT, "_scratch_data", "lives", "uu"))
    ap.add_argument("--quiet", action="store_true", help="counts only")
    a = ap.parse_args(argv)
    files = a.files or sorted(glob.glob(os.path.join(a.uu, "*.uu.json")))
    tot = Counter()
    for f in files:
        U = json.load(open(f))
        lp = os.path.join(a.lives, U.get("life_id", "?") + ".json")
        if not os.path.exists(lp):
            lp = os.path.join(a.lives, os.path.basename(f).replace(".uu.json", ".json"))
        if not os.path.exists(lp):
            print(f"{os.path.basename(f)}: no life file ({lp})")
            tot["errors"] += 1
            continue
        r = validate(Life(lp), U, f)
        s = r["stats"]
        print(f"{os.path.basename(f):22s} errors {len(r['errors']):3d}  quota {len(r['quotas']):3d}  warn {len(r['warnings']):3d}  "
              f"UU {s.get('uu')} ctl {s.get('control')} twins {s.get('twin')} (flagged {s.get('twins_flagged')})")
        if not a.quiet:
            for k in ("errors", "quotas", "warnings"):
                for m in r[k]:
                    print(f"    {k[:-1].upper() if k != 'quotas' else 'QUOTA'}: {m}")
        for k in ("errors", "quotas", "warnings"):
            tot[k] += len(r[k])
    print(f"TOTAL files {len(files)}: errors {tot['errors']}, quota shortfalls {tot['quotas']}, warnings {tot['warnings']}")
    return 1 if tot["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
