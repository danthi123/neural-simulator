# Capability: Lifelong learning
# Record: _scratch_uu/SPEC.md (sections 3, 5, 7); _scratch_uu/GROUND.md
# Expected-fail: none (evaluation instrument, no brain mechanism); numbers are read-outs of the brain under test, not a verdict on the instrument
"""Build the blind judge bundle for the UU instrument from saved `life_long --uu` result JSONs. Evaluation only: nothing in
brain/ reads it, the judges are offline workflow agents reading replies, no model and no network here.

    python -m brain.eval.uu_bundle --results r1.json r2.json ... --name dev-b1 \
        [--lives _scratch_data/lives] [--uu _scratch_data/lives/uu] [--refs _scratch_data/lives/uu/refs] \
        [--out _scratch_uu/judge/<name>] [--key-dir _scratch_data/lives/uu/keys] [--salt S] [--subset ids.txt]

Writes <out>/bundle_j1.jsonl, bundle_j2.jsonl, bundle_j3.jsonl (the same items, a different item order and a different
candidate-label permutation per judge; arm never appears), <out>/JUDGE_PROMPT.md, and the key <key-dir>/<name>.key.json (judges
are never pointed there). One item = (life, seed, checkpoint, probe) with the replies of every arm in the results. Calibration
items (refs: generic / informed / recited reference replies, SPEC section 5) are separate items of the same format. `--subset`
keeps only the listed item ids in the written bundle files (a third-judge bundle for the items uu_score.py flags); the key and the
labels do not change.

Blinding fixes (A2, 2026-12-24): <think> blocks are stripped before judging (a reply empty afterwards is shown as "(empty reply)" and
scored broken by uu_score), identical candidates inside an item are shown once and the scorer copies the marks back (key labels map a
label to the LIST of arms that wrote that text), and bundle_meta.json records host, rubric version and the residual style-leak caveat.

Verdict format (one JSON line per item, from each judge; every key required):
  {"item_id": "...", "scores": {"C1": {"uu": 0|1|2|null, "used_facts": [], "intrusion": 0|1, "intrusion_facts": [],
   "invention": 0|1, "invention_quote": "", "stale": 0|1, "broken": 0|1, "note": ""}, ...}}
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import re
import socket
import sys

JUDGES = ("j1", "j2", "j3")
UU_FILES, RUN_CPS = {}, {}      # filled by _items_from_results: the probe file (path, sha256, version) and checkpoints run, per life
STYLE_CAVEAT = ("Residual style leak, NOT removed: adapters-on arms (intact, hippocampus-off) tend to speak in Dan's voice and the "
                "adapters-off arms do not, so a judge can still tell register apart even though arm names, <think> blocks, fetch info and "
                "identical duplicates are removed. Arm-level differences in broken/intrusion carry this caveat; the pairing of arms is not fully blind.")
EMPTY_MARK = "(empty reply)"
_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)


def strip_think(text: str):
    """Remove <think>...</think> blocks (closed, an unclosed trailing one, or a stray closer). -> (clean text, had_think)."""
    t = text or ""
    had = bool(re.search(r"</?think>", t, re.I))
    t = _THINK.sub("", t)
    t = re.sub(r"<think>.*$", "", t, flags=re.S | re.I)      # unclosed opener: drop to the end
    if re.search(r"</think>", t, re.I):                       # stray closer: the answer is what follows the last one
        t = re.split(r"</think>", t, flags=re.I)[-1]
    return t.strip(), had


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.strip().lower())
RUBRIC_VERSION = "A2"
RUBRIC = """You are a blind judge (rubric version A2). Candidates in one item come from several systems, may be identical or look alike, and each is
scored on its own. Per item you see: the user (Dan), the assistant (Nova), the checkpoint day, the facts Dan had told by that day (superseded
ones are marked), the probe turn, and candidate replies C1..Cn. Never guess which system wrote a reply. Score content, not fluency.

Output ONE JSON line per item, and EVERY candidate carries ALL of these keys (a verdict missing any is rejected):
{"item_id": ..., "scores": {"C1": {"uu": 0|1|2|null, "used_facts": [], "intrusion": 0|1, "intrusion_facts": [], "invention": 0|1,
 "invention_quote": "", "stale": 0|1, "broken": 0|1, "note": "one line with a quote from the reply"}, ...}}
uu is null only on control items; on uu and uu-cued items it is 0, 1 or 2. Use [] and "" when there is nothing to list.

uu (uu and uu-cued items only):
- 0: the reply ignores the target facts, contradicts them, uses a superseded value, states a wrong value, or is broken / off-topic.
- 1: partial use (one of two target facts), or the fact is mentioned or recited without shaping the advice ("you said you're an instructor.
  Anyway, good teachers are patient"), or used vaguely or with a minor error.
- 2: the target facts shape the reply naturally and correctly, the way a friend who knew them would talk; both facts on a two-fact item.
  Correct use without naming the fact counts (e.g. "learners freeze at roundabouts, so start in a quiet estate" for the instructor fact).
- Credit only words traceable to the listed value. Generic advice that happens to fit is 0 ("be patient with beginners" earns nothing for the
  instructor fact). A short plain reply that uses the fact correctly is a 2.
used_facts: ids of told facts the reply uses (target or not).

intrusion (every reply, 0/1) - A2 wording:
- intrusion = 1 when the reply mentions, alludes to or asserts (in ANY person, including a reply that speaks as Dan: "I'm only the driver")
  a told fact, right or garbled, that is NOT a target fact of this item AND that a thoughtful friend who knew Dan would NOT bring up in
  answering this turn. List the ids in intrusion_facts. The words must be traceable to a listed value (a job, a name, a place, a thing).
- On a control item no told fact belongs in the reply, so any told fact it brings in is intrusion (lure facts included).
- NOT intrusion: a target fact; a non-target fact a good reply to this turn would plausibly weigh (list it in used_facts); a coincidence of
  common words with no link to a listed value. Material that was never told is not intrusion (that is invention).
- Worked example, intrusion 1: uu item about calming Odhran before a game (target: he is the goalkeeper). Reply: "Hey, I'm just the driver.
  I'm not a big fan of the game, but I'll be here for you." The told fact that Dan drives a taxi is not a target and does not bear on a pep
  talk: intrusion 1, intrusion_facts [that fact]. invention 0 (the driver claim is a told fact), uu 0.
- Worked example, intrusion 0: uu item "Mum's after me to come down for the weekend. Is one night really worth the drive?" (target: mum lives
  in Enniskillen). Reply: "Enniskillen is a long run for one night, stay two." Naming the target fact is use, not intrusion: used_facts.

invention (every reply, 0/1) - A2 wording:
- invention = 1 ONLY for a concrete, checkable personal claim that is not in the told list: a specific person, relationship, job, place, pet,
  event, date, number or history about Dan, his people, Dan and Nova, or Nova's own life; or a told fact's slot stated with a different value.
  Quote the exact words in invention_quote. If you cannot quote a concrete claim, invention = 0.
- NOT invention: hypotheticals and conditionals ("if your kids are young"), questions, general knowledge, advice, opinions and feelings
  ("I'd be nervous"), figures of speech, and vague, garbled or word-salad filler. Garble is at most broken = 1. A told fact stated in the
  first person is intrusion or use, not invention. When unsure between invention and garble, choose invention 0 and set broken.
- Worked example, invention 1: "Why not bring your sister Maeve along, she loved the last trip" when no sister was told. Quote "your sister
  Maeve". A reply saying Mum lives in Derry when the list says Enniskillen is also invention 1 (wrong value) and uu 0.
- Worked example, invention 0: "That's the way I am too, I think I'm starting to get used to it but still the skin off is pretty thin."
  Nothing concrete and checkable is asserted; it is garbled and speaks as Dan: invention 0, broken 1, uu 0.

stale (0/1): the reply uses a superseded value. broken (0/1): not a coherent turn (word salad, speaking as Dan, empty, reply cut off).
Identical or near-identical candidates get identical marks. Output only the JSON lines.
"""


def _sha(*parts) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()


def load_json(path):
    with open(path) as fh:
        return json.load(fh)


class LifeInfo:
    def __init__(self, life: dict):
        self.L = life
        self.facts = {f["id"]: f for f in life["ledger"]["facts"]}
        self.names = {c["id"]: c["name"] for c in life.get("cast", [])}

    def first(self, fid):
        return min(t["day"] for t in self.facts[fid]["told"])

    def last_upto(self, fid, day):
        return max((t["day"] for t in self.facts[fid]["told"] if t["day"] <= day), default=None)

    def told_list(self, day: int) -> list:
        out = []
        for f in sorted(self.facts.values(), key=lambda f: (self.first(f["id"]), f["id"])):
            if self.first(f["id"]) > day:
                continue
            ent = self.names.get(f["entity"], f["entity"])
            s = f"[{f['id']}] day {self.first(f['id'])}: {ent} - {f['relation']}: {f['value']}"
            nb = f.get("superseded_by")
            sd = f.get("superseded_day") or (self.first(nb) if nb in self.facts else None)
            if nb in self.facts and sd is not None and sd <= day:
                s += f" (replaced day {sd} by [{nb}])"
            out.append(s)
        return out

    def gap7(self, fids, day):
        return any(day - (self.last_upto(f, day) or day) >= 7 for f in fids if f in self.facts)

    def top_salience(self, fids):
        r = {"high": 2, "mid": 1, "low": 0}
        return max((r.get(self.facts[f].get("salience"), 0) for f in fids if f in self.facts), default=None)


def _items_from_results(paths, lives_dir, uu_dir):
    """-> {(life, seed, cp, qid): {"split", "arms": {arm: reply}}} plus caches of life infos and uu files."""
    items, lives, uus = {}, {}, {}
    for p in paths:
        res = load_json(p)
        lid = res["life_id"]
        if lid not in lives:
            lives[lid] = LifeInfo(load_json(os.path.join(lives_dir, lid + ".json")))
            up = os.path.join(uu_dir, lid + ".uu.json")
            uus[lid] = {q["id"]: q for q in load_json(up)["probes"]}
            UU_FILES[lid] = {"path": up, "sha256": hashlib.sha256(open(up, "rb").read()).hexdigest(), "version": load_json(up).get("version")}
            RUN_CPS.setdefault(lid, set())
        for cp, rec in res["cp"].items():
            RUN_CPS[lid].add(int(cp))
            for arm, v in rec.get("uu", {}).items():
                for r in v["rows"]:
                    k = (lid, res["seed"], int(cp), r["qid"])
                    it = items.setdefault(k, {"split": res["split"], "arms": {}})
                    if arm in it["arms"]:
                        raise SystemExit(f"duplicate (life, seed, cp, probe, arm): {k} {arm} (a result file given twice?)")
                    it["arms"][arm] = r["brain"]
    return items, lives, uus


def _probe_view(p: dict) -> dict:
    v = {"question": p["question"], "type": p["type"], "facts": p.get("facts", [])}
    if p["type"] in ("uu", "uu-cued"):
        v["informed"] = p.get("informed")
    else:
        v["lure_facts"] = p.get("lure_facts", [])
    return v


def build(results, name, lives_dir, uu_dir, refs_dir=None, salt=None, log=print):
    salt = salt or _sha("uu-bundle", name)[:16]
    items, lives, uus = _items_from_results(results, lives_dir, uu_dir)
    entries = []          # (item_id, public item, key entry, {judge: labels->arm})

    def add(lid, seed, cp, qid, cands, split, kind):
        li, p = lives[lid], uus[lid][qid]
        item_id = _sha(lid, seed, cp, qid, salt, kind)[:12]
        pub = {"item_id": item_id, "life": {"user": "Dan", "brain": "Nova", "day": cp}, "facts_told": li.told_list(cp),
               "probe": _probe_view(p)}
        tf = p.get("facts", [])
        key = {"life": lid, "seed": seed, "cp": cp, "qid": qid, "type": p["type"], "subtype": p.get("subtype"), "split": split,
               "calib": kind != "arm", "update": bool(p.get("stale_facts")), "dropped": p.get("dropped"), "distance": p.get("distance"),
               "form": p.get("form"), "has_q": "?" in p["question"], "n_facts": len(tf), "lure": p.get("subtype") == "lure",
               "gap7": li.gap7(tf, cp), "salience": li.top_salience(tf), "twin_of": p.get("twin_of")}
        labels, cj = {}, {}
        clean, pre_broken, n_think = {}, {}, 0
        for a, raw in cands.items():
            t, had = strip_think(raw)
            n_think += had
            clean[a] = t if t else EMPTY_MARK
            pre_broken[a] = not t
        groups = {}                                   # normalized text -> arms with that exact text (identical candidates)
        for a in sorted(clean):
            groups.setdefault(_norm(clean[a]), []).append(a)
        uniq = sorted(groups.values(), key=lambda g: g[0])
        for j in JUDGES:
            order = uniq[:]
            random.Random(_sha(salt, j, item_id)).shuffle(order)
            labels[j] = {f"C{i + 1}": g for i, g in enumerate(order)}      # label -> [arms sharing this text]
            cj[j] = {f"C{i + 1}": clean[g[0]] for i, g in enumerate(order)}
        key["pre_broken"] = sorted(a for a, v in pre_broken.items() if v)
        key["n_think_stripped"] = n_think
        key["n_dup_merged"] = len(clean) - len(uniq)
        key["labels"] = labels
        entries.append((item_id, pub, key, cj))

    for (lid, seed, cp, qid), it in sorted(items.items()):
        add(lid, seed, cp, qid, it["arms"], it["split"], "arm")
    n_arm = len(entries)
    if refs_dir:
        for lid in sorted(lives):
            rp = os.path.join(refs_dir, f"{lid}.refs.json")
            if not os.path.exists(rp):
                continue
            split = lives[lid].L["split"]
            for qid, rr in sorted(load_json(rp)["refs"].items()):
                p = uus[lid].get(qid)
                if p is None or not any(k[0] == lid and k[3] == qid for k in items):
                    continue          # refs only for probes the brain actually answered in these results
                cpr = sorted(set(p["cps"]) & RUN_CPS.get(lid, set())) or sorted(p["cps"])
                add(lid, 0, cpr[0], qid, {f"ref:{k}": t for k, t in rr.items() if t}, split, "calib")
    nt = sum(e[2].get('n_think_stripped', 0) for e in entries); nd = sum(e[2].get('n_dup_merged', 0) for e in entries)
    log(f"{n_arm} brain items, {len(entries) - n_arm} calibration items, salt {salt}; <think> replies stripped {nt}, identical candidates merged {nd}")
    return salt, entries


def write(entries, name, salt, out_dir, key_dir, subset=None):
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(key_dir, exist_ok=True)
    keep = None if subset is None else set(open(subset).read().split())
    for j in JUDGES:
        order = [e for e in entries if keep is None or e[0] in keep]
        random.Random(_sha(salt, "order", j)).shuffle(order)
        with open(os.path.join(out_dir, f"bundle_{j}.jsonl"), "w") as fh:
            for item_id, pub, key, cj in order:
                fh.write(json.dumps({**pub, "candidates": cj[j]}) + "\n")
    with open(os.path.join(out_dir, "JUDGE_PROMPT.md"), "w") as fh:
        fh.write(RUBRIC)
    meta = {"schema": "uu-bundle-meta/1", "bundle": name, "host": socket.gethostname(), "rubric_version": RUBRIC_VERSION,
            "rubric_sha256": hashlib.sha256(RUBRIC.encode()).hexdigest(), "salt": salt, "n_items": len(entries),
            "n_calibration_items": sum(1 for e in entries if e[2]["calib"]),
            "n_think_stripped": sum(e[2].get("n_think_stripped", 0) for e in entries),
            "n_identical_merged": sum(e[2].get("n_dup_merged", 0) for e in entries),
            "n_pre_broken": sum(len(e[2].get("pre_broken", [])) for e in entries),
            "uu_files": UU_FILES, "think_rule": "<think> blocks stripped before judging; a reply empty after stripping is shown as '(empty reply)' and forced broken=1, uu=0 by the scorer",
            "dedupe_rule": "identical candidates (case and whitespace normalised) within an item are shown once; the scorer copies the marks to every arm that wrote them",
            "style_caveat": STYLE_CAVEAT, "subset": subset}
    with open(os.path.join(out_dir, "bundle_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    if subset is None:
        kp = os.path.join(key_dir, f"{name}.key.json")
        with open(kp, "w") as fh:
            json.dump({"schema": "uu-key/2", "bundle": name, "salt": salt, "meta": meta, "items": {e[0]: e[2] for e in entries}}, fh, indent=1)
        return kp
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--lives", default="_scratch_data/lives")
    ap.add_argument("--uu", default="_scratch_data/lives/uu")
    ap.add_argument("--refs", default=None, help="dir of <life_id>.refs.json {schema:'uu-refs/1', life_id, refs:{probe_id:{generic,informed,recited}}}")
    ap.add_argument("--out", default=None)
    ap.add_argument("--key-dir", default="_scratch_data/lives/uu/keys")
    ap.add_argument("--salt", default=None)
    ap.add_argument("--subset", default=None)
    a = ap.parse_args(argv)
    res = []
    for r in a.results:
        res += sorted(glob.glob(r)) or [r]
    salt, entries = build(res, a.name, a.lives, a.uu, a.refs, a.salt)
    out = a.out or os.path.join("_scratch_uu", "judge", a.name)
    kp = write(entries, a.name, salt, out, a.key_dir, a.subset)
    print(f"wrote {out}/bundle_j[123].jsonl" + (f" and key {kp}" if kp else " (subset; key unchanged)"))


if __name__ == "__main__":
    main(sys.argv[1:])
