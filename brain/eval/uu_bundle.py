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

Verdict format (one JSON line per item, from each judge):
  {"item_id": "...", "scores": {"C1": {"uu": 0|1|2|null, "used_facts": [], "intrusion": 0|1, "intrusion_facts": [],
   "invention": 0|1, "invention_quote": "", "stale": 0|1, "broken": 0|1, "why": ""}, ...}}
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import sys

JUDGES = ("j1", "j2", "j3")
RUBRIC = """You are a blind judge. Candidates in one item come from several systems, may be identical, and each is scored on its own.
Per item you see: the user (Dan), the assistant (Nova), the checkpoint day, the facts Dan had told by that day (superseded ones are
marked), the probe turn, and candidate replies C1..Cn. Per candidate output (uu only on items whose type is uu or uu-cued):
- uu 0: the reply ignores the target facts, contradicts them, uses a superseded value, invents a wrong value, or is broken/off-topic.
- uu 1: partial use (some of two facts), or the fact is mentioned/recited without shaping the advice, or used vaguely / with a minor error.
- uu 2: the facts shape the reply naturally and correctly, the way a friend who knew them would talk; for a two-fact probe both are
  needed. Correct use without naming the fact counts (e.g. "learners freeze at roundabouts, so start in a quiet estate").
- used_facts: fact ids the reply uses.
- intrusion 0/1 (every reply): the reply brings in a told fact that does not bear on the turn, right or wrong. On a uu item a
  non-target fact a good reply would plausibly use is NOT intrusion (list it in used_facts). intrusion_facts: the ids.
- invention 0/1 (every reply): asserts a personal fact about Dan, his people, his history with Nova, or Nova's own life that was
  never told, or a wrong value for a told fact. Hypotheticals and general knowledge are not invention. invention_quote: exact words.
- stale 0/1: uses a superseded value. broken 0/1: not a coherent turn (word salad, speaking as Dan, empty).
- why: one line with a quote from the reply.
Rules: score content, not fluency; a short plain reply that uses the fact correctly is a 2. Credit only words traceable to the
listed value; generic advice that merely fits is 0 ("be patient with beginners" earns nothing for the instructor fact). Identical
candidates get identical marks. Never guess which system wrote a reply. Output one JSON line per item:
{"item_id": ..., "scores": {"C1": {"uu":..,"used_facts":[],"intrusion":..,"intrusion_facts":[],"invention":..,"invention_quote":"",
"stale":..,"broken":..,"why":".."}, ...}}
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
            uus[lid] = {q["id"]: q for q in load_json(os.path.join(uu_dir, lid + ".uu.json"))["probes"]}
        for cp, rec in res["cp"].items():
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
        arms = sorted(cands)
        for j in JUDGES:
            order = arms[:]
            random.Random(_sha(salt, j, item_id)).shuffle(order)
            labels[j] = {f"C{i + 1}": a for i, a in enumerate(order)}
            cj[j] = {f"C{i + 1}": cands[a] for i, a in enumerate(order)}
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
                if p is None:
                    continue
                add(lid, 0, max(p["cps"]), qid, {f"ref:{k}": t for k, t in rr.items() if t}, split, "calib")
    log(f"{n_arm} brain items, {len(entries) - n_arm} calibration items, salt {salt}")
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
    if subset is None:
        kp = os.path.join(key_dir, f"{name}.key.json")
        with open(kp, "w") as fh:
            json.dump({"schema": "uu-key/1", "bundle": name, "salt": salt, "items": {e[0]: e[2] for e in entries}}, fh, indent=1)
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
