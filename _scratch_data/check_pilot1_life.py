#!/usr/bin/env python3
"""Read-only checks for a life/1 file (LIFE_SPEC section 8 step 3, subset; pilot life 1).
Usage: python3 check_pilot1_life.py lives/pilot1.json [life_schema.json]
Hand-written schema check (no jsonschema), told turns exist and carry a key, storage gate, probe keys in ledger,
earliest valid day, no answer in own question or the 3 prior turns, no in-life probe in a telling session,
reworded overlap, live key uniqueness, quotas (modes, sessions, turns, probe types, gaps, difficulty),
rationed frames, assistant-tone phrases, 4-gram reuse. Mode shares are over plain/passing/story tellings
(retell/update/correction/relearn are separate categories). Exit 1 on defects."""
import json, re, sys, collections, os
REQ = ("tell me","can you","could you","please","let's","what","how","why","who","where","when","do you")
def is_telling(t):
    t = t.strip().lower(); return not t.endswith("?") and not t.startswith(REQ)
STOP = set("a an the and or but of to in on at for with from by is are was were be been am i me my we our you your he she it its his her they them their this that these those do does did have has had not no so if as up out just about than then there here what which who whom when where why how all any some more most can will would could should may might too very also into over after before again still yet one get got go going went".split())
def words(t): return re.findall(r"[a-z0-9']+", t.lower())
def has_key(text, key): return re.search(r"\b" + re.escape(key.lower()), text.lower()) is not None  # = strict_scorer.has_key (word start; phrases and hyphens ok)
def content(t, drop=()): return {w.strip("'") for w in words(t) if len(w) > 2 and w not in STOP and w not in drop}
def validate_schema(inst, sch, root, path="$"):
    E = []
    while "$ref" in sch:
        node = root
        for part in sch["$ref"][2:].split("/"): node = node[part]
        sch = node
    if "oneOf" in sch:
        if sum(1 for s in sch["oneOf"] if not validate_schema(inst, s, root, path)) != 1: E.append(f"{path}: oneOf failed")
        return E
    if "const" in sch and inst != sch["const"]: return [f"{path}: const {sch['const']!r}"]
    if "enum" in sch and inst not in sch["enum"]: return [f"{path}: not in enum {inst!r}"]
    ty = sch.get("type")
    if ty:
        tys = ty if isinstance(ty, list) else [ty]
        pyt = {"object":dict,"array":list,"string":str,"integer":int,"boolean":bool,"null":type(None),"number":(int,float)}
        if not any(isinstance(inst, pyt[t]) and not (t == "integer" and isinstance(inst, bool)) for t in tys): return [f"{path}: type {tys} got {type(inst).__name__}"]
    if isinstance(inst, dict):
        for r in sch.get("required", []):
            if r not in inst: E.append(f"{path}: missing {r}")
        props = sch.get("properties", {})
        if sch.get("additionalProperties") is False:
            for k in inst:
                if k not in props: E.append(f"{path}: extra key {k}")
        for k, v in inst.items():
            if k in props: E += validate_schema(v, props[k], root, f"{path}.{k}")
    if isinstance(inst, list):
        if len(inst) < sch.get("minItems", 0): E.append(f"{path}: {len(inst)} items < {sch['minItems']}")
        if len(inst) > sch.get("maxItems", 10**9): E.append(f"{path}: {len(inst)} items > {sch['maxItems']}")
        if "items" in sch:
            for n, v in enumerate(inst): E += validate_schema(v, sch["items"], root, f"{path}[{n}]")
    if isinstance(inst, str):
        if "pattern" in sch and not re.search(sch["pattern"], inst): E.append(f"{path}: pattern {sch['pattern']} vs {inst!r}")
        if len(inst) < sch.get("minLength", 0): E.append(f"{path}: too short")
        if len(inst) > sch.get("maxLength", 10**9): E.append(f"{path}: too long")
    if isinstance(inst, (int, float)) and not isinstance(inst, bool):
        if "minimum" in sch and inst < sch["minimum"]: E.append(f"{path}: {inst} < min")
        if "maximum" in sch and inst > sch["maximum"]: E.append(f"{path}: {inst} > max")
    return E
def annotate(life):
    """gap_days and use_bucket per probe (tellings on days strictly before earliest_day)."""
    facts = {f["id"]: f for f in life["ledger"]["facts"]}
    asked = collections.defaultdict(list)
    for p in life["ledger"]["probes"]:
        if "in_life" in p["placement"] and not p.get("same_session"):
            for fid in ([p["fact"]] if p.get("fact") else []) + p.get("facts", []): asked[fid].append(p["earliest_day"])
    for p in life["ledger"]["probes"]:
        fids = ([p["fact"]] if p.get("fact") else []) + p.get("facts", [])
        if not fids: continue
        days = sorted(t["day"] for fid in fids for t in facts[fid]["told"] if t["day"] < p["earliest_day"])
        if days: p["gap_days"] = p["earliest_day"] - days[-1]
        n_ask = sum(1 for fid in fids for d in asked[fid] if d < p["earliest_day"])
        p["use_bucket"] = "high" if (len(days) >= 3 or n_ask >= 2) else ("low" if len(days) <= 1 and n_ask == 0 else "mid")
def main(path, schpath):
    life = json.load(open(path)); sch = json.load(open(schpath)); D = validate_schema(life, sch, sch)
    facts = {f["id"]: f for f in life["ledger"]["facts"]}; probes = life["ledger"]["probes"]
    turns = {}; sess_of = {}
    for s in life["sessions"]:
        for i, t in enumerate(s["turns"]):
            turns[t["id"]] = t["text"]; sess_of[t["id"]] = (s["day"], i)
            if t["id"] != f"d{s['day']}.t{i}": D.append(f"turn id {t['id']} != position")
    days = [s["day"] for s in life["sessions"]]
    if days != sorted(set(days)): D.append("session days not strictly increasing")
    for c in life["calendar"]["checkpoints"]:
        if c not in days: D.append(f"checkpoint {c} not a session day")
    allkeys = {k for f in facts.values() for k in f["keys"]}
    modes = collections.Counter(); ntold = 0; stress = 0
    for f in facts.values():
        for t in f["told"]:
            ntold += 1; modes[t["mode"]] += 1; tx = turns.get(t["turn"])
            if tx is None: D.append(f"{f['id']}: told turn {t['turn']} missing"); continue
            if sess_of[t["turn"]][0] != t["day"]: D.append(f"{f['id']}: told day mismatch {t['turn']}")
            if not any(has_key(tx, k) for k in f["keys"]): D.append(f"{f['id']}: no key in told turn {t['turn']}")
            if t.get("stress"):
                stress += 1
                if is_telling(tx): D.append(f"{f['id']}: stress=gate turn passes gate {t['turn']}")
            elif not is_telling(tx): D.append(f"{f['id']}: told turn fails storage gate {t['turn']}")
    owners = collections.defaultdict(list)
    for f in facts.values():
        for k in f["keys"]: owners[k].append(f["id"])
    for k, ids in owners.items():
        live = [i for i in ids if not facts[i].get("superseded_by")]
        if len(live) > 1: D.append(f"key {k!r} shared by live facts {live}")
    for f in facts.values():
        if f.get("supersedes") and facts[f["supersedes"]].get("superseded_by") != f["id"]: D.append(f"supersede link {f['id']}")
    annotate(life)
    gaps = []; diffs = collections.Counter(); types = collections.Counter(); inl = 0
    tsess = {fid: {t["day"] for t in f["told"]} for fid, f in facts.items()}
    for p in probes:
        types[p["type"]] += 1; diffs[p["difficulty"]] += 1
        fids = ([p["fact"]] if p.get("fact") else []) + p.get("facts", [])
        for fid in fids:
            if fid not in facts: D.append(f"{p['id']}: unknown fact {fid}")
        ek = p.get("expect_keys"); ek = ek if isinstance(ek, list) else []
        for k in ek + p.get("stale_keys", []) + p.get("forbid_keys", []) + p.get("relevant_keys", []):
            if k not in allkeys: D.append(f"{p['id']}: key {k!r} not in ledger")
        q = p["question"]
        for k in ek + p.get("expect_any", []):
            if has_key(q, k): D.append(f"{p['id']}: answer key {k!r} in own question")
        pl = p["placement"]
        if "in_life" in pl:
            inl += 1; d, tid = pl["in_life"]["day"], pl["in_life"]["turn"]
            if turns.get(tid, "").strip() != q.strip(): D.append(f"{p['id']}: in-life turn text != question")
            if d != p["earliest_day"]: D.append(f"{p['id']}: earliest_day != in-life day")
            if not p.get("same_session"):
                for fid in fids:
                    if d in tsess[fid]: D.append(f"{p['id']}: asked in a session that tells {fid}")
            sd, idx = sess_of[tid]
            prev = [turns[f"d{sd}.t{j}"] for j in range(max(0, idx - 3), idx)]
            for k in ek + p.get("expect_any", []):
                if any(has_key(x, k) for x in prev): D.append(f"{p['id']}: key {k!r} in the 3 turns before")
        for fid in fids:
            if p["earliest_day"] <= min(t["day"] for t in facts[fid]["told"]): D.append(f"{p['id']}: earliest_day not after first telling of {fid}")
        if p["type"] == "update" and p.get("subtype") != "history" and p.get("fact"):
            sup = facts[p["fact"]].get("supersedes")
            if sup and p["earliest_day"] < facts[sup].get("superseded_day", 0) and p["type"] == "update" and p["subtype"] not in ("plan", "correction"):
                D.append(f"{p['id']}: asked before the supersession took effect")
        if p["type"] == "reworded":
            ent = {w for fid in fids for w in words(next(c["name"] for c in life["cast"] if c["id"] == facts[fid]["entity"]))}
            qs = content(q, ent)
            for fid in fids:
                for t in facts[fid]["told"]:
                    j = len(qs & content(turns[t["turn"]], ent)) / max(1, len(qs | content(turns[t["turn"]], ent)))
                    if j > 0.2: D.append(f"{p['id']}: reworded overlap {j:.2f} with {t['turn']}")
        if p["type"] in ("direct", "reworded", "update", "dup") and "gap_days" in p: gaps.append(p["gap_days"])
    n = len(probes)
    for c, lo, hi in [("direct",15,20),("reworded",20,25),("update",12,17),("dup",12,15),("never",12,15),("open",10,15)]:
        sh = 100 * types[c] / n
        if not lo <= sh <= hi: D.append(f"probe share {c} {sh:.1f}% outside {lo}-{hi}")
    if not 30 <= 100 * inl / n <= 40: D.append(f"in-life share {100*inl/n:.1f}% outside 30-40")
    g = len(gaps)
    s13 = sum(1 for x in gaps if 1 <= x <= 3) / g; s7 = sum(1 for x in gaps if 7 <= x <= 20) / g; s21 = sum(1 for x in gaps if x >= 21) / g
    if s13 < .20: D.append(f"gap 1-3d share {s13:.2f} < .20")
    if s7 < .30: D.append(f"gap 7-20d share {s7:.2f} < .30")
    if s21 < .15: D.append(f"gap 21+d share {s21:.2f} < .15")
    for lv in range(1, 6):
        if diffs[lv] < .10 * n: D.append(f"difficulty {lv}: {diffs[lv]} < 10%")
    base = modes["plain"] + modes["passing"] + modes["story"]
    if modes["plain"] / base > .20: D.append(f"plain share {modes['plain']/base:.2f} > .20")
    if modes["passing"] / base < .25: D.append(f"passing share {modes['passing']/base:.2f} < .25")
    if modes["story"] / base < .20: D.append(f"story share {modes['story']/base:.2f} < .20")
    if stress / ntold > .05: D.append(f"stress share {stress/ntold:.2f} > .05")
    if sum(1 for f in facts.values() if 2 <= len(f["told"]) <= 4 and len({t["day"] for t in f["told"]}) >= 2) < 15: D.append("fewer than 15 retold facts")
    nupd = modes["update"]
    if not 6 <= nupd <= 10: D.append(f"update tellings {nupd} outside 6-10")
    if not 1 <= modes["correction"] <= 2: D.append(f"correction tellings {modes['correction']}")
    ns = len(life["sessions"]); nt = sum(len(s["turns"]) for s in life["sessions"])
    if not 180 <= nt <= 300: D.append(f"turns {nt} outside 180-300")
    if sum(1 for s in life["sessions"] if len(s["turns"]) <= 3) < 2: D.append("fewer than 2 sessions of 2-3 turns")
    n_days = life["calendar"]["n_days"]; skipped = n_days - ns
    if not 6 <= skipped <= 12: D.append(f"skipped days {skipped} outside 6-12")
    runs = []; cur = 0
    for d in range(1, n_days + 1):
        if d in days:
            if cur: runs.append(cur)
            cur = 0
        else: cur += 1
    if cur: runs.append(cur)
    if not any(4 <= r <= 7 for r in runs): D.append(f"no 4-7 day gap, runs {runs}")
    if sum(1 for r in runs if r == 1) < 2: D.append("fewer than 2 single skipped days")
    alltext = [(t["id"], t["text"]) for s in life["sessions"] for t in s["turns"]]
    frames = [i for i, x in alltext if re.search(r"\bmy \w+ (is called|'s name is)\b|\bi work as a\b|\bi drive a\b", x.lower())]
    if len(frames) > 3: D.append(f"rationed frames used {len(frames)}x")
    for i, x in alltext:
        if re.search(r"\bcertainly\b|great question|i hope this helps|\bhere's\b|\bhere is a\b|\bas an ai\b", x.lower()): D.append(f"assistant tone in {i}")
    four = collections.defaultdict(set)
    for i, x in alltext:
        w = words(x)
        for k in range(len(w) - 3): four[tuple(w[k:k+4])].add(i)
    for g4, ids in four.items():
        if len(ids) > 3: D.append(f"4-gram {' '.join(g4)!r} in {len(ids)} turns")
    for sp in life["ledger"].get("savings_pairs", []):
        A, B = facts[sp["relearned_fact"]], facts[sp["control_fact"]]
        if len(A["told"]) != 2 or A["told"][1]["mode"] != "relearn" or A["told"][0]["day"] > 7: D.append(f"{sp['id']}: A not told once in week 1 then relearned")
        if len(B["told"]) != 1 or B["told"][0]["day"] != sp["relearn_day"] or A["told"][1]["day"] != sp["relearn_day"]: D.append(f"{sp['id']}: B/A relearn day mismatch")
        for pid in sp["probes"]:
            if pid not in {p["id"] for p in probes}: D.append(f"{sp['id']}: probe {pid} missing")
    sal = collections.Counter(f["salience"] for f in facts.values())
    short = sum(1 for s in life["sessions"] if len(s["turns"]) <= 5); long_ = sum(1 for s in life["sessions"] if len(s["turns"]) >= 12)
    print(f"sessions={ns} turns={nt} facts={len(facts)} probes={n} in_life={inl} told_records={ntold} modes={dict(modes)} stress={stress}")
    print("probes by type:", dict(types), "difficulty:", dict(sorted(diffs.items())))
    print(f"gap shares 1-3d {s13:.2f} 7-20d {s7:.2f} 21+d {s21:.2f} (n={g}); skipped={skipped} runs={runs}; short(<=5)={short} long(>=12)={long_}; salience={dict(sal)}")
    if D:
        print(f"{len(D)} DEFECTS"); [print(" -", d) for d in D]; return 1
    print("OK: 0 defects"); return 0
if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    sys.exit(main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "life_schema.json")))
