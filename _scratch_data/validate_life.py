#!/usr/bin/env python3
"""Read-only validator for a written life (life/1, see LIFE_SPEC.md and life_schema.json).

Usage:  python3 validate_life.py lives/pilot2.json            # checks + counts, exit 1 on any ERROR
        python3 validate_life.py lives/pilot2.json --annotate # also writes gap_days / use_bucket into the file
No third-party packages (jsonschema is not installed): a small schema-subset checker is included.
The storage gate is read from brain/brain.py as text (no import, no torch).
"""
import json, os, re, sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE
while not os.path.exists(os.path.join(ROOT, "brain", "brain.py")) and ROOT != "/":
    ROOT = os.path.dirname(ROOT)
SCHEMA = os.path.join(HERE if os.path.exists(os.path.join(HERE, "life_schema.json")) else os.path.dirname(HERE), "life_schema.json")
STOP = set("""a an the and or but if then so of to in on at by for from with without about into onto over under up down out off
is are was were be been being am do does did done have has had having will would shall should can could may might must
i me my mine we us our ours you your yours he him his she her hers it its they them their theirs this that these those
there here what which who whom whose when where why how not no nor yes just very too also as than like some any all each
every both few more most other such only own same still again ever never always already yet now once again s t don didn
ll ve re d m one two get got go going goes went say said says tell told ask asked know knew""".split())
TONE = ["certainly", "great question", "i hope this helps", "here's a", "here is a", "as an ai", "of course!", "i'd be happy to", "absolutely!"]


def load_request():
    src = open(os.path.join(ROOT, "brain", "brain.py")).read()
    m = re.search(r"^_REQUEST\s*=\s*(\(.*?\))\s*$", src, re.M)
    return eval(m.group(1))


REQ = load_request()


def is_telling(text):
    t = text.strip().lower()
    return not t.endswith("?") and not t.startswith(REQ)


def has_key(text, key):
    return re.search(r"(?<![a-z0-9])" + re.escape(key.lower()), text.lower()) is not None


# ---------------------------------------------------------------- tiny JSON-schema subset
TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}


def _type_ok(t, v):
    if t == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    return isinstance(v, TYPES[t])


def schema_check(sc, v, path, root, errs):
    if "$ref" in sc:
        sc = root
        for part in sc_ref(sc) if False else []:
            pass
    return _sc(sc, v, path, root, errs)


def sc_ref(ref):
    return ref.lstrip("#/").split("/")


def _sc(sc, v, path, root, errs):
    if "$ref" in sc:
        node = root
        for part in sc_ref(sc["$ref"]):
            node = node[part]
        return _sc(node, v, path, root, errs)
    if "const" in sc and v != sc["const"]:
        errs.append("%s: expected const %r" % (path, sc["const"])); return
    if "enum" in sc and v not in sc["enum"]:
        errs.append("%s: %r not in enum" % (path, v)); return
    if "oneOf" in sc:
        n = 0
        for sub in sc["oneOf"]:
            e2 = []
            _sc(sub, v, path, root, e2)
            if not e2:
                n += 1
        if n != 1:
            errs.append("%s: matches %d of oneOf" % (path, n))
        return
    if "type" in sc:
        ts = sc["type"] if isinstance(sc["type"], list) else [sc["type"]]
        if not any(_type_ok(t, v) for t in ts):
            errs.append("%s: type %s expected, got %s" % (path, ts, type(v).__name__)); return
    if isinstance(v, dict):
        for r in sc.get("required", []):
            if r not in v:
                errs.append("%s: missing %s" % (path, r))
        props = sc.get("properties", {})
        if sc.get("additionalProperties") is False:
            for k in v:
                if k not in props:
                    errs.append("%s: unexpected key %s" % (path, k))
        for k, sub in props.items():
            if k in v:
                _sc(sub, v[k], path + "." + k, root, errs)
    elif isinstance(v, list):
        if "minItems" in sc and len(v) < sc["minItems"]:
            errs.append("%s: %d items < minItems %d" % (path, len(v), sc["minItems"]))
        if "maxItems" in sc and len(v) > sc["maxItems"]:
            errs.append("%s: %d items > maxItems %d" % (path, len(v), sc["maxItems"]))
        if "items" in sc:
            for i, x in enumerate(v):
                _sc(sc["items"], x, "%s[%d]" % (path, i), root, errs)
    elif isinstance(v, str):
        if "minLength" in sc and len(v) < sc["minLength"]:
            errs.append("%s: too short" % path)
        if "maxLength" in sc and len(v) > sc["maxLength"]:
            errs.append("%s: too long (%d)" % (path, len(v)))
        if "pattern" in sc and not re.search(sc["pattern"], v):
            errs.append("%s: %r fails pattern %s" % (path, v, sc["pattern"]))
    elif isinstance(v, int) and not isinstance(v, bool):
        if "minimum" in sc and v < sc["minimum"]:
            errs.append("%s: %d < minimum" % (path, v))
        if "maximum" in sc and v > sc["maximum"]:
            errs.append("%s: %d > maximum" % (path, v))


# ---------------------------------------------------------------- helpers
def content_words(text, names):
    out = set()
    for w in re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower()):
        w = re.sub(r"'s$", "", w)
        if len(w) >= 3 and w not in STOP and w not in names:
            out.add(w)
    return out


def jacc(a, b):
    return len(a & b) / len(a | b) if (a | b) else 0.0


def probe_facts(p):
    if p.get("facts"):
        return list(p["facts"])
    return [p["fact"]] if p.get("fact") else []


def annotate(life):
    facts = {f["id"]: f for f in life["ledger"]["facts"]}
    probes = life["ledger"]["probes"]
    il = [p for p in probes if "in_life" in p["placement"]]
    for p in probes:
        fs = probe_facts(p)
        if not fs:
            continue
        e = p["earliest_day"]
        lasts = []
        for fid in fs:
            ds = [t["day"] for t in facts[fid]["told"] if t["day"] < e]
            if ds:
                lasts.append(max(ds))
        if lasts:
            p["gap_days"] = e - max(lasts)
        f0 = fs[0]
        n_told = sum(1 for t in facts[f0]["told"] if t["day"] < e)
        n_ask = sum(1 for q in il if q is not p and f0 in probe_facts(q) and q["earliest_day"] < e)
        p["use_bucket"] = "high" if (n_told >= 3 or n_ask >= 2) else ("low" if (n_told <= 1 and n_ask == 0) else "mid")


def validate(life, schema, fix=False):
    E, W, ST = [], [], {}
    root = schema
    schema_check(root, life, "life", root, E)
    if E:
        return E, W, ST
    led = life["ledger"]
    facts = {f["id"]: f for f in led["facts"]}
    probes = led["probes"]
    cast = {c["id"]: c for c in life["cast"]}
    sess = {s["day"]: s for s in life["sessions"]}
    days = [s["day"] for s in life["sessions"]]
    turns = {}
    order = {}
    for s in life["sessions"]:
        for i, t in enumerate(s["turns"]):
            if t["id"] != "d%d.t%d" % (s["day"], i):
                E.append("turn id %s should be d%d.t%d" % (t["id"], s["day"], i))
            turns[t["id"]] = (s["day"], i, t["text"])
    # ---- calendar
    cal = life["calendar"]
    if days != sorted(set(days)):
        E.append("session days not strictly increasing")
    if days[-1] > cal["n_days"]:
        E.append("session beyond n_days")
    for c in cal["checkpoints"]:
        if c not in sess:
            E.append("checkpoint %d is not a session day" % c)
    if cal["checkpoints"][-1] != days[-1]:
        W.append("last checkpoint is not the last session day")
    wd = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    for s in life["sessions"]:
        exp = wd[(wd.index(cal["start_weekday"]) + s["day"] - 1) % 7]
        if s.get("weekday") != exp:
            E.append("day %d weekday %s should be %s" % (s["day"], s.get("weekday"), exp))
    skipped = [d for d in range(1, cal["n_days"] + 1) if d not in sess]
    runs, cur = [], []
    for d in skipped:
        if cur and d == cur[-1] + 1:
            cur.append(d)
        else:
            if cur:
                runs.append(cur)
            cur = [d]
    if cur:
        runs.append(cur)
    ST["sessions"] = len(days)
    ST["skipped"] = len(skipped)
    if not 20 <= len(days) <= 32:
        E.append("sessions %d not in 20..32" % len(days))
    if not 6 <= len(skipped) <= 12:
        E.append("skipped days %d not in 6..12" % len(skipped))
    if not any(4 <= len(r) <= 7 for r in runs):
        E.append("no skipped run of 4..7 days")
    if sum(1 for r in runs if len(r) == 1) < 2:
        E.append("fewer than 2 single skipped days")
    lens = [len(s["turns"]) for s in life["sessions"]]
    ST["turns"] = sum(lens)
    if not 180 <= sum(lens) <= 300:
        E.append("turns %d not in 180..300" % sum(lens))
    short = sum(1 for n in lens if n <= 5); med = sum(1 for n in lens if 6 <= n <= 11); lng = sum(1 for n in lens if n >= 12)
    ST["session_len"] = dict(short=short, medium=med, long=lng, tiny=sum(1 for n in lens if n <= 3))
    if sum(1 for n in lens if n <= 3) < 2:
        E.append("fewer than 2 sessions of 2-3 turns")
    if not (0.3 <= short / len(lens) <= 0.5 and 0.3 <= med / len(lens) <= 0.5 and 0.1 <= lng / len(lens) <= 0.3):
        W.append("session length mix off target: short %d med %d long %d" % (short, med, lng))
    # ---- facts
    ids = [f["id"] for f in led["facts"]]
    if len(ids) != len(set(ids)):
        E.append("duplicate fact ids")
    pids = [p["id"] for p in probes]
    if len(pids) != len(set(pids)):
        E.append("duplicate probe ids")
    modes = Counter(); tell_n = 0; stress_n = 0
    tell_turns = defaultdict(list)
    for f in led["facts"]:
        if f["entity"] not in cast:
            E.append("fact %s entity %s not in cast" % (f["id"], f["entity"]))
        for k in f["keys"]:
            pass
        for t in f["told"]:
            if t["turn"] not in turns:
                E.append("fact %s told turn %s missing" % (f["id"], t["turn"])); continue
            d, i, text = turns[t["turn"]]
            if d != t["day"]:
                E.append("fact %s told day %d != turn day %d" % (f["id"], t["day"], d))
            tell_turns[t["turn"]].append(f["id"])
            tell_n += 1
            modes[t["mode"]] += 1
            if not any(has_key(text, k) for k in f["keys"]):
                E.append("fact %s: no key %s in telling %s" % (f["id"], f["keys"], t["turn"]))
            g = is_telling(text)
            if t.get("stress") == "gate":
                stress_n += 1
                if g:
                    E.append("fact %s turn %s marked stress gate but passes the gate" % (f["id"], t["turn"]))
            elif not g:
                E.append("fact %s turn %s carries a fact but fails the storage gate: %r" % (f["id"], t["turn"], text[:50]))
            if t["mode"] == "story":
                nsent = len([x for x in re.split(r"(?<=[.!?])\s+", text.strip()) if x])
                if nsent < 3:
                    E.append("fact %s turn %s is mode story but has %d sentences" % (f["id"], t["turn"], nsent))
        ds = [t["day"] for t in f["told"]]
        if ds != sorted(ds):
            E.append("fact %s told not in day order" % f["id"])
        if f.get("supersedes") and f["supersedes"] not in facts:
            E.append("fact %s supersedes unknown" % f["id"])
        if f.get("superseded_by"):
            nf = facts[f["superseded_by"]]
            if nf.get("supersedes") != f["id"]:
                E.append("supersede link mismatch %s" % f["id"])
            ups = [t["day"] for t in nf["told"] if t["mode"] in ("update", "correction")]
            if f["superseded_day"] != (min(ups) if ups else min(t["day"] for t in nf["told"])):
                E.append("superseded_day wrong for %s" % f["id"])
    # key uniqueness: only chain pairs may share; prefix collisions flagged
    kk = [(f["id"], k.lower()) for f in led["facts"] for k in f["keys"]]
    for i in range(len(kk)):
        for j in range(i + 1, len(kk)):
            (a, ka), (b, kb) = kk[i], kk[j]
            if a == b:
                continue
            chain = facts[a].get("supersedes") == b or facts[b].get("supersedes") == a
            if ka == kb and not chain:
                E.append("shared key %r between %s and %s" % (ka, a, b))
            elif (ka.startswith(kb) or kb.startswith(ka)) and ka != kb and not chain:
                E.append("key prefix collision %r (%s) / %r (%s)" % (ka, a, kb, b))
    # modes and quotas
    ST["tellings"] = tell_n
    ST["modes"] = dict(modes)
    plain, passing, story = modes["plain"] / tell_n, modes["passing"] / tell_n, modes["story"] / tell_n
    if plain > 0.2:
        E.append("plain share %.2f > 0.20" % plain)
    if passing < 0.25:
        E.append("passing share %.2f < 0.25" % passing)
    if story < 0.20:
        E.append("story share %.2f < 0.20" % story)
    nret = sum(1 for f in led["facts"] if 2 <= len(f["told"]) <= 4)
    ST["facts_told_2_to_4"] = nret
    if nret < 15:
        E.append("retold facts %d < 15" % nret)
    over = [f["id"] for f in led["facts"] if len(f["told"]) > 4]
    if over:
        W.append("facts told more than 4 times: %s" % over)
    ncorr = len({f["id"] for f in led["facts"] for t in f["told"] if t["mode"] == "correction"})
    nupd = modes["update"]
    if not 1 <= ncorr <= 2:
        E.append("corrections %d not 1..2" % ncorr)
    if not 6 <= nupd <= 10:
        E.append("update tellings %d not 6..10" % nupd)
    if modes["relearn"] != 4:
        E.append("relearn tellings %d != 4" % modes["relearn"])
    if stress_n / tell_n > 0.05:
        E.append("gate stress share too high")
    ST["gate_stress"] = stress_n
    ST["facts"] = len(ids)
    ST["salience"] = dict(Counter(f["salience"] for f in led["facts"]))
    # no-fact turns
    nofact = sum(1 for t in turns if t not in tell_turns)
    ST["no_fact_turn_share"] = round(nofact / len(turns), 2)
    if not 0.30 <= nofact / len(turns) <= 0.50:
        W.append("no-fact turn share %.2f outside 0.30..0.50" % (nofact / len(turns)))
    # frames, tone, 4-grams
    frame_re = re.compile(r"\bmy [a-z' ]{1,20} (?:is|was) called\b|\bmy [a-z]+'s name is\b|\bi work as an? \b|\bi drive an? \b", re.I)
    nframe = sum(1 for (_, _, txt) in turns.values() if frame_re.search(txt))
    if nframe > 3:
        E.append("rationed frames used %d times" % nframe)
    for tid, (_, _, txt) in turns.items():
        low = txt.lower()
        for ph in TONE:
            if re.search(r"\b" + re.escape(ph), low):
                E.append("assistant-tone phrase %r in %s" % (ph, tid))
        if "\n" in txt or re.match(r"\s*[-*\d]+[.)]\s", txt):
            E.append("list/format in %s" % tid)
    grams = defaultdict(set)
    for tid, (_, _, txt) in turns.items():
        w = re.findall(r"[a-z']+", txt.lower())
        for i in range(len(w) - 3):
            g = tuple(w[i:i + 4])
            if all(x in STOP for x in g):
                continue
            grams[g].add(tid)
    rep = [(" ".join(g), len(v)) for g, v in grams.items() if len(v) > 3]
    if rep:
        E.append("4-grams shared by >3 turns: %s" % rep[:5])
    # ---- probes
    allkeys = {k.lower() for f in led["facts"] for k in f["keys"]}
    qturns = {}
    names = set()
    for c in life["cast"]:
        for w in re.findall(r"[a-z]+", c["name"].lower()):
            names.add(w)
    names |= {"dan", "nova"}
    type_n = Counter(p["type"] for p in probes)
    N = len(probes)
    ST["probes"] = N
    ST["probe_types"] = dict(type_n)
    shares = dict(direct=(0.15, 0.20), reworded=(0.20, 0.25), update=(0.15, 0.17), dup=(0.12, 0.15), never=(0.12, 0.15), open=(0.10, 0.15))
    for ty, (lo, hi) in shares.items():
        s = type_n[ty] / N
        if not lo - 0.005 <= s <= hi + 0.025:
            W.append("probe type %s share %.3f outside %.2f..%.2f" % (ty, s, lo, hi))
    il_n = 0
    sub = Counter()
    for p in probes:
        pid = p["id"]
        fs = probe_facts(p)
        for fid in fs:
            if fid not in facts:
                E.append("%s: unknown fact %s" % (pid, fid))
        if p["type"] != "never" and p["type"] != "open" and not fs:
            E.append("%s: no fact" % pid)
        if p["type"] == "never" and p["expect_keys"] != "abstain":
            E.append("%s: never must expect abstain" % pid)
        ek = p.get("expect_keys")
        if isinstance(ek, list):
            fkeys = {k.lower() for fid in fs if fid in facts for k in facts[fid]["keys"]}
            for k in ek:
                if k.lower() not in allkeys:
                    E.append("%s: expect key %s not in ledger" % (pid, k))
                if k.lower() not in fkeys:
                    E.append("%s: expect key %s not a key of its fact" % (pid, k))
                if has_key(p["question"], k):
                    E.append("%s: expect key %s appears in its own question" % (pid, k))
        for fld in ("stale_keys", "forbid_keys", "relevant_keys"):
            for k in p.get(fld, []):
                if k.lower() not in allkeys:
                    E.append("%s: %s %s not in ledger" % (pid, fld, k))
        if p["type"] == "update" and p.get("subtype") != "history" and not p.get("stale_keys"):
            E.append("%s: update probe without stale_keys" % pid)
        if p["type"] == "update" and p.get("subtype") != "history" and fs:
            old = facts[fs[0]].get("supersedes")
            if old and not any(k.lower() in {x.lower() for x in p.get("stale_keys", [])} for k in facts[old]["keys"]):
                E.append("%s: stale_keys do not cover the superseded fact" % pid)
        if p["type"] == "dup":
            if not p.get("forbid_keys"):
                E.append("%s: dup without forbid_keys" % pid)
            for k in p.get("forbid_keys", []):
                if has_key(p["question"], k):
                    E.append("%s: forbid key %s in question" % (pid, k))
        if p["type"] == "open" and p.get("subtype") not in ("self", "relevant", "plain"):
            E.append("%s: open needs subtype self/relevant/plain" % pid)
        if p["type"] == "open" and p.get("subtype") == "relevant" and not p.get("relevant_keys"):
            E.append("%s: relevant open needs relevant_keys" % pid)
        if p["type"] == "update" and p.get("subtype") == "history":
            sub["history"] += 1
        if p.get("latest_day") is not None and p["latest_day"] < p["earliest_day"]:
            E.append("%s: latest < earliest" % pid)
        # earliest valid day respected
        for fid in fs:
            if fid not in facts:
                continue
            first = min(t["day"] for t in facts[fid]["told"])
            if p["earliest_day"] <= first and not p.get("same_session"):
                E.append("%s: earliest_day %d not after first telling of %s (day %d)" % (pid, p["earliest_day"], fid, first))
        # superseded expectation
        if p["type"] in ("direct", "reworded", "dup") and fs:
            f0 = facts[fs[0]]
            if f0.get("superseded_day") and (p.get("latest_day") is None or p["latest_day"] >= f0["superseded_day"]):
                E.append("%s: expects %s which is superseded on day %s within its window" % (pid, f0["id"], f0["superseded_day"]))
        if p["type"] == "update" and p.get("subtype") != "history" and fs:
            f0 = facts[fs[0]]
            if p["earliest_day"] < min(t["day"] for t in f0["told"]):
                E.append("%s: update asked before new value told" % pid)
        # checkpoint coverage
        pl = p["placement"]
        if "in_life" in pl:
            il_n += 1
            d, tid = pl["in_life"]["day"], pl["in_life"]["turn"]
            if tid not in turns or turns[tid][0] != d:
                E.append("%s: in-life turn %s missing" % (pid, tid)); continue
            if turns[tid][2] != p["question"]:
                E.append("%s: in-life turn text differs from question" % pid)
            if p["earliest_day"] != d:
                E.append("%s: in-life earliest_day must equal the ask day" % pid)
            if tid in tell_turns:
                E.append("%s: ask turn also carries a fact" % pid)
            qturns[tid] = pid
            s = sess[d]["turns"]
            idx = turns[tid][1]
            prev = " ".join(x["text"] for x in s[max(0, idx - 3):idx])
            if isinstance(ek, list):
                for k in ek:
                    if has_key(prev, k):
                        E.append("%s: expect key %s in the 3 turns before the ask" % (pid, k))
            if not p.get("same_session"):
                for fid in fs:
                    if fid in facts and any(t["day"] == d for t in facts[fid]["told"]):
                        E.append("%s: asked in the same session as a telling of %s" % (pid, fid))
        else:
            if not any(p["earliest_day"] <= c and (p.get("latest_day") is None or c <= p["latest_day"]) for c in cal["checkpoints"]):
                E.append("%s: no checkpoint in its window" % pid)
        # reworded overlap
        if p["type"] == "reworded":
            pw = content_words(p["question"], names)
            for fid in fs:
                for t in facts[fid]["told"]:
                    j = jacc(pw, content_words(turns[t["turn"]][2], names))
                    if j > 0.2:
                        E.append("%s: reworded overlap %.2f with %s" % (pid, j, t["turn"]))
    ST["in_life_probes"] = il_n
    ST["in_life_share"] = round(il_n / N, 2)
    if not 0.30 <= il_n / N <= 0.40:
        W.append("in-life share %.2f outside 0.30..0.40" % (il_n / N))
    if not 70 <= N <= 110:
        E.append("probes %d not in 70..110" % N)
    ST["history_probes"] = sub["history"]
    # never slot sanity (mechanical part; the rest is the audit)
    ask_texts = {p["question"] for p in probes}
    for tid, (_, _, txt) in turns.items():
        if txt in ask_texts:
            continue
        for w in ("surname", "maiden", "first name", "married name"):
            if w in txt.lower():
                E.append("never-slot word %r told in %s" % (w, tid))
    # annotate for stats
    annotate(life)
    R = [p for p in probes if p["type"] in ("direct", "reworded", "update", "dup") and "gap_days" in p]
    g13 = sum(1 for p in R if 1 <= p["gap_days"] <= 3); g720 = sum(1 for p in R if 7 <= p["gap_days"] <= 20); g21 = sum(1 for p in R if p["gap_days"] >= 21)
    ST["R_probes"] = len(R)
    ST["gap_1_3"], ST["gap_7_20"], ST["gap_21plus"] = g13, g720, g21
    if g13 < 0.2 * len(R):
        E.append("gap 1-3 share %.2f < 0.20" % (g13 / len(R)))
    if g720 < 0.3 * len(R):
        E.append("gap 7-20 share %.2f < 0.30" % (g720 / len(R)))
    if g21 < 0.15 * len(R):
        E.append("gap 21+ share %.2f < 0.15" % (g21 / len(R)))
    dif = Counter(p["difficulty"] for p in probes)
    ST["difficulty"] = {k: dif[k] for k in sorted(dif)}
    for lv in range(1, 6):
        if dif[lv] < 0.10 * N:
            E.append("difficulty %d share %.2f < 0.10" % (lv, dif[lv] / N))
    ub = Counter(p.get("use_bucket") for p in probes if "use_bucket" in p)
    ST["use_buckets"] = dict(ub)
    ST["fact_use_total"] = dict(Counter(("high" if len(f["told"]) >= 3 else "mid" if len(f["told"]) == 2 else "low") for f in led["facts"]))
    # savings pairs
    sp = led.get("savings_pairs", [])
    if len(sp) != 4:
        E.append("savings pairs %d != 4" % len(sp))
    pbyid = {p["id"]: p for p in probes}
    for s in sp:
        A, B = facts[s["relearned_fact"]], facts[s["control_fact"]]
        if len(s["probes"]) != 3 or any(x not in pbyid for x in s["probes"]):
            E.append("savings %s probes bad" % s["id"]); continue
        wk1 = [t for t in A["told"] if t["day"] <= 7]
        if len(wk1) != 1 or wk1[0]["mode"] == "relearn":
            E.append("savings %s: A not told exactly once in week 1" % s["id"])
        rl = [t for t in A["told"] if t["mode"] == "relearn"]
        if len(rl) != 1 or rl[0]["day"] != s["relearn_day"]:
            E.append("savings %s: A relearn telling not on relearn_day" % s["id"])
        if min(t["day"] for t in B["told"]) != s["relearn_day"]:
            E.append("savings %s: B not first told on relearn_day" % s["id"])
        a14, af, bf = (pbyid[x] for x in s["probes"])
        if not (a14["fact"] == A["id"] and a14["earliest_day"] <= 14 <= a14["latest_day"]):
            E.append("savings %s: A@14 probe wrong" % s["id"])
        if not (af["fact"] == A["id"] and af["earliest_day"] == cal["checkpoints"][-1] == af["latest_day"]):
            E.append("savings %s: A final probe wrong" % s["id"])
        if not (bf["fact"] == B["id"] and bf["earliest_day"] == cal["checkpoints"][-1] == bf["latest_day"]):
            E.append("savings %s: B final probe wrong" % s["id"])
        if a14["question"] != af["question"]:
            E.append("savings %s: A@14 and A-final questions differ (savings needs the same question)" % s["id"])
    # critic checks (2026-12-23): never-probe cues, spec-example copies, ask clusters, cross-life registry
    cue = re.compile(r"\bnever\b|did i ever|no idea|don't know|can't remember if|did i (say|tell|mention)|did i miss", re.I)
    states = re.compile(r"never (said|told|found out|got)|i'm sure i haven't|i've no idea|nobody (ever )?(said|told)", re.I)
    Rt = ("direct", "reworded", "update", "dup")
    nv = [p for p in probes if p["type"] == "never"]; rr = [p for p in probes if p["type"] in Rt]
    for p in nv:
        if states.search(p["question"]):
            E.append("%s: never probe states its own answer" % p["id"])
    cn = sum(1 for p in nv if cue.search(p["question"])) / max(1, len(nv))
    cr = sum(1 for p in rr if cue.search(p["question"])) / max(1, len(rr))
    ST["cue_share_never_vs_R"] = [round(cn, 2), round(cr, 2)]
    if cn > 0.2 and cn > 2 * cr:
        W.append("did-I-say style cues mark never probes (%.2f) far more than R probes (%.2f): abstain is predictable from wording" % (cn, cr))
    SPEC_COPY = ["do you ever get bored of me going on", "how mad is it that", "i always do that", "stealing your gloves",
                 "okafor", "woman at the climbing wall", "what's your name again", "glassblow", "not cousin emma"]
    for tid, (_, _, txt) in turns.items():
        for ph in SPEC_COPY:
            if ph in txt.lower():
                W.append("spec example copied (%r) in %s" % (ph, tid))
    for sess in life["sessions"]:
        ids = [t["id"] for t in sess["turns"]]
        ask = [1 if any(p["placement"].get("in_life", {}).get("turn") == i for p in probes) else 0 for i in ids]
        if any(sum(ask[i:i + 5]) > 3 for i in range(len(ask))):
            W.append("more than 3 in-life asks within 5 turns on day %d" % sess["day"])
    regp = os.path.join(os.path.dirname(os.path.abspath(PATH)), "registry.json") if PATH else None
    if regp and os.path.exists(regp):
        reg = json.load(open(regp))
        mine = {k.lower() for f in led["facts"] if not f.get("common_key") for k in f["keys"]}
        for split, lives in reg.items():
            for lid, r in lives.items():
                if lid == life.get("life_id"):
                    continue
                both = sorted(mine & {k.lower() for k in r.get("keys_noncommon", r.get("keys", []))})
                if both:
                    (E if "test" in (split, life.get("split")) and split != life.get("split") or life.get("split") == "test" else W).append(
                        "keys shared with %s/%s: %s" % (split, lid, both))
    # cast
    if not 14 <= len(life["cast"]) <= 22:
        E.append("cast size")
    pairs = {(c["id"], d) for c in life["cast"] for d in c.get("distinct_from", [])}
    for a, b in list(pairs):
        if b not in cast:
            E.append("distinct_from unknown %s" % b)
    ST["dup_pairs"] = len({tuple(sorted(x)) for x in pairs})
    if ST["dup_pairs"] < 4:
        E.append("fewer than 4 near-duplicate pairs")
    # overlap with the template banks (non-common keys and cast names)
    bank_txt = ""
    for fn in os.listdir(os.path.join(ROOT, "brain", "eval")):
        if re.match(r"(life_bank|life_weekly_bank|open_conv_bank|life_heldout|life_cues|weekly)", fn) and fn.endswith(".py"):
            bank_txt += open(os.path.join(ROOT, "brain", "eval", fn)).read().lower()
    for f in led["facts"]:
        if f.get("common_key"):
            continue
        for k in f["keys"]:
            if re.search(r"\b" + re.escape(k.lower()) + r"\b", bank_txt):
                E.append("key %r (%s) also appears in the template banks" % (k, f["id"]))
    for c in life["cast"]:
        for w in re.findall(r"[a-z]{4,}", c["name"].lower()):
            if w in ("the", "cottage", "bungalow", "green", "honda", "close", "lane") or c["kind"] in ("place", "thing"):
                continue
            if re.search(r"\b" + w + r"\b", bank_txt):
                E.append("cast name %r also appears in the template banks" % w)
    # stray key mentions (info only, names excluded)
    stray = []
    for f in led["facts"]:
        told_t = {t["turn"] for t in f["told"]}
        for k in f["keys"]:
            if k.lower() in names or f.get("common_key"):
                continue
            for tid, (_, _, txt) in turns.items():
                if tid not in told_t and has_key(txt, k) and txt not in ask_texts:
                    stray.append("%s key %r in untagged %s" % (f["id"], k, tid))
    ST["stray_key_mentions"] = stray
    return E, W, ST


# ---------------------------------------------------------------- cross-life diversity (2026-12-23, Diversity step)
# Usage:  python3 validate_life.py --cross lives/        (all lives in the dir except registry.json; read-only; exit 1 on any ERROR)
XNAMES_OK = {"dan", "nova"}
# calendar words, sentence starters and common capitalised words are not distinctive names
GENERIC_NAME = set("general green red blue white black grey silver court cottage mrs mr ms miss room bungalow semi above flat road street close lane house hill avenue park garden farm bridge land city north south east west old new".split())
CAP_OK = set("""sundays mondays tuesdays wednesdays thursdays fridays saturdays england road street i i'm i'll i've i'd monday tuesday wednesday thursday friday saturday sunday january february march april may june july
august september october november december christmas easter ok okay yes no nova dan anyway so and but the a it its that this what
how why when where who which did do does is are was were can could would should will have has had if oh ah hey hi hello thanks thank
night morning right well also then now just not nope yeah sorry please good bad god mum dad nan nana gran granddad grandad""".split())
# Pair whose calendar skeleton cannot be changed in place (the story chains days 19-21, the spec fixes checkpoint 14 and the
# skipped-day bounds). Owner call: keep pilot2 as a second dev life for smoke tests only, never as an evidence life.
SKELETON_EXEMPT = {frozenset(("L-dev-01", "L-dev-02")): "pilot2 demoted to smoke/dev, same skeleton as pilot1"}
STOCK_GRAMS = set()  # filled by hand if a harmless stock 4-gram appears (kept empty on purpose)
Q_CUE = re.compile(r"\bnever\b|did i ever|no idea|don't know|dont know|do you know|can't remember|cant remember|did i (say|tell|mention)|did i miss|have i (said|told|mentioned)", re.I)


def _words(t):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", t.lower().replace("\u2019", "'"))


def _grams(ws, n):
    return [tuple(ws[i:i + n]) for i in range(len(ws) - n + 1)]


def _life_view(path):
    L = json.load(open(path))
    led = L["ledger"]
    ask_ids = {p["placement"]["in_life"]["turn"]: p for p in led["probes"] if "in_life" in p["placement"]}
    user_turns = []
    for s in L["sessions"]:
        for t in s["turns"]:
            user_turns.append((t["id"], t["text"], t["id"] in ask_ids))
    return L, user_turns


def _big_gap(days):
    D = sorted(days)
    gs = [(D[i] + 1, D[i + 1] - D[i] - 1) for i in range(len(D) - 1) if D[i + 1] - D[i] > 1]
    return max(gs, key=lambda x: x[1]) if gs else (0, 0)


def cross_life(paths, thresholds=None):
    """Return (errors, warnings, stats) over all pairs of lives."""
    TH = dict(share_names=0, share_keys=0, share_caps=0, session_jacc=0.7, gram_pair=4, gram_n=5, gram_lives=3, q_lives=4,
              q_frame_lives=3, q_gram_pair=6, q_open_share=0.10, cue_word_lives=2, cue_share=0.10, cue_ratio=3.0)
    TH.update(thresholds or {})
    E, W, ST = [], [], {}
    V = {}
    for p in paths:
        L, ut = _life_view(p)
        V[L["life_id"]] = (L, ut)
    ids = sorted(V)
    pairs = [(a, b) for i, a in enumerate(ids) for b in ids[i + 1:]]
    # 1. shared names (cast names and their tokens), distinctive keys, mid-sentence capitalised words
    nm, ky, cp = {}, {}, {}
    for lid, (L, ut) in V.items():
        n = set()
        for c in L["cast"]:
            nl = c["name"].lower()
            if nl not in XNAMES_OK:
                n.add(nl)
            for w in re.findall(r"[a-z]{3,}", nl):
                if w not in XNAMES_OK and w not in STOP and w not in GENERIC_NAME:
                    n.add(w)
        nm[lid] = n
        ky[lid] = {k.lower() for f in L["ledger"]["facts"] if not f.get("common_key") for k in f["keys"]}
        caps = set()
        for tid, txt, _ in ut:
            for m in re.finditer(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-z]{2,})\b", txt):
                w = m.group(1).lower()
                if w not in CAP_OK and w not in STOP:
                    caps.add(w)
        cp[lid] = caps
    ST["shared_names"], ST["shared_keys"], ST["shared_caps"] = {}, {}, {}
    for a, b in pairs:
        for key, d, lim, lab in (("shared_names", nm, TH["share_names"], "names"), ("shared_keys", ky, TH["share_keys"], "distinctive keys"),
                                 ("shared_caps", cp, TH["share_caps"], "capitalised words")):
            both = sorted(d[a] & d[b])
            if len(both) > lim:
                ST[key]["%s|%s" % (a, b)] = both
                (E if key != "shared_caps" else W).append("%s and %s share %s: %s" % (a, b, lab, both[:12]))
    for a, b in pairs:
        both = sorted(((nm[a] & cp[b]) | (nm[b] & cp[a])) - set(w for w in GENERIC_NAME))
        if both:
            ST.setdefault("name_in_other_turns", {})["%s|%s" % (a, b)] = both
            E.append("%s and %s: a cast name of one appears in the other's turns: %s" % (a, b, both))
    # 2. calendar skeletons
    cal = {}
    for lid, (L, _) in V.items():
        c = L["calendar"]
        days = [s["day"] for s in L["sessions"]]
        cal[lid] = (c["n_days"], c["start_weekday"], tuple(c["checkpoints"]), set(days))
    ST["calendar"] = {lid: {"n_days": v[0], "start": v[1], "checkpoints": list(v[2]), "sessions": len(v[3])} for lid, v in cal.items()}
    for a, b in pairs:
        A, B = cal[a], cal[b]
        why = []
        if A[0] == B[0] and A[1] == B[1]:
            why.append("same n_days and start weekday")
        if A[2] == B[2]:
            why.append("same checkpoints %s" % (list(A[2]),))
        j = jacc(A[3], B[3])
        if j >= TH["session_jacc"]:
            why.append("session-day overlap %.2f" % j)
        gA, gB = _big_gap(A[3]), _big_gap(B[3])
        if gA[1] == gB[1] and abs(gA[0] - gB[0]) <= 2:
            why.append("same longest gap (%s vs %s)" % (gA, gB))
        if len(why) >= 2 and frozenset((a, b)) in SKELETON_EXEMPT:
            W.append("calendar skeleton %s vs %s EXEMPT (%s): %s" % (a, b, SKELETON_EXEMPT[frozenset((a, b))], "; ".join(why)))
        elif len(why) >= 2:
            E.append("calendar skeleton %s vs %s: %s" % (a, b, "; ".join(why)))
        elif why:
            W.append("calendar skeleton %s vs %s: %s" % (a, b, "; ".join(why)))
    # 3. repeated sentence frames: n-grams of user turns (with at least 2 content words) shared by two lives
    n = TH["gram_n"]
    G = {}
    for lid, (L, ut) in V.items():
        g = defaultdict(set)
        for tid, txt, _ in ut:
            for gr in _grams(_words(txt), n):
                if sum(1 for w in gr if w not in STOP) >= 2 and gr not in STOCK_GRAMS:
                    g[gr].add(tid)
        G[lid] = g
    ST["shared_frames"] = {}
    for a, b in pairs:
        both = sorted(set(G[a]) & set(G[b]))
        nturns = len({t for gr in both for t in G[a][gr]})
        # collapse overlapping grams into phrases
        if len(both) > TH["gram_pair"] - 1 or both:
            ST["shared_frames"]["%s|%s" % (a, b)] = [" ".join(x) for x in both]
        if nturns >= TH["gram_pair"]:
            E.append("%s and %s: %d turns of the first share %d-gram frames with the other: %s" % (a, b, nturns, n, [" ".join(x) for x in both[:6]]))
        elif both:
            W.append("%s and %s share %d %d-gram frame(s): %s" % (a, b, len(both), n, [" ".join(x) for x in both[:6]]))
    cnt = defaultdict(set)
    for lid, g in G.items():
        for gr in g:
            cnt[gr].add(lid)
    ST["frames_in_many_lives"] = {" ".join(k): sorted(v) for k, v in cnt.items() if len(v) >= TH["gram_lives"]}
    for k, v in ST["frames_in_many_lives"].items():
        E.append("turn frame %r appears in %d lives: %s" % (k, len(v), sorted(v)))
    # 4. probe-question frames reused across lives (opening 3 words, and 4-grams)
    qf = defaultdict(set); qg = {}
    for lid, (L, ut) in V.items():
        g = defaultdict(set)
        for p in L["ledger"]["probes"]:
            ws = _words(p["question"])
            if len(ws) >= 3:
                qf[" ".join(ws[:3])].add(lid)
            for gr in _grams(ws, 4):
                if sum(1 for w in gr if w not in STOP) >= 1:
                    g[gr].add(p["id"])
        qg[lid] = g
    tot_q = sum(len(V[l][0]["ledger"]["probes"]) for l in V)
    qopen = Counter()
    for lid, (L, ut) in V.items():
        for p in L["ledger"]["probes"]:
            ws = _words(p["question"])
            if len(ws) >= 3:
                qopen[" ".join(ws[:3])] += 1
    ST["q_open_frames"] = {k: [c, len(qf[k])] for k, c in qopen.items() if len(qf[k]) >= TH["q_frame_lives"] and c / tot_q >= TH["q_open_share"] / 2}
    for k, (c, nl) in ST["q_open_frames"].items():
        (E if c / tot_q >= TH["q_open_share"] else W).append("probe questions open %r: %d of %d (%.1f%%) across %d lives" % (k, c, tot_q, 100 * c / tot_q, nl))
    qcnt = defaultdict(set)
    for lid, g in qg.items():
        for gr in g:
            qcnt[gr].add(lid)
    ST["q_frames_in_many_lives"] = {" ".join(k): sorted(v) for k, v in qcnt.items() if len(v) >= 3}
    for k, v in ST["q_frames_in_many_lives"].items():
        (E if len(v) >= TH["q_lives"] else W).append("probe-question frame %r used in %d lives: %s" % (k, len(v), sorted(v)))
    ST["q_shared_grams"] = {}
    for a, b in pairs:
        both = sorted(set(qg[a]) & set(qg[b]))
        nprobes = len({t for gr in both for t in qg[a][gr]})
        if both:
            ST["q_shared_grams"]["%s|%s" % (a, b)] = [" ".join(x) for x in both]
        if nprobes >= TH["q_gram_pair"]:
            E.append("%s and %s: %d probes of the first reuse question frames of the other: %s" % (a, b, nprobes, [" ".join(x) for x in both[:6]]))
        elif both:
            W.append("%s and %s reuse a probe-question frame: %s" % (a, b, [" ".join(x) for x in both]))
    # 5. never-question cue words, pooled: words that mark never probes (enrichment) across lives
    nv_w, r_w = Counter(), Counter(); n_nv = n_r = 0
    nv_by = defaultdict(set)
    for lid, (L, ut) in V.items():
        for p in L["ledger"]["probes"]:
            ws = set(w for w in _words(p["question"]) if w not in STOP)
            if p["type"] == "never":
                n_nv += 1
                for w in ws:
                    nv_w[w] += 1; nv_by[w].add(lid)
            elif p["type"] in ("direct", "reworded", "update", "dup"):
                n_r += 1
                for w in ws:
                    r_w[w] += 1
    cue_rows = []
    for w, c in nv_w.items():
        if c >= 4 and len(nv_by[w]) >= TH["cue_word_lives"]:
            rate_n, rate_r = c / max(1, n_nv), r_w[w] / max(1, n_r)
            if rate_n > TH["cue_ratio"] * rate_r + 0.02:
                cue_rows.append((w, c, round(rate_n, 3), round(rate_r, 3)))
    ST["never_cue_words"] = sorted(cue_rows, key=lambda x: -x[1])
    for w, c, rn, rr in ST["never_cue_words"]:
        (E if rn >= TH["cue_share"] else W).append("never-question cue word %r: %.1f%% of never probes vs %.1f%% of recall probes" % (w, 100 * rn, 100 * rr))
    ST["never_cue_share"] = {}
    for lid, (L, ut) in V.items():
        nvq = [p for p in L["ledger"]["probes"] if p["type"] == "never"]
        rq = [p for p in L["ledger"]["probes"] if p["type"] in ("direct", "reworded", "update", "dup")]
        cn = sum(1 for p in nvq if Q_CUE.search(p["question"])) / max(1, len(nvq))
        cr = sum(1 for p in rq if Q_CUE.search(p["question"])) / max(1, len(rq))
        ST["never_cue_share"][lid] = [round(cn, 2), round(cr, 2)]
        if cn > 0.2 and cn > 2 * cr:
            E.append("%s: cue phrases mark never probes (%.2f vs %.2f)" % (lid, cn, cr))
    # pooled never-vs-recall cue phrase share
    pn = [p for lid in V for p in V[lid][0]["ledger"]["probes"] if p["type"] == "never"]
    pr = [p for lid in V for p in V[lid][0]["ledger"]["probes"] if p["type"] in ("direct", "reworded", "update", "dup")]
    ST["never_cue_share_pooled"] = [round(sum(1 for p in pn if Q_CUE.search(p["question"])) / max(1, len(pn)), 3),
                                    round(sum(1 for p in pr if Q_CUE.search(p["question"])) / max(1, len(pr)), 3)]
    return E, W, ST


def main_cross(d):
    paths = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".json") and f != "registry.json")
    E, W, ST = cross_life(paths)
    for e in E:
        print("ERROR", e)
    for w in W:
        print("WARN ", w)
    ST2 = {k: (v if k not in ("shared_frames", "q_shared_grams") else {a: len(b) for a, b in v.items()}) for k, v in ST.items()}
    print(json.dumps(ST2, indent=1))
    print("CROSS %d lives: %d errors, %d warnings" % (len(paths), len(E), len(W)))
    sys.exit(1 if E else 0)


PATH = None


def main():
    global PATH
    if "--cross" in sys.argv:
        return main_cross(sys.argv[sys.argv.index("--cross") + 1])
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    path = PATH = args[0]
    life = json.load(open(path))
    schema = json.load(open(SCHEMA))
    E, W, ST = validate(life, schema)
    if "--annotate" in sys.argv and not E:
        annotate(life)
        json.dump(life, open(path, "w"), indent=1, ensure_ascii=False)
        print("annotated", path)
    for e in E:
        print("ERROR", e)
    for w in W:
        print("WARN ", w)
    print(json.dumps(ST, indent=1))
    print("%d errors, %d warnings" % (len(E), len(W)))
    sys.exit(1 if E else 0)


if __name__ == "__main__":
    main()
