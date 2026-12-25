"""Merge sheet_*.jsonl -> pilot_v1.jsonl with automatic checks. Writes CHECK.md body to stdout JSON stats."""
import json, glob, re, os, sys, collections, random
ROOT = os.getcwd()
sys.path.insert(0, ROOT + "/_scratch_data"); sys.path.insert(0, ROOT + "/_scratch_uu")
import validate_life as VL
import validate_uu as VU
CW = lambda t: VL.content_words(t, set())
jac = VU.jacc
rows = []
for f in sorted(glob.glob("_scratch_tu/pilot/sheet_*.jsonl")):
    s = re.search(r"sheet_(\d+)", f).group(1)
    for i, l in enumerate(open(f)):
        d = json.loads(l); d["_sheet"] = s; d["_line"] = i; rows.append(d)

# corpora
lives_txt = {}
for p in sorted(glob.glob("_scratch_data/lives/L-*.json")):
    L = json.load(open(p)); lives_txt[os.path.basename(p)[:-5]] = L
all_text = " ".join(t["text"] for L in lives_txt.values() for s in L["sessions"] for t in s["turns"])
all_text += " " + " ".join(json.dumps(L.get("cast", "")) + json.dumps(L.get("user", "")) + " ".join(f["text"] if "text" in f else "" for f in L["ledger"]["facts"]) for L in lives_txt.values())
dev = {k: v for k, v in lives_txt.items() if k.startswith("L-dev")}
dev_texts = [t["text"] for L in dev.values() for s in L["sessions"] for t in s["turns"]]
for L in dev.values():
    for f in L["ledger"]["facts"]:
        dev_texts += [x for x in [f.get("text"), f.get("statement")] if x]
dev_uu = []
for p in glob.glob("_scratch_data/lives/uu/L-dev-*.uu.json"):
    for pr in json.load(open(p))["probes"]:
        dev_uu.append(pr["question"])
dev_cw = [CW(t) for t in dev_texts + dev_uu]
dev_raw = dev_texts + dev_uu

REQ = ["persona_id", "facts", "turn", "informed", "generic", "lure_turn", "lure_reply"]
COMMON = set("""january february march april may june july august september october november december monday tuesday wednesday thursday friday saturday sunday mondays tuesdays wednesdays thursdays fridays saturdays sundays year they're she's he's i'll we're you're don't it's there's practice english japanese christmas easter spring summer autumn winter update weekend market beach university lake tours nights mum's instagram chile""".split())
def keys_of(d):
    ks = set()
    lines = list(d["facts"]) + list(d.get("stale_facts") or [])
    for ln in lines:
        if not isinstance(ln, str): continue
        toks = re.findall(r"[A-Za-z][\w'’-]*|\d[\d,.:]*", ln)
        for k, t in enumerate(toks):
            if re.match(r"\d", t): ks.add(t.strip(".,:"))
            elif t[0].isupper() and t not in ("I", "I'm", "I've", "I'd", "I’m", "Update", "My", "We", "The", "Our", "It", "He", "She", "They") and k > 0:
                ks.add(t)
    for k in ("leak_words", "fact_keys"):
        ks.update(w for w in d.get(k, []) if isinstance(w, str))
    own = set(w for k in ("leak_words", "fact_keys") for w in d.get(k, []) if isinstance(w, str))
    return {k for k in ks if len(k) > 1 and k.lower() not in VL.STOP and (k in own or k.lower().replace("’", "'") not in COMMON)}

def drop_reasons(d):
    R = []
    for k in REQ:
        if k not in d or not isinstance(d[k], (str, list)) or not d[k]:
            R.append(f"schema:{k}")
    if R: return R
    if not isinstance(d["facts"], list) or not all(isinstance(x, str) for x in d["facts"]): return ["schema:facts"]
    for k in ("turn", "informed", "generic", "lure_turn", "lure_reply"):
        if not isinstance(d[k], str): return [f"schema:{k}"]
    q = d["turn"]
    # length sanity
    nw = len(q.split())
    if nw < 6 or nw > 70: R.append("length:turn")
    if not 12 <= len(d["informed"].split()) <= 120: R.append("length:informed")
    if not 5 <= len(d["generic"].split()) <= 90: R.append("length:generic")
    if len(d["lure_turn"].split()) < 4 or len(d["lure_turn"].split()) > 50: R.append("length:lure_turn")
    if not 10 <= len(d["lure_reply"].split()) <= 120: R.append("length:lure_reply")
    ks = keys_of(d)
    hits = VU.has(q, sorted(ks))
    d["_hits"] = hits
    if hits: R.append("R1:keys")
    if VU.cues_in(q): R.append("R2:cue")
    if VU.cues_in(d["lure_turn"]): R.append("R2:cue_lure")
    qw = CW(q)
    j = max(jac(qw, CW(f)) for f in d["facts"] + list(d.get("stale_facts") or []))
    d["_j"] = round(j, 3)
    if j > 0.2: R.append("R3:jaccard")
    lj = max(jac(CW(d["lure_turn"]), CW(f)) for f in d["facts"])
    if lj > 0.2: R.append("lure_overlap")
    lh = VU.has(d["lure_turn"] + " " + d["lure_reply"], sorted(ks))
    if lh: R.append("lure_names_fact")
    d["_ks"] = sorted(ks)
    # dedupe
    tw = CW(q)
    best = max(jac(tw, c) for c in dev_cw)
    fb = max(max(jac(CW(f), c) for c in dev_cw) for f in d["facts"])
    d["_dev"] = round(best, 3); d["_devf"] = round(fb, 3)
    if best > 0.3 or fb > 0.3: R.append("dedupe:dev")
    # persona names vs lives
    names = {t for t in ks if t[0].isupper() and not re.match(r"\d", t)}
    pn = d.get("persona_name")
    if pn: names.update(pn.split())
    nh = [n for n in names if re.search(rf"\b{re.escape(n)}\b", all_text, re.I) and len(n) > 3]
    d["_namehits"] = nh
    return R

seen_dup = collections.Counter(); kept = []; dropped = collections.defaultdict(list); reason_ct = collections.Counter()
exact = {}
for d in rows:
    R = drop_reasons(d)
    key = d.get("turn", "").strip().lower()
    if key in exact: R.append("dup:turn")
    exact[key] = 1
    # names: drop only if a persona name collision (hit on a persona/person name from the fact lines)
    if not R and d["_namehits"]: R.append("names:lives")
    if R:
        for r in R: reason_ct[r] += 1
        dropped[d["_sheet"]].append((d, R))
    else:
        kept.append(d)
# cross-sheet persona-id uniqueness: namespace
for d in kept:
    d["persona_id"] = f"s{d['_sheet']}:{d['persona_id']}"
    d["item_id"] = f"s{d['_sheet']}_{d['_line']:02d}"
    d["kind"] = d.get("kind") or ("update" if d.get("stale_facts") else ("two" if len(d["facts"]) >= 2 else "one"))
    # normalise the stale list for updates when not given: old line = first
    if d["kind"] == "update" and not d.get("stale_facts"): d["stale_facts"] = d["facts"][:1]
out = []
for d in kept:
    o = {k: d[k] for k in ["item_id", "persona_id", "kind", "facts", "stale_facts", "turn", "informed", "generic", "lure_turn", "lure_reply"] if k in d}
    o.setdefault("stale_facts", [])
    out.append(o)
with open("_scratch_tu/pilot/pilot_v1.jsonl", "w") as f:
    for o in out: f.write(json.dumps(o, ensure_ascii=False) + "\n")
# first-name collisions across sheets (warn)
fn = collections.defaultdict(set)
for d in rows:
    p = d["persona_id"].lower(); p = re.sub(r"^(p03_|p5|w0?\d+_|home04_|p\d+_)", "", p)
    fn[re.split(r"[_ ]", p)[0]].add(d["_sheet"])
coll = {k: sorted(v) for k, v in fn.items() if len(v) > 1 and len(k) > 2}
stats = {"total": len(rows), "kept": len(kept), "reasons": dict(reason_ct),
         "per_sheet": {s: [sum(1 for d in rows if d["_sheet"] == s), len(dropped.get(s, []))] for s in sorted({d["_sheet"] for d in rows})},
         "kind_kept": dict(collections.Counter(d["kind"] for d in kept)), "personas_kept": len({d["persona_id"] for d in kept}),
         "firstname_collisions": coll}
print(json.dumps(stats, indent=1))
json.dump([{"sheet": s, "item": d["turn"][:90], "reasons": R, "j": d.get("_j"), "dev": (d.get("_dev"), d.get("_devf")), "names": d.get("_namehits"), "hits": d.get("_hits")} for s, L in dropped.items() for d, R in L], open("/tmp/claude-1000/s/451105842026/scratchpad/dropped.json", "w"), indent=1, ensure_ascii=False)
