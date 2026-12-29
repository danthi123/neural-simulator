"""Build _scratch_br/table.parquet + runs.jsonl + stats.json (definitions: PLAN.md). CPU only (pyarrow).
   PYTHONPATH=. <repo>/.venv/bin/python _scratch_br/build.py"""
import collections, glob, hashlib, json, os, re
from brain.eval.uu_score import collect, _arms
from brain.eval.uu_bundle import strip_think, _norm

OUT = "_scratch_br"
SKIP = re.compile(r"pytest|/smoke|smoke_|res_arm_|_arm_d3b|\.killed\.")

def load(f):
    return json.load(open(f))

# ---- result files (dedupe byte-identical copies)
res, seen, dup_files = {}, {}, 0
cands = [f for f in glob.glob("_scratch*/**/*.json", recursive=True) if not SKIP.search(f) and not f.startswith("_scratch_br")]
for f in sorted(cands, key=lambda p: (p.startswith("_scratch/"), p)):   # prefer round dirs over raw AWS copies
    try:
        raw = open(f, "rb").read(); d = json.loads(raw)
    except Exception:
        continue
    if not (isinstance(d, dict) and "cp" in d and "life_id" in d):
        continue
    h = hashlib.sha256(raw).hexdigest()
    if h in seen:
        dup_files += 1; continue
    seen[h] = f; res[f] = d

FP = {"i", "i'm", "i've", "i'd", "i'll", "im", "my", "me", "we", "we're", "we've", "our", "mine"}
UV = re.compile(r"^(my |me and\b|we\b|we'(re|ve)\b|(i|i'm|i am|i've|i have|i was|i just|i got|i work|i start|i booked|i need|i want)\b)")
STANCE = re.compile(r"^(i'm (sorry|glad|sure|not sure|here|happy)|i am (sorry|not sure|here))\b")

def feats(text):
    t, had = strip_think(text or "")
    low = t.replace("’", "'").strip().lower().lstrip("\"'*( ")
    w = t.split()
    first = re.match(r"[a-z']+", low)
    return dict(words=len(w), chars=len(t), has_think="<think>" in (text or ""), think_only=bool(had) and not t,
                first_person=bool(first and first.group(0) in FP),
                empty=not t, short=1 <= len(w) <= 2, user_voice=bool(UV.match(low) and not STANCE.match(low)),
                reply_sha=hashlib.sha256(_norm(t).encode()).hexdigest()[:16]), _norm(t)

def sents(n):
    return {s.strip() for s in re.split(r"[.!?]+", n) if len(s.split()) >= 5}

def add_pass(rows):
    """rows of one pass: fill identical_share, stock, proxy."""
    texts = [r["_n"] for r in rows]; c = collections.Counter(texts)
    sc = collections.Counter(s for n in texts for s in sents(n))
    for r in rows:
        n = r["_n"]; others = len(rows) - 1
        r["identical_share"] = round((c[n] - 1) / others, 4) if others else None
        r["n_pass"] = len(rows)
        r["stock"] = bool(n) and (c[n] - 1 >= 2 or any(sc[s] - 1 >= 3 for s in sents(n)))
        r["proxy"] = int(r["empty"] or r["short"] or r["user_voice"] or r["stock"])

def nights_at(d, day):
    ns = [n for n in (d.get("nights") or []) if day is None or n.get("day", 0) <= day]
    out = dict(night=None, night_replay_loss=None, night_keep_loss=None, adapter_norm=None, heldout_kl=None)
    if not ns:
        return out
    n = ns[-1]; out["night"] = n.get("night")
    m = [re.search(r"replay ([\d.]+) keep ([\d.]+)", s) for s in n.get("sleep_log") or []]
    m = [x for x in m if x]
    if m:
        out["night_replay_loss"], out["night_keep_loss"] = float(m[-1].group(1)), float(m[-1].group(2))
    nl = n.get("night_log") or {}
    out["adapter_norm"], out["heldout_kl"] = nl.get("adapter_norm"), nl.get("kl")
    return out

# ---- unjudged replies (and the source index for judged ones)
table, src = [], {}
def base(f, d, **kw):
    return dict(file=f, life=d["life_id"], seed=d["seed"], model=d.get("model"),
                mode="lived" if "lived" in d else "probe-only", **kw)

for f, d in res.items():
    passes = collections.defaultdict(list)
    def put(pk, kind, arm, cp, qid, text):
        ft, n = feats(text)
        r = base(f, d, source="unjudged", bundle=None, broken=None, state=None, turn_kind=kind, arm=arm, cp=cp, qid=qid,
                 run=os.path.basename(f)[:-5], text_match=None, _n=n, **ft, **nights_at(d, cp))
        r["reply_uid"] = f"{f}|{pk[0]}|{cp}|{arm}|{qid}"
        r["_side"] = dict(text=strip_think(text or "")[0])
        passes[pk].append(r)
    for cp, rec in d["cp"].items():
        for arm, v in (rec.get("arms") or {}).items():
            for x in v.get("rows", []):
                put(("standard", cp, arm), "standard", arm, int(cp), x["qid"], x.get("brain"))
        for arm, v in (rec.get("uu") or {}).items():
            for x in v.get("rows", []):
                src.setdefault((d["life_id"], d["seed"], int(cp), x["qid"], arm), []).append((f, x.get("brain")))
    for day in d.get("lived") or []:
        for i, x in enumerate(day.get("rows", [])):
            put(("lived",), "lived-" + x.get("kind", "?"), "lived", x.get("day", day.get("day")), x.get("tid") or f"d{day.get('day')}_{i}", x.get("brain"))
    for x in d.get("inlife_rows") or []:
        put(("inlife",), "inlife-" + x.get("kind", "?"), "intact", x.get("day"), x.get("qid") or x.get("tid"), x.get("brain"))
    for rows in passes.values():
        add_pass(rows); table += rows

# ---- judged replies
# bundle -> (judge-file dir, filename pattern, {key arm prefix: path regex})
T = "_scratch_tu"
B = {
 "base": ("_scratch_uu/judge/base", "judge{}.json", {"": r"_scratch_uu/base/"}),
 "pilot-a2": ("_scratch_uu/pilot", None, {"": r"_scratch_uu/pilot/"}),
 "pilot": ("_scratch_uu/pilot", None, {"": r"_scratch_uu/pilot/"}),
 "c6": (T + "/judge_c6", "judge{}.json", {"": r"_scratch_tu/res_c6/"}),
 "d2": (T + "/judge_d2", "judge{}.json", {"": r"_scratch_(tu|uc)/res[^/]*/"}),
 "d3a": (T + "/judge_d3a", "judge{}.json", {"": r"_scratch_tu/res_d3a/"}),
 "v2": (T + "/judge_v2", "judge{}.json", {"": r"_scratch_tu/res_(d3a|v2)/"}),
 "d3b": (T + "/judge_d3b", "judge{}.json", {"R": r"_scratch_tu/res_d3b/R_", "D": r"_scratch_tu/res_d3b/D_"}),
 "cs": ("_scratch_cs/judge", "judge{}.json", {"RC": r"_scratch_cs/res/RC_", "DC": r"_scratch_cs/res/DC_", "R2": r"_scratch_cs/res/R2_", "D": r"_scratch_tu/res_d3b/D_"}),
 "mg": ("_scratch_mg/judge", "judge{}.json", {"RG": r"_scratch_mg/res/RG_", "DG": r"_scratch_mg/res/DG_", "R2": r"_scratch_cs/res/R2_", "D": r"_scratch_tu/res_d3b/D_"}),
 "rm": ("_scratch_rm/judge", "judge{}.json", {"RN": r"_scratch_rm/res/RN_", "RO": r"_scratch_rm/res/RO_", "R2": r"_scratch_cs/res/R2_",
        "D": r"_scratch_tu/res_d3b/D_", "DN": r"_scratch_rm/res_aws/DN_", "Daws": r"_scratch_rm/res_aws/D_"}),
 "uc-dev1": ("_scratch_uc/judge", "judge{}.json", {"": r"_scratch_uc/res/"}),
 "uc-scale1": ("_scratch_uc/judge_scale", "judge{}.json", {"": r"_scratch_uc/res/"}),
}

def verdicts(p):
    """item_id -> scores, from JSONL, concatenated or pretty-printed JSON objects/arrays."""
    out = {}
    if not (p and os.path.exists(p)):
        return out
    t, i, dec = open(p).read(), 0, json.JSONDecoder()
    while True:
        k = t.find('{"item_id"', i); m = re.compile(r'\{\s*"item_id"').search(t, i)
        if not m:
            return out
        x, i = dec.raw_decode(t, m.start()); out[x["item_id"]] = x["scores"]

binfo, judged = {}, []
for name, (jd, pat, pref) in B.items():
    key = load(f"_scratch_data/lives/uu/keys/{name}.key.json")
    ids = set(key["items"])
    pats = [pat] if pat else ["v2_judge{}.json", "v2_j{}.jsonl", "judge{}.json", "j{}.jsonl"]
    best = max(pats, key=lambda p: sum(len(ids & set(verdicts(os.path.join(jd, p.format(j))))) for j in (1, 2)))
    J = [verdicts(os.path.join(jd, best.format(j))) for j in (1, 2, 3)]
    rows, need, missing, bad = collect(key, J[0], J[1], J[2] or None)
    # text the judge saw, per (item, arm)
    bdir = jd if name not in ("pilot-a2",) else "_scratch_uu/judge/pilot-a2"
    seen_txt = {}
    bf = os.path.join(bdir, "bundle_j1.jsonl")
    if os.path.exists(bf):
        for ln in open(bf):
            it = json.loads(ln)
            if it["item_id"] in ids:
                for lab, g in key["items"][it["item_id"]]["labels"]["j1"].items():
                    for a in _arms(g):
                        seen_txt[(it["item_id"], a)] = it["candidates"].get(lab)
    idmap = {(k["life"], k["seed"], k["cp"], k["qid"]): i for i, k in key["items"].items() if not k["calib"]}
    n = 0
    for r in rows:
        if r["calib"] or r["arm"].startswith("ref:"):
            continue
        iid = idmap[(r["life"], r["seed"], r["cp"], r["qid"])]
        pre, _, arm = r["arm"].rpartition(":")
        hits = [(f, t) for f, t in src.get((r["life"], r["seed"], r["cp"], r["qid"], arm), []) if re.search(pref.get(pre, r"$^"), f)]
        jt = seen_txt.get((iid, r["arm"]))
        def same(t):
            s = strip_think(t or "")[0]
            return _norm(s or "(empty reply)") == _norm(jt or "")
        ok = [h for h in hits if jt is None or same(h[1])]
        pick = (ok or hits or [(None, None)])[0]
        judged.append((name, r, pre, arm, pick[0], pick[1] if pick[0] else jt,
                       None if not pick[0] or jt is None else same(pick[1]), jt, iid))
        n += 1
    binfo[name] = dict(items=len(ids), judge_files=best, n_judges=sum(1 for x in J if x), arm_rows=n, missing=missing, schema_bad=bad)

passes = collections.defaultdict(list)
for name, r, pre, arm, f, text, tm, jt, iid in judged:
    d = res.get(f) or {"life_id": r["life"], "seed": r["seed"]}
    ft, nn = feats(text if text is not None else "")
    kind = {"uu": "UU", "control": "control", "uu-cued": "cued"}[r["type"]]
    brk = r["final"].get("broken")
    row = base(f, d, source="judged", bundle=name, broken=brk, state=r["state"], turn_kind=kind, arm=r["arm"], cp=r["cp"], qid=r["qid"],
               run=(os.path.basename(f)[:-5] if f else None), text_match=tm, _n=nn, **ft, **nights_at(d, r["cp"]))
    row["reply_uid"] = f"{f}|uu|{r['cp']}|{arm}|{r['qid']}" if f else f"{name}|{iid}|{r['arm']}"
    row["_side"] = dict(text=strip_think(text or "")[0],
                        notes=[(j, (r[j] or {}).get("broken"), (r[j] or {}).get("note") or (r[j] or {}).get("why")) for j in ("j1", "j2")])
    row["judge_item_sha"] = hashlib.sha256(f"{r['life']}|{r['cp']}|{r['qid']}|{_norm(jt or '')}".encode()).hexdigest()[:16]
    passes[(name, f, r["seed"], r["life"], r["cp"], r["arm"])].append(row)
for rows in passes.values():
    add_pass(rows); table += rows

first, side = set(), []
for r in table:
    side.append(r.pop("_side", None))
    r["primary"] = r["reply_uid"] not in first
    first.add(r["reply_uid"]); r.pop("_n")
import pyarrow as pa, pyarrow.parquet as pq
keys = sorted({k for r in table for k in r})
cols = {k: [r.get(k) for r in table] for k in keys}
for k in ("arm", "file", "qid", "run", "life", "turn_kind"):
    cols[k] = [None if v is None else str(v) for v in cols[k]]
cols["broken"] = [None if v is None else float(v) for v in cols["broken"]]
pq.write_table(pa.table(cols), OUT + "/table.parquet", compression="zstd")
if os.environ.get("BR_SIDE"):   # reply text + judge notes, row-aligned with table.parquet; kept OUT of the repo
    json.dump(side, open(os.environ["BR_SIDE"], "w"))

# ---- per run
with open(OUT + "/runs.jsonl", "w") as fh:
    for f, d in sorted(res.items()):
        ns = d.get("nights") or []
        rec = dict(file=f, life=d["life_id"], seed=d["seed"], lived="lived" in d, max_day=d.get("max_day"), model=d.get("model"),
                   n_nights=len(ns), nights=[{k: v for k, v in nights_at({"nights": [n]}, None).items()} for n in ns])
        if f == "_scratch_data/lives/runs/d1b/L-dev-04_on_s42.json":
            rec["external_norm_kl"] = dict(night=29, adapter_norm=979, heldout_kl=2.71, source="_scratch_mn/DIAGNOSIS.md")
        fh.write(json.dumps(rec) + "\n")

# ---- stats
def val(rows, pred="proxy"):
    n = len(rows)
    if not n:
        return None
    y = [int(r["broken"]) for r in rows]; p = [int(r[pred]) for r in rows]
    tp = sum(a and b for a, b in zip(y, p)); fp = sum(b and not a for a, b in zip(y, p)); fn = sum(a and not b for a, b in zip(y, p))
    po = sum(a == b for a, b in zip(y, p)) / n; py, pp = sum(y) / n, sum(p) / n
    pe = py * pp + (1 - py) * (1 - pp)
    f3 = lambda x: None if x is None else round(x, 3)
    return dict(n=n, broken_rate=f3(py), proxy_rate=f3(pp), agree=f3(po), all_zero=f3(1 - py),
                precision=f3(tp / (tp + fp)) if tp + fp else None, recall=f3(tp / (tp + fn)) if tp + fn else None,
                kappa=f3((po - pe) / (1 - pe)) if pe < 1 else None)

J = [r for r in table if r["source"] == "judged" and r["primary"] and r["broken"] in (0, 1)]
st = dict(n_rows=len(table), n_result_files=len(res), dup_files_skipped=dup_files, bundles=binfo,
          judged_rows=sum(r["source"] == "judged" for r in table), judged_primary_01=len(J),
          judged_half=sum(r["broken"] == 0.5 for r in table),
          text_match=dict(collections.Counter(str(r["text_match"]) for r in table if r["source"] == "judged")),
          overall=val(J), components={p: val(J, p) for p in ("empty", "short", "user_voice", "stock", "first_person", "think_only")},
          by_bundle={b: val([r for r in J if r["bundle"] == b]) for b in B},
          by_kind={k: val([r for r in J if r["turn_kind"] == k]) for k in ("UU", "control", "cued")})
# inter-bundle judge agreement on identical (item, text)
g = collections.defaultdict(dict)
for r in table:
    if r["source"] == "judged" and r["broken"] in (0, 1):
        g[r["judge_item_sha"]][r["bundle"]] = r["broken"]
pairs = [(a, b) for v in g.values() if len(v) > 1 for i, a in enumerate(list(v.values())) for b in list(v.values())[i + 1:]]
st["inter_bundle"] = dict(pairs=len(pairs), agree=round(sum(a == b for a, b in pairs) / len(pairs), 3) if pairs else None,
                          either_broken=sum(a or b for a, b in pairs), both_broken=sum(a and b for a, b in pairs))
def agg(rows):
    br = [r["broken"] for r in rows if r["broken"] is not None]
    m = lambda k: round(sum(r[k] for r in rows) / len(rows), 3)
    return dict(n=len(rows), broken=round(sum(br) / len(br), 3) if br else None, proxy=m("proxy"), fp=m("first_person"), words=round(m("words"), 1))
def by(rows, fn):
    d = collections.defaultdict(list)
    for r in rows:
        d[fn(r)].append(r)
    return {str(k): agg(v) for k, v in sorted(d.items(), key=lambda kv: str(kv[0]))}
P = [r for r in table if r["primary"]]
Jp = [r for r in P if r["source"] == "judged"]
st["counts_source_kind"] = by(P, lambda r: f"{r['bundle'] or 'unjudged'}/{r['turn_kind']}")
st["judged_by_bundle_cp"] = by(Jp, lambda r: f"{r['bundle']}/cp{r['cp']}")
st["judged_by_armclass"] = by(Jp, lambda r: f"{r['bundle']}/{r['arm']}")
st["unjudged_dir_kind_cp"] = by([r for r in P if r["source"] == "unjudged" and r["turn_kind"] == "standard" and r["arm"] == "intact"],
                                lambda r: f"{os.path.dirname(r['file'])}/cp{r['cp']:02d}")
st["long_runs_intact_standard"] = by([r for r in P if r["turn_kind"] == "standard" and r["arm"] == "intact" and "40" in res[r["file"]]["cp"]],
                                     lambda r: f"{r['run']}@{os.path.basename(os.path.dirname(r['file']))}/cp{r['cp']:02d}")
json.dump(st, open(OUT + "/stats.json", "w"), indent=1)
print(json.dumps({k: st[k] for k in ("n_rows", "n_result_files", "dup_files_skipped", "bundles", "judged_rows", "judged_primary_01",
      "judged_half", "text_match", "overall", "components", "by_bundle", "by_kind", "inter_bundle")}, indent=0))
