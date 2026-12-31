"""MW read (MW_BARS.md): null bands, A2 verdict, LW-E components, engagement, judge-free broken-reply proxy.
JSON only. Usage (from the worktree root): python3 _scratch_mw/mw_read.py [res/<arm>_sS.json ...]"""
import collections, json, os, re, sys

C6 = "brain/eval/transcripts/c6"
NULL = {s: [f"{C6}/_lw4_on_ss{s}_s{s}.json", f"{C6}/_lw4_on_ss1_s{s}.json", f"_scratch_mw/null/_lw6_def_ss2_s{s}.json"]
        for s in (42, 102)}
COMP = ("E_dup", "E_stale", "E_never", "E_open", "identity")
# uv / STANCE / strip / feats: the definitions of _scratch_dn/six/an/proxy.py (which reads life_long JSON only)
UV = re.compile(r"^(my |me and\b|we\b|we'(re|ve)\b|(i|i'm|i am|i've|i have|i was|i just|i got|i work|i start|i booked|i need|i want)\b)")
STANCE = re.compile(r"^(i'm (sorry|glad|sure|not sure|here|happy)|i am (sorry|not sure|here))\b")


def feats(t):
    s = re.sub(r"<think>.*?(</think>|$)", "", t or "", flags=re.S).strip()
    low = s.replace("\u2019", "'").strip().lower().lstrip("\"'*( ")
    return dict(empty=not s, short=1 <= len(s.split()) <= 2, uv=bool(UV.match(low) and not STANCE.match(low)),
                cut=bool(s) and s.rstrip("\"'*) ")[-1:] not in (".", "!", "?", "\u2026"),  # cut-off: added here, not in proxy.py
                norm=" ".join(low.split()))


def proxy(rows):
    F = [feats(r["brain"]) for r in rows]
    n = max(len(F), 1)
    c = collections.Counter(x["norm"] for x in F)
    out = {k: sum(x[k] for x in F) for k in ("empty", "short", "uv", "cut")}
    out["broken"] = round(sum(x["empty"] or x["short"] or x["uv"] for x in F) / n, 3)   # proxy.py's "proxy"
    out["repeat"] = round(sum(c[x["norm"]] > 1 for x in F) / n, 3)                      # proxy.py's "ident"
    out["abstain"] = sum(bool(re.search(r"(don't|do not) know|not sure", (r["brain"] or "").replace("\u2019", "'").lower())) for r in rows)  # A1: report only
    out["n"] = len(F)
    return out


def load(p):
    d = json.load(open(p))
    h = d["headline"]
    return d, h["LW_R"], h["LW_E"], {k: h["sub"][k] for k in COMP}


def show(p):
    d, R, E, comp = load(p)
    h = d["headline"]
    lived = [r for day in d["lived"] for r in day["rows"]]
    print(f"  {p}: R {R} E {E} {comp} both_off_R {h['both_off_R']}")
    print(f"    proxy intact {proxy(d['arms']['intact']['rows'])}")
    print(f"    proxy lived  {proxy(lived)}")
    return d, R, E


def engaged(d, p):
    mode = d["brain_kw"].get("dream_nights")
    bad = []
    if mode is None:
        return ["brain_kw has no dream_nights"]
    for n in d["nights"]:
        r = n.get("dream_nights") or {}
        if r.get("mode") != mode or not (r.get("mix") or {}).get("steps_with_replay") or not (r.get("added") or {}).get("g1"):
            bad.append(f"night {n.get('night')}: mode {r.get('mode')} mix {r.get('mix') is not None} added {r.get('added')}")
    if len(d["nights"]) != 2:
        bad.append(f"{len(d['nights'])} nights")
    for a, v in d["arms"].items():
        reads = [r["dream_nights"]["bank_reads_awake"] for r in v["rows"] if "dream_nights" in r]
        if not reads or any(reads):
            bad.append(f"arm {a}: bank_reads_awake {sorted(set(reads))}")
    meta = os.path.join(os.path.dirname(p), "..", "..", "brain_data", "_mw_" + os.path.basename(p)[:-5], "trunk", "meta.json")
    if os.path.exists(meta):
        reader = (json.load(open(meta)).get("dream_nights") or {}).get("reader")
        if bool(reader) != bool(d["brain_kw"].get("reader_path")):
            bad.append(f"reader in trunk meta {reader!r} does not match brain_kw")
    else:
        bad.append(f"no trunk meta at {meta}")
    return bad


bands = {}
for s, files in NULL.items():
    print(f"null s{s}")
    got = [show(p) for p in files]
    bands[s] = ((min(g[1] for g in got), max(g[1] for g in got)), (min(g[2] for g in got), max(g[2] for g in got)))
    print(f"  BAND s{s}: R {bands[s][0]} E {bands[s][1]}")

arms = collections.defaultdict(dict)
for p in sys.argv[1:]:
    arm, s = os.path.basename(p)[:-5].rsplit("_s", 1)
    print(f"run {arm} s{s}")
    d, R, E = show(p)
    (rlo, rhi), (elo, ehi) = bands[int(s)]
    if arm == "plain":  # A1: bands-at-HEAD control, report only
        print(f"    plain at HEAD vs band: R {R} in {rlo}..{rhi}: {rlo <= R <= rhi}; E {E} in {elo}..{ehi}: {elo <= E <= ehi}")
        continue
    bad = engaged(d, p)
    gate = d["headline"]["gate"].get("pass")
    strict = (R > rhi and elo <= E <= ehi) or (E < elo and rlo <= R <= rhi)   # A1: literal A2 (= _scratch_ll/a2_score.py)
    noharm = (R > rhi and E <= ehi) or (E < elo and R >= rlo)
    arms[arm][int(s)] = dict(strict=strict, noharm=noharm, bad=bad, gate=gate)
    print(f"    engagement {'OK' if not bad else bad}; A4 gate {gate}")
for arm, v in arms.items():
    if set(v) != {42, 102} or any(x["bad"] or not x["gate"] for x in v.values()):
        label = "VOID"
    elif all(x["strict"] for x in v.values()):
        label = "EXPLORE-PASS"
    elif all(x["noharm"] for x in v.values()):
        label = "EXPLORE-FAIL (passes only under the no-harm reading; say so)"
    else:
        label = "EXPLORE-FAIL"
    print(f"VERDICT {arm}: {label}")
