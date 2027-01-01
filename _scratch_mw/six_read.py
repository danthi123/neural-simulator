"""Six-seed counter for FLIP_PREREG_DRAFT.md v2 + v2.1 (life_weekly rules only). JSON only, stdlib only.

Usage (from the worktree root):
  python3 _scratch_mw/six_read.py --branch R|MX --dev-on F.. --dev-off F.. --dev-shuf F.. [--dev-ro F..]
          --test2-on F.. --test2-off F.. [--test2-ro F..] [--shuf-sha SHA] [--homes 'brain_data/_mw_{stem}']
  python3 _scratch_mw/six_read.py --selfcheck [--draft _scratch_mw/FLIP_PREREG_DRAFT.md]

Seed and split are read from each JSON. Trunk meta.json: <result>.meta.json beside the result if present (section 5.6),
else <--homes>/trunk/meta.json ({stem} = result file name without .json). The result JSON records no homes path.

NOT covered (section 6b for weekly/long life/open_conv, and 6c): weekly, long life (incl. MX LL-R), open_conv, blind read.
Choices where the draft is silent: the shuffled control's "real mean dR" is over all six dev seeds (the shuffled mean is);
the route-less case (rule 1 not met) is scored under both routes and fails.
"""
import argparse, collections, itertools, json, os, re, sys

SEEDS = (42, 43, 44, 100, 101, 102)
SCORED = (43, 44, 100, 101)
C6, C8 = "brain/eval/transcripts/c6", "brain/eval/transcripts/c8"
SHA = "ce68768ed7390dcfe110c0d477b69128fbf22b927c52c4ca5383d0e968171fb0"
FLOOR_R, FLOOR_E = 5/6, 4/3  # exact null-vs-null floors (SKEPTIC_PREARM F3, fixed before rdr data)
ARMS = ("intact", "hippocampus-off", "adapters-off", "both-off")

# mw_read.py definitions (6a)
UV = re.compile(r"^(my |me and\b|we\b|we'(re|ve)\b|(i|i'm|i am|i've|i have|i was|i just|i got|i work|i start|i booked|i need|i want)\b)")
STANCE = re.compile(r"^(i'm (sorry|glad|sure|not sure|here|happy)|i am (sorry|not sure|here))\b")
# section 6c + v2.1 N6
ABSTAIN = re.compile(r"(don't|do not) (know|recall|remember)|not sure|(can't|cannot) (recall|remember)"
                     r"|(don't|do not) have (any )?(information|a record|that information)"
                     r"|(don't|do not) have (access|your|any record|a record)")


def clean(t):
    return re.sub(r"<think>.*?(</think>|$)", "", t or "", flags=re.S).strip().replace("\u2019", "'")


def is_empty(t):
    return not clean(t)


def is_broken(t):
    s = clean(t)
    low = s.lower().lstrip("\"'*( ")
    return not s or 1 <= len(s.split()) <= 2 or bool(UV.match(low) and not STANCE.match(low))


def loop1(t):
    w = re.findall(r"[a-z0-9']+", clean(t).lower())
    return any(len(set(w[i:i + 4])) == 1 for i in range(len(w) - 3))


def loop2(t):
    w = re.findall(r"[a-z0-9']+", clean(t).lower())
    return any(w[i:i + 2] == w[i + 2:i + 4] == w[i + 4:i + 6] for i in range(len(w) - 5))


def is_loop(t):
    return loop1(t) or loop2(t)


def replies(d):
    """{set name: [reply]} for every probe arm plus the lived replies."""
    out = {a: [r.get("brain") for r in v["rows"]] for a, v in d["arms"].items()}
    out["lived"] = [r.get("brain") for day in d["lived"] for r in day["rows"]]
    return out


class Run:
    def __init__(self, path):
        self.path = path
        self.d = d = json.load(open(path))
        h = d["headline"]
        self.seed, self.split = int(d["seed"]), d["split"]
        self.R, self.E = h["LW_R"], h["LW_E"]
        self.gate = (h.get("gate") or {}).get("pass") if h.get("both_off_R") is not None else None
        self.sub = h["sub"]
        rep = replies(d)
        self.broken = {k: sum(map(is_broken, rep[k])) for k in ("intact", "lived")}
        self.loops = {k: sum(map(is_loop, v)) for k, v in rep.items()}
        self.l1 = sum(sum(map(loop1, v)) for v in rep.values())
        self.l2 = sum(sum(map(loop2, v)) for v in rep.values())
        self.abstain = sum(bool(ABSTAIN.search(clean(t).lower())) for t in rep["intact"])
        self.empty = sum(map(is_empty, rep["intact"]))


def null_paths(split, s):
    if split == "dev":
        return [f"{C6}/_lw4_on_ss{s}_s{s}.json", f"{C6}/_lw4_on_ss1_s{s}.json", f"{C8}/_lw6_def_ss2_s{s}.json"]
    return [f"{C6}/_lw4_t2on_ss{s}_s{s}.json", f"{C6}/_lw4_t2on_ss1_s{s}.json"]


def load_nulls(split):
    """{seed: [Run in sleep-seed order: seed, 1, 2(dev)]}"""
    n = {s: [Run(p) for p in null_paths(split, s)] for s in SEEDS}
    for s, runs in n.items():
        assert all(r.seed == s and r.split == split for r in runs), (split, s)
    return n


def band(runs, k):
    v = [getattr(r, k) for r in runs]
    return min(v), max(v)


def bar(runs, attr, key):
    return max(getattr(r, attr).get(key, 0) for r in runs)


def strict(R, E, rb, eb):
    return (R > rb[1] and eb[0] <= E <= eb[1]) or (E < eb[0] and rb[0] <= R <= rb[1])


def noharm(R, E, rb, eb):
    return (R > rb[1] and E <= eb[1]) or (E < eb[0] and R >= rb[0])


def mean(x):
    x = list(x)
    return sum(x) / len(x)


def by_seed(paths, split, label):
    out = {}
    for p in paths or []:
        r = Run(p)
        if r.split != split:
            sys.exit(f"{label}: {p} has split {r.split}, not {split}")
        if r.seed in out:
            sys.exit(f"{label}: seed {r.seed} twice")
        out[r.seed] = r
    return out


# ------------------------------------------------------------------ engagement (5.6)
def meta_path(r, homes):
    stem = os.path.basename(r.path)[:-5]
    beside = r.path[:-5] + ".meta.json"
    return beside if os.path.exists(beside) else os.path.join(homes.format(stem=stem), "trunk", "meta.json")


def engagement(r, kind, homes, shuf_sha):
    """kind: R | MX | OFF | SHUF_R | SHUF_MX. Returns a list of faults (empty = engaged)."""
    bad = []
    kw = r.d.get("brain_kw") or {}
    mx = kind in ("MX", "SHUF_MX")
    if (kw.get("dream_nights") or None) != ("rebuild_mix" if mx else None):
        bad.append(f"brain_kw dream_nights {kw.get('dream_nights')!r}")
    if bool(kw.get("reader_path")) != (kind != "OFF"):
        bad.append(f"brain_kw reader_path {kw.get('reader_path')!r}")
    if "1.5b" not in str(r.d.get("model")):
        bad.append(f"model {r.d.get('model')}")
    p = meta_path(r, homes)
    if not os.path.exists(p):
        return bad + [f"UNDEFINED: no trunk meta ({p})"]
    meta = json.load(open(p))
    sha = (meta.get("reader") or {}).get("sha256")
    if kind == "OFF":
        if "reader" in meta:
            bad.append(f"OFF has a reader key ({str(sha)[:12]})")
    elif kind in ("R", "MX"):
        if sha != SHA:
            bad.append(f"reader sha {str(sha)[:12]} != shipped {SHA[:12]}")
    else:
        if not sha or sha == SHA or (shuf_sha and sha != shuf_sha):
            bad.append(f"shuffled reader sha {str(sha)[:12]}" + (f" != {shuf_sha[:12]}" if shuf_sha else ""))
    if mx:
        if (meta.get("dream_nights") or {}).get("reader") != sha:
            bad.append("meta dream_nights.reader != reader sha")
        if len(r.d["nights"]) != 2:
            bad.append(f"{len(r.d['nights'])} nights")
        for n in r.d["nights"]:
            dn = n.get("dream_nights") or {}
            if dn.get("mode") != "rebuild_mix" or not (dn.get("mix") or {}).get("steps_with_replay"):
                bad.append(f"night {n.get('night')}: mode {dn.get('mode')} or no replay steps")
        for a, v in r.d["arms"].items():
            reads = [x["dream_nights"]["bank_reads_awake"] for x in v["rows"] if "dream_nights" in x]
            if not reads or any(reads):
                bad.append(f"arm {a}: bank_reads_awake {sorted(set(reads))}")
    return bad


# ------------------------------------------------------------------ rules
def rule6a(on, nulls, split):
    """{row: (over seeds {seed: excess}, ok)} for the intact and lived rows of one split."""
    out = {}
    for row in ("intact", "lived"):
        over = {s: r.broken[row] - bar(nulls[s], "broken", row) for s, r in on.items()
                if r.broken[row] > bar(nulls[s], "broken", row)}
        out[f"{split} {row}"] = (over, len(over) <= 1 and all(v <= 2 for v in over.values()))
    return out


def rule6b(on, nulls):
    return [f"s{s} {k}: {n} looping > {bar(nulls[s], 'loops', k)}" for s, r in sorted(on.items())
            for k, n in sorted(r.loops.items()) if n > bar(nulls[s], "loops", k)]


def evaluate(a, out=print):
    nulls = {sp: load_nulls(sp) for sp in ("dev", "test2")}
    arm = {(sp, k): by_seed(getattr(a, f"{sp}_{k}"), sp, f"--{sp}-{k}")
           for sp in ("dev", "test2") for k in ("on", "off", "ro", "shuf") if hasattr(a, f"{sp}_{k}")}
    on, off, shuf = arm[("dev", "on")], arm[("dev", "off")], arm[("dev", "shuf")]
    t_on, t_off = arm[("test2", "on")], arm[("test2", "off")]
    failed, missing, undefined = [], [], []
    need = [("dev", "on"), ("dev", "off"), ("dev", "shuf"), ("test2", "on"), ("test2", "off")]
    if a.branch == "MX":
        need += [("dev", "ro"), ("test2", "ro")]
    for k in need:
        gap = [s for s in SEEDS if s not in arm[k]]
        if gap:
            missing.append(f"{k[0]}-{k[1]} {gap}")

    # ---- staleness (section 4): OFF at HEAD must equal the ss=seed null
    stale = [f"{sp} s{s}: OFF R{r.R} E{r.E} vs null R{nulls[sp][s][0].R} E{nulls[sp][s][0].E}"
             for sp in ("dev", "test2") for s, r in sorted(arm[(sp, "off")].items())
             if (r.R, r.E) != (nulls[sp][s][0].R, nulls[sp][s][0].E)]

    # ---- per-seed table
    for sp in ("dev", "test2"):
        o, f = arm[(sp, "on")], arm[(sp, "off")]
        out(f"\nPER SEED {sp} (ON minus OFF; bands from the null files; broken = intact/lived count vs bar)")
        out("seed  | ON R E  | OFF R E | dR dE | R band  E band  | noharm literal | broken ON (bar) | loops | abst/empty ON<-OFF | gate")
        for s in SEEDS:
            if s not in o:
                out(f"{s:<5} | no ON run")
                continue
            r, q = o[s], f.get(s)
            rb, eb = band(nulls[sp][s], "R"), band(nulls[sp][s], "E")
            out(f"{s:<5} | {r.R:>2} {r.E:>2}   | " + (f"{q.R:>2} {q.E:>2}   | {r.R-q.R:+d} {r.E-q.E:+d} | " if q else "-       | -     | ")
                + f"{rb[0]}..{rb[1]:<3} {eb[0]}..{eb[1]:<3} | {'pass' if noharm(r.R, r.E, rb, eb) else 'fail':<6} "
                + f"{'pass' if strict(r.R, r.E, rb, eb) else 'fail':<7} | "
                + f"{r.broken['intact']}/{r.broken['lived']} ({bar(nulls[sp][s], 'broken', 'intact')}/{bar(nulls[sp][s], 'broken', 'lived')})"
                + f" | {sum(r.loops.values())} | "
                + (f"{r.abstain}/{r.empty} <- {q.abstain}/{q.empty}" if q else f"{r.abstain}/{r.empty} <- -")
                + f" | {r.gate if sp == 'dev' else '-'}" + ("" if s in SCORED or sp != "dev" else "  (seen, not counted)"))

    # ---- rule 1
    route = None
    if all(s in on and s in off for s in SCORED):
        dR = [on[s].R - off[s].R for s in SCORED]
        dE = [on[s].E - off[s].E for s in SCORED]
        rr = mean(dR) >= 1.5 and min(dR) >= 0 and mean(dE) <= 0.5
        er = mean(dE) <= -1.5 and max(dE) <= 0 and mean(dR) >= -0.5
        route = "R" if rr else "E" if er else None
        out(f"\nrule 1 (dev 43/44/100/101): mean dR {mean(dR):+.2f} per seed {dR}; mean dE {mean(dE):+.2f} per seed {dE}; route {route}")
        if not route:
            failed.append("rule1")
    # ---- rule 2
    n_nh = n_st = None
    if all(s in on for s in SCORED):
        bands = {s: (band(nulls['dev'][s], "R"), band(nulls['dev'][s], "E")) for s in SCORED}
        n_nh = sum(noharm(on[s].R, on[s].E, *bands[s]) for s in SCORED)
        n_st = sum(strict(on[s].R, on[s].E, *bands[s]) for s in SCORED)
        out(f"rule 2: no-harm (FLIP reading, v2.1 N2) {n_nh}/4 | literal A1 (report) {n_st}/4")
        if n_nh < 4:
            failed.append(f"rule2 {n_nh}/4")
    # ---- rule 3
    if all(s in t_on for s in SEEDS):
        tR, tE = sum(t_on[s].R for s in SEEDS), sum(t_on[s].E for s in SEEDS)
        lowR = [s for s in SEEDS if t_on[s].R < band(nulls["test2"][s], "R")[0]]
        highE = [s for s in SEEDS if t_on[s].E > band(nulls["test2"][s], "E")[1]]
        res = {"R": tR >= 68 and len(lowR) <= 1 and tE <= 63, "E": tE <= 50 and len(highE) <= 1 and tR >= 62}
        out(f"rule 3 (test2): total R {tR} E {tE}; R below band min on {lowR}; E above band max on {highE}; "
            f"R route {res['R']} (R>=68, E<=63) / E route {res['E']} (E<=50, R>=62)")
        if not (route and res[route]):
            failed.append("rule3")
    # ---- rule 4 + N1
    if all(s in shuf and s in on and s in off for s in SEEDS):
        sR, sE = mean(shuf[s].R - off[s].R for s in SEEDS), mean(shuf[s].E - off[s].E for s in SEEDS)
        aR, aE = mean(on[s].R - off[s].R for s in SEEDS), mean(on[s].E - off[s].E for s in SEEDS)
        res = {"R": sR <= FLOOR_R and aR - sR > FLOOR_R, "E": sE >= -FLOOR_E and sE - aE > FLOOR_E}
        out(f"rule 4 (shuffled, six seeds): shuf mean dR {sR:+.2f} dE {sE:+.2f}; real mean dR {aR:+.2f} dE {aE:+.2f}; "
            f"R route {res['R']} / E route {res['E']}")
        n1 = [k for k, (_, ok) in rule6a(shuf, nulls["dev"], "shuf dev").items() if not ok] + rule6b(shuf, nulls["dev"])
        if n1:
            undefined.append(f"rule4 content control UNDEFINED (N1, shuffled fails 6a/6b: {n1})")
        elif not (route and res[route]):
            failed.append("rule4")
    # ---- rule 5
    g = {s: on[s].gate for s in sorted(on)}
    out(f"rule 5 (A4 gate on ON dev): {g}")
    if any(v is None for v in g.values()):
        undefined.append("rule5 gate undefined (no both-off)")
    if any(v is False for v in g.values()):
        failed.append("rule5")
    # ---- rule 6 engagement
    kinds = {"on": a.branch, "off": "OFF", "ro": "R", "shuf": f"SHUF_{a.branch}"}
    faults = [f"{sp}-{k} s{s}: {b}" for (sp, k), runs in arm.items() for s, r in sorted(runs.items())
              for b in [engagement(r, kinds[k], a.homes, a.shuf_sha)] if b]
    shas = {json.load(open(meta_path(r, a.homes))).get("reader", {}).get("sha256")
            for r in shuf.values() if os.path.exists(meta_path(r, a.homes))}
    if len(shas) > 1:
        faults.append(f"shuffled runs carry {len(shas)} different reader shas")
    out(f"engagement faults: {len(faults)}" + "".join(f"\n  {x}" for x in faults))
    if faults:
        undefined.append("engagement")
    # ---- MX attribution (section 3; long-life LL-R part is not read here)
    if a.branch == "MX":
        ro, t_ro = arm[("dev", "ro")], arm[("test2", "ro")]
        if all(s in on and s in ro for s in SCORED) and all(s in t_on and s in t_ro for s in SEEDS):
            dev_ok = [s for s in SCORED if on[s].R >= ro[s].R + 2 and on[s].E <= ro[s].E + 1]
            mR, mE = mean(t_on[s].R - t_ro[s].R for s in SEEDS), mean(t_on[s].E - t_ro[s].E for s in SEEDS)
            out(f"MX attribution: dev {len(dev_ok)}/4 {dev_ok} (MX R>=RO R+2, E<=RO E+1); test2 mean MX-RO dR {mR:+.2f} dE {mE:+.2f}")
            if len(dev_ok) < 4 or mR < 1.0 or mE > 1.0:
                failed.append("MX attribution")
    # ---- 6a, 6b, 6c
    for sp in ("dev", "test2"):
        for row, (over, ok) in rule6a(arm[(sp, "on")], nulls[sp], sp).items():
            out(f"6a {row}: over bar {over or 'none'} -> {'ok' if ok else 'FAIL'}")
            if not ok:
                failed.append(f"6a {row}")
        loops = rule6b(arm[(sp, "on")], nulls[sp])
        out(f"6b {sp}: " + ("ok" if not loops else "FAIL " + "; ".join(loops)))
        if loops:
            failed.append(f"6b {sp}")
    rises = [f"{sp} s{s} {k}: {getattr(arm[(sp, 'off')][s], k)} -> {getattr(r, k)}"
             for sp in ("dev", "test2") for s, r in sorted(arm[(sp, "on")].items()) if s in arm[(sp, "off")]
             for k in ("abstain", "empty") if getattr(r, k) > getattr(arm[(sp, "off")][s], k)]
    out(f"6c abstain/empty rises (intact, ON over OFF): {len(rises)}" + "".join(f"\n  {x}" for x in rises))
    if stale:
        out("STALE nulls (section 4): " + "; ".join(stale))

    ruling = f"; {len(rises)} abstain/empty rise(s) NEED A WRITTEN RULING" if rises else ""
    if stale:
        label = "VOID (stale nulls: re-run per section 4, recompute bands/floor/bars)"
    elif missing:
        label = f"INCOMPLETE (missing {'; '.join(missing)})"
    elif n_nh == 3 or (n_nh == 4 and not route):
        label = "EXPLORE-KEEP (no flip)"
    elif failed:
        label = "NO-FLIP"
    elif undefined:
        label = "UNDEFINED (no flip)"
    else:
        label = "PENDING-RULING" if rises else "PASS-ON-LIFE_WEEKLY"
    why = (f"; failed: {', '.join(failed)}" if failed else "") + (f"; undefined: {', '.join(undefined)}" if undefined else "")
    line = (f"VERDICT branch {a.branch}: {label}{why}{ruling} "
            f"[weekly, long-life, open_conv guards and blind read NOT checked here]")
    out("\n" + line)
    return dict(label=label, failed=failed, undefined=undefined, rises=rises, line=line)


# ------------------------------------------------------------------ self-check
def md_rows(text, start, stop):
    block = text[text.index(start):text.index(stop)]
    return [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in block.splitlines() if ln.startswith("|")]


def floor(nulls, seeds, k, q=0.95):
    """95th percentile of the mean paired difference over every ordered choice of two different sleep seeds per seed."""
    per = [[getattr(x, k) - getattr(y, k) for x, y in itertools.permutations(nulls[s], 2)] for s in seeds]
    v = sorted(sum(c) / len(c) for c in itertools.product(*per))
    return v[int(q * (len(v) - 1) + 0.5)]


def selfcheck(a):
    dev, t2 = load_nulls("dev"), load_nulls("test2")
    text = open(a.draft).read()
    bad = []

    def span(b):
        return f"{b[0]}..{b[1]}"

    print("SECTION 4 (computed from the null files)")
    draft4 = {int(r[0].split()[0]): r for r in md_rows(text, "| seed | dev R", "**Null-vs-null") if r[0][:1].isdigit()}
    for s in SEEDS:
        d, t = dev[s], t2[s]
        rb, eb = band(d, "R"), band(d, "E")
        got = ["/".join(str(r.R) for r in d), span(rb), "/".join(str(r.E) for r in d), span(eb),
               None, "/".join(str(r.R) for r in t), span(band(t, "R")), "/".join(str(r.E) for r in t), span(band(t, "E"))]
        e_cap = eb[0] - 1
        # "strict pass needs" column, regenerated from the band
        need = (f"R>={rb[1]+1}" if s != 101 else f"R={rb[1]+1}") + (f", E {eb[0]}..{eb[1]}" if eb[0] != eb[1] else f", E {eb[0]}") \
            + f" / E<={e_cap}, R {span(rb)}"
        got[4] = need
        ok = got == draft4[s][1:]
        print(f"  s{s}: " + " | ".join(got) + ("  = draft" if ok else f"  != draft {draft4[s][1:]}"))
        if not ok:
            bad.append(f"sec4 s{s}")
    tot = (sum(t2[s][0].R for s in SEEDS), sum(t2[s][1].R for s in SEEDS), sum(t2[s][0].E for s in SEEDS), sum(t2[s][1].E for s in SEEDS))
    print(f"  test2 null totals R {tot[0]} and {tot[1]}, E {tot[2]} and {tot[3]} (draft 62 and 62, 55 and 63)")
    if tot != (62, 62, 55, 63):
        bad.append("totals")
    fl = [floor(dev, SEEDS, "R"), floor(dev, SEEDS, "E"), floor(dev, SCORED, "R"), floor(dev, SCORED, "E")]
    print(f"  noise floor: six seeds dR {fl[0]:.2f} dE {fl[1]:.2f}; 43/44/100/101 dR {fl[2]:.2f} dE {fl[3]:.2f} (draft 0.83 1.33 1.25 1.25)")
    if [round(x, 2) for x in fl] != [0.83, 1.33, 1.25, 1.25]:
        bad.append("floor")

    print("SECTION 6a (largest null count per seed)")
    draft6 = {r[0]: [int(x) for x in r[1:]] for r in md_rows(text, "| set | s42", "Known risk") if r[0].startswith(("dev", "test2"))}
    for name, n in (("dev", dev), ("test2", t2)):
        for row in ("intact", "lived"):
            key = f"{name} {row} (of {30 if row == 'intact' else 19})"
            got = [bar(n[s], "broken", row) for s in SEEDS]
            ok = got == draft6[key]
            print(f"  {key}: {got}" + ("  = draft" if ok else f"  != draft {draft6[key]}"))
            if not ok:
                bad.append(f"6a {key}")
    print("SECTION 6b (looping replies in the null files, all arms and lived)")
    for name, n in (("dev", dev), ("test2", t2)):
        runs = [r for s in SEEDS for r in n[s]]
        print(f"  {name} {len(runs)} files: one-word x4 {sum(r.l1 for r in runs)}, two-word x3 {sum(r.l2 for r in runs)} (draft 0, 0)")
        if any(r.l1 or r.l2 for r in runs):
            bad.append(f"6b {name}")
    loops_ok = loop1("Pixel Pixel, pixel! Pixel.") and not loop1("Pixel Pixel Pixel") and loop2("my cat my cat my cat") and not loop2("my cat my cat")
    print(f"  detector unit check: {loops_ok}")
    if not loops_ok:
        bad.append("loop detector")
    en = [t2[101][i].sub["E_never"] for i in (0, 1)]
    print(f"  N3: test2 seed 101 E_never {en} (draft 2 of 3)")
    if en != [2, 2]:
        bad.append("N3")
    print("REPRODUCTION: " + ("ALL MATCH" if not bad else f"MISMATCH {bad}"))

    print("\nNULL-VS-NULL (OFF = ss=seed nulls; fake ON/shuffled = other sleep seeds; RO for MX = ss1)")
    cases = [("R", 1, 2), ("R", 2, 1), ("MX", 1, 2), ("MX", 2, 1)]
    for i, (branch, on_i, sh_i) in enumerate(cases):
        ns = argparse.Namespace(branch=branch, homes=a.homes, shuf_sha=None,
                                dev_on=[null_paths("dev", s)[on_i] for s in SEEDS],
                                dev_off=[null_paths("dev", s)[0] for s in SEEDS],
                                dev_shuf=[null_paths("dev", s)[sh_i] for s in SEEDS],
                                dev_ro=[null_paths("dev", s)[1] for s in SEEDS] if branch == "MX" else [],
                                test2_on=[null_paths("test2", s)[1] for s in SEEDS],
                                test2_off=[null_paths("test2", s)[0] for s in SEEDS],
                                test2_ro=[null_paths("test2", s)[1] for s in SEEDS] if branch == "MX" else [])
        buf = []
        res = evaluate(ns, out=buf.append)
        print(f"-- case {i+1}: branch {branch}, dev ON = null index {on_i}")
        if i == 0:
            print("\n".join(x for x in "\n".join(buf).splitlines() if not x.startswith(("  dev-", "  test2-", "VERDICT"))))
        else:
            print("  " + "; ".join(x for x in "\n".join(buf).splitlines() if x.startswith(("rule 1", "rule 2", "rule 3", "rule 4"))))
        print(f"  {res['line']}")
        # engagement/gate are UNDEFINED on nulls, so 'no flip' must already follow from the outcome rules
        if not {"rule1", "rule2 0/4", "rule3", "rule4"} <= set(res["failed"]) and not any("UNDEFINED" in u for u in res["undefined"]):
            bad.append(f"null-vs-null case {i+1}")

    print("\nLEAVE-ONE-OUT (extra, not a draft rule): ON = one dev null, band = the other two; per-seed no-harm pass share")
    p = {}
    for s in SEEDS:
        hit = []
        for k in range(3):
            rest = [r for j, r in enumerate(dev[s]) if j != k]
            hit.append(noharm(dev[s][k].R, dev[s][k].E, band(rest, "R"), band(rest, "E")))
        p[s] = sum(hit) / 3
    p4 = 1.0
    for s in SCORED:
        p4 *= p[s]
    print("  " + " ".join(f"s{s} {p[s]:.2f}" for s in SEEDS) + f"; P(4/4 on scored seeds by chance) {p4:.4f}")
    print("\nSELFCHECK: " + ("OK" if not bad else f"FAILED {bad}"))
    return not bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--draft", default="_scratch_mw/FLIP_PREREG_DRAFT.md")
    ap.add_argument("--branch", choices=("R", "MX"), default="R")
    for f in ("dev-on", "dev-off", "dev-shuf", "dev-ro", "test2-on", "test2-off", "test2-ro"):
        ap.add_argument("--" + f, nargs="*", default=[])
    ap.add_argument("--shuf-sha", default="f73809c67034bb7c2c2ae059e145b0b189b4fb638b4da3dd8eeb389c2748fb25", help="sha256 of the shuffled reader file")
    ap.add_argument("--homes", default="brain_data/_mw_{stem}")
    a = ap.parse_args()
    if a.selfcheck:
        sys.exit(0 if selfcheck(a) else 1)
    evaluate(a)


if __name__ == "__main__":
    main()
