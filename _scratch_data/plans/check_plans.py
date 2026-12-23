"""Check life plans (_scratch_data/plans/L-*.md) against LIFE_SPEC quotas and cross-life disjointness.
Pure text parsing, no model. Usage: python3 -I check_plans.py [plan.md ...] (default: all L-*.md here)."""
import glob, json, os, re, sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
WD = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MODES = dict(pl="plain", pa="passing", st="story", re="retell", co="correction", up="update", rl="relearn")


def rows(sec):
    out = []
    for ln in sec.splitlines():
        if ln.startswith("|") and not re.match(r"^\|\s*-", ln):
            c = [x.strip() for x in ln.strip().strip("|").split("|")]
            out.append(c)
    return out[1:]  # drop header


def sections(txt):
    s = {}
    for m in re.finditer(r"^## (.+?)\n(.*?)(?=^## |\Z)", txt, re.S | re.M):
        s[m.group(1).strip().lower()] = m.group(2)
    return s


def rng(s):
    out = []
    for part in re.split(r"[,\s]+", s.strip()):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def parse(path):
    txt = open(path).read()
    S = sections(txt)
    cal = S["calendar"]
    n = int(re.search(r"n_days:\s*(\d+)", cal).group(1))
    start = re.search(r"start:\s*(\w+)", cal).group(1)
    cps = [int(x) for x in re.search(r"checkpoints:\s*([\d,\s]+)", cal).group(1).replace(" ", "").split(",") if x]
    skipped = rng(re.search(r"skipped:\s*([\d,\s-]+)", cal).group(1))
    sess = {}
    for c in rows(cal):
        sess[int(c[0])] = dict(wd=c[1], time=c[2], turns=int(c[3]), mood=c[4] if len(c) > 4 else "")
    cast = {}
    for c in rows(S["cast"]):
        cast[c[0]] = dict(name=c[1], kind=c[2], rel=c[3], dup=c[4])
    facts = {}
    for c in rows(S["facts"]):
        fid, fr, val, keys, kind, sal, lvl, sup, told = c[:9]
        tl = []
        for t in told.split():
            m = re.match(r"(\d+)([a-z]{2})(!?)$", t)
            if not m:
                raise SystemExit("%s: bad telling %r in %s" % (path, t, fid))
            tl.append((int(m.group(1)), MODES[m.group(2)], bool(m.group(3))))
        ks = [k.strip() for k in keys.split(",") if k.strip()]
        facts[fid] = dict(ent=fr.split(".")[0], rel=fr, val=val, keys=[k.rstrip("*").lower() for k in ks],
                          common={k.rstrip("*").lower() for k in ks if k.endswith("*")}, kind=kind, sal=sal, lvl=lvl,
                          sup=None if sup in ("-", "") else sup, told=tl)
    probes = {}
    for c in rows(S["probes"]):
        pid, ty, sub, fct, place, win, diff, other = c[:8]
        route = c[8] if len(c) > 8 else ""
        p = dict(type=ty, sub=sub, facts=[] if fct in ("-", "") else [x.strip() for x in fct.split(",")],
                 place=place, diff=int(diff), other=other, route=route)
        if place == "IL":
            d = int(win.lstrip("d")); p.update(e=d, l=d)
        else:
            a, b = win.split("-"); p.update(e=int(a), l=int(b))
        probes[pid] = p
    sav = [dict(id=c[0], A=c[1], B=c[2], day=int(c[3]), probes=[x.strip() for x in c[4].split(",")]) for c in rows(S["savings pairs"])]
    split = re.search(r"\(split (\w+)\)", txt).group(1)
    lid = re.search(r"^# (L-\w+-\d+)", txt, re.M).group(1)
    return dict(path=path, id=lid, split=split, n=n, start=start, cps=cps, skipped=skipped, sess=sess, cast=cast,
                facts=facts, probes=probes, sav=sav, txt=txt)


def check(L):
    E, W, ST = [], [], {}
    n, sess = L["n"], L["sess"]
    days = sorted(sess)
    if not 28 <= n <= 42: E.append("n_days %d" % n)
    if set(days) | set(L["skipped"]) != set(range(1, n + 1)) or set(days) & set(L["skipped"]):
        E.append("sessions+skipped do not tile 1..n: missing %s overlap %s" % (sorted(set(range(1, n + 1)) - set(days) - set(L["skipped"])), sorted(set(days) & set(L["skipped"]))))
    for d, s in sess.items():
        if s["wd"] != WD[(WD.index(L["start"]) + d - 1) % 7]: E.append("day %d weekday %s" % (d, s["wd"]))
    sk = sorted(L["skipped"]); runs, cur = [], []
    for d in sk:
        if cur and d == cur[-1] + 1: cur.append(d)
        else:
            if cur: runs.append(cur)
            cur = [d]
    if cur: runs.append(cur)
    if not 20 <= len(days) <= 32: E.append("sessions %d" % len(days))
    if not 6 <= len(sk) <= 12: E.append("skipped %d" % len(sk))
    if not any(4 <= len(r) <= 7 for r in runs): E.append("no 4-7 gap")
    if sum(1 for r in runs if len(r) == 1) < 2: E.append("<2 single skips")
    lens = [s["turns"] for s in sess.values()]
    tot = sum(lens)
    if not 190 <= tot <= 290: E.append("turns %d (aim 190..290)" % tot)
    sh, me, lo = sum(x <= 5 for x in lens), sum(6 <= x <= 11 for x in lens), sum(x >= 12 for x in lens)
    if not (0.3 <= sh / len(lens) <= 0.5 and 0.3 <= me / len(lens) <= 0.5 and 0.1 <= lo / len(lens) <= 0.3):
        E.append("length mix short %d med %d long %d" % (sh, me, lo))
    if sum(x <= 3 for x in lens) < 2: E.append("<2 sessions of 2-3 turns")
    for c in L["cps"]:
        if c not in sess: E.append("checkpoint %d not a session" % c)
    if 7 not in L["cps"] or 14 not in L["cps"] or L["cps"][-1] != days[-1]: E.append("checkpoints need 7, 14 and the last day")
    ST.update(sessions=len(days), skipped=len(sk), runs=[len(r) for r in runs], turns=tot, mix=(sh, me, lo))
    # cast
    if not 14 <= len(L["cast"]) <= 22: E.append("cast %d" % len(L["cast"]))
    pairs = set()
    for cid, c in L["cast"].items():
        if c["dup"] in ("-", ""):
            continue
        for part in c["dup"].split(";"):
            k, other = part.strip().split(":")
            if other not in L["cast"]: E.append("dup partner %s unknown" % other)
            pairs.add((k, tuple(sorted((cid, other)))))
    ST["dup_pairs"] = dict(Counter(k for k, _ in pairs))
    if len(pairs) < 4: E.append("dup pairs < 4")
    # facts
    F = L["facts"]; tell = []
    perday = Counter()
    for fid, f in F.items():
        if f["ent"] not in L["cast"]: E.append("%s entity %s not in cast" % (fid, f["ent"]))
        ds = [t[0] for t in f["told"]]
        if ds != sorted(ds): E.append("%s told out of order" % fid)
        if len(set(ds)) != len(ds): E.append("%s told twice on one day" % fid)
        for d, m, g in f["told"]:
            if d not in sess: E.append("%s told on non-session day %d" % (fid, d))
            tell.append((fid, d, m, g)); perday[d] += 1
        if f["sup"]:
            if f["sup"] not in F: E.append("%s sup unknown" % fid)
            elif not any(m in ("update", "correction") for _, m, _ in f["told"]): W.append("%s supersedes but has no up/co telling" % fid)
            else:
                sd = min(d for d, m, _ in f["told"] if m in ("update", "correction"))
                F[f["sup"]]["sday"] = sd
                if any(d >= sd for d, _, _ in F[f["sup"]]["told"]) : E.append("%s told on/after it is superseded" % f["sup"])
        if f["told"] and f["told"][0][1] == "retell": E.append("%s first telling is retell" % fid)
    for d in perday:
        if d in sess and perday[d] > 0.85 * sess[d]["turns"] + 1: E.append("day %d: %d tellings in %d turns" % (d, perday[d], sess[d]["turns"]))
    ratio = len(tell) / tot
    md = Counter(m for _, _, m, _ in tell); N = len(tell)
    ST.update(facts=len(F), tellings=N, tell_per_turn=round(ratio, 2), modes=dict(md))
    if len(F) < 60: E.append("facts %d < 60" % len(F))
    if md["plain"] / N > 0.17: E.append("plain %.2f" % (md["plain"] / N))
    if md["passing"] / N < 0.27: E.append("passing %.2f" % (md["passing"] / N))
    if md["story"] / N < 0.22: E.append("story %.2f" % (md["story"] / N))
    nret = sum(2 <= len(f["told"]) <= 4 for f in F.values())
    if nret < 16: E.append("told 2-4 times: %d" % nret)
    if any(len(f["told"]) > 4 for f in F.values()): W.append("told >4: %s" % [k for k, f in F.items() if len(f["told"]) > 4])
    nco = len({fid for fid, _, m, _ in tell if m == "correction"})
    if not 1 <= nco <= 2: E.append("corrections %d" % nco)
    if not 6 <= md["update"] <= 10: E.append("update tellings %d" % md["update"])
    if md["relearn"] != 4: E.append("relearn %d" % md["relearn"])
    g = sum(1 for t in tell if t[3])
    if g / N > 0.05 or g < 2: E.append("gate stress %d" % g)
    ST["use_total"] = dict(Counter("high" if len(f["told"]) >= 3 else "mid" if len(f["told"]) == 2 else "low" for f in F.values()))
    ST["salience"] = dict(Counter(f["sal"] for f in F.values()))
    for d in range(1, n + 1):
        pass
    # keys
    kk = [(fid, k) for fid, f in F.items() for k in f["keys"]]
    for i in range(len(kk)):
        for j in range(i + 1, len(kk)):
            (a, ka), (b, kb) = kk[i], kk[j]
            if a == b: continue
            chain = F[a]["sup"] == b or F[b]["sup"] == a
            if (ka == kb or ka.startswith(kb) or kb.startswith(ka)) and not chain:
                E.append("key clash %r %s / %r %s" % (ka, a, kb, b))
    # probes
    P = L["probes"]; NP = len(P)
    if not 70 <= NP <= 110: E.append("probes %d" % NP)
    ty = Counter(p["type"] for p in P.values())
    shares = dict(direct=(0.15, 0.20), reworded=(0.20, 0.25), update=(0.15, 0.17), dup=(0.12, 0.15), never=(0.12, 0.15), open=(0.10, 0.15))
    for t, (a, b) in shares.items():
        if not a - 0.005 <= ty[t] / NP <= b + 0.02: E.append("type %s %.3f" % (t, ty[t] / NP))
    il = [k for k, p in P.items() if p["place"] == "IL"]
    if not 0.30 <= len(il) / NP <= 0.40: E.append("in-life share %.2f" % (len(il) / NP))
    asks_before = defaultdict(int)
    R = []
    hist = 0
    for pid, p in sorted(P.items(), key=lambda kv: kv[1]["e"]):
        for fid in p["facts"]:
            if fid not in F: E.append("%s fact %s unknown" % (pid, fid)); continue
        fs = [F[x] for x in p["facts"] if x in F]
        if p["type"] in ("direct", "reworded", "update", "dup") and not fs: E.append("%s no fact" % pid)
        if p["place"] == "IL":
            if p["e"] not in sess: E.append("%s IL day %d not a session" % (pid, p["e"]))
            for f in fs:
                if any(d == p["e"] for d, _, _ in f["told"]): E.append("%s asked same day as telling" % pid)
        else:
            if not any(p["e"] <= c <= p["l"] for c in L["cps"]): E.append("%s no checkpoint in window" % pid)
        if p["l"] < p["e"]: E.append("%s latest<earliest" % pid)
        for f in fs:
            if p["e"] <= min(d for d, _, _ in f["told"]): E.append("%s earliest %d not after first telling" % (pid, p["e"]))
        if p["type"] in ("direct", "reworded", "dup") and fs and fs[0].get("sday") and p["l"] >= fs[0]["sday"]:
            E.append("%s window reaches supersession day %d" % (pid, fs[0]["sday"]))
        if p["type"] == "update":
            if p["sub"] == "history":
                hist += 1
                if not fs or not fs[0].get("sday") or p["e"] < fs[0]["sday"]: E.append("%s history probe not on a superseded fact after supersession" % pid)
            elif not fs or not fs[0]["sup"]: E.append("%s update probe on a fact without sup" % pid)
            elif p["e"] < fs[0]["told"][0][0] + 1: E.append("%s update before new value" % pid)
        if p["type"] == "dup" and "forbid:" not in p["other"]: E.append("%s dup without forbid" % pid)
        if p["type"] == "dup":
            for x in re.findall(r"forbid:([\w,]+)", p["other"])[0].split(","):
                if x not in F: E.append("%s forbid fact %s unknown" % (pid, x))
        if p["type"] == "open" and p["sub"] not in ("self", "relevant", "plain"): E.append("%s open subtype" % pid)
        if p["type"] == "open" and p["sub"] == "relevant" and "rel:" not in p["other"]: E.append("%s relevant open w/o rel" % pid)
        if p["type"] in ("direct", "reworded", "update", "dup") and fs:
            f = fs[0]
            prev = [d for d, _, _ in f["told"] if d < p["e"]]
            p["gap"] = p["e"] - max(prev) if prev else None
            nt = len(prev); na = asks_before[p["facts"][0]]
            p["use"] = "high" if (nt >= 3 or na >= 2) else ("low" if nt <= 1 and na == 0 else "mid")
            R.append(p)
        if p["place"] == "IL":
            for x in p["facts"]: asks_before[x] += 1
    gaps = [p["gap"] for p in R if p.get("gap") is not None]
    g13 = sum(1 <= x <= 3 for x in gaps); g720 = sum(7 <= x <= 20 for x in gaps); g21 = sum(x >= 21 for x in gaps)
    ST.update(probes=NP, types=dict(ty), in_life=len(il), history=hist, gaps=(g13, g720, g21, len(R)),
              use=dict(Counter(p["use"] for p in R)))
    if g13 < 0.22 * len(R): E.append("gap 1-3 %d/%d" % (g13, len(R)))
    if g720 < 0.32 * len(R): E.append("gap 7-20 %d/%d" % (g720, len(R)))
    if g21 < 0.17 * len(R): E.append("gap 21+ %d/%d" % (g21, len(R)))
    if not 3 <= hist <= 5: E.append("history probes %d" % hist)
    dif = Counter(p["diff"] for p in P.values())
    ST["difficulty"] = [dif[i] for i in range(1, 6)]
    for i in range(1, 6):
        if dif[i] < 0.11 * NP: E.append("difficulty %d: %d" % (i, dif[i]))
    # il asks per day
    ild = Counter(P[k]["e"] for k in il)
    for d, c in ild.items():
        if c > max(3, sess[d]["turns"] // 3): E.append("day %d: %d asks in %d turns" % (d, c, sess[d]["turns"]))
    # savings
    if len(L["sav"]) != 4: E.append("savings %d" % len(L["sav"]))
    last = L["cps"][-1]
    for s in L["sav"]:
        A, B = F.get(s["A"]), F.get(s["B"])
        if not A or not B: E.append("savings %s facts" % s["id"]); continue
        wk1 = [t for t in A["told"] if t[0] <= 7]
        if len(A["told"]) != 2 or len(wk1) != 1 or A["told"][1][1] != "relearn" or A["told"][1][0] != s["day"]:
            E.append("savings %s: A must be told once in d1-7 then relearn on day %d" % (s["id"], s["day"]))
        if len(B["told"]) != 1 or B["told"][0][0] != s["day"]: E.append("savings %s: B must be told once, on day %d" % (s["id"], s["day"]))
        if not 21 <= s["day"] <= last - 3: E.append("savings %s relearn day %d" % (s["id"], s["day"]))
        a14, af, bf = (P.get(x) for x in s["probes"])
        if not (a14 and a14["facts"] == [s["A"]] and a14["place"] == "CP" and a14["e"] <= 14 <= a14["l"] < s["day"]): E.append("savings %s A@14" % s["id"])
        if not (af and af["facts"] == [s["A"]] and af["e"] == af["l"] == last): E.append("savings %s A final" % s["id"])
        if not (bf and bf["facts"] == [s["B"]] and bf["e"] == bf["l"] == last): E.append("savings %s B final" % s["id"])
    return E, W, ST


def vocab_names(L):
    names = {c["name"] for c in L["cast"].values()}
    caps = set(re.findall(r"\b[A-Z][a-z]{2,}(?:'s)?\b", L["txt"]))
    return names, {c.replace("'s", "") for c in caps}


def main():
    paths = sys.argv[1:] or sorted(glob.glob(os.path.join(HERE, "L-*.md")))
    lives = [parse(p) for p in paths]
    bad = 0
    for L in lives:
        E, W, ST = check(L)
        bad += len(E)
        print("==", L["id"], "errors", len(E)); print("  ", json.dumps(ST))
        for e in E: print("   E", e)
        for w in W: print("   W", w)
    # cross-life: keys and capitalised words
    reg = json.load(open(os.path.join(HERE, "..", "lives", "registry.json")))
    oldkeys = {k.lower() for s in reg.values() for r in s.values() for k in r.get("keys_noncommon", [])}
    oldnames = {w for s in reg.values() for r in s.values() for nm in r["names"] for w in re.findall(r"[A-Z][a-z]+", nm)}
    banktxt = ""
    for b in glob.glob(os.path.join(ROOT, "brain", "eval", "*bank*.py")) + [os.path.join(ROOT, "brain", "eval", "weekly.py")]:
        banktxt += open(b).read()
    bankcaps = set(re.findall(r"\b[A-Z][a-z]{2,}\b", banktxt))
    bankkeys = set()
    for m in re.finditer(r"\(((?:\"[^\"]+\",\s*)+\"?[^\"]*\"?)\)", banktxt):
        bankkeys |= {x.lower() for x in re.findall(r"\"([^\"]+)\"", m.group(1)) if len(x) >= 4 and " " not in x[:3]}
    spec = open(os.path.join(HERE, "..", "LIFE_SPEC.md")).read()
    speccaps = set(re.findall(r"\b[A-Z][a-z]{2,}\b", spec))
    STOPCAPS = set("""Dan Nova The Mon Tue Wed Thu Fri Sat Sun Monday Tuesday Wednesday Thursday Friday Saturday Sunday
    Road Street Lane Irish Welsh Scottish Park Hill North South East West New Old Little Big Green Great Grand English House Theatre Market Centre Hotel Club Show Museum City Bridge Mrs Stand Court River General Fridays Thursdays Tuesdays Wednesdays Mondays Saturdays Sundays January February March April May June July August September October November December Week Day Christmas Easter""".split())
    keysets = {L["id"]: {k for f in L["facts"].values() for k in f["keys"] if k not in f["common"]} for L in lives}
    capsets = {}
    for L in lives:
        nm, caps = vocab_names(L)
        vals = " ".join(f["val"] for f in L["facts"].values())
        capsets[L["id"]] = ({w for n_ in nm for w in re.findall(r"[A-Z][a-z]+", n_)} | set(re.findall(r"[A-Z][a-z]{2,}", vals))) - STOPCAPS
        ks = keysets[L["id"]]
        for k in sorted(ks & oldkeys): print("X", L["id"], "key shared with pilots:", k); bad += 1
        for k in sorted(ks):
            if k in bankkeys or any(b.startswith(k) or k.startswith(b) for b in bankkeys if len(b) >= 5 and len(k) >= 5):
                print("X", L["id"], "key near a bank key:", k, [b for b in bankkeys if b.startswith(k) or k.startswith(b)][:3]); bad += 1
        for w in sorted(capsets[L["id"]] & (oldnames | bankcaps | speccaps)):
            print("X", L["id"], "cast name word in pilots/banks/spec:", w); bad += 1
    ids = [L["id"] for L in lives]
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            sk = sorted(keysets[a] & keysets[b]); sc = sorted(capsets[a] & capsets[b])
            if sk: print("X keys shared", a, b, sk); bad += 1
            if sc: print("X names shared", a, b, sc); bad += 1
    print("TOTAL problems:", bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
