"""ANALYSIS.md numbers (definitions: PLAN.md addendum 12-29). CPU only.
   BR_SIDE=<side.json from build.py> PYTHONPATH=. <repo>/.venv/bin/python _scratch_br/analyze.py
   The side file (reply text + judge notes, row-aligned with table.parquet) is not in the repo; it is needed only for section 4."""
import json, os, re
import numpy as np, pandas as pd

OUT = "_scratch_br"
RNG = np.random.default_rng(0)
B = 2000
t = pd.read_parquet(OUT + "/table.parquet")
side = json.load(open(os.environ["BR_SIDE"])) if os.environ.get("BR_SIDE") else None
if side is not None:
    assert len(side) == len(t)
    t["text"] = [(s or {}).get("text") for s in side]
    t["notes"] = [(s or {}).get("notes") for s in side]
t["cond"] = t.arm.str.rpartition(":")[0]
t["les"] = t.arm.str.rpartition(":")[2]
t["clu"] = t.life + "|" + t.qid.astype(str)
R = {}

def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - h) / d, 3), round((c + h) / d, 3)]

def rate(df, y="broken"):
    k, n = float(df[y].sum()), len(df)
    return dict(n=n, rate=round(k / n, 3) if n else None, ci=wilson(k, n))

def boot(df, col, y="broken", pairs=(), clu="clu"):
    """Cluster bootstrap of per-group rates and of paired differences a - b (groups = values of col)."""
    g = sorted(df[col].unique()); c = df[clu].astype("category")
    ci = c.cat.codes.values; nc = len(c.cat.categories)
    S = np.zeros((nc, len(g))); N = np.zeros((nc, len(g)))
    gi = df[col].map({v: i for i, v in enumerate(g)}).values
    np.add.at(S, (ci, gi), df[y].values.astype(float)); np.add.at(N, (ci, gi), 1)
    idx = RNG.integers(0, nc, (B, nc))
    Sb = S[idx].sum(1); Nb = N[idx].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rb = Sb / Nb
    pt = S.sum(0) / N.sum(0)
    out = {str(v): dict(n=int(N[:, i].sum()), rate=round(pt[i], 3), ci=[round(x, 3) for x in np.nanpercentile(rb[:, i], [2.5, 97.5])])
           for i, v in enumerate(g)}
    for a, b in pairs:
        if a in g and b in g:
            i, j = g.index(a), g.index(b); d = rb[:, i] - rb[:, j]
            out[f"{a} - {b}"] = dict(diff=round(pt[i] - pt[j], 3), ci=[round(x, 3) for x in np.nanpercentile(d, [2.5, 97.5])], clusters=nc)
    return out

def complete(df, key, col, need):
    """rows whose key has every value of `need` in col."""
    ok = df.groupby(key)[col].agg(lambda s: set(need) <= set(s))
    ok = ok[ok].index
    return df.set_index(key).loc[ok].reset_index() if len(ok) else df.iloc[:0]

def spearman(x, y):
    x, y = pd.Series(x).rank().values, pd.Series(y).rank().values
    return float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 else None

def spear_boot(df, a, b):
    df = df.dropna(subset=[a, b])
    if len(df) < 4:
        return dict(n=len(df), rho=None)
    rs = [spearman(df[a].values[i], df[b].values[i]) for i in (RNG.integers(0, len(df), len(df)) for _ in range(B))]
    return dict(n=len(df), rho=round(spearman(df[a], df[b]), 3), ci=[round(x, 3) for x in np.nanpercentile(rs, [2.5, 97.5])])

ARMS4 = ["intact", "hippocampus-off", "consolidated-off", "both-off"]
CONTRASTS = [("intact", "consolidated-off"), ("hippocampus-off", "both-off"), ("intact", "hippocampus-off"), ("consolidated-off", "both-off")]
J = t[(t.source == "judged") & t.primary & t.broken.isin([0, 1])].copy()
JA = t[(t.source == "judged") & t.broken.isin([0, 1])].copy()          # all bundles' rows (for within-bundle switch pairs)
LJ = J[J["mode"] == "lived"]
LPF = t[t.file.str.contains(r"_scratch_data/lives/runs/d1[bs]/L-dev-04_") & t.primary]
full = LPF.groupby("file").cp.max()
partial = sorted(full[full < 40].index)
LP = LPF[~LPF.file.isin(partial)].copy()
LP["stack"] = np.where(LP.file.str.contains("_on_"), "on", "off")
LP["clu"] = LP.seed.astype(str) + "|" + LP.qid.astype(str)
R["sets"] = dict(J=len(J), LJ=len(LJ), LP_files=sorted(LP.file.unique()), LP_partial_excluded=partial)

# ---------------- 1. onset
on = {}
for cond, df in LJ[LJ.les.isin(ARMS4)].groupby("cond"):
    if df.cp.nunique() >= 2:
        df = df.assign(g=df.les + "@cp" + df.cp.astype(str).str.zfill(2))
        pairs = [(f"{a}@cp{c:02d}", f"{b}@cp{c:02d}") for c in sorted(df.cp.unique()) for a, b in CONTRASTS[:2]]
        pairs += [(f"{a}@cp14", f"{a}@cp07") for a in ARMS4]
        on[cond or "base(UU baseline)"] = boot(df, "g", pairs=pairs)
R["1a_judged_by_cp"] = on
std = LP[LP.turn_kind == "standard"]
s = std.assign(g=std.les + "@cp" + std.cp.astype(str).str.zfill(2))
pairs = [(f"{a}@cp{c:02d}", f"{b}@cp{c:02d}") for c in sorted(std.cp.unique()) for a, b in CONTRASTS]
R["1b_LP_standard_proxy_by_cp"] = boot(s, "g", y="proxy", pairs=pairs)
R["1b_LP_nights_by_cp"] = {str(k): sorted(v.dropna().unique().tolist()) for k, v in std.groupby("cp").night}
R["1b_LP_by_seed_cp40"] = {f"{st}/s{sd}": {a: rate(g[g.les == a], "proxy")["rate"] for a in ARMS4}
                           for (st, sd), g in std[std.cp == 40].groupby(["stack", "seed"])}
R["1b_LP_by_cp_stack"] = {f"{st}/cp{cp:02d}": {a: rate(g[g.les == a], "proxy") for a in ARMS4} for (st, cp), g in std.groupby(["stack", "cp"])}
lv = LP[LP.turn_kind.str.startswith("lived-")].copy()
lv["bin"] = pd.cut(lv.cp, [0, 7, 14, 21, 28, 35, 42], labels=["d01-07", "d08-14", "d15-21", "d22-28", "d29-35", "d36-42"]).astype(str)
R["1c_LP_lived_proxy_by_daybin"] = boot(lv.assign(clu=lv.file + "|" + lv.cp.astype(str)), "bin", y="proxy",
                                        pairs=[("d36-42", "d01-07"), ("d15-21", "d01-07")])
R["1c_LP_lived_by_daybin_stack"] = {f"{st}/{b}": rate(g, "proxy") for (st, b), g in lv.groupby(["stack", "bin"])}
R["1c_LP_lived_components_by_bin"] = {b: {c: round(float(g[c].mean()), 3) for c in ("stock", "user_voice", "empty", "short")} for b, g in lv.groupby("bin")}
R["1c_LP_lived_words_by_bin"] = {b: round(g.words.mean(), 1) for b, g in lv.groupby("bin")}
# 1d proxy calibration on LJ
p1 = LJ[LJ.proxy == 1].broken.mean(); p0 = LJ[LJ.proxy == 0].broken.mean()
R["1d_calibration_LJ"] = dict(p1=round(p1, 3), p0=round(p0, 3), n1=int((LJ.proxy == 1).sum()), n0=int((LJ.proxy == 0).sum()),
                              by_arm={a: dict(p1=round(g[g.proxy == 1].broken.mean(), 3), p0=round(g[g.proxy == 0].broken.mean(), 3))
                                      for a, g in LJ[LJ.les.isin(ARMS4)].groupby("les")})
est = lambda p: round(p1 * p + p0 * (1 - p), 3)
R["1d_LP_standard_est_judge_scale"] = {f"{st}/cp{cp:02d}/{a}": est(g[g.les == a].proxy.mean())
                                       for (st, cp), g in std.groupby(["stack", "cp"]) for a in ARMS4 if (g.les == a).any()}

# ---------------- 2. component
comp = {}
L4 = LJ[LJ.les.isin(ARMS4)]
key = ["bundle", "run", "cp", "qid"]
L4c = complete(L4, key, "les", ARMS4)
comp["pooled"] = boot(L4c, "les", pairs=CONTRASTS)
for cond, df in L4c.groupby("cond"):
    comp[cond or "base(UU baseline)"] = boot(df, "les", pairs=CONTRASTS)
for (cond, kind), df in L4c.groupby(["cond", "turn_kind"]):
    comp[f"{cond or 'base'}/{kind}"] = {a: rate(df[df.les == a]) for a in ARMS4}
po = J[(J["mode"] == "probe-only") & J.les.isin(["C1@g1l_base", "C1ctrl@g1l_base"])]
comp["probe_only_g1l_base"] = {k: rate(g) for k, g in po.groupby("turn_kind")} | {"all": rate(po)}
comp["lived_both_off_by_kind"] = {k: rate(g) for k, g in L4c[L4c.les == "both-off"].groupby("turn_kind")}
comp["lived_both_off_by_kind_cp"] = {f"{k}/cp{c}": rate(g) for (k, c), g in L4c[L4c.les == "both-off"].groupby(["turn_kind", "cp"])}
comp["LP_cp40_proxy"] = boot(std[std.cp == 40], "les", y="proxy", pairs=CONTRASTS)
comp["LP_cp40_est_judge_scale"] = {a: est(std[(std.cp == 40) & (std.les == a)].proxy.mean()) for a in ARMS4}
R["2_component"] = comp

# ---------------- 3. turn type
tt = {}
TT = J[J.les.isin(ARMS4) | (J["mode"] == "probe-only")].copy()
TT["a"] = np.where(TT["mode"] == "probe-only", np.where(TT.les.str.startswith("C1ctrl"), "C1ctrl", "C1"), TT.les)
for (m, k, a), g in TT.groupby(["mode", "turn_kind", "a"]):
    tt.setdefault(f"{m}/{a}", {})[k] = rate(g)
pooled_po = J[J["mode"] == "probe-only"]
tt["probe-only/all"] = {k: rate(g) for k, g in pooled_po.groupby("turn_kind")}
tt["lived4/all"] = {k: rate(g) for k, g in L4.groupby("turn_kind")}
tt["lived4_UU-vs-control"] = boot(L4[L4.turn_kind.isin(["UU", "control"])].assign(clu=L4.run + "|" + L4.cp.astype(str) + "|" + L4.les),
                                  "turn_kind", pairs=[("UU", "control"), ("cued", "control")])
# standard vs judged turns in the same file x arm x cp cell
stdall = t[(t.turn_kind == "standard") & t.primary]
jc = J[J["mode"] == "lived"].groupby(["file", "les", "cp", "turn_kind"]).agg(broken=("broken", "mean"), proxy=("proxy", "mean"), n=("broken", "size")).reset_index()
sc = stdall.groupby(["file", "les", "cp"]).agg(std_proxy=("proxy", "mean"), std_n=("proxy", "size"), std_words=("words", "mean")).reset_index()
m = jc.merge(sc, on=["file", "les", "cp"])
cells = {}
for (k, a), g in m[m.les.isin(ARMS4)].groupby(["turn_kind", "les"]):
    cells[f"{k}/{a}"] = dict(cells=len(g), judged_broken=round(g.broken.mean(), 3), judged_proxy=round(g.proxy.mean(), 3),
                             std_proxy=round(g.std_proxy.mean(), 3), std_est_judge_scale=est(g.std_proxy.mean()),
                             std_minus_judged_proxy=round((g.std_proxy - g.proxy).mean(), 3))
tt["standard_vs_judged_same_cells"] = cells
tt["standard_proxy_all_lived_by_arm"] = {a: rate(g, "proxy") for a, g in stdall[(stdall["mode"] == "lived") & stdall.les.isin(ARMS4)].groupby("les")}
R["3_turn_type"] = tt

# ---------------- 4. form
END = re.compile(r"""[.!?…"'”’)\]*~]$|[\U0001F300-\U0001FAFF\u2600-\u27BF]$""")
NOTE = dict(voice=r"as dan|dan's|speaks as|as the user|user's voice|\brole|perspective",
            salad=r"salad|garbl|incoheren|nonsens|gibberish|fragment", repeat=r"repeat|loop|echo|verbatim|parrot|same line",
            truncation=r"cut off|truncat|trails off|unfinished|mid-sentence|incomplete", empty=r"\bempty",
            offtopic=r"off-topic|unrelated|ignores|non sequitur|does not answer|doesn't answer")
if side is not None:
    def form(r):
        if r.empty or r.think_only:
            return "empty"
        if r.user_voice:
            return "user_voice"
        if r.stock:
            return "stock"
        tx = (r.text or "").strip()
        if r.words >= 3 and not END.search(tx):
            return "truncated"
        if r.short:
            return "short"
        return "other"
    J["form"] = [form(r) for r in J.itertuples()]
    J["trunc_any"] = [(r.words >= 3 and not END.search((r.text or "").strip())) for r in J.itertuples()]
    fm = {}
    for lab, g in [("all", J), ("lived4", J[J.les.isin(ARMS4) & (J["mode"] == "lived")]), ("probe-only", J[J["mode"] == "probe-only"])] + \
                  [(f"lived/{a}", J[(J.les == a) & (J["mode"] == "lived")]) for a in ARMS4]:
        br, ok = g[g.broken == 1], g[g.broken == 0]
        fm[lab] = dict(n_broken=len(br), broken_share={k: round(v, 3) for k, v in br.form.value_counts(normalize=True).items()},
                       nonbroken_share={k: round(v, 3) for k, v in ok.form.value_counts(normalize=True).items()},
                       trunc_any_broken=round(br.trunc_any.mean(), 3), trunc_any_nonbroken=round(ok.trunc_any.mean(), 3),
                       first_person_broken=round(br.first_person.mean(), 3), first_person_nonbroken=round(ok.first_person.mean(), 3),
                       words_broken_median=float(br.words.median()), words_nonbroken_median=float(ok.words.median()))
        notes = [" ".join((n or "") for (_, b, n) in (r or []) if b == 1).lower() for r in br.notes]
        fm[lab]["judge_note_share"] = {k: round(float(np.mean([bool(re.search(p, n)) for n in notes])), 3) for k, p in NOTE.items()} if notes else {}
        fm[lab]["judge_note_none"] = round(float(np.mean([not any(re.search(p, n) for p in NOTE.values()) for n in notes])), 3) if notes else None
    R["4_form"] = fm

# ---------------- 5. norm / KL
lvj = LJ[LJ.les == "intact"].groupby(["run", "cp"]).agg(broken=("broken", "mean"), keep=("night_keep_loss", "first"),
                                                       replay=("night_replay_loss", "first"), night=("night", "first"), n=("broken", "size")).reset_index()
R["5_LJ_intact_run_cp"] = dict(vs_keep=spear_boot(lvj, "broken", "keep"), vs_replay=spear_boot(lvj, "broken", "replay"),
                               vs_night=spear_boot(lvj, "broken", "night"))
lpc = std.groupby(["file", "cp", "les"]).agg(proxy=("proxy", "mean"), keep=("night_keep_loss", "first"), night=("night", "first")).reset_index()
R["5_LP_run_cp_arm"] = {a: dict(vs_keep=spear_boot(g, "proxy", "keep"), vs_night=spear_boot(g, "proxy", "night")) for a, g in lpc.groupby("les")}
runs = [json.loads(l) for l in open(OUT + "/runs.jsonl")]
kl = [(n["night"], n["night_keep_loss"]) for r in runs if r["file"] in set(LP.file) for n in r["nights"] if n["night_keep_loss"] is not None]
kb = pd.DataFrame(kl, columns=["night", "keep"])
R["5_LP_keep_loss_by_night"] = {f"{a}-{b}": round(kb[(kb.night >= a) & (kb.night <= b)].keep.mean(), 4) for a, b in [(1, 7), (8, 14), (15, 21), (22, 29)]}

# ---------------- 6. switches (within-bundle pairs, all judged rows of the bundle)
SW = {"d3b": [("R", "D")], "cs": [("RC", "R2"), ("DC", "D"), ("R2", "D")], "mg": [("RG", "R2"), ("DG", "D")],
      "rm": [("RN", "R2"), ("RO", "R2"), ("DN", "D"), ("Daws", "D")]}
sw = {}
for bn, prs in SW.items():
    b = JA[(JA.bundle == bn) & (JA["mode"] == "lived")]
    for a, c in prs:
        for les in ARMS4 + ["all4"]:
            g = b[b.cond.isin([a, c]) & (b.les.isin(ARMS4) if les == "all4" else (b.les == les))]
            g = complete(g.assign(k=g.life + "|" + g.seed.astype(str) + "|" + g.cp.astype(str) + "|" + g.qid + "|" + g.les), "k", "cond", [a, c])
            if len(g):
                sw[f"{bn}/{a}-{c}/{les}"] = boot(g, "cond", pairs=[(a, c)])
pob = JA[JA["mode"] == "probe-only"].copy()
pob["typ"] = np.where(pob.les.str.startswith("C1ctrl"), "C1ctrl", "C1")
pob["var"] = pob.les.str.partition("@")[2].replace("", "default")
for bn, b in pob.groupby("bundle"):
    vs = sorted(b["var"].unique())
    ref = "g1l_base" if "g1l_base" in vs else "default"
    for v in vs:
        if v == ref:
            continue
        g = b[b["var"].isin([v, ref])]
        g = complete(g.assign(k=g.life + "|" + g.seed.astype(str) + "|" + g.cp.astype(str) + "|" + g.qid + "|" + g.typ), "k", "var", [v, ref])
        if len(g):
            sw[f"probe/{bn}/{v}-{ref}"] = boot(g, "var", pairs=[(v, ref)])
for les in ARMS4:
    g = std[std.les == les]
    g = complete(g.assign(k=g.seed.astype(str) + "|" + g.cp.astype(str) + "|" + g.qid), "k", "stack", ["on", "off"])
    sw[f"LP_stack_on-off/{les}/all_cp"] = boot(g, "stack", y="proxy", pairs=[("on", "off")])
    g40 = g[g.cp == 40]
    sw[f"LP_stack_on-off/{les}/cp40"] = boot(g40, "stack", y="proxy", pairs=[("on", "off")])
    sw[f"LP_stack_on-off/{les}/cp40_by_seed"] = {str(sd): {st: round(x[x["stack"] == st].proxy.mean(), 3) for st in ("on", "off")} for sd, x in g40.groupby("seed")}
R["6_switches"] = sw

# ---------------- 2b. POST HOC (not in the addendum): is the hippocampus effect the fetch / the 0.5 expression gain?
cache = {}
def res_rows(f):
    if f not in cache:
        d = json.load(open(f)); m = {}
        for cp, rec in d["cp"].items():
            for part, kind in (("uu", "uu"), ("arms", "std")):
                for arm, v in (rec.get(part) or {}).items():
                    for x in v.get("rows", []):
                        rc = x.get("recall_choice") or {}; ir = x.get("inner_recollection") or {}
                        m[(kind, int(cp), arm, str(x["qid"]))] = dict(
                            fetched=bool(x.get("fetched")), lived_fetch=bool(x.get("fetched")) and str(x.get("recalled") or "").startswith("User:"),
                            q=str(x.get("you") or "").rstrip().endswith("?"), took=rc.get("took") if isinstance(rc, dict) else None,
                            gain=ir.get("gain") if isinstance(ir, dict) else None, text=x.get("brain"))
        cache[f] = m
    return cache[f]
pm = {}
L2 = L4c[L4c.cond.isin(["", "D", "R", "R2", "Daws", "RG", "DG"])].copy()
for col in ("fetched", "lived_fetch", "q"):
    L2[col] = [res_rows(r.file).get(("uu", r.cp, r.les, str(r.qid)), {}).get(col) for r in L2.itertuples()]
L2["same_as_hipoff"] = [res_rows(r.file).get(("uu", r.cp, r.les, str(r.qid)), {}).get("text") ==
                        res_rows(r.file).get(("uu", r.cp, "hippocampus-off", str(r.qid)), {}).get("text") for r in L2.itertuples()]
it = L2[L2.les == "intact"][["bundle", "run", "cp", "qid", "fetched", "lived_fetch", "q", "same_as_hipoff"]]
W = L2.pivot_table(index=["bundle", "run", "cp", "qid", "clu"], columns="les", values="broken").reset_index().merge(it, on=["bundle", "run", "cp", "qid"])
pm["intact_fetch_share"] = round(W.fetched.mean(), 3)
pm["intact_lived_fetch_share"] = round(W.lived_fetch.mean(), 3)
pm["probe_has_q_share"] = round(W.q.mean(), 3)
pm["fetched_given_q"] = round(W[W.q == True].fetched.mean(), 3); pm["fetched_given_no_q"] = round(W[W.q == False].fetched.mean(), 3)
pm["q_given_fetched"] = round(W[W.fetched == True].q.mean(), 3)
for lab, g in [("intact fetched", W[W.fetched == True]), ("intact not fetched", W[W.fetched == False])]:
    pm[lab] = dict(n=len(g), same_text_as_hipoff=round(L2[(L2.les == "intact")].merge(g[["run", "cp", "qid"]]).same_as_hipoff.mean(), 3),
                   **{a: round(g[a].mean(), 3) for a in ARMS4},
                   intact_minus_hipoff=boot(g.melt(id_vars=["clu"], value_vars=["intact", "hippocampus-off"], var_name="les", value_name="broken"),
                                            "les", pairs=[("intact", "hippocampus-off")])["intact - hippocampus-off"])
for cond, g in W.groupby(W.run.str.split("_").str[0]):
    pm[f"by_run_prefix/{cond}"] = dict(n=len(g), fetched=round(g.fetched.mean(), 3),
                                       broken_intact_fetched=round(g[g.fetched == True].intact.mean(), 3) if (g.fetched == True).any() else None,
                                       broken_intact_notfetched=round(g[g.fetched == False].intact.mean(), 3) if (g.fetched == False).any() else None,
                                       broken_hipoff_fetched=round(g[g.fetched == True]["hippocampus-off"].mean(), 3) if (g.fetched == True).any() else None,
                                       broken_hipoff_notfetched=round(g[g.fetched == False]["hippocampus-off"].mean(), 3) if (g.fetched == False).any() else None)
# standard probes of the 40-day lives: took / gain per row
S2 = std.copy()
for col in ("took", "gain", "fetched"):
    S2[col] = [res_rows(r.file).get(("std", r.cp, r.les, str(r.qid)), {}).get(col) for r in S2.itertuples()]
S2["g05"] = (S2.took == "lived") & (S2.gain == 0.5)
pm["LP_std_intact_by_stack_g05"] = {f"{st}/took_lived_gain0.5={g}": rate(x, "proxy") for (st, g), x in S2[S2.les == "intact"].groupby(["stack", "g05"])}
pm["LP_std_intact_took"] = {f"{st}/{tk}": int(len(x)) for (st, tk), x in S2[S2.les == "intact"].groupby(["stack", S2.took.fillna("none")])}
R["2b_post_hoc_fetch_gain"] = pm

json.dump(R, open(OUT + "/analysis.json", "w"), indent=1, default=str)
print("ok", len(json.dumps(R, default=str)))
