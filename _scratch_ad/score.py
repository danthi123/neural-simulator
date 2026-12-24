"""ADDRESSING read, CPU half. Scores the saved rows (_scratch_ad/rows.pt) with the shipped arithmetic and the four method classes.
Definitions + bars: brain/research/2026-12-24-addressing-research-gate.md section 6 (committed before the GPU job was queued). Read-only, no model."""
import json, re, sys, collections
import torch, torch.nn.functional as F
from brain import recall_choice as RC
from brain.recall_choice import RecallStats

ROWS = sys.argv[1] if len(sys.argv) > 1 else "_scratch_ad/rows.pt"
OUT = sys.argv[2] if len(sys.argv) > 2 else "_scratch_ad/score.json"
TRUNK = "brain_data/_d1_L-dev-04_on_s42/trunk"
M_TOP, TAU = 3, 0.05            # rank 2, fixed before the read
Z0, KAP = RC.Z0, RC.KAP

D = torch.load(ROWS)
st = RecallStats.load(TRUNK)
mu = st.mu(D["ep_alone"][0].shape[1])
T, perm, created = D["ep_text"], D["ep_perm"], D["ep_created"]
nE = len(T)
f32 = lambda L: [x.float() for x in L]

# ---------- gold (answer-bearing: told gold OR text contains an expect key and no stale key; as rescore_answer_bearing.py)
LIFE = json.load(open("_scratch_data/lives/L-dev-04.json"))
P = {}
def walk(x):
    if isinstance(x, dict):
        if "id" in x and ("expect_keys" in x or "expect_any" in x): P[x["id"]] = x
        for v in x.values(): walk(v)
    elif isinstance(x, list):
        for v in x: walk(v)
walk(LIFE)
has = lambda s, k: any(x.lower() in s.lower() for x in k)
r2 = json.load(open("_scratch_mn/r2_retrieval.json"))
r2rows = {r["qid"]: r for r in r2["variants"]["D40"]["rows"]}
assert r2["ep_text"] == T, "episode texts differ from the R2 trunk read"
kind = {q: r2rows[q]["kind"] for q in r2rows}
qids = D["qid"]; cue_t = D["cue_text"]
told = {q: set(r2rows[q]["gold_idx"]) for q in r2rows}
def ab_set(q):
    p = P[q]; K = list(p.get("expect_keys") or p.get("expect_any") or []); S = list(p.get("stale_keys") or [])
    return {i for i in range(nE) if i in told[q] or (has(T[i], K) and not (S and has(T[i], S)))}
AB = {q: ab_set(q) for q in r2rows}
Rq = [i for i, q in enumerate(qids) if q in kind and kind[q].startswith("R")]
Nq = [i for i, q in enumerate(qids) if q in kind and (kind[q] == "never" or kind[q].startswith("open"))]
IDQ = qids.index("IDENT")

# ---------- content words / entity tokens (R2 definition)
toks = lambda t: re.findall(r"[A-Za-z']+", t); dep = lambda w: re.sub(r"'s$", "", w.lower())
low = lambda t: {dep(w) for w in toks(t) if len(dep(w)) >= 3}
df = collections.Counter(w for t in T for w in low(t)); FRAME = {w for w, c in df.items() if c >= 0.10 * nE}
cw = lambda t: low(t) - FRAME
ents = lambda t: {dep(w) for i, w in enumerate(toks(t)) if i > 0 and w[0].isupper()} - FRAME
unlinked = [i for i in Rq if told[qids[i]] and not (cw(cue_t[i]) & cw(T[sorted(told[qids[i]])[-1]][6:]))]

# ---------- arithmetic
def space(ep_rows):
    PE = [X - mu for X in ep_rows]
    mE = torch.cat(PE).mean(0)
    return [F.normalize(x - mE, dim=1) for x in PE]
def cueQ(X, text, extra=None):
    Pq = X - mu
    m = st.mQ(text.strip(), mu)
    Qr = Pq - m if m is not None else Pq
    if extra is not None:
        Pd = extra - mu
        Qr = torch.cat([Qr, Pd - m if m is not None else Pd])
    return Qr
def Bpi(Eh, Qr):
    Qh = F.normalize(Qr, dim=1)
    B = torch.stack([(Qh @ E.T).max(1).values for E in Eh])
    return B, RC.salience(Qr.norm(dim=1))
def s_sal(Eh, Qr):
    B, pi = Bpi(Eh, Qr); return (B * pi[None]).sum(1)
def s_softmin(Eh, Qr):
    B, pi = Bpi(Eh, Qr); top = torch.topk(pi, min(M_TOP, len(pi))).indices
    return -TAU * torch.logsumexp(-B[:, top] / TAU, 1)

def pick(s):
    order = sorted(range(len(s)), key=lambda k: (-float(s[k]), k))
    pos = RC.rule_D(s, created, Z0, KAP)
    med = RC.qmedian(s); mad = RC.qmedian((s - med).abs())
    z = (float(s[order[0]]) - med) / (1.4826 * mad + 1e-6)
    return {"order": order, "argmax": order[0], "ruleD": pos, "z": z}

E_alone, E_c2, E_c1 = f32(D["ep_alone"]), f32(D["ep_ctx2"]), f32(D["ep_ctx1"])
Cue = f32(D["cue"]); Dr = [None if x is None else x.float() for x in D["draft"]]
Hist = f32(D["hist"])
Eh0, Eh2, Eh1 = space(E_alone), space(E_c2), space(E_c1)

# rank 4 baseline: mean pooled score of every episode against every lived '?' cue (leave-one-out by text)
SH = torch.stack([s_sal(Eh0, cueQ(X, t)) for X, t in zip(Hist, D["hist_text"])]) if Hist else torch.zeros(0, nE)
def baseline_for(text):
    keep = [k for k, t in enumerate(D["hist_text"]) if t.strip() != text.strip()]
    return SH[keep].mean(0) if keep else torch.zeros(nE)

def variants():
    V = {}
    V["baseline"] = lambda i: s_sal(Eh0, cueQ(Cue[i], cue_t[i]))
    V["r1_ctx2"] = lambda i: s_sal(Eh2, cueQ(Cue[i], cue_t[i]))
    V["r1_ctx1"] = lambda i: s_sal(Eh1, cueQ(Cue[i], cue_t[i]))
    V["r2_softmin"] = lambda i: s_softmin(Eh0, cueQ(Cue[i], cue_t[i]))
    V["r3_draft"] = lambda i: s_sal(Eh0, cueQ(Cue[i], cue_t[i], Dr[i]))
    V["r4_excit"] = lambda i: s_sal(Eh0, cueQ(Cue[i], cue_t[i])) - baseline_for(cue_t[i])
    return V

res = {"host": D["host"], "gpu": D["gpu"], "git_rows": D["git"], "n_R": len(Rq), "n_unlinked": len(unlinked), "variants": {}}
picks = {}
for name, fn in variants().items():
    pk = [pick(fn(i)) for i in range(len(qids))]
    picks[name] = pk
for name, pk in picks.items():
    ab1 = sum(pk[i]["argmax"] in AB[qids[i]] for i in Rq)
    abD = sum(pk[i]["ruleD"] is not None and pk[i]["ruleD"] in AB[qids[i]] for i in Rq)
    ab10 = sum(any(j in AB[qids[i]] for j in pk[i]["order"][:10]) for i in Rq)
    t1 = sum(pk[i]["argmax"] in told[qids[i]] for i in Rq)
    tD = sum(pk[i]["ruleD"] is not None and pk[i]["ruleD"] in told[qids[i]] for i in Rq)
    ident_D = pk[IDQ]["ruleD"] is not None and perm[pk[IDQ]["ruleD"]]
    ident_am = perm[pk[IDQ]["argmax"]]
    fires = sum(pk[i]["ruleD"] is not None for i in Nq)
    zs = sorted(pk[i]["z"] for i in Nq)
    win = collections.Counter(pk[i]["argmax"] for i in Rq)
    unl = sum(pk[i]["argmax"] in AB[qids[i]] for i in unlinked)
    # rank 2 report-only: rows whose BASELINE argmax shares only an entity token with the question
    bpk = picks["baseline"]
    only_ent = [i for i in Rq if (lambda c, e: bool(c & e) and not (c - e))(cw(cue_t[i]) & cw(T[bpk[i]["argmax"]]), ents(cue_t[i]) & ents(T[bpk[i]["argmax"]]))]
    res["variants"][name] = {
        "AB@1_argmax": ab1, "AB@1_ruleD": abD, "AB@10": ab10, "told@1_argmax": t1, "told@1_ruleD": tD,
        "identity_ruleD_permanent": bool(ident_D), "identity_argmax_permanent": bool(ident_am),
        "never_open_fires_ruleD": fires, "never_open_z_median": zs[len(zs) // 2] if zs else None, "never_open_z_max": zs[-1] if zs else None,
        "AB@1_on_unlinked": unl, "n_unlinked": len(unlinked),
        "max_rows_won_by_one_episode": max(win.values()), "episodes_winning_ge2": sum(v >= 2 for v in win.values()),
        "AB@1_on_baseline_entity_only_rows": [sum(pk[i]["argmax"] in AB[qids[i]] for i in only_ent), len(only_ent)],
        "per_row": [{"qid": qids[i], "argmax": pk[i]["argmax"], "ruleD": pk[i]["ruleD"], "z": round(pk[i]["z"], 3),
                     "ab_argmax": pk[i]["argmax"] in AB[qids[i]] if qids[i] in AB else None} for i in range(len(qids))],
    }

# parity with the R2 read (voids the run on any mismatch)
bpk = picks["baseline"]
par_w = sum(bpk[i]["ruleD"] == r2rows[qids[i]]["winner"] for i in range(50)); par_a = sum(bpk[i]["argmax"] == r2rows[qids[i]]["top5"][0][0] for i in range(50))
res["parity_vs_R2"] = {"ruleD_winner": par_w, "argmax": par_a, "n": 50}
# parity with the saved doc baseline (argmax AB@1 19, AB@10 31 over 39 R rows)
b = res["variants"]["baseline"]
res["baseline_doc_check"] = {"AB@1_argmax": [b["AB@1_argmax"], 19], "AB@10": [b["AB@10"], 31], "AB@1_ruleD": [b["AB@1_ruleD"], 16]}

# rank 3 split by whether the H0 draft itself was right
pc = json.load(open("_scratch_mn/probe_collapse.json"))["variants"]
H0 = {r["qid"]: str(r.get("ok")) == "True" for r in [v for v in pc if v["name"] == "H0"][0]["rows"]}
res["r3_split"] = {}
for lab, flag in (("draft_right", True), ("draft_wrong", False)):
    rows = [i for i in Rq if H0.get(qids[i]) is flag]
    for nm in ("baseline", "r3_draft"):
        res["r3_split"][f"{lab}:{nm}"] = [sum(picks[nm][i]["argmax"] in AB[qids[i]] for i in rows), len(rows)]

# verdicts (bars fixed in the gate doc section 6)
V = {}
for nm in ("r1_ctx2", "r2_softmin", "r3_draft", "r4_excit"):
    v = res["variants"][nm]
    idk = v["identity_ruleD_permanent"]
    V[nm] = "USEFUL" if (v["AB@1_argmax"] >= 24 and v["AB@10"] >= 31 and idk) else "NULL" if (v["AB@1_argmax"] <= 21 or not idk) else "partial"
res["verdict"] = V
res["valid"] = par_w == 50 and par_a == 50
json.dump(res, open(OUT, "w"), indent=1, default=str)
cols = ["AB@1_argmax", "AB@1_ruleD", "AB@10", "told@1_argmax", "told@1_ruleD", "identity_ruleD_permanent", "never_open_fires_ruleD", "AB@1_on_unlinked", "max_rows_won_by_one_episode", "episodes_winning_ge2"]
print("parity", res["parity_vs_R2"], "baseline_doc_check", res["baseline_doc_check"], "valid", res["valid"])
print("variant".ljust(12), *[c[:14].ljust(15) for c in cols])
for nm, v in res["variants"].items(): print(nm.ljust(12), *[str(v[c]).ljust(15) for c in cols])
print(res["r3_split"]); print(V)
