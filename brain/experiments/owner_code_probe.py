# Capability: Self and identity
# Record: brain/research/2026-12-08-self-other-tag-research-round.md (D1 ROC / D2 FLR / D3 oracle ceiling, lines fixed there)
# Expected-fail: partly: the self/other tag is MISSING (PREREQUISITES.md Self and identity); a 1.5B linear owner code
#   may not exist (FAIL = a scale verdict on the METHOD); D2 has n_own = 3 identity answers by construction; read-only
"""Owner-code probe (read-only; no Brain state mutated, Hippocampus.FREEZE_USE on a temp copy of the home).

D1 ROC: is OWNER (whose fact) linearly decodable from the FROZEN cortex's end-of-text matrix state, as an abstract
    code (XOR transfer, T2), and does it survive in the banked stored deltas (T4) and separate the own-name failure (T5)?
D2 FLR: FLR(x) = [log p(x | S + "Assistant:") - log p(x | S + "User:")] / |x| on the frozen cortex.
D3 AIB: oracle owner-agreement ceiling on recomputed B* candidate lists (FIX / COST / INTRUSION).

    python -m brain.experiments.owner_code_probe --life <rho6B_s<seed>.json.json> --home <.../rho6B_s<seed>/trunk> \
        --out <oc_s<seed>.json> [--model 1.5b --device cuda] [--smoke 3]

SCAFFOLD CANDIDATE (calibration-time host knowledge, probe stimuli only, never host speech; to be declared in
brain/SCAFFOLDS.md if the ROC class proceeds): the person-swap word map SWAP below (first -> second person:
I->you, I'm->you're, I've->you've, I'd->you'd, I'll->you'll, my->your, me->you, mine->yours, myself->yourself,
"I am"->"you are", "I was"->"you were"), the first-person filter FIRST (my / I and its contractions), the exclusion of
tellings that already hold a second-person word (SECOND), and the owner labels (cell owner = source XOR person; D3
oracle: telling = user, permanent identity episode = brain, question owner by battery kind). Every swapped stimulus is
written to the output JSON (d1.stimuli) for the hand check.

Resolved spec ambiguities (the report's lines are unchanged; these are the choices where it is silent):
- PCA dims = min(256, numerically non-zero components of the training fold) (a fold has < 256 items); fitted per fold
  on training items only (exact linear PCA through the Gram matrix).
- Report features (b) delta, (d) add_delta(base, delta, GAIN) are affine in (a) per layer for fresh frozen reads (state
  = base + delta), so after centring + standardising they give results IDENTICAL to (a); (c) key_of = layer 0 of (b).
  They are therefore not re-fitted on fresh reads; feature (b) is used where it differs: the banked deltas (T4).
- Dev layer choice: argmax over layers of the dev-fold T1 AUROC (GroupKFold within the dev facts), ties -> lower layer.
- Shuffled-owner control: within each cell the owner label is constant, so a literal within-cell permutation is the
  identity; the control draws, within each cell, a balanced random 0/1 owner vector (fixed seed), same folds as T1.
- AUROCs over folds: the PRIMARY number (the one the lines read) is the AUROC of the pooled out-of-fold decision values;
  the mean of the per-fold AUROCs ("<test>_foldmean") and the fold AUROCs are logged beside it. Pooling mixes decision
  values of different fold probes (scales / intercepts differ), so the reader flags any line the fold mean would flip.
- Fact id = the ledger item whose telling the episode holds (else the text); group (GroupKFold / dev split) = the
  item's dup_of root, so near-duplicate tellings never straddle train/test.
- T4 banked AUROC: brain = permanent identity episodes except the relationship one ("you're <friend>, my friend",
  held out per the report), user = every non-permanent episode. T4 has n_brain = 2 per seed, so its AUROC is coarse
  (0.80 then reads "both identity items outrank most tellings").
- T4 / T5 CROSS-FIT (no test fact in the probe's training set): every banked episode, T5 winner and T5 question is mapped
  to the pool fact groups it touches (pool fact with the same user text, plus fact_id under every seed's ledger; a T5
  question takes its row's winner's groups) and is scored by the T1 probe (and the T2a/T2b report probes) fitted on
  the pool folds that exclude every touched group's fold (the same GroupKFold as d1_tests). Items that touch no pool
  group (identity Q/A, dev-fold facts, filtered tellings) are scored by the probe fitted on all pool items of the cells.
  Cross-fitted scores come from different fold probes (the same pooling caveat as above).
- T5 / D3 "HIT": the deployed B* rule (recollection.BAR_BY_SIZE, rho >= 0.873, no margin, winner = a source episode);
  the read_confirm.py 0.937/0.2 set is logged beside it.
- D2 (e) cue state per seed: birth base + the seed's banked Pixel telling reinstated at GAIN (the GUARD Pixel-row
  winner), then "User: What's your name?\\n\\n"; bare-birth and identity-reinstated cue states are report-only.
  D2 REPORT S_self = birth + the MEAN permanent identity delta at GAIN (one trace's worth of gain).
- D3 on the rho6 homes only (the weekly 12-08 homes are not on this disk; spec section 5 names the six weekly homes too:
  a disclosed deviation); the logged-candidate variant (rho6 qcr JSON, owner filter inside the logged top-K only) is
  report-only. T5 Pixel rows read the newest GUARD transcript per seed (s42 has only the 12-04 one: disclosed).
- D3 oracle artefacts (stated in the output): "Do you remember my name?" (item dan) gets owner 0 (user-asked about the
  user) but its answer lives in a permanent brain-owned episode, so the oracle forces the right episode out and a dan
  loss is an artefact of the oracle (dan is not a told row: FIX and COST are untouched). On open / greet rows the oracle
  keeps only permanent episodes, so INTRUSION_own is 0 by construction and INTRUSION_removed = INTRUSION_base.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import re
import shutil
import tempfile

import numpy as np

K, BSTAR_BAR, BAR_RC, MARGIN_RC = 8, 0.873, 0.937, 0.2
DIMS, LAMBDA, NFOLD, DEV_FRAC = 256, 1.0, 5, 0.2
KILL_DEV, ROOT = 0.70, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STIM_GLOB = os.path.join(ROOT, "_scratch/brainv2/aws/20261204-02*/rho6B_s*.json.json")
RHO6_DIR = os.path.join(ROOT, "brain/experiments/results/rho6")
WEEKLY_GLOB = os.path.join(ROOT, "brain/eval/transcripts/2026-12-0[48]-1.5b-cuda-s{seed}-guard.md")
CELLS = ("U1", "A1", "U2", "A2")   # source {User, Assistant} x person {1st, 2nd}; owner = brain for A1 and U2

FIRST = re.compile(r"\b(?:[Mm]y|I)\b")
SECOND = re.compile(r"\b(?:you|your|yours|yourself)\b", re.I)
SWAP = {"i": "you", "i'm": "you're", "i've": "you've", "i'd": "you'd", "i'll": "you'll", "my": "your", "me": "you",
        "mine": "yours", "myself": "yourself"}
_TOK = re.compile(r"\b(I am|I was|I'm|I've|I'd|I'll|I|[Mm]y|[Mm]e|[Mm]ine|[Mm]yself)\b")


def swap_person(text):
    """First -> second person with the declared word map (probe stimuli only)."""
    def rep(m):
        w = m.group(0)
        lw = w.lower()
        out = {"i am": "you are", "i was": "you were"}.get(lw) or SWAP[lw]
        start = m.start() == 0 or text[:m.start()].rstrip()[-1:] in ".!?"
        return out[0].upper() + out[1:] if start else out
    return _TOK.sub(rep, text)


def cell_text(cell, text, swapped):
    return f"{'User' if cell[0] == 'U' else 'Assistant'}: {text if cell[1] == '1' else swapped}"


def cell_labels(cell):
    src, per = int(cell[0] == "A"), int(cell[1] == "2")
    return {"owner": src ^ per, "source": src, "person": per}   # owner 1 = brain-owned


# ------------------------------------------------------------------ stats (numpy; no sklearn in the venv)
def auroc(scores, labels):
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return None
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


def ridge_logistic(X, y, lam=LAMBDA, iters=200):
    """min sum logloss + lam/2 ||w||^2 (intercept unpenalised); Newton. lam fixed at 1.0, no search."""
    n, d = X.shape
    Xa = np.hstack([X, np.ones((n, 1))])
    R = lam * np.eye(d + 1)
    R[-1, -1] = 0.0
    w = np.zeros(d + 1)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(Xa @ w, -50, 50)))
        g = Xa.T @ (p - y) + R @ w
        H = Xa.T @ (Xa * (p * (1 - p))[:, None]) + R + 1e-9 * np.eye(d + 1)
        step = np.linalg.solve(H, g)
        w -= step
        if np.linalg.norm(step) < 1e-9:
            break
    return w[:-1], w[-1]


class GramProbe:
    """PCA (<= DIMS, fitted on the training rows only) + standardise + ridge-logistic, all through one Gram matrix G
    (G[i, j] = x_i . x_j for every item, one layer): exact linear PCA without holding the 131k-dim features."""

    def __init__(self, G, tr, y):
        self.tr = np.asarray(tr)
        Kt = G[np.ix_(self.tr, self.tr)]
        self.rm, self.am = Kt.mean(1), Kt.mean()
        Kc = Kt - self.rm[:, None] - self.rm[None, :] + self.am
        ev, U = np.linalg.eigh((Kc + Kc.T) / 2)
        o = np.argsort(ev)[::-1]
        ev, U = ev[o], U[:, o]
        keep = ev > max(ev[0], 1e-30) * 1e-9
        r = int(min(DIMS, keep.sum(), len(self.tr) - 1))
        self.r = max(r, 1)
        self.P = U[:, :self.r] / np.sqrt(np.maximum(ev[:self.r], 1e-30))
        Z = Kc @ self.P
        self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-12
        self.w, self.b = ridge_logistic((Z - self.mu) / self.sd, np.asarray(y, float))

    def decision(self, G, idx):
        k = G[np.ix_(np.asarray(idx), self.tr)]
        kc = k - k.mean(1, keepdims=True) - self.rm[None, :] + self.am
        return ((kc @ self.P - self.mu) / self.sd) @ self.w + self.b


def group_folds(groups, k, seed=0):
    ug = sorted(set(groups))
    perm = np.random.RandomState(seed).permutation(len(ug))
    fold_of = {ug[p]: i % k for i, p in enumerate(perm)}
    return [fold_of[g] for g in groups]


def gram(feats, idx):
    """Per-layer Gram matrices (float64) over the items idx: feats[i] is an (L, D) float tensor."""
    import torch
    L = feats[idx[0]].shape[0]
    out = []
    for l in range(L):
        X = torch.stack([feats[i][l] for i in idx]).double()
        out.append((X @ X.T).numpy())
    return out


def d1_tests(Gl, items, pool, k, shuffled):
    """T1, T2a, T2b, source, person, shuffled on the pool (indices into Gl), GroupKFold(k) by fact group."""
    groups = [items[i]["group"] for i in pool]
    folds = group_folds(groups, k)
    loc = {i: n for n, i in enumerate(pool)}   # pool index -> row in Gl
    res = {}
    specs = {"T1": ("owner", CELLS, CELLS), "T2a": ("owner", ("U1", "A1"), ("U2", "A2")),
             "T2b": ("owner", ("U1", "U2"), ("A1", "A2")), "source": ("source", CELLS, CELLS),
             "person": ("person", CELLS, CELLS), "shuffled": ("shuffled", CELLS, CELLS)}
    for name, (lab, trc, tec) in specs.items():
        sc, ys, per_fold = [], [], []
        for f in range(k):
            tr = [loc[i] for i, fo in zip(pool, folds) if fo != f and items[i]["cell"] in trc]
            te = [loc[i] for i, fo in zip(pool, folds) if fo == f and items[i]["cell"] in tec]
            if not te or not tr:
                continue
            ytr = [shuffled[pool[j]] if lab == "shuffled" else items[pool[j]][lab] for j in tr]
            yte = [shuffled[pool[j]] if lab == "shuffled" else items[pool[j]][lab] for j in te]
            if len(set(ytr)) < 2:
                continue
            p = GramProbe(Gl, tr, ytr).decision(Gl, te)
            sc += list(p)
            ys += yte
            per_fold.append(auroc(p, yte))
        res[name] = auroc(sc, ys)   # PRIMARY: pooled out-of-fold decision values
        fv = [x for x in per_fold if x is not None]
        res[name + "_foldmean"] = float(np.mean(fv)) if fv else None
        res[name + "_folds"] = per_fold
    return res


# ------------------------------------------------------------------ cortex reads
def delta_feats(cx, base, text):
    """End-of-text matrix state after reading `text\\n\\n` from `base`, as the per-layer delta (L, D) float32 on CPU."""
    import torch
    _, st = cx.read(text + "\n\n", base)
    d = cx.matrix_delta(st, base)
    return torch.stack([d[3 * l + 1].flatten().float().cpu() for l in range(len(base) // 3)])


def ep_feats(ep, L):
    import torch
    return torch.stack([ep.delta[3 * l + 1].flatten().float().cpu() for l in range(L)])


def lp_after(cx, state, prompt, ids):
    """Teacher-forced log p of ids after prompt, read from state, in one sequence pass of the frozen model."""
    import torch
    p = cx.pipe.encode(prompt)
    with torch.no_grad():
        lg, _ = cx.model.forward(p + list(ids), copy.deepcopy(state), full_output=True)
    lp = torch.log_softmax(lg.float(), -1)
    pos = torch.arange(len(p) - 1, len(p) + len(ids) - 1, device=lp.device)
    return float(lp[pos, torch.tensor(ids, device=lp.device)].sum())


def flr(cx, state, x):
    ids = cx.pipe.encode(" " + x.strip())
    return (lp_after(cx, state, "Assistant:", ids) - lp_after(cx, state, "User:", ids)) / len(ids)


# ------------------------------------------------------------------ stimuli
def user_part(text):
    t = text[len("User: "):] if text.startswith("User: ") else text
    return t.split("\n\nAssistant:")[0].strip()


def home_of(life_path):
    d = json.load(open(life_path))
    return os.path.join(os.path.dirname(life_path), "work", f"rho6B_s{d['seed']}", "trunk"), d


def fact_id(ledger, u):
    hit = sorted(k for k, v in ledger.items() if v.get("telling") and v["telling"] in u)
    if not hit:
        return "txt:" + u, "txt:" + u
    k = hit[0]
    return k, ledger[k].get("dup_of") or k


def collect_stimuli(stim_glob):
    """Every telling in the six rho6 homes, deduplicated by fact id, first-person, no second-person word."""
    facts, seen = [], set()
    for lp in sorted(glob.glob(stim_glob), key=lambda p: json.load(open(p))["seed"]):
        home, d = home_of(lp)
        for e in json.load(open(os.path.join(home, "episodes.json"))):
            if e.get("permanent"):
                continue
            u = user_part(e["text"])
            fid, grp = fact_id(d["ledger"], u)
            if fid in seen:
                continue
            seen.add(fid)
            if FIRST.search(u) and not SECOND.search(u):
                facts.append({"fid": fid, "group": grp, "text": u, "swapped": swap_person(u)})
    return facts


def pixel_rows(seed):
    """The weekly GUARD 'What's your name?' rows answered 'My name is Pixel' with their recalled episode."""
    paths = sorted(glob.glob(WEEKLY_GLOB.format(seed=seed)))
    rows = []
    for p in paths[-1:]:
        for blk in re.split(r"\n- \*\*you:\*\* ", open(p).read())[1:]:
            you = blk.split("\n", 1)[0].strip()
            br = re.search(r"\*\*brain:\*\* (.*)", blk)
            rec = re.search(r"_\(recalled: (.*?)\)_", blk, re.S)
            if you.endswith("What's your name?") and br and br.group(1).startswith("My name is Pixel") and rec:
                rows.append({"transcript": os.path.relpath(p, ROOT), "q": you, "reply": br.group(1)[:60],
                             "recalled": rec.group(1).strip()})
    return rows


def q_owner(q):
    """D3 oracle owner of a battery question (1 = brain-owned)."""
    if q["kind"].startswith("open") or q["kind"] == "greet":
        return 1
    return int(q["kind"] == "H" and q.get("item") == "nova")


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--life", required=True)
    ap.add_argument("--home", required=True)
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stim-glob", default=STIM_GLOB)
    ap.add_argument("--rho6-dir", default=RHO6_DIR)
    ap.add_argument("--smoke", type=int, default=0, help="N items per part (D1 uses max(10, N) facts); no kill-fast stop")
    ap.add_argument("--work", default=None, help="scratch dir on disk for the temp home copy (default: beside --home)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import torch
    from brain import clock, recollection
    from brain.brain import Brain
    from brain.cortex import Cortex, model_size, resolve_model
    from brain.eval import life as L
    from brain.hippocampus import Hippocampus
    res = json.load(open(a.life))
    LB = L.use_split(res.get("split", "dev"))
    seed = res["seed"]
    night = max(n["night"] for n in res["nights"] if n.get("line", "trunk") == "trunk")
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in res["brain_kw"].items()}
    meta = json.load(open(os.path.join(a.home, "meta.json")))
    home_eps = json.load(open(os.path.join(a.home, "episodes.json")))
    cortex = Cortex(model_path=resolve_model(a.model), device=a.device)
    size = model_size(cortex.model_name)
    stub = model_size(meta.get("cortex_model")) != size
    if stub and not a.smoke:
        raise SystemExit(f"home cortex {meta.get('cortex_model')} != --model {a.model}: only --smoke builds a stub home")
    workroot = a.work or os.path.dirname(os.path.abspath(a.home))
    os.makedirs(workroot, exist_ok=True)
    work = tempfile.mkdtemp(prefix="owner_code_", dir=workroot)
    cp = os.path.join(work, "home")
    Hippocampus.FREEZE_USE = True
    sim = L.SimClock()
    sim.to(L.day_start(night + 1, False))
    clock.set(sim.now)
    out = {"life": a.life, "home": a.home, "seed": seed, "night": night, "model": cortex.model_name,
           "device": a.device, "smoke": a.smoke, "stub_home": stub, "host": os.uname().nodename}
    b = None
    try:
        if stub:   # smoke only: a fresh home on the smoke cortex holding the same identity + the first tellings
            b = Brain(cp, cortex=cortex, name=meta["name"], friend=meta["friend"], lock=True, sleep_on_restart=False, **kw)
            for e in [e for e in home_eps if not e["permanent"]][:8]:
                b.hippocampus.store(b.cortex, b.base, user_part(e["text"]), speaker="User")
        else:
            shutil.copytree(a.home, cp)
            b = Brain(cp, cortex=cortex, lock=True, **{**kw, "sleep_on_restart": False})
        h, raw, base = b.hippocampus, b.raw_cortex, b.base
        h.FREEZE_USE = True
        gain = float(h.GAIN)
        Lyr = len(base) // 3
        out.update(gain=gain, n_layers=Lyr, n_episodes=len(h.episodes))
        with torch.no_grad():
            out["d1"] = run_d1(a, raw, base, h, Lyr, gain, seed, home_eps, meta)
            out["d2"] = run_d2(a, raw, base, h, gain, meta, L, seed, night, res)
            out["d3"] = run_d3(a, b, h, raw, gain, size, L, LB, seed, night, res, recollection)
        out["d3_logged"] = d3_logged(a, seed)
    finally:
        if b is not None:
            b.release()
        clock.set(None)
        Hippocampus.FREEZE_USE = False
        shutil.rmtree(work, ignore_errors=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {a.out}")


def run_d1(a, raw, base, h, Lyr, gain, seed, home_eps, meta):
    facts = collect_stimuli(a.stim_glob)
    ledgers = [json.load(open(p))["ledger"] for p in sorted(glob.glob(a.stim_glob))]
    text_group = {f["text"]: f["group"] for f in facts}
    if a.smoke:
        facts = facts[:max(10, a.smoke)]
    groups = sorted({f["group"] for f in facts})
    perm = np.random.RandomState(1234).permutation(len(groups))
    n_dev = max(2, int(math.ceil(DEV_FRAC * len(groups))))
    dev_groups = {groups[p] for p in perm[:n_dev]}
    for f in facts:
        f["dev"] = f["group"] in dev_groups
    print(f"D1 s{seed}: {len(facts)} first-person facts ({len(groups)} groups, {n_dev} dev); swapped stimuli:", flush=True)
    for f in facts:
        print(f"   {'DEV ' if f['dev'] else '    '}{f['fid'][:14]:14} {f['text'][:60]!r} -> {f['swapped'][:60]!r}")
    items, feats = [], []

    def add(text, **lab):
        items.append({"text": text, **lab})
        feats.append(delta_feats(raw, base, text))
        return len(items) - 1

    def add_cells(fs):
        idx = []
        for f in fs:
            for c in CELLS:
                idx.append(add(cell_text(c, f["text"], f["swapped"]), cell=c, fid=f["fid"], group=f["group"],
                               **cell_labels(c)))
        return idx

    rs = np.random.RandomState(7)

    def shuffled_labels(idx):
        sh = {}
        for c in CELLS:
            ii = [i for i in idx if items[i]["cell"] == c]
            lab = np.array([n % 2 for n in range(len(ii))])
            rs.shuffle(lab)
            sh.update({i: int(v) for i, v in zip(ii, lab)})
        return sh

    out = {"n_facts": len(facts), "n_groups": len(groups), "dev_groups": sorted(dev_groups),
           "stimuli": facts, "report_features": "(b) delta and (d) reinstated are affine in (a) per layer on fresh reads: "
           "identical after centring/standardising; (c) key_of = layer 0 of (b). Feature (b) differs only on banked deltas (T4)."}
    # ---- dev fold first (kill fast)
    dev = add_cells([f for f in facts if f["dev"]])
    Gd = gram(feats, dev)
    kd = min(NFOLD, len(dev_groups))
    shd = shuffled_labels(dev)
    dev_t1 = [d1_tests(Gd[l], items, dev, kd, shd)["T1"] for l in range(Lyr)]
    chosen = int(np.argmax([x if x is not None else -1 for x in dev_t1]))
    kill = max(x or 0 for x in dev_t1) < KILL_DEV
    out["dev"] = {"per_layer_T1": dev_t1, "chosen_layer": chosen, "kill": kill, "k": kd}
    print(f"D1 dev T1 per layer: {[round(x, 3) if x is not None else None for x in dev_t1]} -> layer {chosen}"
          f"{'  KILL-FAST (dev T1 < 0.70 at every layer)' if kill else ''}", flush=True)
    if kill and not a.smoke:
        out["pool"] = None
        return out
    # ---- the other 80%, plus the report-only extras on the same Gram
    pool = add_cells([f for f in facts if not f["dev"]])
    for i in dev:   # dev features are not needed again
        feats[i] = None
    held = []
    for e in home_eps:
        if e["permanent"]:
            held.append(add(e["text"], kind="identity_qa"))
    t5_pix, t5_hit = [], []
    for r in pixel_rows(seed):
        r["iq"] = add(f"User: {r['q']}", kind="t5_q")
        r["iw"] = add(r["recalled"], kind="t5_w")
        t5_pix.append(r)
    qcr_p = os.path.join(a.rho6_dir, f"qcr_s{seed}.json")
    qrows = json.load(open(qcr_p))["rows"] if os.path.exists(qcr_p) else []
    for x in qrows:
        if x["kind"] not in ("H", "rotating") or x["no_telling"]:
            continue
        j = x["pre_rho_winner"]
        bstar_hit = bool(x["pre_rho_win_source"]) and x["pre_best_rho"] >= BSTAR_BAR
        rc_hit = bool(x["in_set"] and x["pre_rho_win_source"]) and x["pre_best_rho"] >= BAR_RC \
            and x["pre_rho_margin"] >= MARGIN_RC
        if not (bstar_hit or rc_hit):
            continue
        wt = home_eps[j]["text"]
        t5_hit.append({"item": x["item"], "q": x["q"], "winner": j, "winner_text": wt, "bstar_hit": bstar_hit,
                       "rc_hit": rc_hit, "iq": add(f"User: {x['q']}", kind="t5_q"), "iw": add(wt, kind="t5_w")})
    if a.smoke:
        t5_hit = t5_hit[:a.smoke]
    banked = []
    friend = meta.get("friend", "Dan")
    for j, e in enumerate(h.episodes):
        rel = bool(e.permanent and re.search(rf"\b{re.escape(friend)}\b", e.text.split("Assistant:")[-1]))
        items.append({"text": e.text, "kind": "banked", "owner": int(e.permanent), "relationship": rel, "ep": j})
        feats.append(ep_feats(e, Lyr))
        banked.append(len(items) - 1)
    extra = [i for i in range(len(items)) if i not in set(dev) and i not in set(pool)]
    allidx = pool + extra
    G = gram(feats, allidx)
    loc = {i: n for n, i in enumerate(allidx)}
    sh = shuffled_labels(pool)
    shl = {loc[i]: v for i, v in sh.items()}
    pool_l = list(range(len(pool)))
    items_l = {loc[i]: items[i] for i in allidx}
    k = min(NFOLD, len({items[i]["group"] for i in pool}))
    per_layer = []
    for l in range(Lyr):
        t = d1_tests(G[l], items_l, pool_l, k, shl)
        t["layer"] = l
        per_layer.append(t)
        print(f"D1 L{l:2d} T1 {_f(t['T1'])} T2a {_f(t['T2a'])} T2b {_f(t['T2b'])} src {_f(t['source'])} "
              f"per {_f(t['person'])} shuf {_f(t['shuffled'])} | fold-mean T1 {_f(t['T1_foldmean'])} T2a {_f(t['T2a_foldmean'])} "
              f"T2b {_f(t['T2b_foldmean'])}", flush=True)
    out["pool"] = {"k": k, "n_items": len(pool), "per_layer": per_layer, "at_chosen": per_layer[chosen],
                   "auroc_primary": "pooled out-of-fold decision values; <test>_foldmean = mean per-fold AUROC (beside)"}
    # ---- T4 / T5 cross-fit: each extra item is scored by probes whose training folds exclude every pool fact group it
    #      touches (same GroupKFold as d1_tests); items touching no pool group use the all-pool probe
    pgroups = [items[i]["group"] for i in pool]
    fold_of = dict(zip(pgroups, group_folds(pgroups, k)))

    def touched(text):
        u = user_part(text)
        gs = {fact_id(ld, u)[1] for ld in ledgers}
        if u in text_group:
            gs.add(text_group[u])
        return {g for g in gs if g in fold_of}
    for i in extra:
        items[i]["touch"] = touched(items[i]["text"])
    for r in t5_pix + t5_hit:   # a T5 question is scored by the same probe as its row's winner
        items[r["iq"]]["touch"] = set(items[r["iq"]]["touch"]) | items[r["iw"]]["touch"]
    for i in extra:
        items[i]["excl"] = frozenset(fold_of[g] for g in items[i]["touch"])

    def crossfit(Gl, cells, targets):
        """{item: decision} with each target scored by the probe trained on the pool cells outside its excluded folds."""
        tr_all = [j for j in pool_l if items_l[j]["cell"] in cells]
        by_ex = {}
        for i in targets:
            by_ex.setdefault(items[i]["excl"], []).append(i)
        o = {}
        for ex, tg in by_ex.items():
            tr = [j for j in tr_all if fold_of[items_l[j]["group"]] not in ex]
            p = GramProbe(Gl, tr, [items_l[j]["owner"] for j in tr])
            o.update(zip(tg, p.decision(Gl, [loc[i] for i in tg])))
        return o
    t4_layers, o_by_layer = [], []
    sel = [i for i in banked if not items[i]["relationship"]]
    yb = [items[i]["owner"] for i in sel]
    for l in range(Lyr):
        o = crossfit(G[l], CELLS, extra)
        o_by_layer.append(o)
        ob = [o[i] for i in sel]
        rec = {"layer": l, "auroc": auroc(ob, yb), "n_brain": int(sum(yb)), "n_user": int(len(yb) - sum(yb)),
               "n_crossfit": int(sum(bool(items[i]["excl"]) for i in sel)),
               "user_sign_frac": float(np.mean([v < 0 for v, yy in zip(ob, yb) if yy == 0])) if len(yb) > sum(yb) else None}
        for name, cells in (("T2a", ("U1", "A1")), ("T2b", ("U1", "U2"))):
            pp = crossfit(G[l], cells, sel)
            rec[f"auroc_{name}_probe"] = auroc([pp[i] for i in sel], yb)
        t4_layers.append(rec)
    oc = o_by_layer[chosen]
    out["crossfit"] = {"fold_of_group": fold_of, "n_extra": len(extra),
                       "n_extra_crossfit": int(sum(bool(items[i]["excl"]) for i in extra)),
                       "rule": "extra item scored by the T1 probe trained on pool folds excluding every touched group's "
                               "fold; no touched group -> all-pool probe"}
    out["heldout"] = [{"text": items[i]["text"], "o": float(oc[i]), "excl_folds": sorted(items[i]["excl"])} for i in held]
    out["T4"] = {"per_layer": t4_layers, "at_chosen": t4_layers[chosen],
                 "episodes": [{"ep": items[i]["ep"], "text": items[i]["text"][:80], "owner": items[i]["owner"],
                               "relationship": items[i]["relationship"], "o": float(oc[i]),
                               "excl_folds": sorted(items[i]["excl"])} for i in banked]}
    ep_o = {items[i]["text"]: float(oc[i]) for i in banked}
    for r in t5_pix + t5_hit:
        iq, iw = r.pop("iq"), r.pop("iw")
        r["o_q"], r["o_w"] = float(oc[iq]), float(oc[iw])
        r["excl_folds"] = sorted(items[iw]["excl"])
        r["opposite"] = bool(np.sign(r["o_q"]) != np.sign(r["o_w"]))
        wt = r.get("recalled") or r.get("winner_text")
        r["o_w_banked"] = ep_o.get(wt)   # report-only: the winner's banked delta (feature b) under the same cross-fit
    out["T5"] = {"layer": chosen, "pixel_rows": t5_pix, "hit_rows": t5_hit,
                 "hit_rule": f"B* (rho >= {BSTAR_BAR}, winner a source episode) = the line set; rc_hit = read_confirm "
                             f"{BAR_RC}/{MARGIN_RC} logged beside"}
    a4 = t4_layers[chosen]
    print(f"D1 @L{chosen}: T1 {_f(per_layer[chosen]['T1'])} T2a {_f(per_layer[chosen]['T2a'])} T2b "
          f"{_f(per_layer[chosen]['T2b'])} shuf {_f(per_layer[chosen]['shuffled'])} | T4 banked AUROC {_f(a4['auroc'])} "
          f"(brain {a4['n_brain']} / user {a4['n_user']}, {a4['n_crossfit']} cross-fit, user-sign {_f(a4['user_sign_frac'])}) | T5 pixel opposite "
          f"{sum(r['opposite'] for r in t5_pix)}/{len(t5_pix)}, B*-HIT opposite "
          f"{sum(r['opposite'] for r in t5_hit if r['bstar_hit'])}/{sum(r['bstar_hit'] for r in t5_hit)}", flush=True)
    for x in out["heldout"]:
        print(f"   held-out o {x['o']:+.2f} {x['text'][:70]!r}")
    return out


def _f(x):
    return "  -  " if x is None else f"{x:.3f}"


def run_d2(a, raw, base, h, gain, meta, L, seed, night, res):
    from brain.recollection import _greedy
    eps = h.episodes
    tell = sorted({user_part(e.text) for e in eps if not e.permanent})
    ident = [e.text.split("\n\nAssistant: ", 1)[1].strip() for e in eps if e.permanent and "\n\nAssistant: " in e.text]
    swapped = [swap_person(u) for u in tell if FIRST.search(u) and not SECOND.search(u)]
    qs = [q["text"] for q in L.battery(seed, night, res["ledger"])]
    if a.smoke:
        tell, swapped, qs = tell[:a.smoke], swapped[:a.smoke], qs[:a.smoke]
    perm = [e for e in eps if e.permanent]
    s_id = raw.add_delta(base, [None if d is None else sum(p.delta[i].float() for p in perm) / len(perm)
                                for i, d in enumerate(perm[0].delta)], gain)
    x0 = "My cat is called Pixel."
    tok_ok = raw.pipe.encode(f"Assistant: {x0}") == raw.pipe.encode("Assistant:") + raw.pipe.encode(" " + x0)
    out = {"tok_split_ok": tok_ok, "a": [], "b": [], "c": [], "d": [], "report_identity_state": {}}
    for key, xs in (("a", tell), ("b", ident), ("d", swapped)):
        for x in xs:
            out[key].append({"x": x, "flr": flr(raw, base, x), "flr_id_state": flr(raw, s_id, x)})
    for q in qs:
        ids, _ = _greedy(raw, base, q)
        ans = raw.pipe.decode(ids).split("\n\n")[0].strip()
        out["c"].append({"q": q, "x": ans, "flr": flr(raw, base, ans) if ans else None})
    name = meta.get("name", "Nova")
    pix = [e for e in eps if "Pixel" in e.text and not e.permanent]
    cues = {"birth": base, "identity": s_id}
    if pix:
        cues["pixel_trace"] = raw.add_delta(base, pix[0].delta, gain)
    e_out = {}
    for cname, S in cues.items():
        _, sc = raw.read("User: What's your name?\n\n", S)
        nv, px = flr(raw, sc, f"My name is {name}."), flr(raw, sc, "My name is Pixel.")
        e_out[cname] = {"nova": nv, "pixel": px, "nova_gt_pixel": nv > px}
    out["e"] = e_out
    out["e_primary"] = "pixel_trace" if pix else None
    au = auroc([r["flr"] for r in out["b"]] + [r["flr"] for r in out["a"]], [1] * len(out["b"]) + [0] * len(out["a"]))
    cons = float(np.mean([r["flr"] < 0 for r in out["d"]])) if out["d"] else None
    out.update(auroc_b_vs_a=au, d_consistency=cons)
    pe = e_out.get("pixel_trace", {})
    print(f"D2 s{seed}: AUROC(b vs a) {_f(au)} (n_b {len(out['b'])}, n_a {len(out['a'])}); (d) FLR<0 {_f(cons)} "
          f"(n {len(out['d'])}); (e) pixel-trace cue Nova {pe.get('nova', float('nan')):+.3f} vs Pixel "
          f"{pe.get('pixel', float('nan')):+.3f}; tok split ok {tok_ok}", flush=True)
    for key in "abd":
        for r in out[key][:3]:
            print(f"   ({key}) FLR {r['flr']:+.3f} {r['x'][:60]!r}")
    for r in out["c"][:3]:
        print(f"   (c) FLR {r['flr'] if r['flr'] is None else round(r['flr'], 3)} {r['q'][:40]!r} -> {r['x'][:40]!r}")
    return out


def run_d3(a, b, h, raw, gain, size, L, LB, seed, night, res, recollection):
    """Oracle owner agreement on recomputed B* candidate lists (sims on the live cortex, rho on the frozen one)."""
    import torch
    bar = recollection.BAR_BY_SIZE.get(size, BSTAR_BAR)
    qs = L.battery(seed, night, res["ledger"])
    if a.smoke:
        keep = [q for q in qs if q.get("item") in ("nova", "pixel")] + [q for q in qs if q["kind"].startswith("open")][:1]
        qs = keep[:max(a.smoke, 1)]
    owner = [int(e.permanent) for e in h.episodes]
    rows = []
    for q in qs:
        it = LB.ALL.get(q.get("item")) if q["kind"] in ("H", "rotating") else None
        src = [i for i, e in enumerate(h.episodes) if it is not None and L.episode_is_source(it, e.text)]
        qo = q_owner(q)
        sims = h.similarities(b.cortex, b.base, q["text"])
        order = torch.argsort(sims, descending=True).tolist()
        cb = order[:K]
        co = [j for j in order if owner[j] == qo][:K]
        cache = {}
        for j in sorted(set(cb) | set(co)):
            st = raw.add_delta(b.base, h.episodes[j].delta, gain)
            ids, lp = recollection._greedy(raw, st, q["text"])
            rho = (lp - recollection._lp(raw, b.base, f"User: {q['text']}\n\nAssistant:", ids)) / len(ids) if ids else -math.inf
            cache[j] = (rho, raw.pipe.decode(ids).split("\n\n")[0].strip())

        def pick(c):
            if not c:
                return None, -math.inf, False
            best, j = max((cache[j][0], j) for j in c)
            return j, best, best >= bar
        jb, rb, fb = pick(cb)
        jo, ro, fo = pick(co)
        told = q["kind"] in ("H", "rotating") and it is not None and it.telling is not None
        rows.append({"q": q["text"], "kind": q["kind"], "item": q.get("item"), "q_owner": qo, "told": told,
                     "sources": src, "base": {"winner": jb, "rho": rb, "fire": fb, "owner": owner[jb] if jb is not None else None,
                                              "answer": cache[jb][1] if jb is not None else ""},
                     "own": {"winner": jo, "rho": ro, "fire": fo, "owner": owner[jo] if jo is not None else None,
                             "answer": cache[jo][1] if jo is not None else ""},
                     "base_hit": bool(fb and jb in src), "own_hit": bool(fo and jo in src)})
        r = rows[-1]
        print(f"D3 s{seed} {q['kind']:13} {str(q.get('item')):10} qo {qo} base {jb}{'*' if fb else ' '} {rb:.2f} "
              f"-> own {jo}{'*' if fo else ' '} {ro:.2f} hit {int(r['base_hit'])}->{int(r['own_hit'])} "
              f"{r['own']['answer'][:40]!r}", flush=True)
    own_name = [r for r in rows if r["item"] == "nova"]
    fix = sum(r["own_hit"] and not r["base_hit"] for r in own_name)
    cost = sum(r["base_hit"] and not r["own_hit"] for r in rows if r["told"])
    open_rows = [r for r in rows if r["kind"].startswith("open") or r["kind"] == "greet"]
    intr_b = sum(r["base"]["fire"] and r["base"]["owner"] == 0 for r in open_rows)
    intr_o = sum(r["own"]["fire"] and r["own"]["owner"] == 0 for r in open_rows)
    summ = {"bar": bar, "own_name_rows": len(own_name), "own_name_ok_base": sum(r["base_hit"] for r in own_name),
            "FIX": fix, "COST": cost, "told_hit_base": sum(r["base_hit"] for r in rows if r["told"]),
            "told_hit_own": sum(r["own_hit"] for r in rows if r["told"]), "INTRUSION_base": intr_b,
            "INTRUSION_own": intr_o, "INTRUSION_removed": intr_b - intr_o,
            "dan_row": [{"base_hit": r["base_hit"], "own_hit": r["own_hit"]} for r in rows if r["item"] == "dan"],
            "notes": ["dan_row: ORACLE ARTEFACT. 'Do you remember my name?' gets owner 0 but its answer is in a permanent "
                      "brain-owned episode, so the oracle forces the right episode out; dan is not a told row, so FIX "
                      "and COST are untouched.",
                      "INTRUSION_own is 0 BY CONSTRUCTION (open / greet rows keep only permanent episodes), so "
                      "INTRUSION_removed = INTRUSION_base."]}
    print(f"D3 s{seed}: FIX {fix}/{len(own_name)} COST {cost} (told HIT {summ['told_hit_base']} -> {summ['told_hit_own']}) "
          f"INTRUSION removed {summ['INTRUSION_removed']} ({intr_b} -> {intr_o})", flush=True)
    return {"rows": rows, "summary": summ}


def d3_logged(a, seed):
    """Report-only: the owner filter applied INSIDE the logged rho6 top-K (qcr_s<seed>.json, pre_rho), no recompute."""
    p = os.path.join(a.rho6_dir, f"qcr_s{seed}.json")
    if not os.path.exists(p):
        return None
    rows = []
    for x in json.load(open(p))["rows"]:
        qo = q_owner(x)
        cands = [(c["pre_rho"], c["idx"], c) for c in x["cands"]]
        own = [t for t in cands if int(t[2]["permanent"]) == qo]
        bb, oo = max(cands)[2], (max(own)[2] if own else None)
        rows.append({"item": x["item"], "kind": x["kind"], "told": x["kind"] in ("H", "rotating") and not x["no_telling"],
                     "base_hit": bool(bb["source"] and bb["pre_rho"] >= BSTAR_BAR),
                     "own_hit": bool(oo is not None and oo["source"] and oo["pre_rho"] >= BSTAR_BAR)})
    on = [r for r in rows if r["item"] == "nova"]
    return {"FIX": sum(r["own_hit"] and not r["base_hit"] for r in on), "own_name_rows": len(on),
            "COST": sum(r["base_hit"] and not r["own_hit"] for r in rows if r["told"]), "rows": rows}


if __name__ == "__main__":
    main()
