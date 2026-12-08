# Capability: Self and identity
# Record: brain/research/2026-12-08-owner-matched-recall-prereg.md (the owner read o(text) for recollection_boundary="owner")
# Expected-fail: partly: the abstract self/other tag is MISSING (PREREQUISITES.md Self and identity); D1 found a SURFACE
#   owner code only (crossed transfer 0.000), so this fitted read is a declared scaffold, not the tag
"""Fit the owner probe o(text) on the 12 B* homes s200-211 ONLY and save it to brain/recollection_owner.pt.

D1's construction (brain/experiments/owner_code_probe.py, reused, not re-derived): every first-person telling (no
second-person word) of the homes, deduplicated by fact id, in the four cells {User, Assistant} x {1st, 2nd person};
owner = source XOR person (1 = brain-owned). Feature = the frozen cortex's end-of-text matrix-state delta (delta_feats:
read `text\\n\\n` from the birth state, layer l's matrix delta, flattened). Dev split = 20 % of the fact groups
(RandomState(1234)), layer = argmax dev-fold T1 AUROC (ties -> lower layer). Probe = GramProbe (PCA <= 256 on the
training rows, standardise, ridge-logistic lam 1.0).

Additions the spec names ("tellings and identity items"): each home's permanent identity episodes (stored text,
deduplicated by text; owner 1, group = its question) join the pool as brain-owned items. They are not in D1's T1 (cells
only) and so do not move the layer choice; they are in the held-out (out-of-fold) read and in the final fit.

Final probe: fitted on ALL items (dev + pool tellings in cells + identity items) at the chosen layer; the PCA, the
standardisation and the centring are linear, so they are folded into one weight vector w (D floats) and a bias b:
o(x) = x . w + b on the flat layer-l matrix delta x (checked against GramProbe.decision to 1e-6 relative). Question
stimuli are read as "User: <question>" (D1's T5 question read).

    python -m brain.experiments.fit_owner_probe [--model 1.5b --device cuda] [--out brain/recollection_owner.pt]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

import numpy as np

from brain.experiments.owner_code_probe import (CELLS, DEV_FRAC, FIRST, NFOLD, ROOT, SECOND, GramProbe, auroc, cell_labels,
                                                cell_text, d1_tests, delta_feats, fact_id, gram, group_folds, swap_person,
                                                user_part)

LIFE_GLOB = os.path.join(ROOT, "_scratch/brainv2/aws/20261204-0[67]*/bstarB_s2*.json.json")
SEEDS = tuple(range(200, 212))
OUT = os.path.join(ROOT, "brain/recollection_owner.pt")


def homes(life_glob):
    out = []
    for lp in sorted(glob.glob(life_glob)):
        d = json.load(open(lp))
        if d["seed"] not in SEEDS:
            continue
        out.append((d["seed"], lp, os.path.join(os.path.dirname(lp), "work", f"bstarB_s{d['seed']}", "trunk"), d))
    out.sort(key=lambda t: t[0])
    if [t[0] for t in out] != list(SEEDS):
        raise SystemExit(f"expected the 12 B* homes s200-211, found {[t[0] for t in out]}")
    return out


def collect(hs):
    """collect_stimuli of D1 over the B* homes, plus the identity items (permanent episodes, deduplicated by text)."""
    facts, ident, seen = [], {}, set()
    for seed, _, home, d in hs:
        for e in json.load(open(os.path.join(home, "episodes.json"))):
            if e.get("permanent"):
                ident.setdefault(e["text"], []).append(seed)
                continue
            u = user_part(e["text"])
            fid, grp = fact_id(d["ledger"], u)
            if fid in seen:
                continue
            seen.add(fid)
            if FIRST.search(u) and not SECOND.search(u):
                facts.append({"fid": fid, "group": grp, "text": u, "swapped": swap_person(u)})
    return facts, ident


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--life-glob", default=LIFE_GLOB)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args(argv)
    import torch
    from brain import recollection
    from brain.brain import BIRTH
    from brain.cortex import Cortex, model_size, resolve_model
    hs = homes(a.life_glob)
    for _, _, home, _ in hs:
        m = json.load(open(os.path.join(home, "meta.json")))
        if model_size(m.get("cortex_model")) != a.model.lower():
            raise SystemExit(f"{home}: cortex {m.get('cortex_model')} != --model {a.model}")
    raw = Cortex(model_path=resolve_model(a.model), device=a.device)
    size = model_size(raw.model_name)
    with torch.no_grad():
        _, base = raw.read(BIRTH, None)
    L = len(base) // 3
    facts, ident = collect(hs)
    groups = sorted({f["group"] for f in facts})
    perm = np.random.RandomState(1234).permutation(len(groups))
    n_dev = max(2, int(math.ceil(DEV_FRAC * len(groups))))
    dev_groups = {groups[p] for p in perm[:n_dev]}
    for f in facts:
        f["dev"] = f["group"] in dev_groups
    print(f"fit: {len(hs)} homes s{SEEDS[0]}-s{SEEDS[-1]}; {len(facts)} first-person facts ({len(groups)} groups, {n_dev} dev);"
          f" {len(ident)} identity items", flush=True)
    for f in facts:
        print(f"   {'DEV ' if f['dev'] else '    '}{f['fid'][:14]:14} {f['text'][:60]!r} -> {f['swapped'][:60]!r}")
    for t, ss in ident.items():
        print(f"   ID  {t[:70]!r} (homes {len(ss)})")

    items, feats = [], []

    def add(text, **lab):
        items.append({"text": text, **lab})
        with torch.no_grad():
            feats.append(delta_feats(raw, base, text))
        return len(items) - 1

    def add_cells(fs):
        return [add(cell_text(c, f["text"], f["swapped"]), cell=c, fid=f["fid"], group=f["group"], **cell_labels(c))
                for f in fs for c in CELLS]

    rs = np.random.RandomState(7)

    def shuffled_labels(idx):   # D1's control
        sh = {}
        for c in CELLS:
            ii = [i for i in idx if items[i]["cell"] == c]
            lab = np.array([n % 2 for n in range(len(ii))])
            rs.shuffle(lab)
            sh.update({i: int(v) for i, v in zip(ii, lab)})
        return sh

    # ---- layer choice on the dev fold (D1: T1 on the dev cells, GroupKFold(min(5, n_dev)))
    dev = add_cells([f for f in facts if f["dev"]])
    Gd = gram(feats, dev)
    kd = min(NFOLD, len(dev_groups))
    dev_t1 = [d1_tests(Gd[l], items, dev, kd, shuffled_labels(dev))["T1"] for l in range(L)]
    chosen = int(np.argmax([x if x is not None else -1 for x in dev_t1]))
    print(f"dev T1 per layer: {[round(x, 3) if x is not None else None for x in dev_t1]} -> layer {chosen}", flush=True)
    for i in dev:   # keep only the chosen layer (memory)
        feats[i] = feats[i][chosen:chosen + 1].clone()
    pool = add_cells([f for f in facts if not f["dev"]])
    for i in pool:
        feats[i] = feats[i][chosen:chosen + 1].clone()
    idn = []
    for t in ident:
        idn.append(add(t, cell="ID", group="id:" + user_part(t), owner=1, kind="identity"))
        feats[idn[-1]] = feats[idn[-1]][chosen:chosen + 1].clone()
    allidx = dev + pool + idn
    G = gram(feats, allidx)[0]
    loc = {i: n for n, i in enumerate(allidx)}
    items_l = {loc[i]: items[i] for i in allidx}
    # ---- held-out on these homes: (1) D1's tests on the pool cells (tellings), (2) out-of-fold over pool + identity
    pool_l = [loc[i] for i in pool]
    k = min(NFOLD, len({items[i]["group"] for i in pool}))
    sh = {loc[i]: v for i, v in shuffled_labels(pool).items()}
    t = d1_tests(G, items_l, pool_l, k, sh)
    ho = pool_l + [loc[i] for i in idn]
    folds = group_folds([items_l[j]["group"] for j in ho], k)
    oof = {}
    for f in range(k):
        tr = [j for j, fo in zip(ho, folds) if fo != f]
        te = [j for j, fo in zip(ho, folds) if fo == f]
        if te:
            oof.update(zip(te, GramProbe(G, tr, [items_l[j]["owner"] for j in tr]).decision(G, te)))
    au_all = auroc([oof[j] for j in ho], [items_l[j]["owner"] for j in ho])
    print(f"held-out @L{chosen} (pool {len(pool)} cells items, GroupKFold {k}): T1 {t['T1']:.3f} (fold-mean "
          f"{t['T1_foldmean']:.3f}) T2a {t['T2a']:.3f} T2b {t['T2b']:.3f} source {t['source']:.3f} person "
          f"{t['person']:.3f} shuffled {t['shuffled']:.3f}", flush=True)
    print(f"held-out @L{chosen} pool + identity (out-of-fold, {len(ho)} items): AUROC {au_all:.3f}; identity o "
          + ", ".join(f"{oof[loc[i]]:+.2f} {items[i]['text'][6:30]!r}" for i in idn), flush=True)
    # ---- final probe on every item; fold PCA + standardise + centring into (w, b)
    tr = list(range(len(allidx)))
    y = [items_l[j]["owner"] for j in tr]
    P = GramProbe(G, tr, y)
    X = torch.stack([feats[i][0] for i in allidx]).double()      # (n, D)
    xbar = X.mean(0)
    v = (X - xbar).T @ torch.from_numpy(P.P @ (P.w / P.sd))      # (D,)
    bias = float(P.b - (P.mu / P.sd) @ P.w - xbar @ v)
    o_fold = (X @ v + bias).numpy()
    o_gram = P.decision(G, tr)
    err = float(np.max(np.abs(o_fold - o_gram)) / (np.max(np.abs(o_gram)) + 1e-12))
    print(f"final probe: {len(tr)} items, PCA dims {P.r}, train AUROC {auroc(o_gram, y):.3f}; folded-weights check max rel "
          f"err {err:.2e}", flush=True)
    if err > 1e-6:
        raise SystemExit("folded weights disagree with the Gram probe")
    probe = {"layer": chosen, "weight": v.float(), "bias": bias, "size": size, "model": raw.model_name, "dim": int(v.numel()),
             "recipe": {"feature": "brain.recollection.owner_score: read text + '\\n\\n' from the birth state (BIRTH) on the "
                                   "frozen cortex; x = matrix_delta(state, base)[3*layer+1].flatten().float(); o = x.w + b",
                        "question_stimulus": "User: <question>", "sign": "o > 0 = brain-owned",
                        "pca": f"GramProbe PCA ({P.r} dims) + standardise folded into weight/bias",
                        "lambda": 1.0, "dev_rule": "argmax dev-fold T1 AUROC (D1)",
                        "train": "dev + pool tellings in the 4 cells + identity items"},
             "pca": {"dims": P.r, "folded": True},
             "n_items": {"cells": len(dev) + len(pool), "identity": len(idn), "facts": len(facts), "dev_groups": n_dev,
                         "total": len(tr)},
             "homes": [os.path.relpath(h, ROOT) for _, _, h, _ in hs], "seeds": list(SEEDS),
             "dev_T1_per_layer": dev_t1,
             "heldout": {"T1": t["T1"], "T1_foldmean": t["T1_foldmean"], "T2a": t["T2a"], "T2b": t["T2b"],
                         "shuffled": t["shuffled"], "pool_plus_identity_auroc": au_all,
                         "identity_oof": {items[i]["text"]: float(oof[loc[i]]) for i in idn}}}
    torch.save(probe, a.out)
    print(f"wrote {a.out}", flush=True)
    # ---- the deployed read must reproduce the fit (fresh load, fresh base)
    recollection._OWNER.clear()
    recollection.OWNER_PATH = a.out
    chk = [allidx[n] for n in np.linspace(0, len(allidx) - 1, 6).astype(int)]
    for i in chk:
        o_dep = recollection.owner_score(raw, items[i]["text"])
        o_fit = float(o_fold[loc[i]])
        print(f"   deploy check o {o_dep:+.4f} vs fit {o_fit:+.4f} {items[i]['text'][:50]!r}")
        # the fp16 cuda cortex is not bit-deterministic (two reads of one text differ by ~1e-3 per state element,
        # ~0.03 in o): the check is the sign and a 2 % / 0.05 tolerance, not bit equality
        if np.sign(o_dep) != np.sign(o_fit) or abs(o_dep - o_fit) > max(0.05, 0.02 * abs(o_fit)):
            raise SystemExit("owner_score does not reproduce the fit")
    for q in ("What's your name?", "Who are you?", "What is my cat called?", "What car do I drive?", "Do you remember my name?"):
        print(f"   o(User: {q}) {recollection.owner_score(raw, f'User: {q}'):+.3f}")


if __name__ == "__main__":
    main()
