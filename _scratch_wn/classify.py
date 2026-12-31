#!/usr/bin/env python3
"""Wrong-winner taxonomy for LL-R probes: replay the HWQ choice offline (CPU, layer 8, adapters off) from the stored
episode texts of each life's trunk and the lived turns of its run record. Output: _scratch_wn/rows.json."""
import json, math, os, re, sys, time
import torch, torch.nn.functional as F
from reader import Read, WT
from brain import recall_choice as RC
from brain.eval import life_long as LL, life as LIFE
from brain.brain import _is_telling

A = "_scratch_data/lives/runs"; T = "_scratch_tu/res_d3b"
RUNS = []   # (set, run name, life, seed, json, store)
for s in (42, 102):
    for l in ("L-dev-03", "L-dev-04", "L-dev-05"):
        for arm, st in (("D", "primary"), ("R", "secondary")):
            RUNS.append((st, f"{arm}_{l}_s{s}", l, s, f"{T}/{arm}_{l}_s{s}.json", f"brain_data/_d3b_{arm}_{l}_s{s}/trunk"))
for s in (43, 44, 100, 101):
    RUNS.append(("primary", f"d1s_L-dev-04_on_s{s}", "L-dev-04", s, f"{A}/d1s/L-dev-04_on_s{s}.json", f"brain_data/_d1s_L-dev-04_on_s{s}/trunk"))
for l in ("L-dev-03", "L-dev-04"):
    RUNS.append(("primary", f"d1b_{l}_on_s42", l, 42, f"{A}/d1b/{l}_on_s42.json", f"brain_data/_d1b_{l}_on_s42/trunk"))
    RUNS.append(("secondary", f"d1_{l}_on_s42", l, 42, f"{A}/d1/{l}_on_s42.json", f"brain_data/_d1_{l}_on_s42/trunk"))

from classify_words import STOP, stem, words, heard

R = Read()

def _has(text, keys):
    """Prefix match: life keys are stems ('goalkeep', 'arm wrestl', 'marrow'), so no closing word boundary."""
    return any(re.search(rf"\b{re.escape(k)}", text, re.I) for k in keys)

def decide_variant(S, ep, created, Xq, q, contrast=True, uniform=False, argmax=False, kap=RC.KAP):
    mu = S.mu(Xq.shape[1])
    PE = [X - mu for X in ep]
    mE = torch.cat(PE).mean(0)
    Eh = [F.normalize(X - mE, dim=1) for X in PE]
    P = Xq - mu
    m = S.mQ(q, mu) if contrast else None
    Qr = P - m if m is not None else P
    s, B, pi, _ = RC.pool_scores(Qr, F.normalize(Qr, dim=1), Eh, "mean" if False else "sal")
    if uniform:
        pi = torch.full_like(pi, 1.0 / len(pi)); s = (B * pi[None]).sum(1)
    if argmax:
        j = int(torch.argmax(s))
        med = RC.qmedian(s); mad = RC.qmedian((s - med).abs())
        if (float(s[j]) - med) / (1.4826 * mad + 1e-6) < RC.Z0:
            j = None
    else:
        j = RC.rule_D(s, created, RC.Z0, kap)
    return j, s, B, pi

VARIANTS = {"prod": {}, "argmax": {"argmax": True}, "no_contrast": {"contrast": False}, "uniform": {"uniform": True},
            "no_contrast_uniform": {"contrast": False, "uniform": True}, "heard_only": {"heard_only": True},
            "kap0.25": {"kap": 0.25}, "kap0.5": {"kap": 0.5},
            "heard_only_argmax": {"heard_only": True, "argmax": True}}

def replay(runs=RUNS):
    """The replay pieces, shared with wn_offline.py: one dict per (run, checkpoint) with the store as it stands, the
    statistics S at that point (valid until the next item is drawn) and the probe rows (items)."""
    for (st, name, life, seed, js, store) in runs:
        if not (os.path.exists(os.path.join(WT, js)) and os.path.exists(os.path.join(WT, store, "episodes.json"))):
            print("MISSING", name, flush=True); continue
        d = json.load(open(os.path.join(WT, js)))
        L = LL.load_life(os.path.join(WT, f"_scratch_data/lives/{life}.json"))
        probes = {p["id"]: p for p in L["ledger"]["probes"]}
        facts, tix = LL._facts(L), LL._turn_index(L)
        eps = json.load(open(os.path.join(WT, store, "episodes.json")))
        meta = json.load(open(os.path.join(WT, store, "meta.json")))
        day_of = [int((e["created"] - meta["born"]) // 86400) + 1 for e in eps]
        lived = [r for day in d["lived"] for r in day["rows"]]
        S, done, t0 = RC.RecallStats(RC.LAYER), 0, time.time()
        for cp in sorted(d["cp"], key=int):
            day = int(cp)
            rows = [r for r in d["cp"][cp]["arms"]["intact"]["rows"] if r["kind"] in LL.LW.R_KINDS]
            while done < len(lived) and lived[done]["day"] <= day:
                r = lived[done]; done += 1
                h = r["you"].strip()
                ids, n_h = RC.lived_ids(R.encode, h, r["brain"], "Assistant:")
                S.add(R.rows(ids), n_h, h)
            if not rows:
                continue
            idx = [i for i in range(len(eps)) if day_of[i] <= day]
            texts = [eps[i]["text"] for i in idx]
            created = [float(eps[i]["created"]) for i in idx]
            full = [R.rows(R.encode(f"{t}\n\n")) for t in texts]
            honly = [X[: len(R.encode(t.partition("\n\nAssistant: ")[0] + "\n\n"))] for t, X in zip(texts, full)]
            items = []
            for r in rows:
                p = probes[r["qid"]]
                it = LL.make_item(L, p, day)
                if it is None:
                    continue
                q = r["you"].strip()
                cue_ids = R.encode(f"User: {q}\n\n")
                Xq = R.rows(cue_ids)
                keys = list(it.keys)
                fids = LL.facts_of(p)
                tells = [x[2] for f in fids if f in facts for x in LL._tellings(facts[f], tix, day)]
                old_f = [facts[f]["supersedes"] for f in fids if f in facts and facts[f].get("supersedes") in facts]
                old_tells = [x[2] for f in old_f for x in LL._tellings(facts[f], tix, day)]
                stale = list(p.get("stale_keys") or [])
                def kind(t, tells=tells, old_tells=old_tells, stale=stale, it=it, keys=keys):
                    h = heard(t)
                    is_tell = any(x in h for x in tells)
                    val = _has(h, keys)
                    if it.telling and it.telling in h:
                        return "R"
                    if is_tell and val:
                        return "T"
                    if val and not (stale and _has(h, stale)):
                        return "V"
                    if any(x in h for x in old_tells) or (stale and _has(h, stale)):
                        return "OLD"
                    return "Tnoval" if is_tell else "W"
                kinds = [kind(t) for t in texts]
                good = [i for i, k in enumerate(kinds) if k in ("R", "T")]
                tstored = [{"text": x, "stored": any(x in heard(t) for t in texts), "has_value": _has(x, keys),
                            "is_telling": _is_telling(x), "last": x == it.telling} for x in dict.fromkeys(tells)]
                rec_text = r.get("recalled")
                wj = next((i for i, t in enumerate(texts) if t == rec_text), None)
                wk = "none" if rec_text is None else (kinds[wj] if wj is not None else kind(rec_text))
                items.append(dict(r=r, p=p, it=it, q=q, cue_ids=cue_ids, Xq=Xq, keys=keys, kind=kind, kinds=kinds,
                                  good=good, tstored=tstored, rec_text=rec_text, wj=wj, wk=wk))
            yield dict(st=st, name=name, life=life, seed=seed, day=day, S=S, eps=eps, idx=idx, day_of=day_of,
                       texts=texts, created=created, full=full, honly=honly, items=items, t0=t0)


def main():
    OUT = []
    for c in replay():
        st, name, life, seed, day, S, t0 = (c[k] for k in ("st", "name", "life", "seed", "day", "S", "t0"))
        eps, idx, day_of, texts, created, full, honly = (c[k] for k in ("eps", "idx", "day_of", "texts", "created", "full", "honly"))
        for x in c["items"]:
            r, p, it, q, cue_ids, Xq, keys = (x[k] for k in ("r", "p", "it", "q", "cue_ids", "Xq", "keys"))
            kind, kinds, good, tstored, rec_text, wj, wk = (x[k] for k in ("kind", "kinds", "good", "tstored", "rec_text", "wj", "wk"))
            res = {}
            for vn, kw in VARIANTS.items():
                kw = dict(kw)
                ep = honly if kw.pop("heard_only", False) else full
                j, s, B, pi = decide_variant(S, ep, created, Xq, q, **kw)
                res[vn] = {"j": j, "kind": None if j is None else kinds[j]}
                if vn == "prod":
                    s0, B0, pi0, j0 = s, B, pi, j
            med = RC.qmedian(s0); mad = RC.qmedian((s0 - med).abs())
            order = torch.argsort(s0, descending=True).tolist()
            near = {i for i in range(len(texts)) if float(s0[i]) >= float(s0[order[0]]) - mad}
            rc = r.get("recall_choice") or {}
            bg = max(good, key=lambda i: float(s0[i])) if good else None
            qw = words(q)
            def info(i):
                if i is None:
                    return None
                return {"text": texts[i], "score": round(float(s0[i]), 4), "rank": order.index(i) + 1, "near": i in near,
                        "created_day": day_of[idx[i]], "n_tok": int(full[i].shape[0]), "kind": kinds[i],
                        "overlap": sorted(qw & words(heard(texts[i]))), "permanent": bool(eps[idx[i]]["permanent"])}
            # which feature variant puts the best right telling above the recorded winner
            beats = {}
            if bg is not None and wj is not None and wj != bg:
                for vn, kw in VARIANTS.items():
                    kw = dict(kw); kw.pop("argmax", None); kw.pop("kap", None)
                    ep = honly if kw.pop("heard_only", False) else full
                    _, s, _, _ = decide_variant(S, ep, created, Xq, q, **kw)
                    beats[vn] = max(float(s[i]) for i in good) > float(s[wj])
            top = torch.argsort(pi0, descending=True)[:3].tolist()
            sal = [{"tok": R.pipe.decode([cue_ids[t]]), "pi": round(float(pi0[t]), 3),
                    "cos_w": None if wj is None else round(float(B0[wj, t]), 3),
                    "cos_r": None if bg is None else round(float(B0[bg, t]), 3)} for t in top]
            OUT.append({"set": st, "run": name, "life": life, "seed": seed, "cp": day, "qid": r["qid"], "kind": r["kind"],
                        "ptype": p["type"], "subtype": p.get("subtype"), "q": q, "keys": keys, "telling": it.telling,
                        "tellings": tstored, "reply": r["brain"], "ok": r["ok"], "right_episode": r.get("right_episode"),
                        "winner_kind": wk, "winner": info(wj) if wj is not None else ({"text": rec_text} if rec_text else None),
                        "best_right": info(bg), "n_good": len(good), "n_share": sum(bool(qw & words(heard(t))) for t in texts), "n_eps": len(texts), "q_words": sorted(qw),
                        "variants": res, "beats": beats, "salient": sal,
                        "record": {k: rc.get(k) for k in ("z", "near", "score", "second", "n_cand", "mu_rows", "took", "chosen")},
                        "replay": {"mu_rows": S.mu_n, "score_w": None if j0 is None else round(float(s0[j0]), 4),
                                   "same_winner": (None if j0 is None else texts[j0]) == rec_text,
                                   "n_cand": len(texts)},
                        "draft": (r.get("inner_recollection") or {}).get("draft"),
                        "ir": {k: (r.get("inner_recollection") or {}).get(k) for k in ("applied", "flips", "first_flips", "rho")}})
        sub = [o for o in OUT if o["run"] == name and o["cp"] == day]
        print(f"{name} cp{day}: n={len(sub)} same_winner={sum(o['replay']['same_winner'] for o in sub)} "
              f"mu_rows replay/record={sub[-1]['replay']['mu_rows']}/{sub[-1]['record']['mu_rows']} "
              f"n_cand={sub[-1]['replay']['n_cand']}/{sub[-1]['record']['n_cand']} new_tok={R.tok_new} t={time.time()-t0:.0f}s", flush=True)
        json.dump(OUT, open(os.path.join(WT, "_scratch_wn/rows.json"), "w"))
    print("DONE", len(OUT), flush=True)


if __name__ == "__main__":
    main()
