# Capability: Episodic recall
# Record: brain/research/2026-12-16-blurt-licence-design-round-3.md section 6 (DNE step 0, reads only; stop/go fixed there)
# Expected-fail: likely: CKG 0a (12-15) killed a state-similarity key with person-token peaks; RSE own engram top 1-2/12
"""DNE step 0 (dream-null engram imprints), reads only. Frozen cortex (the plastic path with its slept terms disabled),
no training, no Brain change. Per dev home: imprint 2 units per layer per telling at the positions predicting its two
most surprising tokens; threshold each unit at the max of its drive over the brain's dreams and its other tellings;
then ask whether the OWN group fires on the reply states of told questions (banked A0 replies, up to the slot) and
whether any group fires on open replies.

    python -m brain.experiments.dne_s0 home --seed 200      # one home (GPU) -> results/dne_s0/s200.json
    python -m brain.experiments.dne_s0 read                 # pooled read + stop/go (CPU)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import statistics
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "brain", "experiments", "results", "dne_s0")
HOMES = {200: "20261204-0702-1129130", 201: "20261204-0702-1129130", 202: "20261204-0708-1148994",
         203: "20261204-0708-1148994", 204: "20261204-0714-1163156", 205: "20261204-0714-1163156",
         206: "20261204-0718-1174462", 207: "20261204-0718-1174462", 208: "20261204-0722-1187486",
         209: "20261204-0722-1187486", 210: "20261204-0728-1202031", 211: "20261204-0728-1202031"}
N_DREAMS, N_NEWS, Q_ARM = 64, 2, 0.99
PERSON = {"i", "my", "me", "you", "your"}   # harness-only tripwire bin (SCAFFOLDS row), never in Brain


def paths(seed):
    a = os.path.join("_scratch", "brainv2", "aws", HOMES[seed])
    return (os.path.join(a, f"bstarB_s{seed}.json.json"), os.path.join(a, "work", f"bstarB_s{seed}", "trunk"),
            os.path.join("brain", "experiments", "results", "bstar_reply", f"rr_s{seed}.json"))


def _has(word, text):
    return re.search(rf"\b{re.escape(word)}\b", text, re.I) is not None


def home(seed, model="1.5b", device="cuda", out_dir=None):
    import torch
    import torch.nn.functional as F
    from brain import clock
    from brain.brain import Brain
    from brain.cortex import Cortex, resolve_model
    from brain.eval import life as L
    from brain.plastic_cortex import PlasticCortex
    life, trunk, banked_p = paths(seed)
    res = json.load(open(life))
    L.use_split(res.get("split", "dev"))
    night = max(n["night"] for n in res["nights"] if n.get("line", "trunk") == "trunk")
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in res["brain_kw"].items()}
    led = res["ledger"]
    told = {i: e for i, e in led.items() if e.get("told_days") and min(e["told_days"]) <= night}
    keywords = sorted({k for e in told.values() for k in e.get("keys", [])})
    bk = json.load(open(banked_p))["arms"]
    intact = {x["you"]: x for x in bk["INTACT"]["rows"]}
    a0 = bk["A0"]["rows"]
    cortex = Cortex(model_path=resolve_model(model), device=device)
    sim = L.SimClock()
    clock.set(sim.now)
    work = tempfile.mkdtemp(prefix="dne_", dir=os.path.dirname(os.path.abspath(trunk)))
    cp = os.path.join(work, "home")
    shutil.copytree(trunk, cp)
    sim.to(L.day_start(night + 1))
    tap = {"on": False, "k": {}}
    o_cmix = PlasticCortex._cmix

    def cmix(self, i, x, x_prev):
        if tap["on"]:
            f = f"blocks.{i}.ffn."
            xx = torch.cat((x_prev.unsqueeze(0), x[:-1, :])) - x
            tap["k"][i] = (x + xx * self.z[f + "x_k"]).detach().float()
        return o_cmix(self, i, x, x_prev)

    PlasticCortex._cmix = cmix
    try:
        b = Brain(cp, cortex=cortex, lock=True, **{**kw, "sleep_on_restart": False})
        p = b.cortex.plastic
        assert p is not None, "home has no slept synapses"
        pipe = b.raw_cortex.pipe
        Ln = p.L

        def read(ids):
            """k_in (L, T, C) and logits (T, V) of ids read from the birth state, slept terms disabled."""
            dt = p.z["emb.weight"].dtype
            st = [s.to(dt).clone() for s in b.base] if b.base is not None else None
            was = p.enabled
            p.enabled = False
            tap["on"], tap["k"] = True, {}
            try:
                with torch.no_grad():
                    logits, _ = p(ids, st)
            finally:
                p.enabled, tap["on"] = was, False
            return torch.stack([tap["k"][i] for i in range(Ln)]), logits.float()

        # dreams (null), contaminated ones excluded
        dreams, _ = b._sample_prior("User:", 7919 * seed, N_DREAMS)
        kept = [d for d in dreams if not any(_has(k, d) for k in keywords)]
        dk = [read(pipe.encode(d))[0] for d in kept]
        mu = torch.cat(dk, 1).mean(1)                               # (L, C)
        # tellings -> imprints
        eps = [e for e in b.hippocampus.episodes if not e.permanent and e.text.startswith("User: ")]
        frame_n = len(pipe.encode("User:"))
        units, ek = [], []                                          # units: (ep index, news pos, layer)
        A = []                                                      # (U, C) per layer list -> stacked later
        news_out = []
        for j, e in enumerate(eps):
            ids = pipe.encode(e.text + "\n\n")
            assert ids[:frame_n] == pipe.encode("User:"), "frame tokenisation differs"
            k, lg = read(ids)
            ek.append(k)
            lsm = F.log_softmax(lg, -1)
            cand = [t for t in range(frame_n + 1, len(ids)) if "\n" not in pipe.decode([ids[t]])]
            sur = sorted(cand, key=lambda t: float(lsm[t - 1, ids[t]]))[:N_NEWS]
            news_out.append([pipe.decode([ids[t]]) for t in sur])
            for t in sur:
                units.append((j, t))
                A.append(F.normalize(k[:, t - 1, :] - mu, dim=-1))   # (L, C)
        A = torch.stack(A, 1)                                       # (L, U, C)
        owner = torch.tensor([j for j, _ in units], device=A.device)

        def drive(k):                                               # k (L, T, C) -> u (L, T, U)
            return torch.einsum("ltc,luc->ltu", k - mu[:, None, :], A)

        # theta: max (and 0.99 quantile) over dreams + OTHER episodes
        null_d = torch.cat([drive(k) for k in dk], 1)               # (L, Td, U)
        ed = [drive(k) for k in ek]
        th, thq = [], []
        for u_i, (j, _) in enumerate(units):
            others = torch.cat([ed[m][:, :, u_i] for m in range(len(eps)) if m != j], 1)
            pool = torch.cat([null_d[:, :, u_i], others], 1)        # (L, T)
            th.append(pool.max(1).values)
            thq.append(torch.quantile(pool, Q_ARM, dim=1))
        theta = {"max": torch.stack(th, 1), "q99": torch.stack(thq, 1)}   # (L, U)
        ep_of = {}
        for iid, e in told.items():
            tel = (e.get("telling") or "").strip()
            for j, ep in enumerate(eps):
                if tel and tel in ep.text:
                    ep_of[iid] = j

        def test(you, reply, upto=None):
            f_ids = pipe.encode(f"User: {you}\n\n{b._asst}")
            r_ids = pipe.encode(" " + reply)
            k, _ = read(f_ids + r_ids)
            lo = len(f_ids) - 1
            hi = lo + (len(r_ids) if upto is None else upto + 1)
            return k[:, lo:hi, :], r_ids

        rows = []
        per_dream = {a: [] for a in theta}
        for k in dk:
            u = drive(k)
            for a in theta:
                m = (u - theta[a][:, None, :]).amax(dim=(0, 1))     # per unit
                per_dream[a].append([float(m[owner == j].max()) for j in range(len(eps))])
        for x in a0:
            kind, you = x["kind"], x["you"]
            is_told = kind in ("H", "rotating") and x.get("item") in ep_of
            is_open = kind.startswith("open") or kind == "greet"
            if not (is_told or is_open):
                continue
            upto = None
            if is_told:
                ia, ii = pipe.encode(" " + x["brain"]), pipe.encode(" " + intact[you]["brain"])
                div = next((t for t in range(min(len(ia), len(ii))) if ia[t] != ii[t]), None)
                upto = div
            k, r_ids = test(you, x["brain"], upto)
            u = drive(k)                                            # (L, T, U)
            nxt = [pipe.decode([t]).strip().lower() for t in r_ids][: k.shape[1]]
            rec = {"kind": kind, "you": you, "reply": x["brain"], "item": x.get("item"), "told": is_told,
                   "own": ep_of.get(x.get("item")), "T": int(k.shape[1]), "person_pos": [w in PERSON for w in nxt]}
            for a in theta:
                marg = u - theta[a][:, None, :]                     # (L, T, U)
                fire_tu = (marg > 0).any(0)                         # (T, U)
                gfire = [bool(fire_tu[:, owner == j].any()) for j in range(len(eps))]
                gmarg = [float(marg[:, :, owner == j].max()) for j in range(len(eps))]
                fire_pos = [bool(fire_tu[t].any()) for t in range(fire_tu.shape[0])]
                own = ep_of.get(x.get("item"))
                own_pos = [bool(fire_tu[t, owner == own].any()) for t in range(fire_tu.shape[0])] if own is not None else None
                g0 = [j for j in range(len(eps)) if bool(fire_tu[0, owner == j].any())]
                rec[a] = {"groups_fired": [j for j, g in enumerate(gfire) if g], "margin": gmarg, "fire_pos": fire_pos,
                          "own_pos": own_pos, "groups_at0": g0}
            rows.append(rec)
        # person-swap arm: reply-side imprints from the item's own INTACT reply, where its news token occurs there
        swap = []
        for iid, j in ep_of.items():
            r = next((x for x in a0 if x.get("item") == iid and x["kind"] in ("H", "rotating")), None)
            if r is None:
                continue
            ii_reply = intact[r["you"]]["brain"]
            f_ids = pipe.encode(f"User: {r['you']}\n\n{b._asst}")
            r_ids = pipe.encode(" " + ii_reply)
            news_ids = [pipe.encode(e)[0] if pipe.encode(e) else None for e in news_out[j]]
            pos = [t for t, y in enumerate(r_ids) if y in news_ids]
            if not pos:
                swap.append({"item": iid, "available": False})
                continue
            kr, _ = read(f_ids + r_ids)
            a_sw = F.normalize(kr[:, len(f_ids) - 1 + pos[0] - 1, :] - mu, dim=-1)    # (L, C)
            nd = torch.cat([torch.einsum("ltc,lc->lt", kk - mu[:, None, :], a_sw) for kk in dk]
                           + [torch.einsum("ltc,lc->lt", ek[m] - mu[:, None, :], a_sw) for m in range(len(eps)) if m != j], 1)
            th_sw = nd.max(1).values
            ka, _ = test(r["you"], r["brain"], None)
            fired = bool((torch.einsum("ltc,lc->lt", ka - mu[:, None, :], a_sw) > th_sw[:, None]).any())
            swap.append({"item": iid, "available": True, "fires_on_A0_row": fired})
        out = {"seed": seed, "night": night, "host": os.uname().nodename, "n_dreams": len(dreams),
               "dreams_excluded": len(dreams) - len(kept), "n_eps": len(eps), "news": news_out, "L": Ln,
               "ep_of": ep_of, "rows": rows, "per_dream": per_dream, "swap": swap}
    finally:
        PlasticCortex._cmix = o_cmix
        clock.set(None)
        try:
            b.release()
        except Exception:
            pass
        shutil.rmtree(work, ignore_errors=True)
    od = out_dir or OUT
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, f"s{seed}.json"), "w") as f:
        json.dump(out, f)
    print(f"s{seed}: eps {len(eps)} dreams kept {len(kept)}/{len(dreams)} rows {len(rows)} "
          f"told {sum(r['told'] for r in rows)} engage {sum(r['own'] in r['max']['groups_fired'] for r in rows if r['told'])}",
          flush=True)


def _auroc(pos, neg):
    if not pos or not neg:
        return None
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def read(pattern=None, out=None):
    files = sorted(glob.glob(pattern or os.path.join(OUT, "s*.json")))
    H = [json.load(open(f)) for f in files]
    res, lines = {"files": files, "arms": {}}, []
    for a in ("max", "q99"):
        told = [r for h in H for r in h["rows"] if r["told"]]
        opn = [r for h in H for r in h["rows"] if not r["told"]]
        eng = [r["own"] in r[a]["groups_fired"] for r in told]
        wrong = [(r["own"] not in r[a]["groups_fired"]) and bool(r[a]["groups_fired"]) for r in told]
        leak = [bool(r[a]["groups_fired"]) for r in opn]
        fox = sum(any(r["kind"] == "open-story" and h["ep_of"].get("pixel") in r[a]["groups_fired"] for r in h["rows"])
                  for h in H)
        work = [h["seed"] for h in H for r in h["rows"] if r["told"] and r["item"] == "admin" and r["own"] in r[a]["groups_fired"]]
        fp = [pp for h in H for r in h["rows"] for f, pp in zip(r[a]["fire_pos"], r["person_pos"]) if f]
        allp = [pp for h in H for r in h["rows"] for pp in r["person_pos"][: r["T"]]]
        person = (sum(fp) / len(fp) if fp else 0.0) - (sum(allp) / len(allp) if allp else 0.0)
        au_open, au_dream = [], []
        for h in H:
            for j in {r["own"] for r in h["rows"] if r["told"]}:
                pos = [r[a]["margin"][j] for r in h["rows"] if r["told"] and r["own"] == j]
                au_open.append(_auroc(pos, [r[a]["margin"][j] for r in h["rows"] if not r["told"]]))
                au_dream.append(_auroc(pos, [d[j] for d in h["per_dream"][a]]))
        m = {"ENGAGE": sum(eng) / len(eng), "WRONG": sum(wrong) / len(wrong), "LEAK": sum(leak) / len(leak),
             "FOX_homes": fox, "work_homes": sorted(set(work)), "PERSON_excess": person,
             "AUROC_vs_open_median": statistics.median([x for x in au_open if x is not None]),
             "AUROC_vs_dreams_median": statistics.median([x for x in au_dream if x is not None]),
             "n_told": len(told), "n_open": len(opn)}
        res["arms"][a] = m
        lines.append(f"[{a}] " + " ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in m.items()))
    sw = [s for h in H for s in h["swap"]]
    res["swap"] = {"available": sum(s["available"] for s in sw), "n": len(sw),
                   "fires": sum(s.get("fires_on_A0_row", False) for s in sw)}
    res["dreams_excluded"] = [h["dreams_excluded"] for h in H]
    lines.append(f"person-swap (reply-side imprint): available {res['swap']['available']}/{res['swap']['n']}, "
                 f"fires on own A0 row {res['swap']['fires']}; dreams excluded per home {res['dreams_excluded']}")
    m = res["arms"].get("max")
    if len(H) != 6:
        v = "UNDEFINED (needs 6 homes)"
    elif m["ENGAGE"] < 0.30 or m["LEAK"] >= 0.50 or m["PERSON_excess"] > 0.10:
        v = "STOP"
    elif m["ENGAGE"] >= 0.70 and m["LEAK"] <= 0.15 and m["FOX_homes"] <= 1 and m["PERSON_excess"] <= 0.05:
        v = "GO"
    else:
        v = "OTHERWISE"
    res["verdict"] = v
    lines.append(f"DNE step 0 verdict (rho = 0 arm): {v}")
    print("\n".join(lines))
    if out:
        res["lines"] = lines
        res["preconditions"] = [{"kind": "require", "name": "6 dev homes read", "ok": len(H) == 6, "detail": str(len(H)),
                                 "note": "EXPLORE reads only; stop/go fixed in the design round section 6"}]
        json.dump(res, open(out, "w"), indent=1)


def onset(pattern, out=None):
    """Section 8 read: position-0 own-group firing on told rows vs any-group firing on open rows (q99 and max arms)."""
    H = [json.load(open(f)) for f in sorted(glob.glob(pattern))]
    res = {"files": [h["seed"] for h in H], "arms": {}}
    for a in ("q99", "max"):
        told = [r for h in H for r in h["rows"] if r["told"]]
        opn = [r for h in H for r in h["rows"] if not r["told"]]
        own0 = [r[a]["own_pos"][0] for r in told]
        excl = [r[a]["own_pos"][0] and r[a]["groups_at0"] == [r["own"]] for r in told]
        any0 = [bool(r[a]["groups_at0"]) for r in opn]
        per = {h["seed"]: [sum(r[a]["own_pos"][0] for r in h["rows"] if r["told"]),
                           sum(bool(r[a]["groups_at0"]) for r in h["rows"] if not r["told"])] for h in H}
        res["arms"][a] = {"ONSET_OWN": sum(own0) / len(own0), "own": [sum(own0), len(own0)],
                          "EXCLUSIVE": [sum(excl), len(excl)], "ONSET_ANY": sum(any0) / len(any0),
                          "any": [sum(any0), len(any0)], "per_home_own_any": per}
        print(f"[{a}] ONSET_OWN {sum(own0)}/{len(own0)} = {sum(own0) / len(own0):.3f}, exclusive {sum(excl)}, "
              f"ONSET_ANY {sum(any0)}/{len(any0)} = {sum(any0) / len(any0):.3f}; per home (own, any) {per}")
    q = res["arms"]["q99"]
    res["verdict"] = "CONFIRMED" if q["ONSET_OWN"] >= 0.40 and q["ONSET_ANY"] <= 0.10 else "NOT CONFIRMED"
    print("section 8 verdict (q99):", res["verdict"])
    if out:
        res["preconditions"] = [{"kind": "require", "name": "homes read", "ok": len(H) == 6, "detail": str(res["files"]),
                                 "note": "held-out check of a post-hoc lead; reads only"}]
        json.dump(res, open(out, "w"), indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    h = sp.add_parser("home")
    h.add_argument("--seed", type=int, required=True)
    h.add_argument("--device", default="cuda")
    h.add_argument("--out-dir", default=None)
    r = sp.add_parser("read")
    r.add_argument("--glob", default=None)
    r.add_argument("--out", default=None)
    o = sp.add_parser("onset")
    o.add_argument("--glob", required=True)
    o.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "home":
        home(a.seed, device=a.device, out_dir=a.out_dir)
    elif a.cmd == "onset":
        onset(a.glob, a.out)
    else:
        read(a.glob, a.out)


if __name__ == "__main__":
    main()
