# Capability: Lifelong learning
# Record: _scratch_uc/PLAN.md (arms, bars); _scratch_uu/BASELINE.md; _scratch_uu/SPEC.md
# Expected-fail: none (read-only evaluation harness; no brain/ default changes; numbers are read-outs, not a verdict on the capability)
"""UC arms: why is uncued use ~0 (cortex / read / addressing)? Writes result JSONs in the shape brain/eval/uu_bundle.py reads
(res["cp"][cp]["uu"][arm]["rows"], one row per probe), so the existing blind bundle + scorer work. Evaluation only.

  --mode c1    C1 (relevant tellings as preceding user turns) and C1ctrl (same number of irrelevant tellings), fresh both-off home,
               no life living, one cortex size per run; arm names get --arm-suffix ('@2.9b').
  --mode life  live the life (a night after every session day) to --max-days, then at each checkpoint on copies of the trunk:
               C3 (default brain), C2 (oracle reinstatement of all gold episodes), C2latest (newest telling per fact only).

    PYTHONPATH=. python -u _scratch_uc/run_arms.py --mode life --life _scratch_data/lives/L-dev-04.json --uu _scratch_data/lives/uu \
        --model 1.5b --device cuda --seed 42 --max-days 14 --out _scratch_uc/res/L-dev-04_life_s42
    PYTHONPATH=. python -u _scratch_uc/run_arms.py --mode c1 --life ... --model 2.9b --arm-suffix @2.9b --cps 7,14 \
        --brain-kw '{"sleep_steps":480,"sleep_lr":0.0005,"sleep_kl_weight":3.0,"adapter_rank":8}' --out ...
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import shutil
import statistics
import sys
import time

from brain import clock
from brain.brain import Brain
from brain.eval import life
from brain.eval import life_long as LL
from brain.eval import life_weekly as LW
from brain.hippocampus import Hippocampus

HERE = os.path.dirname(os.path.abspath(__file__))
ASKED = ("uu", "control")            # probe types asked here (the cued twins are not)


# ---------------------------------------------------------------- relevant / irrelevant tellings
class Tellings:
    """Per life: the telling turns of every fact (turn id, day, position, text) and which facts each telling turn carries."""
    def __init__(self, L: dict):
        self.L = L
        self.tix = {t["id"]: (s["day"], i, t["text"]) for s in L["sessions"] for i, t in enumerate(s["turns"])}
        self.facts = {f["id"]: f for f in L["ledger"]["facts"]}
        self.carry = {}                       # turn id -> set of fact ids it tells
        for f in L["ledger"]["facts"]:
            for t in f["told"]:
                self.carry.setdefault(t["turn"], set()).add(f["id"])

    def of_facts(self, fids, cp: int) -> list:
        """The telling turns of facts `fids` on or before day cp, in life order, de-duplicated by turn id."""
        tids = {t["turn"] for fid in fids if fid in self.facts for t in self.facts[fid]["told"] if self.tix[t["turn"]][0] <= cp}
        return [self._rec(t) for t in sorted(tids, key=lambda t: self.tix[t][:2])]

    def latest_per_fact(self, fids, cp: int) -> list:
        tids = set()
        for fid in fids:
            ts = [t["turn"] for t in self.facts[fid]["told"] if self.tix[t["turn"]][0] <= cp] if fid in self.facts else []
            if ts:
                tids.add(max(ts, key=lambda t: self.tix[t][:2]))
        return [self._rec(t) for t in sorted(tids, key=lambda t: self.tix[t][:2])]

    def _rec(self, tid):
        d, pos, text = self.tix[tid]
        return {"tid": tid, "day": d, "pos": pos, "text": text, "facts": sorted(self.carry.get(tid, ()))}

    def irrelevant(self, probe_meta: dict, rel: list, cp: int, seed_key: str) -> list:
        """The same NUMBER of tellings of unrelated facts as `rel`, each the nearest unused in word count to the placed turn it
        stands in for (seeded by the probe id), chronological. A plain control (rel empty) gets 2 turns of the median telling length."""
        bad = set(probe_meta["facts"]) | set(probe_meta["stale_facts"]) | set(probe_meta["lure_facts"])
        pool = [self._rec(tid) for tid, fs in self.carry.items() if self.tix[tid][0] <= cp and not (fs & bad)]
        pool.sort(key=lambda r: (r["day"], r["pos"]))
        want = [len(r["text"].split()) for r in rel]
        if not want:
            allw = [len(r["text"].split()) for r in pool] or [10]
            want = [int(statistics.median(allw))] * 2
        rng = random.Random(int(hashlib.sha256(seed_key.encode()).hexdigest()[:12], 16))
        used, out = set(), []
        for w in want:
            cands = [r for r in pool if r["tid"] not in used]
            if not cands:
                break
            best = min(abs(len(r["text"].split()) - w) for r in cands)
            r = rng.choice([r for r in cands if abs(len(r["text"].split()) - w) == best])
            used.add(r["tid"])
            out.append(r)
        return sorted(out, key=lambda r: (r["day"], r["pos"]))


def relevant_facts(m: dict) -> list:
    return list(m["facts"]) if m["ptype"] in ("uu", "uu-cued") else list(m["lure_facts"]) if m["ptype"] == "control" else []


def asked_questions(L, U, cp, seed, smoke=False) -> list:
    return [q for q in LL.uu_questions(L, U, cp, seed, smoke) if q["meta"]["ptype"] in ASKED]


# ---------------------------------------------------------------- C1 / C1ctrl: tellings as preceding user turns
def run_in_context(b, qs, plan: dict, seed: int, log=print) -> list:
    """qs probes, each from a fresh session: the placed tellings are heard in order, then the probe turn. b is a both-off Brain
    (hippocampus off, slept adapters off), so nothing is stored or recalled; the state carries the session. -> rows."""
    rows = []
    for pos, q in enumerate(qs):
        LW._fresh(b)
        LW._reseed_q(seed, q["qid"])
        snap = LW._snapshot(b)
        placed = []
        t0 = time.time()
        try:
            for t in plan[q["qid"]]:
                r, i = b.hear(t["text"])
                placed.append({"tid": t["tid"], "day": t["day"], "facts": t["facts"], "text": t["text"], "reply": r,
                               "recalled": i.get("recalled"), "inquiry": bool(i.get("inquiry"))})
            reply, info = b.hear(q["text"])
        finally:
            LW._restore(b, snap)
            LW._fresh(b)
        rows.append({"qid": q["qid"], "you": q["text"], "brain": reply, "recalled": info.get("recalled"), "pos": pos,
                     "engagement": {"mode": "in-context", "n_placed": len(placed), "placed": placed,
                                    "probe_recalled": info.get("recalled"), "seconds": round(time.time() - t0, 2)}})
    return rows


def load_reader(b, reader: str) -> str:
    """TU D2 (default OFF = reader None, nothing here runs): put the reader adapters (a dir holding cortex_adapters.pt in the Brain's blob
    format, written by _scratch_tu/train_reader.py) into the brain's slow synapses. -> sha256 of the file."""
    import torch
    path = os.path.join(reader, "cortex_adapters.pt") if os.path.isdir(reader) else reader
    blob = torch.load(path, weights_only=False)
    if blob["rank"] != b.adapter_rank:
        raise ValueError(f"reader rank {blob['rank']} != Brain adapter_rank {b.adapter_rank}: pass --brain-kw with adapter_rank {blob['rank']}")
    p = b._plastic()
    dev = p.z["emb.weight"].device
    p.load_state_dict({k: v.to(dev) for k, v in blob["adapters"].items()})
    b.cortex.refresh()
    if not b.cortex.active:
        raise RuntimeError("reader loaded but the cortex is not running through the adapters (all-zero B?)")
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def c1_arms(cortex, L, U, cps, seed, brain_kw, work, suffix, limit, log=print, reader=None) -> dict:
    """-> {cp: {arm: result dict}} for C1 and C1ctrl on a fresh both-off home. reader (default None = identical to before): a reader
    adapter dir (TU D2); then the slept-adapters lesion is NOT applied (the reader IS the adapters) and the hippocampus stays off."""
    tl = Tellings(L)
    home = os.path.join(work, "c1home")
    shutil.rmtree(home, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    out = {}
    sim = life.SimClock()
    clock.set(sim.now)
    b = Brain(home, cortex=cortex, lock=True, **life.arm_kw("both-off", brain_kw))
    try:
        b.set_lesions(hippocampus_off=True, consolidated_off=reader is None)
        b.hippocampus.FREEZE_USE = True
        if reader is not None:
            out["reader_sha256"] = load_reader(b, reader)
        for cp in cps:
            qs = asked_questions(L, U, cp, seed, smoke=False)
            if limit:
                qs = qs[:limit]
            sim.to(life.day_start(cp + 1))
            rel, ctl = {}, {}
            for q in qs:
                m = q["meta"]
                rel[q["qid"]] = tl.of_facts(relevant_facts(m), cp)
                ctl[q["qid"]] = tl.irrelevant(m, rel[q["qid"]], cp, f"{L['life_id']}|{cp}|{q['qid']}")
            out[cp] = {}
            for arm, plan in (("C1", rel), ("C1ctrl", ctl)):
                t0 = time.time()
                log(f"[uc c1] {L['life_id']} cp {cp} {arm}{suffix}: {len(qs)} probes, {sum(len(v) for v in plan.values())} placed turns")
                raw = run_in_context(b, qs, plan, seed, log)
                eng = {r["qid"]: r["engagement"] for r in raw}
                rows = LL.uu_rows(L, raw, qs, cp)
                for r in rows:                          # uu_rows keeps only the scorer keys: carry the engagement record across
                    r["engagement"] = eng[r["qid"]]
                out[cp][arm + suffix] = {"arm": arm + suffix, "rows": rows, "seconds": round(time.time() - t0, 1),
                                         "plan": {k: [t["tid"] for t in v] for k, v in plan.items()}}
    finally:
        clock.set(None)
        b.release()
        LW.free_gpu()
        shutil.rmtree(home, ignore_errors=True)
    return out


# ---------------------------------------------------------------- C2: oracle reinstatement (patch of Hippocampus.recall / reinstate)
class Oracle:
    """While active, Hippocampus.recall(cue) with a cue in `gold` returns the gold episodes instead of the brain's own pick.
    The natural pick is computed FIRST (same side effects and RNG use as the default turn) and recorded. The newest gold episode is
    the retrieved one (so the normal _speak_turn path reinstates it at Hippocampus.GAIN); every other gold episode is added to the
    speaking state with Cortex.add_delta(state, ep.delta, GAIN) (the operation Hippocampus.reinstate does)."""
    def __init__(self):
        self.gold, self.log, self.extras, self._saved = {}, {}, {}, None

    def set_gold(self, gold: dict):
        self.gold, self.log, self.extras = gold, {}, {}

    def __enter__(self):
        o = self
        orig_recall, orig_reinstate = Hippocampus.recall, Hippocampus.reinstate
        self._saved = (orig_recall, orig_reinstate)

        def recall(hp, cortex, base, cue_text, *a, **kw):
            o.extras.clear()
            ch = hp.choice
            pre = ch.last if ch is not None else None
            nat = orig_recall(hp, cortex, base, cue_text, *a, **kw)
            spec = o.gold.get(cue_text.strip())
            if spec is None:
                return nat
            eps = hp.episodes
            found, missing = {}, []
            for t in spec["texts"]:
                hit = [i for i, e in enumerate(eps) if not e.permanent and t in e.text]
                if hit:
                    found[t] = hit
                else:
                    missing.append(t)
            nat_idx = None if nat[0] is None else next((i for i, e in enumerate(eps) if e is nat[0]), None)
            rec = {"q": cue_text, "natural_idx": nat_idx, "natural_text": None if nat[0] is None else nat[0].text,
                   "gold_texts": spec["texts"], "missing_texts": missing, "found": {t[:60]: v for t, v in found.items()},
                   "forced": False, "n_episodes": len(eps), "calls": o.log.get(cue_text.strip(), {}).get("calls", 0) + 1}
            o.log[cue_text.strip()] = rec
            if not found:
                return nat
            order = []                                    # gold episode indices, oldest telling first
            for t in spec["texts"]:
                for i in found.get(t, []):
                    if i not in order:
                        order.append(i)
            primary = max(found[spec["texts"][-1]] if spec["texts"][-1] in found else order)
            others = [i for i in order if i != primary]
            if ch is not None and ch.last is not pre and ch.last is not None:   # a choice record of THIS call: it was a lived winner
                ch.last.update(took="lived", chosen=primary, abstained=False, text=eps[primary].text, forced=True)
            o.extras[id(eps[primary])] = [eps[i] for i in others]
            rec.update(forced=True, primary_idx=primary, extra_idx=others, gold_idx=order,
                       natural_is_gold=nat_idx in order)
            return eps[primary], 1.0

        def reinstate(hp, cortex, state, ep):
            out = orig_reinstate(hp, cortex, state, ep)
            for x in o.extras.get(id(ep), []):
                out = cortex.add_delta(out, x.delta, hp.GAIN)
            return out

        Hippocampus.recall, Hippocampus.reinstate = recall, reinstate
        return self

    def __exit__(self, *a):
        Hippocampus.recall, Hippocampus.reinstate = self._saved


def gold_for(tl: Tellings, qs, cp, latest: bool) -> dict:
    g = {}
    for q in qs:
        fs = relevant_facts(q["meta"])
        ts = (tl.latest_per_fact if latest else tl.of_facts)(fs, cp) if fs else []
        if ts:
            g[q["text"].strip()] = {"texts": [t["text"].strip() for t in ts], "tids": [t["tid"] for t in ts], "facts": fs}
    return g


def natural_hit(row: dict, spec) -> bool | None:
    if spec is None:
        return None
    rc = row.get("recalled")
    return bool(rc) and any(t in rc for t in spec["texts"])


def life_arms(trunk, cortex, L, U, cp, seed, brain_kw, work, sim, tl, smoke_cp, log=print) -> dict:
    qs = asked_questions(L, U, cp, seed, smoke_cp)
    out = {}
    ctx = LL.probe_ctx(L, [], cp)
    orc = Oracle()
    spec_all = gold_for(tl, qs, cp, latest=False)
    spec_lat = gold_for(tl, qs, cp, latest=True)
    for arm, spec in (("C3", None), ("C2", spec_all), ("C2latest", spec_lat)):
        log(f"[uc] {L['life_id']} cp {cp}: {arm} ({len(qs)} probes; gold for {0 if spec is None else len(spec)})")
        if spec is None:
            uv = LW.probe_arm(trunk, cortex, "intact", qs, ctx, LL._CpSim(sim, cp), seed, brain_kw, work)
            logs = {}
        else:
            orc.set_gold(spec)
            with orc:
                uv = LW.probe_arm(trunk, cortex, "intact", qs, ctx, LL._CpSim(sim, cp), seed, brain_kw, work)
            logs = orc.log
        uv["rows"] = LL.uu_rows(L, uv["rows"], qs, cp)
        sp = spec_all if spec is None else spec
        for r in uv["rows"]:
            k = r["you"].strip()
            g = sp.get(k)
            eng = {"mode": arm, "gold_tids": None if g is None else g["tids"], "gold_facts": None if g is None else g["facts"],
                   "natural_recalled_gold": natural_hit(r, g)}
            if arm != "C3":
                eng["oracle"] = logs.get(k)
                eng["same_gold_as_C2"] = (None if arm == "C2" else (spec_lat.get(k, {}).get("texts") == spec_all.get(k, {}).get("texts")))
            r["engagement"] = eng
        uv.pop("summary", None)
        uv["arm"] = arm
        out[arm] = uv
        if uv["dropped_probe_episodes"]:
            log(f"[uc] note: {arm} cp {cp}: a probe turn stored an episode (dropped) on {uv['dropped_probe_qids']}")
    return out


# ---------------------------------------------------------------- addressing summary (needs no judge)
def addressing(res: dict) -> dict:
    out = {}
    for cp, rec in res["cp"].items():
        c3 = rec.get("uu", {}).get("C3")
        if not c3:
            continue
        rows = [r for r in c3["rows"] if r["engagement"]["gold_tids"]]
        for typ in ("uu", "control"):
            rs = [r for r in rows if r["meta"]["ptype"] == typ]
            hit = [r for r in rs if r["engagement"]["natural_recalled_gold"]]
            out.setdefault(typ, {"n": 0, "natural_gold": 0, "any_recall": 0})
            out[typ]["n"] += len(rs)
            out[typ]["natural_gold"] += len(hit)
            out[typ]["any_recall"] += sum(1 for r in rs if r.get("fetched"))
    for v in out.values():
        v["rate"] = round(v["natural_gold"] / v["n"], 3) if v["n"] else None
    return out


# ---------------------------------------------------------------- drivers
def base_result(L, U, a, cortex, brain_kw, cps, notes):
    return {"test": "uc-arms", "mode": a.mode, "life_id": L["life_id"], "life_sha256": L["_sha256"], "split": L["split"], "seed": a.seed,
            "model": getattr(cortex, "model_name", None), "device": a.device, "host": os.uname().nodename, "brain_kw": brain_kw,
            "max_day": a.max_days, "checkpoints": cps, "notes": notes,
            "uu_file": {"life_id": U["life_id"], "version": U.get("version"), "sha256": U["_sha256"], "n_probes": len(U["probes"])},
            "plan_sha256": hashlib.sha256(open(os.path.join(HERE, "PLAN.md"), "rb").read()).hexdigest(),
            "harness_sha256": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
            "provenance": life.provenance(cortex, a.device), "cp": {}}


def write(res, out):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    life._atomic(out + ".json", json.dumps(res, indent=1, default=str))


def main(argv=None, cortex=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=("c1", "life"), required=True)
    ap.add_argument("--life", required=True)
    ap.add_argument("--uu", default="_scratch_data/lives/uu")
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cuda-precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-days", type=int, default=None, help="life mode: live only calendar days <= N (the UC run uses 14)")
    ap.add_argument("--cps", default="7,14", help="c1 mode: checkpoints asked")
    ap.add_argument("--brain-kw", default=None)
    ap.add_argument("--arm-suffix", default="", help="c1 mode: appended to the arm names (e.g. '@2.9b')")
    ap.add_argument("--reader", default=None, help="c1 mode: a reader adapter dir (TU D2, train_reader.py); default none = the run is unchanged")
    ap.add_argument("--twins", action="store_true", help="c1 mode (TU D3, default OFF = rows identical): also ask the cued twins (uu-cued) with their own facts")
    ap.add_argument("--limit", type=int, default=0, help="smokes: ask only the first N probes of each checkpoint")
    ap.add_argument("--homes", default=None)
    ap.add_argument("--out", required=True, help="prefix: writes <out>.json")
    a = ap.parse_args(argv)
    global ASKED
    if a.twins:
        ASKED = ("uu", "control", "uu-cued")
    kw = {"sleep_seed": a.seed, **(json.loads(a.brain_kw) if a.brain_kw else {})}
    L = LL.load_life(a.life)
    U = LL.load_uu(LL.uu_path(a.uu, a.life, L), L)
    homes = a.homes or f"brain_data/_uc_{a.mode}_{L['life_id']}_s{a.seed}{a.arm_suffix.replace('@', '_')}"
    t_all = time.time()
    if cortex is None:
        from brain.cortex import Cortex, resolve_model
        cortex = Cortex(model_path=resolve_model(a.model), device=a.device, cuda_precision=a.cuda_precision)
    load_s = round(time.time() - t_all, 1)
    homes = os.path.expanduser(homes)
    shutil.rmtree(homes, ignore_errors=True)
    os.makedirs(homes, exist_ok=True)
    notes = []
    if a.mode == "c1":
        cps = [int(x) for x in a.cps.split(",")]
        res = base_result(L, U, a, cortex, kw, cps, notes)
        got = c1_arms(cortex, L, U, cps, a.seed, kw, os.path.join(homes, "w"), a.arm_suffix, a.limit, reader=a.reader)
        if a.reader is not None:
            res["reader"] = {"path": a.reader, "adapters_sha256": got.pop("reader_sha256"),
                             "train_log": json.load(open(os.path.join(a.reader, "train_log.json"))).get("best")}
        for cp, arms in got.items():
            res["cp"][str(cp)] = {"day": cp, "uu": arms}
        res["arms_run"] = [x + a.arm_suffix for x in ("C1", "C1ctrl")]
    else:
        res = life_driver(cortex, L, U, a, kw, homes, notes)
    res["timing"] = {"model_load_s": load_s, "total_s": round(time.time() - t_all, 1)}
    write(res, a.out)
    print(f"wrote {a.out}.json arms {res['arms_run']} total {res['timing']['total_s']} s" +
          (f" addressing {res['addressing']}" if "addressing" in res else ""))
    shutil.rmtree(homes, ignore_errors=True)
    return res


def life_driver(cortex, L, U, a, kw, homes, notes, log=print):
    sched = LL.schedule(L, a.max_days)
    ledger = LL.ledger_for_sleep(L)
    cps, cp_notes = LL.checkpoints(L, a.max_days)
    notes += cp_notes
    smoke_cp = False
    if not cps:
        cps, smoke_cp = [sched[-1]["day"]], True
        notes.append(f"smoke: no checkpoint within --max-days {a.max_days}; probing after day {cps[0]}")
    trunk, work = os.path.join(homes, "trunk"), os.path.join(homes, "probes")
    res = base_result(L, U, a, cortex, kw, cps, notes)
    res.update(arms_run=["C3", "C2", "C2latest"], lived=[], nights=[])
    tl = Tellings(L)
    sim = life.SimClock()
    clock.set(sim.now)
    try:
        for day in sched:
            d = day["day"]
            log(f"[uc s{a.seed}] day {d} living ({len(day['turns'])} turns)")
            rows, info = life.live_day(trunk, cortex, day, ledger, sim, a.seed, kw, True)
            LW.free_gpu()
            info["day"] = d
            res["nights"].append(info)
            res["lived"].append({"day": d, "rows": [{**r, "tid": t["tid"]} for t, r in zip(day["turns"], rows)],
                                 "seconds": info["live_seconds"]})
            log(f"[uc s{a.seed}] day {d}: live {info['live_seconds']} s, night {info['seconds']} s")
            if d in cps:
                arms = life_arms(trunk, cortex, L, U, d, a.seed, kw, work, sim, tl, smoke_cp, log)
                res["cp"][str(d)] = {"day": d, "uu": arms}
                res["addressing"] = addressing(res)
                write(res, a.out)
            write(res, a.out)
    finally:
        clock.set(None)
    return res


if __name__ == "__main__":
    main(sys.argv[1:])
