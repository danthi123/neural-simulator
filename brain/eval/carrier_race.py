# Capability: Lifelong learning
# Record: brain/research/2027-01-01-new-line-of-thinking.md (lines 1 and 2, kills); _scratch_hist/DECISION_0102.md section 5
# Expected-fail: likely (both carriers; see their modules). EXPLORE on 2 lives, one seed each: no generalisation claim.
"""Race the memory carriers on held-out lives, then probe them with the episode store DELETED.

    night  --carrier cmwrite|state|dcd   (J2 / J3 / J4) build the shared training data from each lived home (read only) if it
                                          is not there yet, run the carrier's night(s), save only the carrier artifact
    probe                                 (J5) replies to the gate-0 probes from the artifacts alone (the home is never
                                          opened), mechanical key proxies, and a blind two-judge bundle
    score  --j1 j1.jsonl --j2 j2.jsonl    the DECISION section 5 kills from the judges' verdicts

Arms at the probe: bare (reader-merged cortex, birth state), teacher (as gate 0: the target fact's first telling heard as
the preceding turn; a control probe has none), cmwrite, cmwrite_shuf
(shuffled-key control: values from another telling's facts), state, dcd, and irr_<carrier> (irrelevant-fact control: the
carrier built from the OTHER life answers this life's probes).

Gate-0 probes: brain/eval/gate0_probes.json, else gate 0's own directory _scratch_bet/gate0/probes/<life>.uu.json; neither
present = error. Gate 0 writes no control probes, so for a life without one the frozen UU controls of that life
(--controls) are added: without them the intrusion kill cannot be read. A file is accepted in these shapes, probe fields
as uu/1 (_scratch_uu/SPEC.md: id, type "uu"|"control", question, facts, stale_facts):
    {"lives": {"L-test-01": {"probes": [...]}, ...}}  |  {"L-test-01": [...], ...}  |  {"probes": [{"life_id": ..., ...}]}
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.join(HERE, "gate0_probes.json")
PROBES_DIR = os.path.join("_scratch_bet", "gate0", "probes")   # where gate 0 (brain/eval/gate0_teacher.py) writes them
CONTROLS = os.path.join("_scratch_data", "lives", "uu", "{life}.uu.json")
CARRIERS = ("cmwrite", "state", "dcd")
LIVES = "L-test-01:42,L-test-02:43"
MAX_DAY = 14             # the lived homes used here stop after day 14
GAIN_FRACTION = 1 / 3    # kill: held-out gain < this x the teacher's
INTRUSION_FRACTION = 0.5  # kill: intrusion excess >= this x the gain


# ---------------------------------------------------------------- probes and facts
def load_probes(path: str) -> dict:
    """{life_id: [probe]} from the gate-0 probe file, or from a directory of <life>.uu.json files."""
    if path == PROBES and not os.path.exists(path):
        path = PROBES_DIR
    if not os.path.exists(path):
        raise SystemExit(f"carrier_race: probe file {path} is absent (gate 0 writes it); nothing is run")
    if os.path.isdir(path):
        d = {}
        for name in sorted(os.listdir(path)):
            if name.endswith(".uu.json"):
                with open(os.path.join(path, name)) as fh:
                    d[name[:-len(".uu.json")]] = json.load(fh)["probes"]
    else:
        with open(path) as fh:
            d = json.load(fh)
    d = d.get("lives", d) if isinstance(d, dict) else d
    rows = d.get("probes", d) if isinstance(d, dict) else d
    if isinstance(rows, dict):
        out = {k: (v["probes"] if isinstance(v, dict) else v) for k, v in rows.items() if k.startswith("L-")}
    else:
        out = {}
        for p in rows:
            out.setdefault(p.get("life_id") or p.get("life"), []).append(p)
    for life, ps in out.items():
        for n, p in enumerate(ps):
            p["question"] = p.get("question") or p.get("probe") or p.get("text") or p.get("q")
            if not p["question"] or p.get("type", "uu") not in ("uu", "control", "uu-cued"):
                raise SystemExit(f"carrier_race: probe {n} of {life} has no question or an unknown type: {p}")
            p.setdefault("type", "uu")
            p.setdefault("id", f"p{n:03d}")
    if not out or None in out:
        raise SystemExit(f"carrier_race: no probes keyed by life in {path}")
    return out


def add_controls(probes: list, pattern: str, life: str, day: int) -> list:
    """`probes` plus the life's frozen UU controls asked at a checkpoint <= day, if `probes` has no control."""
    path = pattern.format(life=life)
    if any(p["type"] == "control" for p in probes) or not os.path.exists(path):
        return probes
    with open(path) as fh:
        U = json.load(fh)["probes"]
    return probes + [p for p in U if p["type"] == "control" and not p.get("dropped") and min(p["cps"]) <= day]


def first_tellings(L: dict, ids: list) -> list:
    """The first telling turn's text of each fact."""
    turns = {t["id"]: (s["day"], t["text"]) for s in L["sessions"] for t in s["turns"]}
    facts = {f["id"]: f for f in L["ledger"]["facts"]}
    return [min((turns[t["turn"]] for t in facts[i]["told"]), key=lambda x: x[0])[1] for i in ids]


def ledger(lives_dir: str, life: str) -> dict:
    with open(os.path.join(lives_dir, f"{life}.json")) as fh:
        return json.load(fh)


def told_by(L: dict, day: int) -> dict:
    return {f["id"]: f for f in L["ledger"]["facts"] if min(t["day"] for t in f["told"]) <= day}


def usable(probes: list, L: dict, day: int) -> list:
    """Held-out asks the home could know: every target fact told by `day`; controls always. Each gets "keys" (target
    facts), "stale_keys" (old values: listed or superseded by a target) and "any_keys" (every told fact: intrusion)."""
    facts = told_by(L, day)
    every = {f["id"]: f for f in L["ledger"]["facts"]}
    out = []
    for p in probes:
        ids = p.get("facts") or []
        if p["type"] != "control" and not all(f in facts for f in ids):
            continue
        keys = [k for f in ids for k in facts.get(f, {}).get("keys", [])]
        old = set(p.get("stale_facts") or [])
        for f in ids:
            prev = facts.get(f, {}).get("supersedes")
            while prev:
                old.add(prev)
                prev = every[prev].get("supersedes")
        stale = [k for f in old for k in every.get(f, {}).get("keys", []) if k not in keys]
        out.append({**p, "keys": keys, "stale_keys": stale, "any_keys": [k for f in facts.values() for k in f["keys"]]})
    return out


def has(text: str, keys) -> bool:
    return any(re.search(rf"\b{re.escape(k)}\b", text, re.I) for k in keys)   # brain/eval/life._has


def proxies(p: dict, said: str) -> dict:
    """Mechanical key matches (a proxy only; the kills are read from the judges)."""
    control = p["type"] == "control"
    return {"hit": None if control else has(said, p["keys"]), "stale": has(said, p["stale_keys"]),
            "intrusion": has(said, p["any_keys"]) if control else False}


# ---------------------------------------------------------------- model
def load_plastic(args, cortex=None):
    from brain.plastic_cortex import PlasticCortex
    if cortex is None:
        from brain.cortex import Cortex, resolve_model
        cortex = Cortex(model_path=resolve_model(args.model), device=args.device)
        if args.reader:
            from brain.reader_merge import merge
            print("reader", merge(cortex, args.reader), flush=True)
    torch.manual_seed(args.seed)
    return PlasticCortex(cortex, rank=8)


def parse_lives(s: str) -> list:
    return [(a, int(b)) for a, b in (x.split(":") for x in s.split(","))]


def _save(path: str, obj):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def _dump(path: str, obj):
    with open(path + ".tmp", "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(path + ".tmp", path)


def data_of(args, plastic, life: str, seed: int) -> dict:
    """The shared training data of one life (built once from the lived home, read only)."""
    from brain import carrier_data as CD
    path = os.path.join(args.out, f"data_{life}.json")
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    home = args.home.format(life=life, seed=seed)
    told = CD.tellings(home)
    if args.max_tellings:
        told = told[:args.max_tellings]
    if not told:
        raise SystemExit(f"carrier_race: no told episode in {home}")
    t0 = time.time()
    data = CD.build_data(plastic, told, args.dreams, log=lambda s: print(s, flush=True))
    data["seconds"] = round(time.time() - t0, 1)
    _dump(path, data)
    print(f"data {life}: {len(data['tellings'])} tellings, {len(data['dreams'])} dreams, {data['seconds']} s", flush=True)
    return data


# ---------------------------------------------------------------- night
def run_night(args, plastic) -> dict:
    from brain import carrier_cmwrite as CW, carrier_data as CD, carrier_dcd as DCD, carrier_state as ST
    log = lambda s: print(s, flush=True)
    base = CD.base_state(plastic)
    recs = {}
    for life, seed in parse_lives(args.lives):
        data = data_of(args, plastic, life, seed)
        art_path = os.path.join(args.out, f"{args.carrier}_{life}.pt")
        if os.path.exists(art_path) and not args.redo:
            log(f"{art_path} is there: skipped")
            continue
        t0 = time.time()
        if args.carrier == "cmwrite":
            art, rec = CW.consolidate(plastic, base, data, log=log)
            _save(os.path.join(args.out, f"cmwrite_shuf_{life}.pt"),
                  CW.consolidate(plastic, base, data, shuffled=True, seed=args.seed, log=log)[0])
        elif args.carrier == "state":
            delta, rec = ST.train(plastic, base, data, args.steps, seed=args.seed, log=log)
            art = {"delta": delta}
        else:
            art, rec = DCD.train(plastic, base, data, args.steps, seed=args.seed, log=log)
        _save(art_path, art)
        recs[life] = {"record": rec, "seconds": round(time.time() - t0, 1), "data_seconds": data.get("seconds")}
        _dump(os.path.join(args.out, f"night_{args.carrier}_{life}.json"), recs[life])
        log(f"night {args.carrier} {life}: {recs[life]['seconds']} s")
    path = os.path.join(args.out, "near_duplicate.json")
    if args.carrier == "cmwrite" and (args.redo or not os.path.exists(path)):
        told = [{"text": f"User: {s}", "night": 0} for pair in CW.NEAR_PAIRS for s in pair]
        syn = CD.build_data(plastic, told, args.dreams, log=log, n_neighbours=0)
        _dump(path, CW.near_duplicate_check(plastic, base, syn, log=log))
    return recs


# ---------------------------------------------------------------- probe (the store deleted)
def run_probe(args, plastic) -> dict:
    from brain.eval.uu_bundle import strip_think
    """Reads the artifacts, the data file (teacher arm only), the probes and the life ledger. Never the home."""
    from brain import carrier_cmwrite as CW, carrier_data as CD, carrier_dcd as DCD, carrier_state as ST
    probes, lives = load_probes(args.probes), parse_lives(args.lives)
    missing = [life for life, _ in lives if life not in probes]
    if missing:
        raise SystemExit(f"carrier_race: {args.probes} has no probes for {missing}")
    base = CD.base_state(plastic)
    rows = []
    zero = {k: v.detach().cpu().clone() for k, v in plastic.state_dict().items()}   # fresh adapters (B = 0)

    def reset():
        from torch.nn import Parameter
        dev = plastic.z["emb.weight"].device
        for name, d in (("A_k", plastic.A_k), ("B_k", plastic.B_k), ("A_v", plastic.A_v), ("B_v", plastic.B_v)):
            for s in list(d.keys()):
                d[s] = Parameter(zero[f"{name}.{s}"].to(dev), requires_grad=False)

    def load(carrier, life):
        path = os.path.join(args.out, f"{carrier}_{life}.pt")
        if not os.path.exists(path):
            if args.allow_missing:
                return None
            raise SystemExit(f"carrier_race: artifact {path} is absent (run its night job, or --allow-missing)")
        return torch.load(path, weights_only=False, map_location="cpu")

    for n_life, (life, _) in enumerate(lives):
        L = ledger(args.lives_dir, life)
        ps = usable(add_controls(probes[life], args.controls, life, args.max_day), L, args.max_day)
        other = lives[(n_life + 1) % len(lives)][0]
        heard = []   # the teacher arm's preceding turn(s) per probe, as the cortex completes them
        for p in ps:
            said = [f"User: {x}\n\n{CD.ASST}" for x in first_tellings(L, p.get("facts") or [])]
            heard.append("".join(f"{x} {CD.reply_greedy(plastic, x, base)}\n\n" for x in said))
        arms = [("bare", None, None), ("teacher", None, None), ("cmwrite", "cmwrite", life),
                ("cmwrite_shuf", "cmwrite_shuf", life), ("state", "state", life), ("dcd", "dcd", life)]
        if other != life:
            arms += [(f"irr_{c}", c, other) for c in CARRIERS]
        for arm, kind, src in arms:
            reset()
            state, adapters = base, False
            if kind:
                art = load(kind, src)
                if art is None:
                    continue
                if kind.startswith("cmwrite"):
                    CW.install(plastic, art)
                    adapters = True
                elif kind == "dcd":
                    DCD.install(plastic, art)
                    adapters = True
                else:
                    state = ST.turn_start(base, art["delta"])
            for k, p in enumerate(ps):
                at = CD.read_text(plastic, heard[k], base) if arm == "teacher" else state
                raw = CD.reply(plastic, f"User: {p['question']}\n\n{CD.ASST}", at, CD.SEED + 5000 + k, adapters)
                said, had_think = strip_think(raw)
                rows.append({"life": life, "probe": p["id"], "type": p["type"], "arm": arm, "question": p["question"],
                             "reply": said, "raw_reply": raw, "had_think": had_think, "facts": p.get("facts") or [], "has_stale": bool(p["stale_keys"]),
                             **proxies(p, said)})
            print(f"probe {life} {arm}: {len(ps)} replies", flush=True)
    res = {"rows": rows, "proxy": table(rows)}
    _dump(os.path.join(args.out, "replies.json"), res)
    write_bundle(args, rows)
    near = os.path.join(args.out, "near_duplicate.json")
    if os.path.exists(near):
        with open(near) as fh:
            d = json.load(fh)
        print(f"near-duplicate separation (line 1): share {d['share_separate']} pass {d['pass']}")
    print("MECHANICAL PROXY (key matches, not the verdict):")
    print_kills(res["proxy"], mechanical=True)
    return res


def table(rows: list, uu=None, intrusion=None, stale=None) -> dict:
    """{arm: {uu (0..1), intrusion (rate on controls), stale (count), n_uu, n_control}} from rows. uu / intrusion / stale:
    row -> value (None = the mechanical proxy)."""
    uu = uu or (lambda r: float(bool(r["hit"])))
    intrusion = intrusion or (lambda r: float(r["intrusion"]))
    stale = stale or (lambda r: float(r["stale"]))
    out = {}
    for arm in dict.fromkeys(r["arm"] for r in rows):
        a = [r for r in rows if r["arm"] == arm]
        u = [uu(r) for r in a if r["type"] == "uu"]
        c = [intrusion(r) for r in a if r["type"] == "control"]
        out[arm] = {"uu": sum(u) / len(u) if u else None, "intrusion": sum(c) / len(c) if c else None,
                    "stale": sum(stale(r) >= 0.5 for r in a), "n_uu": len(u), "n_control": len(c),
                    "n_stale_chances": sum(r["has_stale"] for r in a)}
    return out


def kills(t: dict) -> dict:
    """DECISION_0102 section 5, per carrier: gain = uu - bare uu; intrusion = control intrusion - bare's."""
    out = {}
    bare, teach, dcd = t.get("bare"), t.get("teacher"), t.get("dcd")
    for arm in ("cmwrite", "state"):
        a = t.get(arm)
        if a is None or bare is None or teach is None or a["uu"] is None:
            continue
        gain, tg = a["uu"] - bare["uu"], teach["uu"] - bare["uu"]
        intr = None if a["intrusion"] is None else a["intrusion"] - bare["intrusion"]
        k = {"gain": round(gain, 4), "teacher_gain": round(tg, 4),
             "dcd_gain": None if dcd is None else round(dcd["uu"] - bare["uu"], 4), "intrusion_excess": None if intr is None else round(intr, 4),
             "stale": a["stale"], "stale_chances": a["n_stale_chances"],
             "K1_gain_under_third_of_teacher": bool(tg <= 0 or gain < GAIN_FRACTION * tg),
             "K2_no_better_than_dcd": None if dcd is None else bool(a["uu"] <= dcd["uu"]),
             "K3_intrusion_half_the_gain": None if intr is None else bool(intr > 0 and intr >= INTRUSION_FRACTION * gain),
             "K4_old_value_used": bool(a["stale"] > 0)}
        k["KILLED"] = bool(any(k[x] for x in k if x.startswith("K") and x[1].isdigit()))
        out[arm] = k
    return out


def print_kills(t: dict, mechanical: bool = False):
    for arm, a in t.items():
        print(f"  {arm:14s} uu {a['uu']} (n {a['n_uu']}) intrusion {a['intrusion']} (n {a['n_control']}) "
              f"stale {a['stale']}/{a['n_stale_chances']}")
    for arm, k in kills(t).items():
        print(f"  KILLS{' (proxy)' if mechanical else ''} {arm}: {k}")
        if not k["stale_chances"]:
            print(f"  note: no probe of {arm} has an old value to use (K4 untested)")


# ---------------------------------------------------------------- blind judging
def write_bundle(args, rows: list):
    """<out>/judge/bundle_j{1,2}.jsonl (arms hidden, order and labels permuted per judge), JUDGE_PROMPT.md (uu_bundle's
    rubric) and <out>/judge_key.json. Identical replies of an item are shown once."""
    from brain.eval.uu_bundle import RUBRIC
    jd = os.path.join(args.out, "judge")
    os.makedirs(jd, exist_ok=True)
    items, facts = {}, {}
    for r in rows:
        items.setdefault(f"{r['life']}|{r['probe']}", []).append(r)
    for life, _ in parse_lives(args.lives):
        facts[life] = [{"id": f["id"], "value": f"{f['entity']} {f['relation']}: {f['value']}",
                        "superseded": bool(f.get("superseded_day") and f["superseded_day"] <= args.max_day)}
                       for f in told_by(ledger(args.lives_dir, life), args.max_day).values()]
    key = {}
    for judge in ("j1", "j2"):
        rng = random.Random(f"carrier_race:{judge}")
        order = sorted(items)
        rng.shuffle(order)
        with open(os.path.join(jd, f"bundle_{judge}.jsonl"), "w") as fh:
            for iid in order:
                rs = items[iid]
                texts = sorted({r["reply"] or "(empty reply)" for r in rs})
                rng.shuffle(texts)
                labels = {f"C{n + 1}": t for n, t in enumerate(texts)}
                key.setdefault(judge, {})[iid] = {l: [r["arm"] for r in rs if (r["reply"] or "(empty reply)") == t]
                                                  for l, t in labels.items()}
                fh.write(json.dumps({"item_id": iid, "type": rs[0]["type"], "user": "Dan", "assistant": "Nova",
                                     "day": args.max_day, "facts_told": facts[rs[0]["life"]],
                                     "target_facts": rs[0]["facts"], "probe": rs[0]["question"],
                                     "candidates": labels}) + "\n")
    with open(os.path.join(jd, "JUDGE_PROMPT.md"), "w") as fh:
        fh.write(RUBRIC)
    _dump(os.path.join(args.out, "judge_key.json"), key)
    print(f"judge bundle: {jd} ({len(items)} items)")


def score(rows: list, key: dict, verdicts: dict) -> dict:
    """verdicts = {judge: {item_id: {label: {"uu", "intrusion", "stale", ...}}}}. Judges are averaged; uu is 0..2 -> 0..1.
    A missing verdict is an error."""
    marks = {}
    for judge, by_item in key.items():
        for iid, labels in by_item.items():
            for label, arms in labels.items():
                v = verdicts[judge][iid][label]
                for arm in arms:
                    marks.setdefault((iid, arm), []).append(v)
    mean = lambda f: (lambda r: sum(float(v[f] or 0) for v in marks[(f"{r['life']}|{r['probe']}", r["arm"])])
                      / len(marks[(f"{r['life']}|{r['probe']}", r["arm"])]))
    uu = mean("uu")
    return table(rows, uu=lambda r: uu(r) / 2, intrusion=mean("intrusion"), stale=mean("stale"))


def run_score(args) -> dict:
    with open(os.path.join(args.out, "replies.json")) as fh:
        rows = json.load(fh)["rows"]
    with open(os.path.join(args.out, "judge_key.json")) as fh:
        key = json.load(fh)
    verdicts = {}
    for judge, path in (("j1", args.j1), ("j2", args.j2)):
        if not path:
            raise SystemExit("carrier_race score: needs --j1 and --j2")
        with open(path) as fh:
            verdicts[judge] = {d["item_id"]: d["scores"] for d in (json.loads(l) for l in fh if l.strip())}
    t = score(rows, key, verdicts)
    res = {"table": t, "kills": kills(t)}
    _dump(os.path.join(args.out, "score.json"), res)
    print("JUDGED:")
    print_kills(t)
    return res


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m brain.eval.carrier_race")
    ap.add_argument("cmd", choices=("night", "probe", "score"))
    ap.add_argument("--carrier", choices=CARRIERS)
    ap.add_argument("--lives", default=LIVES, help="life_id:seed,...")
    ap.add_argument("--home", default="brain_data/_wg_D_{life}_s{seed}/cp14")
    ap.add_argument("--lives-dir", default="_scratch_data/lives")
    ap.add_argument("--probes", default=PROBES)
    ap.add_argument("--controls", default=CONTROLS)
    ap.add_argument("--out", default="brain_data/_bet/carrier_race")
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--reader", default="brain_data/_tu_reader2_g1l15_s42")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dreams", type=int, default=3)
    ap.add_argument("--steps", type=int, default=2000, help="gradient steps per life, the same for state and dcd")
    ap.add_argument("--max-tellings", type=int, default=0)
    ap.add_argument("--max-day", type=int, default=MAX_DAY)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--j1")
    ap.add_argument("--j2")
    return ap


def main(argv=None, cortex=None):
    args = parser().parse_args(argv)
    if args.cmd == "score":
        return run_score(args)
    if args.cmd == "night" and not args.carrier:
        raise SystemExit("carrier_race night: needs --carrier")
    probes = load_probes(args.probes)   # fail before any model load: no probes, no run
    missing = [life for life, _ in parse_lives(args.lives) if life not in probes]
    if missing:
        raise SystemExit(f"carrier_race: {args.probes} has no probes for {missing}")
    os.makedirs(args.out, exist_ok=True)
    plastic = load_plastic(args, cortex)
    return run_night(args, plastic) if args.cmd == "night" else run_probe(args, plastic)


if __name__ == "__main__":
    main(sys.argv[1:])
