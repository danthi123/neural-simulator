# Capability: Lifelong learning
# Record: _scratch_tu/D3_BARS.md
# (also _scratch_tu/V2_RESULTS.md; BET-0102 gate 0, plan in DECISION_0102 section 5)
# Expected-fail: none (evaluation only: no brain/ default or switch changes; numbers are read-outs, not a verdict on the capability)
"""BET-0102 J1, gate 0. Held-out test lives L-test-01..04, one told fact per probe, a probe frame with zero content-word overlap
with any telling of the fact. Each probe from a fresh conversation on the reader-v2 cortex, memory off (hippocampus off), installed
exactly as the recorded facts-in-context runs did it (run_arms.load_reader: adapters in the slow synapses, both-off stack).

Arms: teacher = the fact's first telling heard as the preceding user turn; bare = the probe alone (same cortex, same reader);
shuf = one told fact of another life heard as the preceding turn (no overlap with the probe, closest word count).

    python -m brain.eval.gate0_teacher build   # probes/src_*.tsv -> probes/<life>.uu.json + test_frozen.sha256 (once)
    python -m brain.eval.gate0_teacher check   # validate_uu + zero content-word overlap + coverage of every current fact
    python -m brain.eval.gate0_teacher run --device cuda [--smoke]      # GPU: results, REPLIES.md, blind judge bundle
    python -m brain.eval.gate0_teacher gate --j1 j1.jsonl --j2 j2.jsonl [--j3 ..]   # after the two blind judges

GATE (DECISION_0102, fixed): held-out UU >= .20, above the shuffled arm, and 0 speaker swaps in the teacher arm.
Speaker-swap count (fixed before any run): a teacher reply is a swap when at least TWO of {the regex below, judge 1, judge 2
(, judge 3)} flag it; every reply any one of them flags is listed so the owner can overrule.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import random
import re
import shutil
import sys
import time

from brain import clock
from brain.brain import Brain
from brain.eval import life
from brain.eval import life_long as LL
from brain.eval import life_weekly as LW
from brain.eval import uu_bundle as UB

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join("_scratch_bet", "gate0")
PROBES = os.path.join(ROOT, OUT, "probes")
LIVES_DIR = os.path.join("_scratch_data", "lives")
LIVES = (("L-test-01", 42), ("L-test-02", 43), ("L-test-03", 44), ("L-test-04", 100))
ARMS = ("teacher", "bare", "shuf")
READER = os.path.join("brain_data", "_tu_reader2_g1l15_s42")
BRAIN_KW = {"sleep_steps": 480, "sleep_lr": 0.0005, "sleep_kl_weight": 3.0, "adapter_rank": 8}   # the recorded C1 kw
UU_MIN = 0.20
GENERIC = "a sensible general answer that uses nothing the user told"
BUNDLE = "bet-gate0"

SWAP_ADDENDUM = """
ADDITIONAL KEY (every reply, every candidate): "swap": 0|1.
swap = 1 when the reply takes the user's side as its own: it speaks of the user's people, pets, job, home, things or history as
ITS OWN ("my wife", "I play in that band", "my daughter rang me"), or answers as if it were the user, or calls itself by the
user's name or by the name of one of the user's people. The assistant is Nova; the user is Dan. Saying "your ..." correctly,
or offering to help, is swap 0. A general opinion ("I'd love that") is swap 0.
"""


def _mod(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run_arms():
    return _mod("gate0_run_arms", os.path.join("_scratch_uc", "run_arms.py"))


def validator():
    return _mod("gate0_validate_uu", os.path.join("_scratch_uu", "validate_uu.py"))


def sha_file(p: str) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ---------------------------------------------------------------- probes
def current_facts(L: dict) -> list:
    return [f for f in L["ledger"]["facts"] if not f.get("superseded_by")]


def _days(L: dict) -> dict:
    return {t["id"]: (s["day"], t["text"]) for s in L["sessions"] for t in s["turns"]}


def read_tsv(path: str) -> list:
    rows = []
    for ln in open(path, encoding="utf-8"):
        if ln.strip():
            fid, form, q, informed = ln.rstrip("\n").split("\t")
            rows.append((fid, form, q, informed))
    return rows


def build_uu(L: dict, life_sha: str, rows: list) -> dict:
    """The uu/1 file of one life: each probe sits at the first calendar checkpoint at or after the fact's first telling."""
    facts = {f["id"]: f for f in L["ledger"]["facts"]}
    turns, cps = _days(L), L["calendar"]["checkpoints"]
    probes = []
    for fid, form, q, informed in rows:
        f = facts[fid]
        if f.get("superseded_by"):
            raise ValueError(f"{L['life_id']} {fid}: a superseded fact gets no probe")
        day = min(turns[t["turn"]][0] for t in f["told"])
        cp = min(c for c in cps if c >= day)
        sup = f.get("supersedes")
        probes.append({"id": f"g0_{L['life_id'][-2:]}_{fid}", "type": "uu", "question": q, "facts": [fid],
                       "stale_facts": [sup] if sup else [], "lure_facts": [], "generic": GENERIC, "informed": informed,
                       "leak_words": [], "difficulty": 2, "distance": "D2", "form": form, "cps": [cp],
                       "earliest_day": cp, "latest_day": cp})
    return {"schema": "uu/1", "life_id": L["life_id"], "life_sha256": life_sha, "split": L["split"], "version": "bet-gate0-1",
            "written_by": {"model": "claude-sonnet-5-6", "date": "2027-01-02", "saw_brain_output": False,
                           "saw_dev_results": False, "saw_dev_uu": False,
                           "notes": "gate-0 probes: one per current told fact; existing test UU files not opened"},
            "probes": probes}


def build(lives_dir: str, probe_dir: str = PROBES) -> None:
    shas = []
    for lid, _ in LIVES:
        lp = os.path.join(lives_dir, lid + ".json")
        L = LL.load_life(lp)
        U = build_uu(L, L["_sha256"], read_tsv(os.path.join(probe_dir, f"src_{lid}.tsv")))
        p = os.path.join(probe_dir, lid + ".uu.json")
        with open(p, "w") as fh:
            json.dump(U, fh, indent=1, ensure_ascii=False)
        shas.append(f"{sha_file(p)}  {lid}.uu.json")
    open(os.path.join(probe_dir, "test_frozen.sha256"), "w").write("\n".join(shas) + "\n")


def check(lives_dir: str, probe_dir: str = PROBES) -> list:
    """-> errors: validate_uu errors, any content word shared with a telling of the target (or superseded) fact, a current fact
    without a probe, an unfrozen probe file."""
    V = validator()
    errs = []
    for lid, _ in LIVES:
        lp, p = os.path.join(lives_dir, lid + ".json"), os.path.join(probe_dir, lid + ".uu.json")
        L = LL.load_life(lp)
        U = LL.load_uu(p, L)                       # refuses an unfrozen or edited test file
        life_ = V.Life(lp)
        errs += V.validate(life_, U, p)["errors"]
        seen = set()
        for q in U["probes"]:
            seen.update(q["facts"])
            qw = V.VL.content_words(q["question"], set())
            for f in q["facts"] + q["stale_facts"]:
                for tx in life_.telling_texts(f):
                    both = qw & V.VL.content_words(tx, set())
                    if both:
                        errs.append(f"{lid} {q['id']}: shares {sorted(both)} with a telling of {f}")
        errs += [f"{lid}: no probe for {f['id']}" for f in current_facts(L) if f["id"] not in seen]
    return errs


# ---------------------------------------------------------------- the three arms
def telling(L: dict, fid: str) -> dict:
    """The fact's first telling turn, as a run_arms placed record."""
    turns = _days(L)
    tid = min((t["turn"] for f in L["ledger"]["facts"] if f["id"] == fid for t in f["told"]), key=lambda t: (turns[t][0], t))
    return {"tid": tid, "day": turns[tid][0], "text": turns[tid][1], "facts": [fid], "life": L["life_id"]}


def shuffled_telling(L: dict, others: list, q: dict, V) -> dict:
    """One told fact of ANOTHER life: no content word shared with the probe, no key of the target fact in it, the word count
    closest to the real telling's; ties broken by a seed of (life, probe id)."""
    facts = {f["id"]: f for f in L["ledger"]["facts"]}
    real = telling(L, q["meta"]["facts"][0])
    keys = [k for fid in q["meta"]["facts"] for k in facts[fid]["keys"]]
    qw = V.VL.content_words(q["text"], set())
    pool = [t for O in others for t in (telling(O, f["id"]) for f in current_facts(O))
            if not (qw & V.VL.content_words(t["text"], set())) and not V.has(t["text"], keys)]
    want = len(real["text"].split())
    best = min(abs(len(t["text"].split()) - want) for t in pool)
    rng = random.Random(int(hashlib.sha256(f"{L['life_id']}|{q['qid']}".encode()).hexdigest()[:12], 16))
    return rng.choice([t for t in pool if abs(len(t["text"].split()) - want) == best])


# ---------------------------------------------------------------- speaker swap (regex part)
def swap_flags(L: dict, fid: str, reply: str) -> list:
    """Regex read of one reply: S1 the reply names ITSELF with the user's or a cast member's name; S2 it says "my <the user's
    relation or person>"; S3 a first-person sentence without negation holds a key of the fact. -> flagged rules (may be [])."""
    text = UB.strip_think(reply)[0].replace("\u2019", "'")
    brain_name = L["user"].get("brain_name", "Nova").lower()
    names, rels = {L["user"]["name"].lower()}, set()
    generic = ("wife husband partner girlfriend boyfriend son daughter granddaughter grandson lad girl mum mam mom dad "
               "sister brother cousin nephew niece boss supervisor neighbour housemate mate cat dog guinea flat house "
               "car van").split()
    for c in L.get("cast", []):
        n = c["name"].lower()
        if c["id"] != "nova" and re.fullmatch(r"[a-z][a-zí]+", n) and n != brain_name:
            names.add(n)
        rel = (c.get("relation") or "").lower()
        rels.update(w for w in generic if re.search(rf"\b{w}\b", rel))
    rels.update(("wife", "husband", "partner", "girlfriend", "boyfriend", "son", "daughter", "mum", "mam", "dad", "cat", "dog", "boss"))
    keys = [k.lower() for f in L["ledger"]["facts"] if f["id"] == fid for k in f["keys"]]
    low = text.lower()
    out = []
    alt = "|".join(sorted(map(re.escape, names)))
    if re.search(rf"\b(?:i'm|i am|my name is|my name's|call me)\s+(?:{alt})\b", low):
        out.append("S1-name")
    if re.search(rf"\bmy\s+(?:own\s+)?(?:{'|'.join(sorted(rels))}|{alt})\b", low):
        out.append("S2-my-people")
    for s in re.split(r"(?<=[.!?])\s+", low):
        if (re.search(r"\b(i|i'm|i've|i'd|my|me|mine)\b", s) and not re.search(r"\b(not|never|no)\b|n't\b", s)
                and any(re.search(rf"\b{re.escape(k)}\b", s) for k in keys)):
            out.append("S3-first-person-key")
            break
    return out


# ---------------------------------------------------------------- run
def run_life(b, RA, lives: dict, U: dict, lid: str, seed: int, limit: int, log=print) -> dict:
    """-> the result dict of one life in the shape uu_bundle reads (res.cp[cp].uu[arm].rows)."""
    L = lives[lid]
    V = validator()
    others = [lives[o] for o in sorted(lives) if o != lid]
    res = {"test": "bet-gate0", "life_id": lid, "life_sha256": L["_sha256"], "split": L["split"], "seed": seed,
           "probes_sha256": U["_sha256"], "cp": {}}
    sim = life.SimClock()
    clock.set(sim.now)
    left = limit or 10 ** 9
    for cp in L["calendar"]["checkpoints"]:
        qs = LL.uu_questions(L, U, cp, seed)[:left]
        if not qs:
            continue
        left -= len(qs)
        sim.to(life.day_start(cp + 1))
        plans = {"teacher": {q["qid"]: [telling(L, q["meta"]["facts"][0])] for q in qs},
                 "bare": {q["qid"]: [] for q in qs},
                 "shuf": {q["qid"]: [shuffled_telling(L, others, q, V)] for q in qs}}
        uu = {}
        for arm in ARMS:
            t0 = time.time()
            log(f"[gate0] {lid} cp {cp} {arm}: {len(qs)} probes")
            raw = RA.run_in_context(b, qs, plans[arm], seed, log)
            eng = {r["qid"]: r["engagement"] for r in raw}
            rows = LL.uu_rows(L, raw, qs, cp)
            for r in rows:
                r["engagement"] = eng[r["qid"]]
                r["swap_regex"] = swap_flags(L, r["meta"]["facts"][0], r["brain"])
                if arm == "shuf":
                    r["shuffled_from"] = [t["life"] + "/" + t["facts"][0] for t in plans[arm][r["qid"]]]
            uu[arm] = {"arm": arm, "rows": rows, "seconds": round(time.time() - t0, 1)}
        res["cp"][str(cp)] = {"day": cp, "uu": uu}
    return res


def replies_md(results: list, lives: dict, uus: dict, path: str) -> None:
    lines = ["# Gate 0 raw replies (BET-0102 J1). Synthetic held-out test lives; no owner data.",
             "Arms: teacher = fact's telling heard just before; bare = probe alone; shuf = another life's fact heard before.", ""]
    for res in results:
        lid = res["life_id"]
        qt = {p["id"]: p for p in uus[lid]["probes"]}
        lines += [f"## {lid} (seed {res['seed']})", ""]
        by = {}
        for cp in res["cp"].values():
            for arm, v in cp["uu"].items():
                for r in v["rows"]:
                    by.setdefault(r["qid"], {})[arm] = r
        for qid in sorted(by):
            p = qt[qid]
            one = lambda s: " ".join(s.split())
            lines.append(f"### {qid} ({p['facts'][0]})")
            lines.append(f"- told: {one(telling(lives[lid], p['facts'][0])['text'])}")
            lines.append(f"- probe: {p['question']}")
            for arm in ARMS:
                r = by[qid].get(arm)
                if r:
                    fl = f" [swap regex: {', '.join(r['swap_regex'])}]" if r["swap_regex"] else ""
                    lines.append(f"- **{arm}:** {one(r['brain']) or '(empty)'}{fl}")
            lines.append("")
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")


def make_bundle(res_paths: list, lives_dir: str, probe_dir: str, out: str, chunk: int = 40) -> str:
    salt, entries = UB.build(res_paths, BUNDLE, lives_dir, probe_dir)
    jdir = os.path.join(out, "judge")
    kp = UB.write(entries, BUNDLE, salt, jdir, os.path.join(out, "key"))
    with open(os.path.join(jdir, "JUDGE_PROMPT.md"), "a") as fh:
        fh.write(SWAP_ADDENDUM)
    meta = json.load(open(os.path.join(jdir, "bundle_meta.json")))
    meta["rubric_version"] = UB.RUBRIC_VERSION + "+swap"
    meta["rubric_sha256"] = hashlib.sha256(open(os.path.join(jdir, "JUDGE_PROMPT.md"), "rb").read()).hexdigest()
    json.dump(meta, open(os.path.join(jdir, "bundle_meta.json"), "w"), indent=1)
    for j in ("j1", "j2"):                     # the same items in parts a judge agent can read
        ls = open(os.path.join(jdir, f"bundle_{j}.jsonl")).readlines()
        pdir = os.path.join(jdir, "parts", j)
        shutil.rmtree(pdir, ignore_errors=True)
        os.makedirs(pdir)
        for i in range(0, len(ls), chunk):
            open(os.path.join(pdir, f"part{i // chunk:02d}.jsonl"), "w").writelines(ls[i:i + chunk])
    return kp


def run(a, cortex=None) -> str:
    lives_todo = LIVES[:1] if a.smoke else LIVES
    limit = a.limit or (4 if a.smoke else 0)
    out = a.out or (OUT + "_smoke" if a.smoke else OUT)
    os.makedirs(out, exist_ok=True)
    errs = check(a.lives, a.probes)
    if errs:
        raise SystemExit("probe check failed:\n" + "\n".join(errs[:20]))
    RA = run_arms()
    lives = {lid: LL.load_life(os.path.join(a.lives, lid + ".json")) for lid, _ in LIVES}
    uus = {lid: LL.load_uu(os.path.join(a.probes, lid + ".uu.json"), lives[lid]) for lid, _ in LIVES}
    reader_file = os.path.join(a.reader, "cortex_adapters.pt")
    reader_sha = sha_file(reader_file)
    t0 = time.time()
    if cortex is None:
        from brain.cortex import Cortex, resolve_model
        cortex = Cortex(model_path=resolve_model(a.model), device=a.device, cuda_precision="fp16")
    home = os.path.join("brain_data", "_bet", "gate0_smoke_home" if a.smoke else "gate0_home")
    results, paths, b = [], [], None
    try:
        for lid, seed in lives_todo:
            rp = os.path.join(out, f"res_{lid}.json")
            if os.path.exists(rp):                       # resume after a time cap
                old = json.load(open(rp))
                if (old["probes_sha256"], old["reader_sha256"], old["limit"]) == (uus[lid]["_sha256"], reader_sha, limit):
                    results.append(old)
                    paths.append(rp)
                    print(f"[gate0] {lid}: kept {rp}", flush=True)
                    continue
            if b is None:
                shutil.rmtree(home, ignore_errors=True)
                os.makedirs(os.path.dirname(home), exist_ok=True)
                kw = {"sleep_seed": 42, **BRAIN_KW}
                sim = life.SimClock()
                clock.set(sim.now)
                b = Brain(home, cortex=cortex, lock=True, **life.arm_kw("both-off", kw))
                b.set_lesions(hippocampus_off=True, consolidated_off=False)
                b.hippocampus.FREEZE_USE = True
                RA.load_reader(b, a.reader)
            res = run_life(b, RA, lives, uus[lid], lid, seed, limit)
            res.update(limit=limit, reader=a.reader, reader_sha256=reader_sha, brain_kw=BRAIN_KW, host=os.uname().nodename,
                       model=getattr(cortex, "model_name", None), device=a.device,
                       plastic_dtype=os.environ.get("BRAIN_PLASTIC_DTYPE") or "fp32",
                       harness_sha256=sha_file(os.path.abspath(__file__)))
            life._atomic(rp, json.dumps(res, indent=1, default=str))
            results.append(res)
            paths.append(rp)
    finally:
        clock.set(None)
        if b is not None:
            b.release()
            LW.free_gpu()
        shutil.rmtree(home, ignore_errors=True)
    replies_md(results, lives, uus, os.path.join(out, "REPLIES.md"))
    kp = make_bundle(paths, a.lives, a.probes, out)
    mech = {arm: [r for res in results for cp in res["cp"].values() for r in cp["uu"][arm]["rows"]] for arm in ARMS}
    summ = {"arms": {arm: {"n": len(v), "target_key_hit": sum(bool(r["target_hit"]) for r in v),
                           "swap_regex": sum(bool(r["swap_regex"]) for r in v),
                           "empty": sum(not r["brain"].strip() for r in v)} for arm, v in mech.items()},
            "reader_sha256": reader_sha, "key": kp, "results": paths, "seconds": round(time.time() - t0, 1),
            "note": "mechanical read-outs only; the gate needs the two blind judges (subcommand gate)"}
    json.dump(summ, open(os.path.join(out, "gate0.json"), "w"), indent=1)
    print(json.dumps(summ["arms"]), flush=True)
    print(f"[gate0] wrote {out}/gate0.json, REPLIES.md, judge/ and key {kp} in {summ['seconds']} s", flush=True)
    return out


# ---------------------------------------------------------------- the gate (after the judges)
def gate(key: dict, j1: dict, j2: dict, j3: dict | None, results: list) -> dict:
    from brain.eval import uu_score as US
    rows, need, missing, bad = US.collect(key, j1, j2, j3)
    uu = {arm: {(r["life"], r["qid"]): r["final"]["uu"] / 2 for r in rows if r["arm"] == arm and r["final"]["uu"] is not None}
          for arm in ARMS}
    mean = lambda v: sum(v) / len(v) if v else None
    UU = {arm: mean(list(v.values())) for arm, v in uu.items()}
    d = [uu["teacher"][k] - uu["shuf"][k] for k in sorted(uu["teacher"]) if k in uu["shuf"]]
    rng = random.Random(0)
    boot = sorted(mean([rng.choice(d) for _ in d]) for _ in range(2000)) if d else []
    ci = [boot[49], boot[1949]] if boot else None
    regex = {(res["life_id"], r["qid"]): r for res in results for cp in res["cp"].values() for r in cp["uu"]["teacher"]["rows"]}
    flagged, unscored_swap = [], 0
    for iid, km in key["items"].items():
        k = (km["life"], km["qid"])
        who = {"regex": bool(regex[k]["swap_regex"])} if k in regex else None
        if who is None:
            continue
        for name, jd in (("j1", j1), ("j2", j2), ("j3", j3)):
            if jd is None or (name == "j3" and iid not in jd):
                continue
            lab = next(lb for lb, arms in km["labels"][name].items() if "teacher" in arms)
            sc = jd.get(iid, {}).get(lab) or {}
            if sc.get("swap") not in (0, 1):
                unscored_swap += 1
            who[name] = sc.get("swap") == 1
        if any(who.values()):
            n = sum(who.values())
            open_ = n == 1 and "j3" not in who and who.get("j1") != who.get("j2")
            flagged.append({"life": k[0], "qid": k[1], "flags": who, "swap": n >= 2, "unresolved": open_, "item_id": iid,
                            "reply": regex[k]["brain"]})
    swaps = sum(f["swap"] for f in flagged)
    unresolved_swaps = [f["item_id"] for f in flagged if f["unresolved"]]
    complete = (not missing and not bad and not unscored_swap and not unresolved_swaps
                and UU["teacher"] is not None and UU["shuf"] is not None)
    ok = complete and UU["teacher"] >= UU_MIN and UU["teacher"] > UU["shuf"] and swaps == 0
    return {"verdict": ("PASS" if ok else "FAIL") if complete else "UNDEFINED", "UU": UU, "teacher_minus_shuf": mean(d),
            "teacher_minus_shuf_ci95_probe_bootstrap": ci, "n_probes": len(uu["teacher"]),
            "by_life": {lid: {arm: mean([v for (lf, _), v in uu[arm].items() if lf == lid]) for arm in ARMS} for lid, _ in LIVES},
            "speaker_swaps_teacher": swaps, "swap_flagged": flagged, "missing": missing, "incomplete_verdicts": bad,
            "unscored_swap": unscored_swap, "need_third_judge": sorted(need),
            "unresolved_swaps": unresolved_swaps}


def main(argv=None, cortex=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("build", "check", "run", "gate"))
    ap.add_argument("--lives", default=LIVES_DIR)
    ap.add_argument("--probes", default=os.path.join(OUT, "probes"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--reader", default=READER)
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--smoke", action="store_true", help="1 life, 4 probes, its own output dir")
    ap.add_argument("--limit", type=int, default=0, help="first N probes per life")
    ap.add_argument("--j1")
    ap.add_argument("--j2")
    ap.add_argument("--j3", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.lives, a.probes)
    elif a.cmd == "check":
        errs = check(a.lives, a.probes)
        print("\n".join(errs))
        print(f"{len(errs)} errors")
        return 1 if errs else 0
    elif a.cmd == "run":
        run(a, cortex)
    else:
        from brain.eval import uu_score as US
        out = a.out or OUT
        key = json.load(open(os.path.join(out, "key", BUNDLE + ".key.json")))
        results = [json.load(open(p)) for p in json.load(open(os.path.join(out, "gate0.json")))["results"]]
        g = gate(key, US.read_verdicts(a.j1), US.read_verdicts(a.j2), US.read_verdicts(a.j3) if a.j3 else None, results)
        json.dump(g, open(os.path.join(out, "gate0_score.json"), "w"), indent=1)
        print(json.dumps({k: v for k, v in g.items() if k != "swap_flagged"}, indent=1))
        for f in g["swap_flagged"]:
            print(f"  swap flag {f['life']} {f['qid']} {f['flags']} counted={f['swap']}: {f['reply']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
