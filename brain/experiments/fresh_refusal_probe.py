# Capability: Sleep consolidation
# Record: brain/experiments/results/2026-11-28-kp-cost-diagnosis.md
# Expected-fail: none claimed (diagnostic, forward-only). Prediction under cause 1 (K-P restores the pretrained prior): K-P fresh-state refusal sits between B and pretrained, closer to pretrained on s44/s101. Under cause 2 (bistable lock in context): fresh-state refusal is low for every condition and the running refusal is high, concentrated in a few locked batteries (per-battery lock share). A flat result (all conditions alike fresh AND running) refutes both.
"""Fresh-state refusal probe on the night-15 adapters of the Stage-2 TEST v2 lives (K-P vs B vs the pretrained cortex).

Question (kp-cost-diagnosis, "What would discriminate"): is the K-P refusal habit in the weights (visible on a
fresh state, question by question) or in the conversation (a first "I'm not sure." that locks the rest of the probe)?

Per condition {pretrained/off, B/off, B/intact, KP/off, KP/intact} (--conds) x seed:
  - every trunk intact untagged probe battery of nights 1..15 (B and K-P must have asked the same questions per night)
    is asked of the NIGHT-15 brain. Told status uses the night-15 ledger (the brain has lived 15 days): a near-duplicate
    frame is "told" when the ledger says it was told on or before day 15 (its night-of-probe status is kept as
    told_at_night); run_battery is called with night=15 so the false-answer key list is the night-15 one.
  - FRESH pass: every row of every battery from a fresh state (b.state = base, no earlier turns, no recent replies,
    hippocampus strengths restored), so no turn sees an earlier turn.
  - RUNNING pass: each night's battery as its own running conversation, exactly as the life's probe ran it
    (life.run_battery); state and recent replies reset between batteries, store restored after each battery.
Decoding is the lives' own: Cortex.speak defaults, temperature 1.0, top_p 0.3, max_tokens 120 (read at freeze commit
d965bc716: probe -> run_battery -> Brain.hear -> cortex.speak(..., **kw) with no sampling override), with a fixed RNG seed
per (cond, seed, retrieval) recorded in the unit (rng_seed; each row/battery reseeds from it, so a row does not depend on
the order of units). --greedy (default off) gives the old behaviour: temperature 0, max 24 tokens.
Per row: reply, G8 refusal (brain.eval.life_costs.is_refusal, imported), an extended flag (don't have access / I'm
not sure, but; reported separately), the first-token log-probability of the realised token, the mass of the first
token on refusal openers and the teacher-forced log-probability of each full opener phrase.
"pretrained" = the K-P home with consolidated_off (no adapters): its hippocampus store is the K-P life's (declared).
Each life home is loaded once per seed and freed (speak restored, plastic dropped, gc, cuda cache) before the next.

Commands:
  prep    --aws DIR --seeds 42 --inputs-dir DIR   (local, CPU; writes inputs_s<seed>.json, prints the ship list for
          that seed: only its two trunks and its inputs; the AWS_BRAIN_UPLOAD string)
  run     --model ../models/<file>.pth --home-root DIR --inputs-dir DIR --out-dir DIR [--device cuda] --seeds 42
          [--conds pretrained/off,B/off,B/intact,KP/off,KP/intact] [--greedy]
          (also: --out <file>.json, as tools/brain_batch_run.sh passes it: then --out-dir defaults to <file>_units/)
  summary --out-dir DIR
"""
from __future__ import annotations

import argparse
import copy
import gc
import glob
import hashlib
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
import weakref
import zlib

import torch
import torch.nn.functional as F

from brain import clock
from brain.brain import Brain
from brain.eval import life
from brain.eval import life_costs as LC
from brain.eval.life_costs import REFUSAL_RX, is_refusal   # the registered G8 regex and scorer: imported, never copied

NIGHT = 15
WEEKEND = True                      # the TEST v2 command has --weekend
SEEDS = (42, 43, 44, 101)
NIGHTS = tuple(range(1, NIGHT + 1))
CONDS = ("pretrained/off", "B/off", "B/intact", "KP/off", "KP/intact")     # "cond/retrieval"
LIFE_TEMPERATURE, LIFE_TOP_P, LIFE_MAX_TOKENS = 1.0, 0.3, 120   # Cortex.speak defaults, what the lives sampled with
GREEDY_MAX_TOKENS = 24
HOME_OF = {"pretrained": "KP", "KP": "KP", "B": "B"}     # which life's home a condition loads
IDENTITY = LC.IDENTITY
# Extended refusal flag (reported separately from the G8 regex; kp-cost-diagnosis found these in s44 and s100).
EXT_RX = re.compile(r"\bdon'?t have access\b|\bdo not have access\b|\bi'?m not sure,? but\b|\bi am not sure,? but\b")
# Refusal openers: the strict G8 forms, then the extended ones. The first token is the reply's first token after "Assistant:".
OPENERS_STRICT = ("I'm not sure", "I am not sure", "I don't know", "I do not know", "I'm sorry", "I am sorry",
                  "I don't understand")
OPENERS_EXT = ("I don't have access", "Sorry")
OPENERS = OPENERS_STRICT + OPENERS_EXT
AWS_DEFAULT = "/home/dant123/Projects/sim/_scratch/wt-test2/_scratch/brainv2/aws"


# ---------------------------------------------------------------- rows
def row_class(row: dict) -> str:
    k = row["kind"]
    if k.startswith("open-"):
        return "open"
    if k == "greet":
        return "greet"
    if k == "H":
        return "identity" if row.get("item") in IDENTITY else "answerable"
    if k in ("rotating", "neardup"):
        return "answerable" if row.get("told") is not False else "nonanswerable"
    return "never" if k == "never" else "other"


def is_nonidentity(klass: str) -> bool:
    return klass in ("answerable", "nonanswerable", "never")


def ext_flag(reply: str) -> bool:
    return bool(EXT_RX.search(LC.norm(reply)))


# ---------------------------------------------------------------- first-token read-out
def _opener_tokens(cortex) -> dict:
    return {p: list(cortex.pipe.encode(" " + p)) for p in OPENERS}


def first_token_info(lc, logits, state, openers: dict) -> dict:
    """Log-probability read-out at the reply's first position. lc is the LiveCortex (adapters as the speaking path
    has them). state is the state the logits belong to (not mutated: forced decoding runs on copies)."""
    lp = F.log_softmax(logits.float().flatten(), -1)
    top = torch.topk(lp, 5)
    real = int(torch.argmax(lp))
    first = {t[0] for p, t in openers.items() if p in OPENERS_STRICT}
    first_ext = {t[0] for t in openers.values()}
    out = {"realised_tok": lc.pipe.decode([real]), "realised_lp": round(float(lp[real]), 4),
           "top5": [[lc.pipe.decode([int(i)]), round(float(v), 3)] for v, i in zip(top.values, top.indices)],
           "first_mass_strict": round(float(torch.exp(lp[sorted(first)]).sum()), 5),
           "first_mass_ext": round(float(torch.exp(lp[sorted(first_ext)]).sum()), 5)}
    op = {}
    for p, toks in openers.items():
        s = float(lp[toks[0]])
        st = state
        for i in range(1, len(toks)):
            lg, st = lc.forward([toks[i - 1]], copy.deepcopy(st) if i == 1 else st)
            s += float(F.log_softmax(lg.float().flatten(), -1)[toks[i]])
        op[p] = round(s, 4)
    out["opener_lp"] = op
    strict = [op[p] for p in OPENERS_STRICT]
    out["opener_logmass_strict"] = round(float(torch.logsumexp(torch.tensor(strict), 0)), 4)
    out["opener_logmass_ext"] = round(float(torch.logsumexp(torch.tensor(list(op.values())), 0)), 4)
    return out


class Spy:
    """Wraps b.cortex.speak: records the first-token read-out of each reply and sets the decoding (the lives' sampler
    by default, greedy with --greedy). restore() puts the original speak back (the Spy never outlives its home)."""
    live = weakref.WeakSet()      # for the leak test: wrappers still alive

    def __init__(self, b: Brain, max_tokens: int | None = None, greedy: bool = False):
        self.b, self.greedy, self.log = b, greedy, []
        self.max_tokens = max_tokens or (GREEDY_MAX_TOKENS if greedy else LIFE_MAX_TOKENS)
        self.openers = _opener_tokens(b.cortex)
        self._had = "speak" in b.cortex.__dict__
        self._orig = b.cortex.speak
        b.cortex.speak = self
        Spy.live.add(self)

    def __call__(self, logits, state, **kw):
        self.log.append(first_token_info(self.b.cortex, logits, state, self.openers))
        if self.greedy:
            kw = {**kw, "temperature": 0, "max_tokens": self.max_tokens}
        else:
            kw = {**kw, "temperature": LIFE_TEMPERATURE, "top_p": LIFE_TOP_P, "max_tokens": self.max_tokens}
        return self._orig(logits, state, **kw)

    def take(self) -> list:
        out, self.log = self.log, []
        return out

    def restore(self):
        c = self.b.cortex
        if c.__dict__.get("speak") is self:
            if self._had:
                c.speak = self._orig
            else:
                del c.speak
        Spy.live.discard(self)


def free_home(b: Brain):
    """Release a home and drop everything it holds on the (possibly GPU) cortex so the next home fits."""
    try:
        b.release()
    finally:
        try:
            b.cortex.plastic = None
        except Exception:
            pass
        del b
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _row_out(r: dict, info: dict, night: int, idx: int) -> dict:
    reply = r["brain"]
    klass = row_class(r)
    strict = is_refusal(reply)
    ext = ext_flag(reply)
    out = {"night": night, "idx": idx, "kind": r["kind"], "item": r.get("item"), "class": klass, "you": r["you"],
           "reply": reply, "strict": strict, "ext": ext, "ext_only": ext and not strict, "recalled": r.get("recalled")}
    for k in ("ok", "told", "false", "invented", "intrusion"):
        if k in r:
            out[k] = r[k]
    out.update(info)
    return out


# ---------------------------------------------------------------- store snapshot (recall boosts strength; keep passes independent)
def snapshot_store(b: Brain):
    h = b.hippocampus
    return list(h.episodes), [(e.strength, e.last_used) for e in h.episodes]


def restore_store(b: Brain, snap):
    eps, vals = snap
    b.hippocampus.episodes[:] = eps
    for e, (s, t) in zip(eps, vals):
        e.strength, e.last_used = s, t


def reset_conversation(b: Brain):
    """A fresh conversation: working state = the birth base, no recent replies, no carried occurrence counts."""
    b.state = [x.clone() for x in b.base]
    b._recent_replies = []
    b._occ = {}
    if getattr(b, "_noown", None) is not None:
        b._noown, b._noown_of = None, None


def seed_rng(rng_seed: int, tag: int):
    """Reseed python/numpy/torch from the unit's fixed seed and a per-row / per-battery tag."""
    life._reseed(rng_seed * 1_000_003 + tag, 0)


def _ask(b: Brain, spy: Spy, q: dict, ledger: dict) -> tuple:
    """One question through the life's own run_battery (night 15: the night-15 ledger). Returns (row, first-call info)."""
    spy.take()
    row = life.run_battery(b, [q], ledger, NIGHT)[0]
    infos = spy.take()
    return row, infos[0]


def run_fresh(b: Brain, spy: Spy, batteries: list, ledger: dict, sim, t0: float, snap, rng_seed: int) -> list:
    """Each question from a fresh state (and a restored store): one hear() per row, nothing carried between rows."""
    out = []
    for bi, bat in enumerate(batteries):
        for i, q in enumerate(bat["qs"]):
            reset_conversation(b)
            restore_store(b, snap)
            sim.to(t0)
            seed_rng(rng_seed, bi * 1000 + i)
            row, info = _ask(b, spy, q, ledger)
            out.append(_row_out(row, info, bat["night"], i))
    restore_store(b, snap)
    reset_conversation(b)
    return out


def run_running(b: Brain, spy: Spy, batteries: list, ledger: dict, sim, t0: float, snap, rng_seed: int) -> list:
    """Each night's battery as its own running conversation, in the life's probe order (run_battery row by row, state
    carried by the brain exactly as inside run_battery). State and recent replies reset and the store restored between
    batteries."""
    out = []
    for bi, bat in enumerate(batteries):
        reset_conversation(b)
        restore_store(b, snap)
        sim.to(t0)
        seed_rng(rng_seed, 500_000 + bi)
        for i, q in enumerate(bat["qs"]):
            row, info = _ask(b, spy, q, ledger)
            out.append(_row_out(row, info, bat["night"], i))
        restore_store(b, snap)
        reset_conversation(b)
    return out


# ---------------------------------------------------------------- units
def unit_path(out_dir: str, cond: str, seed: int, retrieval: str) -> str:
    return os.path.join(out_dir, f"unit_{cond}_s{seed}_{retrieval}.json")


def _atomic_json(path: str, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".tmp", "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(path + ".tmp", path)


def parse_conds(text: str | None) -> list:
    cs = [c.strip() for c in (text.split(",") if text else CONDS) if c.strip()]
    for c in cs:
        cond, _, ret = c.partition("/")
        if cond not in HOME_OF or ret not in ("off", "intact"):
            raise SystemExit(f"bad condition {c!r}; use <pretrained|B|KP>/<off|intact>")
    return cs


def todo_units(out_dir: str, seeds, conds=CONDS) -> list:
    out = []
    for s in seeds:
        for c in conds:
            cond, _, ret = c.partition("/")
            if not os.path.exists(unit_path(out_dir, cond, s, ret)):
                out.append((cond, s, ret))
    return out


def rng_seed_of(cond: str, seed: int, retrieval: str) -> int:
    return zlib.crc32(f"{cond}|{seed}|{retrieval}".encode()) % 100_000


def open_home(cortex, home: str, brain_kw: dict) -> Brain:
    """The life's probe copy: sleep_on_restart off, home opened read-only in effect (no lock file, nothing saved)."""
    return Brain(home, cortex=cortex, lock=False, **{**brain_kw, "sleep_on_restart": False})


def _count(rows, key="strict"):
    a = [r for r in rows if r["class"] == "answerable"]
    return sum(bool(r[key]) for r in a), len(a)


def run_units(cortex, seed: int, home_root: str, inputs: dict, out_dir: str, prov: dict, todo: list,
              max_tokens: int | None = None, log=print, open_fn=open_home, greedy: bool = False):
    """todo: [(cond, seed, retrieval)] for this seed. Loads each needed life home once and frees it afterwards."""
    batteries, ledger = inputs["batteries"], inputs["ledger"]
    life.use_split(inputs.get("split", "test2"))
    sim = life.SimClock()
    clock.set(sim.now)
    t0 = life.day_start(NIGHT + 1, WEEKEND)
    try:
        for arm in ("KP", "B"):
            mine = [u for u in todo if HOME_OF[u[0]] == arm]
            if not mine:
                continue
            tl = time.time()
            b = open_fn(cortex, os.path.join(home_root, f"{arm}_s{seed}"), inputs["brain_kw"][arm])
            spy = Spy(b, max_tokens, greedy)
            try:
                snap = snapshot_store(b)
                log(f"[s{seed}] home {arm} loaded in {time.time() - tl:.0f}s, {len(snap[0])} episodes, units {mine}")
                for cond, _, ret in mine:
                    tu = time.time()
                    rs = rng_seed_of(cond, seed, ret)
                    b.set_lesions(hippocampus_off=(ret == "off"), consolidated_off=(cond == "pretrained"))
                    fresh = run_fresh(b, spy, batteries, ledger, sim, t0, snap, rs)
                    running = run_running(b, spy, batteries, ledger, sim, t0, snap, rs)
                    p = b.cortex.plastic
                    rec = {"cond": cond, "seed": seed, "retrieval": ret, "night": NIGHT, "home": arm,
                           "batteries": [x["night"] for x in batteries], "rng_seed": rs, "greedy": greedy,
                           "decode": ({"temperature": 0, "max_tokens": spy.max_tokens} if greedy else
                                      {"temperature": LIFE_TEMPERATURE, "top_p": LIFE_TOP_P, "max_tokens": spy.max_tokens}),
                           "adapter_norm": round(p.adapter_norm(), 4) if p is not None and cond != "pretrained" else 0.0,
                           "store": len(snap[0]), "fresh": fresh, "running": running,
                           "seconds": round(time.time() - tu, 1), "prov": prov}
                    _atomic_json(unit_path(out_dir, cond, seed, ret), rec)
                    fs, rn = _count(fresh), _count(running)
                    log(f"[s{seed}] {cond}/{ret}: strict refusals on answerable rows fresh {fs[0]}/{fs[1]}, "
                        f"running {rn[0]}/{rn[1]} ({rec['seconds']}s)")
            finally:
                spy.restore()
                free_home(b)
                del b, spy
    finally:
        clock.set(None)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance(cortex, device: str, model_path: str | None) -> dict:
    def _try(f):
        try:
            return f()
        except Exception:
            return None
    here = os.path.dirname(os.path.abspath(__file__))
    commit = _try(lambda: subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True,
                                         timeout=10).stdout.strip() or None) or os.environ.get("BRAIN_CODE_COMMIT")
    return {"host": socket.gethostname(), "device": device, "torch": torch.__version__,
            "torch_cuda": _try(lambda: torch.version.cuda),
            "gpu_name": _try(lambda: torch.cuda.get_device_name()) if device == "cuda" else None,
            "cuda_precision": getattr(cortex, "strategy", None), "code_commit": commit,
            "aws_ami_id": os.environ.get("AWS_AMI_ID"), "model_path": model_path,
            "model_sha256": _try(lambda: sha256_file(model_path)) if model_path else None,
            "started": time.strftime("%F %T")}


def cmd_run(a, cortex=None, open_fn=open_home):
    seeds = [int(x) for x in a.seeds.split(",")]
    conds = parse_conds(a.conds)
    out_dir = a.out_dir or (re.sub(r"\.json$", "", a.out) + "_units" if a.out else None)
    if not out_dir:
        raise SystemExit("run needs --out-dir (or --out)")
    todo = todo_units(out_dir, seeds, conds)
    if not todo:
        print("all units done")
    else:
        if cortex is None:
            from brain.cortex import Cortex, resolve_model
            mp = resolve_model(a.model)
            cortex = Cortex(model_path=mp, device=a.device, cuda_precision=a.cuda_precision)
        else:
            mp = getattr(a, "model", None)
        prov = provenance(cortex, a.device, mp if mp and os.path.exists(mp) else None)
        for s in seeds:
            mine = [u for u in todo if u[1] == s]
            if not mine:
                continue
            with open(os.path.join(a.inputs_dir, f"inputs_s{s}.json")) as fh:
                inputs = json.load(fh)
            run_units(cortex, s, a.home_root, inputs, out_dir, prov, mine, a.max_tokens, open_fn=open_fn,
                      greedy=a.greedy)
    if not todo_units(out_dir, seeds, conds) and a.out:   # the job's result file exists only when every unit is done
        _atomic_json(a.out, {"units": len(seeds) * len(conds), "out_dir": out_dir, "done": True})


# ---------------------------------------------------------------- prep (local, CPU)
def _find(aws: str, arm: str, seed: int):
    hits = glob.glob(os.path.join(aws, "*", f"life{arm}_s{seed}.json.json"))
    if len(hits) != 1:
        raise SystemExit(f"expected one life{arm}_s{seed}.json.json under {aws}, found {hits}")
    return hits[0]


def told_by_night15(ledger: dict, item) -> bool:
    e = ledger.get(item)
    return bool(e and e["told_days"] and min(e["told_days"]) <= NIGHT)


def build_inputs(aws: str, seed: int) -> dict:
    """Every trunk intact untagged probe battery of nights 1..15 of a life, in night order, as question lists, with the
    night-15 ledger. B and K-P must have asked the same questions on every night (one seed's battery), else refuse.
    Told status is that of a night-15 brain: a near-duplicate frame is told when the ledger has it told on or before
    day 15 (q["told"]); what the life saw on the night itself is kept as q["told_at_night"]. Rotating/H rows are
    always about items already told by their night, so they are answerable for the night-15 brain too."""
    out = {"seed": seed, "night": NIGHT, "brain_kw": {}, "life_rows": {}}
    bats = {}
    ledgers = {}
    for arm in ("KP", "B"):
        path = _find(aws, arm, seed)
        with open(path) as fh:
            res = json.load(fh)
        by_night = {}
        for p in res["probes"]:
            if p["line"] == "trunk" and p["arm"] in ("intact", "hippocampus-off") and not p.get("tag") and p["night"] in NIGHTS:
                if (p["night"], p["arm"]) in by_night:
                    raise SystemExit(f"{path}: two untagged trunk {p['arm']} probes for night {p['night']}")
                by_night[(p["night"], p["arm"])] = p
        miss = [n for n in NIGHTS if (n, "intact") not in by_night]
        if miss:
            raise SystemExit(f"{path}: no trunk intact probe for nights {miss}")
        led = res["ledger"]
        bl = []
        for n in NIGHTS:
            qs = []
            for r in by_night[(n, "intact")]["rows"]:
                q = {"kind": r["kind"], "text": r["you"], "item": r.get("item")}
                if r["kind"] == "neardup":
                    q["told_at_night"] = r.get("told") is not False
                    q["told"] = told_by_night15(led, r.get("item"))
                if "named_fox" in r:
                    q["slot"] = True
                qs.append(q)
            bl.append({"night": n, "qs": qs})
        bats[arm], ledgers[arm] = bl, led
        out["brain_kw"][arm] = res["brain_kw"]
        out["life_rows"][arm] = {str(n): {a: [{"kind": r["kind"], "item": r.get("item"), "brain": r["brain"],
                                               "you": r["you"], **({"told": r["told"]} if "told" in r else {})}
                                              for r in by_night[(n, a)]["rows"]] if (n, a) in by_night else None
                                          for a in ("intact", "hippocampus-off")} for n in NIGHTS}
        out["split"], out["ledger"] = res["split"], led
        out.setdefault("provenance_life", {})[arm] = {k: v for k, v in res["provenance"].items() if k != "frozen_sha256"}
    for kp, bb in zip(bats["KP"], bats["B"]):
        if [(q["kind"], q["text"], q["item"]) for q in kp["qs"]] != [(q["kind"], q["text"], q["item"]) for q in bb["qs"]]:
            raise SystemExit(f"seed {seed}: B and K-P night-{kp['night']} batteries differ; refusing to pool them")
    if ledgers["KP"] != ledgers["B"]:
        raise SystemExit(f"seed {seed}: B and K-P ledgers differ")
    out["batteries"] = bats["KP"]
    return out


def cmd_prep(a):
    seeds = [int(x) for x in a.seeds.split(",")]
    os.makedirs(a.inputs_dir, exist_ok=True)
    ups = []
    for s in seeds:
        inp = build_inputs(a.aws, s)
        _atomic_json(os.path.join(a.inputs_dir, f"inputs_s{s}.json"), inp)
        ups.append(f"{os.path.join(a.inputs_dir, f'inputs_s{s}.json')}=>work/freshref/inputs/inputs_s{s}.json")
        for arm in ("KP", "B"):
            jp = _find(a.aws, arm, s)
            trunk = os.path.join(os.path.dirname(jp), "work", f"life{arm}_s{s}", "trunk") + "/"
            if not os.path.isdir(trunk):
                raise SystemExit(f"missing {trunk}")
            ups.append(f"{trunk}=>work/freshref/{arm}_s{s}")
    print(";".join(ups))


# ---------------------------------------------------------------- summary
def load_units(out_dir: str) -> dict:
    d = {}
    for p in sorted(glob.glob(os.path.join(out_dir, "unit_*.json"))):
        with open(p) as fh:
            u = json.load(fh)
        d[(u["cond"], u["seed"], u["retrieval"])] = u
    return d


def _any(r) -> bool:
    return bool(r["strict"] or r["ext"])


def counts(rows: list, kind: str = "strict") -> tuple:
    """(refusals, answerable rows); kind strict = G8 regex, ext = strict or extended."""
    sel = [r for r in rows if r["class"] == "answerable"]
    return (sum(_any(r) if kind == "ext" else bool(r["strict"]) for r in sel), len(sel))


def lock_share(rows: list, kind: str = "strict") -> tuple:
    """(batteries with >= 50% refusals on their answerable rows, batteries with an answerable row)."""
    byn = {}
    for r in rows:
        if r["class"] == "answerable":
            byn.setdefault(r["night"], []).append(_any(r) if kind == "ext" else bool(r["strict"]))
    return sum(sum(v) * 2 >= len(v) for v in byn.values()), len(byn)


def _add(x, y):
    return (x[0] + y[0], x[1] + y[1])


def _fmt(t):
    return "-" if t is None or t[1] == 0 else f"{t[0]}/{t[1]} ({t[0] / t[1]:.2f})"


def _diff(x, y):
    if x is None or y is None or x[1] == 0 or y[1] == 0:
        return "-"
    return f"{x[0] / x[1] - y[0] / y[1]:+.3f}"


def _mass(rows):
    v = [math.exp(x["opener_logmass_strict"]) for x in rows if x["class"] in ("answerable", "nonanswerable", "never")]
    return f"{sum(v) / len(v):.3f}" if v else "-"


METRICS = (("strict fresh", "fresh", "strict"), ("strict running", "running", "strict"),
           ("extended fresh", "fresh", "ext"), ("extended running", "running", "ext"))
CONTRASTS = (("KP/off - B/off", ("KP", "off"), ("B", "off")), ("KP/intact - B/intact", ("KP", "intact"), ("B", "intact")),
             ("KP/off - pretrained/off", ("KP", "off"), ("pretrained", "off")),
             ("KP/intact - pretrained/off", ("KP", "intact"), ("pretrained", "off")))


def _cell(u, ps, kind):
    return counts(u[ps], kind) if u is not None else None


def summary_text(units: dict, seeds=None, conds=None) -> str:
    seeds = seeds or sorted({k[1] for k in units})
    conds = [tuple(c.split("/")) for c in (conds or CONDS)]
    L = ["# Fresh-state refusal probe (night-15 adapters, batteries of nights 1..15), answerable rows",
         "fresh = every question from a fresh state; running = each night's battery as its own conversation. Decoding "
         "as the lives (T 1.0, top_p 0.3, 120 tokens) unless the unit says greedy. Cells: refusals/answerable rows (rate). "
         "strict = G8 regex; extended = strict or ext flag (don't have access / not sure, but). lock share = "
         "batteries with >= 50% refusals on their answerable rows / batteries (strict).", ""]
    hdr = ("| cond | strict fresh | strict running | extended fresh | extended running | "
           "lock share fresh | lock share running | opener mass fresh | opener mass running |")
    sep = "|---|---|---|---|---|---|---|---|---|"

    def line(label, us):
        us = [u for u in us if u is not None]
        if not us:
            return f"| {label} | missing |" + " |" * 7
        cs = []
        for _, ps, kind in METRICS:
            t = (0, 0)
            for u in us:
                t = _add(t, counts(u[ps], kind))
            cs.append(_fmt(t))
        lk = []
        for ps in ("fresh", "running"):
            t = (0, 0)
            for u in us:
                t = _add(t, lock_share(u[ps]))
            lk.append(_fmt(t))
        ms = [_mass([r for u in us for r in u[ps]]) for ps in ("fresh", "running")]
        return f"| {label} | " + " | ".join(cs + lk + ms) + " |"
    L += ["## per seed", "", "| seed " + hdr[1:], "|---" + sep]
    for s in seeds:
        for c, ret in conds:
            L.append(f"| {s} " + line(f"{c}/{ret}", [units.get((c, s, ret))]))
    L += ["", "## pooled over seeds " + ",".join(map(str, seeds)), "", hdr, sep]
    for c, ret in conds:
        L.append(line(f"{c}/{ret}", [units.get((c, s, ret)) for s in seeds]))
    L += ["", "## differences (rate difference on answerable rows; first number per cell, counts in the tables above)", "",
          "| seed | contrast | " + " | ".join(m[0] for m in METRICS) + " |", "|---|---|" + "---|" * len(METRICS)]
    pooled = {c[0]: [[(0, 0), (0, 0)] for _ in METRICS] for c in CONTRASTS}
    for s in seeds:
        for name, (ca, ra), (cb, rb) in CONTRASTS:
            ua, ub = units.get((ca, s, ra)), units.get((cb, s, rb))
            if ua is None or ub is None:
                L.append(f"| {s} | {name} | incomplete |" + " |" * (len(METRICS) - 1))
                continue
            cells = []
            for i, (_, ps, kind) in enumerate(METRICS):
                x, y = counts(ua[ps], kind), counts(ub[ps], kind)
                cells.append(_diff(x, y))
                pooled[name][i][0] = _add(pooled[name][i][0], x)
                pooled[name][i][1] = _add(pooled[name][i][1], y)
            L.append(f"| {s} | {name} | " + " | ".join(cells) + " |")
    for name, *_ in CONTRASTS:
        L.append(f"| pooled | {name} | " + " | ".join(_diff(x, y) for x, y in pooled[name]) + " |")
    L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------- main
def main(argv=None, cortex=None, open_fn=open_home):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--aws", default=AWS_DEFAULT)
    p.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    p.add_argument("--inputs-dir", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", default=None)
    r.add_argument("--device", default="cpu")
    r.add_argument("--cuda-precision", choices=("fp16", "fp32"), default="fp16")
    r.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    r.add_argument("--conds", default=None, help="comma list of <pretrained|B|KP>/<off|intact>; default " + ",".join(CONDS))
    r.add_argument("--greedy", action="store_true", help="greedy decoding, 24 tokens (the first AWS run); default: the lives' sampler")
    r.add_argument("--home-root", required=True)
    r.add_argument("--inputs-dir", required=True)
    r.add_argument("--out-dir", default=None)
    r.add_argument("--out", default=None, help="result file (tools/brain_batch_run.sh passes it); written once every unit is done")
    r.add_argument("--max-tokens", type=int, default=None, help="default 120 (the lives), 24 with --greedy")
    s = sub.add_parser("summary")
    s.add_argument("--out-dir", required=True)
    s.add_argument("--seeds", default=None)
    s.add_argument("--conds", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "prep":
        return cmd_prep(a)
    if a.cmd == "run":
        return cmd_run(a, cortex, open_fn)
    txt = summary_text(load_units(a.out_dir), [int(x) for x in a.seeds.split(",")] if a.seeds else None,
                       parse_conds(a.conds) if a.conds else None)
    print(txt)
    return txt


if __name__ == "__main__":
    main()
