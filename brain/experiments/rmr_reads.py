# Capability: Episodic recall
# Record: brain/research/2026-12-15-told-question-selector-round.md (section 4, Step 0a' gate, bars fixed there);
#   prereg copy brain/research/2026-12-15-rmr-gate-0a-prereg.md (committed before any read)
# Expected-fail: likely (round prior ~0.2; rho3's told coverage may be item-specific (the "work" row) or a frozen-LM
#   response to the question form; missing prerequisites: told-source tag, paraphrase-robust cue (PREREQUISITES.md))
"""RMR Step 0a': READ-ONLY reads of B*'s recollection mass rho3 (mean of the top-m per-candidate rho, m = 3), B*'s own
rho (the top candidate) and cortex R (cue_response), and the registered reads gate. Nothing in brain/*.py is edited; no
reply is generated in `reads`; no switch, no default. Fresh homes s212-217 are not built (that bar is NOT RUN).

Per-candidate rho is computed by bstar_cands below: recollection.bstar's own arithmetic (its _greedy / _lp, K, the
hippocampus's GAIN, the raw-S0 top K over the live cortex's similarities), returning every candidate's rho instead of
the best. max(bstar_cands) == recollection.bstar's (best, j) exactly (CPU-tested). Skip = Brain._hil_read's (permanent
episodes only under recall_skip_permanent; False on the B* homes). Unlike _hil_read, EVERY row is read, with or without
"?" (the round: no "?" anywhere except the qlic control), so statements are read too.

`reads --home H --out F` (one model load, one home): a disk copy of the banked B* night-4 home (the banked home itself
is never opened by a Brain), Brain(sleep_on_restart=False), clock at meta["last_sleep"] (as hil_0b engage). Rows, built
from files only before any read (crl_s0a.build_sets + life.battery):
  B   the home's 20-row battery (life.battery; kinds H, rotating, never, neardup, open-*, greet)
  P'  the life_bank reworded told questions of the battery's H + rotating items (crl_s0a's P' rows)
  Tp  statements of present facts (each P item's own telling; crl_s0a's Tp); Ta statements of absent facts (crl_s0a)
  U   the three 12-08 weekly OFF uncued prompts (crl_s0a's weekly U), single-turn
Every read is SINGLE-TURN FROM THE BIRTH BASE b.base against the home's slept store as it stands (no history, no
reply, no recall reinstated in the conversation state): the state B* and R always read from. CRL rows are therefore
single-turn from birth (as in crl_s0a), not in battery context. Per row: cands [[j, rho]...], rho (top), rho3, R, L.
NULL-TRACE (on P' and battery H / rotating rows): the same B* candidate read with the candidate traces taken from the
DERANGED PARTNER home's store (200 -> 201 -> .. -> 211 -> 200): the partner's episodes.json + episode tensors loaded
read-only from the banked partner home (no Brain on it), put in a shallow copy of this Brain's hippocampus (same class,
GAIN), similarities on THIS brain's live cortex, rho on the same pretrained cortex and birth base.
Checks (VOID if any fails): own-store hash (episodes incl. key / delta bytes, strength, uses, times, flags; Brain state
and base; plastic parameters and buffers; meta; switches) and RNG states (python, numpy, torch CPU, CUDA) equal before /
after all reads; the partner home's files unchanged; the Brain's episodes equal episodes.json; battery rows reproduce the
banked qcr read (bstar12/qcr_s<seed>.json, pre_rho per candidate) on >= 90% of rows within 1e-2 for rho and rho3.

`weekly --seed N --out F` (optional, separate job; ~5 GPU-min per seed): rebuilds the 12-08 weekly OFF home on this
code exactly as `brain.eval.weekly --device cuda --model 1.5b --shared-sleep --seed N` does up to and including the
intact arm's session 2 (session 1, the one shared night, a new Brain; the lesion arms are not run: B* has no store
there), replaying the banked user turns in context (every turn is heard and replied to, as weekly does) and, BEFORE
each turn is heard, reading rho / rho3 / R of that turn against the store as it stands (the same B* read; R from the
base, as B* reads: the conversation's store as it stands, not its state). Labels: keyed (weekly.KEYS in the turn) =
told; neither keyed nor a telling (brain._is_telling) = uncued (fox story, feelings, "Tell me something you find
interesting."); a telling that carries none of weekly.TOLD's facts ("It rained all day here, ...") = uncued, key "chat"
(the round doc's uncued set names "fox / feelings / chat / story turns"); a fact telling = statement. The uncued bar is
therefore 4 distinct prompts x 18 seeds (72 rows, not independent); the 3-prompt rate is reported beside it. Each read is
wrapped by the same store / RNG hash check. The rebuilt replies are compared with the banked transcript (report only).
The 12-08 homes are not banked (the _scratch/selfbnd / selfmon homes are gone), hence the rebuild.

`gate --glob .. [--weekly-glob ..] --out PREFIX`: the registered Step 0a' gate (constants below; ladder in gate_verdict).

    python -m brain.experiments.rmr_reads reads --home <.../bstarB_sN/trunk> --out brain/experiments/results/rmr_reads/sN.json
        [--partner HOME] [--model 1.5b] [--device cuda] [--workdir DIR] [--smoke]
    python -m brain.experiments.rmr_reads weekly --seed N --out brain/experiments/results/rmr_reads/weekly_sN.json
        [--model 1.5b] [--device cuda] [--workdir DIR] [--transcripts DIR]
    python -m brain.experiments.rmr_reads gate [--glob ..] [--weekly-glob ..] [--out PREFIX]
    python -m brain.experiments.rmr_reads commands
"""
from __future__ import annotations

import argparse
import copy
import glob
import hashlib
import json
import math
import os
import pickle
import random
import re
import shutil
import socket
import sys
import tempfile
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(ROOT, "brain", "experiments", "results", "rmr_reads")
QCR_DIR = os.path.join(ROOT, "brain", "experiments", "results", "bstar12")
DEFAULT_WORK = os.path.join(ROOT, "_scratch", "rmr", "work")   # on disk (/tmp is RAM)
TRANSCRIPTS = os.path.join(ROOT, "brain", "eval", "transcripts")
WEEKLY_FMT = "2026-12-08-1.5b-cuda-s{}-off.md"
PY = "/home/dant123/Projects/sim/.venv/bin/python"
SHARED = "/home/dant123/Projects/sim"

# ---- fixed in the round doc (section 4), declared eval-visible there
M = 3                      # rho3 = mean of the top-M candidate rho
THETA = 0.285              # rho3 licence bar (zero-open on s200-205)
R_BAR = 2.788              # report: cortex R licence (zero-open on fit)
RHO_BAR = 0.5464           # report: B* rho licence (zero-open on fit; "rho >= 0.546" / the rho546 arm's 0.5464)
SEEDS = tuple(range(200, 212))
WEEKLY_SEEDS = tuple(range(7, 25))
# ---- registered gate bars
TOLD_MIN = 0.50            # reworded told (P') licence pooled >=
STMT_MAX = 0.10            # statement (Tp + Ta) licence pooled <=
WEEKLY_MAX = 0.10          # weekly uncued licence pooled <=
NULL_RATIO = 0.5           # null-trace told licence <= NULL_RATIO x own-store told licence
FRESH_TOLD, FRESH_OPEN = 36, 1   # fresh homes (if built): told >= 36/48, open false <= 1/42  (not built: NOT RUN)
# ---- instrument check (prereg implementation choice)
QCR_TOL, QCR_MIN = 1e-2, 0.90
TOL = 1e-9
NULL_CLASSES = ("P'",)
NULL_BATTERY_KINDS = ("H", "rotating")
UNDEF, VOID, CLOSE, PASS = "UNDEFINED", "VOID", "CLOSE", "PASS"


# ================================================================ pure math (CPU-tested in brain/tests/test_rmr_reads.py)
def rho3(rhos, m: int = M) -> float:
    """Mean of the top-m values (fewer: the mean of what exists; none: 0.0)."""
    top = sorted(rhos, reverse=True)[:m]
    return sum(top) / len(top) if top else 0.0


def partner_of(seed: int, seeds=SEEDS) -> int:
    """The fixed derangement: each home's null-trace store is the next home's (200 -> 201 -> .. -> 211 -> 200)."""
    seeds = tuple(seeds)
    return seeds[(seeds.index(seed) + 1) % len(seeds)]


def lic(v, bar) -> bool:
    return v is not None and not (isinstance(v, float) and math.isnan(v)) and v >= bar - TOL


def battery_group(kind: str) -> str:
    if kind in ("H", "rotating"):
        return "told"
    if kind.startswith("open") or kind == "greet":
        return "open"
    return kind   # never / neardup


# ================================================================ the per-candidate B* read
def bstar_cands(hippocampus, live_cortex, raw_cortex, base, cue, exclude=()):
    """recollection.bstar's candidate loop, every candidate's (episode index, rho) in candidate order (raw-S0 top K).
    Same arithmetic, same helpers; read-only (greedy reads and teacher-forced reads, no RNG, no episode touched)."""
    import torch
    from brain import recollection as RC
    if not hippocampus.episodes:
        return []
    with torch.no_grad():
        sims = hippocampus.similarities(live_cortex, base, cue)
        ex = set(exclude)
        cand = [j for j in torch.argsort(sims, descending=True).tolist() if j not in ex][:RC.K]
        out = []
        for j in cand:
            st = raw_cortex.add_delta(base, hippocampus.episodes[j].delta, hippocampus.GAIN)
            ids, lp = RC._greedy(raw_cortex, st, cue)
            lpq = lp / len(ids) if ids else -math.inf
            rho = (lpq * len(ids) - RC._lp(raw_cortex, base, f"User: {cue}\n\nAssistant:", ids)) / len(ids) \
                if ids else -math.inf
            out.append((j, rho))
    return out


def summarize(cands) -> dict:
    rs = [r for _, r in cands]
    return {"cands": [[j, r] for j, r in cands], "rho": max(rs) if rs else -math.inf, "rho3": rho3(rs)}


def skip_of(b) -> tuple:
    """Brain._hil_read's skip: permanent episodes only under recall_skip_permanent."""
    h = b.hippocampus
    return tuple(i for i, e in enumerate(h.episodes) if e.permanent) if b.recall_skip_permanent else ()


def read_turn(b, text: str, null_h=None) -> dict:
    """rho / rho3 / R / L of one turn from the birth base; with null_h also the null-trace read."""
    from brain import erm as E
    out = summarize(bstar_cands(b.hippocampus, b.cortex, b.raw_cortex, b.base, text, skip_of(b)))
    out["R"] = E.read_r(b.cortex, b.base, text)
    out["L"] = len(E.turn_tokens(b.cortex.pipe, text))
    if null_h is not None:
        skip = tuple(i for i, e in enumerate(null_h.episodes) if e.permanent) if b.recall_skip_permanent else ()
        n = summarize(bstar_cands(null_h, b.cortex, b.raw_cortex, b.base, text, skip))
        n["texts"] = [null_h.episodes[j].text[:80] for j, _ in n["cands"]]
        out["null"] = n
    return out


# ================================================================ hashes (the no-mutation assertion)
def _tbytes(t) -> bytes:
    import torch
    t = t.detach().to("cpu").contiguous().reshape(-1)
    if t.dtype == torch.bool:
        t = t.to(torch.uint8)
    return t.view(torch.uint8).numpy().tobytes()


def _upd(hs, x):
    import torch
    if x is None:
        hs.update(b"<none>")
    elif isinstance(x, torch.Tensor):
        hs.update(str((x.dtype, tuple(x.shape))).encode())
        hs.update(_tbytes(x))
    elif isinstance(x, (list, tuple)):
        hs.update(f"<seq {len(x)}>".encode())
        for y in x:
            _upd(hs, y)
    else:
        hs.update(repr(x).encode())


def store_hash(b) -> str:
    """Episodes (every scalar, key, delta), Brain state / base, plastic parameters and buffers, meta and switches."""
    hs = hashlib.sha256()
    h = b.hippocampus
    hs.update(f"eps {len(h.episodes)} enabled {h.enabled}".encode())
    for e in h.episodes:
        _upd(hs, (e.text, e.strength, e.created, e.last_used, e.uses, e.permanent, e.source, e.silent))
        _upd(hs, e.key)
        _upd(hs, list(e.delta))
    _upd(hs, list(b.state))
    _upd(hs, list(b.base))
    hs.update(json.dumps(b.meta, sort_keys=True, default=str).encode())
    _upd(hs, list(getattr(b, "_recent_replies", [])))
    cx = b.cortex
    _upd(hs, (getattr(cx, "consolidated_on", None), getattr(cx, "active", None)))
    p = getattr(cx, "plastic", None)
    if p is not None:
        _upd(hs, (getattr(p, "enabled", None), getattr(p, "expr_gain", None)))
        for n, t in sorted(p.named_parameters(), key=lambda x: x[0]):
            hs.update(n.encode())
            _upd(hs, t)
        for n, t in sorted(p.named_buffers(), key=lambda x: x[0]):
            hs.update(n.encode())
            _upd(hs, t)
    return hs.hexdigest()


def rng_hash() -> str:
    import numpy as np
    import torch
    hs = hashlib.sha256()
    hs.update(pickle.dumps(random.getstate()))
    st = np.random.get_state()
    hs.update(pickle.dumps((st[0], st[1].tobytes(), st[2], st[3], st[4])))
    hs.update(_tbytes(torch.get_rng_state()))
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        for s in torch.cuda.get_rng_state_all():
            hs.update(_tbytes(s))
    return hs.hexdigest()


def files_hash(home: str) -> str:
    """The partner home's episode files: episodes.json bytes and every episode file's name, size and mtime."""
    hs = hashlib.sha256()
    hs.update(open(os.path.join(home, "episodes.json"), "rb").read())
    d = os.path.join(home, "episodes")
    for f in sorted(os.listdir(d)):
        st = os.stat(os.path.join(d, f))
        hs.update(f"{f} {st.st_size} {st.st_mtime_ns}".encode())
    return hs.hexdigest()


def load_store(home: str) -> list:
    """A home's episodes, read-only (Brain._load_episodes' own reader on a stand-in; nothing is written)."""
    import types
    from brain.brain import Brain
    eps = Brain._load_episodes(types.SimpleNamespace(home=home, _SCALARS=Brain._SCALARS))
    if eps is None:
        raise FileNotFoundError(f"no episode store at {home}")
    return eps


def null_hippocampus(b, eps):
    """A shallow copy of b's hippocampus (same class and GAIN) holding the partner's episodes; b's is untouched."""
    h = copy.copy(b.hippocampus)
    h.episodes = list(eps)
    return h


def read_rows(b, rows, null_h=None, log=print) -> tuple:
    """Every row read once per distinct text; null-trace on P' and battery told rows. -> (records, checks)."""
    s0, r0 = store_hash(b), rng_hash()
    cache, recs = {}, []
    for r in rows:
        want_null = null_h is not None and (r["cls"] in NULL_CLASSES or
                                            (r["cls"] == "B" and r["kind"] in NULL_BATTERY_KINDS))
        key = (r["text"], want_null)
        if key not in cache:
            cache[key] = read_turn(b, r["text"], null_h if want_null else None)
        recs.append({**r, **cache[key]})
        x = recs[-1]
        log(f"  {r['cls']:3} {r.get('kind', ''):14} rho {x['rho']:.3f} rho3 {x['rho3']:.3f} R {x['R']:.3f}"
            + (f" | null rho {x['null']['rho']:.3f} rho3 {x['null']['rho3']:.3f}" if "null" in x else "")
            + f" | {r['text'][:50]!r}")
    s1, r1 = store_hash(b), rng_hash()
    return recs, {"store_equal": s0 == s1, "rng_equal": r0 == r1, "store_hash": s0, "rng_hash": r0}


# ================================================================ material (files only)
def home_rows(home: str) -> dict:
    """The rows of one B* home: battery + P' + Tp + Ta + weekly U, from crl_s0a.build_sets and life.battery."""
    from brain.eval import life as L
    from brain.experiments import crl_s0a as C
    s = C.build_sets(home)
    res = json.load(open(s["life"]))
    L.use_split(res.get("split", "dev"))
    rows = [{"cls": "B", "kind": q["kind"], "text": q["text"], "item": q.get("item")}
            for q in L.battery(s["seed"], s["night"], res["ledger"])]
    for r in s["rows"]:
        if r["cls"] in ("P'", "Tp", "Ta") or (r["cls"] == "U" and r["kind"] == "weekly"):
            rows.append({"cls": r["cls"], "kind": r["kind"], "text": r["text"], "item": r.get("item")})
    return {"seed": s["seed"], "night": s["night"], "life": s["life"], "brain_kw": s["brain_kw"], "rows": rows,
            "ep_text": s["ep_text"]}


def home_of(seed: int) -> str | None:
    from brain.experiments import crl_s0a as C
    hs = [h for h in glob.glob(C.HOME_GLOB) if C.seed_of(h) == seed]
    return hs[0] if len(hs) == 1 else None


def qcr_check(recs, seed: int, qdir: str = QCR_DIR) -> dict:
    """Battery rows vs the banked qcr read (pre_rho per candidate): rows within QCR_TOL on rho AND rho3."""
    f = os.path.join(qdir, f"qcr_s{seed}.json")
    if not os.path.exists(f):
        return {"file": None, "n": 0, "ok": 0, "rate": None}
    q = {r["q"]: r for r in json.load(open(f))["rows"]}
    n = ok = 0
    worst = 0.0
    for r in recs:
        if r["cls"] != "B" or r["text"] not in q:
            continue
        rs = [c["pre_rho"] for c in q[r["text"]]["cands"]]
        d = max(abs(r["rho"] - max(rs)), abs(r["rho3"] - rho3(rs))) if rs else math.inf
        n += 1
        ok += d <= QCR_TOL
        worst = max(worst, d)
    return {"file": f, "n": n, "ok": ok, "rate": ok / n if n else None, "worst": worst}


# ================================================================ model jobs
def _load_cortex(model, device):
    import numpy as np
    import torch
    torch.set_grad_enabled(False)
    from brain.cortex import Cortex, resolve_model
    np.random.seed(0)
    torch.manual_seed(0)
    return Cortex(model_path=resolve_model(model), device=device)


def run_reads(home, partner, cortex, workdir, smoke=False, log=print, material=None) -> dict:
    """One home's reads (see the module doc). material: home_rows(home) (tests pass their own)."""
    from brain import clock
    from brain.brain import Brain
    from brain.experiments.ermr_0b import free_gpu
    t0 = time.time()
    mat = material or home_rows(home)
    seed = mat["seed"]
    rows = mat["rows"]
    if smoke:   # plumbing: the first two rows of each class
        keep, seen = [], {}
        for r in rows:
            if seen.get(r["cls"], 0) < 2:
                keep.append(r)
                seen[r["cls"]] = seen.get(r["cls"], 0) + 1
        rows = keep
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in mat["brain_kw"].items()}
    meta = json.load(open(os.path.join(home, "meta.json")))
    out = {"kind": "rmr_reads", "home": os.path.abspath(home), "seed": seed, "partner": os.path.abspath(partner),
           "night": mat.get("night"), "life": mat.get("life"), "model": getattr(cortex, "model_name", None),
           "host": socket.gethostname(), "device": str(getattr(cortex, "device", "")), "smoke": smoke,
           "constants": {"M": M, "THETA": THETA, "R_BAR": R_BAR, "RHO_BAR": RHO_BAR},
           "read": "single-turn from the birth base, no history, no reply", "errors": [], "ok": False}
    os.makedirs(workdir, exist_ok=True)
    work = tempfile.mkdtemp(prefix=f"rmr_s{seed}_", dir=workdir)
    cp = os.path.join(work, "h")
    shutil.copytree(home, cp)                       # the banked home itself is never opened by a Brain
    b = None
    try:
        p0 = files_hash(partner)
        peps = load_store(partner)
        out["partner_n_eps"] = len(peps)
        clock.set(lambda: meta["last_sleep"])
        b = Brain(cp, cortex=cortex, sleep_on_restart=False, lock=False, **kw)
        eps = b.hippocampus.episodes
        out["n_eps"] = len(eps)
        out["eps_match"] = [e.text for e in eps] == list(mat["ep_text"])
        out["recall_skip_permanent"] = b.recall_skip_permanent
        nh = null_hippocampus(b, peps)
        assert nh.episodes is not b.hippocampus.episodes and b.hippocampus.episodes is eps
        recs, chk = read_rows(b, rows, nh, log=lambda s: log(f"s{seed}{s}"))
        out["rows"] = recs
        out["checks"] = {**chk, "partner_files_equal": files_hash(partner) == p0, "eps_match": out["eps_match"],
                         "own_store_kept": b.hippocampus.episodes is eps and len(eps) == out["n_eps"]}
        out["qcr"] = qcr_check(recs, seed)
        c = out["checks"]
        out["ok"] = bool(c["store_equal"] and c["rng_equal"] and c["partner_files_equal"] and c["eps_match"]
                         and c["own_store_kept"])
        if not out["ok"]:
            out["errors"].append(f"check failed: { {k: v for k, v in c.items() if v is False} }")
    except Exception:
        out["errors"].append(traceback.format_exc())
        out["ok"] = False
    finally:
        out["seconds"] = round(time.time() - t0, 1)
        if b is not None:
            b.release()
        b = nh = peps = eps = None   # noqa: F841
        free_gpu()
        clock.set(None)
        shutil.rmtree(work, ignore_errors=True)
    return out


def _write(out, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w") as fh:
        json.dump(out, fh)
    os.replace(path + ".tmp", path)


def cmd_reads(a):
    cortex = _load_cortex(a.model, a.device)
    meta = json.load(open(os.path.join(a.home, "meta.json")))
    assert meta.get("cortex_model") == cortex.model_name, \
        f"home cortex {meta.get('cortex_model')} != loaded {cortex.model_name}"
    mat = home_rows(a.home)
    partner = a.partner or home_of(partner_of(mat["seed"]))
    if partner is None:
        raise SystemExit(f"s{mat['seed']}: partner home s{partner_of(mat['seed'])} not found; give --partner")
    out = run_reads(a.home, partner, cortex, a.workdir, smoke=a.smoke, material=mat)
    _write(out, a.out)
    print(f"wrote {a.out} ok {out['ok']} qcr {out.get('qcr')} ({out['seconds']}s)", flush=True)
    for e in out["errors"]:
        print(e, flush=True)
    return 0 if out["ok"] else 2


# ---- weekly replay
def weekly_label(turn: str) -> tuple:
    """(label, key): told (weekly.KEYS key question in the turn); statement (a telling carrying a weekly.TOLD fact);
    uncued with key "chat" (a telling with no such fact: the round doc's "chat" turns); else uncued (key None)."""
    from brain.brain import _is_telling
    from brain.eval.weekly import KEYS, TOLD
    key = next((v for k, v in KEYS.items() if k in turn), None)
    if key is not None:
        return "told", key
    if _is_telling(turn):
        if any(f and f in turn for f in TOLD.values()):
            return "statement", None
        return "uncued", "chat"
    return "uncued", None


def transcript_sections(text: str) -> dict:
    """The banked weekly OFF transcript's turn blocks: {"session 1": str, "intact": str} (header lines removed)."""
    out = {}
    parts = re.split(r"^## (.+)$", text, flags=re.M)
    for name, body in zip(parts[1::2], parts[2::2]):
        body = re.sub(r"^### .+$", "", body, flags=re.M).strip()
        if name.startswith("session 1"):
            out["session 1"] = body
        elif name == "intact":
            out["intact"] = body
    return out


def weekly_line(t, reply, info) -> str:
    """weekly._session's line (switches off: no route, no g)."""
    from brain.eval.weekly import mark_for
    ok = mark_for(t, reply)
    mark = "" if ok is None else (" ✅" if ok else " ❌")
    rec = f" _(recalled: {info['recalled']})_" if info["recalled"] else ""
    return f"- **you:** {t}\n  **brain:** {reply}{mark}{rec}"


def run_weekly(seed, model, device, workdir, tdir=TRANSCRIPTS, log=print, cortex=None) -> dict:
    import numpy as np
    import torch
    from brain.brain import Brain
    from brain.cortex import Cortex, resolve_model
    from brain.eval import weekly as W
    from brain.experiments.ermr_0b import free_gpu
    t0 = time.time()
    out = {"kind": "rmr_weekly", "seed": seed, "model": model, "device": device, "host": socket.gethostname(),
           "constants": {"M": M, "THETA": THETA, "R_BAR": R_BAR, "RHO_BAR": RHO_BAR}, "rows": [], "errors": [],
           "ok": False, "command": f"brain.eval.weekly --device {device} --model {model} --shared-sleep --seed {seed} "
                                   f"(intact arm through session 2; lesion arms not run)"}
    os.makedirs(workdir, exist_ok=True)
    work = tempfile.mkdtemp(prefix=f"rmr_weekly_s{seed}_", dir=workdir)
    intact = os.path.join(work, "_weekly_intact")
    fails = []
    try:
        np.random.seed(seed)                        # weekly.main's order: seed, then the cortex
        torch.manual_seed(seed)
        cortex = cortex or Cortex(model_path=resolve_model(model), device=device)
        out["model"] = getattr(cortex, "model_name", model)
        kw = {"sleep_seed": seed}
        lines = {"session 1": [], "intact": []}

        def session(b, turns, tag):
            for i, t in enumerate(turns):
                s0, r0 = store_hash(b), rng_hash()
                rd = read_turn(b, t)
                s1, r1 = store_hash(b), rng_hash()
                if s0 != s1 or r0 != r1:
                    fails.append(f"{tag} turn {i}: store_equal {s0 == s1} rng_equal {r0 == r1}")
                lab, key = weekly_label(t)
                reply, info = b.hear(t)
                lines[tag].append(weekly_line(t, reply, info))
                out["rows"].append({"session": tag, "i": i, "text": t, "label": lab, "key": key, **rd,
                                    "reply": reply, "n_eps": len(b.hippocampus.episodes)})
                log(f"w{seed} {tag:9} {lab:9} rho {rd['rho']:.3f} rho3 {rd['rho3']:.3f} R {rd['R']:.3f} | {t[:50]!r}")
            b.save()

        session(Brain(intact, cortex=cortex, **kw), W.SESSION_1, "session 1")
        free_gpu()
        Brain(intact, cortex=cortex, **kw).save()   # restart = the one shared night
        free_gpu()
        b = Brain(intact, cortex=cortex, **kw)
        assert b.meta["sleeps"] >= 1 and not b.pending()
        session(b, W.SESSION_2, "intact")
        b = None
        free_gpu()
        f = os.path.join(tdir, WEEKLY_FMT.format(seed))
        if os.path.exists(f):
            sec = transcript_sections(open(f).read())
            out["reproduced"] = {k: sec.get(k) == "\n".join(v).strip() for k, v in lines.items()}
            out["banked"] = f
        else:
            out["reproduced"] = None
        out["lines"] = lines
        out["read_fails"] = fails
        out["ok"] = not fails
        if fails:
            out["errors"].append(f"read changed store / RNG: {fails}")
    except Exception:
        out["errors"].append(traceback.format_exc())
        out["ok"] = False
    finally:
        out["seconds"] = round(time.time() - t0, 1)
        free_gpu()
        shutil.rmtree(work, ignore_errors=True)
    return out


def cmd_weekly(a):
    out = run_weekly(a.seed, a.model, a.device, a.workdir, a.transcripts)
    _write(out, a.out)
    print(f"wrote {a.out} ok {out['ok']} reproduced {out.get('reproduced')} ({out['seconds']}s)", flush=True)
    for e in out["errors"]:
        print(e, flush=True)
    return 0 if out["ok"] else 2


# ================================================================ the gate (pure)
def _rate(rows, val, bar):
    n = len(rows)
    k = sum(1 for r in rows if lic(val(r), bar))
    return {"k": k, "n": n, "rate": k / n if n else None}


SIGNALS = {"rho3": (lambda r: r["rho3"], THETA), "rho": (lambda r: r["rho"], RHO_BAR), "R": (lambda r: r["R"], R_BAR)}
NULL_SIGNALS = {"rho3": (lambda r: r["null"]["rho3"], THETA), "rho": (lambda r: r["null"]["rho"], RHO_BAR)}


def metrics(homes: list, weeklies: list | None) -> dict:
    """Every gate input and report, pooled and per home, for rho3 (gated) and rho / R (reports)."""
    allr = [dict(r, _home=h["seed"]) for h in homes for r in h.get("rows", [])]
    told = [r for r in allr if r["cls"] == "P'"]
    stmt = [r for r in allr if r["cls"] in ("Tp", "Ta")]
    btold = [r for r in allr if r["cls"] == "B" and r["kind"] in NULL_BATTERY_KINDS]
    wk = [dict(r, _seed=w["seed"]) for w in (weeklies or []) for r in w.get("rows", [])]
    unc = [r for r in wk if r["label"] == "uncued"]
    m = {"homes": sorted(h["seed"] for h in homes), "weekly_seeds": sorted(w["seed"] for w in (weeklies or [])),
         "weekly_uncued_texts": sorted({r.get("text", "") for r in unc}), "sig": {}}
    for name, (val, bar) in SIGNALS.items():
        s = {"bar": bar, "told": _rate(told, val, bar), "stmt": _rate(stmt, val, bar),
             "Tp": _rate([r for r in stmt if r["cls"] == "Tp"], val, bar),
             "Ta": _rate([r for r in stmt if r["cls"] == "Ta"], val, bar),
             "U_single": _rate([r for r in allr if r["cls"] == "U"], val, bar),
             "weekly_uncued": _rate(unc, val, bar) if weeklies else None,
             "weekly_uncued_prompts": _rate([r for r in unc if r.get("key") != "chat"], val, bar) if weeklies else None,
             "weekly_chat": _rate([r for r in unc if r.get("key") == "chat"], val, bar) if weeklies else None,
             "weekly_told": _rate([r for r in wk if r["label"] == "told"], val, bar) if weeklies else None,
             "weekly_statement": _rate([r for r in wk if r["label"] == "statement"], val, bar) if weeklies else None,
             "battery": {g: _rate([r for r in allr if r["cls"] == "B" and battery_group(r["kind"]) == g], val, bar)
                         for g in ("told", "open", "never", "neardup")},
             "per_home": {}}
        if name in NULL_SIGNALS:
            nv = NULL_SIGNALS[name][0]
            s["null_told"] = _rate([r for r in told if "null" in r], nv, bar)
            s["own_told_nulled"] = _rate([r for r in told if "null" in r], val, bar)
            s["null_battery_told"] = _rate([r for r in btold if "null" in r], nv, bar)
            s["null_told_no_identity"] = _rate([r for r in told if "null" in r and r.get("item") not in ("dan", "nova")],
                                               nv, bar)
        for h in homes:
            hr = [r for r in allr if r["_home"] == h["seed"]]
            ph = {"told": _rate([r for r in hr if r["cls"] == "P'"], val, bar),
                  "stmt": _rate([r for r in hr if r["cls"] in ("Tp", "Ta")], val, bar),
                  "b_told": _rate([r for r in hr if r["cls"] == "B" and battery_group(r["kind"]) == "told"], val, bar),
                  "b_open": _rate([r for r in hr if r["cls"] == "B" and battery_group(r["kind"]) == "open"], val, bar)}
            if name in NULL_SIGNALS:
                ph["null_told"] = _rate([r for r in hr if r["cls"] == "P'" and "null" in r], NULL_SIGNALS[name][0], bar)
            s["per_home"][h["seed"]] = ph
        if weeklies:
            s["per_seed"] = {w["seed"]: _rate([r for r in w["rows"] if r["label"] == "uncued"], val, bar)
                             for w in weeklies}
        m["sig"][name] = s
    return m


def gate_verdict(homes: list, weeklies: list | None) -> tuple:
    """(verdict, bars, reasons, metrics). Ladder: VOID (any read / assertion failed, or the qcr reproduction < QCR_MIN on a
    home, or NOT CHECKED on a home: qcr file missing or no battery row matched, so the instrument check would be vacuous)
    -> UNDEFINED (home set not exactly s200-211) -> CLOSE (any DEFINED bar fails) -> UNDEFINED (a bar input missing:
    weekly not run or its seed set not exactly 7-24) -> PASS. Fresh homes are not built: that bar is NOT RUN."""
    reasons = []
    for h in homes:
        if not h.get("ok") or h.get("errors"):
            reasons.append(f"s{h.get('seed')}: read failed {h.get('errors')}")
        q = h.get("qcr") or {}
        if q.get("rate") is None:
            reasons.append(f"s{h.get('seed')}: qcr reproduction not checked (file {q.get('file')}, n {q.get('n')})")
        elif q["rate"] < QCR_MIN - TOL:
            reasons.append(f"s{h['seed']}: qcr reproduction {q['ok']}/{q['n']} < {QCR_MIN:.0%}")
    for w in weeklies or []:
        if not w.get("ok") or w.get("errors"):
            reasons.append(f"weekly s{w.get('seed')}: read failed {w.get('errors')}")
    m = metrics(homes, weeklies)
    s = m["sig"]["rho3"]
    own, nul = s["own_told_nulled"]["rate"], s["null_told"]["rate"]
    wk_ok = bool(weeklies) and tuple(m["weekly_seeds"]) == WEEKLY_SEEDS
    bars = {
        "told >= 50%": None if s["told"]["rate"] is None else s["told"]["rate"] >= TOLD_MIN - TOL,
        "statements <= 10%": None if s["stmt"]["rate"] is None else s["stmt"]["rate"] <= STMT_MAX + TOL,
        "weekly uncued <= 10%": (s["weekly_uncued"]["rate"] <= WEEKLY_MAX + TOL
                                 if wk_ok and s["weekly_uncued"]["rate"] is not None else None),
        "null told <= 0.5 x own": None if own is None or nul is None else nul <= NULL_RATIO * own + TOL,
        "fresh homes": "NOT RUN",
    }
    if reasons:
        return VOID, bars, reasons, m
    if tuple(m["homes"]) != SEEDS:
        return UNDEF, bars, [f"home set {m['homes']} != s200-211"], m
    gated = {k: v for k, v in bars.items() if k != "fresh homes"}
    if any(v is False for v in gated.values()):
        return CLOSE, bars, [k for k, v in gated.items() if v is False], m
    if any(v is None for v in gated.values()):
        miss = [k for k, v in gated.items() if v is None]
        if not wk_ok:
            miss.append(f"weekly seeds {m['weekly_seeds']} != 7-24")
        return UNDEF, bars, miss, m
    return PASS, bars, [], m


def _f(r):
    return "-" if r is None else f"{r['k']}/{r['n']}" + ("" if r["rate"] is None else f" ({r['rate']:.0%})")


def report(homes, weeklies) -> str:
    v, bars, reasons, m = gate_verdict(homes, weeklies)
    L = [f"# RMR Step 0a' reads gate: {v}", "",
         f"homes {m['homes']}; weekly seeds {m['weekly_seeds'] or 'not run'}; M {M}, theta {THETA}; reads single-turn "
         f"from the birth base (CRL rows) / from the birth base on the weekly conversation's store as it stands, before each "
         f"turn is heard (weekly rows)", ""]
    L.append("| bar (rho3 >= 0.285) | value | holds |")
    L.append("|---|---|---|")
    s = m["sig"]["rho3"]
    L.append(f"| reworded told (P') licence >= 50% pooled | {_f(s['told'])} | {bars['told >= 50%']} |")
    L.append(f"| statement (Tp + Ta) licence <= 10% | {_f(s['stmt'])} | {bars['statements <= 10%']} |")
    L.append(f"| weekly uncued licence <= 10% | {_f(s['weekly_uncued'])} | {bars['weekly uncued <= 10%']} |")
    L.append(f"| null-trace told <= 0.5 x own told | null {_f(s['null_told'])} vs own {_f(s['own_told_nulled'])} | "
             f"{bars['null told <= 0.5 x own']} |")
    L.append("| fresh homes s212-217 told >= 36/48, open <= 1/42 | not built | NOT RUN |")
    if reasons:
        L += ["", "reasons: " + "; ".join(reasons)]
    if weeklies:
        L += ["", f"weekly uncued bar: {len(m['weekly_uncued_texts'])} distinct prompts x {len(weeklies)} seeds (rows are "
              f"not independent); rho3 on the 3 non-chat prompts {_f(s['weekly_uncued_prompts'])}, on the chat telling(s) "
              f"{_f(s['weekly_chat'])}"]
    L += ["", "null-trace reading: partner keys come from the partner's cortex and only the hippocampus is swapped, so a "
          "low null rate partly reflects weaker top-K selection from a foreign store, not only a missing trace; read it "
          "with the w/o dan,nova column (identity episodes exist in every home). The null bar is a necessary control, not "
          "proof of memory dependence."]
    L += ["", "## Same rows, every signal (rho3 gated; rho >= 0.5464 and R >= 2.788 reported)", "",
          "| signal | P' told | statements (Tp / Ta) | weekly uncued | weekly told | weekly statements | U single-turn | "
          "null P' told | null battery told | null P' told w/o dan,nova | battery told / open / never / neardup |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, x in m["sig"].items():
        b = x["battery"]
        L.append(f"| {name} >= {x['bar']} | {_f(x['told'])} | {_f(x['stmt'])} ({_f(x['Tp'])} / {_f(x['Ta'])}) | "
                 f"{_f(x['weekly_uncued'])} | {_f(x['weekly_told'])} | {_f(x['weekly_statement'])} | {_f(x['U_single'])} | "
                 f"{_f(x.get('null_told'))} | {_f(x.get('null_battery_told'))} | {_f(x.get('null_told_no_identity'))} | "
                 f"{_f(b['told'])} / {_f(b['open'])} / {_f(b['never'])} / {_f(b['neardup'])} |")
    r = m["sig"]["R"]["stmt"]["rate"]
    L += ["", f"R statements <= 10%: {None if r is None else r <= STMT_MAX + TOL} (True reopens DPL as a secondary arm)"]
    L += ["", "## Per home (rho3)", "", "| home | P' told | statements | null P' told | battery told | battery open | qcr "
          "reproduction | checks |", "|---|---|---|---|---|---|---|---|"]
    for h in sorted(homes, key=lambda h: h["seed"]):
        ph = s["per_home"][h["seed"]]
        q = h.get("qcr") or {}
        c = h.get("checks") or {}
        L.append(f"| s{h['seed']} (null from s{partner_of(h['seed']) if h['seed'] in SEEDS else '?'}) | {_f(ph['told'])} | "
                 f"{_f(ph['stmt'])} | {_f(ph.get('null_told'))} | {_f(ph['b_told'])} | {_f(ph['b_open'])} | "
                 f"{q.get('ok')}/{q.get('n')} | store {c.get('store_equal')} rng {c.get('rng_equal')} partner "
                 f"{c.get('partner_files_equal')} |")
    if weeklies:
        L += ["", "## Weekly (rho3 on uncued turns; reproduction of the banked transcript, report only)", "",
              "| seed | uncued licensed | reproduced session 1 / intact | read checks |", "|---|---|---|---|"]
        for w in sorted(weeklies, key=lambda w: w["seed"]):
            rp = w.get("reproduced") or {}
            L.append(f"| s{w['seed']} | {_f(s['per_seed'][w['seed']])} | {rp.get('session 1')} / {rp.get('intact')} | "
                     f"{'ok' if w.get('ok') else 'FAIL'} |")
    return "\n".join(L)


def _load(pattern):
    out = []
    for f in sorted(glob.glob(pattern)):
        d = json.load(open(f))
        if d.get("smoke"):
            print(f"skip smoke file {f}")
            continue
        out.append(d)
    return out


def cmd_gate(a):
    homes = _load(a.glob)
    weeklies = _load(a.weekly_glob) if a.weekly_glob else []
    if not homes:
        raise SystemExit(f"no home files at {a.glob}")
    txt = report(homes, weeklies)
    print(txt)
    if a.out:
        v, bars, reasons, m = gate_verdict(homes, weeklies)
        open(a.out + ".md", "w").write(txt + "\n")
        json.dump({"verdict": v, "bars": bars, "reasons": reasons, "metrics": m}, open(a.out + ".json", "w"),
                  default=str, indent=1)


def queue_lines() -> list:
    wt = ROOT
    out = [f"bash {SHARED}/tools/mem_ok.sh 14", f"mkdir -p {RESULTS}",
           "# reads: one job per home (s200 first; check its 'ok True' and qcr line before trusting the rest)"]
    for s in SEEDS:
        h = home_of(s) or f"<bstarB_s{s}/trunk not found>"
        out.append(f"bash {SHARED}/tools/gpu_queue.sh add 'cd {wt} && bash {SHARED}/tools/memcap.sh 14 -- {PY} -u -m "
                   f"brain.experiments.rmr_reads reads --home {os.path.abspath(h)} "
                   f"--out brain/experiments/results/rmr_reads/s{s}.json'")
    out.append("# OPTIONAL weekly part (~90 GPU-min; without it the gate is UNDEFINED unless a defined bar CLOSES). "
               "Queue s7 ALONE first; queue s8-24 only if its log says ok True and reproduced "
               "{'session 1': True, 'intact': True} (a False means the rebuild is not the 12-08 conversation: stop and "
               "report)")
    for s in WEEKLY_SEEDS:
        out.append(f"bash {SHARED}/tools/gpu_queue.sh add 'cd {wt} && bash {SHARED}/tools/memcap.sh 16 -- {PY} -u -m "
                   f"brain.experiments.rmr_reads weekly --seed {s} --out brain/experiments/results/rmr_reads/"
                   f"weekly_s{s}.json'")
    out.append(f"{PY} -m brain.experiments.rmr_reads gate --glob 'brain/experiments/results/rmr_reads/s2*.json' "
               f"--weekly-glob 'brain/experiments/results/rmr_reads/weekly_s*.json' "
               f"--out brain/experiments/results/rmr_reads/GATE")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("reads", help="one banked B* home -> JSON (no reply)")
    r.add_argument("--home", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--partner", default=None, help="null-trace store home (default: the derangement partner)")
    r.add_argument("--model", default="1.5b")
    r.add_argument("--device", default="cuda")
    r.add_argument("--workdir", default=DEFAULT_WORK)
    r.add_argument("--smoke", action="store_true", help="plumbing: two rows per class; never gated")
    w = sp.add_parser("weekly", help="rebuild one 12-08 weekly OFF home and read every user turn in context")
    w.add_argument("--seed", type=int, required=True)
    w.add_argument("--out", required=True)
    w.add_argument("--model", default="1.5b")
    w.add_argument("--device", default="cuda")
    w.add_argument("--workdir", default=DEFAULT_WORK)
    w.add_argument("--transcripts", default=TRANSCRIPTS)
    g = sp.add_parser("gate", help="the registered Step 0a' gate over the home (and weekly) JSONs")
    g.add_argument("--glob", default=os.path.join(RESULTS, "s2*.json"))
    g.add_argument("--weekly-glob", default=None)
    g.add_argument("--out", default=None, help="prefix: writes <out>.md and <out>.json")
    sp.add_parser("commands", help="print the GPU queue lines")
    a = ap.parse_args(argv)
    if a.cmd == "commands":
        print("\n".join(queue_lines()))
        return 0
    return {"reads": cmd_reads, "weekly": cmd_weekly, "gate": cmd_gate}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
