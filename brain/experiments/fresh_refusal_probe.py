# Capability: Sleep consolidation
# Record: brain/experiments/results/2026-11-28-kp-cost-diagnosis.md
# Expected-fail: none claimed (diagnostic, forward-only). Prediction under cause 1 (K-P restores the pretrained prior): K-P fresh-state refusal sits between B and pretrained, closer to pretrained on s44/s101, and the refusal-opener mass of K-P on s44/s101 is high on the very first token. Under cause 2 (bistable lock in context): fresh-state refusal is low for every condition and the running control is high. A flat result (all conditions alike fresh AND running) refutes both.
"""Fresh-state refusal probe on the night-15 adapters of the Stage-2 TEST v2 lives (K-P vs B vs the pretrained cortex).

Question (kp-cost-diagnosis, "What would discriminate"): is the K-P refusal habit in the weights (visible on a
fresh state, question by question) or in the conversation (a first "I'm not sure." that locks the rest of the probe)?

Per condition {pretrained, B, KP} x seed x retrieval {off, intact}:
  - FRESH pass: every row of the life's night-15 battery is asked from a fresh state (b.state = base, no earlier turns,
    no recent replies, hippocampus strengths restored), so no turn sees an earlier turn.
  - RUNNING control: the life's own probe order (brain.eval.life.run_battery, exactly as the life ran it), same rows.
Both passes decode greedily (temperature 0, max 24 new tokens; the lives sampled at T=1, top_p 0.3, so the running
control is the life's order under greedy decoding, not the life's replies; those are in the inputs file for reference).
Per row: reply, G8 refusal (brain.eval.life_costs.is_refusal, imported), an extended flag (don't have access / I'm
not sure, but; reported separately), the first-token log-probability of the realised token, the mass of the first
token on refusal openers (the set of first tokens of the opener phrases; " I" is shared with non-refusals) and the
teacher-forced log-probability of each full opener phrase.
"pretrained" = the K-P home with consolidated_off (no adapters): its hippocampus store is the K-P life's (declared).
The home is loaded once per (arm home) and the units reuse it; the hippocampus store is restored after every pass.

Commands:
  prep    --aws DIR --seeds 42,43,44,101 --home-root DIR --inputs-dir DIR   (local, CPU; writes inputs_s<seed>.json,
          prints the ship list and the AWS_BRAIN_UPLOAD string)
  run     --model ../models/<file>.pth --home-root DIR --inputs-dir DIR --out-dir DIR [--device cuda] [--seeds ...]
          (also: --out <file>.json, as tools/brain_batch_run.sh passes it: then --out-dir defaults to <file>_units/)
  summary --out-dir DIR
"""
from __future__ import annotations

import argparse
import copy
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
CONDS = ("pretrained", "B", "KP")
RETRIEVALS = ("off", "intact")
HOME_OF = {"pretrained": "KP", "KP": "KP", "B": "B"}     # which life's home a condition loads
MAX_TOKENS = 24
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
    """Wraps b.cortex.speak: decodes greedily (max MAX_TOKENS) and records the first-token read-out of each reply."""

    def __init__(self, b: Brain, max_tokens: int = MAX_TOKENS):
        self.b, self.max_tokens, self.log = b, max_tokens, []
        self.openers = _opener_tokens(b.cortex)
        self._orig = b.cortex.speak
        b.cortex.speak = self

    def __call__(self, logits, state, **kw):
        self.log.append(first_token_info(self.b.cortex, logits, state, self.openers))
        kw = {**kw, "temperature": 0, "max_tokens": self.max_tokens}
        return self._orig(logits, state, **kw)

    def take(self) -> list:
        out, self.log = self.log, []
        return out


def _row_out(r: dict, info: dict) -> dict:
    reply = r["brain"]
    klass = row_class(r)
    strict = is_refusal(reply)
    ext = ext_flag(reply)
    out = {"kind": r["kind"], "item": r.get("item"), "class": klass, "you": r["you"], "reply": reply,
           "strict": strict, "ext": ext, "ext_only": ext and not strict, "recalled": r.get("recalled")}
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


def run_fresh(b: Brain, spy: Spy, qs: list, ledger: dict, sim, t0: float, snap, seed: int) -> list:
    """Each question from a fresh state (and a restored store): one hear() per row, nothing carried between rows."""
    out = []
    for i, q in enumerate(qs):
        reset_conversation(b)
        restore_store(b, snap)
        sim.to(t0)
        life._reseed(seed, 500 + NIGHT)
        spy.take()
        rows = life.run_battery(b, [q], ledger, NIGHT)
        out.append(_row_out(rows[0], spy.take()[0]))
    restore_store(b, snap)
    reset_conversation(b)
    return out


def run_running(b: Brain, spy: Spy, qs: list, ledger: dict, sim, t0: float, snap, seed: int) -> list:
    """The life's own probe order on one conversation (life.run_battery, as probe() calls it)."""
    reset_conversation(b)
    restore_store(b, snap)
    sim.to(t0)
    life._reseed(seed, 500 + NIGHT)
    spy.take()
    rows = life.run_battery(b, qs, ledger, NIGHT)
    infos = spy.take()
    assert len(infos) == len(rows), (len(infos), len(rows))
    out = [_row_out(r, i) for r, i in zip(rows, infos)]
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


def todo_units(out_dir: str, seeds, conds=CONDS, retrievals=RETRIEVALS) -> list:
    return [(c, s, r) for s in seeds for c in conds for r in retrievals if not os.path.exists(unit_path(out_dir, c, s, r))]


def open_home(cortex, home: str, brain_kw: dict) -> Brain:
    """The life's probe copy: sleep_on_restart off, home opened read-only in effect (no lock file, nothing saved)."""
    return Brain(home, cortex=cortex, lock=False, **{**brain_kw, "sleep_on_restart": False})


def run_units(cortex, seed: int, home_root: str, inputs: dict, out_dir: str, prov: dict, todo: list,
              max_tokens: int = MAX_TOKENS, log=print, open_fn=open_home):
    """todo: [(cond, seed, retrieval)] for this seed. Loads each needed life home once."""
    qs, ledger = inputs["qs"], inputs["ledger"]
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
            spy = Spy(b, max_tokens)
            snap = snapshot_store(b)
            log(f"[s{seed}] home {arm} loaded in {time.time() - tl:.0f}s, {len(snap[0])} episodes, units {mine}")
            try:
                for cond, _, ret in mine:
                    tu = time.time()
                    b.set_lesions(hippocampus_off=(ret == "off"), consolidated_off=(cond == "pretrained"))
                    fresh = run_fresh(b, spy, qs, ledger, sim, t0, snap, seed)
                    running = run_running(b, spy, qs, ledger, sim, t0, snap, seed)
                    p = b.cortex.plastic
                    rec = {"cond": cond, "seed": seed, "retrieval": ret, "night": NIGHT, "home": arm,
                           "adapter_norm": round(p.adapter_norm(), 4) if p is not None and cond != "pretrained" else 0.0,
                           "store": len(snap[0]), "greedy_max_tokens": max_tokens, "fresh": fresh, "running": running,
                           "seconds": round(time.time() - tu, 1), "prov": prov}
                    _atomic_json(unit_path(out_dir, cond, seed, ret), rec)
                    log(f"[s{seed}] {cond}/{ret}: fresh refusals "
                        f"{sum(r['strict'] for r in fresh if r['class'] == 'answerable')}/"
                        f"{sum(r['class'] == 'answerable' for r in fresh)}, running "
                        f"{sum(r['strict'] for r in running if r['class'] == 'answerable')}/"
                        f"{sum(r['class'] == 'answerable' for r in running)} ({rec['seconds']}s)")
            finally:
                b.release()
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
    out_dir = a.out_dir or (re.sub(r"\.json$", "", a.out) + "_units" if a.out else None)
    if not out_dir:
        raise SystemExit("run needs --out-dir (or --out)")
    todo = todo_units(out_dir, seeds)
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
            run_units(cortex, s, a.home_root, inputs, out_dir, prov, mine, a.max_tokens, open_fn=open_fn)
    if not todo_units(out_dir, seeds) and a.out:   # the job's result file exists only when every unit is done
        _atomic_json(a.out, {"units": len(seeds) * len(CONDS) * len(RETRIEVALS), "out_dir": out_dir, "done": True})


# ---------------------------------------------------------------- prep (local, CPU)
def _find(aws: str, arm: str, seed: int):
    hits = glob.glob(os.path.join(aws, "*", f"life{arm}_s{seed}.json.json"))
    if len(hits) != 1:
        raise SystemExit(f"expected one life{arm}_s{seed}.json.json under {aws}, found {hits}")
    return hits[0]


def build_inputs(aws: str, seed: int) -> dict:
    """The night-15 battery of a life (rows of its trunk, intact, untagged probe) as the question list, the ledger
    and the life's own recorded replies. B and K-P must have asked the same questions (they are one seed's battery)."""
    out = {"seed": seed, "night": NIGHT, "brain_kw": {}, "life_rows": {}}
    qss = {}
    for arm in ("KP", "B"):
        path = _find(aws, arm, seed)
        with open(path) as fh:
            res = json.load(fh)
        probes = {p["arm"]: p for p in res["probes"]
                  if p["line"] == "trunk" and p["night"] == NIGHT and not p.get("tag")}
        rows = probes["intact"]["rows"]
        qss[arm] = [{"kind": r["kind"], "text": r["you"], "item": r.get("item"),
                     **({"told": "ok" in r} if r["kind"] == "neardup" else {}),
                     **({"slot": True} if "named_fox" in r else {})} for r in rows]
        out["brain_kw"][arm] = res["brain_kw"]
        out["life_rows"][arm] = {a: [{"kind": r["kind"], "item": r.get("item"), "brain": r["brain"], "you": r["you"],
                                      **({"told": r["told"]} if "told" in r else {})}
                                     for r in probes[a]["rows"]] for a in ("intact", "hippocampus-off")}
        out["split"], out["ledger"] = res["split"], res["ledger"]
        out.setdefault("provenance_life", {})[arm] = {k: v for k, v in res["provenance"].items() if k != "frozen_sha256"}
    if qss["KP"] != qss["B"]:
        raise SystemExit(f"seed {seed}: B and K-P night-15 batteries differ; refusing to pool them")
    out["qs"] = qss["KP"]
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


def rate(rows: list, key: str = "strict", klass=("answerable",)):
    sel = [r for r in rows if r["class"] in klass]
    return (sum(bool(r[key]) for r in sel), len(sel))


def _fmt(t):
    return "-" if t is None or t[1] == 0 else f"{t[0]}/{t[1]}"


def _frac(t):
    return None if t is None or t[1] == 0 else t[0] / t[1]


def _diff(x, y):
    fx, fy = _frac(x), _frac(y)
    return "-" if fx is None or fy is None else f"{fx - fy:+.2f}"


def summary_text(units: dict, seeds=None) -> str:
    seeds = seeds or sorted({k[1] for k in units})
    L = ["# Fresh-state refusal probe (night-15 adapters), G8 regex on answerable rows",
         "fresh = every question from a fresh state; running = the life's probe order; both greedy. "
         "Cells: strict refusals/answerable rows (ext-only refusals in brackets).", ""]
    for ret in RETRIEVALS:
        L += [f"## retrieval {ret}", "", "| seed | cond | fresh | running | fresh ext-only | running ext-only | "
              "fresh nonidentity | running nonidentity | fresh opener mass | running opener mass |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for s in seeds:
            for c in CONDS:
                u = units.get((c, s, ret))
                if u is None:
                    L.append(f"| {s} | {c} | missing |" + " |" * 8)
                    continue
                f, r = u["fresh"], u["running"]
                ni = ("answerable", "nonanswerable", "never")

                def mass(rows):
                    v = [math.exp(x["opener_logmass_strict"]) for x in rows if x["class"] in ni]
                    return f"{sum(v) / len(v):.3f}" if v else "-"
                L.append(f"| {s} | {c} | {_fmt(rate(f))} | {_fmt(rate(r))} | {_fmt(rate(f, 'ext_only'))} | "
                         f"{_fmt(rate(r, 'ext_only'))} | {_fmt(rate(f, 'strict', ni))} | {_fmt(rate(r, 'strict', ni))} | "
                         f"{mass(f)} | {mass(r)} |")
        L += ["", f"### differences, retrieval {ret} (refusal rate on answerable rows)", "",
              "| seed | fresh KP-B | running KP-B | fresh KP-pretrained | running KP-pretrained |", "|---|---|---|---|---|"]
        tot = {k: [0, 0, 0, 0] for k in ("f_B", "r_B", "f_P", "r_P")}   # pooled counts: kp num/den, other num/den
        for s in seeds:
            cells = {c: units.get((c, s, ret)) for c in CONDS}
            if any(v is None for v in cells.values()):
                L.append(f"| {s} | incomplete | | | |")
                continue
            g = lambda c, p: rate(cells[c][p])  # noqa: E731
            L.append(f"| {s} | {_diff(g('KP', 'fresh'), g('B', 'fresh'))} | {_diff(g('KP', 'running'), g('B', 'running'))} | "
                     f"{_diff(g('KP', 'fresh'), g('pretrained', 'fresh'))} | "
                     f"{_diff(g('KP', 'running'), g('pretrained', 'running'))} |")
            for k, (o, p) in {"f_B": ("B", "fresh"), "r_B": ("B", "running"),
                              "f_P": ("pretrained", "fresh"), "r_P": ("pretrained", "running")}.items():
                kp, ot = g("KP", p), g(o, p)
                tot[k][0] += kp[0]; tot[k][1] += kp[1]; tot[k][2] += ot[0]; tot[k][3] += ot[1]
        pooled = {k: _diff((v[0], v[1]), (v[2], v[3])) for k, v in tot.items()}
        L += [f"| pooled | {pooled['f_B']} | {pooled['r_B']} | {pooled['f_P']} | {pooled['r_P']} |", ""]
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
    r.add_argument("--home-root", required=True)
    r.add_argument("--inputs-dir", required=True)
    r.add_argument("--out-dir", default=None)
    r.add_argument("--out", default=None, help="result file (tools/brain_batch_run.sh passes it); written once every unit is done")
    r.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    s = sub.add_parser("summary")
    s.add_argument("--out-dir", required=True)
    s.add_argument("--seeds", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "prep":
        return cmd_prep(a)
    if a.cmd == "run":
        return cmd_run(a, cortex, open_fn)
    txt = summary_text(load_units(a.out_dir), [int(x) for x in a.seeds.split(",")] if a.seeds else None)
    print(txt)
    return txt


if __name__ == "__main__":
    main()
