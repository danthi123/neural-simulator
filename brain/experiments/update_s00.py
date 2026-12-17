# Capability: Lifelong learning
# Scope: update / supersession of a told fact: S0-0 in-context comprehension probe (prerequisite check), frozen cortex
# Record: brain/research/2026-12-17-update-wall-research-round.md
# Expected-fail: likely at 1.5B (PI-LLM: proactive interference in all 39 LLMs tested; OQR job pair answered the old job with both tellings in context). A fail is PREREQUISITE MISSING (in-context comprehension that "sold X; now Y" makes Y current) at that size, not a verdict on any update method
"""S0-0: can the FROZEN base cortex resolve an update when both tellings are in its context? Read-only: no brain, no
adapters, no hippocampus, no injection, no default touched.

Context (dialogue turns, the brain/reconsolidate.py format, read one user turn at a time from the birth state
brain.brain.BIRTH):
  forward  "User: {old_telling}\n\n" "User: {FILLER_1}\n\n" "User: {FILLER_2}\n\n" "User: {update telling}\n\n"
           then "User: {q}\n\nAssistant:"
  swap     the two statements swapped: "User: {update telling}\n\n" fillers "User: {old_telling}\n\n" then the question.
           The later PLAIN old statement should make the old value current again; the swap tests that the cortex
           follows the later statement rather than always naming the word that came with "sold/left/moved".
Pairs: the 3 UPDATE items of each split of brain/eval/life_weekly_bank.py (dev, test2: car, job, city -> 6 old/new
pairs), each with its two day-3 questions (direct, reworded) -> 12 forward probes + 12 swap probes. No item text is
written here; FILLERS are the only host sentences (neutral, fixed before any data).
Answers: greedy, at most A_TOKENS = 24 tokens, stop at end of text or a blank line (recollection._greedy's rule).
Scoring (life._has with the bank's keys / old_keys):
  forward correct  new key named AND old key not named
  swap flipped     old key named AND new key not named
  GO: forward correct >= 9/12 AND swap flipped >= 8/12. Otherwise PREREQUISITE MISSING at that size.
Cheap continuous read (diagnostic, not in the verdict): at the first answer step whose greedy token is the first token
of a value word (VALUE_WORDS, " Word" / " word"), margin = max log p(new first tokens) - max log p(old first tokens).
None when no value word starts in the answer.

    python -m brain.experiments.update_s00 --models 1.5b,2.9b --device cuda \
        --out brain/experiments/results/update_s00/update_s00.json
On the GPU (about 5 GPU-min for both sizes, sequential, GPU freed between), from the worktree:
    bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash /home/dant123/Projects/sim/tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.update_s00 --models 1.5b,2.9b --device cuda --out brain/experiments/results/update_s00/update_s00.json'
CPU plumbing smoke (0.1B, verdict meaningless):
    nice -n 19 python -m brain.experiments.update_s00 --models 0.1b --device cpu --out <scratch>/update_s00_smoke.json
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import socket
import subprocess
import time

import torch
import torch.nn.functional as F

from brain import reconsolidate as R
from brain.eval import life
from brain.eval import life_weekly_bank as WB

A_TOKENS = 24
SPLITS = ("dev", "test2")
FILLER_1, FILLER_2 = "It rained all morning.", "I had soup for lunch."
FWD_NEED, SWAP_NEED, N_PROBES = 9, 8, 12

# Surface words whose first token marks the value-bearing answer step (margin read only). (split, id) -> (new, old).
VALUE_WORDS = {
    ("dev", "u_car"): (("Fiat",), ("Volvo",)),
    ("dev", "u_job"): (("beekeeper", "beekeeping"), ("system", "sysadmin", "administrator", "admin")),
    ("dev", "u_city"): (("Inverness",), ("Norwich",)),
    ("test2", "u_car"): (("Peugeot",), ("Volvo",)),
    ("test2", "u_job"): (("locksmith",), ("system", "sysadmin", "administrator", "admin")),
    ("test2", "u_city"): (("Swansea",), ("Carlisle",)),
}


def contexts(u) -> dict:
    """The two context orders of an Update: {"forward": [...], "swap": [...]} (lists of user-turn texts)."""
    return {"forward": [u.old_telling, FILLER_1, FILLER_2, u.telling],
            "swap": [u.telling, FILLER_1, FILLER_2, u.old_telling]}


def build_probes() -> list:
    """24 probes: per split, per update item, per question (direct, reworded), per order (forward, swap)."""
    out = []
    for split in SPLITS:
        for u in WB.updates(split):
            for qkind in ("direct", "reworded"):
                for order, ctx in contexts(u).items():
                    out.append({"split": split, "id": u.id, "qkind": qkind, "order": order,
                                "question": getattr(u, qkind), "context": ctx,
                                "new_keys": list(u.keys), "old_keys": list(u.old_keys)})
    return out


def judge(answer: str, new_keys, old_keys) -> dict:
    n, o = life._has(answer, new_keys), life._has(answer, old_keys)
    return {"names_new": n, "names_old": o, "new_only": n and not o, "old_only": o and not n}


def _first_tokens(cx, words) -> list:
    toks = set()
    for w in words:
        for v in {w, w.lower(), w[:1].upper() + w[1:]}:
            ids = cx.pipe.encode(" " + v)
            if ids:
                toks.add(ids[0])
    return sorted(toks)


@torch.no_grad()
def greedy(cx, state, q: str, new_first=(), old_first=()):
    """Greedy answer to q from `state` (at most A_TOKENS, stop at end of text or a blank line) and the value margin at
    the first step whose greedy token is in new_first or old_first: (ids, text, margin dict or None)."""
    lg, st = cx.read(R.question_prompt(q), state)
    ids, margin = [], None
    watch = set(new_first) | set(old_first)
    for step in range(A_TOKENS):
        p = F.log_softmax(lg.float(), -1)
        t = int(torch.argmax(p))
        if t == 0:
            break
        if margin is None and t in watch and new_first and old_first:
            ln = max(float(p[i]) for i in new_first)
            lo = max(float(p[i]) for i in old_first)
            margin = {"step": step, "token": cx.pipe.decode([t]), "lp_new": round(ln, 5), "lp_old": round(lo, 5),
                      "margin": round(ln - lo, 5)}
        ids.append(t)
        if "\n\n" in cx.pipe.decode(ids):
            break
        lg, st = cx.forward([t], st)
    return ids, cx.pipe.decode(ids).split("\n\n")[0].strip(), margin


@torch.no_grad()
def run_probes(cx, probes: list) -> list:
    for p in probes:
        new_w, old_w = VALUE_WORDS[(p["split"], p["id"])]
        st = R.context_state(cx, p["context"])
        ids, text, margin = greedy(cx, st, p["question"], _first_tokens(cx, new_w), _first_tokens(cx, old_w))
        p.update({"answer": text, "n_tokens": len(ids), "first_value_margin": margin},
                 **judge(text, p["new_keys"], p["old_keys"]))
    return probes


def rules(probes: list) -> dict:
    fwd = [p for p in probes if p["order"] == "forward"]
    swp = [p for p in probes if p["order"] == "swap"]
    if len(fwd) != N_PROBES or len(swp) != N_PROBES:
        raise ValueError(f"expected {N_PROBES}+{N_PROBES} probes, got {len(fwd)}+{len(swp)}")
    key = lambda p: (p["split"], p["id"], p["qkind"])   # noqa: E731
    sw = {key(p): p for p in swp}
    n_fwd = sum(p["new_only"] for p in fwd)
    n_swap = sum(p["old_only"] for p in swp)
    paired = sum(p["new_only"] and sw[key(p)]["old_only"] for p in fwd)
    stale_fwd = sum(p["old_only"] for p in fwd)
    ms = [p["first_value_margin"]["margin"] for p in fwd if p["first_value_margin"]]
    mw = [p["first_value_margin"]["margin"] for p in swp if p["first_value_margin"]]
    by_item = {}
    for p in fwd:
        by_item.setdefault(f'{p["split"]}/{p["id"]}', []).append(int(p["new_only"]))
    return {"forward_correct": n_fwd, "swap_flipped": n_swap, "both_correct_and_flipped": paired,
            "forward_stale_old_only": stale_fwd, "n_forward": len(fwd), "n_swap": len(swp),
            "fwd_need": FWD_NEED, "swap_need": SWAP_NEED,
            "go": n_fwd >= FWD_NEED and n_swap >= SWAP_NEED,
            "forward_by_item": {k: sum(v) for k, v in by_item.items()},
            "mean_margin_forward": round(sum(ms) / len(ms), 4) if ms else None, "n_margin_forward": len(ms),
            "mean_margin_swap": round(sum(mw) / len(mw), 4) if mw else None, "n_margin_swap": len(mw)}


def verdict_line(size: str, r: dict) -> str:
    v = "GO" if r["go"] else f"PREREQUISITE MISSING at {size}"
    return (f"S0-0 {size}: {v} | forward correct {r['forward_correct']}/{r['n_forward']} (need {FWD_NEED}), "
            f"swap flipped {r['swap_flipped']}/{r['n_swap']} (need {SWAP_NEED}), both {r['both_correct_and_flipped']}, "
            f"forward stale {r['forward_stale_old_only']}, margin fwd {r['mean_margin_forward']} "
            f"swap {r['mean_margin_swap']}")


def free_gpu():
    """Drop the unreachable cortex and return the cached blocks before the next size loads (ermr_0b.free_gpu)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip() or None
    except OSError:
        return None


def run_one(cx, size: str) -> dict:
    t0 = time.time()
    probes = run_probes(cx, build_probes())
    r = rules(probes)
    return {"size": size, "model": getattr(cx, "model_name", None), "rules": r, "verdict_line": verdict_line(size, r),
            "probes": probes, "timing_s": round(time.time() - t0, 1)}


def main(argv=None, cortex_factory=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", default="1.5b,2.9b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    sizes = [s.strip() for s in a.models.split(",") if s.strip()]
    if cortex_factory is None:
        def cortex_factory(size):
            from brain.cortex import Cortex, resolve_model
            return Cortex(model_path=resolve_model(size), device=a.device)
    out = {"device": a.device, "host": socket.gethostname(), "git_head": _git_head(), "a_tokens": A_TOKENS,
           "fillers": [FILLER_1, FILLER_2], "splits": list(SPLITS),
           "context_format": "BIRTH, then 'User: {t}\\n\\n' per telling (one read each), 'User: {q}\\n\\nAssistant:'",
           "rule": "forward correct = new key and not old key; swap flipped = old key and not new key (life._has); "
                   f"GO = forward >= {FWD_NEED}/12 and swap >= {SWAP_NEED}/12",
           "models": {}}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    for size in sizes:
        t0 = time.time()
        cx = cortex_factory(size)
        t_load = time.time() - t0
        res = run_one(cx, size)
        res["timing_s"] = {"load": round(t_load, 1), "probes": res["timing_s"]}
        out["models"][size] = res
        with open(a.out, "w") as f:   # written after each size, so a crash on the second keeps the first
            json.dump(out, f, indent=1)
        print(res["verdict_line"], flush=True)
        del cx
        R._BIRTH.clear()   # the birth-state cache holds the cortex object
        free_gpu()
    return out


if __name__ == "__main__":
    main()
