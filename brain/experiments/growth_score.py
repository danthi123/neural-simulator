# Capability: Language
# Record: brain/research/2026-12-22-growth-curve-yardstick.md (search harness); before_you_build 12-22 "growth
#   architecture search plugin transformer streaming topic shift" (no prior streaming transformer baseline or scorer).
# Expected-fail: n/a; a scorer over yardstick result files (no mechanism claim).
"""Leaderboard for growth-architecture search runs (growth_yardstick net/kn result jsons, search setting: 16M stream
tokens + 2M TinyStories shift).

    python -m brain.experiments.growth_score R1.json R2.json ... --out board.md [--baseline-glob '*/baselines/*']

Columns (one row per learner; seeds of the same learner are averaged):
  held-out NLL at 1/2/4/8/16M          slope = nats per doubling, least squares over the 4/8/16M checkpoints
  mem16 = early-text specific memory at 16M: NLL(never-streamed control) - NLL(first 1M streamed)  (>0 remembers)
  uptake: R4 recall NLL right after injection (mean of city/job) for 1x (A) and 3x (B) facts at 2M and 16M, and
          gain16 = NLL(control names C) - NLL(shown), mean over 1x/3x and city/job, at 16M (>0 = facts taken up)
  ts0.5 / ts2 = TinyStories held-out NLL after 0.5M / 2M of shift     ret = WikiText held-out NLL after - before shift
  s/Mtok = train seconds per 1M stream tokens                        VRAM = peak GB
Each cell lists the baselines it beats in brackets (strictly better in that column's direction).
Breakthrough check: beats EVERY baseline (incl. both transformers) at 16M held-out, AND a steeper (more negative)
slope than the best transformer (lowest 16M held-out), AND not worse than that transformer by more than TOL nats on
mem16, gain16 and ret.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import math
import os

import numpy as np

TOL = 0.02
CK_M = (1, 2, 4, 8, 16)
LOWER, HIGHER = -1, 1
TAGS = {"kn3": "K", "eprop_kp_E_n1024_lr0.001": "E1", "eprop_kp_E_n2048_lr0.001": "E2", "bptt_n1024_lr0.0003": "B",
        "tfm_small": "Ts", "tfm_medium": "Tm"}


def key(r):
    if r.get("name"):
        return r["name"]
    if r["arm"] == "kn3":
        return "kn3"
    k = "%s_n%d" % (r["arm"], r["n"]) + ("_k%d" % r["k"] if "k" in r else "")
    return k + ("_lr%g" % r["lr"] if r.get("lr") is not None else "")


def ckpt(r, m):
    """The checkpoint nearest m million stream tokens (within 2%; the 16M point of a --max-tokens run is the cap)."""
    tgt = m * 1_000_000
    best = min(r["checkpoints"], key=lambda c: abs(c["tokens_exact"] - tgt), default=None)
    return best if best is not None and abs(best["tokens_exact"] - tgt) <= 0.02 * tgt else None


def _recall(c, s):
    return float(np.mean([c["probes"]["inj"][s][a] for a in ("city", "job")])) if "inj" in c.get("probes", {}) else None


def _gain(c):
    if "inj" not in c.get("probes", {}):
        return None
    p = c["probes"]["inj"]
    return float(np.mean([p["C"][a] - p[s][a] for s in ("A", "B") for a in ("city", "job")]))


def _ts(r, tok):
    sh = r.get("shift")
    if not sh:
        return None
    if tok == "end":
        return sh["ckpts"][-1]["ts_heldout"]
    hit = [c for c in sh["ckpts"] if c["ts_tokens"] == tok]
    return hit[0]["ts_heldout"] if hit else None


def metrics(r):
    m = {}
    for k in CK_M:
        c = ckpt(r, k)
        m["h%d" % k] = c["heldout"] if c else None
    pts = [(math.log2(c["tokens_exact"]), c["heldout"]) for c in (ckpt(r, 4), ckpt(r, 8), ckpt(r, 16)) if c]
    m["slope"] = float(np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)[0]) if len(pts) == 3 else None
    c2, c16 = ckpt(r, 2), ckpt(r, 16)
    m["mem16"] = c16["control"] - c16["first1M"] if c16 else None
    for s, lab in (("A", "1x"), ("B", "3x")):
        m["rec%s_2" % lab] = _recall(c2, s) if c2 else None
        m["rec%s_16" % lab] = _recall(c16, s) if c16 else None
    m["gain16"] = _gain(c16) if c16 else None
    m["gain2"] = _gain(c2) if c2 else None
    m["ts0.5"] = _ts(r, 500_000)
    m["ts2"] = _ts(r, "end") if r.get("shift") and r["shift"]["shift_tokens"] >= 2_000_000 else None
    m["ret"] = r["shift"]["retention_loss_heldout"] if r.get("shift") else None
    if "train_ms_per_Mtok" in r:
        m["s/Mtok"] = r["train_ms_per_Mtok"] / 1e3
    else:
        last = r["checkpoints"][-1] if r.get("checkpoints") else None
        m["s/Mtok"] = r["secs"] / (last["tokens_exact"] / 1e6) if last else None
    m["VRAM"] = r.get("peak_vram_gb")
    return m


COLS = [("h1", LOWER, "%.3f"), ("h2", LOWER, "%.3f"), ("h4", LOWER, "%.3f"), ("h8", LOWER, "%.3f"),
        ("h16", LOWER, "%.3f"), ("slope", LOWER, "%+.3f"), ("mem16", HIGHER, "%+.3f"),
        ("rec1x_2", LOWER, "%.2f"), ("rec1x_16", LOWER, "%.2f"), ("rec3x_2", LOWER, "%.2f"), ("rec3x_16", LOWER, "%.2f"),
        ("gain16", HIGHER, "%+.3f"), ("ts0.5", LOWER, "%.3f"), ("ts2", LOWER, "%.3f"), ("ret", LOWER, "%+.3f"),
        ("s/Mtok", LOWER, "%.1f"), ("VRAM", LOWER, "%.1f")]


def mean_metrics(runs):
    ms = [metrics(r) for r in runs]
    out = {}
    for k in ms[0]:
        v = [m[k] for m in ms if m[k] is not None]
        out[k] = float(np.mean(v)) if len(v) == len(ms) else None
    return out


def beats(a, b, sign):
    return a is not None and b is not None and (a - b) * sign > 0


def breakthrough(k, M, base):
    """(verdict str, list of reasons)."""
    m = M[k]
    others = [b for b in base if b != k]
    tf = [b for b in others if b.startswith("tfm")]
    if not tf:
        return "incomplete", ["no transformer baseline in the inputs"]
    if m["h16"] is None:
        return "incomplete", ["no 16M checkpoint"]
    why = []
    lost = [b for b in others if M[b]["h16"] is None or not m["h16"] < M[b]["h16"]]
    if lost:
        why.append("16M held-out not below " + ", ".join(lost))
    best = min((b for b in tf if M[b]["h16"] is not None), key=lambda b: M[b]["h16"], default=None)
    if best is None:
        return "incomplete", ["transformer baselines have no 16M checkpoint"]
    B = M[best]
    if m["slope"] is None or B["slope"] is None or not m["slope"] < B["slope"]:
        why.append("slope not steeper than %s" % best)
    for col, sign in (("mem16", HIGHER), ("gain16", HIGHER), ("ret", LOWER)):
        if m[col] is None or B[col] is None:
            why.append("%s missing" % col)
        elif (B[col] - m[col]) * sign > TOL:
            why.append("%s worse than %s by > %.2f" % (col, best, TOL))
    return ("YES" if not why else "no"), why


def score(files, out, baseline_glob="*baselines*", baselines=None):
    groups, paths = {}, {}
    for f in files:
        r = json.load(open(f))
        groups.setdefault(key(r), []).append(r); paths.setdefault(key(r), []).append(os.path.abspath(f))
    M = {k: mean_metrics(v) for k, v in groups.items()}
    base = [k for k in groups if (baselines and k in baselines)
            or (not baselines and any(fnmatch.fnmatch(p, baseline_glob) for p in paths[k]))]
    tag = {k: TAGS.get(k, k) for k in groups}
    order = sorted(groups, key=lambda k: (M[k]["h16"] is None, M[k]["h16"] if M[k]["h16"] is not None else 0))
    lines = ["# Growth search leaderboard", "",
             "Baselines: " + (", ".join("%s = %s" % (tag[b], b) for b in base) or "(none)"),
             "Rows sorted by 16M held-out. [..] = baselines this cell beats. Seeds averaged (n shown).", ""]
    hdr = ["learner", "n"] + [c for c, _, _ in COLS] + ["breakthrough"]
    lines.append("| " + " | ".join(hdr) + " |")
    lines.append("|" + "---|" * len(hdr))
    res = {}
    for k in order:
        cells = ["**%s**" % k if k not in base else "%s (%s)" % (k, tag[k]), str(len(groups[k]))]
        for c, sign, fmt in COLS:
            v = M[k][c]
            if v is None:
                cells.append("-"); continue
            won = [tag[b] for b in base if b != k and beats(v, M[b][c], sign)]
            cells.append(fmt % v + (" [%s]" % " ".join(won) if won else ""))
        verdict, why = breakthrough(k, M, base)
        cells.append(verdict + (": " + "; ".join(why) if why and verdict != "YES" else ""))
        lines.append("| " + " | ".join(cells) + " |")
        res[k] = {"metrics": M[k], "baseline": k in base, "files": paths[k], "breakthrough": verdict, "why": why}
    lines += ["", "Columns: h<m> held-out NLL (nats/word) at m million tokens; slope per doubling over 4/8/16M; mem16 = "
              "NLL(control) - NLL(first 1M) at 16M; rec1x/rec3x_<m> = recall NLL of facts shown once / three times, "
              "right after injection at m M; gain16 = NLL(never-shown names) - NLL(shown) at 16M; ts0.5 / ts2 = "
              "TinyStories held-out after 0.5M / 2M shift tokens; ret = WikiText held-out after shift - before; "
              "s/Mtok = train seconds per M tokens; VRAM = peak GB. Breakthrough tolerance %.2f nats." % TOL]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    open(out, "w").write("\n".join(lines) + "\n")
    json.dump(res, open(os.path.splitext(out)[0] + ".json", "w"), indent=1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+"); ap.add_argument("--out", required=True)
    ap.add_argument("--baseline-glob", default="*baselines*")
    ap.add_argument("--baseline", action="append", help="learner key to treat as a baseline (overrides the glob)")
    a = ap.parse_args()
    res = score(a.files, a.out, a.baseline_glob, a.baseline)
    for k, v in res.items():
        print(k, "h16=%s" % v["metrics"]["h16"], v["breakthrough"])


if __name__ == "__main__":
    main()
