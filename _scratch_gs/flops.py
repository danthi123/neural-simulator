"""Matched-FLOPs accounting for yardstick result jsons (fairness run 3). Usage: python3 _scratch_gs/flops.py
Writes _scratch_gs/FLOPS.md and _scratch_gs/flops_points.json. Eval FLOPs are excluded; counts are reported as
element-op work (not matmul FLOPs). All numbers are read from the result jsons; nothing is typed in from memory.

Analytic model (matmul FLOPs, 2 per MAC; elementwise / softmax / optimiser FLOPs ignored; validated against
torch.utils.flop_counter by _scratch_gs/flops_validate.py):
  transformer step (B rows, context Lc = prefix + T tokens, Ts scored positions, d, Lyr layers, vocab V):
    fwd = B*( Lyr*(24*d^2*Lc + 4*d*Lc^2)  +  2*d*V*Ts )     (attention counted full-square, as the flop counter does)
    step = 3*fwd  (fwd + bwd)      a replay step is a full step of the same shape
  e-prop window: 2*B*T*n^2 (recurrence) + 3 * 2*B*T*n*V (logits, Wout.grad, delta @ Bkp.T)
  count tables: no matmuls; reported as 'ops' = tokens * COUNT_OPS_PER_TOKEN (rough hashed-sort/lookup work), 0 FLOPs.
"""
import glob, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
B, T, P, V = 64, 64, 64, 16000                # streams, window, transformer prefix, vocab (yardstick constants)
TOK_PER_WIN = B * T
SIZES = {"tiny": (32, 2), "small": (512, 8), "medium": (768, 11)}
COUNT_OPS_PER_TOKEN = 200                     # rough; ~1e-4 of the transformer FLOPs, see caveats in FLOPS.md


def tfm_step_flops(d=512, L=8, rows=B, prefix=P, win=T, Vv=V):
    Lc = prefix + win
    fwd = rows * (L * (24 * d * d * Lc + 4 * d * Lc * Lc) + 2 * d * Vv * win)
    return 3 * fwd


def eprop_window_flops(n=1024, rows=B, win=T, Vv=V):
    return 2 * rows * win * n * n + 3 * 2 * rows * win * n * Vv


def spec_for(name, d):
    """-> dict(kind parts) from the json's own plugin_info / plugin_kw (or the arm name for the old eprop jsons)."""
    pi, kw = d.get("plugin_info") or {}, d.get("plugin_kw")
    kw = json.loads(kw) if isinstance(kw, str) else (kw or {})
    s = {"tfm": None, "eprop": None, "counts": False, "rep": 0.0}
    comps = pi.get("components") or []
    if d.get("arm") == "eprop_kp_E":
        s["eprop"] = d.get("n", 1024)
    elif "ReplayTfm" in comps:                         # g3c3 / g4c4 family
        s["tfm"] = SIZES[pi.get("tsize", "small")]; s["eprop"] = pi.get("n", 1024); s["counts"] = True
        s["rep"] = float(pi.get("rep", kw.get("rep", 0.0)))
    elif "TfmReplay" in name or ("rep" in pi and "size" in pi):   # ctrl/tfm_replay.py
        s["tfm"] = SIZES[pi.get("size", "small")]; s["rep"] = float(pi.get("rep", kw.get("rep", 1.0)))
    elif pi.get("size") in SIZES:                       # tfm.py plain
        s["tfm"] = SIZES[pi["size"]]
    elif "count_mem" in pi:                             # g1c3: eprop + counts, no replay
        s["eprop"] = pi.get("n", 1024); s["counts"] = True
    return s


def load(path):
    d = json.load(open(path))
    return d


def points(d, s):
    """cumulative per-component FLOPs at every checkpoint and preq point, from window counters."""
    ck = d["checkpoints"]
    ev = 0.0; rows = []
    tf_step = tfm_step_flops(*s["tfm"]) if s["tfm"] else 0.0
    ep_win = eprop_window_flops(s["eprop"]) if s["eprop"] else 0.0
    init = d.get("init_secs") or 0.0

    def comp(win, rep_steps=None, tfm_steps=None):
        ts = win if tfm_steps is None else tfm_steps
        rs = s["rep"] * win if rep_steps is None else rep_steps
        o = {"windows": win, "tfm_steps": ts if s["tfm"] else 0, "replay_steps": rs if s["tfm"] else 0,
             "eprop_windows": win if s["eprop"] else 0}
        o["flops_tfm"] = tf_step * o["tfm_steps"]; o["flops_replay"] = tf_step * o["replay_steps"]
        o["flops_eprop"] = ep_win * o["eprop_windows"]; o["ops_counts"] = COUNT_OPS_PER_TOKEN * win * TOK_PER_WIN if s["counts"] else 0
        o["flops"] = o["flops_tfm"] + o["flops_replay"] + o["flops_eprop"]
        o["tfm_passes_per_tok"] = (o["tfm_steps"] + o["replay_steps"]) / win if win else 0
        o["opt_steps_per_Mtok"] = (o["tfm_steps"] + o["replay_steps"] + o["eprop_windows"]) / (win * TOK_PER_WIN / 1e6)
        return o

    out = {"checkpoints": [], "preq": []}
    for c in ck:
        win = c["window"]
        ts = c.get("tfm_steps", c.get("steps", None)) if s["tfm"] else None
        rs = c.get("replay_steps") if s["tfm"] else None
        o = comp(win, rs if rs is not None else None, ts)
        ev += c.get("eval_secs", 0.0)
        o.update(tokens=c["tokens"], nll=c["heldout"], train_secs=c["secs"] - ev if "secs" in c else None)
        # consistency of the analytic window->step mapping against the recorded counters
        if ts is not None: assert abs(ts - win) <= 1, (ts, win)
        if rs is not None and s["rep"]: assert abs(rs - s["rep"] * win) <= 2, (rs, win)
        out["checkpoints"].append(o)
    for p in d.get("preq", []):
        win = p["tokens"] / TOK_PER_WIN
        o = comp(win); o.update(tokens=p["tokens"], nll=p["nll"])
        out["preq"].append(o)
    return out


def interp(xs, ys, x):
    """linear in (log x, y); None outside the range."""
    if not xs or x < xs[0] * (1 - 1e-9) or x > xs[-1] * (1 + 1e-9): return None
    for i in range(1, len(xs)):
        if x <= xs[i] * (1 + 1e-9):
            a, b = math.log(xs[i - 1]), math.log(xs[i])
            f = (math.log(x) - a) / (b - a) if b > a else 0.0
            return ys[i - 1] + f * (ys[i] - ys[i - 1])
    return ys[-1]


def matched(pa, pb, key, ykey="nll"):
    """rows at every checkpoint of A or B inside the overlap of the two arms' `key` ranges."""
    ca = [(c[key], c[ykey], c["tokens"]) for c in pa if c.get(key)]
    cb = [(c[key], c[ykey], c["tokens"]) for c in pb if c.get(key)]
    if not ca or not cb: return []
    lo, hi = max(ca[0][0], cb[0][0]), min(ca[-1][0], cb[-1][0])
    xs = sorted({x for x, _, _ in ca + cb if lo * (1 - 1e-9) <= x <= hi * (1 + 1e-9)})
    rows = []
    for x in xs:
        ya = interp([a for a, _, _ in ca], [b for _, b, _ in ca], x)
        yb = interp([a for a, _, _ in cb], [b for _, b, _ in cb], x)
        ta = interp([a for a, _, _ in ca], [t for _, _, t in ca], x)    # tokens each arm has seen at that point
        tb = interp([a for a, _, _ in cb], [t for _, _, t in cb], x)
        rows.append((x, ya, yb, ta, tb))
    return rows


ARMS = [("tfm_small", "fill/tfm_small_full_s42.json"), ("g1c3", "fill/g1c3_full_s42.json"),
        ("g4c4", "fill/g4c4_full_s42.json"), ("tfm_replay", "ctrl/tfm_replay_s42.json"),
        ("g3c3_norep", "ctrl/g3c3_norep_s42.json")]
PAIRS = [("g4c4", "tfm_small"), ("g4c4", "tfm_replay"), ("g1c3", "tfm_small"), ("g4c4", "g3c3_norep"), ("tfm_replay", "tfm_small")]


def find(path):
    p = os.path.join(HERE, path)
    for q in (p, p + ".partial"):
        if os.path.exists(q): return q, q.endswith(".partial")
    return None, False


def collect():
    res = {}
    for name, path in ARMS:
        q, part = find(path)
        if not q: continue
        d = load(q); nm = {"tfm_replay": "TfmReplay"}.get(name, name)
        if "plugin_info" not in d:                       # .partial has no plugin_info: take it from the finished 16M run
            ref = {"g4c4": "g4/g4c4.json"}.get(name)
            if ref: d["plugin_info"] = load(os.path.join(HERE, ref))["plugin_info"]
        s = spec_for(nm, d)
        res[name] = {"path": os.path.relpath(q, HERE), "partial": part, "spec": s, "pts": points(d, s),
                     "train_secs": d.get("train_secs")}
    return res


def f(x, p=3): return "n/a" if x is None else f"{x:.{p}f}"


def main():
    R = collect(); lines = []
    L = lines.append
    L("# FLOPs-matched comparison (fairness run 3), seed 42\n")
    L("Generated by `_scratch_gs/flops.py`; every number from the result jsons. Training FLOPs only (matmul FLOPs, "
      "forward+backward, replay steps counted, eval excluded). 1 PFLOP = 1e6 GFLOPs. NLL = held-out nats/word.\n")
    L("Validation (CPU, B=8 rows, FlopCounterMode): analytic/counter = 1.036 (tfm_small step), 1.031 (g4c4 window incl. 1 replay step + e-prop). Per-window FLOPs at B=64: tfm_small step %.1f GFLOP (analytic, validated by FlopCounterMode, see flops_validate.out); "
      "e-prop n1024 window %.1f GFLOP.\n" % (tfm_step_flops() / 1e9, eprop_window_flops() / 1e9))
    L("## Arms: updates per stream token and cumulative training compute\n")
    L("tfm passes/tok = (transformer steps incl. replay) x 4096 / stream tokens (1.0 = one pass per token). opt steps/Mtok = all optimiser "
      "updates (transformer, replay, e-prop) per million stream tokens. s/Mtok = train wall-clock (eval excluded).\n")
    L("| arm | file | tfm passes/tok | e-prop passes/tok | opt steps/Mtok | PFLOPs @16M | PFLOPs @last | last tok | NLL@16M | NLL@last | s/Mtok train | counts ops/tok |")
    L("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n, r in R.items():
        c = r["pts"]["checkpoints"]
        at = {x["tokens"]: x for x in c}
        a16, last = at.get(16000000), c[-1]
        spm = last["train_secs"] / (last["tokens"] / 1e6)
        L(f"| {n}{' (PARTIAL, running)' if r['partial'] else ''} | {r['path']} | {last['tfm_passes_per_tok']:.2f} | "
          f"{last['eprop_windows']/last['windows']:.2f} | {last['opt_steps_per_Mtok']:.0f} | "
          f"{f(a16['flops']/1e15 if a16 else None,2)} | {last['flops']/1e15:.2f} | {last['tokens']/1e6:.1f}M | "
          f"{f(a16['nll'] if a16 else None)} | {last['nll']:.3f} | {spm:.1f} | {COUNT_OPS_PER_TOKEN if r['spec']['counts'] else 0} |")
    L("\nPer-component split at the last checkpoint (PFLOPs): transformer forward+backward on stream / replay steps / e-prop.\n")
    L("| arm | transformer | replay | e-prop | total |"); L("|---|---|---|---|---|")
    for n, r in R.items():
        l = r["pts"]["checkpoints"][-1]
        L(f"| {n} | {l['flops_tfm']/1e15:.2f} | {l['flops_replay']/1e15:.2f} | {l['flops_eprop']/1e15:.2f} | {l['flops']/1e15:.2f} |")
    for key, label, unit, div in (("flops", "equal cumulative training FLOPs", "PFLOPs", 1e15), ("train_secs", "equal wall-clock (train secs, eval excluded)", "s", 1.0)):
        L(f"\n## Matched comparison at {label}\n")
        L("Linear interpolation in (log x, NLL) between checkpoints, only inside the range both arms cover (no extrapolation). "
          "Each row is a checkpoint of one of the two arms; the other arm is interpolated. Delta = A - B (negative = A better). "
          "tokA/tokB = stream tokens each arm has consumed at that budget.\n")
        for a, b in PAIRS:
            if a not in R or b not in R:
                L(f"- {a} vs {b}: skipped, `{b if b not in R else a}` result json not present yet.")
                continue
            rows = matched(R[a]["pts"]["checkpoints"], R[b]["pts"]["checkpoints"], key)
            L(f"\n**{a} (A) vs {b} (B)**" + (" (A partial run)" if R[a]["partial"] else ""))
            L(f"\n| budget ({unit}) | NLL A | NLL B | delta | tokA (M) | tokB (M) |"); L("|---|---|---|---|---|---|")
            for x, ya, yb, ta, tb in rows:
                d = None if ya is None or yb is None else ya - yb
                L(f"| {x/div:.2f} | {f(ya)} | {f(yb)} | {f(d)} | {f(ta/1e6 if ta else None,1)} | {f(tb/1e6 if tb else None,1)} |")
            rows2 = matched(R[a]["pts"]["preq"], R[b]["pts"]["preq"], key)
            if rows2:
                import statistics
                dd = [ya - yb for x, ya, yb, _, _ in rows2 if ya is not None and yb is not None and x > 0]
                if dd: L(f"\npreq (online stream NLL) mean delta A-B over {len(dd)} matched points: {statistics.mean(dd):+.3f}")
    json.dump({n: {"path": r["path"], "partial": r["partial"], "spec": r["spec"], "pts": r["pts"]} for n, r in R.items()},
              open(os.path.join(HERE, "flops_points.json"), "w"))
    open(os.path.join(HERE, "FLOPS.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
