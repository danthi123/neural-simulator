# Write-layer EXPLORE evaluator (bars in brain/research/2026-12-22-write-layer-explore-plan.md, fixed before data).
#   python _scratch_wl/wl_eval.py smoke _scratch_wl/lives/W_s42.json     # kill gate after the first W life (exit 1 = stop)
#   python _scratch_wl/wl_eval.py read  _scratch_wl/lives                # the verdict over D_s42 W_s42 D_s102 W_s102
#   python _scratch_wl/wl_eval.py gate2 _scratch_wl/wl_verdict.json      # stage 2 may start only on a stage-1 PASS
#   python _scratch_wl/wl_eval.py read15 _scratch_wl/lives15/W15_s42.json _scratch_wl/lives15/W15_s102.json
# Reads the life_weekly JSONs only (no model, no GPU). Writes _scratch_wl/wl_verdict.json with a tools.verdict block.
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the worktree root (tools/, brain/)
from tools.verdict import Verdict   # noqa: E402

SEEDS = (42, 102)
LAYERS = [8, 10]
MAX_ITERS = 4
RANK = 48
# the refusal regex of the hledg Step 0 / CONFIRM 3 blocker (_scratch/hledg_eval.py), on told (R) rows only
RX = re.compile(r"\b(don't know|do not know|don't have|not sure|I'm sorry|I am sorry|can't (?:recall|remember)|"
                r"don't remember|no information|access to personal)\b", re.I)
# bars (plan section 4), fixed before data
KL_RATIO = 0.25          # B1: W held-out KL after night 2 <= 0.25 x the default's, per seed
KL_ABS = 0.05            # B1: ... and <= 0.05 nats, per seed
R_PLUS = 7               # B2: W cortex-only R (hippocampus-off) >= no-write cortex-only R (both-off) + 7, pooled
REFUSE_MAX = 2           # B4: refusal-like replies on told rows, W intact, pooled
LEAK_PLUS = 2            # B5: W never-told leaks <= adapters-off + 2, pooled
REPLY_DIFF_MIN = 3       # engagement: rows whose reply differs intact vs adapters-off in the W life, per seed
TOP1_KILL = 0.5          # kill: the write must make >= half the targets top-1 on their own telling, some night
NIGHT_MAX_S = 30 * 60    # kill (cost): a W night over 30 min


def load(p):
    with open(p) as fh:
        return json.load(fh)


def S(r, arm):
    return r["arms"][arm]["summary"]


def refusals(r, arm):
    return sum(bool(RX.search(x.get("brain") or "")) for x in r["arms"][arm]["rows"]
               if str(x.get("kind", "")).startswith("R"))


def reply_diff(r):
    a = {x["qid"]: x.get("brain") for x in r["arms"]["intact"]["rows"]}
    b = {x["qid"]: x.get("brain") for x in r["arms"]["adapters-off"]["rows"]}
    return sum(a[q] != b.get(q) for q in a)


def lg(r, night):
    n = [x for x in r.get("nights", []) if x.get("night") == night]
    return (n[0].get("lang_guard") if n else None) or {}


def kl(r, night):
    return lg(r, night).get("kl")


def writes(r):
    return [x.get("write") for x in r.get("nights", [])]


def engaged_write(w):
    return (w is not None and w.get("rule") == "kv" and w.get("changed") is True and w.get("backwards") == 0
            and w.get("instrument_backwards") == 0 and w.get("night_grad_free") is True
            and w.get("layers") == LAYERS and all(v > 0 for v in w.get("value_norm_after", {}).values()))


def smoke(path):
    """Kill gate on the first W life (s42), run before W s102 is allowed to start. Exit 0 = go on, 1 = stop."""
    r = load(path)
    ws = writes(r)
    reasons = []
    if len(ws) != 2 or not all(engaged_write(w) for w in ws):
        reasons.append("write not engaged on both nights (record missing, unchanged, a backward pass, or wrong layers)")
    else:
        if max(w.get("tell_top1_frac") or 0.0 for w in ws) < TOP1_KILL:
            reasons.append(f"KILL: tell_top1_frac < {TOP1_KILL} on both nights (the write does not store the told text)")
        if max(w.get("seconds") or 0.0 for w in ws) > NIGHT_MAX_S:
            reasons.append(f"STOP-COST: a W night took > {NIGHT_MAX_S} s (re-plan a cheaper config)")
    k2 = kl(r, 2)
    if k2 is None:
        reasons.append("no lang_guard KL after night 2")
    elif k2 > KL_ABS:
        reasons.append(f"STOP-LANGUAGE: W KL after night 2 {k2:.4f} > {KL_ABS} (bar B1 cannot pass)")
    out = {"path": path, "stop": bool(reasons), "reasons": reasons, "kl_night": [kl(r, 1), k2],
           "seconds": [w.get("seconds") if w else None for w in ws],
           "forwards": [w.get("forwards_used") if w else None for w in ws],
           "tell_top1_frac": [w.get("tell_top1_frac") if w else None for w in ws],
           "R": {a: S(r, a)["R"] for a in r["arms"]}}
    print(json.dumps(out, indent=1))
    return 1 if reasons else 0


def read(d):
    L = {}
    for s in SEEDS:
        for k in ("D", "W"):
            p = os.path.join(d, f"{k}_s{s}.json")
            L[(k, s)] = load(p) if os.path.exists(p) else None
    v = Verdict("write-layer EXPLORE (Brain sleep_rule=kv, 1.5B, life_weekly DEV, s42+s102)")
    v.disabled("gradient sleep in the W lives", why="arm W replaces it (sleep_rule='kv'); the default lives keep it")
    v.require("all four lives present (D/W x s42/s102)", all(x is not None for x in L.values()))
    if not all(x is not None for x in L.values()):
        res = {"verdict": "UNDEFINED", "missing": [f"{k}_s{s}" for (k, s), x in L.items() if x is None]}
        res["verdict_record"] = v.decide(go=False)
        return res
    commits = {x["provenance"].get("code_commit") for x in L.values()}
    v.require("one code commit across the four lives", len(commits) == 1 and None not in commits)
    for (k, s), r in L.items():
        tag = f"{k} s{s}"
        v.require(f"{tag}: 1.5B on cuda, split dev, seed {s}",
                  "1.5b" in str(r.get("model")) and r.get("device") == "cuda" and r.get("split") == "dev"
                  and r.get("seed") == s)
        v.require(f"{tag}: held-out KL read after both nights", kl(r, 1) is not None and kl(r, 2) is not None)
        v.require(f"{tag}: no probe turn stored an episode",
                  all(not a.get("dropped_probe_episodes") for a in r["arms"].values()))
        bk = r.get("brain_kw", {})
        if k == "W":
            v.knob(f"{tag}: sleep_rule", "kv", bk.get("sleep_rule"))
            v.knob(f"{tag}: adapter_rank", RANK, bk.get("adapter_rank"))
            ws = writes(r)
            v.require(f"{tag}: a write record on both nights", len(ws) == 2 and all(w is not None for w in ws))
            for i, w in enumerate(ws, 1):
                v.require(f"{tag} night {i}: write engaged (changed, 0 backward, grad-free, layers {LAYERS})",
                          engaged_write(w))
                if w is not None:
                    v.knob(f"{tag} night {i}: max_iters applied", MAX_ITERS, w.get("max_iters"))
            if ws and ws[0] is not None:
                b, a = ws[0].get("value_norm_before", {}), ws[0].get("value_norm_after", {})
                v.reaches(f"{tag}: night 1 moves the plastic layer", sum(b.values()) if b else None,
                          sum(a.values()) if a else None)
            v.require(f"{tag}: the write alters replies (>= {REPLY_DIFF_MIN} rows differ intact vs adapters-off)",
                      reply_diff(r) >= REPLY_DIFF_MIN)
        else:
            v.require(f"{tag}: the default stack, gradient sleep (no sleep_rule)", bk.get("sleep_rule") is None)
            ri, rb = S(r, "intact")["R"], S(r, "both-off")["R"]   # life_weekly.gate_seed (A4), recomputed
            v.require(f"{tag}: the baseline life is valid (A4 gate: intact >= both-off + 3 and >= 3 x max(both-off, 1))",
                      ri >= rb + 3 and ri >= 3 * max(rb, 1))
    per = {}
    for s in SEEDS:
        D, W = L[("D", s)], L[("W", s)]
        per[s] = {"kl_D": kl(D, 2), "kl_W": kl(W, 2), "kl_D_n1": kl(D, 1), "kl_W_n1": kl(W, 1),
                  "nll_W": lg(W, 2).get("nll_on"), "nll_D": lg(D, 2).get("nll_on"), "nll_base": lg(D, 2).get("nll_off"),
                  "W_hoff_R": S(W, "hippocampus-off")["R"], "D_hoff_R": S(D, "hippocampus-off")["R"],
                  "noW_hoff_R": S(D, "both-off")["R"], "W_bothoff_R": S(W, "both-off")["R"],
                  "W_R": S(W, "intact")["R"], "D_R": S(D, "intact")["R"], "aoff_R": S(D, "adapters-off")["R"],
                  "W_update": S(W, "intact")["update"], "D_update": S(D, "intact")["update"],
                  "aoff_update": S(D, "adapters-off")["update"],
                  "W_refuse": refusals(W, "intact"), "D_refuse": refusals(D, "intact"),
                  "aoff_refuse": refusals(D, "adapters-off"),
                  "W_leak": S(W, "intact")["never_told_leak"], "aoff_leak": S(D, "adapters-off")["never_told_leak"],
                  "D_leak": S(D, "intact")["never_told_leak"], "W_E": S(W, "intact")["E"], "D_E": S(D, "intact")["E"],
                  "reply_diff_W": reply_diff(W),
                  "tell_top1_frac": [w.get("tell_top1_frac") for w in writes(W) if w],
                  "night_s_W": [n.get("seconds") for n in W["nights"]], "night_s_D": [n.get("seconds") for n in D["nights"]]}
    P = lambda k: sum(per[s][k] for s in SEEDS)
    bars = {
        "B1_language": all(per[s]["kl_W"] is not None and per[s]["kl_D"] is not None
                           and per[s]["kl_W"] <= KL_RATIO * per[s]["kl_D"] and per[s]["kl_W"] <= KL_ABS for s in SEEDS),
        "B2_told_facts_cortex": P("W_hoff_R") >= P("noW_hoff_R") + R_PLUS,
        "B3_updates": P("W_update") >= P("D_update"),
        "B4_refusals": P("W_refuse") <= REFUSE_MAX,
        "B5_never_told_leaks": P("W_leak") <= P("aoff_leak") + LEAK_PLUS,
    }
    report = {   # report only (plan section 4): the literal intact-probe R reading and the gradient's own numbers
        "R_literal_intact_W_vs_aoff_plus7": P("W_R") >= P("aoff_R") + R_PLUS,
        "pooled": {k: P(k) for k in ("W_hoff_R", "D_hoff_R", "noW_hoff_R", "W_R", "D_R", "aoff_R", "W_update",
                                     "D_update", "aoff_update", "W_refuse", "D_refuse", "aoff_refuse", "W_leak",
                                     "aoff_leak", "D_leak", "W_E", "D_E")},
        "D_would_pass_B2": P("D_hoff_R") >= P("noW_hoff_R") + R_PLUS,
        "killed_top1": all(max(per[s]["tell_top1_frac"] or [0.0]) < TOP1_KILL for s in SEEDS)}
    go = all(bars.values())
    if go:
        label = "PASS"
    elif not bars["B1_language"]:
        label = "FAIL-LANGUAGE"
    elif not bars["B2_told_facts_cortex"]:
        label = "FAIL-LEARN" + ("-KILLED" if report["killed_top1"] else "")
    else:
        label = "FAIL-OTHER"
    rec = v.decide(go=go)
    return {"verdict": label if rec["status"] != "UNDEFINED" else "UNDEFINED", "bars": bars, "report": report,
            "per_seed": per, "verdict_record": rec, "preconditions": rec["preconditions"]}


def gate2(path):
    """Stage 2 (the 15-night W life) may start only after a stage-1 PASS. Exit 0 = PASS on file, 1 = anything else."""
    try:
        v = load(path).get("verdict")
    except (OSError, ValueError):
        v = None
    print(f"stage-1 verdict: {v}")
    return 0 if v == "PASS" else 1


KL15_GROWTH = 2.0   # stage 2: night-15 KL <= 2 x night 1 (the 12-14 language-guard bar the gradient life failed, 12.8-17.2x)
KL15_ABS = 0.5      # stage 2: ... and <= 0.5 nats (about a quarter of the gradient life's night-15 KL 2.10-2.41)


def read15(paths):
    """Stage 2 language reading of 15-night W lives (life.py JSONs, trunk nights): KL growth and engagement per night."""
    out, ok = {}, True
    for p in paths:
        r = load(p)
        ns = [n for n in r.get("nights", []) if n.get("line", "trunk") == "trunk"]
        kls = [(n.get("lang_guard") or {}).get("kl") for n in ns]
        eng = [engaged_write(n.get("write")) for n in ns]
        good = (len(ns) == 15 and None not in kls and all(eng)
                and kls[-1] <= KL15_GROWTH * max(kls[0], 1e-12) and kls[-1] <= KL15_ABS)
        ok = ok and good
        out[p] = {"nights": len(ns), "kl": kls, "engaged": eng, "pass": good,
                  "seconds": [n.get("seconds") for n in ns]}
    print(json.dumps({"stage2_language_pass": ok, "lives": out}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "gate2":
        sys.exit(gate2(sys.argv[2]))
    if len(sys.argv) >= 3 and sys.argv[1] == "read15":
        sys.exit(read15(sys.argv[2:]))
    if len(sys.argv) == 3 and sys.argv[1] == "smoke":
        sys.exit(smoke(sys.argv[2]))
    if len(sys.argv) == 3 and sys.argv[1] == "read":
        res = read(sys.argv[2])
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wl_verdict.json")
        with open(out, "w") as fh:
            json.dump(res, fh, indent=1)
        print(json.dumps({k: res.get(k) for k in ("verdict", "bars", "report")}, indent=1))
        print("wrote", out)
        sys.exit(0)
    sys.exit("usage: wl_eval.py smoke W_s42.json | read DIR | gate2 wl_verdict.json | read15 W15_s42.json ...")
