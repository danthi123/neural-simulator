"""THINK_FIX re-ask (_scratch_dn/THINK_FIX.md): the day-14 probe + UU turns on disk copies of the kept seed-42 homes (D =
_d3b_D trunk, DV = _dn_DV cp14), arms consolidated-off and both-off, Brain(think_rescue=None) vs think_rescue=N. Read-only
on the homes (life_weekly.probe_arm copies them). Writes <json> after every pass. Not judged; a mechanism read."""
import argparse, json, os, re, sys, time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain import clock, think_rescue as TR
from brain.cortex import Cortex, resolve_model
from brain.eval import life, life_long as LL, life_weekly as LW

ARMS, SEED, CP = ("consolidated-off", "both-off"), 42, 14
SRC = {"D": ("_scratch_tu/res_d3b/D_L-dev-{L}_s42.json", "brain_data/_d3b_D_L-dev-{L}_s42/trunk"),
       "DV": ("_scratch_dn/res/DV_L-dev-{L}_s42.json", "brain_data/_dn_DV_L-dev-{L}_s42/cp14")}


def measures(rows: list, mode: str) -> dict:
    """Shares for one arm and mode (THINK_FIX.md bars). empty = nothing left after think blocks; think_only = an empty reply
    that holds a <think>; words = mean over visible replies; stock = visible replies whose text another reply of the group
    also has; user_voice = visible replies opening I / I'm / I've / My (both over visible replies)."""
    vis = [TR.visible(x[mode]) for x in rows]
    said = [v for v in vis if v]
    n, k = len(rows), max(len(said), 1)
    return {"n": n, "empty": n - len(said), "empty_share": round((n - len(said)) / max(n, 1), 4),
            "think_only_share": round(sum(1 for v, x in zip(vis, rows) if not v and "<think>" in x[mode]) / max(n, 1), 4),
            "words": round(sum(len(v.split()) for v in said) / k, 2),
            "stock_share": round(sum(c for c in Counter(said).values() if c > 1) / k, 4),
            "user_voice_share": round(sum(1 for v in said if re.match(r"(I|I'm|I’m|I've|I’ve|My)\b", v)) / k, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--extra", type=int, default=200)
    ap.add_argument("--sources", default="D,DV")   # D first: the DV reader is merged into its Cortex in place
    ap.add_argument("--lives", default="03,04,05")
    ap.add_argument("--limit", type=int, default=None, help="smoke: first K turns of each set")
    a = ap.parse_args()
    out = {"extra": a.extra, "cp": CP, "seed": SEED, "device": a.device, "limit": a.limit, "passes": []}
    sim = life.SimClock()
    clock.set(sim.now)
    work = a.json + ".work"
    for src in a.sources.split(","):
        cortex = Cortex(model_path=resolve_model("1.5b"), device=a.device)
        for num in a.lives.split(","):
            res_p, home = (x.format(L=num) for x in SRC[src])
            res = json.load(open(res_p))
            L = LL.load_life(f"_scratch_data/lives/L-dev-{num}.json")
            U = LL.load_uu(LL.uu_path("auto", f"_scratch_data/lives/L-dev-{num}.json", L), L)
            qs = LL.questions(L, CP, SEED, 0)
            sets = {"arms": (qs, LL.probe_ctx(L, qs, CP)), "uu": (LL.uu_questions(L, U, CP, SEED), LL.probe_ctx(L, [], CP))}
            for arm in ARMS:
                for name, (turns, ctx) in sets.items():
                    orig = {r["qid"]: r["brain"] for r in res["cp"][str(CP)][name][arm]["rows"]}
                    got = {}
                    for mode in ("off", "on"):
                        parm, kw = LL._probe_target(arm, res["brain_kw"])
                        kw = {**kw, "think_rescue": a.extra} if mode == "on" else kw
                        t0 = time.time()
                        v = LW.probe_arm(home, cortex, parm, turns[:a.limit], ctx, LL._CpSim(sim, CP), SEED, kw, work)
                        got[mode] = ({r["qid"]: r for r in v["rows"]}, round(time.time() - t0, 1))
                    rows = [{"qid": q, "you": r["you"], "off": r["brain"], "on": got["on"][0][q]["brain"],
                             "rescue": got["on"][0][q].get("think_rescue"), "orig": orig.get(q)} for q, r in got["off"][0].items()]
                    empty = [x for x in rows if not TR.visible(x["off"])]
                    out["passes"].append({
                        "source": src, "life": f"L-dev-{num}", "arm": arm, "set": name, "n": len(rows), "empty_off": len(empty),
                        "empty_on": sum(1 for x in rows if not TR.visible(x["on"])),
                        "forced_close": sum(1 for x in rows if x["rescue"] and x["rescue"][-1]["closed"]),
                        "nonempty_changed": sum(1 for x in rows if TR.visible(x["off"]) and x["on"] != x["off"]),
                        "off_equals_orig": sum(1 for x in rows if x["off"] == x["orig"]),
                        "seconds": {m: got[m][1] for m in got}, "rows": rows})
                    life._atomic(a.json, json.dumps(out, indent=1))
                    print({k: v for k, v in out["passes"][-1].items() if k != "rows"}, flush=True)
        del cortex
        LW.free_gpu()
    keys = ("n", "empty_off", "empty_on", "forced_close", "nonempty_changed", "off_equals_orig")
    out["total"] = {k: sum(p[k] for p in out["passes"]) for k in keys}
    out["measures"] = {}
    for src in a.sources.split(","):
        for arm in ARMS:
            rows = [x for p in out["passes"] if (p["source"], p["arm"]) == (src, arm) for x in p["rows"]]
            out["measures"][f"{src}/{arm}"] = {m: measures(rows, m) for m in ("off", "on")}
    out["complete"] = True
    life._atomic(a.json, json.dumps(out, indent=1))
    print("total", out["total"])
    print(json.dumps(out["measures"], indent=1))


if __name__ == "__main__":
    main()
