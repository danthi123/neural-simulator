"""CS state-retention read (_scratch_cs/BARS.md, report only). For every uu probe row of a life_long run: days and tokens (read into
the carried state) between the last (and first) telling of any target fact and the checkpoint, from the trunk's per-turn engagement
records (lived rows' carry_state.tokens = tokens before that turn; the probe row's carry_state.tokens = the carried state at the cp).
A reset run (no carry_state) gets days only. Joins judged scores when --scores maps "<life>|<cp>|<arm>|<pid>" -> uu (0..2).

    python _scratch_cs/retention.py _scratch_cs/res/RC_L-dev-0*_s42.json [--scores s.json] [--json out.json]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain.eval import life_long as LL  # noqa: E402

LIVES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_scratch_data", "lives")
DAY_BINS = (("0-1", 0, 1), ("2-6", 2, 6), ("7+", 7, 10 ** 6))


def rows_of(res: dict) -> list:
    L = LL.load_life(os.path.join(LIVES, f"{res['life_id']}.json"))
    facts, tix = LL._facts(L), LL._turn_index(L)
    tok_at = {r["tid"]: (r.get("carry_state") or {}).get("tokens") for d in res["lived"] for r in d["rows"]}
    out = []
    for cp, rec in res["cp"].items():
        cp = int(cp)
        for arm, v in rec.get("uu", {}).items():
            for r in v["rows"]:
                m = r["meta"]
                if m["ptype"] != "uu":
                    continue
                tell = [(d, t["turn"]) for f in m["facts"] if f in facts for t in facts[f]["told"]
                        if t["turn"] in tix and (d := tix[t["turn"]][0]) <= cp]
                if not tell:
                    continue
                last, first = max(tell), min(tell)
                cs = r.get("carry_state") or {}
                tcp = cs.get("tokens")
                row = {"life": res["life_id"], "cp": cp, "arm": arm, "pid": r["qid"], "source": cs.get("source"),
                       "days_last": cp - last[0], "days_first": cp - first[0], "tokens_cp": tcp,
                       "tokens_last": None if tcp is None or tok_at.get(last[1]) is None else tcp - tok_at[last[1]],
                       "tokens_first": None if tcp is None or tok_at.get(first[1]) is None else tcp - tok_at[first[1]],
                       "target_hit": r.get("target_hit")}
                out.append(row)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--scores", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    sc = json.load(open(a.scores)) if a.scores else {}
    rows = []
    for p in a.results:
        res = json.load(open(p))
        tag = os.path.basename(p).split("_")[0]
        for r in rows_of(res):
            r["run"] = tag
            r["uu"] = sc.get(f"{r['life']}|{r['cp']}|{tag}:{r['arm']}|{r['pid']}")
            rows.append(r)
    for run in sorted({r["run"] for r in rows}):
        for arm in sorted({r["arm"] for r in rows if r["run"] == run}):
            rr = [r for r in rows if r["run"] == run and r["arm"] == arm]
            cells = []
            for name, lo, hi in DAY_BINS:
                b = [r for r in rr if lo <= r["days_last"] <= hi]
                u = [r["uu"] for r in b if r["uu"] is not None]
                hit = sum(1 for r in b if r["target_hit"])
                cells.append(f"{name}: n {len(b)}, hit {hit}" + (f", UU {sum(u) / len(u) / 2:.3f}" if u else ""))
            tk = sorted(r["tokens_last"] for r in rr if r["tokens_last"] is not None)
            tks = f"; tokens since last telling median {tk[len(tk) // 2]} (min {tk[0]}, max {tk[-1]})" if tk else ""
            print(f"{run} {arm}: " + " | ".join(cells) + tks)
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
