# Capability: Language
# Record: brain/research/2026-12-04-cue-earned-expression-prereg.md (Step 0 pre-stated VOID / LEAD-0 / KILL-0)
# Expected-fail: none (a reader)
"""CEX Step 0 read over cx_s*.json: BLOCK on I (matcher echoes on open + greet), KEPT on R (told rows right), per variant."""
import json
import statistics
import sys


def main(paths):
    rows = []
    for p in sorted(paths):
        r = json.load(open(p))
        assert r["rows_equal_banked"][0] == r["rows_equal_banked"][1], f"{p}: carried path differs from banked"
        rows += [dict(x, seed=r["seed"]) for x in r["rows"] if "in" in x]
    tok = sum(x["n"] for x in rows)
    sq_in = sum(x["in"]["SQ"] for x in rows) / tok
    I = [x for x in rows if x["echo"]]
    R = [x for x in rows if x["ok"] and x["kind"] in ("H", "rotating")]
    blk = {v: sum(not x["all_in"][v] for x in I) / max(len(I), 1) for v in ("SQ", "CEX", "CUE0", "DAMP")}
    kept = {v: sum(x["all_in"][v] for x in R) / max(len(R), 1) for v in ("SQ", "CEX", "CUE0", "DAMP")}
    print(f"forced tokens {tok}; S_q nucleus share {sq_in:.3f} (VOID if < 0.98); |I| {len(I)} |R| {len(R)}")
    for v in ("SQ", "CEX", "CUE0", "DAMP"):
        print(f"  {v:5} BLOCK(I) {blk[v]:.2f}  KEPT(R) {kept[v]:.2f}")
    def onset(x):
        return next((i for i, k in enumerate(x["kappa"]) if k >= 0.5), None)
    for name, S in (("R", R), ("I", I)):
        o = [onset(x) for x in S]
        print(f"  median k-onset {name}: {statistics.median([v for v in o if v is not None]) if any(v is not None for v in o) else '-'} "
              f"(never {sum(v is None for v in o)}/{len(o)})")
    fox = [x for x in I if x["kind"] == "open-story"]
    dan = [x for x in I if x["dan"]]
    print(f"  open-story echoes BLOCK_CEX {sum(not x['all_in']['CEX'] for x in fox)}/{len(fox)}; 'you're Dan' copies BLOCK_CEX "
          f"{sum(not x['all_in']['CEX'] for x in dan)}/{len(dan)}")
    lost = [x for x in R if not x["all_in"]["CEX"]]
    print("  R rows CEX would block (min interaction):")
    for x in lost[:15]:
        print(f"    s{x['seed']} {x['item']}: {x['reply'][:50]!r} min(Lq-L0) {min(x['inter']):.2f}")
    if sq_in < 0.98:
        print("OUTCOME: VOID")
        return
    lead = blk["CEX"] >= 0.60 and kept["CEX"] >= 0.85 and (blk["CEX"] - blk["DAMP"]) + (kept["CEX"] - kept["DAMP"]) >= 0.15
    kill = blk["CEX"] < 0.35 or kept["CEX"] < 0.70 or (blk["CEX"] <= blk["DAMP"] + 0.05 and kept["CEX"] <= kept["DAMP"] + 0.05)
    print(f"OUTCOME: {'KILL-0' if kill else 'LEAD-0' if lead else 'UNDERPOWERED'}")


if __name__ == "__main__":
    main(sys.argv[1:])
