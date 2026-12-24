"""B0 gate for round 2 (REMEDY section 4 step 3). Numbers come from results_r2/*.json only.
Writes results_r2/r2_B0_s<seed>.json; exit 0 = (a),(b),(e) hold (store arms may run), exit 1 = stop."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import report
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
res = os.path.join(HERE, "results_r2")
a0, a6 = report.load(res, "A0", seed), report.load(res, "A6", seed)
g = lambda d, k: report.m(d, k)
it = {"a": g(a0, "recall_acc_0"), "b": {k: g(a0, "recall_acc_%d" % k) for k in (2, 16, 128, 384)},
      "c": [g(a6, "recall_acc_16"), g(a6, "recall_acc_128")], "d": g(a0, "abstain_auroc"), "e": report.top(a0, "heldout_live")}
ok = {"a": it["a"] is not None and it["a"] >= 0.40, "b": all(v is not None and v <= 0.10 for v in it["b"].values()),
      "c": all(v is not None and v >= 0.60 for v in it["c"]), "d": it["d"] is not None and 0.40 <= it["d"] <= 0.65,
      "e": it["e"] is not None and it["e"] <= report.BASE_GUARD}
out = {"seed": seed, "values": it, "holds": ok, "failing": [k for k, v in ok.items() if not v], "bar_e": report.BASE_GUARD,
       "B0_pass": all(ok.values()), "continue_store_arms": ok["a"] and ok["b"] and ok["e"]}
json.dump(out, open(os.path.join(res, "r2_B0_s%d.json" % seed), "w"), indent=1)
print(json.dumps(out))
sys.exit(0 if out["continue_store_arms"] else 1)
