"""Read the CPU smokes (_scratch_gs/late/smoke/*.json) and print the checks of task step 3/4:
- g1c3_usage vs c3: training losses (preq) and every eval/probe value IDENTICAL (byte-identical behaviour);
- ema_X vs X: preq identical (training untouched), raw_heldout == X's heldout, EMA heldout differs, probes identical.
Writes smoke/compare.json."""
import json
import os
import sys

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "smoke")


def ld(n):
    p = os.path.join(D, n + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def last(r):
    return r["checkpoints"][-1]


out = {}
for base, other, kind in (("c3", "g1c3_usage", "same"), ("c3", "ema_g1c3", "ema"), ("tfm_tiny", "ema_tfm_tiny", "ema"),
                          ("eprop_ref", "ema_eprop", "ema")):
    a, b = ld(base), ld(other)
    if a is None or b is None:
        out[other] = "missing"; continue
    pa, pb = [p["nll"] for p in a["preq"]], [p["nll"] for p in b["preq"]]
    ca, cb = last(a), last(b)
    r = {"preq_identical": pa == pb, "preq": pb, "probes_identical": ca["probes"] == cb["probes"],
         "heldout_base": ca["heldout"], "heldout_other": cb["heldout"]}
    if kind == "same":
        r["evals_identical"] = all(ca[k] == cb[k] for k in ("heldout", "control", "first1M"))
        r["usage"] = {k: v for k, v in cb.items() if k.startswith(("use_", "util_"))}
    else:
        r["raw_heldout"] = cb.get("raw_heldout")
        r["raw_equals_base"] = all(cb.get("raw_" + k) == ca[k] for k in ("heldout", "control", "first1M"))
        r["ema_differs_from_raw"] = cb["heldout"] != cb.get("raw_heldout")
        r["side"] = {k: v for k, v in cb.items() if k.startswith("heldout_ema_h")}
        r["ema_h_eff_tokens"] = cb.get("ema_h_eff_tokens")
    out[other] = r
rs = ld("resid")
if rs:
    c = last(rs)
    out["resid"] = {"preq": [p["nll"] for p in rs["preq"]], "heldout": c["heldout"], "control": c["control"],
                    "first1M": c["first1M"], "probes": c["probes"], "g": c.get("g"),
                    "usage": {k: v for k, v in c.items() if k.startswith(("use_", "util_"))}, "secs": rs["secs"]}
json.dump(out, open(os.path.join(D, "compare.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
