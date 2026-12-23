"""Reads results/smoke/*.json and prints a green/red table for the S1 checks of SPEC section 8."""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results", "smoke")
base = json.load(open(os.path.join(HERE, "..", "_scratch_gs", "baselines", "tfm_small.json")))
b1 = [c for c in base["checkpoints"] if c["tokens"] == 1_000_000][0]["heldout"]
out, ok = [], True


def chk(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    out.append(("PASS " if cond else "FAIL ") + name + " " + str(detail))


def ld(n):
    p = os.path.join(R, n)
    return json.load(open(p)) if os.path.exists(p) else None


a = ld("A0_r0_1M.json")
if a:
    d = a["checkpoints"][-1]["heldout_live"] - b1
    chk("A0 r=0 vs tfm_small 1M held-out |delta|<=0.003", abs(d) <= 0.003, "%.5f" % d)
else:
    chk("A0_r0 present", False)
tf_spm = base.get("secs_per_Mtok") or base["train_secs"] / (base["tokens_streamed"] / 1e6)
for n in ("A0_1M", "A1_1M", "A4_1M", "A1sleep_1M", "A2_1M"):
    d = ld(n + ".json")
    if not d:
        chk(n + " present", False); continue
    c = d["checkpoints"][-1]
    chk(n + " no NaN", not d.get("nan") and all(v == v for k, v in c.items() if isinstance(v, float)))
    errs = [k for k in c if k.endswith("_error")] + [k for k in c.get("battery", {}) if k.endswith("_error")]
    chk(n + " no lives errors", not errs, errs)
    chk(n + " battery schema", "battery" in c and all(k in c["battery"]["main"] for k in
        ("recall_acc_16", "twin_both_16", "new_rate_16", "abstain_bal", "abstain_auroc", "composite_C", "hit_at_m")))
    chk(n + " VRAM<=20GB", d.get("peak_vram_gb", 0) <= 20, d.get("peak_vram_gb"))
    chk(n + " has heldout live+empty+control", all(k in c for k in ("heldout_live", "heldout_empty", "control_live")))
    if n == "A1_1M":
        chk("A1 s/Mtok <= 2.5x tfm_small", d["secs_per_Mtok"] <= 2.5 * tf_spm, "%.1f vs %.1f" % (d["secs_per_Mtok"], tf_spm))
        chk("A1 has hit@m, null_mass, |O_r|", "hit_at_m" in c["battery"]["main"] and "null_mass_told" in c["battery"]["main"] and "Or_abs" in c)
        chk("A1 capacity+drift present", all(k in c["battery"] for k in ("cap_16", "cap_256", "cap_1024")) and "drift" in c)
    if n == "A1sleep_1M":
        chk("sleep life ran", "sleep" in c, c.get("sleep"))
for n in ("A5", "A6", "A7"):
    d = ld(n + "_1M.json")
    chk(n + " ran", bool(d) and "battery" in d["checkpoints"][0])
print("\n".join(out)); print("GREEN" if ok else "RED")
sys.exit(0 if ok else 1)
