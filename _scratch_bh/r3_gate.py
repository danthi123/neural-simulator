"""Round-3 Step-0 gate: reads results_r3/step0_A0.json, picks the conj variant on the DEV life (best hit@8 at g=16,
fixed before the main life is read), writes results_r3/step0.json + step0.env (sourced by the run scripts).
Kill rule (task): a fix whose hit@8 does not beat chance by >= 3x at gap >= 16 on the main life is dead.
The stricter R3_DESIGN pass (hit8>=.5, hit1>=.25 at g16/g128, twin>=.70; F2: AUROC>=.8, mixture>=.25, s split) is reported too."""
import json, os, sys
H = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(H, "results_r3")
d = json.load(open(os.path.join(R, "step0_A0.json")))["variants"]
conj = [v for v in d if v.startswith("conj")]
dev = {v: d[v]["dev"].get("recall_g16", {}).get("hit8", 0.0) for v in conj}
best = max(conj, key=lambda v: dev[v]) if conj else None
out = {"dev_hit8_g16": dev, "chosen": best}
if best:
    m = d[best]["main"]
    g = lambda k, f: m.get("recall_g%d" % k, {}).get(f)
    loose = all((g(k, "hit8") or 0) >= 3 * (g(k, "chance_hit8") or 1) for k in (16, 128))
    tw = [m.get("twin_g%d" % k, {}).get("frac_margin_pos") for k in (16, 128)]
    strict_f1 = all((g(k, "hit8") or 0) >= 0.5 and (g(k, "hit1") or 0) >= 0.25 for k in (16, 128)) and all(t is not None and t >= 0.7 for t in tw)
    fam = m.get("familiarity", {}); sp = m.get("s_split_theta_dev", {}); mp = m.get("mixture_probe", {})
    strict_f2 = bool(fam and fam["auroc_told_vs_never"] >= 0.8 and mp.get("acc_cv", 0) >= 0.25 and sp and sp["s_told_median"] >= 0.5 and sp["s_never_median"] <= 0.2)
    out.update({"f1_loose": bool(loose), "f1_strict": bool(strict_f1), "f2_strict": strict_f2, "twin_frac": tw,
                "theta": d[best].get("theta_dev"), "kw": d[best]["kw"]})
    kw = dict(d[best]["kw"])
    open(os.path.join(R, "step0.env"), "w").write(
        "F1_RUN=%d\nF12_RUN=%d\nKW_CONJ='%s'\nKW_CONJ_REINST='%s'\n" % (
            int(loose), int(loose), json.dumps(kw), json.dumps({**kw, "theta": out["theta"]})))
else:
    open(os.path.join(R, "step0.env"), "w").write("F1_RUN=0\nF12_RUN=0\nKW_CONJ='{}'\nKW_CONJ_REINST='{}'\n")
json.dump(out, open(os.path.join(R, "step0.json"), "w"), indent=1)
print(json.dumps(out))
