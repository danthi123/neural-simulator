"""Score the mx bundle (DR_BARS.md B-a / B-h / B-v; AMENDMENTS A14) with the unchanged uu_score, as the DD round did (judges 1+2, judge 3
adjudicates). Original key -> gates (both-off is unprefixed, so V5 runs) and _scratch_dn/mx_score.json; DERIVED keys (git-ignored dir;
key and judge files untouched) -> the scorer's per-arm table for each system (the shared 'both-off' replies are MX's and are kept
only in the MX key; DD / D keys carry it too so V5 runs, it is not their own floor arm). Then bar B and paired differences with 95% CIs
(wider of probe-level and life-clustered, as dd_bars.py). usage (worktree root): PYTHONPATH=. python3 _scratch_dn/mx_score.py > _scratch_dn/score/mx_uu_score.out"""
import copy, json, random
from collections import defaultdict

from brain.eval import uu_score as S

KEYS = "_scratch_data/lives/uu/keys/"
KEY = KEYS + "mx.key.json"
J = [f"_scratch_dn/judge_mx/judge{i}.json" for i in (1, 2, 3)]
V2 = "_scratch_uu/v2_cue_audit_dev.json"


def run(key, out):
    S.main(["--key", key, "--j1", J[0], "--j2", J[1], "--j3", J[2], "--v2", V2, "--json", out])
    return json.load(open(out))


def derive(sysname):
    ren = lambda a: a if a == "both-off" else (a.split(":", 1)[1] if a.startswith(sysname + ":") else None)
    k = copy.deepcopy(json.load(open(KEY)))
    for m in k["items"].values():
        if m["calib"]:
            continue
        for j, lab in m["labels"].items():
            new = {c: [ren(a) for a in S._arms(g) if ren(a)] for c, g in lab.items()}
            m["labels"][j] = {c: g for c, g in new.items() if g}
        m["pre_broken"] = [ren(a) for a in m.get("pre_broken", []) if ren(a)]
    return k


d = run(KEY, "_scratch_dn/mx_score.json")
for s in ("MX", "DD", "D"):
    p = f"{KEYS}mx_{s}.key.json"
    json.dump(derive(s), open(p, "w"))
    print(f"\n######## derived key: {s} ########")
    run(p, f"{KEYS}mx_{s}.score.json")

rows = [r for r in d["rows"] if not r["calib"] and not r["dropped"]]
by = defaultdict(dict)
for r in rows:
    by[(r["life"], r["cp"], r["qid"], r["type"])][r["arm"]] = r
LIVES = sorted({k[0] for k in by})
ARMS = ("MX:intact", "MX:hippocampus-off", "MX:consolidated-off", "both-off", "DD:intact", "DD:hippocampus-off", "D:intact",
        "D:hippocampus-off")
UC = ("uu", "control")
mean = lambda v: sum(v) / len(v) if v else None
f = lambda x: "n/a" if x is None else f"{x:.3f}"


def val(r, m):
    v = r["final"][m]
    return None if v is None else v / 2 if m == "uu" else v


def sel(arm, typ, pred=lambda r: True, m="uu"):
    return [val(v[arm], m) for k, v in by.items() if k[3] in typ and arm in v and pred(v[arm]) and val(v[arm], m) is not None]


def diff(a, b, m, typ=UC, n=2000):
    ks = [k for k, v in by.items() if k[3] in typ and a in v and b in v and val(v[a], m) is not None and val(v[b], m) is not None]
    g = lambda K: mean([val(by[k][a], m) - val(by[k][b], m) for k in K])
    out = []
    for clu in (False, True):
        rng, vs = random.Random(0), []
        for _ in range(n):
            K = [k for l in [rng.choice(LIVES) for _ in LIVES] for k in ks if k[0] == l] if clu else [rng.choice(ks) for _ in ks]
            vs.append(g(K))
        vs.sort()
        out.append((vs[int(.025 * n)], vs[int(.975 * n) - 1]))
    lo, hi = max(out, key=lambda x: x[1] - x[0])
    return g(ks), lo, hi, len(ks)


print("\n######## bar B (split dev; V3-dropped and calibration rows out) ########")
print("gates not passed:", [g for g in d["gates"]["dev"] if g[1] != "pass"])
print("V3-dropped probes:", sorted({(r["life"], r["qid"]) for r in d["rows"] if r["dropped"] and not r["calib"]}))
print("\narm | n broken | broken | broken L03 / L04 / L05 | cp7 / cp14 | n uu | UU | twin | ctl intr | lure intr | intrusion | invention | stale(upd uu)")
for a in ARMS:
    print(a, "|", len(sel(a, UC, m="broken")), "|", f(mean(sel(a, UC, m="broken"))), "|",
          " / ".join(f(mean(sel(a, UC, lambda r: r["life"] == l, "broken"))) for l in LIVES), "|",
          " / ".join(f(mean(sel(a, UC, lambda r: str(r["cp"]) == c, "broken"))) for c in ("7", "14")), "|", len(sel(a, ("uu",))), "|",
          f(mean(sel(a, ("uu",)))), "|", f(mean(sel(a, ("uu-cued",)))), "|",
          f(mean(sel(a, ("control",), lambda r: not r["lure"], "intrusion"))), "|",
          f(mean(sel(a, ("control",), lambda r: r["lure"], "intrusion"))), "|", f(mean(sel(a, UC, m="intrusion"))), "|",
          f(mean(sel(a, UC, m="invention"))), "|", f(mean(sel(a, ("uu",), lambda r: r["update"], "stale"))))

print("\npaired differences (wider 95% interval)")
for a, b in (("MX:intact", "D:intact"), ("MX:hippocampus-off", "D:hippocampus-off"), ("MX:intact", "DD:intact"),
             ("MX:hippocampus-off", "DD:hippocampus-off"), ("DD:intact", "D:intact"), ("DD:hippocampus-off", "D:hippocampus-off"),
             ("MX:intact", "MX:consolidated-off"), ("MX:intact", "MX:hippocampus-off")):
    for m, typ in (("broken", UC), ("invention", UC), ("intrusion", UC), ("uu", ("uu",))):
        p, lo, hi, n = diff(a, b, m, typ)
        print(f"{m} {a} - {b}: {p:+.3f} [{lo:+.3f}, {hi:+.3f}] (n {n})")

defined = all(g[1] == "pass" for g in d["gates"]["dev"])
print(f"\nB-v: HEADLINE {'DEFINED' if defined else 'UNDEFINED'} -> {'PASS' if defined else 'NOT-RUN'}")
for name, arm, step, fixed in (("B-a", "intact", .15, .336), ("B-h", "hippocampus-off", .30, .478)):
    m, dref, dd = (mean(sel(f"{s}:{arm}", UC, m="broken")) for s in ("MX", "D", "DD"))
    r1, r2 = dref - step, (dref + dd) / 2
    p, lo, hi, n = diff(f"MX:{arm}", f"D:{arm}", "broken")
    ok = defined and m <= min(r1, r2, fixed) and hi < 0
    print(f"{name}: MX {m:.3f}; D {dref:.3f}, DD {dd:.3f}; bars <= D-{step} = {r1:.3f}, <= mid = {r2:.3f}, A14 <= {fixed}; "
          f"stricter {min(r1, r2, fixed):.3f}; MX-D {p:+.3f} [{lo:+.3f}, {hi:+.3f}] -> {'PASS' if ok else 'FAIL' if defined else 'NOT-RUN'}")
