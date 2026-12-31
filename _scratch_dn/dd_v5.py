"""Run the V5 floor on the dd bundle with the unchanged uu_score (CPU, no new judging). The scorer looks for arm == 'both-off';
dd_bundle prefixed the arms, so this writes DERIVED keys (git-ignored dir; original key, judge files and every gate untouched):
 all  = 'DD:both-off' renamed 'both-off' (DV:both-off wrote the same replies, so one copy is used); every other arm unchanged.
 DD/DV = only that system's arms, prefix stripped (scorer's standard per-arm table and memory contribution).
Then broken rates / paired differences with 95% CIs (wider of probe-level and life-clustered, as dd_bars.py), and D both-off UU from
the d3b bundle's own judges (same D result files; report only, not part of the dd gate).
usage (worktree root): PYTHONPATH=. python3 _scratch_dn/dd_v5.py > _scratch_dn/score/dd_uu_score_v5.out"""
import contextlib, copy, io, json, random

from brain.eval import uu_score as S

KEY, TMP = "_scratch_data/lives/uu/keys/dd.key.json", "_scratch_data/lives/uu/keys/"
J = [f"_scratch_dn/judge_dd/judge{i}.json" for i in (1, 2, 3)]


def derive(rename):
    """rename(arm) -> new name or None (drop). Calibration items are kept as they are."""
    k = copy.deepcopy(json.load(open(KEY)))
    for m in k["items"].values():
        if m["calib"]:
            continue
        for j, lab in m["labels"].items():
            new = {c: [rename(a) for a in S._arms(g) if rename(a)] for c, g in lab.items()}
            m["labels"][j] = {c: g for c, g in new.items() if g}
        m["pre_broken"] = [rename(a) for a in m.get("pre_broken", []) if rename(a)]
    return k


def run(tag, rename):
    path = f"{TMP}dd_v5_{tag}.key.json"
    json.dump(derive(rename), open(path, "w"))
    out = f"{TMP}dd_v5_{tag}.score.json"
    print(f"\n######## derived key: {tag} ########")
    S.main(["--key", path, "--j1", J[0], "--j2", J[1], "--j3", J[2], "--v2", "_scratch_uu/v2_cue_audit_dev.json", "--json", out])
    return json.load(open(out))


d = run("all", lambda a: "both-off" if a == "DD:both-off" else a)
for s in ("DD", "DV"):
    run(s, lambda a, s=s: a.split(":", 1)[1] if a.startswith(s + ":") else None)

rows = [r for r in d["rows"] if not r["calib"] and not r["dropped"] and r["type"] in ("uu", "control")]
by = {}
for r in rows:
    by.setdefault((r["life"], r["cp"], r["qid"]), {})["DD:both-off" if r["arm"] == "both-off" else r["arm"]] = r["final"]["broken"]
LIVES = sorted({k[0] for k in by})
mean = lambda v: sum(v) / len(v)


def ci(vals, n=2000):
    """vals {(life, cp, qid): x} -> (point, lo, hi)."""
    ks, out = list(vals), []
    for clu in (False, True):
        rng, vs = random.Random(0), []
        for _ in range(n):
            K = [k for l in [rng.choice(LIVES) for _ in LIVES] for k in ks if k[0] == l] if clu else [rng.choice(ks) for _ in ks]
            vs.append(mean([vals[k] for k in K]))
        vs.sort()
        out.append((vs[int(.025 * n)], vs[int(.975 * n) - 1]))
    lo, hi = max(out, key=lambda x: x[1] - x[0])
    return mean([vals[k] for k in ks]), lo, hi


print("\n######## broken rate, split dev (uu + control, V3-dropped out; gates of the 'all' run) ########")
for a in ("DD:intact", "DD:hippocampus-off", "DD:both-off", "DV:intact", "DV:hippocampus-off", "D:intact", "D:hippocampus-off"):
    p, lo, hi = ci({k: v[a] for k, v in by.items() if a in v})
    print(f"{a}: {p:.3f} [{lo:.3f}, {hi:.3f}] (n {sum(a in v for v in by.values())})")
for a, b in (("DD:hippocampus-off", "D:hippocampus-off"), ("DD:intact", "D:intact"), ("DD:intact", "DV:intact"),
             ("DD:hippocampus-off", "DV:hippocampus-off")):
    v = {k: x[a] - x[b] for k, x in by.items() if a in x and b in x}
    p, lo, hi = ci(v)
    print(f"{a} - {b}: {p:+.3f} [{lo:+.3f}, {hi:+.3f}] (n {len(v)})")

t = json.load(open("_scratch_tu/d3b_score.json"))["rows"]
x = [r["final"]["uu"] / 2 for r in t if not r["calib"] and r["arm"] == "D:both-off" and r["type"] == "uu" and r["seed"] == 42
     and not r["dropped"] and r["final"]["uu"] is not None]
print(f"\nD both-off UU, d3b bundle judges, seed 42 (report only, not the dd gate): {mean(x):.3f} (n {len(x)})")
