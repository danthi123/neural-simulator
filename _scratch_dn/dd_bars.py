"""DV-dedup bar B (DEDUP_BARS.md) and judged report numbers from _scratch_dn/dd_score.json (uu_score rows over dd_bundle arms).
Measures as dn2_table.py / dn2_extra.py (broken and invention over uu + control rows; V3-dropped and calibration rows out;
CI = the wider of probe-level and life-clustered 95% bootstrap). usage (worktree root): python3 _scratch_dn/dd_bars.py > _scratch_dn/dd_bars.out"""
import json, random, socket
from collections import defaultdict

d = json.load(open("_scratch_dn/dd_score.json"))
rows = [r for r in d["rows"] if not r["calib"] and not r["dropped"]]
by = defaultdict(dict)
for r in rows:
    by[(r["life"], r["cp"], r["qid"], r["type"])][r["arm"]] = r
LIVES = ("L-dev-03", "L-dev-04", "L-dev-05")
ARMS = ("DD:intact", "DD:hippocampus-off", "DD:consolidated-off", "DD:both-off", "DV:intact", "DV:hippocampus-off",
        "DV:consolidated-off", "DV:both-off", "D:intact", "D:hippocampus-off")
mean = lambda v: sum(v) / len(v) if v else None
f = lambda x: "n/a" if x is None else f"{x:.3f}"


def val(r, m):
    v = r["final"][m]
    return None if v is None else v / 2 if m == "uu" else v


def sel(arm, typ, pred=lambda r: True, m="uu"):
    return [val(v[arm], m) for k, v in by.items() if k[3] in typ and arm in v and pred(v[arm]) and val(v[arm], m) is not None]


print("host", socket.gethostname(), "| score host", d.get("host"), "| bundle host", d.get("bundle_host"))
print("gates not passed:", [g for g in d["gates"]["dev"] if g[1] != "pass"])
print("V3-dropped probes:", sorted({(r["life"], r["qid"]) for r in d["rows"] if r["dropped"] and not r["calib"]}))
print("\narm | n broken | broken | broken L03 / L04 / L05 | cp7 / cp14 | n uu | UU | twin | ctl intr | lure intr | invention | stale(upd uu)")
UC = ("uu", "control")
for a in ARMS:
    b = sel(a, UC, m="broken")
    print(a, "|", len(b), "|", f(mean(b)), "|", " / ".join(f(mean(sel(a, UC, lambda r: r["life"] == l, "broken"))) for l in LIVES),
          "|", " / ".join(f(mean(sel(a, UC, lambda r: str(r["cp"]) == c, "broken"))) for c in ("7", "14")),
          "|", len(sel(a, ("uu",))), "|", f(mean(sel(a, ("uu",)))), "|", f(mean(sel(a, ("uu-cued",)))),
          "|", f(mean(sel(a, ("control",), lambda r: not r["lure"], "intrusion"))),
          "|", f(mean(sel(a, ("control",), lambda r: r["lure"], "intrusion"))),
          "|", f(mean(sel(a, UC, m="invention"))),
          "|", f(mean(sel(a, ("uu",), lambda r: r["update"], "stale"))))


def diff(a, b, m, typ=UC, n=2000):
    ks = [k for k, v in by.items() if k[3] in typ and a in v and b in v and val(v[a], m) is not None and val(v[b], m) is not None]
    g = lambda K: mean([val(by[k][a], m) - val(by[k][b], m) for k in K])
    out = []
    for clu in (False, True):
        rng = random.Random(0)
        vs = []
        for _ in range(n):
            K = [k for l in [rng.choice(LIVES) for _ in LIVES] for k in ks if k[0] == l] if clu else [rng.choice(ks) for _ in ks]
            vs.append(g(K))
        vs.sort()
        out.append((vs[int(.025 * n)], vs[int(.975 * n) - 1]))
    lo, hi = max(out, key=lambda x: x[1] - x[0])
    return f"{g(ks):+.3f} [{lo:+.3f}, {hi:+.3f}] (n {len(ks)})"


print("\npaired differences (wider 95% interval)")
for a, b in (("DD:intact", "D:intact"), ("DD:hippocampus-off", "D:hippocampus-off"), ("DD:intact", "DV:intact"),
             ("DD:hippocampus-off", "DV:hippocampus-off")):
    for m in ("broken", "invention", "intrusion"):
        print(f"{m} {a} - {b}: {diff(a, b, m)}")
    print(f"UU {a} - {b}: {diff(a, b, 'uu', ('uu',))}")

bi, bh = mean(sel("DD:intact", UC, m="broken")), mean(sel("DD:hippocampus-off", UC, m="broken"))
print(f"\nB: DD intact broken {f(bi)} (<= .336: {bi <= .336}); DD hippocampus-off {f(bh)} (<= .478: {bh <= .478}); PASS {bi <= .336 and bh <= .478}")
# V5 is not run by the scorer on prefixed arms; by-hand read, report only (not a gate result)
for a in ("DD:both-off", "DV:both-off"):
    print(f"floor read (report only) UU({a}) = {f(mean(sel(a, ('uu',))))}")
