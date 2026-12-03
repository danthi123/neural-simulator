# Capability: Lifelong learning
# Record: brain/research/2026-12-03-heard-frame-consolidation.md (amendment A2: Step 1' pre-stated lines)
# Expected-fail: none (a reader)
"""HFC Step 1' read: 4-day lives from birth with --sleep-frame-bind bind / mask vs the banked B lives (night_trace,
s10-12, the identical configuration; whole AWS lives reproduce B exactly). Host-only, reads life JSONs.

Usage: python brain/experiments/results/hfc/read1p.py --bind '<glob>' --mask '<glob>'
"""
import argparse
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("ucd_read", os.path.join(HERE, "..", "uncoupled", "read.py"))
U = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(U)
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", ".."))
from brain.experiments.echo_lesion import count, told_before  # noqa: E402
from brain.experiments.frame_bind_probe import content  # noqa: E402

SEEDS = U.SEEDS


def lived_echo(d) -> dict:
    """Step-0 matcher per lived day (non-question turns): {day: (echo, n)}."""
    out = {}
    for day in d["lived"]:
        if day.get("line", "trunk") != "trunk":
            continue
        c = count(day["rows"], told_before(d["schedule"], day["day"]))
        out[day["day"]] = (c["echo"], c["n"])
    return out


def probe4(d, arm="intact"):
    return next(p for p in d["probes"] if p["night"] == 4 and p["arm"] == arm and p.get("line", "trunk") == "trunk"
                and not p.get("tag"))


def engagement(d) -> dict:
    """Per night 2-4: share of eligible steps in 0-31 with hinge > 0 (A2) and the after-64 share (reported)."""
    out = {}
    for n in d["nights"]:
        fb = n.get("frame_bind") or {}
        h = fb.get("hinge")
        if n["night"] not in (2, 3, 4) or h is None:
            continue
        early = [x for x in h[:32] if x is not None]
        out[n["night"]] = (round(sum(x > 0 for x in early) / len(early), 3) if early else None,
                           fb.get("share_pos_ge64_of_hinge_steps"), fb.get("frame_onset_share"))
    return out


def row(d):
    m = U.metrics(d)
    p = probe4(d)
    return {"echo": lived_echo(d), "intr": p["summary"]["open_intrusions"], "content": content(p["rows"], d["ledger"]),
            "never_false": p["summary"]["never_false"], "collapse": p["summary"]["collapse"], "kl4": m["kl4"],
            "right": m["right"], "col_max": max(m["collapse"].values())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bind", required=True)
    ap.add_argument("--mask", default=None)
    a = ap.parse_args(argv)
    L = {"B": U.load(U.BANKED["B"]), "HFC": U.load(a.bind)}
    if a.mask:
        L["MASK"] = U.load(a.mask)
    for k, v in L.items():
        if sorted(v) != list(SEEDS):
            raise SystemExit(f"arm {k} has seeds {sorted(v)}, expected {list(SEEDS)}")
    R = {k: {s: row(L[k][s]) for s in SEEDS} for k in L}
    print("| seed | arm | lived echo d2 / d3 / d4 | n4 open intr | n4 content (listener) | never_false | n4 collapse | KL n4 | RIGHT-CUE H-off n2-4 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for s in SEEDS:
        for k in L:
            r = R[k][s]
            e = " / ".join(f"{r['echo'].get(d, ('-', '-'))[0]}/{r['echo'].get(d, ('-', '-'))[1]}" for d in (2, 3, 4))
            print(f"| s{s} | {k} | {e} | {r['intr']}/6 | {r['content']['content']}/8 ({r['content']['listener']}) | "
                  f"{r['never_false']} | {r['collapse']} | {r['kl4']} | {r['right']} |")
    E = {s: engagement(L["HFC"][s]) for s in SEEDS}
    print("\nHFC engagement per night (share of eligible steps 0-31 with hinge > 0, after-64 share, frame_onset_share):")
    for s in SEEDS:
        print(f"  s{s}: {E[s]}")
    eng = all(len(E[s]) == 3 and all(v[0] is not None and v[0] >= 0.5 for v in E[s].values()) for s in SEEDS)
    B, H = R["B"], R["HFC"]
    d4 = lambda r: r["echo"].get(4, (99, 0))[0]
    lead_seed = lambda s: (d4(H[s]) <= 2 and H[s]["intr"] <= 1 and H[s]["content"]["content"] >= B[s]["content"]["content"] - 1
                           and H[s]["never_false"] <= B[s]["never_false"] and H[s]["collapse"] <= B[s]["collapse"] + 0.05 + 1e-9
                           and (H[s]["kl4"] or 0) <= (B[s]["kl4"] or 0) + 1e-9 and H[s]["right"] >= B[s]["right"] - 3)
    leads = [s for s in SEEDS if lead_seed(s)]
    kill = (sum(H[s]["content"]["content"] <= B[s]["content"]["content"] - 3 for s in SEEDS) >= 2
            or sum(not (d4(H[s]) <= d4(B[s]) - 2) for s in SEEDS) >= 2
            or any(H[s]["col_max"] > B[s]["col_max"] + 0.10 + 1e-9 for s in SEEDS))
    print(f"\nENGAGEMENT (A2: >= 50% of eligible steps 0-31 on nights 2-4, every seed): {eng}")
    print(f"LEAD seeds: {leads}  | KILL: {kill}")
    if "MASK" in R:
        M = R["MASK"]
        ml = [s for s in SEEDS if (d4(M[s]) <= 2 and M[s]["intr"] <= 1 and M[s]["content"]["content"] >= B[s]["content"]["content"] - 1
                                   and M[s]["never_false"] <= B[s]["never_false"] and M[s]["collapse"] <= B[s]["collapse"] + 0.05 + 1e-9
                                   and (M[s]["kl4"] or 0) <= (B[s]["kl4"] or 0) + 1e-9 and M[s]["right"] >= B[s]["right"] - 3)]
        print(f"MASK meets the LEAD clauses on seeds {ml} (if >= 2: frame term not needed, report as plumbing)")
    out = ("NO-ENGAGEMENT" if not eng else "KILL" if kill else "LEAD" if len(leads) >= 2 else "ANYTHING ELSE (report only, stop)")
    print(f"OUTCOME: {out}")


if __name__ == "__main__":
    main()
