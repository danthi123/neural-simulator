# Capability: Episodic recall
# Record: brain/research/2026-12-03-echo-lesion-split.md (pre-stated read)
# Expected-fail: none (a reader)
"""Echo lesion split read: the pre-stated INSTRUMENT / LEAD (weights) / KILL (cascade) / anything-else lines over the
per-seed echo_lesion JSONs. Host-only.

Usage: python brain/experiments/results/echo_lesion/read.py <split_s10.json> <split_s11.json> <split_s12.json>
"""
import json
import sys


def main(paths):
    S = [json.load(open(p)) for p in paths]
    print("| seed | banked | FULL | W | C | H | WC | FULL==banked |")
    print("|---|---|---|---|---|---|---|---|")
    for s in S:
        a = s["arms"]
        cell = lambda k: f"{a[k]['echo']}/{a[k]['n']}" if k in a else "-"
        print(f"| s{s['seed']} | {s['banked']['echo']}/{s['banked']['n']} | {cell('FULL')} | {cell('W')} | {cell('C')} | "
              f"{cell('H')} | {cell('WC')} | {s.get('full_matches_banked')}/{len(s['banked']['rows'])} |")
    inst = [s for s in S if s["arms"]["FULL"]["echo"] >= 3]
    keep = lambda s, k: s["arms"][k]["echo"] / s["arms"]["FULL"]["echo"]
    lead = [s["seed"] for s in inst if keep(s, "W") >= 2 / 3 and keep(s, "C") <= 1 / 3]
    kill = [s["seed"] for s in inst if keep(s, "C") >= 2 / 3 and keep(s, "W") <= 1 / 3]
    print(f"\nINSTRUMENT (FULL >= 3 echoes on >= 2/3 seeds): {len(inst)}/3 -> {'ok' if len(inst) >= 2 else 'UNDEFINED'}")
    print(f"LEAD (weights: W keeps >= 2/3 and C <= 1/3 of FULL): seeds {lead}")
    print(f"KILL (cascade: C keeps >= 2/3 and W <= 1/3 of FULL): seeds {kill}")
    out = ("UNDEFINED" if len(inst) < 2 else "LEAD" if len(lead) >= 2 else "KILL" if len(kill) >= 2
           else "ANYTHING ELSE (report only, stop)")
    print(f"OUTCOME: {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
