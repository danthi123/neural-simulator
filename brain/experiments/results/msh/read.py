# Capability: Lifelong learning
# Record: brain/research/2026-12-03-min-snapshot-hold.md (MSH pre-stated read)
# Expected-fail: none (a reader)
"""MSH read (brain/research/2026-12-03-min-snapshot-hold.md): the pre-stated KILL / LEAD lines for minimum-snapshot hold
lives against the banked B lives (night_trace, s10-12, the identical instrument). Host-only, reads life JSONs.

Usage: python brain/experiments/results/msh/read.py --msh '<glob of msh_s1*.json.json>'
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("ucd_read", os.path.join(HERE, "..", "uncoupled", "read.py"))
U = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(U)

SEEDS, NIGHTS = U.SEEDS, U.NIGHTS
TRACE = (0, 1, 2, 4, 8, 16, 32, 64, 128, 240, 480)
DAN = re.compile(r"you're dan", re.I)


def dan_count(d) -> int:
    """Rows (probe + lived, nights/days 1-4) whose reply contains "you're Dan" (the permanent self-reply attractor)."""
    n = sum(bool(DAN.search(r.get("brain") or "")) for p in d["probes"] if p["night"] <= 4 for r in p["rows"])
    return n + sum(bool(DAN.search(r.get("brain") or "")) for day in d["lived"] for r in day["rows"])


def trace_kl(n) -> dict:
    return {p["step"]: p["heldout_kl"] for p in (n.get("sleep_trace") or {}).get("points", []) if "heldout_kl" in p}


def tk_of(kstar):
    """The largest trace point <= k*."""
    return max(t for t in TRACE if t <= kstar)


def hold_nights(d) -> dict:
    return {n["night"]: n["hold"] for n in d["nights"] if n.get("hold")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--msh", required=True)
    a = ap.parse_args(argv)
    L = {"B": U.load(U.BANKED["B"]), "MSH": U.load(a.msh)}
    for k, v in L.items():
        if sorted(v) != list(SEEDS):
            raise SystemExit(f"arm {k} has seeds {sorted(v)}, expected {list(SEEDS)}")
    M = {k: {s: U.metrics(L[k][s]) for s in SEEDS} for k in L}
    print("# MSH read (host-only)")
    U.table(["B", "MSH"], M)
    dan = {k: [dan_count(L[k][s]) for s in SEEDS] for k in L}
    print(f"\n## \"you're Dan\" rows (probe n1-4 + lived): B {dan['B']}  MSH {dan['MSH']}")

    # engagement + meter + late signature
    print("\n## Hold per night: k*, trace point, held share, consolidated (permanent among them), meter vs held-out argmin")
    void, sig_ok, sig_n, meter_ok, meter_n = [], 0, 0, 0, 0
    for s in SEEDS:
        H = hold_nights(L["MSH"][s])
        bn = {n["night"]: n for n in L["B"][s]["nights"]}
        mn = {n["night"]: n for n in L["MSH"][s]["nights"]}
        for night in NIGHTS:
            h = H.get(night)
            if h is None:
                void.append((s, night, "no hold record"))
                print(f"| s{s} n{night} | NO HOLD RECORD |")
                continue
            share = h["held_share"]
            if share is None or share < 0.10 or share > 0.95:
                void.append((s, night, f"held share {share}"))
            kv = trace_kl(mn[night])
            bv = trace_kl(bn[night])
            line = f"| s{s} n{night} | k* {h['kstar']} | held share {share if share is None else round(share, 3)} | " \
                   f"consolidated {len(h['consolidated'])}/{h['n_episodes']} (perm {len(set(h['consolidated']) & set(h['permanent']))}/{len(h['permanent'])})"
            if h["kstar"] is None:
                void.append((s, night, "no k*"))
                print(line + " | no k* |")
                continue
            tk = tk_of(h["kstar"])
            early = {t: v for t, v in kv.items() if t <= 128}
            amin = min(early, key=early.get)
            meter_n += 1
            hit = abs(TRACE.index(tk) - TRACE.index(amin)) <= 1
            meter_ok += hit
            rise_m = kv[480] - kv[tk]
            rise_b = bv[480] - bv[tk]
            sig = rise_m <= 0.5 * rise_b if rise_b > 0 else rise_m <= 0
            sig_n += 1
            sig_ok += sig
            print(line + f" | t_k {tk} | held-out argmin (<=128) {amin} meter-hit {hit} | late rise MSH {rise_m:.3f} vs B {rise_b:.3f} sig {sig} |")
    meter_void = meter_n < 9 or meter_ok < 6
    print(f"\nmeter hits {meter_ok}/{meter_n} (need >= 6/9); late signature {sig_ok}/{sig_n} (need >= 6/9)")

    B, Mh = M["B"], M["MSH"]
    sv = U.seedvec
    klB, klM = sv(B, lambda m: m["kl4"]), sv(Mh, lambda m: m["kl4"])
    wB, wM = sum(sv(B, lambda m: m["wrong"])), sum(sv(Mh, lambda m: m["wrong"]))
    rB, rM = sv(B, lambda m: m["right"]), sv(Mh, lambda m: m["right"])
    leakB, leakM = sum(sv(B, lambda m: m["leak"][0])), sum(sv(Mh, lambda m: m["leak"][0]))
    col = [(a, u, b) for a in ("intact", "hippocampus-off")
           for u, b in zip(sv(Mh, lambda m: m["collapse"][a]), sv(B, lambda m: m["collapse"][a]))]
    lines = {
        "VOID": (bool(void) or meter_void, f"engagement fails {void}; meter hits {meter_ok}/{meter_n} (void if < 6/9)"),
        "KILL-KL": (sum(m > 0.8 * b for m, b in zip(klM, klB)) >= 2, f"n4 KL MSH {klM} vs 0.8x B {[round(0.8 * b, 3) for b in klB]}"),
        "KILL-LEAK": (leakM > leakB + 3, f"leaks pooled MSH {leakM} vs B {leakB} + 3"),
        "KILL-RIGHT": (any(m < b - 3 for m, b in zip(rM, rB)), f"RIGHT-CUE MSH {rM} vs B-3 {[b - 3 for b in rB]}"),
        "KILL-COLLAPSE": (any(u > b + 0.10 + 1e-9 for _, u, b in col), f"collapse (arm, MSH, B) {col}"),
        "KILL-SIGNATURE": (sig_ok < 6, f"late rise <= 0.5x B on {sig_ok}/{sig_n} nights (need >= 6/9)"),
    }
    kill = any(v for k, (v, _) in lines.items() if k.startswith("KILL"))
    lead = (not lines["VOID"][0] and not kill and all(m <= 0.6 * b for m, b in zip(klM, klB)) and wM <= 0.7 * wB)
    lines["LEAD"] = (lead, f"n4 KL <= 0.6x B on 3/3 {[m <= 0.6 * b for m, b in zip(klM, klB)]}; WRONG pooled MSH {wM} <= 0.7x B {0.7 * wB:.1f}; no KILL, no VOID")
    print("\n## Outcome lines (True = holds). Precedence: VOID, then any KILL, then LEAD, else 'anything else'.")
    for k, (v, msg) in lines.items():
        print(f"- {k}: {v}  | {msg}")


if __name__ == "__main__":
    main()
