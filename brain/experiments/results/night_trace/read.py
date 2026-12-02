# Capability: Lifelong learning
# Record: brain/research/2026-12-02-night-trace.md
# Expected-fail: none (a read of recorded traces)
"""Pre-stated read of night_trace (brain/research/2026-12-02-night-trace.md). Run from the repo root."""
import glob, json, statistics as st
REF = {10: 0.435, 11: 0.319, 12: 0.328}  # explore_release B, end of night 2
rows, kick, steady, keep_low, counted = [], 0, 0, 0, 0
out = ["| seed | night | KL@0 | KL@32 | min KL (step) | KL@end | rise | early share | keep KL end / held-out end | upd 0-7 / 240-479 | step0 - prev end |", "|"+"---|"*11]
instr = []
for f in sorted(glob.glob("brain/experiments/results/night_trace/lives/trace_B_s*.json.json")):
    d = json.load(open(f)); seed = d["seed"]; prev_end = None
    for n in d["nights"]:
        t = n["sleep_trace"]; P = {p["step"]: p for p in t["points"]}; k = t["night"]; end = P[t["steps"]]
        if k == 2:
            instr.append(f"s{seed} n2 end {end['heldout_kl']:.3f} vs {REF[seed]:.3f} ({abs(end['heldout_kl']/REF[seed]-1)*100:.1f}%)")
        cont = None if prev_end is None else P[0]["heldout_kl"] - prev_end
        prev_end = end["heldout_kl"]
        if k < 2: continue
        rise = end["heldout_kl"] - P[0]["heldout_kl"]; early = (P[32]["heldout_kl"] - P[0]["heldout_kl"]) / rise if rise else float("nan")
        mn = min(t["points"], key=lambda p: p["heldout_kl"])
        ratio = st.mean(t["upd"][:8]) / st.mean(t["upd"][240:480]); kr = end["keep_kl"] / end["heldout_kl"]
        c = rise > 0.02
        if c:
            counted += 1; kick += early >= 0.5; steady += early <= 0.15; keep_low += kr <= 0.25
        out.append(f"| {seed} | {k} | {P[0]['heldout_kl']:.3f} | {P[32]['heldout_kl']:.3f} | {mn['heldout_kl']:.3f} ({mn['step']}) | {end['heldout_kl']:.3f} | {rise:+.3f}{'' if c else ' (not counted)'} | {early:+.2f} | {kr:.3f} | {ratio:.1f}x | {cont:+.4f} |")
print("Instrument: " + "; ".join(instr))
print("\n".join(out))
print(f"\nCounted nights {counted}. KICK (early >= 0.5): {kick}. STEADY (early <= 0.15): {steady}. Keep KL <= 0.25x held-out at end: {keep_low}.")
verdict = "KICK" if kick >= 6 else ("STEADY" + (" + keep term protects only its own texts" if keep_low >= 6 else "") if steady >= 6 else "ANYTHING ELSE")
print("Verdict by the letter:", verdict)
