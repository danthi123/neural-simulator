# Evaluates the CONFIRM per brain/research/2026-12-18-hwq-confirm-prereg.md (written before data).
import json, os, statistics as st
T = "brain/eval/transcripts/"
SEEDS = (42, 43, 44, 100, 101, 102)
def h(p):
    if not os.path.exists(p): return None
    d = json.load(open(p)); return d.get("headline")
rows, dR, dE, gate, gateA3 = [], [], [], [], []
for s in SEEDS:
    off = [h(T + f"2026-12-18-lw-s{s}.json"), h(T + f"2026-12-17-lw-ss1-s{s}.json"), h(T + f"2026-12-17-lw-ss2-s{s}.json")]
    on = [h(T + f"2026-12-18-lw-hwq-ss{s}-s{s}.json"), h(T + f"2026-12-18-lw-hwq-ss1-s{s}.json")]
    if None in off or None in on:
        print(f"s{s}: MISSING off={[x is None for x in off]} on={[x is None for x in on]}"); continue
    mR_off, mE_off = st.mean(x["LW_R"] for x in off), st.mean(x["LW_E"] for x in off)
    mR_on, mE_on = st.mean(x["LW_R"] for x in on), st.mean(x["LW_E"] for x in on)
    dR.append(mR_on - mR_off); dE.append(mE_on - mE_off)
    g = [x["gate"]["pass"] for x in on]; gate.append(all(g))
    bo = [x.get("both_off_R") for x in on]
    gA3 = [b is not None and x["LW_R"] >= 3 * b and x["LW_R"] - b >= 3 for x, b in zip(on, bo)]; gateA3.append(all(gA3))
    upd = [x["sub"]["update"] for x in on]
    print(f"s{s}: R off {[x['LW_R'] for x in off]} on {[x['LW_R'] for x in on]} dR {mR_on - mR_off:+.2f} | "
          f"E off {[x['LW_E'] for x in off]} on {[x['LW_E'] for x in on]} dE {mE_on - mE_off:+.2f} | gate {g} A3 {gA3} (both-off R {bo}) | upd on {upd} | "
          f"never {[x['sub']['E_never'] for x in on]} stale {[x['sub']['E_stale'] for x in on]}")
t2 = []
for s in SEEDS:
    a, b = h(f"_scratch/t2/2026-12-18-lw-t2-off-s{s}.json"), h(f"_scratch/t2/2026-12-18-lw-t2-hwq-s{s}.json")
    if a and b: t2.append(b["LW_R"] - a["LW_R"]); print(f"test2 s{s}: R {a['LW_R']} -> {b['LW_R']}, E {a['LW_E']} -> {b['LW_E']}")
    else: print(f"test2 s{s}: MISSING")
dr = h(T + "2026-12-18-lw-drift-off-s42.json")
print("drift check (must be R 9 E 14):", dr and (dr["LW_R"], dr["LW_E"]))
if len(dR) == 6:
    r1, r2, r3, r4 = st.mean(dR) >= 1.5, sum(x >= 0 for x in dR) >= 5, st.mean(dE) <= 0.5, all(gate)
    r4a3 = all(gateA3)
    r5 = len(t2) == 6 and st.mean(t2) > 0
    drift_ok = bool(dr) and (dr["LW_R"], dr["LW_E"]) == (9, 14)
    print(f"mean dR {st.mean(dR):+.2f} (>=1.5: {r1}); seeds dR>=0 {sum(x >= 0 for x in dR)}/6 ({r2}); mean dE {st.mean(dE):+.2f} (<=0.5: {r3}); "
          f"gate 6/6 {r4}; test2 mean dR {st.mean(t2) if t2 else None} (>0: {r5}); drift ok {drift_ok}")
    def verdict(g):
        return "VOID (drift)" if not drift_ok else ("PASS" if all((r1, r2, r3, g, r5)) else ("FAIL" if not (r1 and r3) else "NARROWED"))
    print("gate A3 (vs both-off) 6/6:", r4a3)
    print("VERDICT as written (gate vs adapters-off):", verdict(r4))
    print("VERDICT of record (Amendment A3, gate vs both-off):", verdict(r4a3))
