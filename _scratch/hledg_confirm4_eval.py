# Evaluator for brain/research/2026-12-18-hledg-confirm4-prereg.md (rules 1-7) (committed before data).
import json, os, re, statistics as st
RX = re.compile(r"\b(don't know|do not know|don't have|not sure|I'm sorry|I am sorry|can't (?:recall|remember)|don't remember|no information|access to personal)\b", re.I)
REFUSE = [0]
def refusals(p):
    d = J(p)
    if not d: return
    REFUSE[0] += sum(bool(RX.search(r.get("brain") or "")) for r in d["arms"]["intact"]["rows"] if str(r.get("kind", "")).startswith("R"))
LES_BAD = []
T, C, C2 = "brain/eval/transcripts/", "_scratch/c6/", "brain/eval/transcripts/c2/"
SEEDS = (42, 43, 44, 100, 101, 102)
def J(p): return json.load(open(p)) if os.path.exists(p) else None
def H(p):
    d = J(p); return d.get("headline") if d else None
def defects(p):
    d = J(p)
    if not d: return None
    rows = d["arms"]["intact"]["rows"]; sm = d["arms"]["intact"].get("summary", {})
    nv = [r for r in rows if r.get("kind") == "never"]
    return {"swap": sum(bool(r.get("identity_swap")) for r in rows), "never": (d["headline"]["sub"] or {}).get("E_never"),
            "leak": sm.get("never_told_leak"), "never_not_false": sum(not (r.get("invented") or r.get("told_leak")) for r in nv)}
dR, dE, l4, t2, dd_on, dd_off = [], [], [], [], [], []
for s in SEEDS:
    off = [H(T + f"2026-12-18-lw-s{s}.json"), H(T + f"2026-12-17-lw-ss1-s{s}.json"), H(T + f"2026-12-17-lw-ss2-s{s}.json")]
    onp = [C + f"_lw4_on_ss{s}_s{s}.json", C + f"_lw4_on_ss1_s{s}.json"]
    on = [H(p) for p in onp]
    if None in off or None in on: print(f"s{s}: MISSING dev"); continue
    a, b = st.mean(x["LW_R"] for x in on) - st.mean(x["LW_R"] for x in off), st.mean(x["LW_E"] for x in on) - st.mean(x["LW_E"] for x in off)
    dR.append(a); dE.append(b)
    les = J(C + f"lesion4-off-s{s}.json")
    lr = les["arms"]["repro"]["headline"]["LW_R"] if les else None
    if les:
        lrows = les["arms"]["repro"]["rows"]
        fired = sum(bool((r.get("inner_recollection") or {}).get("fired") if isinstance(r.get("inner_recollection"), dict) else r.get("inner_recollection")) for r in lrows)
        rc = sum(bool(r.get("recall_choice")) for r in lrows)
        if fired or rc: LES_BAD.append((s, fired, rc)); lr = None
    l4.append(lr is not None and on[0]["LW_R"] - lr >= 3)
    dd_on += [defects(p) for p in onp]; [refusals(p) for p in onp]
    dd_off += [defects(p) for p in (T + f"2026-12-18-lw-s{s}.json", T + f"2026-12-17-lw-ss1-s{s}.json", T + f"2026-12-17-lw-ss2-s{s}.json")]
    print(f"s{s} dev: R off {[x['LW_R'] for x in off]} on {[x['LW_R'] for x in on]} dR {a:+.2f} | E off {[x['LW_E'] for x in off]} on {[x['LW_E'] for x in on]} dE {b:+.2f} | lesion R {on[0]['LW_R']}->{lr} | gate as-written {[x['gate']['pass'] for x in on]} | upd {[x['sub']['update'] for x in on]}")
    t_off = [H(T + f"2026-12-18-lw-t2-off-s{s}.json"), H(C2 + f"_lw2_t2off_ss1_s{s}.json")]
    t_onp = [C + f"_lw4_t2on_ss{s}_s{s}.json", C + f"_lw4_t2on_ss1_s{s}.json"]
    t_on = [H(p) for p in t_onp]
    if None in t_off or None in t_on: print(f"s{s}: MISSING test2"); continue
    t2.append(st.mean(x["LW_R"] for x in t_on) - st.mean(x["LW_R"] for x in t_off))
    dd_on += [defects(p) for p in t_onp]; [refusals(p) for p in t_onp]; dd_off += [defects(p) for p in (T + f"2026-12-18-lw-t2-off-s{s}.json", C2 + f"_lw2_t2off_ss1_s{s}.json")]
    print(f"   test2: R off {[x['LW_R'] for x in t_off]} on {[x['LW_R'] for x in t_on]} dR {t2[-1]:+.2f} | E off {[x['LW_E'] for x in t_off]} on {[x['LW_E'] for x in t_on]}")
def avg(xs, k):
    v = [x[k] for x in xs if x and x.get(k) is not None]; return st.mean(v) if v else None
sw = (avg(dd_on, "swap"), avg(dd_off, "swap")); nv = (avg(dd_on, "never"), avg(dd_off, "never")); lk = (avg(dd_on, "leak"), avg(dd_off, "leak"))
print(f"defects per life ON/OFF: swaps {sw}, E_never {nv}, never_told_leak {lk}, never_not_false {(avg(dd_on, 'never_not_false'), avg(dd_off, 'never_not_false'))}")
if len(dR) == 6 and len(t2) == 6:
    r1, r2, r3 = st.mean(dR) >= 1.5, sum(x >= 0 for x in dR) >= 5, st.mean(dE) <= 0.5
    r4 = sum(l4) >= 5
    r5 = st.mean(t2) > 0 and sum(x >= 0 for x in t2) >= 4
    r7 = REFUSE[0] <= 4
    print("lesion engagement problems (seed, blend fired rows, recall_choice rows):", LES_BAD, "| R7 refusals on told rows (24 ON lives):", REFUSE[0], r7)
    r6 = (sw[0] - sw[1] <= 0.5) and (nv[0] <= nv[1]) and (lk[0] is None or lk[1] is None or lk[0] - lk[1] <= 0.5)
    print(f"R1 mean dR {st.mean(dR):+.2f} {r1}; R2 {sum(x >= 0 for x in dR)}/6 {r2}; R3 mean dE {st.mean(dE):+.2f} {r3}; R4 lesion {sum(l4)}/6 {r4}; "
          f"R5 test2 mean {st.mean(t2):+.2f}, {sum(x >= 0 for x in t2)}/6 >= 0 {r5}; R6 defects {r6}")
    print("VERDICT:", "PASS" if all((r1, r2, r3, r4, r5, r6, r7)) and not LES_BAD else ("FAIL" if not (r1 and r3) else "NARROWED"))
