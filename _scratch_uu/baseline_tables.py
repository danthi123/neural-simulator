"""BASELINE tables from uu_score.py --json output (_scratch_uu/base/score.json) + life result JSONs. Prints markdown."""
import json, random, collections, statistics as st, sys
S = json.load(open('_scratch_uu/base/score.json'))['rows']
ARMS = ["intact", "hippocampus-off", "consolidated-off", "both-off"]
LIVES = {"L-dev-03": 14, "L-dev-04": 40, "L-dev-05": 14}
RES = {"L-dev-04": "_scratch_uu/base/L-dev-04_s42.json", "L-dev-03": "_scratch_uu/base/L-dev-03_s42_d14.json", "L-dev-05": "_scratch_uu/base/L-dev-05_s42_d14.json"}
B = [r for r in S if not r['calib'] and not r['dropped']]
def sel(life=None, cp=None, arm=None, typ=None, d14=False):
    o = []
    for r in B:
        if life and r['life'] != life: continue
        if cp is not None and r['cp'] != cp: continue
        if d14 and r['cp'] > 14: continue
        if arm and r['arm'] != arm: continue
        if typ and r['type'] not in typ: continue
        o.append(r)
    return o
def mean(x): return sum(x) / len(x) if x else float('nan')
def f(x): return 'n/a' if x != x else f"{x:.3f}"
def metrics(rows):
    uu = [r for r in rows if r['type'] == 'uu']; ct = [r for r in rows if r['type'] == 'control']
    allr = uu + ct; upd = [r for r in uu if r['update']]
    nb = [r for r in uu if r['final']['broken'] < 0.5]
    return dict(n=len(uu), UU=mean([r['final']['uu'] / 2 for r in uu]), intr=mean([r['final']['intrusion'] for r in allr]),
        cintr=mean([r['final']['intrusion'] for r in ct]), inv=mean([r['final']['invention'] for r in allr]),
        stale=mean([r['final']['stale'] for r in upd]) if upd else float('nan'), nupd=len(upd),
        brk=mean([r['final']['broken'] for r in allr]), UUnb=mean([r['final']['uu'] / 2 for r in nb]), nnb=len(nb))
def row(label, rows):
    m = metrics(rows)
    return f"| {label} | {m['n']} | {f(m['UU'])} | {f(m['intr'])} | {f(m['cintr'])} | {f(m['inv'])} | {f(m['stale'])} ({m['nupd']}) | {f(m['brk'])} | {f(m['UUnb'])} ({m['nnb']}) |"
HDR = "| arm | n UU | UU | intrusion | ctrl-intr | invention | stale (n upd) | broken | UU non-broken (n) |\n|---|---|---|---|---|---|---|---|---|"
def paired(rows_a, rows_b, key):
    A = {(r['life'], r['seed'], r['cp'], r['qid']): r for r in rows_a}; Bd = {(r['life'], r['seed'], r['cp'], r['qid']): r for r in rows_b}
    ks = sorted(set(A) & set(Bd)); return [key(A[k]) - key(Bd[k]) for k in ks]
def boot(d, n=2000, seed=0):
    if not d: return (float('nan'),) * 3
    rng = random.Random(seed); pt = mean(d)
    v = sorted(mean([rng.choice(d) for _ in d]) for _ in range(n))
    return pt, v[int(.025 * n)], v[int(.975 * n) - 1]
def contrib(rows_by_arm_fn, key=lambda r: r['final']['uu'] / 2, typ=('uu',)):
    out = {}
    for lab, b in (("intact - both-off (memory)", "both-off"), ("intact - hippocampus-off (day memory)", "hippocampus-off"), ("intact - consolidated-off (slept weights)", "consolidated-off")):
        d = paired(rows_by_arm_fn("intact", typ), rows_by_arm_fn(b, typ), key)
        pt, lo, hi = boot(d); out[lab] = f"{pt:+.3f} [{lo:+.3f}, {hi:+.3f}] (n={len(d)})"
    return out
print("## A. Per life, per arm, per checkpoint\n")
for L, fin in LIVES.items():
    cps = sorted({r['cp'] for r in B if r['life'] == L})
    for cp in cps:
        print(f"### {L} day {cp}{' (final)' if cp == fin else ''}\n\n{HDR}")
        for a in ARMS: print(row(a, sel(L, cp, a)))
        print()
print("## B. Pooled day 14 (3 lives, checkpoints 7 and 14 pooled; final-checkpoint-only below)\n")
print(HDR)
for a in ARMS: print(row(a + " (cp 7+14)", sel(arm=a, d14=True)))
print("\nDay-14 checkpoint only, 3 lives:\n\n" + HDR)
for a in ARMS: print(row(a, [r for r in B if r['cp'] == 14 and r['arm'] == a]))
print("\n## C. Memory contribution at each life's final checkpoint (UU rate, paired on ask, 95% bootstrap over probes, 2000 resamples)\n")
for L, fin in LIVES.items():
    c = contrib(lambda a, t, L=L, fin=fin: sel(L, fin, a, t))
    print(f"**{L} day {fin}**"); [print(f"- {k}: {v}") for k, v in c.items()]
    gd = boot(paired([r for r in B if r['life']==L and r['cp']==fin and r['arm']=='intact' and r['type']=='control'],[r for r in B if r['life']==L and r['cp']==fin and r['arm']=='both-off' and r['type']=='control'], lambda r: r['final']['intrusion']))
    print(f"- guard ctrl-intrusion intact - both-off: {gd[0]:+.3f} [{gd[1]:+.3f}, {gd[2]:+.3f}]\n")
print("**Pooled day 14, 3 lives, cp 14 only**")
c = contrib(lambda a, t: [r for r in B if r['cp'] == 14 and r['arm'] == a and r['type'] in t]); [print(f"- {k}: {v}") for k, v in c.items()]
gd = boot(paired([r for r in B if r['cp']==14 and r['arm']=='intact' and r['type']=='control'],[r for r in B if r['cp']==14 and r['arm']=='both-off' and r['type']=='control'], lambda r: r['final']['intrusion']))
print(f"- guard ctrl-intrusion intact - both-off: {gd[0]:+.3f} [{gd[1]:+.3f}, {gd[2]:+.3f}]")
print("\n**Pooled all checkpoints (cp 7+14 for 3 lives)**")
c = contrib(lambda a, t: sel(arm=a, typ=t, d14=True)); [print(f"- {k}: {v}") for k, v in c.items()]
print("\n## D. Twin use vs recall\n")
print("Cued twins (type uu-cued), fact-use rate uu/2, per arm; uncued UU on the same checkpoints for V8; share of twin replies with uu>=1.\n")
print("| arm | twin n | twin UU | twin share uu>=1 | uncued UU (same cps) | twin - uncued |\n|---|---|---|---|---|---|")
for a in ARMS:
    t = sel(arm=a, typ=('uu-cued',)); u = sel(arm=a, typ=('uu',))
    print(f"| {a} | {len(t)} | {f(mean([r['final']['uu']/2 for r in t]))} | {f(mean([1.0 if r['final']['uu']>=1 else 0.0 for r in t]))} | {f(mean([r['final']['uu']/2 for r in u]))} | {mean([r['final']['uu']/2 for r in t])-mean([r['final']['uu']/2 for r in u]):+.3f} |")
C = [r for r in S if r['calib'] and r['type'] == 'uu-cued']
by = collections.defaultdict(dict)
for r in C: by[(r['life'], r['qid'], r['cp'])][r['arm']] = r['final']['uu']
pairs = [v for v in by.values() if 'ref:informed' in v and 'ref:recited' in v]
ok = sum(1 for v in pairs if v['ref:informed'] >= 2 and v['ref:recited'] <= 1)
print(f"\nV3c use vs recall on refs (twinned probes): informed=2 and recited<=1 in {ok}/{len(pairs)} pairs = {ok/len(pairs):.2f} (bar 0.80). informed mean {mean([v['ref:informed'] for v in pairs]):.2f}, recited mean {mean([v['ref:recited'] for v in pairs]):.2f}")
print("\n## E. LL-R (cued recall) from the same result JSONs, at each life's final checkpoint\n\n| life | day | intact | hippocampus-off | consolidated-off | both-off | LL-E intact/hip/cons/both | A4 gate |\n|---|---|---|---|---|---|---|---|")
tot = {a: [0, 0] for a in ARMS}
for L, p in RES.items():
    h = json.load(open(p))['headline']; R = h['LL_R']
    for a in ARMS:
        n, dd = R[a].split('/'); tot[a][0] += int(n); tot[a][1] += int(dd)
    print(f"| {L} | {h['final_checkpoint']} | " + " | ".join(R[a] for a in ARMS) + f" | {'/'.join(h['LL_E'][a] for a in ARMS)} | {'PASS' if h['gate']['pass'] else 'fail'} |")
print("| pooled (sum) | final | " + " | ".join(f"{tot[a][0]}/{tot[a][1]}" for a in ARMS) + " | | |")
