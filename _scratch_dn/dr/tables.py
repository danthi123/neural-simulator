import sys,json,collections,re; sys.path.insert(0,'_scratch_dn'); sys.path.insert(0,'_scratch_dn/dr')
from dr_diag import *
from labels import LAB, NAMES
R=load()
u={}
for (n,s,l),d in R.items():
    for cp in ("7","14"):
        for a in ARMS:
            for q,r in llr_rows(d,cp,a).items():
                if not r['ok']: u.setdefault((l,q),set()).add(r['brain'])
idx={k:{t:i for i,t in enumerate(sorted(v))} for k,v in u.items()}
def form(l,q,r):
    if r['ok']: return "told"
    if not r['brain'].strip(): return "empty"
    i=idx[(l,q)][r['brain']]
    for k,v in LAB.get((l,q),{}).items():
        if i in v: return NAMES[k]
    return "wrong"
META={}
def keys_of(l,q,cp):
    if (l,q,cp) not in META:
        L=life_file(l); p={p['id']:p for p in L['ledger']['probes']}[q]; META[(l,q,cp)]=LL.make_item(L,p,int(cp))
    return META[(l,q,cp)]
def win(l,q,cp,r):
    rec=r.get('recalled')
    if rec is None: return "0"
    if r['right_episode']: return "R"
    if any(k.lower() in rec.lower() for k in keys_of(l,q,cp).keys): return "V"   # another stored turn that holds the value
    return "W"
def cell(l,q,cp,r,a):
    ir=r.get('inner_recollection') or {}; rc=r.get('recall_choice') or {}
    g={"intact":rc.get('led_gain'),"hippocampus-off":1,"consolidated-off":0,"both-off":0}[a]
    b=("flip" if ir.get('applied') else "") 
    return f"{'P' if r['ok'] else 'f'} {win(l,q,cp,r)} g{g}{' B*' if b else ''} {form(l,q,r)}"
out=[]; P=out.append
def table(seed,cp):
    names=[n for n in ("DD","DV","D") if (n,seed,LIVES[seed][0]) in R]
    for a in ARMS:
        P(f"\n**seed {seed}, cp{cp}, {a}**\n")
        P("| item | "+" | ".join(names)+" |"); P("|---"*(len(names)+1)+"|")
        for l in LIVES[seed]:
            rows={n:llr_rows(R[(n,seed,l)],cp,a) for n in names}
            for q in sorted(rows[names[0]]):
                P(f"| {l[-2:]} {q[2:]} | "+" | ".join(cell(l,q,cp,rows[n][q],a) for n in names)+" |")
C=collections.Counter
def counts(seed,cp):
    names=[n for n in ("DD","DV","D") if (n,seed,LIVES[seed][0]) in R]
    P(f"\n**counts, seed {seed} cp{cp}**\n")
    P("| run arm | n | pass | winner R/V/W/0 | pass given R or V | fail given R or V | fail given W or 0 | B* flips applied | forms of fails |"); P("|---"*9+"|")
    for n in names:
        for a in ARMS:
            rs=[(l,q,r) for l in LIVES[seed] for q,r in llr_rows(R[(n,seed,l)],cp,a).items()]
            w=C(win(l,q,cp,r) for l,q,r in rs)
            good=[r for l,q,r in rs if win(l,q,cp,r) in "RV"]; bad=[r for l,q,r in rs if win(l,q,cp,r) in "W0"]
            fm=C(form(l,q,r) for l,q,r in rs if not r['ok'])
            P(f"| {n} {a} | {len(rs)} | {sum(r['ok'] for *_,r in rs)} | {w['R']}/{w['V']}/{w['W']}/{w['0']} | {sum(r['ok'] for r in good)}/{len(good)} | {len(good)-sum(r['ok'] for r in good)} | {len(bad)-sum(r['ok'] for r in bad)}/{len(bad)} | {sum(bool((r.get('inner_recollection') or {}).get('applied')) for *_,r in rs)} | {', '.join(f'{k} {v}' for k,v in fm.most_common())} |")
for seed,cp in ((42,"14"),(42,"7"),(43,"14"),(43,"7")):
    counts(seed,cp)
for seed,cp in ((42,"14"),(42,"7"),(43,"14"),(43,"7")):
    table(seed,cp)
open('_scratch_dn/dr/tables.md','w').write("\n".join(out)+"\n")
print("\n".join(out[:out.index(next(x for x in out if x.startswith('\n**seed 42, cp14, intact')))]))
# same winner text D vs DD/DV, and intact-vs-consolidated-off on a right winner
for seed in (42,43):
  for cp in ("7","14"):
    for n in ("DD","DV","D"):
        if (n,seed,LIVES[seed][0]) not in R: continue
        ov=[];helpl=[];both=[];neither=[]; same=diff=0; dl=[]
        for l in LIVES[seed]:
            I=llr_rows(R[(n,seed,l)],cp,"intact"); Co=llr_rows(R[(n,seed,l)],cp,"consolidated-off"); D=llr_rows(R[("D",seed,l)],cp,"intact")
            for q,r in I.items():
                if r['recalled']==D[q]['recalled']: same+=1
                else: diff+=1; dl.append(f"{l[-2:]} {q[2:]} {win(l,q,cp,r)}/D {win(l,q,cp,D[q])}")
                if win(l,q,cp,r) in "RV":
                    c=Co[q]
                    (both if r['ok'] and c['ok'] else helpl if r['ok'] else ov if c['ok'] else neither).append(f"{l[-2:]} {q[2:]}")
        print(f"s{seed} cp{cp} {n}: winR/V intact-vs-consoff: both {len(both)} adapter-helps {len(helpl)} {helpl} adapter-overrides {len(ov)} {ov} neither {len(neither)} {neither} | winner text == D: {same}, differs {diff} {dl if n!='D' else ''}")
# D vs DD / DV intact paired
for seed,cp in ((42,"14"),(42,"7"),(43,"14"),(43,"7")):
    for n in ("DD","DV"):
        if (n,seed,LIVES[seed][0]) not in R: continue
        for l in LIVES[seed]:
            I=llr_rows(R[(n,seed,l)],cp,"intact"); Co=llr_rows(R[(n,seed,l)],cp,"consolidated-off")
            D=llr_rows(R[("D",seed,l)],cp,"intact"); Do=llr_rows(R[("D",seed,l)],cp,"consolidated-off"); Dh=llr_rows(R[("D",seed,l)],cp,"hippocampus-off"); H=llr_rows(R[(n,seed,l)],cp,"hippocampus-off")
            for q,r in D.items():
                if r['ok']!=I[q]['ok']:
                    print(f"PAIR s{seed} cp{cp} {n} {l[-2:]} {q[2:]} {'D-only' if r['ok'] else n+'-only'} | D win {win(l,q,cp,r)} consoff {'P' if Do[q]['ok'] else 'f'} hipoff {'P' if Dh[q]['ok'] else 'f'} | {n} win {win(l,q,cp,I[q])} consoff {'P' if Co[q]['ok'] else 'f'} hipoff {'P' if H[q]['ok'] else 'f'} form {form(l,q,I[q])}")
