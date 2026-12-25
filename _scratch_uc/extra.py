"""RESULTS extras: kappa on brain rows, UU among non-broken, life-clustered CIs. Evaluation only."""
import json, random, sys
from collections import defaultdict
from brain.eval import uu_score as S
K="_scratch_data/lives/uu/keys/uc-dev1.key.json"; J="_scratch_uc/judge/"
key=json.load(open(K)); j1,j2,j3=[S.read_verdicts(J+f"judge{i}.json") for i in (1,2,3)]
rows,need,miss,bad=S.collect(key,j1,j2,j3)
print("missing",miss,"bad",bad,"provisional",len(need))
br=[r for r in rows if not r["calib"] and not r["dropped"]]
def kap(rs,fl,cats,w=None):
    a,b=S._kappa_pair(rs,fl,cats); return S.cohen_kappa(a,b,w,cats),len(a),sum(1 for x,y in zip(a,b) if x==y)/max(1,len(a))
uu=[r for r in br if r["type"]=="uu"]
print("uu wkappa brain",kap(uu,"uu",[0,1,2],"linear"))
for fl in ("intrusion","invention","stale","broken"): print(fl,kap(br,fl,[0,1]))
print("calib uu wkappa",kap([r for r in rows if r["calib"] and r["type"] in("uu","uu-cued")],"uu",[0,1,2],"linear"))
arms=sorted({r["arm"] for r in br})
def uum(rs): 
    v=[r["final"]["uu"]/2 for r in rs if r["type"]=="uu" and r["final"]["uu"] is not None]; return sum(v)/len(v) if v else None
def ci(fn,rs,n=2000):
    lives=sorted({r["life"] for r in rs}); rng=random.Random(0); out=[]
    for _ in range(n):
        s=[rng.choice(lives) for _ in lives]; sub=[r for L in s for r in rs if r["life"]==L]
        v=fn(sub); 
        if v is not None: out.append(v)
    out.sort(); return out[int(.025*len(out))],out[int(.975*len(out))]
print("arm n UU[lifeCI] UU_nonbroken n_nb intr_ctrl broken | n_nonzero")
for a in arms:
    rs=[r for r in br if r["arm"]==a]; U=uum(rs); lo,hi=ci(uum,rs)
    nb=[r for r in rs if not r["final"]["broken"]]; 
    ctl=[r["final"]["intrusion"] for r in rs if r["type"]=="control"]
    brk=[r["final"]["broken"] for r in rs if r["type"] in("uu","control")]
    nz=sum(1 for r in rs if r["type"]=="uu" and (r["final"]["uu"] or 0)>0)
    print(a,len([r for r in rs if r["type"]=="uu"]),f"{U:.3f}[{lo:.3f},{hi:.3f}]",f"{uum(nb):.3f}" if uum(nb) is not None else None,len([r for r in nb if r['type']=='uu']),f"{sum(ctl)/len(ctl):.3f}",f"{sum(brk)/len(brk):.3f}",nz)
def paired(a,b):
    by=defaultdict(dict)
    for r in br: by[(r["life"],r["cp"],r["qid"])][r["arm"]]=r
    rs=[(k,v) for k,v in by.items() if a in v and b in v]
    def f(lives=None):
        x=[v[a] for k,v in rs if lives is None or k[0] in lives]; y=[v[b] for k,v in rs if lives is None or k[0] in lives]
        p,q=uum(x),uum(y); return None if p is None or q is None else p-q
    L=sorted({k[0] for k,_ in rs}); rng=random.Random(0); vs=[]
    for _ in range(2000):
        s=[rng.choice(L) for _ in L]
        x=[v[a] for k,v in rs for l in s if k[0]==l]; y=[v[b] for k,v in rs for l in s if k[0]==l]
        p,q=uum(x),uum(y)
        if p is not None and q is not None: vs.append(p-q)
    vs.sort(); return f(),vs[int(.025*len(vs))],vs[int(.975*len(vs))]
for a,b in [("C1","C1ctrl"),("C1@2.9b","C1ctrl@2.9b"),("C2","C1"),("C2latest","C1"),("C2","C3"),("C3","C1"),("C2","C2latest")]: print(a,"-",b,paired(a,b))
# per-life C1 nonzero
for a in ("C1","C1@2.9b","C2","C3"):
    print(a,{L:round(uum([r for r in br if r["arm"]==a and r["life"]==L]),3) for L in sorted({r["life"] for r in br})})
