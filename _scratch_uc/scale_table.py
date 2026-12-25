"""Scale table for uc-scale1 (C1/C1ctrl at 1.5B g1l, 2.9B g1l, 7.2B g1n, 1.5B g1n). Evaluation only."""
import json, random
from collections import defaultdict
from brain.eval import uu_score as S
K="_scratch_data/lives/uu/keys/uc-scale1.key.json"; J="_scratch_uc/judge_scale/"
key=json.load(open(K)); j=[S.read_verdicts(J+f"judge{i}.json") for i in (1,2,3)]
rows,need,miss,bad=S.collect(key,*j)
print("missing",miss,"bad",bad,"provisional",len(need))
br=[r for r in rows if not r["calib"] and not r["dropped"]]
def kap(rs,fl,cats,w=None):
    a,b=S._kappa_pair(rs,fl,cats); k=S.cohen_kappa(a,b,w,cats); return (None if k is None else round(k,3)),len(a),round(sum(1 for x,y in zip(a,b) if x==y)/max(1,len(a)),3)
uuR=[r for r in br if r["type"]=="uu"]
print("uu wkappa",kap(uuR,"uu",[0,1,2],"linear"))
for fl in ("intrusion","invention","stale","broken"): print(fl,kap(br,fl,[0,1]))
def uum(rs):
    v=[r["final"]["uu"]/2 for r in rs if r["type"]=="uu" and r["final"]["uu"] is not None]; return sum(v)/len(v) if v else None
def boot(fn,rs,n=2000):
    lives=sorted({r["life"] for r in rs}); rng=random.Random(0); out=[]
    for _ in range(n):
        s=[rng.choice(lives) for _ in lives]; v=fn([r for L in s for r in rs if r["life"]==L])
        if v is not None: out.append(v)
    out.sort(); return out[int(.025*len(out))],out[int(.975*len(out))]
def paired(a,b):
    by=defaultdict(dict)
    for r in br: by[(r["life"],r["cp"],r["qid"])][r["arm"]]=r
    rs=[(k,v) for k,v in by.items() if a in v and b in v]
    f=lambda sel: (lambda p,q: None if p is None or q is None else p-q)(uum([v[a] for k,v in sel]),uum([v[b] for k,v in sel]))
    L=sorted({k[0] for k,_ in rs}); rng=random.Random(0); vs=[]
    for _ in range(2000):
        s=[rng.choice(L) for _ in L]; x=f([(k,v) for k,v in rs for l in s if k[0]==l])
        if x is not None: vs.append(x)
    vs.sort(); return f(rs),vs[int(.025*len(vs))],vs[int(.975*len(vs))]
def cellswon(a,b):
    c=defaultdict(lambda:defaultdict(list))
    for r in uuR:
        if r["arm"] in (a,b): c[(r["life"],r["cp"])][r["arm"]].append(r["final"]["uu"]/2)
    return sum(1 for v in c.values() if v[a] and v[b] and sum(v[a])/len(v[a])>sum(v[b])/len(v[b])),len(c)
def stats(a):
    rs=[r for r in br if r["arm"]==a]; U=uum(rs); lo,hi=boot(uum,rs)
    nb=[r for r in rs if not r["final"]["broken"]]
    ctl=[r["final"]["intrusion"] for r in rs if r["type"]=="control"]
    brk=[r["final"]["broken"] for r in rs if r["type"] in("uu","control")]
    return dict(UU=U,lo=lo,hi=hi,UUnb=uum(nb),nnb=len([r for r in nb if r["type"]=="uu"]),intr=sum(ctl)/len(ctl),broken=sum(brk)/len(brk),
      nz=sum(1 for r in rs if r["type"]=="uu" and (r["final"]["uu"] or 0)>0),nuu=len([r for r in rs if r["type"]=="uu"]))
sizes=[("1.5B g1l","",), ("2.9B g1l","@2.9b"),("7.2B g1n","@7.2b"),("1.5B g1n","@g1n1.5b")]
out={}
print("size | C1 UU [CI] | C1ctrl UU | diff [CI] | UUnb(n) | broken C1/ctrl | intr C1 ctrl/ctl | >0 | cells | capable")
for name,t in sizes:
    c1,c0=stats("C1"+t),stats("C1ctrl"+t); d,dlo,dhi=paired("C1"+t,"C1ctrl"+t); w,nc=cellswon("C1"+t,"C1ctrl"+t)
    cap=c1["UU"]>=.40 and d>=.25 and dlo>.10 and w>=4
    capsimple=c1["UU"]>=.40 and d>=.25
    out[name]=dict(C1=c1,C1ctrl=c0,diff=[d,dlo,dhi],cells=f"{w}/{nc}",capable_full=cap,capable_simple=capsimple)
    print(f"{name} | {c1['UU']:.3f} [{c1['lo']:.3f},{c1['hi']:.3f}] | {c0['UU']:.3f} [{c0['lo']:.3f},{c0['hi']:.3f}] | {d:+.3f} [{dlo:+.3f},{dhi:+.3f}] | {c1['UUnb']:.3f}({c1['nnb']}) ctrl {c0['UUnb']:.3f}({c0['nnb']}) | {c1['broken']:.3f}/{c0['broken']:.3f} | {c1['intr']:.3f}/{c0['intr']:.3f} | {c1['nz']}/{c1['nuu']} ctrl {c0['nz']}/{c0['nuu']} | {w}/{nc} | simple {capsimple} full {cap}")
rel=paired("C1@g1n1.5b","C1")
print("release control g1n1.5B - g1l1.5B C1 UU diff",rel, "ctrl-diff", paired("C1ctrl@g1n1.5b","C1ctrl"))
for a in ("C1","C1@2.9b","C1@7.2b","C1@g1n1.5b"):
    print(a,{L:round(uum([r for r in br if r["arm"]==a and r["life"]==L]),3) for L in sorted({r["life"] for r in br})})
# brokenness by reason: empty
emp=defaultdict(int); tot=defaultdict(int)
for r in br:
    tot[r["arm"]]+=1
    if r["final"]["broken"]: emp[r["arm"]]+=1
print("broken counts",{a:(emp[a],tot[a]) for a in sorted(tot)})
json.dump(out,open("_scratch_uc/table_scale.json","w"),indent=1,default=str)
