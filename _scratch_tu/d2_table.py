"""D2 scoring: per-arm table, C1 gain from the reader per cortex, guards. Evaluation only. Output _scratch_tu/d2_table.json"""
import json, random, socket
from collections import defaultdict
from brain.eval import uu_score as S
K="_scratch_data/lives/uu/keys/d2.key.json"; J="_scratch_tu/judge_d2/"
key=json.load(open(K)); j=[S.read_verdicts(J+f"judge{i}.json") for i in (1,2,3)]
rows,need,miss,bad=S.collect(key,*j)
print("host",socket.gethostname(),"missing",miss,"bad",bad,"provisional",len(need))
br=[r for r in rows if not r["calib"] and not r["dropped"]]
print("brain rows",len(br),"dropped",sum(1 for r in rows if r["dropped"] and not r["calib"]),"calib",sum(1 for r in rows if r["calib"]))
def kap(rs,fl,cats,w=None):
    a,b=S._kappa_pair(rs,fl,cats); k=S.cohen_kappa(a,b,w,cats); return (k,len(a),round(sum(1 for x,y in zip(a,b) if x==y)/max(1,len(a)),3))
out={"host":socket.gethostname(),"kappa":{}}
uuR=[r for r in br if r["type"]=="uu"]
out["kappa"]["uu_w"]=kap(uuR,"uu",[0,1,2],"linear"); print("uu wkappa",out["kappa"]["uu_w"])
for fl in ("intrusion","invention","stale","broken"):
    out["kappa"][fl]=kap(br,fl,[0,1]); print(fl,out["kappa"][fl], "positives j1/j2",sum(int(r["j1"][fl]) for r in br),sum(int(r["j2"][fl]) for r in br))
# gates on calibration
G=S.gates(br,[r for r in rows if r["calib"]],key,type("A",(),{"lives":"_scratch_data/lives","v2":None})(),"dev",bad)
for g in G: print("GATE",g)
out["gates"]=G
def uum(rs):
    v=[r["final"]["uu"]/2 for r in rs if r["type"]=="uu" and r["final"]["uu"] is not None]; return sum(v)/len(v) if v else None
def ctlm(rs):
    v=[r["final"]["intrusion"] for r in rs if r["type"]=="control"]; return sum(v)/len(v) if v else None
def brkm(rs):
    v=[r["final"]["broken"] for r in rs if r["type"] in("uu","control")]; return sum(v)/len(v) if v else None
def uunb(rs): return uum([r for r in rs if not r["final"]["broken"]])
by=defaultdict(dict)
for r in br: by[(r["life"],r["cp"],r["qid"])][r["arm"]]=r
def pdiff(a,b,fn,n=2000,clustered=True):
    ks=[k for k,v in by.items() if a in v and b in v]
    f=lambda sel:(lambda p,q: None if p is None or q is None else p-q)(fn([by[k][a] for k in sel]),fn([by[k][b] for k in sel]))
    pt=f(ks); rng=random.Random(0); vs=[]
    if clustered:
        L=sorted({k[0] for k in ks})
        for _ in range(n):
            s=[rng.choice(L) for _ in L]; x=f([k for l in s for k in ks if k[0]==l])
            if x is not None: vs.append(x)
    else:
        for _ in range(n):
            x=f([rng.choice(ks) for _ in ks])
            if x is not None: vs.append(x)
    vs.sort(); return pt,vs[int(.025*len(vs))],vs[int(.975*len(vs))]
def ci(a,fn,clustered=True):
    rs=[r for r in br if r["arm"]==a]; L=sorted({r["life"] for r in rs}); rng=random.Random(0); vs=[]
    for _ in range(2000):
        if clustered: s=[x for l in [rng.choice(L) for _ in L] for x in rs if x["life"]==l]
        else: s=[rng.choice(rs) for _ in rs]
        v=fn(s)
        if v is not None: vs.append(v)
    vs.sort(); return vs[int(.025*len(vs))],vs[int(.975*len(vs))]
arms=sorted({r["arm"] for r in br})
print("\narm | n_uu | UU [life-CI] | UUnb(n) | ctrl intr | broken(uu+ctl) | >0")
tab={}
for a in arms:
    rs=[r for r in br if r["arm"]==a]; lo,hi=ci(a,uum)
    nb=[r for r in rs if not r["final"]["broken"] and r["type"]=="uu"]
    tab[a]=dict(UU=uum(rs),lo=lo,hi=hi,UUnb=uunb(rs),n_nb=len(nb),n_uu=sum(1 for r in rs if r["type"]=="uu"),intr=ctlm(rs),broken=brkm(rs),
      nz=sum(1 for r in rs if r["type"]=="uu" and (r["final"]["uu"] or 0)>0),invention=S.rates(rs)["invention"],
      per_life={L:uum([r for r in rs if r["life"]==L]) for L in sorted({r["life"] for r in rs})})
    t=tab[a]; print(f"{a} | {t['n_uu']} | {t['UU']:.3f} [{t['lo']:.3f},{t['hi']:.3f}] | {t['UUnb']:.3f}({t['n_nb']}) | {t['intr']:.3f} | {t['broken']:.3f} | {t['nz']} | inv {t['invention']:.3f}")
out["arms"]=tab
cort={"g1n":("C1@g1n_base","C1@g1n_reader","C1ctrl@g1n_base","C1ctrl@g1n_reader"),
      "g1l":("C1","C1@g1l_reader","C1ctrl","C1ctrl@g1l_reader")}
out["cortex"]={}
for c,(b1,r1,b0,r0) in cort.items():
    gain=pdiff(r1,b1,uum); gainp=pdiff(r1,b1,uum,clustered=False)
    ctl_gain=pdiff(r0,b0,uum)
    net=pdiff(r1,r0,uum)
    ic=pdiff(r1,b1,ctlm,clustered=False); bk=pdiff(r1,b1,brkm,clustered=False)
    cells=defaultdict(lambda:defaultdict(list))
    for r in uuR:
        if r["arm"] in (b1,r1): cells[(r["life"],r["cp"])][r["arm"]].append(r["final"]["uu"]/2)
    w=sum(1 for v in cells.values() if sum(v[r1])/len(v[r1])>sum(v[b1])/len(v[b1])); 
    out["cortex"][c]=dict(R0=tab[b1],R1=tab[r1],C1ctrl_R0=tab[b0],C1ctrl_R1=tab[r0],gain_life=gain,gain_probe=gainp,ctrl_gain=ctl_gain,
        reader_minus_ctrl=net,intr_diff=ic,broken_diff=bk,cells_won=f"{w}/{len(cells)}")
    print(f"\n[{c}] C1 UU R0 {tab[b1]['UU']:.3f} -> R1 {tab[r1]['UU']:.3f}; gain {gain[0]:+.3f} life-CI [{gain[1]:+.3f},{gain[2]:+.3f}] probe-CI [{gainp[1]:+.3f},{gainp[2]:+.3f}]; cells won {w}/{len(cells)}")
    print(f"   C1ctrl R0 {tab[b0]['UU']:.3f} R1 {tab[r0]['UU']:.3f}; R1 C1-C1ctrl {net[0]:+.3f} [{net[1]:+.3f},{net[2]:+.3f}]")
    print(f"   ctrl intrusion R0 {tab[b1]['intr']:.3f} R1 {tab[r1]['intr']:.3f} diff {ic[0]:+.3f} [{ic[1]:+.3f},{ic[2]:+.3f}]; broken R0 {tab[b1]['broken']:.3f} R1 {tab[r1]['broken']:.3f} diff {bk[0]:+.3f}")
    print("   per-life UU R0",{k:round(v,3) for k,v in tab[b1]['per_life'].items()},"R1",{k:round(v,3) for k,v in tab[r1]['per_life'].items()})
# kind / cp breakdown
for a in ("C1@g1n_base","C1@g1n_reader","C1","C1@g1l_reader"):
    print(a,"by cp",{cp:round(uum([r for r in br if r["arm"]==a and r["cp"]==cp]),3) for cp in (7,14)})
json.dump(out,open("_scratch_tu/d2_table.json","w"),indent=1,default=str)
# extra: reader vs the unmatched old g1n base (no fake_think)
g=pdiff("C1@g1n_reader","C1@g1n1.5b",uum); print("\ng1n reader - old g1n base (unmatched) UU gain",g)
g2=pdiff("C1@g1n_base","C1@g1n1.5b",uum); print("fake_think base - old base",g2)
# nb-only paired comparison not defined (different items); report UUnb arms above
