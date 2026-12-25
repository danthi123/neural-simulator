"""D3-A scoring table (evaluation only). Reads the scorer json rows (already adjudicated). Output _scratch_tu/d3a_table.json"""
import json, random, socket
from collections import defaultdict
d=json.load(open("_scratch_tu/d3a_score.json")); rows=d["rows"]
br=[r for r in rows if not r["calib"] and not r["dropped"]]
FLAG=("L-dev-04","u_25_01")
def uum(rs,excl=False):
    v=[r["final"]["uu"]/2 for r in rs if r["type"]=="uu" and r["final"]["uu"] is not None and not (excl and (r["life"],r["qid"])==FLAG)]
    return sum(v)/len(v) if v else None
def twm(rs):
    v=[r["final"]["uu"]/2 for r in rs if r["type"]=="uu-cued" and r["final"]["uu"] is not None]; return sum(v)/len(v) if v else None
def ctl(rs,k="intrusion"):
    v=[r["final"][k] for r in rs if r["type"]=="control"]; return sum(v)/len(v) if v else None
def brk(rs):
    v=[r["final"]["broken"] for r in rs if r["type"] in("uu","control")]; return sum(v)/len(v) if v else None
def sel(a,s): return [r for r in br if r["arm"]==a and r["seed"]==s]
by=defaultdict(dict)
for r in br: by[(r["seed"],r["life"],r["cp"],r["qid"],r["type"])][r["arm"]]=r
def pd(a,b,s,fn,clustered=True,n=2000):
    ks=[k for k,v in by.items() if a in v and b in v and k[0]==s]
    f=lambda S:(lambda p,q:None if p is None or q is None else p-q)(fn([by[k][a] for k in S]),fn([by[k][b] for k in S]))
    pt=f(ks); rng=random.Random(0); vs=[]
    L=sorted({k[1] for k in ks})
    for _ in range(n):
        if clustered:
            S=[k for l in [rng.choice(L) for _ in L] for k in ks if k[1]==l]
        else: S=[rng.choice(ks) for _ in ks]
        x=f(S)
        if x is not None: vs.append(x)
    vs.sort(); return pt,vs[int(.025*len(vs))],vs[int(.975*len(vs))]
def wide(a,b,s,fn):
    p=pd(a,b,s,fn,True); q=pd(a,b,s,fn,False); return (p[0],min(p[1],q[1]),max(p[2],q[2]),p[1:],q[1:])
out={"host":socket.gethostname(),"arms":{}}
arms=sorted({(r["arm"],r["seed"]) for r in br})
print("arm|seed|UU|UU-excl-flag|UUnb(n)|nz|twinUU|ctrl intr|broken|invention|per-life")
for a,s in arms:
    rs=sel(a,s); nb=[r for r in rs if not r["final"]["broken"] and r["type"]=="uu"]
    t=dict(UU=uum(rs),UUx=uum(rs,True),UUnb=uum([r for r in rs if not r["final"]["broken"]]),n_nb=len(nb),nz=sum(1 for r in rs if r["type"]=="uu" and (r["final"]["uu"] or 0)>0),
      twin=twm(rs),intr=ctl(rs),broken=brk(rs),inv=ctl(rs,"invention"),
      brk_uu=brk([r for r in rs if r["type"]=="uu"]),
      pl={L:uum([r for r in rs if r["life"]==L]) for L in sorted({r["life"] for r in rs})})
    out["arms"][f"{a}|{s}"]=t
    f=lambda x:"na" if x is None else f"{x:.3f}"
    print(f"{a}|{s}|{f(t['UU'])}|{f(t['UUx'])}|{f(t['UUnb'])}({t['n_nb']})|{t['nz']}|{f(t['twin'])}|{f(t['intr'])}|{f(t['broken'])}|{f(t['inv'])}|{ {k:round(v,3) for k,v in t['pl'].items()} }")
# gains
G={}
def gain(tag,r,b,s):
    g=wide(r,b,s,uum); gt=wide(r,b,s,twm) if False else None
    G[tag]=dict(gain=g[0],lo=g[1],hi=g[2],life_ci=g[3],probe_ci=g[4]); print(f"GAIN {tag}: {g[0]:+.3f} wide[{g[1]:+.3f},{g[2]:+.3f}] life{tuple(round(x,3) for x in g[3])} probe{tuple(round(x,3) for x in g[4])}")
for s in (42,102):
    gain(f"g1l r42-base s{s}","C1@g1l_r42","C1@g1l_base",s); gain(f"g1l r102-base s{s}","C1@g1l_r102","C1@g1l_base",s)
gain("g1n nft","C1@g1n_reader_nft","C1@g1n_base_nft",42); gain("g1n ft","C1@g1n_reader_ft","C1@g1n_base_ft",42)
# twin-gain vs uncued gain on matched pairs (A5)
print("\nA5 twin vs uncued: reader arm | seed | uncued UU(matched) base->reader | twin UU base->reader | gain unc | gain twin | ratio")
def matched(a,s):
    tw=[r for r in br if r["arm"]==a and r["seed"]==s and r["type"]=="uu-cued"]
    ids={(r["life"],r["twin_of"]) for r in tw}
    unc=[r for r in br if r["arm"]==a and r["seed"]==s and r["type"]=="uu" and (r["life"],r["qid"]) in ids]
    return uum(unc),twm(tw),len(unc),len(tw)
A5={}
for ra,ba,s in [("C1@g1l_r42","C1@g1l_base",42),("C1@g1l_r42","C1@g1l_base",102),("C1@g1l_r102","C1@g1l_base",42),("C1@g1l_r102","C1@g1l_base",102),
                ("C1@g1n_reader_nft","C1@g1n_base_nft",42),("C1@g1n_reader_ft","C1@g1n_base_ft",42)]:
    u1,t1,nu,nt=matched(ra,s); u0,t0,_,_=matched(ba,s); gu=u1-u0; gt=t1-t0
    A5[f"{ra}|{s}"]=dict(unc_base=u0,unc_r=u1,tw_base=t0,tw_r=t1,gain_unc=gu,gain_tw=gt,n=nu,nt=nt)
    print(f"{ra}|{s}| {u0:.3f}->{u1:.3f} | {t0:.3f}->{t1:.3f} | {gu:+.3f} | {gt:+.3f} | {('na' if gt<=0 else round(gu/gt,2))} (n unc {nu}, twin {nt})")
out["A5"]=A5; out["gains"]=G
# A3 non-broken restricted
nb={}
for ra,ba in [("C1@g1n_reader_nft","C1@g1n_base_nft"),("C1@g1n_reader_ft","C1@g1n_base_ft")]:
    x=uum([r for r in sel(ra,42) if not r["final"]["broken"]]); y=uum([r for r in sel(ba,42) if not r["final"]["broken"]])
    nb[ra]=(x,y); print("nonbroken UU",ra,x,"vs",ba,y)
out["nb"]=nb
# A4 guards per reader arm vs base pooled over cells (use control rows + C1ctrl UU)
print("\nA4 guards: arm|seed| C1ctrl UU | ctrl intr (C1) reader vs base | broken diff")
A4={}
for ra,ba,s in [("r42","base",42),("r42","base",102),("r102","base",42),("r102","base",102)]:
    ca=f"C1ctrl@g1l_{ra}";cb=f"C1ctrl@g1l_{ba}";a=f"C1@g1l_{ra}";b=f"C1@g1l_{ba}"
    A4[f"{ra}|{s}"]=dict(c1ctrl=uum(sel(ca,s)),intr_r=ctl(sel(a,s)),intr_b=ctl(sel(b,s)),brk_r=brk(sel(a,s)),brk_b=brk(sel(b,s)),
      intr_ctrlarm_r=ctl(sel(ca,s)),intr_ctrlarm_b=ctl(sel(cb,s)))
    print(ra,s,{k:round(v,3) for k,v in A4[f"{ra}|{s}"].items()})
for ra,ba,ca in [("C1@g1n_reader_nft","C1@g1n_base_nft","C1ctrl@g1n_reader_nft"),("C1@g1n_reader_ft","C1@g1n_base_ft","C1ctrl@g1n_reader_ft")]:
    A4[ra]=dict(c1ctrl=uum(sel(ca,42)),intr_r=ctl(sel(ra,42)),intr_b=ctl(sel(ba,42)),brk_r=brk(sel(ra,42)),brk_b=brk(sel(ba,42)))
    print(ra,{k:round(v,3) for k,v in A4[ra].items()})
out["A4"]=A4
json.dump(out,open("_scratch_tu/d3a_table.json","w"),indent=1,default=str)
