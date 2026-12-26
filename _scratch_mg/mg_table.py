"""D3-B lived scoring + V2 C1 scoring (evaluation only). Reads uu_score json rows. Bars: D3_BARS.md section B, V2_BARS.md section C.
usage: python _scratch_tu/d3b_table.py d3b|v2"""
import json, random, sys
from collections import defaultdict
mode="cs"
d=json.load(open("_scratch_mg/mg_score.json")); rows=[r for r in d["rows"] if not r["calib"] and not r["dropped"]]
def uu(rs): v=[r["final"]["uu"]/2 for r in rs if r["type"]=="uu" and r["final"]["uu"] is not None]; return sum(v)/len(v) if v else None
def ctl(rs,k): v=[r["final"][k] for r in rs if r["type"]=="control"]; return sum(v)/len(v) if v else None
def brk(rs): v=[r["final"]["broken"] for r in rs if r["type"] in("uu","control")]; return sum(v)/len(v) if v else None
def sel(a,**kw): return [r for r in rows if r["arm"]==a and all(r[k]==v for k,v in kw.items())]
def key(r): return (r["seed"],r["life"],r["cp"],r["qid"],r["type"])
def bootstrap(pairs_fn, ks, n=2000):
    """pairs_fn(keyset)->stat. returns pt, wide lo, hi, life-ci, probe-ci"""
    pt=pairs_fn(ks); out={}
    for name,clu in (("life",True),("probe",False)):
        rng=random.Random(0); vs=[]
        L=sorted({k[1] for k in ks})
        for _ in range(n):
            S=[k for l in [rng.choice(L) for _ in L] for k in ks if k[1]==l] if clu else [rng.choice(ks) for _ in ks]
            x=pairs_fn(S)
            if x is not None: vs.append(x)
        vs.sort(); out[name]=(vs[int(.025*len(vs))],vs[int(.975*len(vs))])
    lo=min(out["life"][0],out["probe"][0]); hi=max(out["life"][1],out["probe"][1])
    return pt,lo,hi,out["life"],out["probe"]
by=defaultdict(dict)
for r in rows: by[key(r)][r["arm"]]=r
def mean_of(keys,arm,typ="uu"):
    v=[by[k][arm]["final"]["uu"]/2 for k in keys if k[4]==typ and arm in by[k] and by[k][arm]["final"]["uu"] is not None]
    return sum(v)/len(v) if v else None
def diff(a,b,pool=None):
    ks=[k for k,v in by.items() if k[4]=="uu" and a in v and b in v and v[a]["final"]["uu"] is not None and v[b]["final"]["uu"] is not None and (pool is None or pool(k))]
    return bootstrap(lambda S:(lambda x,y:None if x is None or y is None else x-y)(mean_of(S,a),mean_of(S,b)),ks)
def ddiff(a1,b1,a2,b2,pool=None):
    ks=[k for k,v in by.items() if k[4]=="uu" and all(x in v and v[x]["final"]["uu"] is not None for x in (a1,b1,a2,b2)) and (pool is None or pool(k))]
    f=lambda S:(lambda p,q,r_,s:None if None in (p,q,r_,s) else (p-q)-(r_-s))(mean_of(S,a1),mean_of(S,b1),mean_of(S,a2),mean_of(S,b2))
    return bootstrap(f,ks)
F=lambda x:"na" if x is None else f"{x:+.3f}"
G=lambda t:f"{F(t[0])} [{F(t[1])},{F(t[2])}] (life {F(t[3][0])},{F(t[3][1])}; probe {F(t[4][0])},{F(t[4][1])})"
F=lambda x:"na" if x is None else f"{x:+.3f}"
G=lambda t:f"{F(t[0])} [{F(t[1])},{F(t[2])}] (life {F(t[3][0])},{F(t[3][1])}; probe {F(t[4][0])},{F(t[4][1])})"
arms=["intact","intact-nogist","hippocampus-off","consolidated-off","both-off"]
P=["RG","DG","R2","D"]
print("run|arm|n_uu|UU|UU cp14|ctl intr|ctl invent|broken(uu+ctl)|broken uu|nz uu")
for b in P:
    for a in arms:
        rs=sel(f"{b}:{a}")
        if not rs: continue
        print(f"{b}|{a}|{sum(r['type']=='uu' for r in rs)}|{uu(rs):.3f}|{uu([r for r in rs if r['cp']==14]):.3f}|{ctl(rs,'intrusion'):.3f}|{ctl(rs,'invention'):.3f}|{brk(rs):.3f}|{brk([r for r in rs if r['type']=='uu']):.3f}|{sum(1 for r in rs if r['type']=='uu' and (r['final']['uu'] or 0)>0)}")
print("\nper life UU intact")
for L in sorted({r["life"] for r in rows}):
    print(L,{f"{b}":round(uu([r for r in sel(f'{b}:intact') if r['life']==L]),3) for b in P})
for nm,a,b in [("G1 RG-R2 intact","RG:intact","R2:intact"),("G5 RG intact - intact-nogist","RG:intact","RG:intact-nogist"),("DG-D intact","DG:intact","D:intact"),("DG intact - nogist","DG:intact","DG:intact-nogist"),
  ("RG-D intact","RG:intact","D:intact"),("RG both-off - R2 both-off","RG:both-off","R2:both-off"),("DG both-off - D both-off","DG:both-off","D:both-off"),("RG hipp-off - R2","RG:hippocampus-off","R2:hippocampus-off"),("RG cons-off - R2","RG:consolidated-off","R2:consolidated-off"),("R2-D intact","R2:intact","D:intact"),("RG nogist - R2 intact (trunk effect)","RG:intact-nogist","R2:intact")]:
    print(nm,G(diff(a,b)))
for b,r in (("RG","R2"),("DG","D"),("RG","RG:nogist")):
    pass
for b,r in (("RG:intact","R2:intact"),("DG:intact","D:intact"),("RG:intact","RG:intact-nogist"),("DG:intact","DG:intact-nogist")):
    i,j=sel(b),sel(r)
    print(f"{b} vs {r}: ctl intr {ctl(i,'intrusion'):.3f} vs {ctl(j,'intrusion'):.3f} diff {ctl(i,'intrusion')-ctl(j,'intrusion'):+.3f}; broken {brk(i):.3f} vs {brk(j):.3f} diff {brk(i)-brk(j):+.3f}")
gen=[r for r in d["rows"] if r["arm"]=="ref:generic" and r["type"]=="uu" and r["final"]["uu"] is not None]
fg=sum(r["final"]["uu"]/2 for r in gen)/len(gen); print("F_gen",fg)
# score dump for retention
sc={}
for r in rows:
    if r["type"]=="uu" and r["final"]["uu"] is not None:
        a=r["arm"]; sc[f"{r['life']}|{r['cp']}|{a}|{r['qid']}"]=r["final"]["uu"]
json.dump(sc,open("_scratch_mg/mg_scores_flat.json","w"))
