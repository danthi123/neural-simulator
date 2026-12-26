"""D3-B lived scoring + V2 C1 scoring (evaluation only). Reads uu_score json rows. Bars: D3_BARS.md section B, V2_BARS.md section C.
usage: python _scratch_tu/d3b_table.py d3b|v2"""
import json, random, sys
from collections import defaultdict
mode=sys.argv[1]
d=json.load(open(f"_scratch_tu/{mode}_score.json")); rows=[r for r in d["rows"] if not r["calib"] and not r["dropped"]]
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
out={}
if mode=="d3b":
    arms=["intact","hippocampus-off","consolidated-off","both-off"]
    print("brain|arm|n_uu|UU(cp7+14)|UU(cp14)|UU(cp7)|ctl intr|ctl invent|broken|nonzero uu")
    T={}
    for b in "RD":
        for a in arms:
            rs=sel(f"{b}:{a}")
            T[f"{b}:{a}"]=dict(n=sum(r['type']=='uu' for r in rs),UU=uu(rs),UU14=uu([r for r in rs if r["cp"]==14]),UU7=uu([r for r in rs if r["cp"]==7]),intr=ctl(rs,"intrusion"),inv=ctl(rs,"invention"),brk=brk(rs),
              nz=sum(1 for r in rs if r["type"]=="uu" and (r["final"]["uu"] or 0)>0))
            t=T[f"{b}:{a}"]; print(f"{b}|{a}|{t['n']}|{t['UU']:.3f}|{t['UU14']:.3f}|{t['UU7']:.3f}|{t['intr']:.3f}|{t['inv']:.3f}|{t['brk']:.3f}|{t['nz']}")
    out["T"]=T
    print("\nper life UU intact / both-off (cp7+14, seeds pooled)")
    for L in sorted({r["life"] for r in rows}):
        print(L,{f"{b}:{a}":round(uu([r for r in sel(f'{b}:{a}') if r['life']==L]),3) for b in "RD" for a in ("intact","both-off")})
    pe=lambda b,a:[r for r in sel(f"{b}:{a}")]
    print("\nBL1  M(R)=UU(R intact)-UU(R both-off):",G(diff("R:intact","R:both-off")))
    print("     M(D):",G(diff("D:intact","D:both-off")))
    print("     M(R) cp14 only:",G(diff("R:intact","R:both-off",lambda k:k[2]==14)),"| M(D) cp14:",G(diff("D:intact","D:both-off",lambda k:k[2]==14)))
    print("BL2  M(R)-M(D):",G(ddiff("R:intact","R:both-off","D:intact","D:both-off")))
    print("     UU(R intact)-UU(D intact) (unpaired probes are the same keys):",G(diff("R:intact","D:intact")))
    print("BL6  UU(R both-off)-UU(D both-off):",G(diff("R:both-off","D:both-off")))
    print("     UU(R hipp-off)-UU(D hipp-off):",G(diff("R:hippocampus-off","D:hippocampus-off")))
    print("     UU(R cons-off)-UU(D cons-off):",G(diff("R:consolidated-off","D:consolidated-off")))
    # BL3
    ri=sel("R:intact");di=sel("D:intact");rb=sel("R:both-off")
    print(f"BL3  ctl intrusion R intact {ctl(ri,'intrusion'):.3f} vs D intact {ctl(di,'intrusion'):.3f} (diff {ctl(ri,'intrusion')-ctl(di,'intrusion'):+.3f}); R intact - R both-off {ctl(ri,'intrusion')-ctl(rb,'intrusion'):+.3f}; n ctl {sum(r['type']=='control' for r in ri)}")
    print(f"BL5  broken R intact {brk(ri):.3f} vs D intact {brk(di):.3f} (diff {brk(ri)-brk(di):+.3f}); both-off R {brk(rb):.3f} vs D {brk(sel('D:both-off')):.3f}")
    # V5 floor by hand (scorer's V5 not-run: arm prefix R:/D: hides 'both-off')
    gen=[r for r in d["rows"] if r["arm"]=="ref:generic" and r["type"]=="uu" and r["final"]["uu"] is not None]
    fg=sum(r["final"]["uu"]/2 for r in gen)/len(gen)
    print(f"V5 (manual) F_gen {fg:.3f}; UU(R both-off)-F_gen {T['R:both-off']['UU']-fg:+.3f}; D {T['D:both-off']['UU']-fg:+.3f}")
    # by seed
    print("\nby eval seed: M(R), M(D), UU intact")
    for s in (42,102):
        print(s,"M(R)",G(diff("R:intact","R:both-off",lambda k,s=s:k[0]==s))[:7],"M(D)",G(diff("D:intact","D:both-off",lambda k,s=s:k[0]==s))[:7],
              "UUi R/D",round(uu([r for r in ri if r["seed"]==s]),3),round(uu([r for r in di if r["seed"]==s]),3))
    json.dump(out,open("_scratch_tu/d3b_table.json","w"),indent=1,default=str)
else:
    # arms are base/r42/r102/v2 names: print them
    arms=sorted({(r["arm"],r["seed"]) for r in rows}); print(sorted({r["arm"] for r in rows}))
    print("arm|seed|n_uu|UU|twin|ctlUU(C1ctrl)|intr|inv|broken|nz")
    def twm(rs): v=[r["final"]["uu"]/2 for r in rs if r["type"]=="uu-cued" and r["final"]["uu"] is not None]; return sum(v)/len(v) if v else None
    for a,s in arms:
        rs=sel(a,seed=s); print(f"{a}|{s}|{sum(r['type']=='uu' for r in rs)}|{uu(rs):.3f}|{F(twm(rs))}|-|{ctl(rs,'intrusion'):.3f}|{ctl(rs,'invention'):.3f}|{brk(rs):.3f}|{sum(1 for r in rs if r['type']=='uu' and (r['final']['uu'] or 0)>0)}")
    print()
    for tr in ("v2r42","v2r102"):
        for s in (42,102):
            c=f"C1@g1l_{tr}"; b="C1@g1l_base"; v1=f"C1@g1l_r{tr[3:]}"
            print(f"C1 {tr} seed{s}: gain vs base {G(diff(c,b,lambda k,s=s:k[0]==s))}")
            print(f"   C3 vs v1 same train seed: {G(diff(c,v1,lambda k,s=s:k[0]==s))}")
            rc,rb=sel(c,seed=s),sel(b,seed=s); cc=sel(f"C1ctrl@g1l_{tr}",seed=s)
            ib=ctl(rb,'intrusion'); 
            print(f"   guards: C1ctrl UU {uu(cc):.3f} (<=.05 {uu(cc)<=.05}); ctl intr {ctl(rc,'intrusion'):.3f} vs base {ib:.3f} diff {ctl(rc,'intrusion')-ib:+.3f} (<=+.05 {ctl(rc,'intrusion')-ib<=.05}); broken {brk(rc):.4f} vs base {brk(rb):.4f} diff {brk(rc)-brk(rb):+.4f} (<=+.02 {brk(rc)-brk(rb)<=.02+1e-9}); broken uu-only {brk([r for r in rc if r['type']=='uu']):.3f} vs {brk([r for r in rb if r['type']=='uu']):.3f}")
    # pooled over two seeds per reader
    for tr in ("v2r42","v2r102"):
        c=f"C1@g1l_{tr}"
        print(f"pooled {tr}: gain {G(diff(c,'C1@g1l_base'))}; broken {brk(sel(c)):.4f} vs base {brk(sel('C1@g1l_base')):.4f}; intr {ctl(sel(c),'intrusion'):.3f} vs {ctl(sel('C1@g1l_base'),'intrusion'):.3f}; C1ctrl UU {uu(sel('C1ctrl@g1l_'+tr)):.3f}")
    for tr in ("r42","r102"): print(f"pooled v1 {tr}: UU {uu(sel('C1@g1l_'+tr)):.3f}")
    print("twin UU:", {a:round(sum(r['final']['uu']/2 for r in sel(a) if r['type']=='uu-cued' and r['final']['uu'] is not None)/max(1,sum(1 for r in sel(a) if r['type']=='uu-cued' and r['final']['uu'] is not None)),3) for a in ('C1@g1l_base','C1@g1l_r42','C1@g1l_r102','C1@g1l_v2r42','C1@g1l_v2r102')})
