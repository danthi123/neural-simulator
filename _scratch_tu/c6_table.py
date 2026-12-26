"""C6 scoring table (evaluation only): merges c6_score.json (seeds 43/44/100/101) and d3a_score.json (42/102). Applies C6_BARS.md. Output c6_table.json"""
import json,random,re
rows=[]
for f in ("_scratch_tu/c6_score.json","_scratch_tu/d3a_score.json"):
    rows+=[r for r in json.load(open(f))["rows"] if not r["calib"] and not r["dropped"]]
# reader arm per seed, same-host base per seed
RD={42:"C1@g1l_r42",102:"C1@g1l_r102",43:"C1@g1l_r43",44:"C1@g1l_r44",100:"C1@g1l_r100",101:"C1@g1l_r101"}
def sel(a,s): return [r for r in rows if r["arm"]==a and r["seed"]==s]
def uum(rs):
    v=[r["final"]["uu"]/2 for r in rs if r["type"]=="uu" and r["final"]["uu"] is not None]; return sum(v)/len(v)
def twm(rs):
    v=[r["final"]["uu"]/2 for r in rs if r["type"]=="uu-cued" and r["final"]["uu"] is not None]; return sum(v)/len(v)
def ctl(rs):
    v=[r["final"]["intrusion"] for r in rs if r["type"]=="control"]; return sum(v)/len(v)
def brk(rs):
    v=[r["final"]["broken"] for r in rs if r["type"] in("uu","control")]; return sum(v)/len(v)
by={}
for r in rows: by.setdefault((r["seed"],r["life"],r["cp"],r["qid"],r["type"]),{})[r["arm"]]=r
def pd(a,b,s,clustered,n=2000):
    ks=[k for k,v in by.items() if a in v and b in v and k[0]==s and k[4]=="uu" and v[a]["final"]["uu"] is not None and v[b]["final"]["uu"] is not None]
    f=lambda S:uum([by[k][a] for k in S])-uum([by[k][b] for k in S])
    pt=f(ks);rng=random.Random(0);vs=[];L=sorted({k[1] for k in ks})
    for _ in range(n):
        S=[k for l in [rng.choice(L) for _ in L] for k in ks if k[1]==l] if clustered else [rng.choice(ks) for _ in ks]
        vs.append(f(S))
    vs.sort();return pt,vs[int(.025*n)],vs[int(.975*n)]
nll={}
for s in (43,44,100,101):
    c=json.load(open(f"_scratch_tu/res_c6/c6_s{s}/reader_s{s}_train_log.json"))["checks"]["nll"]
    nll[s]=(c["switchboard"]["delta"],c["bnc_spoken"]["delta"])
for s,f in ((42,"_scratch_tu/res/train_reader_g1l15.log"),(102,"_scratch_tu/res_d3a/train_reader_g1l15_s102.log")):
    t=open(f).read(); m=re.search(r'\[reader\] checks (\{.*)',t); c=json.loads(m.group(1))["nll"]
    nll[s]=(c["switchboard"]["delta"],c["bnc_spoken"]["delta"])
out={};npass=0;gok=True
print("seed|UU base|UU reader|gain|wide CI|P1|C1ctrl UU|intr r/b|P2|broken r/b|P3|NLL sb/bnc|NLLok|twin b->r")
for s in (42,43,44,100,101,102):
    a=RD[s];b="C1@g1l_base";ca=a.replace("C1@","C1ctrl@")
    p=pd(a,b,s,True);q=pd(a,b,s,False);lo=min(p[1],q[1]);hi=max(p[2],q[2]);g=p[0]
    P1=g>=0.10 and lo>0
    c1c=uum(sel(ca,s));ir,ib=ctl(sel(a,s)),ctl(sel(b,s));P2=c1c<=0.05 and ir<=ib+0.05
    br,bb=brk(sel(a,s)),brk(sel(b,s));P3=br<=bb+0.02
    n1,n2=nll[s];NL=n1<=0.05 and n2<=0.05
    npass+=P1;gok&=(P2 and P3 and NL)
    out[s]=dict(uu_base=uum(sel(b,s)),uu_r=uum(sel(a,s)),gain=g,lo=lo,hi=hi,life_ci=p[1:],probe_ci=q[1:],P1=P1,c1ctrl=c1c,intr_r=ir,intr_b=ib,P2=P2,brk_r=br,brk_b=bb,P3=P3,nll=(n1,n2),NLL_ok=NL,twin_b=twm(sel(b,s)),twin_r=twm(sel(a,s)))
    print(f"{s}|{uum(sel(b,s)):.3f}|{uum(sel(a,s)):.3f}|{g:+.3f}|[{lo:+.3f},{hi:+.3f}] life{tuple(round(x,3) for x in p[1:])} probe{tuple(round(x,3) for x in q[1:])}|{P1}|{c1c:.3f}|{ir:.3f}/{ib:.3f}|{P2}|{br:.3f}/{bb:.3f}|{P3}|{n1:+.3f}/{n2:+.3f}|{NL}|{twm(sel(b,s)):.3f}->{twm(sel(a,s)):.3f}")
v="CONFIRM" if npass>=5 and gok else ("REFUTED" if npass<=2 else "NARROWED")
print("P1 seeds",npass,"guards all ok",gok,"VERDICT",v)
out["verdict"]=v;out["npass"]=npass;out["guards_ok"]=gok
json.dump(out,open("_scratch_tu/c6_table.json","w"),indent=1)
