import json,glob,os,math,sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import flops as FL
def load(p):
    d=json.load(open(p)); return {c['tokens']:c['heldout'] for c in d['checkpoints']}, d
def near(h,m):
    ks=sorted(h); k=min(ks,key=lambda t:abs(t-m*1e6)); return h[k],k
R=[('tfm_small_full_s42','fill/tfm_small_full_s42.json'),('eprop n1024 lr0.001','../_scratch_gy/full/eprop_kp_E_n1024_lr0.001_s42.json')]
for p in sorted(glob.glob('fill/*_full_s42.json')):
    n=os.path.basename(p)[:-5]
    if n!='tfm_small_full_s42': R.append((n,p))
def fl(pt):
    if not pt: return ' n/a | n/a | n/a | n/a |'
    a=[x for x in pt if x['tokens']==16000000]; l=pt[-1]
    return f" {l['tfm_passes_per_tok']:.2f} | {l['opt_steps_per_Mtok']:.0f} | {a[0]['flops']/1e15:.2f} | {l['flops']/1e15:.2f} |" if a else ' n/a | n/a | n/a | n/a |'
if not os.path.exists('fill/g4c4_full_s42.json') and os.path.exists('fill/g4c4_full_s42.json.partial'): R.append(('g4c4_full_s42 (PARTIAL)','fill/g4c4_full_s42.json.partial'))
rows=[];ts=None
out=["# Full-stream follow-up (seed 42)\n","Held-out NLL (nats/word). slope = mean NLL change per doubling over 16/32/64M (more negative = still improving). Last = final checkpoint.\n",
"| run | 8M | 16M | 32M | 64M | last (tokens) | slope16-64 | vs tfm_small last | flag | tfm passes/tok | opt steps/Mtok | PFLOPs@16M | PFLOPs@last |","|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
data=[]
for n,p in R:
    try: h,d=load(p)
    except Exception as e: continue
    sp=FL.spec_for(n,d)
    if 'plugin_info' not in d and 'g4c4' in n: d['plugin_info']=json.load(open('g4/g4c4.json'))['plugin_info']; sp=FL.spec_for(n,d)
    try: pt=FL.points(d,sp)['checkpoints'] if (sp['tfm'] or sp['eprop']) else None
    except Exception: pt=None
    data.append((n,h,pt))
ref=dict((a,b) for a,b,_ in data).get('tfm_small_full_s42')
for n,h,pt in data:
    v=[near(h,m)[0] for m in (8,16,32,64)]
    lk=max(h); last=h[lk]
    sl=(v[3]-v[1])/2 if v[3] and v[1] else float('nan')
    d=last-near(ref,lk/1e6)[0] if ref else float('nan')
    flag='AHEAD of tfm_small' if d<-0.005 and n!='tfm_small_full_s42' and 'eprop' not in n else ''
    out.append(f"| {n} | {v[0]:.3f} | {v[1]:.3f} | {v[2]:.3f} | {v[3]:.3f} | {last:.3f} ({lk/1e6:.1f}M) | {sl:+.3f} | {d:+.3f} | {flag} |{fl(pt)}")
open('FULLSTREAM.md','w').write('\n'.join(out)+'\n'); print('\n'.join(out))
