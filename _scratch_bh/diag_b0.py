import sys,os,numpy as np,torch
sys.path[:0]=['.','plugins','..']
import hctx, episodes as ep
z=np.load('streams/s42_r0.1_n4166_i0.4_977_3906.npz'); S=z['S']; ev={k[3:]:z[k] for k in z.files if k.startswith('ev_')}
dev=torch.device('cuda')
lrn=hctx.OffLearner(16000,{},42,dev); lrn.load_state('states/B0fix1_A0_s42_end.pt')
T=64; St=torch.as_tensor(S,device=dev).long()
kind=ev['kind'];gap=ev['gap'];win=ev['window'];col=ev['col'];row=ev['row'];gold=ev['gold']
for w0,w1 in [(3000,3300)]:
  res={}
  lrn.prev=None
  for w in range(w0,w1):
    idx=np.where((win==w)&(kind==1))[0]
    want=[[int(row[i]),int(col[i])] for i in idx]
    lp=lrn.observe(St[:,w*T:w*T+T+1],want)
    for j,i in enumerate(idx):
        g=int(min(gap[i],3)); res.setdefault(g,[]).append((-float(lp[j,int(gold[i])]), int(lp[j].argmax())==int(gold[i]), float(lp[j,1586].exp())))
  for g,v in sorted(res.items()):
    a=np.array(v,float); print('gap<=',g,'n',len(a),'nll',a[:,0].mean().round(2),'top1',a[:,1].mean().round(3),'p_unk',a[:,2].mean().round(3))
