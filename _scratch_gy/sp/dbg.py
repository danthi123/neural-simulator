import sys, time, numpy as np, torch, math
from brain.experiments import growth_yardstick as gy
from brain.experiments.growth_sparse import SparseLearner
torch.set_num_threads(8)
lr=float(sys.argv[1]); n=int(sys.argv[2]); k=int(sys.argv[3]); nw=int(sys.argv[4])
z=np.load('_scratch_gy/data.npz'); tr=z['train'][:64*64*65*1+10]
S=torch.as_tensor(tr[:64*(len(tr)//64)].reshape(64,-1).astype(np.int64))
V=16384
sl=SparseLearner(n,V,k,128,64,lr,0.05,42,'cpu',store=torch.float32,logp_uni=np.full(V,-math.log(V)))
t0=time.time()
for w in range(nw):
    ce=sl.step(S[:,w*64:w*64+65]); 
    if w%5==0 or w==nw-1: print(w,round(float(ce),3),round(time.time()-t0),'|Wout|',float(sl.net.WT.abs().max()),'|c|',float(sl.net.c.abs().max()),flush=True)
