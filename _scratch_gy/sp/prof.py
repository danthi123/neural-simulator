import os, sys, math, time, json, numpy as np, torch
os.environ["SPARSE_PROFILE"]="1"
from brain.experiments.growth_sparse import SparseLearner
n,k,blk,store=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
V=16384; torch.backends.cuda.matmul.allow_tf32=True
z=np.load('_scratch_gy/data.npz'); tr=z['train'][:64*64*40+64*40]
S=torch.as_tensor(tr[:64*(len(tr)//64)].reshape(64,-1).astype(np.int64),device='cuda')
sl=SparseLearner(n,V,k,128,blk,0.001,0.05,42,'cuda',store=torch.bfloat16 if store=='bf16' else torch.float32,logp_uni=np.full(V,-math.log(V)))
for w in range(6): sl.step(S[:,w*64:w*64+65])
sl.prof.clear(); torch.cuda.synchronize(); t0=time.time()
for w in range(6,26): sl.step(S[:,w*64:w*64+65])
torch.cuda.synchronize()
print(json.dumps({"n":n,"k":k,"block":blk,"store":store,"s_per_window":(time.time()-t0)/20,"prof_s_per_window":{a:b/20 for a,b in sl.prof.items()},"peak_gb":torch.cuda.max_memory_allocated()/2**30}))
