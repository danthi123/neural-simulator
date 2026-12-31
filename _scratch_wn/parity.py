import sys, time, torch, torch.nn.functional as F
from reader import Read
d = torch.load('/home/dant123/Projects/sim/_scratch/wt-mixday/brain/experiments/results/rbench/s42.pt', weights_only=False, mmap=True)
print(type(d['rep']['off']), list(d['rep']['off'].keys())[:5], d['offsets']['ep:0'], str(d['ids']['ep:0'])[:80])
x = d['rep']['off']
R = Read()
for name in ['ep:0', 'ep:6', 'ep:16']:
    a, b = d['offsets'][name][:2]
    ref = x['res'][8][a:b].float()
    t = time.time(); got = R.rows(d['ids'][name])
    print(name, got.shape, ref.shape, float(F.cosine_similarity(got, ref, dim=1).min()), float((got-ref).abs().max()/ref.abs().max()), time.time()-t)
