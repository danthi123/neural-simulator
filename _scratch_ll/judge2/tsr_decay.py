import torch,sys
sd=torch.load(sys.argv[1],map_location='cpu',mmap=True,weights_only=True)
ks=sorted([k for k in sd if k.endswith('att.w0')],key=lambda s:int(s.split('.')[1]))
tot=0;k1=0;k2=0;en=[]
for k in ks:
  f=torch.exp(32*(-0.606531*torch.sigmoid(sd[k].float().flatten())))
  tot+=f.numel();k1+=(f>0.1).sum().item();k2+=(f>0.01).sum().item();en.append(round(f.pow(2).mean().sqrt().item(),3))
print('layers',len(ks),'ch',tot,'f>0.1',round(k1/tot,3),'f>0.01',round(k2/tot,3));print('rms per layer',en)
