import sys,numpy as np
sys.path[:0]=['.','plugins','..']
z=np.load('streams/s42_r0.1_n4166_i0.4_977_3906.npz'); S=z['S']; ev={k[3:]:z[k] for k in z.files if k.startswith('ev_')}
d=np.load('../_scratch_gy/data.npz'); i2w=[str(w) for w in d['i2w']]
dec=lambda t:' '.join(i2w[x] if x<15850 else '<n%d>'%(x-15850) for x in t)
w=3000
idx=[i for i in range(len(ev['row'])) if ev['window'][i]==w+0 and ev['kind'][i]==1 and ev['gap'][i]<=1][:3]
for i in idx:
    r=ev['row'][i]; print('gap',ev['gap'][i],'gold',i2w[ev['gold'][i]],'tellwin',ev['tell_win'][i],'col',ev['col'][i])
    tw=ev['tell_win'][i]
    for ww in range(tw,w+1): print(ww, dec(S[r,ww*64:ww*64+65]))
