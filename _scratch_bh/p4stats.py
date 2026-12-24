import sys,os,numpy as np
sys.path[:0]=['_scratch_bh','_scratch_bh/plugins','.']
import controls as C, episodes as ep, argparse
D,voc,_=C.load_all()
a=argparse.Namespace(name='P4',tokens=16000000,r_infant=0.4,inf_end=977,p_answerable=0.85,dens=1.0)
S,it,info=C.build_stream(a,D,voc)
# need ev table: regenerate with same patches (build_stream returns only items); recompute via events
import types
old=(ep.R_INFANT,ep.INF_END,ep.RAMP_END,ep.draw_gap); orig=ep.draw_gap
ep.R_INFANT,ep.INF_END,ep.RAMP_END=0.4,977,3906
def dg(rng,w):
    if w<=ep.INF_END: return int(rng.integers(0,2)) if rng.random()<0.85 else int(rng.integers(2,9))
    return orig(rng,w)
ep.draw_gap=dg
S,ev=ep.gen_stream(D['S'],voc,42,3906)
kind=ev['kind'];gap=ev['gap'];win=ev['window'];col=ev['col'];tw=ev['tell_win'];tc=ev['tell_col']
q=(kind==ep.KIND['query'])
for lo,hi in ((0,977),(977,1953),(1953,3906)):
    m=q&(win>=lo)&(win<hi); ans=m&(gap<=1)
    dist=(win[ans]*64+col[ans])-(tw[ans]*64+tc[ans])
    nr=64*(hi-lo)
    print(lo,hi,'queries/rowwin',m.sum()/nr,'answerable(gap<=1)/rowwin',ans.sum()/nr,'per step',ans.sum()/(hi-lo),
          'dist median',np.median(dist),'p90',np.percentile(dist,90),
          'never/rowwin',((kind==ep.KIND['never'])&(win>=lo)&(win<hi)).sum()/nr,
          'tell frac of tokens? n events',((win>=lo)&(win<hi)).sum()/nr)
