import json,sys
sys.path.insert(0,'.')
from brain.eval.uu_bundle import LifeInfo
out={}
for l in ['03','04','05']:
    lid=f'L-dev-{l}'
    U=json.load(open(f'_scratch_data/lives/uu/{lid}.uu.json'))
    li=LifeInfo(json.load(open(f'_scratch_data/lives/{lid}.json')))
    L=[]
    for p in U['probes']:
        if p['type']=='control': continue
        cp=min(p['cps'])
        def line(f,d):
            t=[x for x in li.told_list(d) if x.startswith(f'[{f}]')]
            return t[0] if t else f'[{f}] (not yet told by day {d})'
        tg=[line(f,cp) for f in p['facts']]
        extra=[]
        if len(p['cps'])>1:
            for d in p['cps'][1:]:
                for f in p['facts']:
                    s=line(f,d)
                    if s not in tg: extra.append(f'by day {d}: '+s)
        L.append(dict(id=p['id'],type=p['type'],day=cp,q=p['question'],target=tg,later=extra,
          stale=[line(f,cp) for f in p['stale_facts']],note=p.get('informed')))
    out[lid]=L
    print(lid,len(L),sum(1 for x in L if x['type']=='uu-cued'),sum(1 for x in L if x['later']))
json.dump(out,open('/tmp/claude-1000/s/451105842026/scratchpad/req.json','w'),indent=1)
