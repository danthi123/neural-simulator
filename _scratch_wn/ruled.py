import json, sys
sys.path.insert(0,'.')
from brain.eval import life_long as LL
def flat(ks): return [x for k in (ks or []) for x in (k if isinstance(k,(list,tuple)) else [k])]
for l in ('03','04','05'):
    d=json.load(open(f'_scratch_tu/res_d3b/D_L-dev-{l}_s42.json')); L=LL.load_life(f'_scratch_data/lives/L-dev-{l}.json')
    P={p['id']:p for p in L['ledger']['probes']}
    E=json.load(open(f'brain_data/_d3b_D_L-dev-{l}_s42/trunk/episodes.json')); E=E['episodes'] if isinstance(E,dict) else E
    T=[e['text'] for e in E]
    for cp in ('7','14'):
      for r in d['cp'][cp]['arms']['intact']['rows']:
        if not r['kind'].startswith('R-'): continue
        it=LL.make_item(L,P[r['meta']['pid']],int(cp)); rc=r.get('recall_choice') or {}
        a,w=rc.get('argmax'),rc.get('chosen')
        if a==w: continue
        def good(i): return i is not None and i<len(T) and ((it.telling or '#')[:60] in T[i] or (any(k.lower() in T[i].lower() for k in flat(it.keys)) and not any(k.lower() in T[i].lower() for k in flat(it.old_keys))))
        print(cp,l,r['qid'],r['kind'],'argmax_good',good(a),'chosen_good',good(w),'near',rc.get('near'))
