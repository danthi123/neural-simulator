import json,sys; sys.path.insert(0,'_scratch_dn'); from dr_diag import *
R=load()
for l,q in (("L-dev-05","p_d09"),("L-dev-04","p_r01")):
    for n in ("DD","DV","D"):
        rc=llr_rows(R[(n,42,l)],"14","intact")[q]['recall_choice']
        print(l,q,n,{k:rc.get(k) for k in ('chosen','score','second','z','near','n_cand','mu_rows','history_rows','n_near_lived')}, rc['text'][:50])
for l in LIVES[42]:
    L=life_file(l); facts=LL._facts(L)
    for h in (f"brain_data/_d3b_D_{l}_s42",f"brain_data/_dd_DV_{l}_s42"):
        eps=json.load(open(h+'/trunk/episodes.json'))
        miss=[]
        for q in llr_rows(R[("D",42,l)],"14","intact"):
            p={p['id']:p for p in L['ledger']['probes']}[q]
            tl=[t[2].strip() for f in LL.facts_of(p) for t in LL._tellings(facts[f],LL._turn_index(L),14)]
            if not any(t[:40] in e['text'] for t in tl for e in eps): miss.append(q)
        print(h,len(eps),'episodes; probes with no stored telling:',miss)
