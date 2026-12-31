import json,collections,sys; sys.path.insert(0,'_scratch_dn'); from dr_diag import *
b=json.load(open('_scratch_dn/dr/bank.json'))
for n in ("DD","DV"):
    v={k:x for k,x in b.items() if k.startswith(n+' ')}
    print(n,'items',len(v),'any bank reply with value',sum(x['rk']>0 for x in v.values()),'sourced-from-telling reply with value',sum(x['src_rk']>0 for x in v.values()),'total value replies',sum(x['rk'] for x in v.values()))
# question-like dreams whose teacher reply carries the value
for n,pre in (("DD","brain_data/_dd_DV_"),("DV","brain_data/_dn_DV_")):
    tot=0;q=0;size=0
    for l in LIVES[42]:
        L=life_file(l); bank=[json.loads(x) for x in open(pre+l+"_s42/cp14/dream_bank.jsonl")]; size+=len(bank)
        for p in L['ledger']['probes']:
            if p['id'] not in llr_rows(load_d,"14","intact") if False else False: pass
    R=load()
    for l in LIVES[42]:
        L=life_file(l); bank=[json.loads(x) for x in open(pre+l+"_s42/cp14/dream_bank.jsonl")]
        for qid in llr_rows(R[("D",42,l)],"14","intact"):
            p={p['id']:p for p in L['ledger']['probes']}[qid]; keys=[k.lower() for k in LL.make_item(L,p,14).keys]
            for x in bank:
                if x['dream'].rstrip().endswith('?') and any(k in x['reply'].lower() for k in keys):
                    q+=1; print(n,l,qid,repr(x['dream'][:90]),'->',repr(x['reply'][:90]))
    print(n,'bank size',size,'question dreams with value reply',q)
