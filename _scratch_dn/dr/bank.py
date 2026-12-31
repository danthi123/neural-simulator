import sys,json,hashlib,collections; sys.path.insert(0,'_scratch_dn')
from dr_diag import *
R=load()
seed=42
out={}
for l in LIVES[seed]:
    L=life_file(l); facts=LL._facts(L); tix=LL._turn_index(L)
    probes={p['id']:p for p in L['ledger']['probes']}
    base=llr_rows(R[("D",42,l)],"14","intact")
    for n,home in (("DD",f"brain_data/_dd_DV_{l}_s42"),("DV",f"brain_data/_dn_DV_{l}_s42")):
        bank=[json.loads(x) for x in open(home+"/cp14/dream_bank.jsonl")]
        eps=json.load(open(home+"/trunk/episodes.json"))
        print(f"### {n} {l} bank={len(bank)} kinds={dict(collections.Counter(b['kind'] for b in bank))}")
        for q in sorted(base):
            p=probes[q]; it=LL.make_item(L,p,14)
            keys=[k.lower() for k in it.keys]
            tells=[t[2].strip() for f in LL.facts_of(p) for t in LL._tellings(facts[f],tix,14)]
            ids={f"{float(e['created']):.6f}:{hashlib.sha1(e['text'].encode()).hexdigest()[:10]}" for e in eps if any(t[:60] in e['text'] for t in tells)}
            src=[b for b in bank if ids & set(b.get('src') or [])]
            has=lambda s:any(k in s.lower() for k in keys)
            rk=[b for b in bank if has(b['reply'])]; dk=[b for b in bank if has(b['dream'])]
            src_rk=[b for b in src if has(b['reply'])]
            both=[b for b in bank if has(b['reply']) and not has(b['dream'])]
            print(f"{l} {q} eps={len(ids)} src={len(src)} src_reply_key={len(src_rk)} bank_reply_key={len(rk)} reply_key_dream_nokey={len(both)} dream_key={len(dk)}")
            out[f"{n} {l} {q}"]=dict(src=len(src),src_rk=len(src_rk),rk=len(rk),rk_uncued=len(both),dk=len(dk),ex=[(b['kind'],b['dream'][:110],b['reply'][:110]) for b in rk[:3]])
json.dump(out,open('_scratch_dn/dr/bank.json','w'),indent=1)
for k,v in out.items():
    if k.startswith('DD') and v['ex']: print(k, v['ex'])
