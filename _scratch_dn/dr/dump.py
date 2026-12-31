import sys; sys.path.insert(0,'_scratch_dn')
from dr_diag import *
R=load()
seed=int(sys.argv[1]); cp=sys.argv[2]
for l in LIVES[seed]:
    L=life_file(l); 
    names=[n for n in ("DD","DV","D") if (n,seed,l) in R]
    base=llr_rows(R[(names[0],seed,l)],cp,"intact")
    print(f"######## {l} cp{cp} n={len(base)}")
    for q in sorted(base):
        p={p['id']:p for p in L['ledger']['probes']}[q]
        it=LL.make_item(L,p,int(cp))
        print(f"== {l} {q} {base[q]['kind']} Q={base[q]['you']!r} keys={it.keys} old={it.old_keys}\n   telling={it.telling!r}")
        for n in names:
            for a in ARMS:
                r=llr_rows(R[(n,seed,l)],cp,a)[q]
                rc=r.get('recall_choice') or {}; ir=r.get('inner_recollection') or {}
                win='none' if r['recalled'] is None else ('RIGHT' if r['right_episode'] else 'wrong')
                print(f"   {n:2} {a[:6]:6} {'PASS' if r['ok'] else 'fail'} win={win:5} took={rc.get('took')} g={rc.get('led_gain')} ad={int(bool(rc.get('adapters_on')))} fired={int(bool(ir.get('fired')))} app={int(bool(ir.get('applied')))} draft={ir.get('draft')!r} :: {r['brain']!r}" + (f"  [rec={r['recalled'][:70]!r}]" if win=='wrong' and a=='intact' else ''))
