import json,sys,glob
for pat in sys.argv[1:]:
    rows=[]
    for f in sorted(glob.glob(pat)):
        d=json.load(open(f)); lr=d['lr']; pq=d['preq'][-1]['nll'] if d['preq'] else float('nan')
        ok = (not d['nan']) and pq==pq
        rows.append((lr,pq,d['checkpoints'][-1]['heldout'] if d['checkpoints'] else None,ok,d.get('train_ms_per_Mtok'),d.get('peak_vram_gb')))
    print(pat); [print('  ',r) for r in rows]
    good=[r for r in rows if r[3]]
    if good: print('  PICK lr', min(good,key=lambda r:r[1])[0])
