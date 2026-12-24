import json,glob,os,sys
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'results','ctrl')
rows=[]
for f in sorted(glob.glob(R+'/P*.json')):
    n=os.path.basename(f)[:-5]
    if n=='P0' or n=='P0states': continue
    d=json.load(open(f)); cks=d['checkpoints']; last=cks[-1]
    def first(key,thr=0.5,field='acc20'):
        for c in cks:
            if key in c and isinstance(c[key],dict) and c[key].get('n') and c[key][field]>=thr: return c['tokens']
        return None
    b=d.get('battery',{})
    inf=d.get('info',{})
    rows.append((n,d['args'].get('name'),last['tokens'],b.get('recall_acc_0'),b.get('recall_nll_0'),
      last['bat_recall']['acc20'],last['bat_recall']['nll_full'],last['in_P1']['acc20'],last['in_P2']['acc20'],last['in_P2_notell']['acc20'],
      first('in_P2'),first('in_P1'),first('bat_recall',0.4),d.get('heldout_live'),inf.get('episodic_share'),inf.get('infancy_answerable_per_step')))
print('| tag | stream | tokens | battery recall_g0 (acc21) | battery g0 gold NLL | bat g0 acc20 (mine) | in-dist P1 acc20 | in-dist P2 acc20 | P2 no-tell control acc20 | first tokens in_P2>=.5 | first in_P1>=.5 | first bat>=.4 | heldout NLL | ep share | answerable/step |')
print('|'+'---|'*15)
for r in rows:
    f=lambda x:'-' if x is None else (('%.3f'%x) if isinstance(x,float) else str(x))
    print('| '+' | '.join([r[0],r[1],'%.1fM'%(r[2]/1e6),f(r[3]),f(r[4]),f(r[5]),f(r[7]),f(r[8]),f(r[9]),f(r[10]),f(r[11]),f(r[12]),f(r[13]),f(r[14]),f(r[15])])+' |')
