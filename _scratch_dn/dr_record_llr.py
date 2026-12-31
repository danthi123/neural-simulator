#!/usr/bin/env python3
"""Read-only cross-arm LL-R table for DR_RECORD.md (seed 42, dev lives 03/04/05, cp14). No model, no GPU.
R rows = kinds starting 'R-' (the LL_R count of the run JSONs, rows[].ok / rows[].right_episode)."""
import json, collections
P = {'D': '_scratch_tu/res_d3b/D_L-dev-0%d_s42.json', 'R1': '_scratch_tu/res_d3b/R_L-dev-0%d_s42.json',
     'R2': '_scratch_cs/res/R2_L-dev-0%d_s42.json', 'DV': '_scratch_dn/res/DV_L-dev-0%d_s42.json',
     'DD': '_scratch_dn/res_dd/DV_L-dev-0%d_s42.json'}
ARMS = ('intact', 'hippocampus-off', 'consolidated-off', 'both-off')
rows = {}
for a, p in P.items():
    for l in (3, 4, 5):
        c = json.load(open(p % l))['cp']['14']['arms']
        for arm in ARMS:
            for r in c[arm]['rows']:
                if r['kind'].startswith('R-'):
                    rows[(a, arm, l, r['qid'])] = r
for a in P:
    for arm in ARMS:
        sub = [r for k, r in rows.items() if k[:2] == (a, arm)]
        fr = [r for r in sub if r.get('fetched') and r.get('right_episode')]
        print(f"{a:3} {arm:17} ok {sum(bool(r['ok']) for r in sub):2}/{len(sub)}  fetched {sum(bool(r.get('fetched')) for r in sub):2}"
              f"  right_ep {len(fr):2}  ok|right_ep {sum(bool(r['ok']) for r in fr):2}")
print("\npaired, ok per item (intact X vs intact D): only-D, only-X")
for a in ('R1', 'R2', 'DV', 'DD'):
    od = [k[2:] for k in rows if k[0] == 'D' and k[1] == 'intact' and rows[k]['ok'] and not rows[(a,) + k[1:]]['ok']]
    ox = [k[2:] for k in rows if k[0] == a and k[1] == 'intact' and rows[k]['ok'] and not rows[('D',) + k[1:]]['ok']]
    print(a, len(od), len(ox))
