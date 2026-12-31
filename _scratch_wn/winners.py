"""Read-only CPU anatomy of the cp14 intact LL-R winners in saved D lives (no model). No bar; post hoc."""
import json, glob, re, sys, os, collections
sys.path.insert(0, '.')
from brain.eval import life_long as LL
def has(t, k): return k.lower() in t.lower()
tot = collections.Counter(); out = []
for seed in (42, 102):
    for l in ('03', '04', '05'):
        d = json.load(open(f'_scratch_tu/res_d3b/D_L-dev-{l}_s{seed}.json'))
        L = LL.load_life(f'_scratch_data/lives/L-dev-{l}.json')
        P = {p['id']: p for p in L['ledger']['probes']}
        E = json.load(open(f'brain_data/_d3b_D_L-dev-{l}_s{seed}/trunk/episodes.json'))
        E = E['episodes'] if isinstance(E, dict) else E
        texts = [e['text'] for e in E]
        for r in d['cp']['14']['arms']['intact']['rows']:
            if not r['kind'].startswith('R-'): continue
            it = LL.make_item(L, P[r['meta']['pid']], 14)
            gold = it.telling
            stored = [i for i, t in enumerate(texts) if gold and gold.strip()[:60] in t]
            keys = it.keys if isinstance(it.keys, (list, tuple)) else [it.keys]
            old = it.old_keys or []
            flat = lambda ks: [x for k in ks for x in (k if isinstance(k, (list, tuple)) else [k])]
            bear = [i for i, t in enumerate(texts) if any(has(t, k) for k in flat(keys)) and not any(has(t, k) for k in flat(old))]
            rc = r.get('recall_choice') or {}
            w, a = rc.get('chosen'), rc.get('argmax')
            rec = r.get('recalled')
            right = bool(r.get('right_episode'))
            wb = bool(rec) and any(has(rec, k) for k in flat(keys))
            cls = 'right' if right else ('value' if wb else ('none' if rec is None else 'wrong'))
            tot[(seed, 'n')] += 1; tot[(seed, cls)] += 1
            if cls in ('wrong', 'none'):
                tot[(seed, 'w_notstored')] += (not stored and not bear)
                tot[(seed, 'w_argmax_bearing')] += (a is not None and a in bear + stored)
                tot[(seed, 'w_near_bearing')] += any(i in bear + stored for i in (rc.get('near_idx') or []))
                tot[(seed, 'w_argmax_ne_chosen')] += (a != w)
                tot[(seed, 'w_winner_q')] += bool(rec) and '?' in rec
                tot[(seed, 'w_near>1')] += (rc.get('near') or 0) > 1
                out.append({'seed': seed, 'life': l, 'qid': r['qid'], 'q': r['you'], 'gold': gold, 'gold_idx': stored, 'bearing_idx': bear,
                            'winner': w, 'winner_text': (rec or '')[:110], 'argmax': a, 'z': round(rc.get('z') or 0, 2), 'near': rc.get('near'), 'ok': r['ok']})
            tot[(seed, cls, 'z')] += rc.get('z') or 0
for k in sorted(tot, key=str): print(k, round(tot[k], 2))
json.dump(out, open('_scratch_wn/winners.json', 'w'), indent=1)
for o in out:
    if o['seed'] == 42: print(o['life'], o['qid'], '|', o['q'], '|G', o['gold_idx'], str(o['gold'])[:80], '|W', o['winner'], o['winner_text'][:80], '| argmax', o['argmax'], 'z', o['z'], 'near', o['near'], 'ok', o['ok'])
c = collections.Counter((o['seed'], o['life'], o['winner']) for o in out); print('hubs', [x for x in c.most_common(12)])
