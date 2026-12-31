import json, glob, sys
sys.path.insert(0, '.')
from brain.brain import _REQUEST
from brain.eval import life_long as LL
w = json.load(open('_scratch_wn/winners.json'))
print('argmax bearing/gold yet chosen differs:', [(o['life'], o['qid'], o['argmax'], o['winner']) for o in w if o['seed'] == 42 and o['argmax'] in o['gold_idx'] + o['bearing_idx']])
for f in sorted(glob.glob('_scratch_data/lives/L-dev-0[345].json')):
    L = LL.load_life(f); P = L['ledger']['probes']
    d = json.load(open(f"_scratch_tu/res_d3b/D_{L['life_id'] if 'life_id' in L else f.split('/')[-1][:-5]}_s42.json"))
    turns = [t['text'].strip() for day in d['schedule'] if day.get('day', 0) <= 14 for t in day['turns']]
    hit = [t for t in turns if t.lower().startswith(_REQUEST) and not t.endswith('?')]
    q = [t for t in turns if t.endswith('?')]
    print(f.split('/')[-1], 'turns', len(turns), 'dropped non-? by prefix', len(hit), '? turns', len(q))
    for t in hit: print('    ', t[:110])
