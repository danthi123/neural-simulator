"""POST HOC lexical proxy (12-24 addressing gate), read-only: for each R row whose gold telling shares 0 content words with
the question, does the telling's preceding 1-2 user turns in the same session share any? Content words = R2 definition
(>= 3 letters, not in >= 10% of episodes). A feasibility count for an item-in-context key; NOT a mechanism, no bar."""
import json, re, collections
L = json.load(open('_scratch_data/lives/L-dev-04.json'))
d = json.load(open('_scratch_mn/r2_retrieval.json')); T = d['ep_text']; rows = d['variants']['D40']['rows']
toks = lambda t: re.findall(r"[A-Za-z']+", t); dep = lambda w: re.sub(r"'s$", "", w.lower())
low = lambda t: {dep(w) for w in toks(t) if len(dep(w)) >= 3}
df = collections.Counter(w for t in T for w in low(t)); FR = {w for w, c in df.items() if c >= 0.10 * len(T)}
cw = lambda t: low(t) - FR
prev = {}
for s in L['sessions']:
    us = [t['text'] for t in s['turns'] if t['speaker'] == 'user']
    for i, u in enumerate(us): prev[u] = us[max(0, i - 2):i]
n0 = n_ctx = 0
for r in rows:
    if r['kind'].startswith('open') or r['kind'] == 'never' or not r['gold_idx']: continue
    q = cw(r['text']); g = T[r['gold_idx'][-1]][6:].strip()
    if q & cw(g): continue
    n0 += 1; c = set().union(*[cw(p) for p in prev.get(g, [])]) if prev.get(g) else set()
    hit = q & c; n_ctx += bool(hit)
    print(r['qid'], 'rank', r['gold_rank'], 'ctx-overlap', sorted(hit))
print('gold with 0 content overlap:', n0, '| of these, preceding 1-2 user turns overlap the question:', n_ctx)
