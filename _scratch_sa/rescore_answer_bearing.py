"""POST HOC (12-24, addressing research gate): re-score saved _scratch_rp/topk.json and _scratch_mn/probe_collapse.json
with an answer-bearing gold (candidate text contains a probe expect key and no stale key), next to the told-episode gold.
Read-only; no model; not covered by any pre-registered bar."""
import json, re, collections, statistics as st
L = json.load(open('_scratch_data/lives/L-dev-04.json'))
P = {}
def walk(x):
    if isinstance(x, dict):
        if 'id' in x and ('expect_keys' in x or 'expect_any' in x): P[x['id']] = x
        for v in x.values(): walk(v)
    elif isinstance(x, list):
        for v in x: walk(v)
walk(L)
has = lambda s, k: any(x.lower() in s.lower() for x in k)
d = json.load(open('_scratch_rp/topk.json')); T = d['ep_text']
toks = lambda t: re.findall(r"[A-Za-z']+", t); dep = lambda w: re.sub(r"'s$", "", w.lower())
low = lambda t: {dep(w) for w in toks(t) if len(dep(w)) >= 3}
df = collections.Counter(w for t in T for w in low(t)); FRAME = {w for w, c in df.items() if c >= 0.10 * len(T)}
ents = lambda t: {dep(w) for i, w in enumerate(toks(t)) if i > 0 and w[0].isupper()}
for r in d['rows']:
    p = P[r['qid']]; K = list(p.get('expect_keys') or p.get('expect_any') or []); S = list(p.get('stale_keys') or [])
    qc = low(r['text']) - FRAME; qe = ents(r['text'])
    for c in r['cands']:
        tx = T[c['idx']]; cc = low(tx) - FRAME
        c['a'] = len(qc - qe & cc); c['a2'] = len(qc & cc)
        c['ab'] = (c['idx'] in r['gold_idx']) or (has(tx, K) and not (S and has(tx, S)))
SIG = ['pooled', 'a', 'a2', 'b1', 'b2', 'b3', 'c1', 'c2', 'c3']
R = d['rows']
val = lambda c, s: c[s] if c[s] is not None else -1e9
pick = lambda r, s, k: max(r['cands'][:k], key=lambda c: (val(c, s), c['pooled']))
print('rows', len(R), 'answer-bearing ceiling top-k', {k: sum(any(c['ab'] for c in r['cands'][:k]) for r in R) for k in (1, 3, 5, 10)})
print(f"{'sig':7}{'top1@5':>8}{'top1@10':>9}{'ABduel':>8}")
D = [r for r in R if any(c['ab'] for c in r['cands']) and not r['cands'][0]['ab']]
for s in SIG:
    t5 = sum(pick(r, s, 5)['ab'] for r in R); t10 = sum(pick(r, s, 10)['ab'] for r in R)
    sc = 0
    for r in D:
        g = max((c for c in r['cands'] if c['ab']), key=lambda c: val(c, s)); w = r['cands'][0]
        sc += 1 if val(g, s) > val(w, s) else 0.5 if val(g, s) == val(w, s) else 0
    print(f"{s:7}{t5:>8}{t10:>9}{(sc / len(D) if D else float('nan')):>8.2f}")
print('AB duel rows (answer-bearing in top-10, pooled top-1 not):', len(D))
pc = json.load(open('_scratch_mn/probe_collapse.json'))
for name in ('V0', 'V1'):
    rows = [v for v in pc['variants'] if v['name'] == name][0]['rows']; tab = collections.Counter()
    for r in rows:
        if r['kind'].startswith('open') or r['kind'] == 'never': continue
        p = P[r['qid']]; K = list(p.get('expect_keys') or p.get('expect_any') or []); S = list(p.get('stale_keys') or [])
        rec = r['recalled'] or ''
        ab = bool(rec) and has(rec, K) and not (S and has(rec, S))
        tab[('fetch answer-bearing' if ab else 'fetch none' if not rec else 'fetch not-bearing', 'reply ok' if str(r['ok']) == 'True' else 'reply wrong')] += 1
    print(name, dict(tab))
