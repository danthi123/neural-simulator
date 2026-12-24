# Top-k anatomy of the day-40 retrieval miss (12-24). PRE-REGISTERED before any per-candidate read.

Data: saved L-dev-04 s42 day-40 trunk (synthetic dev life, 205 episodes), the 39 R rows (kind not never/open*) of
_scratch_mn/r2_retrieval.json. Candidates = the 10 highest pooled-score episodes of the HWQ read (same scores as the R2 probe;
no mutation, a disk copy). Gold = the row's gold_idx (any member). Seen before this file: only the R2 summary (top1 7/39, gold
rank <=3 14, <=5 17, <=10 24). Per-candidate signals were not read.

Signals per (question q, candidate c in top-10):
 S0 pooled HWQ score (the baseline order).
 (a) relation-word overlap: the count of content words (>=3 letters, lower-cased, 's stripped, minus the R2 frame words = words in
     >=10% of episodes) shared by q and c's text, EXCLUDING words that are entities in q (capitalised non-initial tokens in q).
     a2 = the same count including entity words. (Measurement only; not a mechanism.)
 (b) the frozen cortex's own read (pretrained cortex, birth state, adapters off):
     b1 = rho: B*'s arithmetic (recollection._greedy / _lp): per-token log-likelihood gain of the greedy answer to q with c reinstated
          (Hippocampus.GAIN) vs the bare birth state.
     b2 = question gain: mean per-token NLL of "User: q" bare minus with c reinstated (the trace makes the question less surprising).
     b3 = pairing PMI: mean per-token NLL of c's text read alone minus read after "User: q\n\n" (the question makes the candidate
          less surprising).
 (c) c1 = recency (episode index = created order; newer higher), c2 = effective strength at the probe time, c3 = uses.
Direction: higher = better for all (a, a2, b1, b2, b3, c1, c2, c3). No sign flipping after the read.

Metrics (R rows, n=39; G10 = rows with gold in top-10, n=24 expected):
 M1 top1@k: picking argmax of the signal among the top-k (k=5,10; ties -> higher pooled score), correct if it is a gold member.
 M2 the ceiling for ANY reordering of top-k = gold in top-k (14 / 17 / 24 of 39 at k=3/5/10); baseline S0 = 7/39.
 M3 duel: on rows with gold in top-10 and winner not gold (n_D), the fraction where the signal ranks gold strictly above the S0 winner
    (ties count half). Chance 0.5.
 M4 mean gold rank within the top-10 under the signal (G10 rows).
Bars (fixed now): a signal is USEFUL iff top1@10 >= 14/39 (double the baseline 7) AND duel >= 0.70 (n_D>=12). A signal is NULL iff
 top1@10 <= 9/39 or duel <= 0.58. Else partial. Combination: z-score within row, equal-weight sum of the USEFUL signals plus S0,
 reported only descriptively (no fit, n too small).
Oracle-ceiling table: for each signal, top1@5 and top1@10, with the M2 ceiling next to it.
Caveats fixed now: one synthetic life, one seed (42): this is anatomy of one miss, not a generalisation. 'Gold' is the told episode;
a different episode saying the same fact would count as a miss.
Job: one GPU job <= 30 min, memcap 16, 1.5B fp16 cuda. Script _scratch_rp/topk.py; output _scratch_rp/topk.json; analysis _scratch_rp/topk_analyze.py.

## RESULT (12-24 16:45; dant123-wk RTX 3090, git 3ac5f1a2, 151 s GPU; _scratch_rp/topk.json via topk_analyze.py, bars unchanged)
Ceiling (gold in top-k, any reordering): top-3 14/39, top-5 17/39, top-10 24/39. Baseline S0 top-1 = 8/39 here (pure pooled argmax;
7/39 with the rule-D newest near-tie).
```
rows 39 ceiling gold-in-top-k {3: 14, 5: 17, 10: 24}
G10 24 duel rows n_D 16
sig      top1@5  top1@10   duel  meanGoldRank  verdict
pooled        8        8   0.00          3.67  NULL
a             7        7   0.38          3.54  NULL
a2            6        7   0.38          3.17  NULL
b1            6        3   0.38          5.42  NULL
b2            7        6   0.25          4.25  NULL
b3            5        5   0.31          3.50  NULL
c1            4        1   0.88          4.17  NULL
c2            5        2   0.75          4.21  NULL
c3            8        5   0.47          4.38  NULL
winner==prev_winner 25 / 39
```
Reading against the bars: NO signal is USEFUL; all nine fall in NULL. top1@10 (needs >=14): best 8 (pooled, c3@5), a/a2 7, b2 6,
b3 5, b1 3 (rho picks the wrong candidate MORE often than chance within the top-10), c1 1, c2 2. The cortex's own read (b1,b2,b3)
does not separate gold from winner (duel 0.25-0.38, below chance). The pooled "duel" 0.00 is by construction (D rows = gold below
pooled top-1). The c1/c2 duel 0.88/0.75 vs the pooled top-1 is NOT a selector: picking the newest of ten is right 1/39 (c1) and
the strongest of ten 2/39 (c2). It only says gold tends to be newer than the pooled top-1, so the pooled top-1 is an OLD
distractor; the newest near-tie rule (rule D) already uses that, which is how 7-8 is reached.
Post-hoc (topk_posthoc.py, not covered by the bars, labelled so): vs the ACTUAL rule-D winner (14 rows, gold and winner in top-10)
duel: a 0.43, b1 0.43, b2 0.36, b3 0.43, c1 0.57, c2 0.57, c3 0.46; nothing above 0.57.
Anatomy verdict: inside the top-10, gold and the winner are indistinguishable by relation-word overlap (median gold-minus-winner
0), by the frozen cortex's answer likelihood gain, question gain or pairing PMI (medians <= 0), and by recency/strength. The miss
is not a reranking problem for these signals; 15 of 39 rows have gold outside the top-10 (not reachable by any reordering). The
reachable ceiling by reordering top-10 is 24/39 but none of the measured signals approaches it. n=39, one life, one seed: the
verdict is on these signals, not on reranking in general.
