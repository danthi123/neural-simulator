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
