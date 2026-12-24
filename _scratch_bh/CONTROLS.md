# CONTROLS: positive-control ladder for the B0 failure (round 2, 2026-12-24)

Question: is B0's failure (A0 s42 never copies a told value, recall g0 0.008 vs bar 0.40) (i) a harness/stream/eval bug,
(ii) a format too hard to bind at this budget, or (iii) a cortex that cannot copy in context at this scale.
Code: `controls.py` (new file; bh_run.py, episodes.py, battery.py and the plugins are untouched, so round-1 runs stay
byte-identical). Runs: `runs/ctrl_batch{1,2,3}.sh`, logs `logs/ctrl_*`, JSONs `results/ctrl/*.json`, table by `ctrl_report.py`.
All arms are A0 (hippo off, tfm_small 33.5M, lr 1e-3, plain next-token loss unless noted), seed 42 unless the tag says s43/s44.
Every number below is read from the result JSONs.

## Verdict
- (i) NOT a harness/eval bug: shown, not inferred. An oracle that parses tells and queries from the TOKENS scores 1.000 on every
  cell of the real battery (recall g0..384, reworded, twins, supersession, relation-not-told, never-told, new pieces) and agrees with
  the round-1 training event table on 99.93% of told queries (125662/125745), 98.9% of never-told, 98.9% of relation-not-told.
  The answer column is right: on in-sample training windows the gold token's NLL is 3.27 at the logit position the eval uses
  (col-1) and 10.3 / 17.4 at col / col-2, and a manual forward pass gives the same number as observe().
  In-sample train windows (gap<=1, windows 3000-3300, n=1423) give NLL 3.272, same as the battery frames (3.288), so the
  train/eval frame split is not the cause.
- (iii) NOT "the cortex cannot do it": the same 33.5M cortex, same optimiser, same 4096-token step learns the binding.
  P2 (real tell + query frames, gap 0, dense) reaches battery recall_g0 0.70 and in-distribution acc 0.97 at 6M tokens; the
  no-tell control (same queries, tell tokens replaced by wiki) stays at chance (0.05, NLL 7.1 vs 0.14), so the value comes from the tell.
  It also learns at only 2% episodic share (P2_dens0.03, 0.85 at 16M) and on seeds 43 and 44.
- (ii) is the answer: format plus curriculum at the 16M budget. The binding appears as a sharp transition (chance until about
  1-6M tokens, then 0.7-0.95 within 1-2M tokens), and the round-1 stream did not reach it because (a) only about 20% of its queries
  were answerable inside the 128-token context (6 per step, round 1: 0.098 per row-window), and (b) the other queries
  (never-told 17%, relation-not-told, twins, corrections, far gaps) dilute the signal. With only told, in-context queries
  (P4_clean) the real gen_stream learns on 3/3 seeds. With the spec's mix and a longer dense infancy it learns on 0/3 seeds past the
  0.40 bar (0.00, 0.23, 0.20) and with nearer queries partially (0.29, 0.58, 0.27). Left unspecified: which of the diluting event
  kinds matters most (never-told vs corrections vs twins), not separated here.
- Round-1 "4M to 8M collapse" (recall g0 0.070 to 0.000) is not a collapse of binding: gold NLL at g0 is 3.204 (4M) and 3.251 (8M), both
  the value marginal; the restricted accuracy moved only because P(unknown) outranks the values on more items
  (false_unknown 0.848 to 0.984); 0.070 is 9 of 128 items, chance level for 21 candidates is 0.048.
  The same instability shows after a dense infancy ends: P4_clean_near is 0.94 at 8M then 0.71 at 12M, 0.80 at 15M (battery g0 acc20, as the
  episodic share and answerable fraction ramp down).

## Table (final checkpoint; learned = battery recall_g0 >= 0.40 and the no-tell control at chance)
Columns: `recall_g0 (acc21)` is the battery definition (argmax over the relation's 20 values + unknown, n=128 items of the real
battery life, train frames); `bat g0 acc20` is my cell (n=256, argmax over the 20 values only); gold NLL is over the whole vocab (battery g0).
"in-dist" = held-out fresh names on the rung's own generator, n about 3000; "P2 no-tell" = the shuffled/no-memory control.
| tag | stream | tokens | battery recall_g0 (acc21) | battery g0 gold NLL | bat g0 acc20 (mine) | in-dist P1 acc20 | in-dist P2 acc20 | P2 no-tell control acc20 | first tokens in_P2>=.5 | first in_P1>=.5 | first bat>=.4 | heldout NLL | ep share | answerable/step |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 | P1 | 4.0M | 0.086 | 10.577 | 0.098 | 0.683 | 0.096 | 0.044 | - | 4001792 | - | 6.744 | 0.640 | - |
| P12 | P12 | 8.0M | 0.633 | 3.028 | 0.535 | 0.196 | 0.970 | 0.050 | 6000000 | - | 6000000 | 7.698 | 0.640 | - |
| P2 | P2 | 8.0M | 0.703 | 1.735 | 0.707 | 0.095 | 0.974 | 0.049 | 6000000 | - | 6000000 | 7.416 | 0.639 | - |
| P2_dens0.03 | P2 | 16.0M | 0.789 | 1.161 | 0.852 | 0.484 | 0.897 | 0.052 | 15998976 | - | 15998976 | 4.995 | 0.019 | - |
| P2_dens0.1 | P2 | 16.0M | 0.734 | 1.287 | 0.711 | 0.072 | 0.957 | 0.054 | 8000000 | - | 8000000 | 5.006 | 0.064 | - |
| P2_dens0.3 | P2 | 8.0M | 0.695 | 1.514 | 0.684 | 0.083 | 0.974 | 0.054 | 6000000 | - | 6000000 | 5.279 | 0.193 | - |
| P2_dens0.3_s43 | P2 | 8.0M | 0.734 | 1.793 | 0.688 | 0.087 | 0.965 | 0.045 | 4000000 | - | 4000000 | 5.271 | 0.191 | - |
| P2_dens0.3_s44 | P2 | 8.0M | 0.750 | 1.337 | 0.664 | 0.066 | 0.963 | 0.055 | 6000000 | - | 6000000 | 5.282 | 0.190 | - |
| P2_lr3e-4 | P2 | 4.0M | 0.695 | 1.677 | 0.699 | 0.294 | 0.973 | 0.053 | 4001792 | - | 4001792 | 6.725 | 0.639 | - |
| P2a | P2a | 4.0M | 0.188 | 8.495 | 0.168 | 0.050 | 0.253 | 0.047 | - | - | - | 7.144 | 0.631 | - |
| P3_w10 | P3 | 8.0M | 0.648 | 1.767 | 0.625 | 0.285 | 0.979 | 0.052 | 1000000 | - | 1000000 | 7.725 | 0.639 | - |
| P4 | P4 | 16.0M | 0.055 | 3.197 | 0.047 | 0.051 | 0.060 | 0.058 | - | - | - | 5.092 | - | - |
| P4_clean_far | P4 | 16.0M | 0.039 | 3.105 | 0.059 | 0.049 | 0.053 | 0.055 | - | - | - | 5.114 | - | 85.870 |
| P4_clean_far_s43 | P4 | 16.0M | 0.766 | 1.236 | 0.770 | 0.053 | 0.336 | 0.057 | 6000000 | - | 6000000 | 5.108 | - | 85.809 |
| P4_clean_far_s44 | P4 | 16.0M | 0.789 | 1.153 | 0.777 | 0.056 | 0.534 | 0.055 | 6000000 | - | 6000000 | 5.124 | - | 86.082 |
| P4_clean_near | P4 | 16.0M | 0.766 | 1.220 | 0.801 | 0.053 | 0.444 | 0.051 | 6000000 | - | 6000000 | 5.113 | - | 85.747 |
| P4_clean_near_s43 | P4 | 16.0M | 0.773 | 1.431 | 0.750 | 0.063 | 0.256 | 0.045 | 6000000 | - | 6000000 | 5.078 | - | 85.856 |
| P4_clean_near_s44 | P4 | 16.0M | 0.805 | 1.354 | 0.746 | 0.060 | 0.515 | 0.050 | 6000000 | - | 6000000 | 5.125 | - | 85.944 |
| P4_long_dense | P4 | 16.0M | 0.000 | 3.267 | 0.051 | 0.051 | 0.055 | 0.056 | - | - | - | 5.099 | - | 66.796 |
| P4_long_dense_s43 | P4 | 16.0M | 0.227 | 2.698 | 0.234 | 0.053 | 0.184 | 0.051 | - | - | - | 5.095 | - | 66.424 |
| P4_long_dense_s44 | P4 | 16.0M | 0.195 | 2.842 | 0.250 | 0.049 | 0.127 | 0.050 | - | - | 8000000 | 5.105 | - | 66.534 |
| P4_near_full | P4 | 16.0M | 0.289 | 2.502 | 0.352 | 0.057 | 0.149 | 0.058 | - | - | 8000000 | 5.114 | - | 67.135 |
| P4_near_full_s43 | P4 | 16.0M | 0.578 | 1.797 | 0.629 | 0.052 | 0.370 | 0.052 | 8000000 | - | 8000000 | 5.091 | - | 67.621 |
| P4_near_full_s44 | P4 | 16.0M | 0.266 | 2.556 | 0.395 | 0.057 | 0.209 | 0.052 | 8000000 | - | 8000000 | 5.095 | - | 67.221 |
| P4_w8 | P4 | 16.0M | 0.031 | 3.134 | 0.023 | 0.053 | 0.051 | 0.051 | - | - | - | 5.122 | - | - |

## Compact ladder (the requested table)
| rung | setup | tokens | recall_g0 | answer NLL (g0) | learned |
|---|---|---|---|---|---|
| P0 | oracle from tokens on the real battery | n/a | 1.000 | 0.010 (oracle) | eval is sound |
| P0 | existing round-1 A0 end state, in-sample train gap<=1 | 16M | 0.008 | 3.272 in-sample, 3.288 battery | no |
| P1 | verbatim query repeat (pure induction), gap 0, share 0.64 | 4M | 0.086 (in-dist P1 acc20 0.683) | 10.6 (battery frames, off-form) | yes on its own form, late (3M: 0.10, 4M: 0.68) |
| P2 | real frames gap 0, share 0.64, s42 | 8M | 0.703 | 1.735 | yes (transition 4-6M) |
| P2a | one frame pair per relation | 4M | 0.188 | 8.5 | partial at 4M (in-dist 0.25), not run longer |
| P3 | P2 + answer loss x10 | 8M | 0.648 | 1.767 | yes, at 1M tokens (6x earlier) |
| P12 | P1 then P2 | 8M | 0.633 | 3.03 | yes, no gain from the induction phase |
| P2 lr 3e-4 | | 4M | 0.695 | 1.677 | yes (4M) |
| P2 dens 0.3 (share 0.19) s42/43/44 | | 8M | 0.695 / 0.734 / 0.750 | 1.51 / 1.79 / 1.34 | yes 3/3 |
| P2 dens 0.1 (share 0.064) | | 16M | 0.734 | 1.287 | yes (8M) |
| P2 dens 0.03 (share 0.019) | | 16M | 0.789 | 1.161 | yes, only at 15-16M |
| P4 round-1 style, r_infant 0.4 4M (dense answerable infancy) | mixed, full event mix | 16M | 0.055 | 3.197 | no |
| P4 + answer weight 8 | | 16M | 0.031 | 3.134 | no (up-weighting also pushes the unknown answers) |
| P4_clean_near s42/43/44 | gen_stream, told queries only, near, infancy 8M | 16M | 0.766 / 0.773 / 0.805 | 1.22 / 1.43 / 1.35 | yes 3/3 |
| P4_clean_far s42/43/44 | same, far placement | 16M | 0.039 / 0.766 / 0.789 | 3.11 / 1.24 / 1.15 | yes 2/3 (s42 late or never: transition timing is stochastic, so "far" is not shown to matter) |
| P4_near_full s42/43/44 | full mix (never, relnot, twin, corr), near | 16M | 0.289 / 0.578 / 0.266 | 2.50 / 1.80 / 2.56 | partial, 1/3 clears 0.40 |
| P4_long_dense s42/43/44 | full mix, far, dense infancy 8M | 16M | 0.000 / 0.227 / 0.195 | 3.27 / 2.70 / 2.84 | no 0/3 |

## Reserved name ids (P0 on the round-1 state, CPU)
- Frequency: each of the 128 train pieces appears 3340-3894 times in the first 16M tokens (median 3656); a word of rank 2000 appears 838
  times. Enough to train.
- Embedding: the name pieces' mean norm in the A0 end state is 0.94 (words ranked 1000-2000: 1.13, init 0.45), but after removing the
  mean direction the norm is 0.50 (words 0.91), i.e. they carry little learned structure beyond the shared offset (mean off-diagonal cosine 0.71,
  words 0.31, centered 0.00 for both). The tied head pushes never-correct ids to a common direction. Held-out pieces 128..149 reach norm 4.03.
  Not the blocker (P2 binds with the same ids), but a possible slowing factor; not tested separately.
- Weight decay is not eating them: wd 0.1 x lr 1e-3 x 3906 steps is under 0.4 of a decay, and P2 binds under the same optimiser.

## What this means for round 2
1. B0 as specified is a verdict on the curriculum at 16M tokens: the capability is there at this scale, but binding needs the told-and-queried
   in-context items to dominate the loss signal until the transition (1-6M tokens, stochastic). A gate "recall g0 >= 0.40 on A0 after 16M" on the
   spec mix passes on about 0 of 3 seeds, on the clean mix 3/3.
2. The cheapest fix: an infancy (first 6-8M tokens) of told, near-in-context queries only (P4_clean_near), then reintroduce never-told, relation-not-told,
   twins, corrections and far gaps with the ramp, monitoring g0 for forgetting (the 0.94 to 0.71 sag above). Answer up-weighting speeds the transition
   6x on clean streams but must not apply to never-told queries (P4_w8 failed).
3. Seeds 42/43/44 for the claim above; six seeds (42/43/44/100/101/102) are needed before any generalisation claim. This is EXPLORE.
4. The store arms (A1-A7) remain unjudged. Next step is rerunning A0 and A1 on the P4_clean_near-style infancy with the spec mix ramp, to 16M, and reading B0
   first.
