# 2.9B empty replies: diagnosis, fix, counts (12-25). Owner content: counts only.

## Diagnosis (instrumented replay _scratch_sc/replay_diag.py, 2 seeds, counterfactuals per empty turn; diag/ is local-only)
- 2.9B resolves the default stack OFF (no HWQ, led gain, blend, inner recollection), so the stack was NOT the cause.
- The component is the reinstatement gain: Hippocampus.GAIN is 4.0 at every size without a GAIN_BY_SIZE row; 1.5B uses 0.5
  (brain/brain.py GAIN_BY_SIZE). 2.9B ran at 4.0 = 8x the 1.5B value, unfitted.
- Mechanism: empty = the first sampled token is EOT or a newline token (cortex.speak breaks at once; top_p 0.3 turns a
  top-1 stop token into a near-certain empty). After a reinstated episode the first-token mass on EOT/newline is
  0.3-0.4 on identity-episode turns (P(EOT) 0.27-0.39 when the permanent self episode is reinstated) and 0.2-0.5 summed over
  newline tokens on other recalled turns.
- Counterfactuals on the 14 empty turns (5 re-speaks each): no reinstatement removes the empties in seed 1 (0/5 on 5 of 7 turns)
  and adapters-off removes some (partial), so reinstatement at gain 4.0 is the main driver, adapters a smaller one.
  In seed 0 one empty reply committed to the carried state makes the following turns empty even with no reinstatement
  (a snowball: the state then holds a blank "Assistant:" turn).
- Teacher-forced replays have 7/185 empty (less snowball), cortex-only 0/111: no reinstatement, no empties.

## Fix (one, size row)
Brain.GAIN_BY_SIZE gets "2.9b": 1.0 (1.5B row 0.5 unchanged -> byte-identical there; test_gain_switch + test_default_stack pass).
7.2B: no row, not fitted (7.2B nights do not fit the 3090, FEASIBILITY.md). gain="fixed" restores 4.0.

## Fit (dev only: 3 dev lives days<=7 in-life turns + 43 generic probes + cast-relation questions + name questions;
## gain_dev2_29.json/.log, 6 cells per gain)
gain  empty(all/678)  empty(probe+name/376)  names kept(/18)  swap  mean first-token stop mass
0.25  0               0                       3                 0     0.0002
0.5   0               0                       12                0     0.0003
1.0   0               0                       18                0     0.0007
2.0   1               0                       12                0     0.0012
4.0   4               2                       18                0     0.0075
Rule written before the read (EMPTY_BARS.md addendum): highest g<=2 with empties <=2%, stop mass <=0.8x gain-4, names kept >= gain-4's.
Only 1.0 passes (names kept 18/18). Caveat: dev empties at gain 4 are few (0.6%), the stop-mass is the discriminating read-out;
the first battery (gain_dev_29, uu/cued probes) hit counts were equal across gains (3/33, 0/33, 3/33 per life at g 0.5..4).

## Owner-chat replays (local, counts only; 3 free + 5 teacher-forced seeds, gain 4.0 -> 1.0)
                          free (111 turns)     teacher-forced (185)
empty replies             21 -> 0              7 -> 0
own name kept (asks)      4/6 -> 5/6           6/10 -> 10/10
first-person claim of partner name   0 -> 0     8 -> 8 (unchanged)
asks for partner's name answered with told name   4/21 -> 7/21     12/35 -> 14/35
mean words / reply        6.5 -> 12.5          9.9 -> 13.9
loop phrase               0 -> 0               3 -> 5 (small, report)
Bars: empty <=2% PASS (0%); name kept not worse PASS; first-person claim not worse PASS (tf 8 vs 8, free 0 vs 0);
weekly not worse: NOT RUN (needs a night; 1.5B unchanged by construction, 2.9B has no weekly baseline).
