# Read-out replay (L-dev-04 cp25, seeds 43+44, 12 cells): RESULT 2027-01-01 12:00
Prereg `_scratch_ro/REPLAY_PREREG.md` (committed before data, 1df8876d9). Harness `brain/eval/readout_replay.py`
(f0258f3e1 + OOM fix). Report: `_scratch_ro/replay/pooled.md` (+ full_s43/s44 json/md). Start states compared across
placements 152, mismatches 0; pick recall identical across placements 152/152; trunks unchanged.

Pre-declared reads:
1. Question form (short minus long, pre): **-12.5 points (short 2 vs long 5 of 24). NOT met** -> M1 premise (decay across
   a long question) is false.
2. Onset placement: not evaluated (read 1 fails); it also breaks guards (carried: never_told_leak 0 -> 1; s44 E_open 0 -> 3).
3. Carried state (fresh minus carried): **+10.0 points, net 4 rows of 40 (11 vs 7). MET at the bar**, mostly s44.
   Oracle+onset (the critique's condition): 14 vs 9 of 52 = 9.6 points (below). Oracle+pre: 15 vs 9 = 11.5.
4. Key clause minus full: net +2 of 40. NOT met (M4 dropped).

The ceiling: with the ORACLE episode and a fresh state, R ok is 7/26 (s43) and 8/26 (s44); in-life items 2-3/12.
The state-delta channel at 1.5B reads out ~30% of these long-life facts even when handed the right episode.

Decision (Claude): M1, M3, M4 closed. M2 (retrieval mode = speak a lived take from a fresh state) is NOT built:
life_weekly already probes frozen copies from a fresh state, so M2 cannot move the headline test, and its live-chat
ceiling here is +4 rows of 40 over 2 seeds (in-life fresh ceiling 2-3/12). Read-out class: the block is item
difficulty for a 1.5B cortex reading a state delta (reference resolution / inference: 4 of 6 in-life items), i.e.
a missing prerequisite at this scale (cortex scale round 12-24: recommendation stay 1.5B, 2b7ae3ae7). Verdict on the
METHODS (placement, state, segmentation), not the capability.
