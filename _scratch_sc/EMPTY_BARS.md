# 2.9B empty replies: bars (written 12-25, before the diagnosis reads and before any fit)

Fit material: _scratch_sa/probes_generic.json (43 turns, no owner content) + dev lives' in-life turns (L-dev-03/04/05).
NOT the owner chat. Owner-chat replays (m2.9b_*) are the held-out check, counts only.

Bars for the one size-dependent fix (a 2.9B/7.2B row or default-OFF switch, byte-identical at 1.5B):
1. empty replies <= 2% of turns on dev material (free replay, 2.9B, 3 seeds), and < half the unfixed rate.
2. owner-chat free replay (3 seeds): empty <= 2% of 111 turns (<= 2 turns); name kept (T-name turns) not fewer than before
   (8/8 baseline), first-person claim of the told partner's name 0 (not worse), partner-name swap onto self not worse (0/11).
3. weekly not worse: only checkable with a night; if no night is run, say "not run".
4. 1.5B byte-identical: cpusim test with the new row/switch default.

## Addendum (12-25, after the first dev battery, before the second)
Diagnosis read (diag/): empties come with reinstatement at Hippocampus.GAIN 4.0 (2.9B has no GAIN_BY_SIZE row; 1.5B = 0.5).
First dev battery (in-life turns + uu/cued probes, _scratch_sc/gain_dev_29.log): too few empties on dev (baseline 2/205 = 1%) to
discriminate, so the 2% bar is met at baseline there. Second battery (gain_dev2: generic probes 43 + cast-relation questions +
name questions, per gain 0.25/0.5/1/2/4, 3 dev lives x 2 seeds) adds a continuous read-out: first-token mass on stop tokens
(EOT or any token with a newline).
Selection rule written now: the SMALLEST-change row = the highest gain g in {0.25,0.5,1,2} with (a) empties <= 2% of probe+name
turns over all cells, (b) mean first-token stop mass <= 0.8 x the gain-4 value, (c) names kept (of 3 per cell) >= the gain-4 count
-0.1 per cell on average, swap 0. If none passes, ship nothing and report.
