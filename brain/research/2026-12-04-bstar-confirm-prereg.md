# B* (rho-ranked recall with a rho firing bar): confirm on 12 fresh lives (prereg, 12-04, before any of these lives exist)

From the 12-04 firing-rule workflow (`_scratch/firing_rule_wf.md`: families A raw-similarity, B rho, C per-home null;
opus judge, re-check scripts `_scratch/firing_rule/judge.py`). Earlier: `2026-12-04-qcr-selection-diag.md` (rho LEAD on
DEV), `2026-12-04-rho-confirm-prereg.md` (six seen lives: rho winner a source 29/36 vs raw top-1 25 vs weighted 13).

## Frozen rule B* (no constant may be re-picked on these lives)
Candidates: the raw-S0 (centred cosine) top 8 over all episodes. Choice: argmax of rho = [log p(a | candidate, q) -
log p(a | no trace, q)] / |a| on the PRETRAINED birth cortex (slept synapses off for the scoring), A_TOKENS 12, native
gain 0.5. Fire iff the winner's rho >= 0.873 (host constant fitted on DEV s10-12 only; declared); else no question
recall. No margin, no strength term, no host English. Today's rule for comparison = the real competition over ALL
episodes (weighted winner, FAMILIARITY 0.12, MARGIN 0.02), logged by `qcr_diag.py` (logging-only addition).
Offline numbers that motivated it (DEV fit; SIX seen): DEV HIT 13 / WRONG 0 vs today 4 / 8; SIX 26 / 0 vs 10 / 18; but 18
of the 26 SIX HITs are three FIXED items (pixel, marguerite, volvo) with identical rho in every life; on the 12 rotating
SIX rows B* 8 HIT / 0 WRONG vs today 5 / 4. The idea of dropping the margin came from reading SIX (labelled).

## Lives
12 fresh 4-day B lives, the rho6 configuration exactly, seeds 200-211, dev split, AWS g5 (6 instances x 2 lives,
~$20), homes pulled. Night-4 trunk homes are the test set. `qcr_diag.py` (this commit) on each, read by
`brain/experiments/results/qcr/read_bstar.py` (this commit).

## Read (rotating told rows primary; rotating items unseen in DEV / SIX secondary; fixed items reported only)
- LEAD-CONFIRMED (all): rotating B* HIT >= today + 4 and >= half the rotating rows; rotating B* WRONG <= 2 and <= today's
  WRONG - 3; unseen-item rotating B* HIT >= today + 2 with B* WRONG <= 1; false fires never <= 4/36, near-dup <= 3/24,
  open + greet <= 1/84, each kind <= today's; B* rotating HIT >= today's on >= 9 of 12 lives.
- FAIL (any): rotating B* HIT <= today + 1; rotating B* WRONG >= 4; never false fires >= 7, near-dup >= 5, open + greet >= 3.
- Anything else: report only. A failure is a verdict on this bar method, not on rho ranking.
- LEAD-CONFIRMED leads to the reply-level probe (`rho_reply_probe.py`, the pre-stated reply lines scaled to >= 8 of 12
  lives) with B* as the fetch, then a `Brain(select="rho")` switch, default None, with its own prereg and skeptic.
