# Recollection boundary: Brain switch + six-seed confirm (prereg, 12-04, before the switch code and before data)

From the EXPLORE (`2026-12-04-recollection-boundary-prereg.md`, 12 B* lives): BOUNDARY content 75 vs 69, listener 39 vs 20,
abstentions 0 / 0; sham (no episode) content 24 (EPISODE-CARRIES); own name lost 7 -> 2 of 12 through B* wrong fetches; a
post-hoc permanent-winner guard estimated 79 / 37 / own name 6 of 12 (splice, labelled). This confirm tests the guarded
switch on six seeds it was not chosen on.

## Switch `Brain(recollection_boundary=None | "plain" | "guard")` (default None = byte-identical; not saved in the home)
On a heard question (ends with "?", and `known`), recall is B*: the raw-S0 top 8 (centred cosine, same exclusions as today)
are each reinstated (native gain) into the birth state on the PRETRAINED cortex; each candidate's greedy answer (<= 12
tokens) is scored by rho = per-token log-likelihood gain with the trace vs the bare birth state; fire iff the best rho >=
0.873 (the 1.5B bar, 12-04; no row for other sizes: the switch refuses to run there). No fire: no recall for this turn.
A fire opens a boundary: the reply is spoken from the birth state with the fetched episode reinstated, the slept synapses
off and no recent-reply history; the exchange is then read into the CARRIED conversation state with the slept synapses on.
"guard" adds: if today's strength-weighted winner over all non-excluded episodes is a permanent episode (taught identity),
the turn takes today's native recall path unchanged (no B*, no boundary). B* fetches do not boost the episode's use count
(as in the EXPLORE probe). Statements, and every turn when the switch is None, are unchanged.
Closest prior: event segmentation (Zacks 2007; Baldassano 2017), retrieved-context reinstatement (TCM, Howard & Kahana 2002)
with full replacement for the reply, CLS (consolidated self-knowledge answered by the slow path). New: the boundary is
triggered by the brain's own trace-dependence signal and covers only the recollected reply.
Host decision: none beyond the declared B* bar (a fitted constant) and the "?" question test the Brain already uses.

## Gates before the read
- G1 byte-identity: switch None = the current code on a 0.1B CPU mock conversation (replies and state hashes), test committed.
- G2 equivalence: "plain" on B* home s200 reproduces the EXPLORE probe's BOUNDARY rows (>= 19 / 20 identical replies).
If G1 or G2 fails, nothing is read.

## Confirm (six seeds 42 / 43 / 44 / 100 / 101 / 102: the rho6 B night-4 homes; W 3090; the n4 battery via `life.probe`)
Arms: OFF (switch None), GUARD, PLAIN (reported only). Per seed one run (the path is deterministic: INTACT reproduced banked
rows 20 / 20 in the EXPLORE). Scores: content (8 direct), listener on told, own name right (Nova), open intrusions, never-told
false, abstentions; per-turn boundary log. Whole-transcript read: a fresh sonnet reader gets each seed's OFF and GUARD
conversations labelled A / B in an order fixed by seed parity, and judges which is the better conversation partner
(better / same / worse), quoting the worst regression.
- ENGAGEMENT: >= 1 boundary turn on >= 5 / 6 seeds, else UNDEFINED.
- CONFIRMED (all): listener >= OFF + 5 pooled; content >= OFF; own name >= OFF - 1; abstentions <= OFF + 2; never-told false
  <= OFF + 1; open intrusions <= OFF + 1; listener >= OFF on >= 5 / 6 seeds; transcript read GUARD better-or-same on >= 4 / 6
  and worse on <= 1 / 6.
- FAIL (any): listener <= OFF + 1; content <= OFF - 3; own name <= OFF - 2; abstentions >= OFF + 3; transcript worse on
  >= 3 / 6.
- Anything else: report only.
Lesion: OFF is the lesion (the switch off must change the replies on boundary turns; reported per turn).
CONFIRMED -> a fresh skeptic (land-result lenses), then the weekly transcript at 1.5B with the switch (`brain/eval/weekly.py`
flag), read whole; a default flip only if the weekly transcript is better too. FAIL -> the method is recorded; the voice
defect stays open.
Note: the six seeds' B* selection (rho) data were seen in the rho out-of-sample read (12-04); their boundary replies were not.
