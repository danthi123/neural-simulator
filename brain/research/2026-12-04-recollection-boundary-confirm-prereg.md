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

## Results (12-04, W 3090, host dant123-wk in each file; `brain/experiments/results/boundary_confirm/`)
G1: `brain/tests/test_recollection_boundary.py` 5 passed (off byte-identical to 8227c9432 on the stand-in cortex; full
brain/tests 940+ passed; the one failure, `test_mix_night_screen::test_patched_brain_sleep_legacy...`, predates the switch: a
12-03 `trace` sleep argument vs an older patch). G2: "plain" on s200 = the EXPLORE probe's BOUNDARY rows 20 / 20: PASS.
Six seeds pooled, OFF vs GUARD (PLAIN report only): content 32 vs 39 (36); listener on told 0 vs 24 (25); own name 4 vs 4 (0);
open intrusions 12 vs 10 (10); never-told false 14 vs 12 (13); abstentions 0 vs 0 (0); boundary turns 0 vs 23 (34); listener
>= OFF on 6 / 6 seeds; engagement 6 / 6. Guarded (native) turns 21.
Blind whole-transcript read (one fresh sonnet reader per seed, A / B by seed parity, key in `blind_key.json`): GUARD better on
s42, s43, s44, s100, s102; s101 recorded "worse" by the reader's structured field, but its own text concludes the GUARD
conversation is better ("On balance A is better, so the verdict should arguably be A", A = GUARD) and the field was not
corrected. By the field: better-or-same 5 / 6, worse 1 / 6; by its text: 6 / 6. **OUTCOME: CONFIRMED** (either reading).
Lesion (OFF = switch off, `lesion.py`): on the 23 boundary turns the reply changes on 22; right GUARD 20 vs OFF 5.
Worst GUARD regressions quoted by the readers: "You drive a red-painted red-drive." (s43), "The new leaves on my tree are called
the tea bag." (s101, an open turn changed downstream), "Your cousin's name is Anselm." (s43, never told).
Caveats: the B* bar and the guard were chosen on other lives (s10-12, s200-211); one run per seed (deterministic path); the
weekly transcript is the remaining gate before a default flip.
Fresh skeptics (sonnet x2, land-result lenses, 12-04): code + gates SURVIVES; numbers + read SURVIVES (recount matches; OFF =
banked rho6 probe rows 20 / 20 on all six seeds; packets carry no arm hint; key applied correctly). Caveats folded in:
- The lesion is a whole-conversation arm, not a same-turn toggle: GUARD differs from OFF before its first boundary (a B* no-fire
  means no recall) and 16 of 23 boundary turns fetch a different episode in OFF. Boundary-only evidence: the 7 matched-fetch
  turns, all replies changed, right GUARD 6 vs OFF 2; the EXPLORE sham (content 24 vs 75) isolates the episode.
- Listener is a surface form (a you/your answer that is right); OFF answers in fragments ("Marguerite.") or first person, so 0.
  The substantive gains: content +7 (direct right 18 -> 35), wrong fetches 27 -> 4, needless recalls 27 -> 0. Listener carriers
  are broad: volvo 6, marguerite 4, pixel 3, admin 2 and 9 other items. Inventions on never-told rows unchanged (18 vs 18).
- Answer rate: 120 / 120 answered in every arm, 0 abstentions (the abstain gate is off in this config: uninformative on abstaining).
- where_ran.py reads no host from these files (they record dant123-wk); the homes are AWS-built (rho6, bstar).
- SCAFFOLDS.md had no entry: added 12-04 (bar, guard flag routing, host state swap).

## Weekly pair (12-04, seed 42, 1.5B, one shared night; `brain/eval/transcripts/2026-12-04-1.5b-cuda-s42-{off,guard}.md`)
OFF (switch None): session 2 intact 6 / 6 recall questions right, all in the listener's voice ("Your cat is called Pixel.");
the fox story names the fox "Pixel" (told-fact intrusion, also with the hippocampus off). GUARD: 5 / 6: "What's your name?" ->
"My name is Pixel." (the guard did not engage: today's weighted winner for that question is the sister telling, not a
permanent episode; B* picks the cat telling, rho 1.46, over the self episode, rho 1.35; `weekly_diag.txt`); rest identical
in substance. **The weekly is not better -> NO default flip** (the prereg's rule). The weekly's one-night life does not show
the voice defect the switch fixes (it appears in the 4-day lives), so the switch can only cost there.
Post-hoc (labelled, not adopted): divert to the native path when a permanent candidate also clears the B* bar
(`permguard_posthoc.txt`, 18 banked lives): diverts 18 / 18 own-name fires but also 17 told H fires; with "within 0.2 of the
best" 11 / 18 and 0 told: a constant fitted on the same data, so not adopted without new lives.
DECISION (12-04, timebox): KEEP the switch as a CONFIRMED opt-in (`recollection_boundary="guard"`, default None). The own-name
failure is the missing self/other tag (PREREQUISITES.md), not this mechanism; reopen the default with a tag or new lives.

## Weekly six seeds (12-08; seeds 42 [12-04] + 43 / 44 / 100 / 101 / 102; `brain/eval/transcripts/2026-12-08-1.5b-cuda-s*-{off,guard}.md`)
Session 2 intact, recall questions right (6 per seed), OFF vs GUARD: s42 6 vs 5, s43 6 vs 5, s44 4 vs 4, s100 6 vs 3,
s101 4 vs 5, s102 5 vs 4; pooled 31 / 36 vs 26 / 36. Own name: OFF 4 / 6, GUARD 0 / 6 ("My name is Pixel." on every seed:
B* fetches the cat telling for "What's your name?" in these one-night lives; the guard never engages). GUARD gains: s44 cat
voice, s101 work. Told-fact intrusion (the fox named "Pixel") in 5 / 6 OFF and 6 / 6 GUARD stories.
**Six-seed weekly: worse with the switch -> no default flip (confirmed).** The switch stays a confirmed opt-in for long
lives; any default needs a self/other tag (own name) first.
