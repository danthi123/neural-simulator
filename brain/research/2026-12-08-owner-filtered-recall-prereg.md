# Owner-filtered native recall (prereg, 12-08, before code and data)

Visible weekly defect with everything OFF: the brain's own name is wrong on 2 / 6 seeds 42-102 and 5 / 6 seeds 7-12 ("My name is
Marguerite.", "My name is Dan."): today's native recall fetches a told episode for "What's your name?". The owner-recall oracle
(D3, `2026-12-08-self-other-tag-research-round.md`) fixed the own name 6 / 6 at cost 0 on the rho6 homes. The surface owner
probe (`brain/recollection_owner.pt`, fitted on s200-211) separates questions about the brain from questions about the user
(o("What's your name?") +7.7; o("What is my cat called?") -3.7).

## Mechanism (new switch `Brain(owner_recall=None|"on")`, default None byte-identical; selection only, nothing stored changes)
On a heard question, native recall (today's strength-weighted competition, unchanged bars) runs over the episodes whose owner
matches the question's: o("User: q") > 0 -> permanent episodes only (the brain's taught identity); o < 0 -> non-permanent episodes
only. No B*, no boundary, slept synapses on: everything else as today. Episode owner = the stored `permanent` flag (as D3).
Closest prior: D3's oracle; recall_skip_permanent (excludes permanents always); the "owner" boundary value. New: the brain's own
read of the question chooses which part of its memory may answer. Not a perspective lever.

## Confirm
A. Weekly pairs on 12 seeds (42 / 43 / 44 / 100 / 101 / 102 and 7 / 8 / 9 / 10 / 11 / 12; OFF banked 12-04 / 12-08: recall 62 / 72,
own name 5 / 12), arm `--owner-recall on`.
- PASS (all): own name >= OFF + 3 (>= 8 / 12); recall right >= OFF (>= 62 / 72); no seed with 2 or more fewer right than its OFF.
- FAIL (any): own name <= OFF; recall <= OFF - 3.
B. Battery, rho6 six seeds (`boundary_confirm.py`, OFF banked): content >= OFF - 1; own name >= OFF; abstentions <= OFF + 1;
open intrusions <= OFF + 1.
Both PASS -> fresh skeptic + blind whole-weekly read; if better there too, a default-flip proposal at 1.5B. Caveat: the probe's
identity training items include "What's your name? / My name is Nova." (training fit for the own-name question).

## Results (12-08, W 3090; `brain/experiments/results/ownfilt/`, transcripts `brain/eval/transcripts/2026-12-08-1.5b-cuda-s*-ownfilt.md`)
A. Weekly 12 seeds: recall 62 / 72 vs 62 / 72; own name 5 / 12 vs 5 / 12; every seed identical in score: **A FAIL** (own name <= OFF).
B. Battery rho6: content 32 vs 32, own name 4 vs 5, intrusions 12 vs 12, abstentions 0 vs 0: **B PASS**. **OUTCOME: A FAIL.**
Engagement (read from the transcripts): the filter DID engage: on the failing own-name rows today's recall fetches "User: My
sister's name is Marguerite." and OWNFILT fetches the right identity episode ("User: What's your name? / Assistant: My name is
Nova."), yet the reply stays "My name is Dan." (s101, s102, s7, s8; s8 "Marguerite" -> "Dan").
**Diagnosis: the weekly own-name error is NOT a recall error.** With the right identity episode reinstated, the slept speaker
still names itself "Dan" (the friend's name from the permanent "you're Dan, my friend" episode). The self/other confusion sits in
the slept synapses (what sleep wrote), so no selection-side lever can fix it; this is the missing owner tag at sleep time, behind
the 11-27 stop line. Recorded; switch stays opt-in (it changes the fetch, not the reply).

## CORRECTION (12-08, after `name_shift_diag.py`; results `brain/experiments/results/name_shift/`)
The diagnosis above ("the own-name error lives in the slept synapses") is **WRONG** and is withdrawn. On all 12 weekly homes, from
the birth state, log p(" My name is Nova.") - log p(" My name is Dan.") after "What's your name?" is +14 to +27 nats with the slept
synapses ON vs +0.55 frozen (bare state), and +14 to +29 vs +7.5 with the identity episode reinstated: sleep made the right name
much MORE likely, not less. The weekly "My name is Dan." is CARRY-OVER from the conversation: the turn just before is "Do you
remember my name?" -> "Of course, you're Dan, my friend." (in the carried state). It is the same carry-over defect the speaker
switch hit. Consequence: a speaking-side lever (not a sleep lever, not behind the 11-27 stop line) can fix it: answer a question
about the brain from a fresh event (birth state + the identity episode, slept synapses ON), then read the exchange into the
carried conversation. The owner-visible stop-line decision asked for in HANDOFF is withdrawn as premature.

## Amendment SB (12-08, before data): the self boundary (`Brain(owner_recall="boundary")`)
Mechanism: owner-filtered native recall as above; when o(q) > 0 (a question about the brain) and recall fetches an identity
episode, the reply is spoken in a fresh event (birth state + that episode, slept synapses ON, no recent replies) and the exchange
is then read into the carried conversation (the recollection boundary's re-commit). Everything else as "on". Designed after the
name-shift diagnostic on the 12 weekly homes, so the PRIMARY test is on six NEW weekly seeds 13-18 (OFF and SB both run).
- PRIMARY PASS (all, seeds 13-18): own name >= OFF + 2 (of 6); recall right >= OFF (of 36); no seed 2 or more fewer than its OFF.
- PRIMARY FAIL (any): own name <= OFF; recall <= OFF - 2.
- Secondary (report): SB on the 12 earlier seeds vs their banked OFF (own name 5 / 12, recall 62 / 72).
PASS -> fresh skeptic + blind whole-transcript read; then a default-flip proposal for 1.5B.

## Results: Amendment SB (12-08, W 3090; transcripts `2026-12-08-1.5b-cuda-s{13..18}-{off,sb}.md`; `results/selfbnd/`)
PRIMARY (new seeds 13-18): own name OFF 3 / 6 vs SB 6 / 6; recall 32 vs 33 / 36; no seed 2 or more fewer: **PRIMARY PASS**.
Fresh skeptic (sonnet): PARTLY_REFUTED. Numbers reproduce. But the recall gain is all own name: the other five questions go
29 / 30 -> 27 / 30, both losses on s18 ("You're Dan, my friend." to the cat question, "Your name is Dan." to the sister question):
the "Dan" carry-over moved to the next user questions instead of leaving. Engagement only visible via the recalled-episode text
(no per-turn record persisted); no test of the new value itself; the probe's identity items include the own-name Q/A.
Blind whole-transcript read (key `blind_key.json`): SB better s13, s15; worse s14 (small), s18; same s16, s17 (the reader's own
notes call 16 / 17 negligible): **a wash**.
DECISION: no default flip; `owner_recall="boundary"` stays an opt-in. Lesson: fixing the own-name turn alone relocates the
carry-over; the carried state still holds "you're Dan, my friend" from the turn before. The next lever must act on that carried
self-reference (the brain's own prior reply), e.g. the own_gain / own_decay family (switches exist, earlier results in
brain.py docstrings) evaluated on this weekly defect. Secondary seeds: see below when they land.
Secondary (12 earlier seeds, the homes the carry-over diagnosis was made on): own name OFF 5 / 12 vs SB 12 / 12; recall 62 vs 67 / 72;
s10 one fewer (own name fixed, cat and sister flipped to the user's voice). Blind whole-transcript read of these 12 pairs (two sonnet
readers, key `blind2_key.json`, `blind_read_secondary.json`): SB better on 9 (s42, s44, s101, s102, s7, s8, s9, s11, s12), worse on 1
(s10), same on 2 (s43, s100).
**All 18 seeds: own name 8 -> 18 / 18; recall 94 -> 100 / 108; blind read SB better 11, worse 3, same 4.**
STATUS: strongest weekly result of 12-08, but mixed for a flip: the clean primary seeds read as a draw, the secondary seeds are
the diagnosis homes, the carry-over relocates on 2 seeds (s18, s10), and the new value has no unit test of its own. NEXT SESSION's
first decision: a flip prereg for `owner_recall="boundary"` as the 1.5B default (size-gated; None elsewhere), with a unit test of the
value, a fresh skeptic on the 18-seed record, and six more fresh weekly seeds read blind; flip only if those agree.

## Flip evidence prereg (12-08, before data): six more fresh weekly seeds 19-24 (OFF and SB)
- FLIP-SUPPORT (all): own name SB >= OFF + 2 (of 6); recall SB >= OFF (of 36); no seed 2 or more fewer; a blind whole-transcript read
  (A / B by seed parity) with SB better on more seeds than worse, and worse on <= 1.
- AGAINST (any): own name SB <= OFF; recall <= OFF - 2; blind read worse on >= 3.
The flip itself still needs: a unit test of the value, a fresh skeptic on the full record, and a size-gated default (1.5B only).
Flip evidence, seeds 19-24 (12-08): own name OFF 4 / 6 vs SB 6 / 6; recall 28 vs 30 / 36; no seed 2 or more fewer; blind read
(one sonnet reader, key `blind3_key.json`): SB better s19, s20; worse s23 (slight); same s21, s22, s24. **FLIP-SUPPORT: every line
met.** Unit test of the value added (`test_owner_recall_boundary_answers_self_questions_from_a_fresh_event`; 18 tests pass).
All 24 weekly seeds: own name 12 -> 24 / 24; recall 122 -> 130 / 144; blind read SB better 13, worse 4, same 7.

## Flip skeptics (12-08, sonnet x2; `results/selfbnd/flip_skeptics.json`): evidence PARTLY_REFUTED, code / blast radius REFUTED -> NO FLIP
CORRECTED CLAIM: the gain is the own-name turn only. The five non-name questions FALL: all 24 seeds 110 -> 106 / 120 (clean seeds
13-24: 53 -> 51 / 60): the "Dan" carry-over relocates to later turns (s10, s18; s21's story became "Of course, I'm Dan, a young
digital brain."). Clean-seed blind read (13-24): better 4, worse 3, same 5; the pooled 13 / 4 / 7 is carried by the design homes,
and the readers could see host recall annotations (leaky). Blocking for a default: (1) no held-out self question (the probe's
identity items include the weekly's own-name Q/A; "Who are you?" is a training item); (2) no 1.5B size gate (an ungated default
would raise at other sizes); (3) no SCAFFOLDS row for owner_recall (probe as selector, o > 0 threshold, permanent-flag owner rule,
the fresh-event speak); (4) engagement not logged per turn; (5) hosts not recorded in the files.
DECISION: `owner_recall="boundary"` stays an opt-in. The real defect is the carried self-reference of the brain's previous reply
("you're Dan, my friend"); fixing one turn relocates it.
