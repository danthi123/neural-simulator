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
