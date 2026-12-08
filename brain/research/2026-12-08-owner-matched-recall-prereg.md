# Owner-matched recall for the recollection boundary (prereg, 12-08, before code and data)

From: owner-code D1-D3 (`2026-12-08-self-other-tag-research-round.md` Results): the frozen cortex codes a SURFACE owner (speaker
label / person; crossed transfer 0.000, so the abstract tag stays MISSING), but that code separates "What's your name?" from the
"Pixel" winner on 6 / 6 rows and flags 0 / 26 right B* recalls; the owner-recall oracle fixes the own name 6 / 6 at cost 0.
The recollection boundary (`Brain(recollection_boundary="guard")`) is CONFIRMED on six 4-day lives but loses the own name in the
weekly (0 / 6; "My name is Pixel.") because the guard never engages. Selection only: nothing stored changes; not a perspective
lever.

## Mechanism (new switch value `recollection_boundary="owner"`, default None unchanged)
A fixed linear read (the ROC probe of D1, at its dev-chosen layer, of the frozen cortex's read of a text) gives o(text); sign
> 0 = brain-owned. On a heard question with the switch on: if o(question) > 0 (a question about the brain), the turn takes
today's native recall path (no B*, no boundary), as "guard" does on a permanent weighted winner; else B* runs over the
non-permanent candidates only (permanent identity episodes excluded from the B* top 8), and a fire opens the boundary as today.
The probe weights are FITTED ONLY ON the 12 B* lives s200-211 (their tellings and identity items, D1's pool construction), never
on the six test seeds; saved as a declared scaffold constant (`brain/recollection_owner.pt`, SCAFFOLDS.md row: a fitted linear
read standing in for the missing abstract self/other tag).
Closest prior: the "guard" value (permanent weighted winner), recall_skip_permanent, the D3 oracle; role-conditioned retrieval.
New: the route is chosen by the cortex's own read of the question's owner, not a stored flag.

## Gates
- G1: switch None byte-identical (the existing test extended); "owner" refuses a size with no probe.
- G2: on the six seeds, o(question) > 0 for "What's your name?" on 6 / 6 and < 0 on >= 90 % of told H / rotating questions.

## Confirm (six seeds 42 / 43 / 44 / 100 / 101 / 102)
A. Battery on the rho6 homes (`boundary_confirm.py`, arm OWNER; OFF and GUARD banked in `results/boundary_confirm/`):
- PASS (all): listener >= OFF + 5; content >= OFF; own name >= OFF; abstentions <= OFF + 2; never-told false <= OFF + 1;
  open intrusions <= OFF + 1.
B. Weekly pairs (seed 42-102, OFF banked 12-04 / 12-08: recall 31 / 36, own name 4 / 6):
- PASS (all): recall questions right >= 31 / 36; own name >= 4 / 6; no seed with 2 or more fewer right than its OFF.
- FAIL (any): recall <= 28 / 36; own name <= 2 / 6.
Both A and B PASS -> fresh skeptic (land-result lenses), then a default-flip proposal for 1.5B with the weekly transcripts read
whole. Else: recorded; the switch stays opt-in.

## Results (12-08, W 3090; `brain/experiments/results/owner_recall/`, transcripts `brain/eval/transcripts/2026-12-08-1.5b-cuda-s*-owner.md`)
G2 passed (rc 0; `g2.json`). A. Battery, six seeds, OFF vs OWNER: content 32 vs 41, listener 0 vs 23, own name 4 vs 4, open
intrusions 12 vs 10, never-told false 14 vs 12, abstentions 0 vs 0: **A PASS** (every line).
B. Weekly pairs: recall OFF 31 / 36 vs OWNER 28 / 36; own name 4 / 6 vs 4 / 6 (the "My name is Pixel" failure of GUARD is gone:
GUARD 0 / 6); s100 drops 6 -> 4 (cat, sister). **B FAIL** (recall <= 28 / 36; s100 2 fewer). **OUTCOME: A PASS, B FAIL -> the switch
stays opt-in; no default flip.**
Caveats (disclosed): the own-name item "What's your name? / My name is Nova." is among the probe's identity training items; probe
lives and test lives share the dev fact pool; fp16 jitter ~0.03 in o can flip questions with |o| < 0.05.
Reading: owner routing fixes what it targeted (own name restored to OFF's 4 / 6, battery gains kept); the weekly's remaining loss
is the boundary reply itself on one-night lives (cat / sister answered by the frozen speaker from a fresh state: "My cat is called
Pixel." style voice or a wrong name), where today's slept speaker already answers right. The boundary pays on 4-day lives and
costs on 1-night lives: a candidate next step is to engage it only when the slept speaker's own answer is in the user's voice
(not designed here).
