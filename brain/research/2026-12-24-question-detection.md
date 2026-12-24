# Question detection from cortex state (CAE): KILL at Step 0, 2026-12-24

## 1. Defect
Question vs telling is decided by host string rules: `_is_telling` (brain/brain.py l.303: no trailing '?' and no
12-word request prefix), and a trailing '?' is required at hippocampus.py recall (l.227) and about 12 sites in
brain.py (selfmon route, inner recollection, owner recall). Natural users omit '?'. Then HWQ recall and the inner
recollection never run and the question may be stored as a telling. Counts from the original lives (no added '?'):
393 no-'?' probes, 79 stored as tellings, plus 138 in-life turns. The rule also misreads tellings
("what a week it has been"). On the generic set (43 turns) the host rule is wrong on 22 (21/43 = 0.49).
Day-40 probe: same 50 questions with '?' gave R 8 vs 5.

## 2. Ground (record + prior art)
- Record: only the host rule (SCAFFOLDS l.6); plan item (e) covers the store half only; the old track had a regex
  (50dcec8fb, 690e87a75). Nothing reads the speech act from cortex state.
- Prior art (search snippets, not read in full): dialogue-act classification and linear act probes are mature.
  So "a probe can read it" is taken ground; novelty could only be downstream behaviour in a growing brain.
- Material: `_scratch_sa/GROUND.md`, `_scratch_sa/probes_generic.json`.

## 3. Design (CAE, cortical act expectation; `_scratch_sa/DESIGN.md`, 9b23bd2d5)
The frozen raw cortex reads 'User: '+text once; at clause ends (closure >= 0.5, plus last two positions) take the
question share s = P(?)/(P(?)+P(.)+P(!)); s* = max. s* >= 0.65 ASK (recall, not stored); <= 0.35 TELL; else
abstain to the old host rule. Zero fitted parameters, declared capped scaffold (SCAFFOLDS row). Switch
`Brain(act_read='cae')`, default OFF, byte-identical off (10 tests pass under cpusim). Rejected: B grown ask axis
(teacher contrast pairs), C memory dependence (circular, kept for imperatives).

## 4. Step 0 (bars K1-K5 committed before the read, unchanged after)
| Bar | Value | Needed | Result |
|---|---|---|---|
| K1 ASK rate, 337 no-'?' life asks | 0.911 | >= 0.95 | FAIL |
| K2 TELL rate, 560 stored tellings | 0.977 | >= 0.97 | pass |
| K3 ASK rate, 394 typed-'?' probes | 0.939 | >= 0.97 | FAIL |
| K4 generic accuracy | 0.721 (host 0.488) | >= 0.80 | FAIL |
| K5 abstain rate | 0.017 | <= 0.10 | pass |
AUROC of s*: 0.986 / 0.995 / 0.981 (test lives) / 0.886 generic. Generic by category: no-'?' 10/10 (host 5/10),
meta 6/6, imperative 0/7, creative 0/3. 30 S1 and 34 S2 reads fall in 0.8-0.9; a lower ASK bar would pass K1/K3,
but bars were not moved (that is a new design).

## 5. Explore results
Not run (gated on Step 0). No life_long arms, A2, replays, or AWS spend. Owner transcript not touched.

## 6. Skeptic (quoted)
"the KILL stands, and the question-detection round (CAE, cortical act expectation) is not refuted. CAE is not a
default-on candidate." Bars fixed before the read confirmed; numbers match the JSON. Defects: DESIGN said host
recall was 0 on S1 but the JSON shows host_ask_rate 0.602; S5 has 347 turns, not ~1.8k (disclosed); no host recorded
for the run (where_ran unknown); S5 ASK sample of 20 not hand-checked. On typed-'?' probes CAE regresses
(24 of 394 not ASK), a FLIP-HURTS-ANSWERS signature, so any later flip needs a Claude ruling.

## 7. Verdict
KILL for this method at these thresholds (a verdict on the fixed-threshold birth read, not on question detection).
Switch stays OFF. Signal is strong (AUROC 0.98-0.99); the miss is calibration at birth and imperative/creative
requests. Next method classes (a new design, new prereg): (i) C memory dependence for imperatives only;
(ii) calibrating the read from the brain's own lived outcomes once such a signal exists.

## 8. Six-seed CONFIRM outline
Not applicable (no LEAD). Were a successor to pass Step 0: seeds 42/43/44/100/101/102, both life files
(fixed and no-'?'), life_weekly, reply-level lesion (act forced TELL must reproduce default), answer-rate check.
