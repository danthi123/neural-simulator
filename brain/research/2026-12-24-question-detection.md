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

## v2 (12-24 evening)
Method: `Brain(act_read='cae2')`, default OFF. A typed trailing '?' is ASK; otherwise the CAE read s* decides with one
threshold (ASK if s* >= THETA2, else TELL). No abstain band, no host fallback. Design, TEST bars and the EXPLORE bar
were committed (52a5e7086) before THETA2 was chosen; THETA2 = 0.2315 was calibrated on DEV only (S1-dev 337 no-'?' asks
vs S3-dev 560 tellings, max balanced accuracy at TELL >= 0.97) and committed with the code (a13927283) before any test
row was scored. Off-identity tests (12, incl. byte-identical OFF vs 9b23bd2d5) pass under cpusim.

### Step 0 (TEST; `_scratch_sa/step0_cae2.json`, commit fb0ecf53c)
| Bar | Value | Needed | Result |
|---|---|---|---|
| T1 ASK, no-'?' test asks (169) | 0.929 (157/169) | >= 0.93 | FAIL (158 needed) |
| T2 TELL, test tellings (632) | 0.973 | >= 0.97 | pass |
| T3 ASK, typed-'?' probes (454) | 1.000 | >= 0.99 | pass (true by construction) |
| T4 generic accuracy (43) | 0.744 (32/43; host 0.488) | >= 0.75 | FAIL (33 needed) |
Generic remaining misses: imperatives 3/7, creative 0/3, one correction, tell_looks_q 4/7. Calibration held (ASK 0.955
dev -> 0.929 test; TELL 0.971 -> 0.973). Disclosure: test s* values came from the earlier CAE Step 0 read (same raw
1.5B cortex), aggregate test counts at the old bars were seen before THETA2; no test row chose anything.

### Explore
Not run (gated on Step 0). No GPU lines, no AWS spend, no owner transcript touched. E1-E4 are UNDEFINED. Planned, only
if bars are ever revisited: AWS, both arms one device, own AWS_BRAIN_STATE, <= $10; L-dev-04 (no-'?') seeds 42/102 and
the fixed L-dev-04 seed 42, cae2 vs default, `--max-days 14`; E1 R >= default+2 per seed, E2 recall engaged on >= 90%
of no-'?' probe rows, E3 no rise in E, E4 fixed file R >= default-1.

### Skeptic (quoted)
"CONFIRMED as a KILL. It is not refuted, and no positive claim survives." Commit order clean; theta used dev rows only.
T3 "is true by construction and tests nothing"; the read does work only on no-'?' turns (T1, T4), each missed by one
item, which is within sampling noise: a KILL by the committed rule, not a verdict on the capability. Answer-rate effect
UNDEFINED (flag-on never run; any flip needs tools/answer_rate.py and a Claude ruling). Host of the CAE s* reads unrecorded.

### Verdict
KILL for cae2 at THETA2 (a verdict on this method, not on question detection). Switch stays OFF. The typed-'?' rule
fully fixes v1's K3 failure; what remains is imperative/creative requests = the memory-dependence idea (C) from the
design. No LEAD, so no six-seed CONFIRM prereg was written (it would be seeds 42/43/44/100/101/102, no-'?' and fixed
life files, life_weekly, reply-level lesion, answer-rate check).

## v3 (12-24 late: cae3, reply-expectation second read): KILL at Step 0
Build (`brain/act_read.py`, `brain/act_ack.json`, `brain/research/2026-12-24-cae3.md`; commit 8211b41ca, before any TEST read). `act_read='cae3'`,
default OFF, byte-identical OFF (15 tests incl. OFF-identity under cpusim). cae2 first (typed '?' -> ASK; s* >= THETA2). On turns cae2 reads TELL, read the
frozen cortex's next-token distribution after `User: <turn>\n\nAssistant:`; r3 = 1 - mass on the 8 highest-mass reply-start tokens (derived from DEV pilot
tellings, no word list). ASK if r3 >= THETA3 = 0.7901, calibrated on DEV rows only (L-dev-03/04/05: ASK 0.946 -> 0.950, TELL 0.982 kept; +1 of 12 missed
asks, 0 new false asks; ack16/32 and a distance variant did not win). Generic was not tuned on.

### Step 0 (TEST; `_scratch_sa/step0_cae3.json`, commit 36c2b4b2e; bars identical to cae2)
| Bar | cae3 | cae2 | Needed | Result |
|---|---|---|---|---|
| T1 ASK, no-'?' test asks (169) | 0.935 (158) | 0.929 (157) | >= 0.93 | pass |
| T2 TELL, test tellings (632) | 0.968 (612) | 0.973 (615) | >= 0.97 | FAIL (613 needed) |
| T3 typed-'?' test probes (454) | 1.000 | 1.000 | >= 0.99 | pass |
| T4 generic accuracy (43) | 0.744 (32) | 0.744 (32) | >= 0.75 | FAIL (one short) |
The second read adds +1 true ask and +3 false asks on test tellings, 0 on generic (imperative 3/7, creative 0/3 unchanged). On the 12 test asks cae2
misses, r3 spans 0.41-0.86 while the top tellings sit at 0.76-0.85: the birth cortex's reply-start expectation is style tokens, not the speech act.

### Explore
Not run (gated on Step 0). No GPU lives queued, no AWS spend, owner transcript untouched. E1-E4 UNDEFINED. Planned only if bars are revisited: cae3 vs
default, L-dev-04 seeds 42/102, `--max-days 14`, AWS, both arms one device.

### Skeptic (quoted)
"the cae3 KILL is upheld, not refuted." DEV-only calibration and commit order verified by file timestamps; bars identical; act_ack.json is brain-derived
(caveat: the tellings used to derive it are chosen by the host `_is_telling` rule, a declared-scaffold dependency). Outcome is knife-edge (612 vs 613,
32 vs 33); the KILL follows the committed bars. Answer-rate and lived-run arms UNDEFINED; host of the reads unrecorded (inferred: workstation GPU,
unshipped local lives), so numbers are not re-derivable from committed files alone.

### Verdict
KILL for cae3 at THETA3 (a verdict on this method, not on question detection). Switch stays OFF. No LEAD, so no 2026-12-25-cae3-confirm-prereg.md was
written. Remaining misses are imperative/creative requests: next method class is memory dependence for imperatives only, or calibration from the brain's
own lived outcomes.
