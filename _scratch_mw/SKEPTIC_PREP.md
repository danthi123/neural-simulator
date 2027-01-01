# Skeptic: MW reply audit, flip prereg draft, telling_prefix_fix (2027-01-01)

Fresh context. CPU only. Nothing fixed here.

## Verdicts
| item | verdict |
|---|---|
| 1. REPLY_AUDIT.md | NARROWED |
| 2. FLIP_PREREG_DRAFT.md | REFUTED (do not arm as written) |
| 3. telling_prefix_fix | NARROWED (OFF holds; ON stores real questions) |

## Lenses
- (a) Engagement. Audit lesions engaged: rows carry `lesions`; adapters-off arms record `adapters_on` False (28 of 30, 2 none),
  hippocampus-off arms recall 0 of 30. MX nights: `rebuild_mix`, 480 replay steps. Reader: sha is in trunk meta.json only,
  not in the result JSON. Prefix fix: no record says the fix changed a turn, so a future ON arm is UNDEFINED as it stands.
- (b) Answer rate. Audit data: intact abstentions mxr 0/30 (s42, s102), null runs 0 or 1, mxn s42 1. No drop for mxr.
  No default-on candidate is armed yet, so no NEEDS line. `tools/answer_rate.py` was not run: it reads old-track arm files.
- (c) Where run. `tools/where_ran.py`: mxr s42/s102, mxn s42: workstation=3; all 18 null runs: workstation=18 (dant123-wk).
  Validity depends on it: the readers are in gitignored `brain_data/` on this machine, and the null bands are 3090 only.

## 1. Audit: NARROWED
Reproduced from the JSON: all R/E rows; mxr intact abstain 0; all three never-told asked and invented; "Pixel Pixel" loop
1 (s102 intact) and 7 (s102 hippocampus-off), none in nulls or adapters-off; repeats 15/30 and 12/30; adapters-off R 13 = 13
(s42, 14 identical replies) and 13 vs 14 (s102, one item u_job); hippocampus-off R 10 and 4, null 0,3,9 and 4,6,4; the d05 and
u_car item diffs against ss2; first-person counts for mxr (0) and mxn (8).
Wrong:
- "ChatGPT: 0 anywhere" is false. Null s102 both-off (ss=seed and ss1): `I'm a digital brain, but you can call me "ChatGPT".`
  Fix: "0 in every MX run".
- "null 8-10" identical replies: the three nulls give 10, 10, 8 (s42) and 10, 6, 10 (s102). Fix: 6-10.
Narrow:
- "The one real memory gain is the s42 car update" holds against ss2 only. s102 u_city also beats ss=seed and ss1
  (the audit lists this a few lines below).
- The both-off abstain and persona cells are by eye with no stated rule. `mw_read.py`'s abstain regex gives 0 and 0 there
  (table says 3 and 2). State the rule, or mark the cells as by eye.
- `_scratch_mw/res/` is untracked. Commit the JSON the audit cites.

## 2. Prereg draft: REFUTED
Reproduced: the whole null table (18 files), reader sha, V2 figures (+0.028 guard, 17.6 / 17.3 min), stage totals 12.0 and
20.0 h, AWS 22 and 36 A10G-h.
Faults, each with the fix:
1. "Before any data of these arms" is false. mxr s42 has the same kwargs as branch MX ON dev s42 and has been read
   (R13/E6). The queued rdr s42 is branch R ON dev s42, and it must be read before arming (the A2 label needs it). Fix: say
   so; score the six-seed count without s42, or require it on 43/44/100/101 (4/4 or 3/4, fixed now).
2. The invention guard cannot fail. E_never is 3 of 3 asked in all 18 null runs, so pooled ON <= OFF always holds.
   Fix: drop it or use an instrument with headroom.
3. "dR falls back on OFF" (rule 5) is not a test: OFF is the baseline, so it holds by definition. There is no within-home
   reader lesion; say that, and name the shuffled reader as the only content control.
4. The shuffled control is defined on dR only and has no null band. Under an E-route pass mean dR can be 0 or negative
   and "less than half" means nothing. With 2 seeds, half of +1.5 is inside null noise (null-vs-null dR reaches -3, +2).
   Fix: define it per route, on all six seeds or against a stated noise floor.
5. Rule 4 (test2) has no null band and no size: a mean of +0.17 with four ties passes, and E has no bound on the R route.
   test2 nulls exist (`brain/eval/transcripts/c6/_lw4_t2on_ss{seed,1}_s*.json`, 12 files). Use them as the band, with a
   minimum mean and an other-metric bound.
6. Branch MX changes two things against OFF (reader and dream nights). The reader-only arm runs on dev only, so test2, long
   life and the guards cannot attribute anything to MX. The fallback "branch R is judged on the reader-only arm plus its
   own guards" has no test2 or long-life data for R. Fix: on MX fail, R starts its own full run; or add reader-only to
   test2 and long life. State which arm the MX shuffled control runs under (its time assumes plain nights: 15.1 min
   runs make stage 3 about 2.1 h).
7. The A2 label comes from seed-matched readers (s42 and s102 files); the shipped file is s42 only. The label therefore
   partly describes a file that is not shipped. Fix: run rdr s102 with the s42 file before arming, or state it as a limit.
8. Engagement (rule 6) asks for the reader sha in ON rows. Result rows have no sha field (checked mxr s42). As written
   every ON run is UNDEFINED. Fix: write the sha into the result JSON, or read trunk meta.json and say so.
9. Answer rate: "ON abstain <= OFF + 1" and "Any rise needs a written ruling" disagree. Pick: any rise needs the ruling.
   The proxy regex misses "I don't have information on ...", which occurs in these runs. It covers life_weekly only, not
   weekly, long life or open_conv.
10. The s42 file failed a broken-reply guard, and no stage has a broken-share bar (only repeated words, empty, abstain).
    `mw_read.py` already computes `broken`; set its bar now against the null runs.
11. Minor: the ss=2 files for 43/44/100/101 are not untracked; identical copies are committed in
    `brain/eval/transcripts/c8/`. "+3.2 h" for stale nulls counts the six OFF runs twice (about 2.1 h extra).
Rule 2's new 4-of-6 threshold is disclosed and marked to confirm; fix it before rdr is read.

## 3. telling_prefix_fix: NARROWED
- OFF: UPHELD by the code path (`old` is returned unchanged when the flag is off; `re` import and one attribute are the only
  other changes). New test file: 29 passed (`tools/cpusim.sh 4`). The test is function-level plus a stub; no pinned-commit
  reply comparison was run, unlike earlier switches. No default-on claim.
- Host English: it adds no output text or template. It does add a host English cue rule (wh-word list, clause-break regex,
  8 words) on input, hand-set on 5 turns that are also its tests. It is declared in SCAFFOLDS.md. It must not count as a
  capability, and a flip would widen the banned kind of rule; keep OFF unless a held-out count justifies it.
- Real questions stored as tellings: YES. ON gives True (OFF False) for each of:
  `how old am I. do you remember at all`, `where did I put my keys, I can't find them anywhere`,
  `who did I say my sister was, remind me please`, `why is the sky blue, explain it to me simply`,
  `when is my appointment, I need to know today`, `what car do I drive. I am asking you`,
  `what should I cook tonight, I have eggs and rice`, `how are you today, I hope you are well`.
  "Long two-clause question" in SCAFFOLDS.md understates it: 8 words is an ordinary question.
  Such a turn is also affected beyond storage: the abstain check is skipped, it can trigger the inquiry branch, and it
  leaves the day buffer of non-telling turns.
- Required before any ON arm counts: record in `info` when the fix changed the decision; add the cases above to the tests
  as known false positives; count flips on held-out turns (all turns of the dev lives, not the 5), questions against
  tellings.

## Recheck v2 (fresh context, CPU only; reviews the prereg at 398d25d8b; nothing fixed here)

Recomputed from the 30 null JSONs, all six seeds (more than the two asked): the section 4 table, test2 totals, the noise
floor (dR 0.83 / 1.33 E on six seeds, 1.25 / 1.25 on four), every 6a broken count and the 6b loop count (0 everywhere)
match. Reader sha matches the file. Section 7 arithmetic matches.

| s2 fault | recheck | reason |
|---|---|---|
| 1 seen data | FIXED | stated in section 0; dev count on 43/44/100/101. Residual: rule 4 six-seed means include seen 42/102 |
| 2 invention guard | FIXED | dropped (its stated reason is wrong on test2, see N3) |
| 3 "falls back on OFF" | FIXED | removed and said why |
| 4 shuffled control | FIXED | per route, six seeds, against the noise floor (see N1) |
| 5 test2 no band | FIXED | band, minimum total, other-metric bound |
| 6 MX confounded | FIXED | RO on dev, test2, long life; R fallback has data; shuffled nights stated |
| 7 seed-matched label | FIXED | rdrx_s102 artifact check (A3) and stated limit |
| 8 sha not recorded | FIXED | trunk meta.json `reader.sha256` (brain.py:4052; present in mxr s42/s102 homes, absent in mxn) |
| 9 answer rate | FIXED | one rule, regex covers the "don't have information" form (residual N6) |
| 10 broken bar | FIXED | life_weekly dev and test2 bars; weekly, long life, open_conv still have none |
| 11 nulls/time | FIXED | committed c8 copies used; OFF not counted twice |
| 4-of-6 note | FIXED | now 4/4 of 43/44/100/101, committed with no rdr file in res/ |

### New faults (open; fix before arming)
- N1 (control missing): the shuffled-reader arm has no validity requirement (broken bar, loop bar). A shuffle that
  wrecks the cortex gives dR <= 0.83 and passes the R-route content control by itself. Require the shuffled arm to meet
  6a/6b, else the control is UNDEFINED.
- N2 (bar punishes a real gain): literal A2 strict fails a seed better than the band on both metrics. Seed 101 (E band
  7..7, R max 15) passes the R route only with R = 15/15 and E exactly 7; R 15 with E 6 FAILS. With 4/4 required, one such
  seed blocks the flip. Seeds 43/44/100 have the same property. The rule is inherited from Amendment A1; state the
  consequence and decide before rdr is read.
- N3 (number wrong): 6c says E_never is "3 of 3 in every null run". It is 2 of 3 in both test2 s101 nulls.
- N4 (commands): weekly, long life and open_conv rows omit `--model 1.5b --device cuda`. weekly defaults to the 0.1B
  cortex on CPU.
- N5 (ambiguous stop): "run the MX long-life pair for s42 first and stop if it fails" has no one-pair criterion (the
  long-life bars are pooled over six).
- N6 (minor): the abstain regex misses "I don't have access to ..." and "I don't have your brother's name" (both-off
  rows of mxr/mxn). The answer-rate rule names no arm (intact, lived, lesions). 6b misses two-word loops.

### Lenses
- (a) Engagement: mxr s42 meta reader ce68768e (also dream_nights.reader); mxr s102 cce0faad; mxn s42 no reader. No
  shuffled or six-seed ON arm exists yet: UNDEFINED.
- (b) Answer rate (regex of 6c, intact): mxr s42 0, s102 0, mxn s42 1 (adapters-off 2); null intact 0 or 1. No rise for
  mxr. No default-on candidate armed, so no NEEDS line.
- (c) Where run: `tools/where_ran.py` on 30 nulls + mxr s42/s102 + mxn s42: workstation=33 (dant123-wk). Validity
  depends on it: bands are 3090, and the reader sits in gitignored `brain_data/` there; an AWS long-life split must
  upload it.
