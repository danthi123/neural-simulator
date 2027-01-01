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
