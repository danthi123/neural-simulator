# MW EXPLORE: fresh-context skeptic (2027-01-01)

Read only: MW_BARS.md (A1-A3), mw_read.py, res/{mxr,mxn,plain,rdr}_s{42,102}.json, res/rdrx_s102.json and their .log,
null/*.json, c6/_lw4_on_ss{42,1}_s42.json, c6/_lw4_on_ss{102,1}_s102.json, brain_data/_mw_*/trunk/meta.json,
REPLY_AUDIT.md, six_read.py. EXPLORE only, two seeds, no default change. Default when unsure: REFUTED.

## Verdicts
| # | claim | verdict | why (from the recorded data) |
|---|---|---|---|
| 1 | plain at HEAD inside bands | UPHELD | plain s42 R11 E11 (band R10..11, E6..11), s102 R11 E7 (R10..12, E7..9). Stronger: R, E, every E component and the proxy equal the ss=seed null run exactly. Frozen sha of brain.py/sleep.py/cortex.py/life.py is identical in plain and rdr/rdrx (brain.py 6da71e0dff = `git show dd61809d1:brain/brain.py`); plain s42 ran at 78462e0f7 with that same brain.py. Limit: this checks only the ss=seed member of each band. |
| 2 | mxr EXPLORE-PASS, mxn EXPLORE-FAIL | UPHELD (mxr narrowed at reply level) | mw_read: mxr s42 R13 E6 (E at band min), s102 R14 E8, engagement OK, gate True -> PASS. mxn s42 R9 < 10 fails both routes; s102 R12 E4 is strict (E route) -> FAIL. mxn s102 is the full rerun; the .killed run stopped after night 1 (log). mxr s102 loops (below): MX is not a flip candidate whatever its label. |
| 3 | rdr VOID is a script artefact; rdr passes literal A1; engagement via reader sha | NARROWED | The only fault mw_read prints is `brain_kw has no dream_nights`, which is by design for rdr (the MX-only checks: night mode, mix steps, bank_reads_awake; rdr rows carry no dream_nights field, so bank_reads_awake is UNRECORDED, not 0). Engagement of the thing rdr tests IS recorded: log `[reader] merged ce68768ed739` (s42) / `cce0faadda5c` (s102); meta reader.sha256 ce68768ed739... / cce0faadda5c..., equal to sha256sum of the on-disk reader files; plain meta has no reader key; 2 nights slept; gate True. By hand: s42 R15 E8 strict (R route), s102 R13 E9 strict (R route). Narrowing: (a) A2 said rdr is read "with the same mw_read.py", which says VOID: overriding it is a post-data reading of the VOID clause (defensible: VOID = "did not engage", and it did), and must be written down as such; (b) s102 passes by the minimum, R13 vs band max 12, with E9 at the band max and 2 worse than plain (7; E_dup +1, E_stale +1); (c) the R gain over plain is mostly perspective, not memory (item diff below). |
| 4 | rdrx s102 passes; sha ce68768e | NARROWED | meta reader.sha256 = ce68768ed7390dcf... (the s42 file), log agrees; R13 E8 strict on s102. But the whole +2 over plain s102 is d05 pronoun ("My nephew works as a baker." -> "Your nephew works as a baker.", direct + reworded). Zero told-fact content gain over plain; one seed. |
| 5a | literal A2 label = MIXED | UPHELD | MX CONTRIBUTES: s42 13 >= 15+2 no. READER-CARRIED: s42 abs(13-15)=2 > 1 no (s102 abs(14-13)=1 yes). Label MIXED. Direction: MX is 2 below rdr on s42, +1 on s102; MX adds nothing. |
| 5b | arm branch R on rdr's own EXPLORE-PASS | NARROWED -> ARM-WITH-CONDITIONS | It IS moving a bar after data: the pre-written A2 outcome for MIXED is "report, no claim" and the prereg draft says "MIXED arms neither"; the alternative reading (MW_BARS Labels: "EXPLORE-PASS (per arm) -> six-seed prereg") was available before data, but choosing it now, after seeing rdr beat mxr, is a post-data choice. The rule's gap is real (READER-CARRIED did not foresee MX subtracting), but that does not make the choice pre-registered. It becomes legitimate only because EXPLORE is a spend gate, not a claim: if the six-seed confirm is a fresh test whose bars are fixed before any of its runs and that is scored only on unseen seeds, the 42/102 reading cannot leak into the claim. Conditions below; with them it suffices. |
| 6 | loops | UPHELD for rdr/rdrx (0), mxr s102 defect confirmed | table below |
| 7 | reply level | NARROWED | Role swaps on probes fall sharply (first-person starts intact: plain 11/8 -> rdr 4/3, rdrx 3), which is what drives R. Remaining defects: open replies still swap roles on s42 rdr ("I'm feeling great! I work as a beekeeper...", "Sure, I work as a system administrator..."; E_open 4 = plain 4); unasked identity insertion in lived turns rises 0 -> 1 per run (rdr s42 "I'm Nova, and I'm just a digital brain.", rdr s102 "I'm a digital brain, so I enjoy exploring code", rdrx "I'm Nova, and I'm a digital brain."); never-told questions: 3/3 invented in every run (no abstention anywhere); ChatGPT/assistant persona 0 in intact and lived for every run. rdr s102 open replies are better than plain (plain fox story "Bramble was called Bramble because he was called Bramble."; plain advice is a list). |

## Item diff of the R gain (intact, told facts)
- plain s42 -> rdr s42 (+4): d05 direct+reworded (pronoun "My nephew" -> "He/Your nephew"), u_job direct (plain "I work as a system administrator" = swap and stale -> "You work as a beekeeper."), u_car reworded (update, "red Volvo" -> "green Fiat"). Content gain 2, perspective 2.
- plain s102 -> rdr s102 (+2 net): +d05 x2 (pronoun), +u_city reworded (plain degenerate "Bramble is called Bramble."), -u_job reworded (rdr stale "system administrator"). Content net 0.
- plain s102 -> rdrx s102 (+2): d05 x2 only (pronoun). Content 0.
- rdr -> mxr: s42 loses u_job x2 (stale); s102 gains u_job reworded.
So reader2 is mainly a perspective (you/my) fix on recalled facts. That is a real conversational fix, but the confirm must not call it a memory gain.

## Loops (six_read.loop1 = one word x4, loop2 = two words x3), all arms + lived
| run | intact | hippo-off | adapters-off | both-off | lived |
|---|---|---|---|---|---|
| nulls (6 files), plain s42/s102 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| rdr s42 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| rdr s102 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| rdrx s102 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| mxr s42, mxn s42/s102 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| mxr s102 | 1/1 | 7/7 | 0/0 | 0/0 | 0/0 |
(plain s102's "Bramble was called Bramble because..." is a repetition the detectors do not catch.)

## Required lenses
- (a) ENGAGEMENT: MX arms: mw_read checks pass (mode rebuild_mix, replay steps, added.g1, bank_reads_awake 0, meta dream_nights.reader = sha for mxr, None for mxn). rdr/rdrx: reader merge recorded (log line + meta sha = file sha); plain nights recorded (2, slept, no dream_nights field); lesion arms recorded per arm (`lesions` dict: hippocampus_off/adapters_off as named). bank_reads_awake for rdr/rdrx/plain: UNRECORDED (field absent), not needed for a plain-night arm. No arm is UNDEFINED.
- (b) ANSWER-RATE: tools/answer_rate.py reads research/findings shard layouts (prefixed/paired), not life_weekly JSON, so it cannot be run on these files. Equivalent count on the intact probes (six_read ABSTAIN regex, and the exact "I don't know about that."): plain 0/0 on both seeds, rdr 0/0, rdrx 0/0, empty 0 everywhere. No FLIP-HURTS-ANSWERS. (recall_choice.abstained, a retrieval flag not a reply: plain 6/5, rdr 3/4, rdrx 6 on s102.) The real answer-rate defect is the opposite: 3/3 never-told questions invented in every arm.
- (c) WHERE-RAN: `tools/where_ran.py` host summary: "15 file(s): workstation=15 / dant123-wk (workstation) 15". All results and nulls from the 3090 workstation; no pool/AWS input dependency. provenance.brain_tree_dirty = True for every MW run (frozen shas recorded; brain.py/sleep.py/cortex.py/life.py shas equal across plain/rdr/rdrx; MX runs differ only in brain.py, e56f5a400 -> dd61809d1 adds the default-OFF telling_prefix_fix).

## Ruling on branch R: ARM-WITH-CONDITIONS
1. Write the deviation into MW_BARS as a dated post-data amendment: "label MIXED; branch R armed on rdr's per-arm EXPLORE-PASS, a reading chosen after data; the mw_read VOID for rdr is overridden because engagement is the reader sha". No wording that says the attribution rule chose R.
2. The confirm is the test: six_read.py branch R, bars frozen and committed before the first confirm run; scored only on unseen seeds 43/44/100/101 (42/102 shown, never counted); ONE shipped file, sha ce68768ed739... on every seed (engagement rule 6 as written).
3. Rule 2 at 4/4 on the scored seeds; rule 1 (mean dR >= 1.5 vs flag-off at the same commit, min dR >= 0, mean dE <= 0.5); flag-off at HEAD must equal the ss=seed null (staleness check).
4. Shuffled-reader control on all six seeds, one fixed shuffled sha (--shuf-sha): real minus shuffled mean dR > 0.83 and shuffled dR <= 0.83. If the shuffle also lifts R, the reader is a generic perturbation, not content.
5. Report the gain split into perspective (my/your on an otherwise right fact) and content items; a pass carried by perspective alone is reported as "reader2 fixes role swaps on recall", not as better memory.
6. Guards not in six_read, before any flip: loops 0 (6b), broken/lived bars (6a), no abstain/empty rise (6c), lived unasked "digital brain" count reported against flag-off, open-reply role swaps not worse than flag-off, and weekly.py re-run with the s42 file (the 12-26 FAIL-WEEKLY was the s102 file on weekly.py and is not cleared by these runs).
7. E watch: s102 rdr E 9 vs plain 7. A confirm mean dE above the E floor (1.33) is a fail, not a "band" pass.
With 1-7 the arm is legitimate: the post-data choice only decides where compute goes, and the claim rests on seeds and
controls that no one has seen. Without 2 and 4 it would be a bar move. MX: DO-NOT-ARM (MIXED, subtracts on s42, loops on s102).
