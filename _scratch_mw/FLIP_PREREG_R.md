# ARMED 2027-01-01, commit: the commit that adds this file (parent 0f1186c27): six-seed default-flip prereg, BRANCH R ONLY

Candidate: `Brain(reader_path="brain_data/_tu_reader2_g1l15_s42")`, plain nights. One file on every seed, sha256
`ce68768ed7390dcfe110c0d477b69128fbf22b927c52c4ca5383d0e968171fb0`. Shuffled control file
`brain_data/_tu_reader2_g1l15_s42_shuf`, sha256 `f73809c67034bb7c2c2ae059e145b0b189b4fb638b4da3dd8eeb389c2748fb25`.
Branch MX is NOT armed. Nothing here flips a default by itself.

## A. How this was armed (read first)
The A2 label read **MIXED**, whose pre-written outcome is "report, no claim", and the draft said "MIXED arms neither".
Branch R is armed on rdr's per-arm EXPLORE-PASS. **That reading was chosen after the data were seen.** The mw_read VOID
for rdr (`brain_kw has no dream_nights`, an MX-only check) is overridden because engagement is the reader sha. The
attribution rule did not choose R. Source: `SKEPTIC_RESULT.md` (0f1186c27), ARM-WITH-CONDITIONS.

## B. Data already seen
- Dev ON seed 42 = `res/rdr_s42` (R15 E8). Dev ON seed 102 with the shipped file = `res/rdrx_s102` (R13 E8). Both are
  used as the s42/s102 ON runs, shown and never counted in rules 1 and 2; they are not rerun.
- Also seen: rdr_s102 (s102 reader, not the shipped file), mxr s42/s102, mxn s42/s102, plain s42/s102, all nulls.
- **Not seen:** every ON run on 43/44/100/101, every test2 run with the reader, every shuffled run.
- Rule 4's six-seed means include the two seen ON seeds.

## C. Skeptic conditions (they override the copied text below where stricter)
1. The deviation in A is recorded in `MW_BARS.md` (amendment A4).
2. Bars are frozen now, before the first confirm run: `six_read.py --branch R`, unchanged, sha256
   `4be222d9c8be5170a560b309d90148dd1150946549183838960d4ee1cd234168`. Rules 1 and 2 are scored only on 43/44/100/101. The s42 file on every seed.
3. Rule 2 at 4/4. **Rule 1 is the R route only** (mean dR >= +1.5, min dR >= 0, mean dE <= +0.5 against flag-off at the
   same commit). The E route of section 5.1 is dropped: six_read.py still computes it, and a pass it reports on the E
   route is NO-FLIP here. Staleness: flag-off at HEAD must equal the ss=seed null (section 4).
4. Shuffled-reader control on all six seeds, one fixed sha (above): real mean dR minus shuffled mean dR > 5/6 AND
   shuffled mean dR <= 5/6.
5. The gain is reported split into **perspective** items (OFF reply had the told value in the first person, "My ...";
   ON gives it as "Your/You ...") and **content** items (the fact itself newly right), with the items listed. A pass
   carried only by perspective items is reported as "reader2 fixes role swaps on recall", not as better memory.
6. Before any flip, all of: loops 0 (6b), the 6a and 6c guards, the count of lived replies that mention "digital brain"
   unasked, reported for ON and flag-off; open-reply role swaps (the brain claims the user's facts as its own, read by
   hand) ON <= flag-off, pooled over six seeds per split; and the weekly.py re-run with the s42 file (stage 2). The
   12-26 FAIL-WEEKLY is not cleared by the life_weekly runs.
7. A confirm mean dE above 4/3 is a fail, on any confirm set.
Also before any flip: draft section 8 items 3 (ship path) and 4 (default stays off for existing homes, tested).

## D. Order and files
Queued now: stage 1 (10 runs: ON 43/44/100/101, OFF six seeds), stage 2 (12 weekly), stage 4 (6 shuffled), in
`armR_stage124.txt`. Stages 3, 5 and 6 are queued only after stage 1 is read; a failed stage stops the plan.
Results in `_scratch_mw/armR/`, homes `brain_data/_armR_*`; each life_weekly line copies its trunk `meta.json` to
`<result>.meta.json` (later stages reuse the home names, which life_weekly clears). OFF in weekly.py omits the flag.

## E. Text copied unchanged from `FLIP_PREREG_DRAFT.md` (v2, v2.1, v2.2)
Branch MX rows, columns and paragraphs in it do not apply. "DRAFT" in the v2.1 heading is historical.

## 2. The artifact: ship ONE file and test that file on all six life seeds
- `brain_data/_tu_reader2_g1l15_s42/cortex_adapters.pt`, sha256
  `ce68768ed7390dcfe110c0d477b69128fbf22b927c52c4ca5383d0e968171fb0`.
- Why one file: production loads one frozen file. Six life seeds ask whether THAT file holds up across lives. No recipe
  claim.
- Why s42: on `weekly.py` it passed identity/recall/swap rows on seeds 42 and 102; the s102 file failed recall on both
  (`_scratch_tu/V2_RESULTS.md`).
- Caveats: picked after seeing data. It failed one C1 guard (broken +0.028, bar +0.02) and over-inserts identity
  ("You're the one who's the digital brain"). V2 as a whole read FAIL-WEEKLY.

## 3. Arms (same commit, same host, flag explicit both ways; default recall/speech stack stays ON in all)
| arm | `--brain-kw` | in branch |
|---|---|---|
| R ON (= reader-only, RO) | `{"reader_path":"brain_data/_tu_reader2_g1l15_s42","dream_nights":null}` | R: ON; MX: attribution |
| MX ON | `{"reader_path":"brain_data/_tu_reader2_g1l15_s42","dream_nights":"rebuild_mix"}` | MX: ON |
| OFF | `{"reader_path":null,"dream_nights":null}` | both |

- Seeds 42/43/44/100/101/102. `--split dev`, then `--split test2`. 1.5b, fp16, all four lesion arms.
- **Branch MX runs the RO arm on dev, test2 AND long life**, so MX can be told apart from the reader. MX attribution
  (all must hold): dev, on 4/4 of 43/44/100/101, MX R >= RO R + 2 and MX E <= RO E + 1; test2, mean (MX R - RO R)
  >= +1.0 and mean (MX E - RO E) <= +1.0 over six seeds; long life, pooled LL-R MX >= RO.
- **If MX fails (attribution or any rule or guard), MX does not flip and branch R runs its own full plan** (sections 5
  to 7, R bars as written here), only if section 1's artifact check passed. RO runs of identical commit and kwargs are
  R's ON runs (runs are deterministic per seed); disclose that R was chosen after they were seen.
- `weekly.py` has no explicit-off flag. Its OFF runs omit the flags, on a commit where the default is still off.

## 4. Null bands (current default, plain nights, no reader)
All files are committed; **no run is missing**. Dev (18): `brain/eval/transcripts/c6/_lw4_on_ss{seed,1}_s{seed}.json`
(a543b5063) and `brain/eval/transcripts/c8/_lw6_def_ss2_s{seed}.json` (747b4627d for s42, 6ac8281f4 for the rest; both-off
skipped except s42). Test2 (12): `brain/eval/transcripts/c6/_lw4_t2on_ss{seed,1}_s{seed}.json`.

| seed | dev R (seed/1/2) | R band | dev E | E band | strict pass needs (R route / E route) | test2 R (seed/1) | R band | test2 E | E band |
|---|---|---|---|---|---|---|---|---|---|
| 42 (seen) | 11/10/10 | 10..11 | 11/6/9 | 6..11 | R>=12, E 6..11 / E<=5, R 10..11 | 12/10 | 10..12 | 11/11 | 11..11 |
| 43 | 12/12/11 | 11..12 | 9/8/8 | 8..9 | R>=13, E 8..9 / E<=7, R 11..12 | 11/10 | 10..11 | 6/10 | 6..10 |
| 44 | 11/11/12 | 11..12 | 9/11/8 | 8..11 | R>=13, E 8..11 / E<=7, R 11..12 | 10/12 | 10..12 | 7/11 | 7..11 |
| 100 | 11/10/8 | 8..11 | 9/9/11 | 9..11 | R>=12, E 9..11 / E<=8, R 8..11 | 9/9 | 9..9 | 10/13 | 10..13 |
| 101 | 12/14/13 | 12..14 | 7/7/7 | 7..7 | R=15, E 7 / E<=6, R 12..14 | 10/12 | 10..12 | 12/10 | 10..12 |
| 102 (seen) | 11/10/12 | 10..12 | 7/9/8 | 7..9 | R>=13, E 7..9 / E<=6, R 10..12 | 10/9 | 9..10 | 9/8 | 8..9 |

**Null-vs-null noise floor** (dev 18 files; 95th percentile of the mean paired difference over every choice of two
different sleep seeds per life seed): six seeds dR 0.83, dE 1.33; seeds 43/44/100/101 dR 1.25, dE 1.25.

Staleness rule: the OFF runs at HEAD are the ss=seed nulls again (dev and test2). Each must give the table's R and E. If
any dev run differs, re-run the other 12 dev nulls (ss 1, 2); if any test2 run differs, re-run the 6 test2 ss=1 nulls.
Then recompute bands, floor and the section 6 bars by the same formulas before reading ON.

## 5. Headline rules (life_weekly, intact arm; fixed at arming)
dR, dE = ON minus OFF, paired by seed. A PASS needs ALL of:
1. **Dev, scored on 43/44/100/101.** R route: mean dR >= +1.5, dR >= 0 on 4/4, mean dE <= +0.5. Or E route: mean dE
   <= -1.5, dE <= 0 on 4/4, mean dR >= -0.5. **The route** used in rules 3 and 4 is the one met here (R if both).
2. **A2 strict per seed** (section 4; literal rule of Amendment A1) on **4/4** of 43/44/100/101. 4/4 = may flip.
   **3/4 = EXPLORE-KEEP, no flip.** 2/4 or less = fail. Seeds 42 and 102 are run and reported, not counted.
3. **Test2, all six seeds, against the test2 band.** Null totals over six seeds: R 62 and 62, E 55 and 63.
   - R route: total ON R >= 68 (mean +1.0 over null); ON R below its band min on at most 1 seed; other metric: total ON E
     <= 63.
   - E route: total ON E <= 50 (mean -1.5 under null mean 59); ON E above its band max on at most 1 seed; other metric:
     total ON R >= 62.
4. **Content control: shuffled reader**, the only content control (there is no within-home reader lesion: a reader home
   cannot be opened without its reader, and OFF is a separate life, so "the gain is gone on OFF" holds by definition and
   is not a test). The shuffled reader keeps the same A/B pairs, permutes their layers (total norm kept), one fixed
   permutation (numpy seed 0). Dev, all six seeds, same nights as the ON arm (MX: `rebuild_mix`). Against OFF:
   - R route: shuffled mean dR <= +0.83 AND (real mean dR - shuffled mean dR) > 0.83.
   - E route: shuffled mean dE >= -1.33 AND (shuffled mean dE - real mean dE) > 1.33.
5. **Validity** gate A4 (intact vs both-off) on all six ON dev runs.
6. **Engagement.** The reader record is the sha in the run's trunk `meta.json` (`<homes>/trunk/meta.json`,
   `reader.sha256`; no code change). ON must show the section 2 sha, shuffled runs the shuffled file's sha, OFF no `reader`
   key. MX also: `dream_nights.reader` = that sha, both nights `rebuild_mix`, replay steps > 0, awake bank reads 0. Copy
   each `meta.json` beside its result JSON and commit it. `weekly.py` runs record the sha in the transcript header. No
   record = UNDEFINED, not a pass.

## 6. Guards (any failure blocks the flip; all six seeds, including 42 and 102)
### 6a. Broken share (`mw_read.py` `broken` = empty, 1-2 words, or user-voice), as reply counts
Bar: ON count <= the largest null count on that seed. In each row at most 1 seed may exceed it, by at most 2 replies.

| set | s42 | s43 | s44 | s100 | s101 | s102 |
|---|---|---|---|---|---|---|
| dev intact (of 30) | 21 | 17 | 18 | 18 | 18 | 16 |
| dev lived (of 19) | 4 | 12 | 10 | 5 | 10 | 3 |
| test2 intact (of 30) | 13 | 17 | 18 | 19 | 20 | 14 |
| test2 lived (of 19) | 10 | 11 | 4 | 9 | 2 | 11 |

Known risk, accepted now: the count includes correct one-word answers, so a terser ON arm can fail it. The bar is not
changed after reading.

### 6b. Degenerate loop
A looping reply = one token (lowercased `[a-z0-9']+`, punctuation ignored) **4 or more times in a row**. Bar: ON count of
looping replies <= the largest null count on that seed, per arm. **Computed: 0 on every seed, every arm, dev (18 files)
and test2 (12 files)**, so any ON looping reply in life_weekly fails. Weekly, long life and open_conv: ON <= OFF per
seed. (mxr s102, with the s102 file, had loops intact and hippocampus-off.)

### 6c. Other guards
| guard | runs | bar |
|---|---|---|
| Weekly: `brain.eval.weekly --shared-sleep --seed S`, ON adds `--reader-path` (MX: `--dream-nights rebuild_mix`), counted by `_scratch_tu/v2_weekly_check.py` | 6 seeds x ON/OFF | per seed: identity >= OFF, recall >= OFF, first-person claims 0, cross-bindings <= OFF |
| Answer rate: abstain and empty counts, every run of section 7 (`tools/answer_rate.py` reads old-track files, not these). Abstain regex, both arms: `(don't\|do not) (know\|recall\|remember)\|not sure\|(can't\|cannot) (recall\|remember)\|(don't\|do not) have (any )?(information\|a record\|that information)` | none extra | **Any rise, ON over OFF, in abstain or empty on any seed and run type needs a written ruling before the flip lands.** No tolerance |
| Long life: `brain.eval.life_long`, 14 days, one dev life per seed (42,100: L-dev-03; 43,101: 04; 44,102: 05) | 6 x ON/OFF (MX: + RO) | LL-R at cp14: pooled ON >= OFF, no life below OFF by more than 1; LL-E pooled ON <= OFF + 2 |
| Owner-chat style generic: `brain.eval.open_conv --seed S` (held-out bank) | 6 x ON/OFF | never-told FALSE and intrusions ON <= OFF pooled; recall ON >= OFF - 1 pooled |
| Blind read of 2 dev + 2 test2 transcript pairs, and a fresh-context skeptic with the lens block | no GPU | no new defect class |

Reported only: identical-reply share; told names given to untold look-alikes (by hand). The pooled E_never guard of v1 is
dropped (3 of 3 in every null run, so it could not fail). Owner conversations are not used.

**Branch MX warning.** The record predicts a long-life failure: MX gave LL-R 7 vs 11 on three dev lives, seed 42, no
reader (`_scratch_dn/RESULTS.md`), and the dream-nights line is marked KILLED for recall recovery
(`_scratch_st/RESULTS.md`). So run the MX long-life pair for s42 first (about 1.8 GPU-h) and stop if it fails.

## 7. Order and GPU time (3090; stop at the first failed stage)
Per run: life_weekly 15 min (measured 12-31: mxr 15 min with 2 nights of about 6 min; plain nights 13-15 min). Long life
14 days: 29 min plain, scaled from 83 min for 40 days (d1s L-dev-04 s102, 4962 s; linear scaling is an approximation);
MX 77 min (`_scratch_dn/res_arm_mx`). Weekly 2.4 min, MX 8.5. open_conv NOT measured (assumed 3 min, MX 9).

| stage | branch R runs | h | branch MX runs | h |
|---|---|---|---|---|
| 1 life_weekly dev | 6 ON + 6 OFF | 3.0 | 6 MX + 6 OFF + 6 RO | 4.5 |
| 2 weekly | 12 | 0.5 | 12 | 1.1 |
| 3 life_weekly test2 | 6 ON + 6 OFF | 3.0 | 6 MX + 6 OFF + 6 RO | 4.5 |
| 4 shuffled reader (dev) | 6 | 1.5 | 6 (MX nights) | 1.5 |
| 5 long life | 12 | 5.8 | 18 | 13.5 |
| 6 open_conv | 12 | 0.6 | 12 | 1.2 |
| **total** | | **14.4** | | **26.3** |

- MX fails and R then runs its plan: dev, test2, long life are already done as RO and OFF; left are weekly ON, shuffled
  (plain nights) and open_conv ON, +2.0 h.
- Stale nulls only: +3.0 h dev (12 runs), +1.5 h test2 (6 runs). The OFF runs are not counted twice.

### Optional AWS split (g5.xlarge, about $1/h; cap $50/day)
- Move long life only (all its arms on one host). life_weekly stays on the 3090 (dev and test2 bands are 3090; A10G runs
  are never compared with them), as do weekly and open_conv.
- A10G about 2.7x the 3090 per life_weekly (`_scratch_ll/aws*`); assumed the same for life_long, check on the first job.
  Branch R: about 16 A10G-h (3090 keeps 8.6 h). Branch MX: about 37 A10G-h (3090 keeps 12.8 h).
- Upload the reader (`AWS_BRAIN_UPLOAD`, same relative path under `code/`) and the dev lives; `git archive` ships only
  `brain/`. Raise `AWS_BRAIN_MAX_MIN` above the default 240.

## 8. Open before arming
1. A2 label, rdrx_s102 and plain controls read; section 1 filled in.
2. To build: `open_conv` `--brain-kw`/reader pass-through with an off test; the shuffled-reader script (output must pass
   `reader_merge.load_blob`); one counting script for sections 5 and 6 (`mw_read.py` covers seeds 42/102 only, and has the
   narrow abstain regex and no loop count). Check each on the null files: it must reproduce sections 4 and 6.
3. Ship path: `brain_data/` is gitignored. Put the file at a stable path, pin the sha in code, 1.5B only.
4. The default must stay OFF for existing homes (the code refuses a reader on a home made without one). Test this and
   off-identity on a stub before any flip. The owner's home is one such home.

## 9. Verdicts
- **PASS** = sections 5 and 6 all hold: flip, naming the artifact sha and caveats (one artifact, one model size,
  workstation and any AWS hosts, dev count on four unseen seeds, no recipe claim, no uncued-knowledge-use claim).
- **EXPLORE-KEEP** = rule 2 at 3/4, or 4/4 with rule 1 not met: no flip, the switch stays available, default OFF.
- Anything else: no flip; report which rule failed.

## v2.1 (2027-01-01, Claude, fixes recheck N1-N6; written while res/ holds no rdr/rdrx file; still DRAFT)
- N1: the shuffled-reader arm must itself meet 6a (broken) and 6b (loop) on every seed it runs; otherwise the content
  control is UNDEFINED and no flip lands.
- N2 (decided now, before any rdr data): the FLIP rule uses the no-harm reading: a seed passes if (R > R-max and E <= E-max)
  or (E < E-min and R >= R-min). Beating the band on both metrics passes. The MW EXPLORE label keeps the literal A1 rule and
  both readings are reported side by side, as A1 already requires.
- N3: section 6c text corrected: E_never is 2 of 3 in both test2 seed-101 nulls (3 of 3 elsewhere); the guard stays dropped.
- N4: every weekly, long-life and open_conv command carries `--model 1.5b --device cuda` (weekly defaults to 0.1B on CPU).
- N5: MX long-life stop: stop the MX long-life block if the s42 pair gives ON intact LL-R < OFF intact LL-R - 2.
- N6: abstain regex also matches `(don't|do not) have (access|your|any record|a record)`; the answer-rate rule compares ON
  vs OFF intact rows per seed per run type; a loop is also a two-word pair repeated 3 times in a row. Bar from 20 null
  files (c8 dev six seeds + c6 test2 twelve + 2 MW nulls): 0 one-word and 0 two-word loops in every arm.

## v2.2 (2027-01-01, SKEPTIC_PREARM fixes, before any rdr data)
- F3: noise floors are the exact fractions dR 5/6, dE 4/3 (0.83/1.33 were roundings); six_read.py uses the fractions.
- F1: the shuffled control must carry the shuffled reader sha f73809c6... (six_read.py default); any other sha is UNDEFINED.
- F2 (stale-null path hard-coded) and F4 (same commit/host not checked by the script): checked by hand at arming, with
  `tools/where_ran.py` and the provenance commit of each file, and stated in the landing.
- open_conv runs use `python -m brain.eval.open_conv_kw --brain-kw ...` with one GPU smoke first (four Brains, no gc step).

## Stage 3/5/6 lines (prepared 2027-01-01 06:40, NOT queued until stage 1 is read)
`armR_stage356.txt` (38): GPU smokes first (open_conv_kw ON s42; life_long ON s42 3 days), then stage 3 test2 ON/OFF x6,
stage 5 long life 14 days ON/OFF x6 (lives per section 6c), stage 6 open_conv ON (open_conv_kw) / OFF (plain) x6.
A failed smoke stops its stage; no bar changes.
