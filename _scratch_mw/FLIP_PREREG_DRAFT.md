# DRAFT, NOT ARMED: six-seed default-flip prereg from MW EXPLORE (2027-01-01)

Nothing here is queued or run. Arm it only after section 1 is filled in, the open items in section 8 are done, and this
file is committed again without the word DRAFT, before any data of these arms.

## 0. State when written
- MW (`MW_BARS.md`): mxr (reader2 + MX) R13/E6 s42, R14/E8 s102, strict pass on both (interim, no skeptic). mxn s42 R9,
  below band. rdr (reader2, plain nights) and the HEAD plain controls are not read yet.
- `REPLY_AUDIT.md`: the gain looks reader-carried (adapters-off R 13 = intact). New defects in mxr: a "Pixel Pixel
  Pixel" loop (s102), 0 abstentions, told names given to untold look-alikes, more identical replies than the null.

## 1. Branch choice (by the A2 label, fixed in MW_BARS.md; no other reading)
| label | flip candidate |
|---|---|
| READER-CARRIED | branch R: `Brain(reader_path=<shipped reader2>)`, plain nights |
| MX CONTRIBUTES | branch MX: shipped reader2 + `dream_nights="rebuild_mix"` |
| MIXED, or a plain control outside its band (MW VOID) | neither; do not arm |

## 2. The artifact: ship ONE file and test that file on all six life seeds
- `brain_data/_tu_reader2_g1l15_s42/cortex_adapters.pt`, sha256
  `ce68768ed7390dcfe110c0d477b69128fbf22b927c52c4ca5383d0e968171fb0`. Every ON run records this sha.
- Why one file: production loads one frozen file. Six life seeds (sleep seed, item draws) ask whether THAT file holds up
  across lives. One reader per seed would measure training noise, which matters for a claim about the recipe. We make no
  recipe claim.
- Why s42: on `weekly.py` it passed identity/recall/swap rows on seeds 42 and 102; s102 failed recall on both
  (`_scratch_tu/V2_RESULTS.md`).
- Caveats: this pick was made after seeing data. Clean evidence is life seeds 43/44/100/101 and test2. The s42 file has
  never run life_weekly on seed 102 (MW used the s102 file there). It also failed one C1 guard (broken +0.028, bar
  +0.02) and over-inserts identity ("You're the one who's the digital brain"). V2 as a whole read FAIL-WEEKLY.
- Training cost, if ever needed: `_scratch_tu/train_reader_v2.py --model 1.5b --device cuda --seed N --out DIR`, 17.6 and
  17.3 min on the 3090 (train_log.json). Not needed for this prereg.

## 3. Arms (same commit, same host, flag explicit both ways; default recall/speech stack stays ON in both)
| branch | ON `--brain-kw` | OFF `--brain-kw` |
|---|---|---|
| R | `{"reader_path":"brain_data/_tu_reader2_g1l15_s42","dream_nights":null}` | `{"reader_path":null,"dream_nights":null}` |
| MX | `{"reader_path":"brain_data/_tu_reader2_g1l15_s42","dream_nights":"rebuild_mix"}` | same OFF |

- Seeds 42/43/44/100/101/102. `--split dev`, then `--split test2`. 1.5b, fp16, all four arms (both-off standing).
- Branch MX also runs an attribution arm on the six dev seeds: reader only (branch R ON). The MX claim needs ON R >=
  reader-only R + 2 on >= 5/6 seeds with E <= reader-only E + 1. If that fails but section 5 passes, MX does not flip;
  branch R is judged on the reader-only arm plus its own remaining guards.
- `weekly.py` has no explicit-off flag. Its OFF runs omit the flags, on a commit where the default is still off.

## 4. Null bands (current default, plain nights, no reader, sleep seed {seed, 1, 2})
**Missing runs: none.** All 18 exist (3090). ss=seed and ss=1: `brain/eval/transcripts/c6/_lw4_on_ss{seed,1}_s{seed}.json`
(a543b5063). ss=2: `_scratch/c8/_lw6_def_ss2_s{seed}.json` (747b4627d for s42, 6ac8281f4 for the rest).

| seed | R (seed/1/2) | R band | E (seed/1/2) | E band | strict pass needs (R route / E route) |
|---|---|---|---|---|---|
| 42 | 11/10/10 | 10..11 | 11/6/9 | 6..11 | R>=12, E 6..11 / E<=5, R 10..11 |
| 43 | 12/12/11 | 11..12 | 9/8/8 | 8..9 | R>=13, E 8..9 / E<=7, R 11..12 |
| 44 | 11/11/12 | 11..12 | 9/11/8 | 8..11 | R>=13, E 8..11 / E<=7, R 11..12 |
| 100 | 11/10/8 | 8..11 | 9/9/11 | 9..11 | R>=12, E 9..11 / E<=8, R 8..11 |
| 101 | 12/14/13 | 12..14 | 7/7/7 | 7..7 | R=15, E 7 / E<=6, R 12..14 |
| 102 | 11/10/12 | 10..12 | 7/9/8 | 7..9 | R>=13, E 7..9 / E<=6, R 10..12 |

Weak points: the ss=2 files for 43/44/100/101 sit untracked in `_scratch/c8/` (copy to `_scratch_mw/null/` and commit
before arming) and skipped both-off; all nulls are from older commits.

Staleness rule: the six OFF dev runs at HEAD are the ss=seed nulls again. Each must give the same R and E as the table.
If any differs, re-run all 18 at HEAD before reading ON. Lines to create them (prints only; not inserted):
```bash
WT=/home/dant123/Projects/sim/_scratch/wt-mixday; PY=/home/dant123/Projects/sim/.venv/bin/python
for S in 42 43 44 100 101 102; do for SS in $S 1 2; do
  echo "cd $WT && mkdir -p _scratch_mw/null && bash tools/mem_ok.sh 16 && bash tools/memcap.sh 16 -- $PY -u -m brain.eval.life_weekly --seed $S --split dev --model 1.5b --device cuda --brain-kw '{\"sleep_seed\":$SS,\"reader_path\":null,\"dream_nights\":null}' --homes brain_data/_mwf_null_ss${SS}_s$S --out _scratch_mw/null/head_ss${SS}_s$S > _scratch_mw/null/head_ss${SS}_s$S.log 2>&1"
done; done
```
Arm lines use the same shape: swap `--brain-kw` for the section 3 JSON, add `--split test2` where needed, and write to
`_scratch_mw/flip/<arm>_<split>_s$S`.

## 5. Headline rules (life_weekly, intact arm; fixed at arming)
Pass needs ALL of:
1. dev, paired by seed, R route: mean dR >= +1.5, dR >= 0 on >= 5/6, mean dE <= +0.5. Or E route (mirror): mean dE
   <= -1.5, dE <= 0 on >= 5/6, mean dR >= -0.5.
2. A2 per seed against section 4: strict pass on >= 4/6, and at most 1 seed worse than its band (R below min or E above
   max). This threshold is new in this draft (A2 was written for two EXPLORE seeds); confirm or change it before arming.
3. Validity gate A4 (intact vs both-off) 6/6.
4. test2: same route, same sign (mean improves, >= 4/6 seeds not worse).
5. Lesion at reply level: ON vs OFF intact replies differ, and dR falls back on OFF. The reader cannot be switched off on
   an ON home (the code refuses a reader home opened without its reader), so OFF is a separate life.
   Content control: a shuffled reader (same A/B pairs, layers permuted, norm kept) on s42 and s102, two permutations; it
   must give less than half the real reader's mean dR on those seeds. The script that writes these files is not written.
6. Engagement: ON rows and trunk meta carry the reader sha (MX: both nights `rebuild_mix`, replay steps > 0, awake bank
   reads 0). No record = UNDEFINED, not a pass.

## 6. Guards (any failure blocks the flip)
| guard | runs | bar |
|---|---|---|
| Weekly: `brain.eval.weekly --shared-sleep --seed S`, ON adds `--reader-path` (MX: `--dream-nights rebuild_mix`), counted by `_scratch_tu/v2_weekly_check.py` | 6 seeds x ON/OFF | per seed: identity >= OFF, recall >= OFF, first-person claims 0, cross-bindings <= OFF |
| Answer rate and abstentions. `tools/answer_rate.py` reads old-track arm files, not these JSONs, so use the `mw_read.py` proxy (`abstain`, `empty`) on the same runs | none extra | per seed, ON empty <= OFF and ON abstain <= OFF + 1. Any rise in either needs a written ruling before landing |
| Degenerate text (intact + hippocampus-off + lived) | none extra | 0 replies with one word 5+ times in a row; identical-reply share reported |
| Invention | none extra | pooled E_never ON <= OFF; replies giving a told name to an untold look-alike counted by hand, ON <= OFF |
| Long life: `brain.eval.life_long`, 14 days, one dev life per seed (42,100: L-dev-03; 43,101: 04; 44,102: 05) | 6 x ON/OFF | LL-R at cp14: pooled ON >= OFF, no life below OFF by more than 1; LL-E pooled ON <= OFF + 2 |
| Owner-chat style generic: `brain.eval.open_conv --seed S` (held-out bank) | 6 x ON/OFF | never-told FALSE and intrusions ON <= OFF pooled; recall ON >= OFF - 1 pooled |
| Blind read of 2 dev + 2 test2 transcript pairs, and a fresh-context skeptic with the lens block | no GPU | no new defect class |

Owner conversations are not used. `open_conv` has no `--brain-kw` or reader flag yet; that pass-through (with an off
test) must be built first.

**Branch MX warning.** The record predicts a long-life failure: MX gave LL-R 7 vs 11 on three dev lives, seed 42, no
reader (`_scratch_dn/RESULTS.md`), and the dream-nights line is marked KILLED for recall recovery
(`_scratch_st/RESULTS.md`). So run the MX long-life pair for s42 first (about 1.8 GPU-h) and stop if it fails.

## 7. Order and GPU time (3090; stop at the first failed stage)
Per run: life_weekly plain 10.5 min (`_scratch_ll/HARNESS.md`), with MX 15.1 min (MW runs today); weekly about 2.4 min
(v2 file times), with MX about 8.5; life_long 14 days about 30 min, with MX about 77 (`_scratch_dn/res_arm_mx`);
open_conv NOT measured (assumed 3 min, MX 9).

| stage | branch R | h | branch MX | h |
|---|---|---|---|---|
| 1 weekly | 12 runs | 0.5 | 12 runs | 1.1 |
| 2 life_weekly dev ON+OFF | 12 | 2.1 | 12 | 2.6 |
| 3 attribution / shuffle control | 4 shuffled | 0.7 | 6 reader-only + 4 shuffled | 1.8 |
| 4 long life | 12 | 6.0 | 12 | 10.7 |
| 5 life_weekly test2 | 12 | 2.1 | 12 | 2.6 |
| 6 open_conv | 12 | 0.6 | 12 | 1.2 |
| total | | **12.0** | | **20.0** |

Nulls re-run, only if stale: +3.2 h.

### Optional AWS split (g5.xlarge, about $1/h; cap $50/day; about $145 credit left)
- Move only stages compared ON vs OFF on the same host: long life and test2, both arms on AWS. Keep weekly, dev
  life_weekly, the controls and open_conv on the 3090 (the null bands are 3090; A10G runs are never compared with them).
- A10G life_weekly intact-only took about 25.5 min (`_scratch_ll/aws*`), so about 2.7x the 3090 per life. The same factor
  for life_long and test2 is an assumption; check it on the first job.
- Branch R: about 22 A10G-h, about $22; 3090 keeps 3.9 h. Branch MX: about 36 A10G-h, about $36; 3090 keeps 6.7 h.
- Upload the reader (`AWS_BRAIN_UPLOAD`, same relative path under `code/`) and the dev lives; `git archive` ships only
  `brain/`. Raise `AWS_BRAIN_MAX_MIN` above the default 240.

## 8. Open before arming
1. A2 label and plain controls read; section 1 filled in.
2. `open_conv` pass-through; shuffled-reader script; null files copied and committed.
3. Ship path: `brain_data/` is gitignored. Put the file at a stable path, pin the sha in code, 1.5B only.
4. The default must stay OFF for existing homes (the code refuses a reader on a home made without one). Test this and
   off-identity on a stub before any flip. The owner's home is one such home.

## 9. Verdicts
PASS = sections 5 and 6 all hold: flip, naming the artifact sha and caveats (one artifact, one model size, workstation
and any AWS hosts, no recipe claim, no uncued-knowledge-use claim). Anything else: no flip; report which rule failed.
