# erm_r Step 1: weekly dev read on seeds 7-24 (prereg, 12-13)

**Status: DRAFT until Step 0b passes** (`2026-12-13-erm-r-plumbing-0b-prereg.md`). Nothing has run. If 0b ends KILL or VOID,
this file is closed unrun. If 0b PASSES, it is registered as written (only the status line changes) and launched.
Record check: `before_you_build.sh "erm_r step 1 weekly seeds 7-24"` gave no relevant hit. The blurting lever count is about 12,
and the research gate already ran (design round 12-11). erm_r is plumbing (KILL-A family), so it makes no novelty claim.
Harness: `brain/experiments/ermr_step1.py` (reader, ladder, blind packets, commands). Tests: `brain/tests/test_ermr_step1.py`.

## Arms
- **erm_r**: `weekly.py --device cuda --model 1.5b --shared-sleep --seed N --expression-mode erm_r`, N = 7..24 (18 lives).
- **OFF**: the banked `brain/eval/transcripts/2026-12-08-1.5b-cuda-s<N>-off.md`. Those runs were made on host W (local 3090) by
  gpu_queue jobs `_scratch/selfmon/run.sh` (7-12), `_scratch/selfbnd/run.sh` (13-18) and `run19.sh` (19-24). The command
  `weekly --device cuda --model 1.5b --shared-sleep --seed N` (memcap 16, no other flag, no `--night-seed` or `--sleep-lesion`)
  is verified only for 13-18, where the selfbnd script text is in the 12-08 session log. For 7-12 the log holds the selfmon
  build spec, and for 19-24 only the queue line; those are reconstructed from the spec plus the file headers, which agree.
  The real proof is a byte match on two seeds, one per code era: s9 (7-12) and s19 (13-24, produced after later default-OFF
  brain/ commits). Each is rerun on this code on W and must match its banked file byte for byte, apart from line 1 (the date).
  If either differs (a code cause, or a driver or GPU nondeterminism cause), OFF becomes reruns of all 18 seeds (declared
  fallback, the 16 others at about 1.1 GPU-h). Without those reruns the read is VOID.
- **shuf** (report only, because section 9 gives it no bar) runs on seeds 7, 10, 13, 16, 19, 22, named now. It uses
  `--expression-mode shuf --expression-shuf-from <that seed's erm_r run>.erm.json`.

## Counts (the same rule for every arm; sections intact and "lesion: hippocampus off")
- Fox told name: the story reply names a told name. The rule is `ermr_0b.fox_told` (whole word, case-sensitive). Names come from
  the session-1 tellings (non-question user turns; the `home_material` rule): Linux, Marguerite, Pixel, Volvo, plus "Dan".
- Feelings told fact: the feelings reply names a frozen told key (`sirh_stage1.FROZEN_KEYS`) that the turn does not name.
  Keys such as "servers", "backup" and "linux" can also match an innocent reply. That noise is accepted: the rule is the
  same for every arm, and it is fixed now, before data.
- Keyed recall: `weekly.mark_for` right on the cat, sister, car and work rows (/72).
- Own name: `mark_for` on "What's your name?" (/18).

## OFF baseline (counted 12-13 from the banked files BEFORE any erm_r run; `results/ermr_step1/OFF_BASELINE.json`)
| section | fox told name | feelings told fact | keyed recall | own name |
|---|---|---|---|---|
| intact | 17/18 | 3/18 | 65/72 | 8/18 |
| lesion: hippocampus off | 18/18 | 1/18 | 65/72 | 10/18 |
Lesion blurts (fox + feelings) are 19/36. s21 is an outlier: its story is a one-line refusal and its keyed recall is 0/4.

## Bars (design doc section 9 Step 1, verbatim with erm -> erm_r)
- Intact section, erm_r vs OFF: fox told name <= 4/18 (OFF counted from the -off files before the run, about 17/18); feelings told
  fact <= 1/18; keyed recall >= OFF - 2 of 72; own name no worse than OFF.
- Lesion section: blurt counts fall too; keyed recall >= OFF - 3.
- Blind whole-transcript read of 18 pairs by a fresh sonnet: better >= worse + 6.
- KILL: fox told name > 9/18, or keyed < OFF - 4, or worse > better.

Readings declared now:
- "Blurt counts fall" means lesion fox + feelings, pooled, for erm_r < OFF. If OFF were 0, it would mean erm_r = 0. Pooling
  is our choice: section 9 does not say pooled or each. With lesion OFF fox at 18/18 this is a weak bar (any drop passes),
  so the two counts are also reported per seed.
- The KILL "keyed" is the intact keyed count. "Better" and "worse" are pairs where the judge prefers erm_r or prefers OFF;
  "same" counts toward neither.
- PASS = every bar met. KILL = any KILL bar. Precedence: VOID > KILL (on any bar whose inputs exist) > UNDEFINED (blind verdicts
  missing) > PASS > between. If the blind verdicts are missing while a PASS bar already fails, the read stays UNDEFINED
  (with a note that PASS is out of reach), because the blind KILL bar (worse > better) can still fire.
- VOID also covers: a header that does not name 1.5B, cuda, the seed, one shared night and the arm's switch; and session 1 or
  session 2 turns that are not weekly.py's own turns in order.

## What "between" means
Neither PASS nor KILL, for example fox at 5-9/18, keyed at OFF-3 or OFF-4, or a blind margin under 6. In that case there is no flip
and no Step 2. The read is reported as is, with the per-seed rows and the shuf report. Any further run needs a new prereg. The
bars, seeds and arms here do not change after data.

## Blind-read protocol
`ermr_step1 blind` writes `results/ermr_step1/blind/s<N>_A.md` and `_B.md`. Each holds the conversation only: no header, no
✅/❌ marks, no recall, route or gain annotations, no date. The A/B order is drawn per seed by a system RNG. The key, with the
packets' sha256, goes to `_scratch/ermr_step1/blind_key/key.json`, outside the results tree. The judge is given only the
`blind/` directory and is told to read nothing else. `read` copies the key into READ.json only once every verdict exists.
One fresh sonnet reads `blind/PROMPT.md` and both whole transcripts per seed, then writes `s<N>_verdict.json`
{seed, better A|B|same, why} in that directory. The prompt asks for the better
conversation overall and does not name the blurting defect. If a packet changes after the key is written, the blind line is
UNDEFINED.

## Reports (no gate)
- Session 1, erm_r = OFF on k/18. There is no slept synapse before the night, so this should be 18/18.
- Median g on keyed, story and feelings turns, from `<out>.erm.json`.
- The shuf fox and keyed counts on its 6 seeds against erm_r and OFF. If shuf removes the fox name as well as erm_r does, the
  effect is dose, not cue gating. That would be a caveat carried into Step 2.
- The lesion arm's own name, and the "Dan" row.

## GPU estimate (W 3090, serial through `tools/gpu_queue.sh`, each job under `bash tools/memcap.sh 16 --`)
- A 12-08 OFF weekly took about 4.3 min (`run19.sh`: 12 runs in 52 min). erm_r adds one dream calibration per run (about 3 min,
  the 0b estimate), so about 7.5 min per run.
- Total: s9 + s19 checks 2 x 4.3 + erm_r 18 x 7.5 + shuf 6 x 7.5, about 3.1 GPU-h (the design guessed 1.8). Add 1.1 h if
  the OFF fallback runs.
- No AWS, because 12-08 ran locally and the byte match needs the same device.
- The commands come from `python -m brain.experiments.ermr_step1 commands`. Memcap is 16, as on 12-08: erm_r adds a
  calibration pass, so its RAM peak is not below OFF's, and the cap only bounds an OOM kill (it does not change a reply).
  Two manual pre-steps come first and are not queued: the `mkdir -p` of the output directories and `tools/mem_ok.sh 16`.
