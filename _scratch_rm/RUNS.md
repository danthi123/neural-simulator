# RM runs (every-turn reminding; bars `_scratch_rm/BARS.md`, committed 63653088e before the build)

Switch: `Brain(remind_every_turn=None | "natural" | "oracle" | {"mode": "natural", "z": float})`, built in 4121b6956, default OFF.
Tests `brain/tests/test_remind_every_turn.py` (9 pass, also `BRAIN_HOIST_TMIX=0`; neighbours test_morning_gist, test_carry_state,
test_default_stack, test_life_long 36 pass): OFF byte-identical to f44891859 on the 0.1B cortex and on the 1.5B-named stub with the
default stack ON and the birth inquiry lesson heard in `__init__` (the path that crashed the MG switch).

## Where the runs are
- Workstation 3090 (`research/queue/gpu.queue`, inserted after the 5 MG lines, backup `gpu.queue.before-rm-1226`; lines in
  `queue_inserted.txt`): 1.5B GPU smokes RN and RO (day 2, set `res/SMOKE_RN_OK` / `res/SMOKE_RO_OK`; every real line needs its flag),
  then RN-03, RO-03, RN-04, RO-04, RN-05, RO-05 (14 days, about 31 min each), weekly RN-W and DN-W (about 3 min each).
- AWS (3 x g5.xlarge, one per life, AMI ami-012ba162b9cd2729c pinned, state files `research/queue/.aws_brain_rm_L0{3,4,5}`,
  dead-man 200 min, grace 45 min): DN_L-dev-0X_s42 then D_L-dev-0X_s42 (both arms of DN vs D on the same instance type). Results are
  pulled to `_scratch/brainv2/aws/<batch>/`, copied to `_scratch_rm/res_aws/`, then the instance is terminated.
- MG lines that start after 4121b6956 run with this switch present and OFF (byte-identical by the test above).

## Smoke evidence (CPU 0.1B, L-dev-03 to day 7, recall_choice hwq_led explicit, sleep_steps 6; mechanics only, replies not read)
`smoke/Rn0_L-dev-03_s42_d7.json`, `smoke/Ro0_L-dev-03_s42_d7.json`, read by `engagement.py`:
- natural: lived turns 21 of 47 fired a reminder (3 recall-sourced); LL-pass intact all recall-sourced (questions); UU pass 5 of 8 uu
  and 2 of 4 control turns fired; intact-noremind rows carry no key. Hub check at 0.1B: one episode took 4 of 6 UU reminders.
- oracle: 0 reminders on lived turns and on the LL pass (LL-pass replies identical to intact-noremind); UU pass 8/8 uu, 3/3 cued and
  the 2 lure controls forced with every gold telling found (0 missing); plain controls identical to intact-noremind.

## AWS DN + D (done 12-26 09:20-09:45; pulled, all three instances terminated, about $9.05 of the $10 cap)
`res_aws/{DN,D}_L-dev-0{3,4,5}_s42.{json,md,log}` (+ `run_<batch>.log`), host ip-172-31-*, NVIDIA A10G, torch 2.7.0, AMI ami-012ba162b9cd2729c,
code 70bd636c6 (BRAIN_CODE_COMMIT). A 14-day life takes about 78 min on the A10G (nights about 5.8 min vs 2 min on the 3090).
Engagement (`res_aws/engagement_DN.txt`, mechanical, no reply read): E1 holds for DN (every intact LL/UU/lived row carries remind, every
intact-noremind row none); E4 holds for the D rerun (no remind key). Observation fixed by the bars' rule: at 1.5B the inquiry (novelty)
gate reinstates its lesson episode on about 45% of lived turns, and on those turns no reminder runs. UU-pass gold addressing at cp 14
(DN, recall + reminder): 0/8, 2/8, 3/8 by life.

## 3090 queue
GPU_PAUSE 07:52-09:10 (the owner's game held the card); nothing was killed or reordered. MG resumed at 09:10; the RM lines follow.
RM 1.5B GPU smokes passed 09:54 / 09:58 (`res/smoke_R{N,O}_L-dev-03_s42.*`, reader merge line "[reader] merged ce68768ed739 rank 8" in both;
day 2 has no probes, so they exercise birth + lived days only). RN-03 done 10:30 (`res/RN_L-dev-03_s42.*`, 3090, 30.5 min); RO-03 running.
Engagement on the 3090 (mechanical): RN-03 cp 7 E1 holds (intact rows all carry remind, intact-noremind none, hippocampus-off fires
nothing); RO-03 cp 7 E2 holds (8/8 uu, 3/3 cued, 2 lure controls forced, 0 gold missing; 0 reminders on lived turns and the LL pass).
Determinism check (pre-registered, reported): RO-03 vs R2-03 (both 3090) lived replies identical 55/55 through day 7, RO intact-noremind vs
R2 intact identical 6/6 (LL pass) and 15/15 (UU pass) at cp 7: the R2 reference is reproduced exactly under the RM code.
Queue ETA (3090, serial ~31 min/life): RO-03 ~11:02, RN-04 ~11:33, RO-04 ~12:04, RN-05 ~12:35, RO-05 ~13:06, weekly RN-W + DN-W ~13:12.
Then: `bash _scratch_rm/rm_bundle.sh`, 3 blind judges (A2), `uu_score --v2`, read M1-M6 per BARS.md.

## All runs done; blind bundle built (2026-12-29)
RN/RO L-dev-03/04/05 and weekly RN-W/DN-W finished on the 3090; no traceback in any run log, nothing requeued. AWS DN/D pulled earlier; the three
RM instances are terminated (state files `.done-*`; no running/stopped instance in us-east-1).
- Bundle: `_scratch_rm/judge/` (`bash _scratch_rm/rm_bundle.sh`; 90 brain + 75 calibration items; arms RN, RO, R2, D, DN, Daws). Key
  (git-ignored): `_scratch_data/lives/uu/keys/rm.key.json`. Not yet judged; no UU / M1-M3 / M6 read.
- Mechanical tables (no judge): `_scratch_rm/TABLES.md` (`python3 _scratch_rm/tabulate.py`); weekly counts `_scratch_rm/weekly_counts.json`.
