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
