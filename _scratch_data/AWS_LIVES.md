# AWS lane for life_long (written 2026-12-23; smoke measured on g5.xlarge, A10G, 1.5B fp16)

No edit to `tools/aws_brain_batch.sh` was needed: `AWS_BRAIN_UPLOAD="local/=>lives/"` already ships extra files (rsync, before any job).
Lives stay git-ignored (`_scratch_data/.gitignore: lives/`); the generator stages copies in `_scratch_data/lives/_aws_stage/` (also ignored).
Code ships as `git archive HEAD brain`, so brain/ must be COMMITTED (life_long.py is, 69eb1f126). The tool ships committed brain/ only.

## Recipe
```
# 1. jobs (CPU only). One job per (life, seed, flag); all arms of that life are probe-time lesions of ONE lived trunk.
python3 _scratch_data/mk_life_jobs.py --lives L-dev-03,L-dev-04 --seeds 42 --kw '{"<switch>":true}' --tag <TAG>   # ON lines + matching OFF (base) lines
python3 _scratch_data/mk_life_jobs.py --lives L-dev-03 --seeds 42 --kw '{}' --tag base                           # baseline only (OFF, AWS-recomputed; REQUIRED on AWS)
#    options: --arms intact,hippocampus-off,consolidated-off,both-off (default all four)  --max-days N (prefix)  --no-off  --out FILE
#    job name: _lf_<life>_s<seed>_<tag|base>[_d<N>]; result: _scratch/brainv2/aws/<batch>/<name>.json.json (+ .json.md)
# 2. budget + instance count (<= 4 project instances across all lanes)
bash tools/aws_budget.sh check g5.xlarge
aws ec2 describe-instances --region us-east-1 --filters Name=instance-state-name,Values=pending,running,stopping,stopped \
   --query 'Reservations[].Instances[].[InstanceId,InstanceType,State.Name]' --output text
# 3. launch (own state file per instance; never research/queue/.aws_brain_ll)
AWS_BRAIN_SUBNET=subnet-010008ef274fac445 \                         # us-east-1a: the default us-east-1d gave InsufficientInstanceCapacity 12-23
AWS_BRAIN_UPLOAD="$PWD/_scratch_data/lives/_aws_stage/=>lives/" \
AWS_BRAIN_STATE=research/queue/.aws_brain_lives_<K> \               # one per instance: _A _B _C ...
AWS_BRAIN_MAX_MIN=<ceil(1.35 x est minutes)> \                      # default 240 is TOO SHORT for any full life (see below)
AWS_BRAIN_ENV="BRAIN_CODE_COMMIT=$(git rev-parse HEAD) BRAIN_CODE_CLEAN=1" AWS_BRAIN_AMI_RECORD=1 \
  nohup bash tools/aws_brain_batch.sh launch <jobs_K.txt> > launch_K.log 2>&1 &        # launch itself blocks ~4 min (boot, pip, 3 GB model)
# 4. poll (sleep <= 595 s per call): AWS_BRAIN_STATE=... bash tools/aws_brain_batch.sh sync     (not status)
# 5. pull (terminates when "all done" or stopped): AWS_BRAIN_STATE=... bash tools/aws_brain_batch.sh pull
```
Paths in job lines are relative to ~/brainv2/code (`../lives/<life>.json`, `../models/<pth>`, `--homes ../work/<name>`). life_long has no `--resume`:
a dead-man stop mid-life loses the life (the json is refreshed per day but cannot be resumed), so size MAX_MIN generously.
Blockers to know: (a) TEST lives are refused unless their sha256 is in `brain/eval/life_written.sha256`, which is NOT in HEAD yet; it must be
committed before any L-test-* AWS job (it ships with brain/). Dev lives (pilot1/2, L-dev-03..05) run now. (b) Nothing else uncommitted in brain/.
Stubbed test of the generator: `python3 _scratch_data/mk_life_jobs.py --lives pilot1 --seeds 42 --arms intact --max-days 3 --kw '{}' --tag smoke --out FILE`
produced exactly the line the smoke ran.

## Smoke (pilot1, --max-days 3, seed 42, intact, A10G, batch 20261223-1911-2680745, rc 0)
| item | measured |
|---|---|
| model load | 7 s |
| session day, live (8/13/5 turns) | 30.6 / 27.5 / 8.8 s (about 2.6 s per turn) |
| night after each day | 740.4 / 760.8 / 744.8 s = **12.4 min, flat** (pending 8/13/5 episodes; sleep steps fixed) |
| minutes per day lived | **12.85** (live 22 s + night 749 s); NIGHT_WARN (>8 min) fires every night |
| job total | 2323 s = 38.7 min; checkpoint 3 had 0 questions (probes not measured here) |
| instance cost | **about $0.83 ledger** (launch 19:11 to stop 19:55 + pull restart; g5.xlarge $1.006/h) |
Nights are 97% of a life. The A10G is about 2.7x slower than the 3090 (LL estimate 4.4-6 min/night; life_weekly intact arm 153.5 s on AWS vs 55.6 s on 3090).
Probe rate (not measured by this smoke; from life_weekly on the same A10G): about 5.1 s per checkpoint question; about 40-56 questions per checkpoint per arm.

## Cost model (estimates; trunk = sessions x 12.85 min, measured; probes = 4 checkpoints x 40 q x 5.1 s per arm, ESTIMATED)
Cost = hours x $1.006 + $0.15 (boot + pull). Hours are for ONE seed, ONE flag state.
| life | sessions | last cp | trunk h | +1 arm (intact) h / $ | +4 arms h / $ | prefix to day 14 (cps 7,14), intact h |
|---|---|---|---|---|---|---|
| L-dev-03 | 23 | 30 | 4.93 | 5.15 / 5.33 | 5.83 / 6.02 | 2.90 (13 sess) |
| L-dev-04 | 29 | 40 | 6.21 | 6.44 / 6.63 | 7.12 / 7.31 | 2.47 |
| L-dev-05 | 20 | 28 | 4.28 | 4.51 / 4.69 | 5.19 / 5.37 | 2.68 |
| L-test-01 | 32 | 42 | 6.85 | 7.08 / 7.27 | 7.76 / 7.96 | 2.68 |
| L-test-02 | 24 | 33 | 5.14 | 5.37 / 5.55 | 6.05 / 6.23 | 2.04 |
| L-test-03 | 24 | 36 | 5.14 | 5.37 / 5.55 | 6.05 / 6.23 | 2.47 |
| L-test-04 | 32 | 38 | 6.85 | 7.08 / 7.27 | 7.76 / 7.96 | 2.90 |
| L-test-05 | 21 | 29 | 4.50 | 4.72 / 4.90 | 5.40 / 5.59 | 1.83 |
| L-test-06 | 32 | 41 | 6.85 | 7.08 / 7.27 | 7.76 / 7.96 | 2.90 |
| **9 lives** | 237 | | 50.7 | 52.8 / $54.3 | 59.4 / **$60.6** | 22.9 h, about $23 |
Arms are nearly free (about +0.7 h per life for all four), so always run all four on a baseline life. One full life, one arm set: **$5-8** (5-8 h).
**Per candidate round (flag ON + matching OFF on AWS, 9 lives, 1 seed): about $121 and 119 instance-hours.** Daily cap $50 is a spend-per-day figure
(`aws_budget.sh` counts accrued instance-hours), so a 60 h baseline set spans two calendar days at 3-4 instances.

## Recommended split (4 instance cap; the lived-learning lane currently holds 1, so 3 are free until it ends)
A full 9-life baseline does NOT finish overnight: 59 instance-hours / 4 instances = 15 h at the very best; the best 4-way split is 16.4 h wall:
 - A: L-test-01 + L-dev-04 (14.9 h) - B: L-test-04 + L-test-02 (13.8 h) - C: L-test-06 + L-test-03 (13.8 h) - D: L-dev-03 + L-test-05 + L-dev-05 (16.4 h).
 (Each instance runs its lives back to back in one jobs file; MAX_MIN = 1.35 x hours x 60, i.e. 1200 for A/B/C and 1330 for D. Needs the test sha file committed.)
Tonight, with 3 free slots (about 8 h, about $23), two honest options:
 1. **Prefix baselines of all 9 lives** (`--max-days 14`, checkpoints 7 and 14, all 4 arms; 7.6 h per instance, MAX_MIN 620, tests need the sha file):
    I1: L-dev-03, L-test-04, L-test-05 - I2: L-test-01, L-test-06, L-test-02 - I3: L-dev-05, L-dev-04, L-test-03. This covers EXPLORE's prefix; ON lines need another round of the same size.
 2. **Dev lives, full length, 4 arms** (no sha dependency): I1: L-dev-04 (7.1 h, MAX_MIN 580), I2: L-dev-03 (5.8 h, 480), I3: L-dev-05 (5.2 h, 430); about $18.7, done by about 7.5 h.
Speed levers not tested: a faster GPU type (g6e L40S, about $1.9/h) would need its own OFF baselines and an aws_budget price entry; the fixed 745 s night is the cost,
so any cut in sleep cost (steps, the sleep gate on pending episodes) is worth more than any instance trick.
