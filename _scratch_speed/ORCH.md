# Orchestration and queue efficiency audit, 12-22 07:19 .. 12-23 20:27 (local EST)

Read-only audit. Sources: `research/queue/gpu_queue.log` (START/DONE lines), `.aws_spend_ledger.jsonl`, `aws_idle_stop.log`,
`_scratch/brainv2/aws/<batch>/run.log`, `research/queue/.aws_brain_*.done-<epoch>` (epoch = pull time), the `.done`/`.log` files of
the job scripts, and the Bash tool calls in the agent transcripts under `~/.claude/projects/-home-dant123-Projects-sim/`
(timestamps UTC-5). Nothing under brain/, tools/, `_scratch_*` was edited. Proposals are classed EXACT (outputs bit-identical,
scheduling only) / NUMERIC / BEHAVIOUR. Every proposal below is EXACT: none touches what a job computes.

## 1. Headline

| | hours | share |
|---|---|---|
| Window (first START .. last observed) | 37.1 | 100% |
| 3090 busy (112 jobs) | 30.9 | 83% |
| 3090 IDLE between jobs (15 gaps > 1 min) | **6.2** | 17% |
| Busy but wasted (exact duplicates, killed reruns, repeat smokes) | **~2.7** | 7% |
| **Lost 3090 time** | **~8.9** | **~24%** |

The dispatcher itself is not the problem: DONE -> next START is 0 s whenever the queue is stocked (poll 12 s only when empty).
All loss is upstream: the queue is empty, or it is stocked with work that was not needed.
AWS (12-23 only, ledger): ~$28.3 compute over 13 instances (~23 instance-hours); about 4.8 instance-hours (~$5.8, 20%) were
boot, post-job idle, or a job that died. Unpulled results sat 74-107 min.

## 2. GPU idle gaps (sum 372 min = 6.2 h)

Gap = previous DONE -> next START. "add" = when an agent's `gpu_queue.sh add` for the next job was issued (from transcripts).
In 10 of 13 gaps the add lands within about a minute of the gap end: the GPU waited for a submission, not for memory.

| gap start | min | what the log/transcripts show |
|---|---|---|
| 12-22 08:27 | 16.5 | step0_v2 done; next job (faithful smoke) not submitted |
| 12-22 09:07 | 60.2 | prereg Amendment B written first (design gate), add at 10:07 |
| 12-22 10:39 | 71.8 | new growth-yardstick build + smoke.sh written 11:37; agent in `sleep 540` 11:41-11:50; first run 11:51 |
| 12-22 11:52 | 5.0 | smoke -> next sweep, hand-off latency |
| 12-22 14:55 | 7.2 | main session adds s43/s44 only after s42 finishes |
| 12-22 18:43 | 9.4+1.8 | `mem_ok.sh 12` refused, agent retried 10 min later with memcap 6 (agent was in `sleep 550`) |
| 12-22 23:34 | 29.8 | width run stopped early, workflow resumed 00:04 |
| 12-23 03:40 | 34.4 | g1 leader found 03:40; "fill" full-stream add only at 04:14 (main session) |
| 12-23 05:02 | 33.4 | g2 finished 05:02; baseline-LR pick + fill add at 05:35 (main session) |
| 12-23 05:52 | 13.0 | next generation added 06:05 |
| 12-23 06:17 | 7.0 | idem |
| 12-23 06:54 | 42.4 | g4 proposers building candidates (add 07:03 script, queued 07:36) |
| 12-23 08:11 | 23.0 | g4 c5 rewritten (`sed -i echo_w_norm` fix) before queue 08:34 |
| 12-23 08:48 | 17.8 | c4 rerun queued 09:06 |

Causes: (a) a design/decision step between rounds, ~4.5 h; (b) an agent asleep in a 540-600 s poll when the queue drained, plus
mem_ok refusal, ~0.4 h; (c) workflow stop/resume, ~0.5 h; (d) one-off ~0.3 h. There was no job in the queue log at all
12-21 01:56 (dispatcher up) .. 12-22 07:19; outside this window, not counted.

## 3. Failed, duplicated, wasted GPU time

The queue records rc=0 for nearly everything because the job scripts end with `echo "rc=$?" > x.done`, which exits 0. `DONE(rc=0)`
is therefore not evidence of success (112 of 112 jobs logged rc=0).

| item | evidence | lost |
|---|---|---|
| g4c4 full-stream run twice | 10:41-11:28 (memcap 10) then identical command 11:28-12:14 (memcap 16); second START in the same second as the first DONE; HANDOFF says count hybrids need 16 GB. Cause not provable from logs (likely cgroup kill at 10 GB) | 47 min |
| sparse n65536_k1024 full run twice | 21:55-23:34 (99 min) and 00:10-01:37 (87 min); STOPPED_EARLY.txt: "Re-queued by the resumed width workflow ... stopped again (same reason)", partial at 32M identical decision | 87 min pure duplicate (the first 99 min mostly past the point that decided it) |
| flag-OFF `b0` lives run twice | `_ll_b0_ss42_s42` 12.9+9.7 min, `_ll_b0_ss102_s102` 12.2+9.3 min; same `--homes/--out/--brain-kw`; math2 and hip2 job files both emit the b0 lines; HANDOFF: same-device repeats are bit-identical | 19 min |
| smoke stages | smoke_sparse 8.6 + smoke2 22.8 min, both hit CUDA OOM at n65536 (logs, other processes on the card); prof.sh twice (first has .err) 3.8; smoke_S1 8.5 (3 of 9 sub-smokes rc=1) then S1b 2.7 | ~25 min of low value, ~5 min exact repeat |
| g3c6 | crashed in 11 s (`addmv_impl_cuda not implemented for 'Long'`), queue logged rc=0 | slot lost; GPU 0.2 min |
| g5c4 on AWS | OOM on A10G (22 GB) after 56 min, `.aws_oom.done` rc=1; no local rerun | 56 min x g5.2xlarge (~$1.1) |
| g5c6 on AWS, attempt 1 | `AttributeError: SlotLearner has no attribute cool`, instance idle until pull; rerun on a fresh instance 13:12 | ~16 min latency + $0.13 boot + ~$0.2 idle |

Sum of waste on the 3090: 47 + 87 + 19 + 5 + (part of the 25) = about 160 min = 2.7 h. A same-purpose duplicate may also exist
across devices: the four `hip2` lives ran on AWS (17:36 onward, `aws_hip2.txt`, plus 4 AWS base lives) and again locally
19:05-20:08 (`jobs_hip2.txt`). AWS is the declared parallel lane with its own AWS-recomputed baseline, so this may be intended;
flagging because credit is finite and the 3090 is the verdict device.

Busy time by category (3090, 30.9 h): full-stream 81M runs 16.1 h (52%), 16M search screens 4.7 h, baselines/controls 2.9 h,
brain lives 2.0 h, LR/width sweeps 1.9 h, faithful-lm/step0v2 1.5 h, smoke/profile 1.0 h (3.2%), anytime-cooldown screens 0.8 h.
Smoke stages are not the problem (3%); the large items are idle gaps and duplicate full runs.
Pointer for the per-job audit: growth_yardstick eval is 5.8 of 45.6 min (13%) in the g4c4 full run (8 checkpoints x 43 s).

## 4. AWS lane overheads (13 instances, 12-23)

| instance | type | launch | first job | all done | pulled | done->pull | $ |
|---|---|---|---|---|---|---|---|
| 0ffc smoke | g5.xl | 11:18 | 11:24 | 11:26 | 11:40 | 14 | 0.08 |
| 016b | 2xl | 11:43 | 11:49 | 13:31 | 13:40 | 9 | 2.24 (g5c4 OOM) |
| 0aece | 2xl | 11:44 | 11:49 | 12:55 | 13:04 | 9 | 1.42 (g5c6 crash) |
| 0549 | 2xl | 11:44 | 11:49 | 12:35 | 12:44 | 9 | 1.05 |
| 0a5e | 2xl | 11:50 | 11:55 | 13:25 | 13:34 | 9 | 1.91 |
| 0c3e | 2xl | 12:45 | 12:49 | 15:36 | 15:42 | 6 | 3.45 |
| 02cf | 2xl | 13:12 | 13:16 | 14:58 | 15:04 | 6 | 2.08 |
| 0517 | 2xl | 13:39 | 13:44 | 16:36 | **18:23** | **107** | 3.80 |
| 0ad7 | 2xl | 13:39 | 13:43 | 16:47 | **18:31** | **104** | 4.00 |
| 005a | 2xl | 15:39 | 15:44 | 17:25 | **18:39** | **74** | 2.39 |
| 02b9 | 2xl | 15:40 | 15:44 | 17:25 | **18:47** | **82** | 2.39 |
| 0908 lives | g5.xl | 17:36 | ~17:41 | still running 20:30 | | | 2.89+ |
| 08ac pilot | g5.xl | 19:11 | 19:16 | 19:55 | 20:11 | 16 | 0.63 |

- Boot + upload + provision to first job: 4-6 min (avg ~4.8); preflight another 1-2 min. About 6.5 min x 12 = 78 min, ~$1.6.
- Post-job idle: watched batches terminate 6-9 min after the last job (poll 5 min). Unwatched ones ran the 20 min grace, then
  `stopping` (16:57, 17:07, 17:48, 17:48): 21, 20, 23, 23 min billed with no work. Total post-job idle about 153 min, ~$3.1.
- The unpulled case: the ablation workflow was stopped at 13:45; its waiter.sh kept running and launched the 13:39 and 15:39
  pairs, but nothing pulled until 18:23-18:47 (done 16:36-17:25). The instances had already stopped; results survived (a stopped
  g5 cannot always restart, so this was a data-loss risk, not only latency). The verdict workflow waited 74-107 min per job.
- Speed ratio: A10G is 1.4-1.5x slower than the 3090 on growth (tfm_small) and about 2.7x slower on lives (12.4 vs ~4.6 min night;
  an `--arms intact` dev life takes 26 min on g5.xl vs 9.4 min on the 3090). One AWS life costs about $0.44 (g5.xl); per hour of
  3090 idle (6.2 h) the equivalent A10G capacity is ~9 h, ~$11 at 12-23 prices. Credit left ~$190.
- Static split of jobs per instance is unbalanced (k0 100 min vs k3 45 min), no cost, but the critical path is the longest instance.

## 5. Workflow agent polling

Bash calls containing `sleep` in transcripts from 12-22 10:00 to 12-24 01:20 (UTC-5 shifted): 1,739 calls from 148 transcripts
(main session plus subagents). By length: <60 s 625 calls; 60-299 s 562; 300-1000 s 548 (modal 598, 590, 595); total
sleeping about 132 agent-hours, ~83 h of it in 300-1000 s polls. Peak hours had ~8 agents asleep at once. Each poll is a full
turn (context re-read) whether or not anything changed, and an agent only notices a finished job at its next wake: mean
reaction lag half the interval, ~5 min at 595 s. The Bash tool caps a call at 600 s, so no foreground loop can be longer.
Evidence the lag costs GPU time: 12-22 10:39 gap (agent in `sleep 540` 11:41-11:50) and 18:43 gap (`sleep 550` ending 18:53,
queue empty from 18:43). Lost hours from polling lag alone: ~1 h inside gaps; larger on the critical path of every dependent step
(not measurable from logs). Token spend (about 1,700 extra turns) is the other cost.

## 6. Proposals (all EXACT unless noted)

Ranked by lost hours recovered per effort.

1. **Standing filler tier in the dispatcher** (recovers up to ~6 h/37 h). `gpu_queue.sh add --idle '<cmd>'` appends to
   `gpu.queue.idle`; the dispatcher pops it only when `gpu.queue` is empty. Make it preemptable using the existing
   `pause --now` kill-and-requeue path: a normal `add` while an idle job runs kills and re-queues the filler (at most its progress,
   as today). Fill it with work that is already required and decided: the missing seeds (CLAUDE.md six-seed rule: s43/s44/100-102
   for the full-stream leaders and controls, which today wait for an agent to remember), B0/OFF replicates once, ablation
   completions. 6.2 h of gap is about five 81M runs. Needs `--resume` from `.partial` for runs > 15 min, otherwise restrict
   fillers to <= 15 min jobs.
2. **Fix rc masking** (prevents silent failure, recovers the g3c6/g5c4 class). Job scripts end with `rc=$?; echo "rc=$rc" > x.done; exit $rc`;
   `run_template.sh` and `mk_jobs.py`/`mk_life_jobs.py` get the same. Dispatcher: a DONE with rc != 0, or a job with an
   estimated length > 5 min that ends in < 60 s, writes a `FAIL` line and sends an ntfy (AI-free path exists).
3. **Dedupe at enqueue** (47 + 87 + 19 = 153 min here). `gpu_queue.sh add` hashes the command minus the `memcap N` prefix; refuses if
   the hash is queued, running, or has a non-failed DONE and an existing `--out`/`.done`, unless `--force`. Also dedupe `--b0`
   lines across job files (one b0 per home/kw per code commit). Kill rule: a partial that already shows the decided outcome
   (32M n65536) must write the `.done` stop note and remove re-queue lines in the same step.
4. **Pre-registered chain lines instead of agent decisions** (recovers the 34 + 33 + 42 + 23 min class). The "leader at 16M ->
   queue full-stream", "pick LR -> queue fill" steps become a queue-side script (`if beats baseline by margin: gpu_queue.sh add
   ...`) written when the screen is queued, so the next job exists before the screen finishes. Decision rules are already stated in
   the prereg/gates; this only moves execution.
5. **Pull-watcher that never depends on a workflow** (removes the 74-107 min lag, ~$2.2/day idle, and the data-loss risk).
   A `systemd --user` timer (`aws-pull.timer`, every 3 min, next to the existing `aws-guard.timer`) runs `aws_growth_batch.sh pull`
   over every batch dir in `_scratch/aws_growth` whose `pulled.json` is incomplete and `aws_brain_batch.sh pull` for every
   `.aws_brain*` state file without a `.done-*`. Both are idempotent and terminate on complete pull. Then set
   `AWS_GROWTH_GRACE_MIN` from 20 to 8 (GRACE >= POLL + 5). Expected idle per instance ~21 -> ~5 min.
6. **mem_ok at dispatch, not at add.** `add` accepts unconditionally; the dispatcher runs `mem_ok.sh <cap>` before starting a job
   (it already polls VRAM) and just waits. Removes the agent retry loop (9-11 min gap 12-22 18:43). Caps stay as set.
7. **Wake-on-event instead of `sleep 595` loops.** Agents start `until [ -f X.done ]; do sleep 20; done` with
   `run_in_background: true` (or the Monitor tool): one turn at completion instead of a turn every 10 min, reaction lag ~20 s.
   Add a one-line rule to the ops skill; optionally `gpu_queue.sh wait <substr>` that returns on DONE. Cuts about 550 polls/2 days.
8. **AWS placement rule.** Store peak VRAM in each growth/life JSON; the AWS launcher refuses a job whose local 3090 peak x 1.15 >
   21 GB (g5c4 OOM at 56 min, $1.1; the 100k-token preflight cannot see memory that grows with the stream). Send lives to AWS only
   when local queue wait exceeds ~1 h (2.7x slower, 3090 is the verdict device); never both devices for the same life without
   a stated reason. Balance jobs across instances by estimated minutes.
9. **Smoke discipline.** Smokes <= 2 min (`--max-tokens 200k`), CPU or AWS preflight for crash-finding, GPU only for
   the one config being timed; repeat smokes are not to be queued behind a failed one without the failing log read first
   (22.8 + 8.6 min OOM smokes).

Not proposed (changes numbers, belongs to the per-job audit): reducing eval checkpoints, TF32/bf16 switches, batching probes
(NUMERIC/BEHAVIOUR; baselines c6 lives and null bands would need re-baselining).

## 7. Caveats

- Gap causes in section 2 come from add timestamps in transcripts; "design gate" vs "agent latency" is inferred, not logged.
- The g4c4 first-run kill (10 GB) is inferred from the memcap change and the same-second DONE/START; no OOM line found.
- AWS ledger ends 20:30; the lives instance (0908) was still running, so its $ is a floor. Ledger costs exclude EBS of stopped instances.
- Sleep totals count the longest `sleep N` per call (x loop count when `seq 1 N`), so loop time is a floor, and include some
  polls for CPU/cpusim jobs, not only the GPU.
