# HANDOFF (overwrite each session; <= 40 lines). Long pre-reset version: `git show 1412c4159:HANDOFF.md`.
- **OWNER 12-17 (verbatim): "Stay and reset. I want faster, more substantial progress in the coming weeks."**
  Evidence review: `_scratch/era_comparison_2026-12-16.md`. Memory: project_2026_12_17_stay_and_reset.
- **RESET RULES:**
  - EXPLORE = 1-2 seeds, minutes, NO prereg.
  - A default flip needs a prereg, six seeds (42/43/44/100/101/102), a skeptic and the land-result skill.
  - 2 days per problem, hard.
  - This file stays at 40 lines or fewer.
  - Progress = default flips per week that improve life-weekly (target ~1/week). Reopen the strategy if fewer than 2 flips by ~2027-01-14.
- **HEADLINE TEST:** `brain/eval/life_weekly.py`.
  - Spec: `brain/research/2026-12-17-life-weekly-spec.md`.
  - NOISE (12-17 pm): sleep_seed (seed/1/2) alone swings R by up to 6 per seed (six-seed sums 33/42/43); E stable 11-14. A2 ADOPTED: EXPLORE on s42+s102 vs null bands (spec, tail).
- ⭐ **FLIP #1 OF THE RESET (12-19, 7529574c7): the 1.5B default is now Brain(recall_choice='hwq_led', recall_led_gain=0.5, inner_recollection=B*-gated blend).**
  - CONFIRM 4 PASS (`2026-12-18-hledg-confirm4-prereg.md`): dev dR +4.69 6/6, dE -4.17, lesion 5/6, test2 +5.25 6/6, leak <= OFF, swaps 0, refusals 0.
  - The mechanism is a brain-native hippocampal choice (rbench winner): the cue is contrasted with past questions and salience-weighted, then rule D picks the newest near-tie.
    Lived-winner replies are spoken at adapter gain 0.5. Shipped recall picked the right episode 25%; HWQ picks it about 95%.
  - Path: the cortical-write class was CLOSED (6 levers; the slept write's KEY carries the frame), then the retrieval ceiling, rbench, and CONFIRM 1-3 (NARROWED, each defect fixed).
  - Caveats: about 70% of the gain is updates; terse bare-name answers; never-told invention unchanged (E_never about 3); other model sizes resolve OFF.
    Gate amendment A4 DONE (12-19, 76b486e23): validity = intact vs both-off (a standing arm); attribution arms are report-only; flips need the reply-level lesion. Use an explicit `{"recall_choice": null, "recall_led_gain": null, "inner_recollection": false}` for OFF arms.
  - NEW life_weekly baseline = the ON lives in `brain/eval/transcripts/c6/`. Old nulls stay valid as OFF (re-run identical).
- **PARKED 12-19/20:** #291 'says it does not know' (missing question-level read); corrected facts KILL at cap (`2026-12-20-asm-test3u-prereg.md`; no entity-identity code).
- **NOW (12-22, owner): a COMPLETELY NOVEL growth-native architecture from scratch** (memory project_2026_12_22_novel_growth_architecture). Growth over time is the metric; math-first; sparse + dense, per-step cost O(active).
  - Closed today: forgetting Step 0 v2 STOP; faithful LM (e-prop gain = local edges on a fixed random net, B1 not met); VALENCE-2 FAIL (skeptic); metaphor loop 40 designs, none novel enough. Retrofits (write layer, `_scratch_wl/`) parked.
  - Yardstick DONE (1c87d764d). Width test: most of the n8192 gain was the LEARNING RATE (n1024 lr0.001 = 4.770 in 785 s vs n8192 4.710; sparse k-WTA arms worse, n65536 stopped at 32M = 5.600; report + skeptic DONE 88f3ccf28: gap 0.06 and shrinking, lr picks unfair across arms, sparse loss = this optimiser/lr only; missing: n2048/4096 at lr0.001). Math loop STOPPED after round 3 (27/27 rejected).
  - RUNNING (owner 12-22: novelty judged by BEHAVIOUR, memory feedback_novelty_by_behaviour): GROWTH SEARCH wf_46e1fa76-786 (harness + streaming-transformer baseline + TinyStories shift test, then 10 generations x 6 candidates at 16M on the GPU; `_scratch_gs/LEADERBOARD.md`; doc `2026-12-23-growth-architecture-search.md`).
    12-23 06:30: gen 1 leader g1c3 (counts mixed into eprop n1024) wins at 16M (4.916 vs tfm_small 4.998) but LOSES on the full stream: 4.524 vs tfm_small 4.477 (crossover ~32M). 10:30: g4c4 (g3c3 + replay) 16M 4.517, NOT compute-matched; resid lead LOST (4.570); no dead units. Owner "We need faster progress": AWS GROWTH LANE wf_c2318c57-b68 (tfm_replay control, off-Claude mirror; count hybrids need 16 GB: g5.2xlarge). Owner REPLAY MAP `_scratch_arch/prior_art_replay_2026-12-23.md` (taken ground + 6 gaps); REPLAY FAIRNESS wf_ea589eb2-5d4 (`_scratch_gs/REPLAY_FAIRNESS.md`). 12:15 g4c4 FULL 81.8M 4.105 vs tfm_small 4.477 (first full-stream win; ~0.2 better at matched FLOPs). ABLATE+SCALE wf_1d7c5ed5-d61 (leave-one-out + medium size, `_scratch_gs/ABLATE_SCALE.md`). 13:20 REPLAY CONTROL: tfm_replay 4.228/4.230 (s42/43) vs g4c4 4.105/4.115 -> replay = ~2/3 of lead, 0.12 left (~14% more FLOPs); g3c3 no-replay 4.259. 13:45 ablate wf STOPPED (its AWS waiter.sh in scratchpad kept running, launched jobsA S3/S4+A1/A2 on 2 g5.2xl; jobsB now S5/S6 only); S1/S2 tfm_medium moved to local queue front. All in _scratch_gs/abl/ ~16:40; then RELAUNCH verdict+skeptic+write-up (brain/research/2026-12-23-g4c4-ablation-and-scale.md). 15:10 COOLDOWN = ~0.3 nats (tfm_small 4.477->4.177, tfm_replay ->3.869; oracle end). Owner: ANYTIME COOLDOWN design round wf_149fd92a-c3a (_scratch_gs/anytime/, gate CF>=0.6 at 4/8/16M + plasticity + beat EMA) -> brain/research/2026-12-23-anytime-cooldown.md. 16:20 REPLAY FAIRNESS DONE (brain/research/2026-12-23-replay-fairness.md, skeptic NARROWED): vs tfm_replay, g4c4's lead is GONE at equal FLOPs once both cooled (~0.01) and REVERSES at equal wall-clock (~0.06 behind); counts+eprop+gate earn ~nothing over replay+cooldown.
    Hybrid redirect wf_769b6d9d-51a (CPU lane, `_scratch_arch/hybrid/`), mini PCs now = 7 cpusim slots (12-23, owner OK; tools/cpusim.sh routes there first, workstation 5 slots fallback); math re-test lane STOPPED (queues parked on nodes). LATE-GROWTH LEADS wf_2fba6132-1e1 (owner map `_scratch_arch/prior_art_late_2026-12-23.md`: residual-on-counts, EMA scoring all arms, unit usage -> recycling; `_scratch_gs/late/REPORT.md`). Search pipelined from g4 (2 parallel proposers + full-stream follow-ups, `_scratch_gs/FULLSTREAM.md`).
  - OOM GUARD (12-22 21:00 global OOM killed the session): memcap jobs share jobs.slice (30G total); agents' CPU sims ONLY via tools/cpusim.sh (5 slots, 14G total).
- **PARKED:** blurting (23 levers; `2026-12-16-blurting-stocktake.md`).
  - Owner question barred: may sleep replay the brain's own Q/A turns (q_own)? CRM self-report: pre-read STOP 12-16; next method M-B.
- **INFRA (owner 12-17):**
  - Pi container stopped.
  - Hermes paid jobs paused: sim-driver (paid autonomous coding on the frozen old track) and sim-report (dropped).
  - AI-free alerts: `_scratch/notifications_plan_2026-12-17.md` (Phase 0/1/1b LIVE; next Phase 2, then stop Hermes).
- **WORKSTATION:**
  - sim-rag-autoupdate.timer is DISABLED (owner 12-19; a stop did not survive reboot): it fails its gate and eats 6-7 GB. Re-enable after this branch lands on main (RAG fix 1a6947bbe).
  - gpu_queue: one brain job at a time. LGG PAUSED by the owner (12-18). Local model retired (12-19; Hermes LLM_BASE empty, ~/apps ffcf8a1).
- **AFTER A W REBOOT:** re-arm `tools/attention_watch.py --loop`.
  - Ack chronic keys: minipc-idle-pool40/41/42, s-pool-empty. s-pi-silent and s-driver-silent are silenced until 2100 in sim-rev/watch/attention_state.json (Pi and Hermes driver retired 12-17; delete the keys to re-enable).
- **OWNER WORDS (2026-11-02, verbatim):** "All I really care about is us making meaningful progress on this project, which has stalled for way too long as I continue to spend money on AI to drive it."
