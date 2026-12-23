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
  - Yardstick DONE (1c87d764d, `2026-12-22-growth-curve-yardstick.md`): bars for a new design; no learner has growth+memory+uptake. n=8192 s43/s44 replications on the GPU queue.
  - RUNNING: math-first loop (workflow run wf_efa73854-496; axioms + harness in `_scratch_arch/math/`; doc on finish `2026-12-22-math-first-knowledge-mechanisms.md`).
    Mini-PC lane pool40/41/42 runs every mechanism x 6 seeds x 3 sizes (`_scratch_arch/math/pool/`, loop PID in lane.pid, stop with pool/STOP; SUMMARY.md).
    Width-scaling + sparse k-active reservoir test (workflow run wf_c6ae0bc3-a7c, doc `2026-12-22-reservoir-width-scaling.md`).
    Math loop STOPPED 12-22 20:10 after round 3: 27/27 rejected (none novel; all tables + rule miners). Hybrid redirect RUNNING (wf_769b6d9d-51a, owner gaps 1-5 in `_scratch_arch/prior_art_hybrid_2026-12-22.md`, judged on the 8M yardstick, doc `2026-12-22-hybrid-growth-architecture.md`). n8192 3 seeds: 4.710/4.716/4.711.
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
