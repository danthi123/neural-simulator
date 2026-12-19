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
  - Six-seed baseline 12-17: LW-R 9/3/2/5/5/9 (mean 5.5/15); update 0/6 on every seed; deterministic per sleep_seed.
  - NOISE (12-17 pm): sleep_seed (seed/1/2) alone swings R by up to 6 per seed (six-seed sums 33/42/43); E stable 11-14. A2 ADOPTED: EXPLORE on s42+s102 vs null bands (spec, tail).
  - The 58 misses: 26 stale updates, 19 user voice, 10 wrong fetch.
- ⭐ **FLIP #1 OF THE RESET (12-19, 7529574c7): the 1.5B default is now Brain(recall_choice='hwq_led', recall_led_gain=0.5, inner_recollection=B*-gated blend).**
  - CONFIRM 4 PASS (`2026-12-18-hledg-confirm4-prereg.md`): dev dR +4.69 6/6, dE -4.17, lesion 5/6, test2 +5.25 6/6, leak <= OFF, swaps 0, refusals 0.
  - The mechanism is a brain-native hippocampal choice (rbench winner): the cue is contrasted with past questions and salience-weighted, then rule D picks the newest near-tie.
    Lived-winner replies are spoken at adapter gain 0.5. Shipped recall picked the right episode 25%; HWQ picks it about 95%.
  - Path: the cortical-write class was CLOSED (6 levers; the slept write's KEY carries the frame), then the retrieval ceiling, rbench, and CONFIRM 1-3 (NARROWED, each defect fixed).
  - Caveats: about 70% of the gain is updates; terse bare-name answers; never-told invention unchanged (E_never about 3); other model sizes resolve OFF.
    Gate amendment A4 DONE (12-19, 76b486e23): validity = intact vs both-off (a standing arm); attribution arms are report-only; flips need the reply-level lesion. Use an explicit `{"recall_choice": null, "recall_led_gain": null, "inner_recollection": false}` for OFF arms.
  - NEW life_weekly baseline = the ON lives in `brain/eval/transcripts/c6/`. Old nulls stay valid as OFF (re-run identical).
- **NOW (2-day cap from 12-19 noon): 'says it does not know' (#291).** Never+dup fabrication is the largest remaining E (E_never 2.92, E_dup 2.38 per life).
  Step 0a STOP; rule search FAIL; research round `2026-12-19-dont-know-research-round.md`: Rank 1 = owner read o(q)<=-0.25 (demand) x supply-negative.
  Held-out test3 bank written before any read (`brain/eval/dk_test3_bank.py`, sha frozen). NEXT (GPU, after gaming): K1 o-read about 2 min + birth drafts, then a log-only test3 probe.
- **PARKED:** blurting (23 levers; `2026-12-16-blurting-stocktake.md`).
  - Owner question barred: may sleep replay the brain's own Q/A turns (q_own)? CRM self-report: pre-read STOP 12-16; next method M-B.
- **INFRA (owner 12-17):**
  - Pi container stopped.
  - Hermes paid jobs paused: sim-driver (paid autonomous coding on the frozen old track) and sim-report (dropped).
  - Hermes alert jobs keep running until the AI-free notification system replaces them. Plan: `_scratch/notifications_plan_2026-12-17.md`. Memory: project_2026_12_17_notifications_ai_free.
  - Phase 0 + Phase 1 (Gatus, shadow week to ~12-24) + 1b are LIVE; Proton race fix LIVE (judge RACE-METRICS ~3 weeks). Next: Phase 2 (move Hermes jobs), then stop Hermes.
- **WORKSTATION:**
  - sim-rag-autoupdate.timer is DISABLED (owner 12-19; a stop did not survive reboot): it fails its gate and eats 6-7 GB. Re-enable after this branch lands on main (RAG fix 1a6947bbe).
  - gpu_queue: one brain job at a time. LGG PAUSED by the owner (12-18). Local model retired (12-19; Hermes LLM_BASE empty, ~/apps ffcf8a1).
- **AFTER A W REBOOT:** re-arm `tools/attention_watch.py --loop`.
  - Ack chronic keys: minipc-idle-pool40/41/42, s-pool-empty. s-pi-silent and s-driver-silent are silenced until 2100 in sim-rev/watch/attention_state.json (Pi and Hermes driver retired 12-17; delete the keys to re-enable).
- **OWNER WORDS (2026-11-02, verbatim):** "All I really care about is us making meaningful progress on this project, which has stalled for way too long as I continue to spend money on AI to drive it."
