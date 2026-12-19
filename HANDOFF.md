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
  - NOISE (12-17 pm): sleep_seed (seed/1/2) alone swings R by up to 6 per seed (six-seed sums 33/42/43); E stable 11-14. A2 ADOPTED: EXPLORE on s42+s102 vs null bands (spec, tail). Gate amendment still owed (gate 2/6).
  - The 58 misses: 26 stale updates, 19 user voice, 10 wrong fetch.
- **VOICE (owner reopened 12-17, new class): NARROWED, not a flip.** The B*-gated blend (`Brain(inner_recollection={mode: blend, lam 1, gain .5, gate bstar})`) is default OFF.
  - Six seeds: LW-R 33 -> 41 under amendment A1 (mean +1.33 < 1.5 bar); E unchanged. Every change is FORM: user voice -> bare name.
  - s43 gets identity swaps ("Pixel is my name."); A1 now scores those wrong. Record: `2026-12-17-voice-wall-research-round.md`, last section.
- **UPDATE WALL: detector line KILLED** (L1, OQR, APE STOP). Banked: oracle REPLAY moves updates in one night; similar frames are not kept apart.
- **NOW (2-day cap from 12-17 pm): similar-fact interference in the slept adapters** (the root of the APE STOP, the s43 swaps and wrong fetches).
  - KILLED 12-17: replay priority, rank-64, AEW; the slept write's KEY carries the frame, not the entity (`interference-design-round.md` section 4).
  - WRB keyread: STOP-A (the time-mix readout is frame-dominated too; the ENTITY token's k_in separates siblings, s42 WIN 0.87). `2026-12-17-entity-key-design-round.md` section 10.
  - ELW KILL; SQ read: transfer is the KEY, not Adam; lr 1.25e-4 life A2 FAIL. CORTICAL-WRITE CLASS CLOSED (6 levers; reopen bar in `interference-research-round.md`).
  - ⭐ HWQ (bench winner, brain-native hippocampal choice; `2026-12-17-next-step-decision.md` last section): life_weekly probes R 9->12/9->12/8->12/8->11,
    E -3, updates 0-1 -> 3-5/6 on s42/s102 x 2 replay seeds = the oracle ceiling. Switch BUILT: Brain(recall_choice='hwq'|'hwq_abs'), default OFF (c7aaf6a58, 885a2f1ab).
    CONFIRM 1 (hwq): NARROWED. CONFIRM 2 (hwq + blend, `2026-12-18-hwqbl-confirm2-prereg.md`): dev dR +4.53 6/6, dE -3, test2 +5.25 6/6, lesion 5/6;
    NARROWED by the leak guard. OWNER: keep OFF until fixed. hwq_led (CONFIRM 3) fixed the leak but let the pretrained persona refuse told facts (20/180).
    ⭐ CONFIRM 4 PASS (hwq_led gain 0.5 + blend; land-result done, OFF nulls re-run identical). DEFAULT FLIP on branch claude/hwq-flip @54c11c40 (WIP: re-run full brain test suite, then a 1-life GPU smoke with no kwargs, then merge into claude/gain-refit-1113 and push).
- **PARKED:** blurting (23 levers; `2026-12-16-blurting-stocktake.md`).
  - Owner question barred: may sleep replay the brain's own Q/A turns (q_own)? CRM self-report: pre-read STOP 12-16; next method M-B.
- **INFRA (owner 12-17):**
  - Pi container stopped.
  - Hermes paid jobs paused: sim-driver (paid autonomous coding on the frozen old track) and sim-report (dropped).
  - Hermes alert jobs keep running until the AI-free notification system replaces them. Plan: `_scratch/notifications_plan_2026-12-17.md`. Memory: project_2026_12_17_notifications_ai_free.
  - Phase 0 + Phase 1 (Gatus, shadow week to ~12-24) + 1b are LIVE; Proton race fix LIVE (judge RACE-METRICS ~3 weeks). Next: Phase 2 (move Hermes jobs), then stop Hermes.
- **WORKSTATION:**
  - sim-rag-autoupdate.timer is STOPPED: it fails its gate every run and eats 6-7 GB. Restart it after this branch lands on main (RAG fix 1a6947bbe).
  - gpu_queue: one brain job at a time; LGG DID-0a done 12-17 05:03.
- **AFTER A W REBOOT:** re-arm `tools/attention_watch.py --loop`.
  - Ack chronic keys: minipc-idle-pool40/41/42, s-pool-empty. s-pi-silent and s-driver-silent are silenced until 2100 in sim-rev/watch/attention_state.json (Pi and Hermes driver retired 12-17; delete the keys to re-enable).
- **OWNER WORDS (2026-11-02, verbatim):** "All I really care about is us making meaningful progress on this project, which has stalled for way too long as I continue to spend money on AI to drive it."
