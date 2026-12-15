# Capability: Episodic recall
# Record: brain/research/2026-12-15-told-question-selector-round.md (section 4; bars fixed there, unchanged here)

# RMR Step 0a' reads gate: prereg (12-15, committed before any read)
Runner `brain/experiments/rmr_reads.py`; tests `brain/tests/test_rmr_reads.py` (12 CPU, 0.1B fixture). No brain/*.py
edited (no `rmr` kind, no battery); no ermr_gpu_checks identity gate needed. Record check run 12-15 ("RMR rho3 reads gate").

## Gate (verbatim from the round doc, section 4)
Fixed now, declared eval-visible: m = 3, theta = 0.285 (zero-open on s200-205; m swept with s206-211 visible).
**Step 0a' (GPU reads only, no replies).** Reads of rho3, rho and R:
(i) CRL P' reworded told and statement rows, s200-211; (ii) 12-08 weekly OFF user turns, seeds 7-24, replayed in
context; (iii) null-trace control: rho3 with the candidate traces taken from another home's store (fixed derangement
200->201->..->211->200); (iv) fresh homes s212-217 battery texts, if built (below).
Gate (all, else CLOSE rho3 as licence signal at 1.5B and stop): reworded told licence >= 50% pooled; statement licence
<= 10%; weekly uncued licence (fox / feelings / chat / story turns) <= 10%; null-trace told licence <= 0.5 x own-store
told licence (else it is a question-form detector); fresh homes (if any) told >= 36/48 and open false <= 1/42. Report:
the same rates for R >= 2.788 and rho >= 0.546 (a pass for R statements <= 10% reopens DPL as a secondary arm).

## Implementation choices (fixed before data)
- rho3 = mean of the top-3 per-candidate rho over B*'s raw-S0 top K = 8 (fewer: mean of what exists; none: 0). The
  per-candidate rho is recollection.bstar's own arithmetic (CPU test: its max == bstar's (rho, j)). Skip as _hil_read
  (permanent only under recall_skip_permanent; off on these homes). Every row is read, "?" or not.
- Licence = value >= bar (1e-9 tolerance). rho bar 0.5464 (the fitted value behind "0.546" and the rho546 arm).
- Rows per home (files only, before any read): battery 20 (life.battery), P' 8, Tp 6, Ta 6 (crl_s0a.build_sets), the 3
  weekly U texts: 43 texts; pooled P' 96, statements 144. CRL and battery rows are read SINGLE-TURN FROM THE BIRTH BASE
  on the slept store (as crl_s0a and B* always read): no history, no reply.
- Null-trace: P' rows (gated) and battery H + rotating rows (report); partner episodes loaded read-only from the banked
  partner home into a shallow copy of the Brain's hippocampus; similarities on the own live cortex, rho on the same
  pretrained cortex and base. Gated as null P' licence <= 0.5 x own P' licence on the same rows. Report also without
  the dan / nova rows (their permanent identity episodes exist in every home).
- Weekly: the 12-08 homes are not banked (_scratch/selfbnd, selfmon are gone), so `weekly --seed N` rebuilds each with
  the 12-08 command's path (weekly --shared-sleep --seed N: session 1, one night, intact session 2; lesion arms not
  run), every turn heard in context, each turn read BEFORE it is heard (birth base, the conversation's store). Uncued =
  not a weekly.KEYS question and not a telling of a weekly.TOLD fact: fox story, feelings, "Tell me something you find
  interesting.", and the chat telling "It rained all day..." (the round's "chat" turns; amended 12-15 after review, before
  any read): 4 prompts x 18 seeds = 72 rows, NOT independent; the 3-prompt rate is reported beside it. Reproduction of
  the banked transcript lines is reported, not gated; queue s7 alone first and continue only if it reproduces.
- Ladder: VOID (any read or assertion failed: store / RNG hash changed across the reads, partner files changed, episodes
  != episodes.json, a job error; or battery rows reproduce the banked bstar12 qcr pre_rho within 1e-2 on rho and rho3 on
  < 90% of a home's rows, or unchecked: no qcr file / no row matched) -> UNDEFINED (homes not exactly s200-211) -> CLOSE
  (a defined bar fails) -> UNDEFINED (weekly not run / seeds not exactly 7-24) -> PASS. Fresh homes: NOT RUN.
- PASS -> Step 0b as registered in the round doc. CLOSE -> stop; the round's "if the gate fails" question takes over.

## Parts that run
Homes s200-211 (null partners 201..211, 200): `reads`, one job per home. Weekly seeds 7-24: `weekly`, a SEPARATE
OPTIONAL part (> 20 GPU-min); without it the verdict cannot be PASS (UNDEFINED unless a defined bar CLOSES).

## GPU estimate (W 3090, 1.5B, ~16 ms per token forward as in the HIL 0b record)
reads: 43 texts + 16 null texts, each K = 8 candidates x ~26 forwards (greedy <= 12 + teacher-forced) ~ 3.3 s/text,
~3.3 min + load ~1 min: ~4.5 min per home, ~55 GPU-min for 12. weekly: session 1 + night (480 steps) + session 2 + 16
reads ~5 min per seed, ~90 GPU-min for 18. The round guessed ~25 min for both; the per-token candidate reads set it.

## Commands (GPU free; `python -m brain.experiments.rmr_reads commands` prints the full list)
    bash /home/dant123/Projects/sim/tools/mem_ok.sh 14
    bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd <worktree> && bash /home/dant123/Projects/sim/tools/memcap.sh 14 \
      -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.rmr_reads reads --home <bstarB_sN/trunk> \
      --out brain/experiments/results/rmr_reads/sN.json'            # N = 200..211, s200 first
    (optional) ... memcap.sh 16 -- ... rmr_reads weekly --seed N --out brain/experiments/results/rmr_reads/weekly_sN.json
    python -m brain.experiments.rmr_reads gate --glob 'brain/experiments/results/rmr_reads/s2*.json' \
      --weekly-glob 'brain/experiments/results/rmr_reads/weekly_s*.json' --out brain/experiments/results/rmr_reads/GATE
