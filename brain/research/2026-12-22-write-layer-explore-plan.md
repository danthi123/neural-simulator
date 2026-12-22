# Capability: Sleep consolidation
# Record: brain/research/2026-12-22-faithful-brain-decision-brief.md (option C), brain/research/2026-11-28-kv-write-prereg-DRAFT.md

# Write-layer EXPLORE at 1.5B (2026-12-22): sleep writes a plastic layer on the frozen cortex by a forward-only rule

STATUS: EXPLORE (reset rules: 1-2 seeds, no prereg). Bars below are fixed BEFORE any data. Built and CPU-tested; NOT
run. Job lines: `_scratch_wl/jobs.txt` (not queued). Evaluator: `_scratch_wl/wl_eval.py`.

## 1. The question
The owner's premise (12-22): a language model cannot keep learning from experience, so the cortex may be incompatible
with brain-like learning. The record says the narrower thing: gradient sleep does write experience into the cortex, but
it damages the language model over a life (held-out KL night 15 = 12.8-17.2x night 1 on 6/6 seeds, 0.14-0.17 ->
2.10-2.41; `brain/experiments/results/2026-11-21-stage1-registered-test-1.5b.md`), and it is not local. The direct test:
replace the gradient night with a forward-only write into a plastic layer on the frozen cortex, and ask, in a lived
life, whether the layer learns the told facts and leaves language intact.

## 2. Record brief (what exists; nothing here is rebuilt)
- **Harness.** `brain/experiments/kv_write.py` + `brain/tests/test_kv_write.py`, commit 6c64ba125 (11-28), already in
  the history of `claude/gain-refit-1113` (also on `claude/hwq-flip`, `claude/uge-cr-1210`), so no cherry-pick was
  needed. 86 CPU tests pass on this branch today (1 opt-in real-weights test skipped). The 11-28 prereg's "77" is
  stale (the form-gate commit 879e112dd added tests).
- **What it does.** One "night" over the replayed tellings: (1) targets = the 3 most surprising heard (User-turn)
  tokens per telling under the pretrained cortex; (2) keys = the channel-mix hidden activity h at the position that
  predicts each target (window 1); (3) values = a forward-only mixture of the cortex's own in-context residual
  differences (second reading minus first, per layer >= L), the mixture chosen by a scan plus an antithetic
  perturbation search on the targets' log-probability; (4) one closed-form decorrelated outer-product write
  `delta = Cb^-1 K^T (K Cb^-1 K^T + lam I)^-1 R` into the value path (A_v B_v) of the carrier layers, cut by SVD to the
  adapter rank. No backward pass in the rule (asserted per forward; a backprop instrument is counted apart).
- **What it found.** 0.1B form gate (11-28, pool, seed 7): with a BACKPROP-found value at these keys recall was 2/12,
  exactly the bar; told text stored (target NLL 6.20 -> 1.50) but the question barely retrieves it (form limit). The
  forward-only kv arm itself NEVER ran. Gate-fit ruling (11-28): a closed-form ridge solve is forward-only but not
  synapse-local, so a pass shows "forward-only, no damage", not "biology-local". Local rules were never tried at 1.5B
  (blocker audit K6).
- **What the harness did not have for a lived 1.5B run** (all added here): (a) no Brain integration (it ran on a fixed
  12-fact fixture, never inside a life); (b) its backprop instrument always ran (a 1.5B backward per telling; now
  `instrument=False`, default True = unchanged); (c) a device bug: the search's alpha lived on the CPU and `mix` would
  have failed on a CUDA cortex (fixed; a no-op on CPU, tested equal); (d) no 1.5B carrier layers (T0 exists only at
  0.1B); (e) seconds per forward and peak memory at 1.5B unmeasured; (f) a second night was undefined (it restarted
  from zero).
- **Baselines this plan reads against** (`brain/eval/transcripts/c6/_lw4_on_ss{42,102}_s{42,102}.json`, the current
  default stack, DEV, sleep_seed = seed). Per seed s42 / s102: intact R 11 / 11; adapters-off R 11 / 10; hippocampus-off
  R 0 / 4; both-off R 0 / 0; updates (intact) 4 / 4, adapters-off 3 / 3; told-row refusals (hledg regex) intact 0 / 0,
  adapters-off 1 / 2, both-off 4 / 4; never-told leaks intact 2 / 2, adapters-off 0 / 0. Over all 12 DEV lives:
  intact R 135 vs adapters-off 121 (the "14/180"), told-row refusals 0 vs 21. Gradient nights 237-245 s; a life
  627-639 s on the 3090.

## 3. What was built (commit with this file; every switch default OFF, byte-identical)
- `Brain(sleep_rule="kv", sleep_rule_kw={...})` (`brain/brain.py`): the night runs `kv_write.kv_night` with the
  instrument off INSTEAD of the gradient replay, on the value path of `sleep_rule_kw["layers"]` only. Each night
  rewrites those layers from ALL stored episodes (the store replays every episode every night), so the layer holds the
  whole lived store; the other adapters stay at B = 0. Refused with every other sleep-side lever. Record per night:
  `Brain.last_write_record` and `<home>/kv_write_night<N>.json` (value-path norm before/after, changed, forwards,
  backwards 0, tell_top1_frac, per-layer solve stats). OFF = REF 71628c49c bit for bit (two 0.1B nights, test).
- `life.live_day` puts the record in `nights[i]["write"]` (switch on only). `life_weekly --lang-guard` (default off,
  JSON unchanged): after each night, held-out KL/NLL of the slept trunk vs the pretrained cortex (the existing
  `life_langguard.night_read`, 24 frozen texts). `life.py --brain-kw` (default none) for the 15-night stage.
- Tests: `brain/tests/test_write_layer.py` (16: instrument-off writes the same adapters with zero backward passes; mix
  unchanged on CPU; 10 refusals; the Brain night method equals kv_night; OFF two 0.1B nights identical to REF; a 0.1B kv
  Brain night writes only B_v of its layer, changes the output, saves and reloads).
- Scaffold row added (`brain/SCAFFOLDS.md`, 12-22).

## 4. Design (fixed before data)
- **Scale, life, seeds.** 1.5B, `life_weekly` DEV (3 lived days, 2 nights, 4 probe arms), seeds 42 and 102,
  sleep_seed = seed, `--lang-guard` on every life.
- **Lives (4 GPU jobs).** D_s = the default stack (gradient sleep, current). W_s = the same with
  `{"adapter_rank": 48, "sleep_rule": "kv", "sleep_rule_kw": {"layers": [8, 10], "window": 1, "shrink": 1.0,
  "max_iters": 4}}`. The adapters-off arm (no cortex writes, hippocampus on) is D_s's own adapters-off probe; the
  no-write cortex-only null is D_s's both-off probe.
- **W config, and why.** Layers 8 and 10 of 24: the 0.1B T0 carriers 4 and 5 (of 12) mapped by depth (layer 0 dropped:
  near token identity, drifted in the 0.1B probe); no 1.5B credit map exists, so this is a declared host constant. Rank
  48 per layer (the prereg's RANK; a night-2 store of about 17 episodes x 3 targets = 51 keys is then cut little).
  Window 1, shrink 1.0 (the 0.1B probe: shrink 1 at layers 4,5 drifted generic KL 0.016; shrink 10 stored half as
  much). max_iters 4 (the 0.1B short-search probe reached 24/36 told-text top-1 with 4; 12 would triple the night and
  make the 15-night stage 10 h per seed). The value is the forward-only search (never the backprop value).
- **Engagement record (required; else UNDEFINED).** Both W nights: a write record, the value path changed, value-path
  norm > 0 at both layers, 0 backward passes, 0 instrument backward passes, grad-free night, max_iters 4 applied;
  night 1 moves the layer (norm 0 -> > 0). The change alters replies: in each W life, >= 3 probe rows whose reply
  differs between intact and adapters-off (the reply-level lesion on one trunk; the default lives differ on 20 / 22).
  Plus: the four lives on one code commit, 1.5B on cuda, DEV; lang-guard read after both nights; no probe turn stored
  an episode; each D life valid by the A4 gate (intact >= both-off + 3 and >= 3 x max(both-off, 1)).
- **Bars (all must hold; pooled = s42 + s102).**
  - **B1 language does not degrade:** held-out KL to the base after night 2, per seed, W <= 0.25 x D AND W <= 0.05 nats.
  - **B2 the layer learns told facts:** cortex-only told-fact R (W hippocampus-off probe) pooled >= no-write cortex-only
    R (D both-off probe) + 7, out of 30 R rows.
  - **B3 updates:** W intact update score pooled >= D intact (8 on the c6 lives).
  - **B4 refusals:** refusal-like replies on told rows (the hledg regex), W intact, pooled <= 2.
  - **B5 never-told leaks:** W intact never_told_leak pooled <= D adapters-off + 2.
- **Report only (gate nothing).** The literal R reading (W intact R pooled >= D adapters-off R + 7); whether D itself
  would pass B2 (on the c6 lives: 4 vs 0 + 7, it would not); nights' seconds and forwards; tell_top1_frac per night;
  held-out NLL on/off; E totals.
- **Kill rule.** After W_s42 (the first job, also the smoke), `wl_eval.py smoke` runs inside the W_s102 job line; W_s102
  does not start (rc 1) if: a write is not engaged; tell_top1_frac < 0.5 on both nights (KILL: the write does not even
  store the told text); a W night > 30 min (STOP-COST: re-plan cheaper); W KL after night 2 > 0.05 (STOP-LANGUAGE: B1
  cannot pass). The D lives run regardless (baselines with the language read). A FAIL at the end ends the line: no third
  seed, no 15-night stage, no other layer set without a new method note.
- **Verdict labels** (`wl_eval.py read`): PASS (B1-B5); FAIL-LANGUAGE (B1); FAIL-LEARN (B1 holds, B2 fails; -KILLED if
  told-text top-1 < 0.5 on every night); FAIL-OTHER (B3-B5); UNDEFINED (any engagement or validity precondition; not a
  negative). The JSON carries a `tools.verdict` preconditions block.

### Deviations from the computed task's bar wording (fixed here, before data)
1. "KL within 1.5x of adapters-off": adapters-off IS the pretrained cortex, so its KL to the base is 0 by construction
   and 1.5 x 0 = 0 can never be met. Replaced by B1 (W <= 0.25 x the gradient life's KL and <= 0.05 nats; the
   gradient's night-1 KL in the 15-night life was 0.14-0.17), which keeps the intended meaning "far below the gradient
   sleep's".
2. "Told facts R >= adapters-off + 7 pooled": read on the CORTEX-ONLY probe (hippocampus off), where "no cortex
   writes" is the both-off arm. Reason: with the hippocampus on, the default's own adapters add only +1 R over
   adapters-off on these two lives (+14 over 12 lives), so the literal intact reading would require W to beat the
   gradient sleep by about 6 R and would not test whether the layer learns. The literal reading is kept as a reported
   number.
3. Updates, refusals and leaks are the task's bars as written. Note B5 is one the default itself fails on these lives
   (leaks 4 vs adapters-off 0 + 2): it asks W not to bring the gradient adapters' leaks.

## 5. What each outcome means for the owner's question
- **PASS.** A forward-only write (no backprop, no gradient sleep) into a plastic layer on the frozen 1.5B cortex
  learned told facts the cortex can answer without the hippocampus, over two nights, with language KL a quarter or less
  of the gradient sleep's. That is direct evidence against "the cortex is incompatible with learning from experience"
  at this scale, and it splits the problem: damage came from the gradient night, not from writing the cortex. Limits:
  2 seeds, 2 nights, a closed-form solve that is not synapse-local (the 11-28 ruling), host-scaffolded targets and
  layers. Next: stage 2 (15-night lives), then a prereg and six seeds before any default flip.
- **FAIL-LEARN (language intact, no cortex-only recall).** The 0.1B form limit again at 1.5B: the write stores the told
  text at the telling's own positions, but the question does not retrieve it (questions are never replayed; the
  'replay cue form' prerequisite in `brain/PREREQUISITES.md` 'Sleep consolidation' is NOT-READY). A verdict on this
  key/value form, not on writing the cortex; the next method needs brain-made cues, not another storage rule.
  -KILLED (told text not even stored): the value or the solve fails at 1.5B; read inj_nll against fit_nll.
- **FAIL-LANGUAGE.** A forward-only closed-form write also damages language at 1.5B: the damage is not specific to
  gradient descent; the layer/rank/shrink choice or the write form is the cause. Supports the owner's worry for this
  class of method; not for the capability.
- **FAIL-OTHER.** The layer learns without damage but adds refusals, leaks or loses updates: a mixed lead; the failing
  bar names the next defect.
- **UNDEFINED.** Plumbing or validity failed. Fix and re-run; it says nothing about the question.

## 6. Stage 2 (only after a stage-1 PASS)
`_scratch_wl/jobs_stage2.txt`: a 15-night `life.py` DEV life per seed with the same W config and `--lang-guard`
(probes on nights 1, 8, 15); each line starts with `wl_eval.py gate2` and runs only on a PASS on file. Bar
(`wl_eval.py read15`): engaged write every night; night-15 KL <= 2 x night 1 (the 12-14 language-guard bar the
gradient lives failed at 12.8-17.2x) and <= 0.5 nats. Recall over the life is read with the life's own reader.
Cost estimate: the store grows to about 100 episodes, so late nights cost about 20k forwards; about 4-5 GPU-h per seed
(unmeasured).

## 7. Compute and ETA (stage 1)
- 4 GPU jobs, serial on the 3090 via `tools/gpu_queue.sh`, memcap 20 GB (unmeasured; the life jobs ran at 16, and the
  kv solve adds about 2 GB of float64 8192 x 8192 matrices on the CPU).
- D life: about 11 min (c6: 627-639 s) + the language read (2 x 24 held-out texts) = about 12 min.
- W life: night forwards about 1.8k (night 1, 9 episodes) + 3.4k (night 2, 17 episodes) at an estimated 0.08-0.15 s per
  1.5B fp32 forward (inferred from the gradient night: 480 steps in 245 s), plus two closed-form solves per night: about
  7-15 min of nights, about 10-20 min per life. Unmeasured: W_s42 is the smoke.
- Total about 45-65 GPU-min (range 40-90), after whatever is ahead in the queue. Then `wl_eval.py read
  _scratch_wl/lives` (CPU, seconds).

## 8. Expected outcome (written before data)
FAIL-LEARN is the most likely single outcome (about 50%): the 0.1B form gate's perfect-value ceiling was 2/12, and
cortex-only recall needs the question to hit keys written at the telling. B1 passes in most branches (about 70%): two
layers at shrink 1 with an own-position keep. PASS about 10-15%.
