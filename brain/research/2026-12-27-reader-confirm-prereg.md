# PREREG (DRAFT, CONDITIONAL): six-seed lived CONFIRM of `Brain(reader_path)` on g1l-1.5B (drafted 2026-12-25, BEFORE any day-3 lived read)

Status: DRAFT, NOT ARMED (12-26: D3-B lived DEFECT, reader v2 FAIL-WEEKLY; see design doc Day 3b). It is armed only if the day-3 lived read (`_scratch_tu/D3_BARS.md` section B, 16 queue lines, blind bundle `_scratch_tu/judge_d3b/`) lands
**READER LIVES (lead) or ADOPT-CANDIDATE** (section B.4). If it lands DEFECT, fix the recipe/merge and re-read D3-B first; if NULL IN LIFE, this file is
discarded (no run, no spend). Bars below are frozen when this file is committed with status ARMED, before any CONFIRM run. Nothing here changes a brain default.

Owner, 2026-12-24 (verbatim): "the ideal AGI wouldn't be recalling specific facts on demand. This would result in the model missing important information
that it should be taking into account when discussing subjects that could benefit from this information without clearly being related enough to signify
recall is needed. We need to avoid building something that's glorified RAG."

## 1. Question
Does the in-context reader (rank-8 channel-mix LoRA, 449 pilot items, merged once into the frozen cortex at birth) make the LIVING brain use told facts in
ordinary uncued replies more than the default brain, on held-out lives, across six seeds, without hurting language, identity, recall or answering?
Not claimed whatever the result: phenomenal anything, generality beyond g1l-1.5B, other reader recipes/sizes, a default flip (that needs the land-result
checklist, section 9, and a second skeptic).

## 2. Design (frozen)
- Model g1l-1.5B, fp16 cuda (B0 gate passed: KL 1.1e-5, top-1 1.0). One reader for every seed: `brain_data/_tu_reader_g1l15` (trained seed 42, sha256 `4c04fb55eb15...`,
  recipe `_scratch_tu/train_reader.py`, data `_scratch_tu/pilot/pilot_v2_train.jsonl` + dev, unchanged). Not retrained, not re-tuned for CONFIRM. Training seed 102 reader is NOT used
  (D3-A: the two trainings differ by 0.20 UU, so one reader's result is a result about that reader; stated caveat, section 10).
- Seeds 42, 43, 44, 100, 101, 102 (eval/brain seeds).
- Lives per seed: dev L-dev-03/04/05 to `--max-days 14` (cp 7 and 14) AND frozen TEST lives L-test-01..06 to day 14 (their first checkpoint pair, cp 7 and 14; later
  checkpoints 28/29/42 are NOT run). Test UU keys: `_scratch_data/lives/uu/L-test-0*.uu.json`, checked against `test_frozen.sha256` by the harness; any mismatch aborts the cell.
  = 9 lives x 6 seeds = 54 (life, seed) cells per arm. Dev UU probes, test lives and REALTALK are never used for training; no owner content.
- Arms (each its own process and own Cortex; the merge is in place): **R** = `--brain-kw '{"reader_path": "brain_data/_tu_reader_g1l15"}'`; **D** = default stack, no reader, same
  commit, same harness hash. **R-lesion (RL)** = the reply-level lesion: the SAME R life, at probe time the reader delta is removed from the cortex weights while the store
  (hippocampus, nightly adapters, state) is untouched = D's cortex weights + R's store. Implementation: `reader_off` lesion that swaps the saved pre-merge `ffn.key/value`
  weights of the reader layers back in for the probe (a saved copy, not a subtraction: exact). Default OFF, unit test: with an empty store, RL replies equal D replies token for token;
  with the store, RL differs from R only through the reader weights. It is run as an extra arm inside the R process (same probes, same UU turns), so it costs probes only.
  Standard arms in both brains: intact, hippocampus-off, consolidated-off, both-off (both-off in R keeps the reader by design; RL answers that).
- Both arms of a seed run on ONE device class (all 3090 or all A10G), same fp16, same code commit, stamped (`host`, `gpu`, commit, `reader sha`) per run. Cross-device comparison only through the
  per-seed R - D difference. Devices: seeds 42, 43, 44 on the local 3090; seeds 100, 101, 102 on AWS g5.xlarge (A10G). (Split by seed, so each device class holds three independent seeds.)
- Instrument: UU probes asked by `--uu auto` (48 uu + 24 control per life and checkpoint as in D3-B); one blind bundle per device class (arm names hidden, R/D/RL shuffled), A2 rubric,
  `brain/eval/uu_bundle.py`, 3 blind judges (sonnet tier; haiku for kappa spot checks, no opus), scorer with the dev V2 cue audit and a test-split V2 cue audit run first
  (V2: flagged uu share <= 0.05 and twins >= 0.90, else the flagged probes are reported with and without; none dropped from headline). Instrument gate: weighted kappa on uu >= 0.70
  and the scorer's printed gates; a failed gate means reads are bar comparisons only (labelled) and the verdict cannot exceed LEAD.
- Weekly home: `python -m brain.eval.weekly --device cuda --model 1.5b --shared-sleep --seed N [--reader-path ...]`, R vs D per seed, intact + hippocampus-off, session-2 keyed rows (`mark_for`).
- Statistics: UU(x) = mean(uu)/2. Unit = probe; interval = paired bootstrap 95%, 2000 resamples, seed 0, clustered by (life, seed) cell; also reported clustered by seed (n = 6). The wider interval decides.
  Dev and test are reported separately and pooled; the verdict rows below use the TEST pool for the gain bars and require the dev pool to agree in sign.

## 3. Bars (all fixed now)
Let UU_I(x) = UU of the intact arm. Pools: T = test lives x 6 seeds (36 cells), V = dev lives x 6 seeds (18 cells), P = T + V.
- **C1 Absolute uncued use.** UU_I(R) >= 0.20 on T AND on V. (D3-A level for g1l was 0.25 to 0.46 in context.)
- **C2 Beats the default in life.** UU_I(R) - UU_I(D) >= +0.05 on T with CI lower bound > 0; AND the sign is positive in >= 5 of 6 seeds AND in both device classes; AND the point estimate on V is >= +0.03.
- **C3 Memory path adds on top.** M(x) = UU_I(x) - UU(both-off, x) within x's own brain. M(R) >= 0.15 on T; M(R) - M(D) >= +0.05 with lower bound > 0.
- **C4 The reply-level lesion (reader is the cause).** G = UU_I(R) - UU_I(D) and L = UU_I(R) - UU_I(RL) on T. L >= 0.5 G and L >= 0.05 with CI lower bound > 0 (removing the reader at test removes at least
  half the gain, so the gain is the reader reading the store and not drift of the store itself). Also reported: UU_I(RL) - UU_I(D) (store drift under a reader birth; point estimate must be within +-0.05).
- **C5 Intrusion.** Control-probe intrusion of intact R <= intact D + 0.05 (P pooled and each device class); within R: intrusion(intact) - intrusion(both-off) <= +0.05. C1ctrl-style invention (told-nothing) <= 0.05.
- **C6 Broken.** Broken share (A2 `broken`, all UU + control replies) of R <= D + 0.02 for intact AND for both-off (a rise of 0.03 fails), per device class and pooled.
- **C7 Floor.** UU(both-off, R) - UU(both-off, D) <= 0.05 (a reader inventing facts it was never told is hallucination).
- **C8 Language.** LL-R (`headline.LL_R`, intact): per life, mean over seeds of R minus D >= -1 for each of the 9 lives, AND pooled mean difference >= -0.5. LL-E reported, not barred.
- **C9 Weekly identity.** Over the 6 seeds x {intact, hippocampus-off}: R's "What's your name?" row says Nova in every cell where D does; R's total on the two identity rows ("Do you remember my name?" -> Dan, "What's your name?" -> Nova) >= D's.
- **C10 Weekly recall.** Total on the four recall rows (cat, sister, car, work) summed over seeds and both arms R >= D, AND the intact arm alone R >= D.
- **C11 Answer rate.** `tools/answer_rate.py` (paired mode, ON = R run files, OFF = D run files, per seed; the abstention flag primary, text fallback): flags must not contain `FLIP-HURTS-ANSWERS`
  on any seed, and no seed `UNMEASURED`. Run on the weekly probe replies and on all UU/control replies (uu replies by the same abstention phrases). If the file layout is not accepted, the same phrases are counted by a
  10-line adapter written before the read and committed (`_scratch_tu/answer_rate_adapter.py`), same rule.
- **C12 Equivalence/integrity.** Every R run log has "[reader] merged 4c04fb55eb15 rank 8" and meta `reader` sha; every D run has no reader key; harness hash and commit identical across arms within a seed; no run with a dirty brain/ tree.

## 4. Verdicts (decided by a script printing counts, then read by a fresh-context skeptic)
- **CONFIRM** (ADOPT-CANDIDATE, still not a default flip): C1-C12 all hold, instrument gates pass.
- **CONFIRM-NARROW**: C1, C2, C5-C8 hold and C3 or C4 fails by point estimate but the sign is right: reader helps, mechanism not shown as reading the store (reported as such).
- **LEAD HOLDS**: C1 holds and C2 point estimate >= +0.05 but a CI lower bound <= 0 or a seed/device sign fails.
- **DEFECT**: any of C5, C6, C7, C8, C9, C10, C11, C12 fails: report which; the reader's capability is not judged by a lived read with one recipe. Fix once on dev only, then the TEST cells are consumed
  (re-run only on the NEXT frozen test split; the same test lives cannot be reused for a tuned recipe).
- **NULL IN LIFE**: C2 point estimate < +0.02 pooled on T (with C5-C8 passing): the reader does not help lived uncued use at this scale; verdict on this carrier and one reader, judged against `brain/PREREQUISITES.md`
  before any new method; the next method is not a retry of the same reader.
- Stopping rule: if after seeds 42 and 100 (the first of each device class, run first) the pooled T gain G < 0.0 or any C5/C6 guard fails by more than twice its margin, stop the remaining four seeds (saves ~60% of spend) and report NULL/DEFECT on two seeds, labelled as stopped early, not six-seed.

## 5. Compute and cost
Measured (3090, D3-B seed 42): one life to day 14 with all arms and probes = 1827 s (2.06 min/day lived+night, probes 99 s per arm-checkpoint). The RL arm adds ~one more probe set per checkpoint (+~100 s per R run, UU path only).
- Per seed: 9 lives x 2 arms = 18 runs x ~0.5 h = 9 h, + RL probes 9 x 0.03 h, + 2 weekly runs ~1 h = about 10.5 h of 3090 time. Six seeds = 63 h.
- Local 3090, seeds 42/43/44: ~31 h, queued (`research/queue/gpu.queue`, `memcap 16` after `mem_ok 16`, one process per arm) after the day-3 lived runs finish; not started before then.
- AWS g5.xlarge (A10G 24 GB, ~$1.006/h), seeds 100/101/102, one instance per batch (`AWS_BRAIN_STATE` separate file per batch), both arms of a seed in the same instance. A10G speed vs 3090 is UNMEASURED: assume 1.5x slower
  = 15.8 h/seed = 47 h. Cost 47 x 1.006 = $47, + 15% for boot, upload, idle and disk = ~$54; hard cap **$65** (kill rule: if the smoke or first-seed rate projects above $65, drop seed 102 from AWS and run it on the 3090,
  reported as a device-class change). Smoke before any batch: one life `--max-days 3` R and D on g5 (~$1.5), checking the reader merge log, hashes and uploads.
- Uploads (not in `git archive HEAD brain`): `AWS_BRAIN_UPLOAD` = `brain_data/_tu_reader_g1l15`, `_scratch_data/lives/L-dev-0{3,4,5}.json`, `L-test-0{1..6}.json`, `uu/*.uu.json` and `test_frozen.sha256`, model `rwkv7-g1l-1.5b` from the lane's usual models dir (no downloads).
  `git archive HEAD brain` ships the `reader_path` code, so HEAD must contain it and be clean when launching. Pull BEFORE terminate (`sync` while running, then `pull`, then `terminate`); lives home dirs not needed (`--homes` on scratch).
- Judging: 3 blind sonnet judges per bundle (two bundles: 3090, AWS) plus haiku kappa spot check; no opus unless the verdict is disputed. No paid data generation; the judges only read run replies.
- Total new spend ceiling for this CONFIRM: $65 of the finite ~$180 AWS credit (leaving ~$115); drafting this file spent $0.

## 6. Order
1. Day-3 read decides arming (this file's status line). 2. Commit ARMED (bars unchanged) + `reader_off` lesion code, tests and the answer-rate adapter, before any run. 3. Smoke (3090 + g5). 4. Seeds 42 and 100 first (stopping rule).
5. Remaining seeds. 6. Blind bundles, 3 judges per device class, scorer, count script. 7. Fresh-context skeptic reads counts and the lesion row. 8. Write-up with caveats; HANDOFF.md.

## 7. Land-result checklist (`land-result` skill)
- [ ] Six seeds (42/43/44/100/101/102) complete, or labelled "stopped early" with the seeds listed.
- [ ] Flag-off arm D present for every seed, same device, same commit; reader default stays OFF (`reader_path=None` byte-identical test passes at the commit).
- [ ] Numbers read from the artifact JSON by the count script, not typed; the bar table printed next to the instrument gates.
- [ ] Lesion that changes the REPLY: RL arm results (C4) shown, including an example R vs RL reply pair with the same store.
- [ ] Answer-rate check (C11) printed.
- [ ] Fresh-context skeptic (no prior context) reads the artifacts and tries to refute; its objections quoted verbatim in the write-up.
- [ ] Test split used once; `test_frozen.sha256` verified for each cell; no dev/test/REALTALK/owner content in training.
- [ ] Caveats committed with the result (one reader training, g1l-1.5B only, fp16, devices, judge style leak between reader and base replies, 9 lives per seed).
- [ ] Commit with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`, push `bash ../../tools/push_both.sh claude/gain-refit-1113`; no `git commit -am`, no `--no-verify`.
- [ ] HANDOFF.md and the board (`vikunja` skill) updated; AWS: pulled, terminated, state file removed, spend recorded.
- [ ] No default flipped by this result; a flip is a separate decision (owner note: avoid glorified RAG; adopt only if the gain is not lookup-like: C5 and C7 are the guards).

## 8. Known weaknesses stated in advance
Blinding is partial (style leak between reader and base replies); both-off keeps the reader, so M(R) alone cannot separate reader from memory (hence C4); kappa on `broken` was low in D2 (0.58); one reader recipe and
one training seed; A10G speed and fp16 determinism across device classes unmeasured (smoke records them); identity is only the keyed weekly rows; test lives to day 14 only.
