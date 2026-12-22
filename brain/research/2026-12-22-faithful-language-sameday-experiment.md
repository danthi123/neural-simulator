# Same-day experiment design: can a brain-faithful learner learn language from experience? (2026-12-22)

**Status.** DESIGN only. Nothing has been built, run or committed. The GPU was not used; reads were CPU-only.
**Amended 2026-12-22, before any run (Amendment A at the end).** The CHECK fixes from the decision brief §5 are applied
there. Where Amendment A and §1-§9 differ, Amendment A wins. The fixed pass bar of §6 is unchanged except where A adds to it.
**Question (owner, 12-22).** If no language model keeps learning from experience, maybe the answer is a faithful brain
sim whose architecture is close enough to real brains that language develops from experience. Answer wanted TODAY.
**What this experiment decides.** On one 3090, does a learner that is local in time AND space (no backprop through time,
no backprop through layers, no weight transport) learn next-word prediction from a child-scale amount of text at a
useful fraction of what gradient training gets from the SAME network on the SAME tokens?

---

## 0. Why this is the decisive test, and why the record has not run it

- Every language result in the record that beat a fair trigram was trained by BPTT
  (`brain/research/2026-12-22-biology-track-functional-audit.md` §2; own-voice arc 08-08..09-19).
- Every local learner that ran lost to n-grams. It also ran at a size where the GRADIENT model would probably have lost
  too:
  - e-prop at 300 units, V=300, WikiText-2: 3.180 vs trigram 2.804 (`research/findings/2026-07-14-eprop-recurrent-synthesis-CONTROLS-REFUTED.md`)
  - the fixed reservoir at 300 units (`2026-07-11-SCALE-CAPSTONE-*.md`)
- There was no same-architecture gradient arm, so "the rule failed" and "the network was too small" were never told apart.
- `research/findings/2026-09-18-scaling-go-no-go-*.md` names exactly this: the local-rule path "was never re-run at
  scale". This design runs it, with a same-network BPTT ceiling and a fair trigram floor, at equal tokens.

**A record control was invalid, and that changes the reading of 07-14.** The 07-14 controls note found that
"sign-flipped credit gives the same gain". With a FIXED RANDOM feedback matrix B, the matrices -B and B are statistically
the same random matrix. Feedback alignment works for any random B, because the read-out aligns to whichever B it gets
(Lillicrap et al. 2016, Nat Commun). So a sign-flipped random B is NOT a broken-credit control. The valid broken-credit
control is to sign-flip a feedback path that TRACKS the read-out (Kolen-Pollack, below), which turns the update into an
anti-gradient. The 07-14 "not credit-driven" verdict should be re-read in that light. This doc does not change it
(UNKNOWN until re-run); it only flags it.

## 1. New code is unavoidable (one file, under 200 lines)

| existing runner | why it cannot be the test |
|---|---|
| `research/runners/_emerge_reservoir_lm_eprop_recurrent_derisk.py` / `_CONTROLS_derisk.py` | numpy on CPU, per-token Python loop, sentences of max 16 tokens, defaults V=300 and n=300. At n=1024 the n² eligibility over 3.7M tokens takes hours on CPU. Its `symmetric` arm is still one-step, so it has no BPTT ceiling. |
| `research/runners/_emerge_wkv_lm_derisk.py` | BPTT only (l.5 "torch autodiff-BPTT"). Different architecture (WKV/linattn), so it cannot provide the same-network ceiling. Its default corpus `data/corpus/tinystories_train.txt` is missing. |
| `research/runners/_gap_grounded_wkv_local_readout.py` | Local read-out over a BPTT-pretrained cortex. The embedding always loads from a BPTT checkpoint (runner l.109-111). Not from scratch. |
| `brain/experiments/local_sleep.py`, `local_rule_v*.py`, `three_factor_sleep.py`, `kv_write.py` | Adapter fact recall on pretrained RWKV-7. Not language from scratch. |

**New file:** `brain/experiments/faithful_lm_sameday.py`, on branch `claude/gain-refit-1113`, worktree
`/home/dant123/Projects/sim/_scratch/wt-mixday`. Estimated 170-190 lines of torch. If it goes over 200 lines, drop the
`eprop_rf` arm first.

The old track is frozen, so the file only IMPORTS from it and edits nothing there:
- `fit_interp_trigram` from `research/runners/_emerge_wkv_lm_derisk.py` l.356, the fair deleted-interpolation trigram
  with lambdas tuned on dev. It is the exact control that "killed the reservoir".
- The tokenizer regex `[a-z']+` (`_LC_WORD_RE`, l.161 of `_emerge_wkv_lm_derisk.py`; line ref corrected 12-22, see
  Amendment A).
- `Vocab` from `research/runners/_emerge_reservoir_lm_derisk.py` l.113.

## 2. Data (paths verified 12-22)

- **Corpus:** `/home/dant123/Projects/sim/data/corpus/tinystories.txt` (19,971,040 bytes, one line). Tokenized with the
  record's lowercase `[a-z']+` regex it gives **3,943,610 tokens**, with 10,256 types. The top 1,999 types cover 96.85% of
  tokens, so **V = 2000** (1,999 words + `<unk>`), matching the 09-01 token-supply runs.
  - TinyStories (Eldan & Li 2023, arXiv:2305.07759) is simple synthetic children's prose, NOT child-directed speech.
  - No CHILDES/BabyLM data is on disk. BabyLM (Warstadt et al. 2023, CoNLL) would need a download, which needs owner
    permission. Not needed today.
- **Split.** Contiguous, fixed, identical for every arm and seed:
  - train = tokens [0, 3,700,000)
  - dev = [3,700,000, 3,740,000), used for the trigram lambdas and the lr sweep only
  - test = [3,740,000, 3,943,610), 203,610 tokens
- **Experience budget.** 3.7M words is about 4 months of a child's input at the ~10^6 words/month upper bound
  (Frank 2023, Trends Cogn Sci).
- **Presentation.** ONE pass, online, in corpus order. No epochs, because a child hears each sentence once.

## 3. Network (identical in every neural arm)

A single recurrent cortex layer of leaky rate units plus a linear read-out. This is the same unit equation as the
record's `RateReservoir` (eprop runner l.48-62), at 3.4× the units.

```
u_t = W_rec h_{t-1} + E[:, x_t] + b                 (E = input synapses, n x V; one-hot word input)
h_t = (1 - a) * h_{t-1} + a * tanh(u_t)             (a: per-unit leak, FIXED, log-uniform in [0.03, 0.6] = the
                                                     record's "hetero" leak spectrum, eprop runner --leak-spectrum)
p_t = softmax(W_out h_t + c)                        (predicts x_{t+1})
```

- n = 1024 units. Plastic synapses: W_rec 1.05M, E 2.05M, W_out 2.05M, about 5.1M in total.
- Init is the same for every arm of a seed:
  - W_rec ~ N(0, 1/n) rescaled to spectral radius 1.0
  - E ~ N(0, 1)
  - W_out = 0, c = log unigram
- **Scaffold (declared).** 64 parallel contiguous streams (the train split cut into 64 shards). Their updates are summed
  over a 64-token window and applied once per window. The same scaffold applies to every arm. It is a throughput device:
  one brain hearing 64 shards. It does not give any arm credit information it would not otherwise have.
- **Optimizer.** AdamW, the same for every arm. Adam's moments are per-synapse running statistics of that synapse's own
  update, so they are synapse-local. Grad-norm clip 1.0. Each arm gets its own lr and weight decay from the same-size dev
  grid (§5).

## 4. Arms

The only thing that varies across arms is the credit signal reaching E and W_rec. W_out always learns by the local
delta rule (delta x h), which is also exactly its gradient.

| arm | credit to E, W_rec | faithful? | role |
|---|---|---|---|
| **trigram** | — | — | FLOOR. `fit_interp_trigram` on train, lambdas on dev. Deterministic, computed once. |
| **bptt** | exact gradient, truncated BPTT over the 64-token window, state carried (detached) across windows | no | CEILING, same network, same tokens, same updates |
| **eprop_kp** (PRIMARY) | e-prop eligibility x learning signal L = B_kp delta. B_kp (n x V) is learned by Kolen-Pollack: it gets the same pre/post update as W_out^T plus the same weight decay, so it converges to W_out^T with no weight transport | YES: local in time (forward traces) and space (feedback synapses learn from their own pre/post) | the test |
| eprop_rf | same, with L = B delta and B fixed random | YES | secondary: plain feedback alignment |
| eprop_sym | same traces, with L = W_out^T delta | no (weight transport), but no BPTT | diagnostic: the cost of "no BPTT" alone |
| eprop_kp_flip | as eprop_kp, with L = -B_kp delta | — | BROKEN-CREDIT control. Must HURT. |
| fixed | L := 0; only W_out and c learn (echo-state reservoir) | YES | what read-out plasticity alone gives |

**e-prop eligibility.** Bellec et al. 2020, Nat Commun 11:3625, rate form, the standard e-prop approximation that drops
dh/dh through W_rec. ψ_t = a(1 - tanh(u_t)²).

```
e_rec[b,j,i] <- (1-a_j) e_rec[b,j,i] + ψ_t[b,j] h_{t-1}[b,i]          (64 x 1024 x 1024 fp32 = 268 MB)
e_in [b,j,v] <- (1-a_j) e_in [b,j,v] + ψ_t[b,j] [x_t[b] == v]        (64 x 1024 x 2000 fp32 = 524 MB)
dW_rec += sum_b L_t[b,j] e_rec[b,j,i]  ;  dE += sum_b L_t[b,j] e_in[b,j,v]   (delta = p_t - onehot(x_{t+1}))
```

**Mandatory CPU unit test before anything is queued (about 1 min).** Take n=8, V=12 and set W_rec=0 frozen. The only
temporal path is then the diagonal leak, which e-prop captures exactly. The eprop_sym update for E must match autograd
BPTT with cosine > 0.999. Then, with W_rec ≠ 0, log the cosine as information only. This is the record's own
`--grad-check` discipline (eprop runner l.404).

## 5. Protocol, schedule and GPU budget (≤ 4 GPU-h)

The ms/timestep figures are estimates. The smoke run measures the real ones; until then they are UNKNOWN.
- e-prop arms: one pass is ~57.8k timesteps of 64 streams; memory-bound trace updates at ~3-4 ms per timestep give
  ~3.5-4 min per arm-seed.
- bptt: ~1.5 min per arm-seed.
- fixed: ~1 min per arm-seed.
- Peak VRAM ~2-3 GB per process.

| clock | step | GPU-h (est.) |
|---|---|---|
| 10:30-11:00 | Write the file; CPU unit test; **trigram on CPU** (no GPU needed; cached to JSON, reused by every job) | 0 |
| ~11:00 | **smoke**: seed 7, 250k train tokens, all 6 neural arms. Measures ms/timestep, VRAM, NaN | 0.15 |
| ~11:10 | **dev sweep**: seed 7, 460k tokens. Each neural arm gets the SAME grid, lr ∈ {1e-3, 3e-3, 1e-2} x wd ∈ {0.01, 0.05}, scored on dev NLL only. eprop_kp_flip uses eprop_kp's pick. Picks are written to `dev.json` and read by later jobs (`--hp-from`) | 0.35 |
| ~11:35-12:50 | **stage 1**: seeds 42, 43, 44 x 6 arms, full pass | 1.2 |
| 12:50 | early-fail check (kill rule K3); enqueue stage 2 only if not FAIL | — |
| ~12:55-14:10 | **stage 2**: seeds 100, 101, 102 | 1.2 |
| ~14:10-14:50 | **stage 3, scale direction**: n=2048, arms bptt + eprop_kp, seeds 42 and 43. Runs even if stage 1 FAILED, because it answers "is it scale?" | 0.7 |
| 15:00-16:00 | analysis, fresh-context skeptic, verdict | 0 |

Total ≈ 3.6 GPU-h. **Budget kill.** If the smoke-projected total is over 4.0 h:
1. drop eprop_rf from stage 2;
2. then cut stage 3 to one seed;
3. never shrink n below 1024 for the main stages. Shrinking n recreates the 300-unit confound.

**Learning curve.** Every arm evaluates on the first 50k test tokens at 0.23M, 0.46M, 0.93M, 1.85M and 3.7M training
tokens (doublings), and on the full test split at the end. Scoring is per-token NLL in nats on held-out test, with 64
contiguous eval streams. The first 16 tokens of each eval stream are excluded for ALL arms, including the trigram.

## 6. Pre-registered pass bar (fixed before any run)

Definitions on the full test split at the end of the pass (3.7M tokens). NLL is in nats.
- G = NLL_trigram - NLL_bptt, the gradient's gain over the floor.
- F = NLL_trigram - NLL_eprop_kp.

**VALIDITY (else VOID, not FAIL).** G ≥ 0.15 nats as the 6-seed mean AND G ≥ 0.10 in every seed. If the same-network
gradient ceiling cannot clear the trigram, the test cannot say anything about the rule.

**PASS needs ALL of these, over the 6 seeds 42/43/44/100/101/102:**
1. F ≥ 0.5·G in ≥ 5/6 seeds, AND mean(F)/mean(G) ≥ 0.5.
2. F > 0 (eprop_kp beats the fair trigram) in 6/6 seeds.
3. Credit is real:
   - NLL_kp_flip - NLL_kp ≥ 0.05 in 6/6 seeds;
   - NLL_fixed - NLL_kp ≥ 0.05 in 6/6 seeds (recurrent and input plasticity add beyond the read-out).
4. Still rising. On the 50k curve subset, NLL_kp(1.85M) - NLL_kp(3.7M):
   - ≥ 0.02 nats as the 6-seed mean, AND
   - ≥ 0.5 x the same drop for bptt.

**FAIL** if F < 0.25·G in ≥ 5/6 seeds, OR F ≤ 0 in ≥ 4/6 seeds.
**PARTIAL** is anything between PASS and FAIL. It is a lead and does not flip the decision.

**Reported, not gating:**
- eprop_rf and eprop_sym ratios F/G;
- stage-3 ratio at n=2048 vs n=1024 (does the local/gradient ratio grow or shrink with size?);
- greedy samples from each arm (40 tokens, 3 prompts) for a human read.

## 7. Kill rules

- **K0 (unit test).** The CPU W_rec=0 cosine is < 0.999. Nothing is queued; fix the eligibility code. This is the only
  allowed fix loop.
- **K1 (smoke).** NaN/inf in any arm, or VRAM > 8 GB, or projected total > 4 GPU-h after the budget cuts in §5. Stop and
  re-plan.
- **K2 (ceiling).** Stage-1 bptt has G < 0.10 on 2 of 3 seeds. Stop: VOID. Do not tune the ceiling arm into validity.
  The fallback is to re-run at 2 passes over the data (7.4M token presentations), and only if the clock allows a verdict
  by 16:00.
- **K3 (early FAIL).** After stage 1, F < 0.25·G on all 3 seeds. Call FAIL on 3 seeds, labelled PROVISIONAL (6 seeds are
  needed for the generalization claim). Skip stage 2 and still run stage 3. This follows the owner's 11-28 rule: stop
  runs predicted to fail.
- **K4 (clock).** At 15:30 whatever is complete is scored. A verdict on fewer than 6 seeds is labelled provisional.

## 8. What PASS / FAIL means for the owner's decision

- **PASS.**
  - Meaning: at child-scale input (about 4 months of words), a fully local learner with no backprop through time or
    layers and no weight transport gets ≥ half of what gradient training extracts from the same 1024-unit cortex, and it
    is still improving.
  - It does NOT mean conversation. TinyStories next-word prediction is far below conversation, and the network is one
    layer.
  - What it changes: "no learning rule exists" (one of the two missing pieces in the 12-22 answer) becomes false at this
    scale. A faithful-learner track becomes a real research track.
  - Next step: the stage-3 size curve plus a second layer with Kolen-Pollack credit across layers.
  - It still does not justify dropping the pretrained cortex today. The scale gap (about 4 orders of magnitude to one
    hemisphere) is untouched.
- **FAIL, with eprop_sym also failing.** Forward eligibility cannot carry credit through dense recurrence at this scale.
  The missing piece is temporal credit itself, not feedback. Per CLAUDE.md, the verdict is on e-prop and KP, not on the
  capability. The next try must be a NEW method class (owner 11-28: novel mechanisms, not known techniques). Decision:
  stay on the middle path, with the pretrained cortex as "evolution and childhood" plus biological learning after birth
  (`docs/plans/2026-11-02-pivot-functional-digital-brain-DECISION.md` l.8).
- **FAIL, with eprop_sym passing.** No-BPTT is affordable and the feedback path is the gap. That is a narrower, concrete
  target: better local feedback learning. The decision is the same as above for today.
- **Stage 3 (reported either way).** If the n=2048 ratio is clearly higher than the n=1024 ratio, the failure is at least
  partly scale, and the 3090 cannot settle it. If it is flat or lower, more units will not rescue the rule.
- **VOID.** UNKNOWN. The ceiling was too weak at this size and token budget. Nothing changes.

Any positive result goes through `land-result` before it is claimed: 6 seeds, the flag-off arm (= fixed), numbers read
from the artifact, and a fresh-context skeptic.

## 9. Exact commands

**CPU steps, not queued.** They are nice'd, and the trigram is cached so no GPU job recomputes it.

```bash
cd /home/dant123/Projects/sim/_scratch/wt-mixday && nice -n 15 bash /home/dant123/Projects/sim/tools/memcap.sh 8 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.faithful_lm_sameday --unit-test --device cpu
cd /home/dant123/Projects/sim/_scratch/wt-mixday && nice -n 15 bash /home/dant123/Projects/sim/tools/memcap.sh 8 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.faithful_lm_sameday --trigram-only --corpus /home/dant123/Projects/sim/data/corpus/tinystories.txt --vocab 2000 --out _scratch/faithful_lm/trigram.json
```

**GPU queue: smoke, dev sweep, stage 1.** Enqueue these now, after the unit test passes.

```bash
bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash /home/dant123/Projects/sim/tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.faithful_lm_sameday --device cuda --corpus /home/dant123/Projects/sim/data/corpus/tinystories.txt --vocab 2000 --n 1024 --seeds 7 --train-tokens 250000 --arms bptt eprop_kp eprop_rf eprop_sym eprop_kp_flip fixed --trigram _scratch/faithful_lm/trigram.json --out _scratch/faithful_lm/smoke.json'
bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash /home/dant123/Projects/sim/tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.faithful_lm_sameday --device cuda --corpus /home/dant123/Projects/sim/data/corpus/tinystories.txt --vocab 2000 --n 1024 --seeds 7 --train-tokens 460000 --arms bptt eprop_kp eprop_rf eprop_sym fixed --sweep-lr 1e-3 3e-3 1e-2 --sweep-wd 0.01 0.05 --score-on dev --trigram _scratch/faithful_lm/trigram.json --out _scratch/faithful_lm/dev.json'
bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash /home/dant123/Projects/sim/tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.faithful_lm_sameday --device cuda --corpus /home/dant123/Projects/sim/data/corpus/tinystories.txt --vocab 2000 --n 1024 --seeds 42 43 44 --train-tokens 3700000 --arms bptt eprop_kp eprop_rf eprop_sym eprop_kp_flip fixed --hp-from _scratch/faithful_lm/dev.json --trigram _scratch/faithful_lm/trigram.json --out _scratch/faithful_lm/stage1.json'
```

**Stage 2.** Enqueue at about 12:50, only if K3 did not fire.

```bash
bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash /home/dant123/Projects/sim/tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.faithful_lm_sameday --device cuda --corpus /home/dant123/Projects/sim/data/corpus/tinystories.txt --vocab 2000 --n 1024 --seeds 100 101 102 --train-tokens 3700000 --arms bptt eprop_kp eprop_rf eprop_sym eprop_kp_flip fixed --hp-from _scratch/faithful_lm/dev.json --trigram _scratch/faithful_lm/trigram.json --out _scratch/faithful_lm/stage2.json'
```

**Stage 3.** Runs regardless of the stage-1 outcome. The hyperparameters are the n=1024 picks, which is a stated
limitation.

```bash
bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash /home/dant123/Projects/sim/tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.faithful_lm_sameday --device cuda --corpus /home/dant123/Projects/sim/data/corpus/tinystories.txt --vocab 2000 --n 2048 --seeds 42 43 --train-tokens 3700000 --arms bptt eprop_kp --hp-from _scratch/faithful_lm/dev.json --trigram _scratch/faithful_lm/trigram.json --out _scratch/faithful_lm/stage3_n2048.json'
```

## 10. Risks and UNKNOWNs (stated before the run)

- **The GPU is occupied.** At design time (12-22) the queue was running
  `QWEN_HANDOVER_2026-12-20 ... gpu_tests/step0_v2.py --model 1.5b --seed 7` (pid 81626, 20.2 GB, started 07:19). VRAM
  free was 1,278 MiB against the queue's 3,000 MiB minimum. These jobs will WAIT until it ends. If it is still running at
  ~10:50, whether to pause it (`gpu_queue.sh pause --now` kills and re-queues it) is the owner's call; this design does
  not do it. If the start slips past ~12:00, the 16:00 verdict comes from stage 1 only and is labelled provisional.
- **All timings are UNKNOWN until the smoke run.** n=2048 multiplies the e-prop trace memory 4× (about 3.2 GB of
  traces) and the time per step roughly 4×.
- **Faithfulness limits, declared:**
  - rate units, not spikes; the record found KP aligns on spikes too, cos 0.99 (`2026-08-11-gap4-onspikes-KP-*.md`);
  - one recurrent layer;
  - Adam per-synapse statistics;
  - the 64-stream batching;
  - TinyStories is synthetic text, not speech heard by a child.
  A PASS here is necessary, not sufficient, for "a faithful brain can learn language".
- **The ceiling may not clear the trigram.** It is UNKNOWN whether a plain leaky-tanh RNN at n=1024 with one pass of
  3.7M tokens clears the interpolated trigram by 0.15 nats on TinyStories. TinyStories is repetitive, so n-grams are
  strong. That is why VOID is a separate outcome and why K2 exists.
- **The equal-updates scaffold.** e-prop applies its summed update once per 64-token window, exactly as BPTT does. Purely
  online per-step e-prop is more faithful but adds a second variable. It is UNTESTED here.

---

## Amendment A (2026-12-22, written BEFORE any run; applies the CHECK fixes of the decision brief §5)

Nothing below loosens §6. A1 adds an arm and A2 tightens criterion 3. The thresholds stay fixed: F ≥ 0.5·G on 5/6 seeds
and on the mean; F > 0 on 6/6; each control ≥ 0.05 nats worse on 6/6; VOID if G < 0.15 mean or < 0.10 in any seed.

**A1. Norm-matched random-signal arm `eprop_rand` (CHECK fix 1).** This is the same as eprop_kp, including B_kp learning
by Kolen-Pollack. The only change is the learning signal. At every timestep and in every stream, L_t is replaced by
Gaussian noise rescaled to the exact L2 norm of that arm's own KP signal B_kp·δ_t at that (stream, timestep). The noise
generator is seeded per seed. So eprop_rand moves E, W_rec and b with the same signal magnitude, the same traces and
the same optimizer as eprop_kp, but carries no credit. It uses eprop_kp's lr/wd pick (as eprop_kp_flip does).
- Criterion 3 of §6 becomes: NLL_c - NLL_kp ≥ 0.05 in 6/6 seeds for each control c ∈ {eprop_kp_flip, fixed, eprop_rand}.

**A2. Stability check, so that "credit is real" cannot be faked by divergence (CHECK fix 1).** Every arm is scored on
the full test split at all five curve points (0.23M, 0.46M, 0.93M, 1.85M, 3.7M training tokens), not only at the end.
- For each control c, criterion 3 uses NLL_c^best = the MINIMUM finite full-test NLL over c's five curve points, not
  its final NLL. A control that diverged (or went NaN) late is therefore judged at its best state, never at its blown-up
  state. A control with no finite curve point fails criterion 3; the bar cannot be met against a control that never ran.
- eprop_kp itself must be stable: its final NLL is finite and ≤ its own best curve point + 0.02 nats, on 6/6 seeds.
  This is added to criterion 3.
- Every arm reports a `diverged` flag: any non-finite training loss, or final NLL > best curve point + 0.05.

**A3. Unit test (CHECK fix 2), replacing the §4 test.** n=8, V=12, float64. W_out is random and NON-ZERO (at W_out = 0
the learning signal is zero and the cosine is undefined). With W_rec = 0, the eprop_sym update must match autograd
BPTT with cosine > 0.999 for BOTH E and W_rec (and b), over one window and over two windows with the trace carried
across them. With W_rec ≠ 0, the cosine is logged as information only. K0 applies to the W_rec = 0 cosines.

**A4. Fallback reading when the exact-feedback arm also fails (CHECK fix 3).** If eprop_sym also fails the bar, or does
worse than fixed, the reading is "e-prop's temporal approximation (dropping dh/dh through W_rec) fails at this
scale". It is NOT a feedback-learning problem, and KP is not judged by that run. This refines the first FAIL bullet of
§8. If eprop_sym passes and eprop_kp fails, the feedback path is the gap (as in §8).

**A5. How the trigram is fed (CHECK fix 4).** `fit_interp_trigram` takes a list of "sentences".
- Train: the SAME 64 contiguous train shards the neural arms read, one "sentence" per shard. Only the 2×64 cross-shard
  trigrams are lost, out of 3.7M.
- Lambdas: tuned on the dev split as one contiguous sequence.
- Unigram: the record's add-1 unigram, inside the interpolation. The interpolation also has a uniform floor l0/V. This
  is the record's fair control, unchanged.
- Test scoring: the SAME 64 contiguous eval streams as the neural arms. The target at stream position t is scored for
  t ≥ 16, with context (t-2, t-1) from the stream itself, so the trigram never lacks context.
- Neural arms score the same targets, after reading positions 0..t-1 from a zero state.

**A6. Sparse input traces (CHECK fix 6).** The input is one-hot. Within a window the synapses are fixed, and the update is
applied once per window (§3). So the summed e-prop update can be reorganised EXACTLY:

```
e_t = d·e_{t-1} + ψ_t·pre_t,  d = 1-a          (the forward trace of §4, unchanged)
Σ_t L_t·e_t = (d·R_0)·e_carried + Σ_s ψ_s·R_s·pre_s,   R_s = L_s + d·R_{s+1}   (R over the current window only)
e_end = d^T·e_carried + Σ_s d^(T-1-s)·ψ_s·pre_s
```

- For E, pre_s is one-hot. The second term is a scatter-add into one column per (stream, timestep), not a dense
  64×1024×2000 trace pass every timestep.
- The carried traces are dense per synapse and persist across windows. They are reset only at stream start.
- This is the same synaptic update as the per-step forward trace, not an approximation. R only re-orders a sum whose
  terms all lie inside the window whose update has not yet been applied.
- A unit test checks the equality against a literal per-step dense trace (two windows, carried trace).
- The same form is used for W_rec and b. As a result the e-prop arms cost about the same as BPTT, and the §5 timing
  estimates (3-4 ms per timestep) are now too high. The smoke run measures the real cost.

**A7. Launch check and line reference (CHECK fix 5).**
- `brain/experiments/` has no `__init__.py`. The module is launched only as
  `python -m brain.experiments.faithful_lm_sameday` from the worktree root.
- The unit test is run that way once before anything is queued.
- `_LC_WORD_RE` is l.161 (fixed in §1).

**A8. Build details fixed now (not tuned later).**
- Vocab: top 1,999 types of the TRAIN split + `<unk>` (no test types leak in).
- Feedback init for eprop_rf and the B_kp init of kp / kp_flip / rand: N(0, 1/n), drawn from the seed's generator.
  W_out starts at 0, so B_kp = W_out^T + (decayed B_0). AdamW gets identical moments for B_kp and W_out^T, so the
  random part shrinks by (1 - lr·wd) per update. The cosine cos(B_kp, W_out^T) is logged at the end of each kp-family
  run. It is a reported mechanism read-out, not a gate.
- Grad-norm clip 1.0 is computed over (W_rec, E, b, W_out, c). The same coefficient is applied to B_kp's update, so
  B_kp stays the exact transpose-update of W_out.
- Adam is applied to every arm's update, including e-prop's, as declared in §3.
- Learning-signal scale: δ = (p - onehot)/(64·64), the gradient of the per-window mean cross-entropy, for every arm.
- Arm list: bptt, eprop_kp, eprop_rf, eprop_sym, eprop_kp_flip, eprop_rand, fixed.
- Outputs go under `_scratch_fl/` in this worktree, not `_scratch/faithful_lm/`. The §9 commands are superseded by the
  commands in the build commit. The trigram is cached once to `_scratch_fl/trigram.json`. Every GPU job copies it into
  its output, so the evaluator reads the floor from the artifact.
- Evaluator: `python -m brain.experiments.faithful_lm_eval <stage files>`.
  - It prints PASS / FAIL / PARTIAL / VOID with a `tools.verdict` preconditions block.
  - With fewer than 6 seeds: the 5/6 and 4/6 counts scale to ⌈5k/6⌉ and ⌈4k/6⌉, so with 3 seeds K3's "all 3" is the
    FAIL rule. The label carries PROVISIONAL, and the verdict is UNDEFINED by the six-seed precondition.


## Amendment A9 (12-22, before any GPU run): the commands actually queued
- The §9 commands above are SUPERSEDED. Do not use them: they use `_scratch/faithful_lm/` and a `--score-on` flag that the runner does not have.
- The queued commands are below (also in `_scratch_fl/jobs.txt`), in order: smoke, dev sweep, stage 1 (42/43/44), stage 2 (100/101/102), stage 3 (n=2048).
- Check BPTT's gain G from the smoke before trusting stage 1; VOID if G < 0.15.

```
bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash /home/dant123/Projects/sim/tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.faithful_lm_sameday --device cuda --corpus /home/dant123/Projects/sim/data/corpus/tinystories.txt --vocab 2000 --n 1024 --seeds 7 --train-tokens 250000 --arms bptt eprop_kp eprop_rf eprop_sym eprop_kp_flip eprop_rand fixed --trigram _scratch_fl/trigram.json --out _scratch_fl/smoke.json'
bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash /home/dant123/Projects/sim/tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.faithful_lm_sameday --device cuda --corpus /home/dant123/Projects/sim/data/corpus/tinystories.txt --vocab 2000 --n 1024 --seeds 7 --train-tokens 460000 --arms bptt eprop_kp eprop_rf eprop_sym fixed --sweep-lr 1e-3 3e-3 1e-2 --sweep-wd 0.01 0.05 --trigram _scratch_fl/trigram.json --out _scratch_fl/dev.json'
bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash /home/dant123/Projects/sim/tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.faithful_lm_sameday --device cuda --corpus /home/dant123/Projects/sim/data/corpus/tinystories.txt --vocab 2000 --n 1024 --seeds 42 43 44 --train-tokens 3700000 --arms bptt eprop_kp eprop_rf eprop_sym eprop_kp_flip eprop_rand fixed --hp-from _scratch_fl/dev.json --trigram _scratch_fl/trigram.json --out _scratch_fl/stage1.json'
bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash /home/dant123/Projects/sim/tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.faithful_lm_sameday --device cuda --corpus /home/dant123/Projects/sim/data/corpus/tinystories.txt --vocab 2000 --n 1024 --seeds 100 101 102 --train-tokens 3700000 --arms bptt eprop_kp eprop_rf eprop_sym eprop_kp_flip eprop_rand fixed --hp-from _scratch_fl/dev.json --trigram _scratch_fl/trigram.json --out _scratch_fl/stage2.json'
bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash /home/dant123/Projects/sim/tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.faithful_lm_sameday --device cuda --corpus /home/dant123/Projects/sim/data/corpus/tinystories.txt --vocab 2000 --n 2048 --seeds 42 43 --train-tokens 3700000 --arms bptt eprop_kp --hp-from _scratch_fl/dev.json --trigram _scratch_fl/trigram.json --out _scratch_fl/stage3_n2048.json'
```

## RESULT (2026-12-22 ~11:00): PASS, verdict GO (6 seeds, 3090, bars fixed before data)
- **Network:** n=1024 rate units, one recurrent layer, TinyStories, vocab 2000, 3.7M training tokens, test on held-out text. The trigram floor is 3.527 nats.
- **BPTT ceiling:** about 3.00 nats, a gain G of 0.531 over the trigram (mean over 6 seeds).
- **e-prop with Kolen-Pollack feedback** (local, no backprop through time or layers): about 3.13 nats, a gain F of 0.396 over the trigram.
  - F/G is 0.73-0.75 on every seed (bar >= 0.5 on 5/6).
  - It beats the trigram on 6/6.
  - Its curve is still falling.
- **Controls** (scored at their best point):
  - flip and random-signal both diverge (9.6-17 nats worse);
  - fixed (only the readout learns) sits at the trigram;
  - every control is more than 0.05 nats from KP on 6/6.
  - Both weight matrices move.
- **Stage 3 (n=2048, 2 seeds):** F/G is 0.62-0.64.
  - Caveat: at n=2048, BPTT itself is worse than at n=1024 (3.25-3.29 vs 3.00). The learning rate and weight decay were picked on n=1024, so stage 3 is under-tuned. Whether the local learner's share holds as the network grows is UNKNOWN.
- **Meaning:** this is the first time in the project record that a local, biology-style learning rule beats a fair trigram on real text. It gets about three-quarters of backprop's gain at equal size and tokens.
- **Scope:**
  - rate units, not spikes; one layer;
  - children's-story text;
  - e-prop (Bellec 2020) and Kolen-Pollack feedback are published methods, so this is a feasibility result for local learning, not a new mechanism.
- Results are in `brain/experiments/results/faithful_lm/`.

## Fresh skeptic (12-22): NARROWED, not refuted
- **Holds:**
  - no gradient leakage (no_grad, a fresh optimizer per arm);
  - vocabulary built on train only, with test disjoint;
  - every arm records engagement;
  - KP beats the trigram and the fixed-recurrence readout (by 0.39-0.43 nats) on 6/6.
- **Narrowings:**
  1. The trigram is weak (lambdas at grid edges). An absolute-discount trigram scores 3.427 on test. Against it, F/G is about 0.69-0.70, which still clears 0.5, and KP still beats it by about 0.3.
  2. BPTT and every lr were picked on one seed at 460k tokens, at the top grid edge (0.01), with truncation 64 and unconverged curves. F/G depends on budget (about 0 at 1/4, 0.55 at 1/2, 0.74 at full). A stronger BPTT would lower it.
  3. The flip and random controls fail by divergence, so only `fixed` is informative.
  4. KP converges to the transposed readout (cos 0.99), so it involves no weight transport only in the KP sense.
  5. **NOT ISOLATED:** whether the gain comes from local recurrent credit or mostly from learned input embeddings. An E-only arm (W_rec frozen) is missing.
  6. n=2048 cannot be interpreted.
  7. The result files record no host. They ran via gpu_queue on the workstation 3090.
- **Honest statement:** a 1-layer e-prop+KP network learns next-word prediction on TinyStories without backprop. It closes about 0.69-0.75 of the gap from trigram to truncated BPTT under this budget and these settings, and beats the trigram and a frozen-recurrence readout on 6/6. Recurrent credit and scaling are not yet shown.

## Amendment B (12-22, written BEFORE any follow-up GPU run): EXPLORE follow-up on the skeptic's narrowings
Purpose: test the three open points of the fresh skeptic (weak floor, untuned BPTT, recurrent credit not isolated) and
re-read scaling with its own tuning. One batch, budget < 1.5 GPU-h (projected ~35 min from the 12-22 timings).

**Changes (built and CPU-tested before queuing; `brain/tests/test_faithful_lm_followup.py`, 6 tests).**
- New arm `eprop_kp_E`: identical to `eprop_kp` (same KP feedback, traces, signal, clip, Adam), except W_rec is frozen at
  its init. W_rec gets no update, no weight decay (it is not in the optimizer), and no W_rec trace is kept. Only E, b,
  W_out, c (and B_kp) learn locally. Test: over two windows its E and b updates equal eprop_kp's exactly, W_rec's grad
  is None, and `dWrec == 0.0` exactly after a run.
- Stronger floor: interpolated absolute-discount trigram with two lower-order kinds (raw counts = absolute discounting;
  continuation counts = Kneser-Ney). Single discount per order (8x8 grid) or the modified 3-discount form (Chen &
  Goodman closed form, x0.8..1.2). Fit on the SAME 64 train shards; variant and discounts picked on dev (same 64-stream
  positions t>=16); scored on the SAME 202,560 test targets. Cached in `_scratch_flb/trigram_kn.json` (CPU, 5 s):
  modified KN x1.0 (mid-grid), dev 3.413 vs old interp 3.592, **test 3.352** vs old 3.527 (and vs the skeptic's
  absolute-discount 3.427). The runner asserts it beats the old trigram on dev.
- Tuning: lr {0.003, 0.01, 0.02, 0.04} x wd {0.01, 0.05}, seed 7, picked on final dev NLL at the FULL 3.7M budget
  (not 460k). n=1024: bptt, eprop_kp, and also eprop_kp_E and fixed each get their OWN pick on the same grid (stricter
  for B1 than inheriting kp's pick). n=2048: its own sweep for bptt and eprop_kp.
- Every run file records `meta.host`.

**Final runs.** n=1024 seeds 42/43/44: bptt, eprop_kp, eprop_kp_E, fixed with the n=1024 picks. n=2048 seeds 42/43:
bptt, eprop_kp with the n=2048 picks. Floor = the stronger trigram (copied into each run file). G = floor - NLL(bptt),
F = floor - NLL(eprop_kp), all on the full test split.

**FIXED BARS (each reported separately; there is no overall PASS).**
- **B1 recurrent credit real:** NLL(eprop_kp_E) - NLL(eprop_kp) >= 0.05 nats on 3/3 seeds. The E-only arm is read at
  its BEST curve point (Amendment A2 rule), eprop_kp at its final, and eprop_kp must be stable (final <= best + 0.02).
- **B2:** F/G >= 0.5 on 3/3 seeds, with the stronger trigram and the tuned BPTT.
- **B3:** eprop_kp beats the stronger trigram (F > 0) on 3/3 seeds.
- **B4 scaling:** at n=2048 (own tuning), F/G >= 0.5 on 2/2 AND NLL(eprop_kp, 2048) < NLL(eprop_kp, 1024) on seeds 42 and 43.
- Each bar carries its own `tools.verdict` preconditions (one floor, floor beats old on dev, host recorded, full token
  budget, finite runs; for B1 also: E-only froze W_rec exactly, moved E, and eprop_kp moved W_rec). A failed
  precondition makes that bar UNDEFINED, not NOT MET.
- Status: EXPLORE, 3 seeds (2 at n=2048). Any bar met here is a lead, not a six-seed claim.

**Commands (queued in this order).**
```
bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.faithful_lm_sameday --device cuda --corpus /home/dant123/Projects/sim/data/corpus/tinystories.txt --vocab 2000 --n 1024 --seeds 7 --train-tokens 3700000 --arms bptt eprop_kp eprop_kp_E fixed --sweep-lr 0.003 0.01 0.02 0.04 --sweep-wd 0.01 0.05 --trigram _scratch_flb/trigram_kn.json --out _scratch_flb/sweep1024.json'
bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.faithful_lm_sameday --device cuda --corpus /home/dant123/Projects/sim/data/corpus/tinystories.txt --vocab 2000 --n 2048 --seeds 7 --train-tokens 3700000 --arms bptt eprop_kp --sweep-lr 0.003 0.01 0.02 0.04 --sweep-wd 0.01 0.05 --trigram _scratch_flb/trigram_kn.json --out _scratch_flb/sweep2048.json'
bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.faithful_lm_sameday --device cuda --corpus /home/dant123/Projects/sim/data/corpus/tinystories.txt --vocab 2000 --n 1024 --seeds 42 43 44 --train-tokens 3700000 --arms bptt eprop_kp eprop_kp_E fixed --hp-from _scratch_flb/sweep1024.json --trigram _scratch_flb/trigram_kn.json --out _scratch_flb/final1024.json'
bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.faithful_lm_sameday --device cuda --corpus /home/dant123/Projects/sim/data/corpus/tinystories.txt --vocab 2000 --n 2048 --seeds 42 43 --train-tokens 3700000 --arms bptt eprop_kp --hp-from _scratch_flb/sweep2048.json --trigram _scratch_flb/trigram_kn.json --out _scratch_flb/final2048.json'
```
Evaluator: `python -m brain.experiments.faithful_lm_followup_eval _scratch_flb/final1024.json _scratch_flb/final2048.json --out _scratch_flb/bars.json`.

## RESULT (Amendment B follow-up, 12-22 ~10:40): B2 and B3 MET; B1 and B4 NOT MET (3 seeds, EXPLORE)
Ran on host `dant123-wk` (3090, via gpu_queue), ~30 GPU-min. Floor = modified Kneser-Ney trigram, test **3.352**
(old interp floor 3.527). Picks (seed 7, full 3.7M, dev): n=1024 bptt 0.003/0.01, eprop_kp 0.003/0.01, eprop_kp_E
0.01/0.05, fixed 0.003/0.01. n=2048: bptt 0.003/0.01, eprop_kp 0.003/0.01. lr 0.04 diverged for bptt and eprop_kp;
lr 0.02 diverged at n=2048.

| seed | bptt | eprop_kp | eprop_kp_E (W_rec frozen) | fixed | B1 margin (E - kp) | F/G | F (vs KN) |
|---|---|---|---|---|---|---|---|
| 42 | 2.945 | 3.089 | 3.062 | 3.492 | **-0.027** | 0.645 | 0.263 |
| 43 | 2.944 | 3.097 | 3.064 | 3.494 | **-0.033** | 0.625 | 0.255 |
| 44 | 2.951 | 3.090 | 3.063 | 3.513 | **-0.027** | 0.653 | 0.262 |

| n=2048 seed | bptt | eprop_kp | F/G | kp(2048) - kp(1024) |
|---|---|---|---|---|
| 42 | 2.912 | 3.098 | 0.578 | +0.008 (worse) |
| 43 | 2.910 | 3.103 | 0.564 | +0.006 (worse) |

| bar | rule | result |
|---|---|---|
| B1 recurrent credit real | E-only worse than kp by >= 0.05 on 3/3 | **NOT MET**: E-only is BETTER than kp by 0.027-0.033 on 3/3 |
| B2 | F/G >= 0.5 on 3/3 (KN floor, tuned BPTT) | **MET**: 0.625-0.653 |
| B3 | kp beats KN trigram on 3/3 | **MET**: by 0.255-0.263 nats |
| B4 scaling | n=2048 F/G >= 0.5 on 2/2 AND kp(2048) < kp(1024) | **NOT MET**: F/G 0.56-0.58, but kp(2048) is 0.006-0.008 worse than kp(1024) |

All preconditions held for every bar (E-only dWrec = 0.0 exactly, E moved, kp moved W_rec, one floor, full budget,
host recorded); statuses B1 NO-GO, B2 GO, B3 GO, B4 NO-GO in `bars.json`.

**Reading.**
- The 12-22 gain does NOT come from e-prop's recurrent credit. A network whose recurrent weights never change, with
  only input embeddings, bias and readout learned locally (KP feedback, leaky eligibility traces), does slightly better
  than full e-prop+KP (F/G about 0.71 for E-only vs 0.64 for kp). At kp's own lr (seed 7 dev, 0.003/0.01) kp beats E-only by
  only 0.020 nats, still under the 0.05 bar. Local recurrent learning here adds nothing measurable, and at the E-only arm's lr it hurts.
- Against a much stronger floor (KN, 0.175 nats better than the old one) and a re-tuned BPTT (0.05 better), the local
  learner still clears the trigram by about 0.26 nats and keeps 0.62-0.65 of BPTT's gain. So "a local learner beats a
  fair n-gram on real text" survives the skeptic; "via recurrent credit" does not.
- Scaling: BPTT improves from n=1024 to 2048 (-0.033/-0.034 nats); eprop_kp does not (+0.006-0.008). On this evidence the
  local rule does not use the extra recurrent capacity, consistent with B1.
- Caveats: lr picks for bptt and eprop_kp sit at the LOW grid edge (0.003) at both sizes, so both could improve with
  smaller lr; the picks are one seed; 3 seeds (2 at n=2048), so this is EXPLORE, not a six-seed claim. B_kp still
  converges to W_out^T (cos 0.957-0.996), so the "no weight transport" claim is only in the KP sense.
- Verdict on METHOD (CLAUDE.md): e-prop's forward-trace recurrent credit (drops dh/dh through W_rec) is not delivering
  credit through the recurrence at this scale. The next try for recurrent credit needs a different method; the
  E-only reservoir+learned-embedding learner is the honest description of what works today.
- Files: `brain/experiments/results/faithful_lm_followup/` (trigram_kn, both sweeps, both finals, bars.json, jobs.txt).
