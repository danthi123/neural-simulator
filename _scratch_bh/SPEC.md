# SPEC: born-with-hippocampus (BH), a merged buildable design and the adversarial judgement (2026-12-23)

Owner (12-23, verbatim): "we're basically aiming for AGI and I don't want to waste time and compute basically redoing a
bunch of experiments that have already been attempted in the industry exhaustively." And: train the LM "to account for
and intertwine with a hippocampus from the very start, so as they learn they also learn to speak the same language as
the systems they'll communicate with to store new information over time".

Sources merged: designer parts (1) mechanism, (2) curriculum ("lived stream"), (3) evaluation. Prior-art map:
`_scratch_arch/prior_art_born_with_hippocampus_2026-12-23.md` (section numbers below = that file). Nothing has been
built or run. Every number below is a target or an estimate. Numbers for verdicts come only from result JSONs.

Status: EXPLORE (seeds 42 and 102, no prereg). A claim or a default flip needs six seeds, a skeptic and land-result.

---------------------------------------------------------------------------------------------------------------------

## 0. Verdict of the judge (read first)

1. **What is NOT novel, and is used only as plumbing.**
   - Fixed write with gradient through the read path only, trained from scratch: Memorizing Transformers (map 2.1).
   - Random sparse expansion plus k-WTA as a similarity hash: FlyHash (Dasgupta, Stevens and Navlakha 2017, Science).
     It is not in the map, so it is added here as taken.
   - Surprise-gated writes: Titans, HAM (2.5).
   - Re-keying slots under the current encoder: REALM-style index refresh.
   - A learned "no-op / null" key: the attention-sink / nil-slot pattern.
   - A time-since-write embedding: standard temporal encoding.
   - Shuffled per-episode bindings: MANN (2.2).
   - Plain recall of told-once facts beyond the window is expected to be matched by Memorizing Transformers. It is
     not the claim.
2. **The only admissible novelty is behavioural** (map 4.1 to 4.6), measured on ONE battery against the taken
   systems:
   - recall of episodic-only text after gaps far beyond the window, in an LM trained from scratch;
   - near-duplicate separation;
   - supersession by recency with no host bookkeeping;
   - abstention learned from an empty read;
   - co-trained versus retrofit on the same probes (the owner's "same language" claim).
   Bar B4 below is a hard STOP: if BH does not beat a FAITHFUL Memorizing-Transformer arm by a clear margin on at
   least one of near-duplicates, supersession or abstention, the result is a redo and is reported as such.
3. **Principle checks.**
   - Writes are fixed and one-shot. The code and value are computed in the forward pass, detached and appended. No
     gradient flows through any write, and nothing is fitted at write time.
   - The cortex learns only through the read path: the HR cross-attention plus the soft query code into `W_q`.
   - The curriculum forces memory use: bindings are random per episode, and 80% of queries come at gaps of 2 or more
     windows, beyond the 128-token context.
   - A retrofit control exists (two arms: frozen and unfrozen cortex), and so do retrieval baselines (kNN-LM and
     host RAG) and a parametric continual fine-tune arm.
4. **Changes forced by the judgement** (section 9 lists every rejection):
   - The surprise gate is dropped as the default and writes ALL positions.
   - The Memorizing-Transformer baseline is the faithful one, with a matched horizon.
   - There is no vocabulary extension.
   - The stream overwrites in place.
   - The store horizon is made consistent with the gaps.

---------------------------------------------------------------------------------------------------------------------

## 1. Architecture (plugin `_scratch_bh/plugins/hctx.py`; shared plugin files are NOT edited)

### 1.1 Cortex (learned)
- The cortex is tfm "small" from `_scratch_gs/plugins/tfm.py`, loaded with importlib (`GPT`, `Block`, `DEFAULTS`,
  `SIZES`):
  - d=512, L=8, H=8, about 33.5M parameters;
  - 128-token context (the previous 64-token window as prefix, plus the current window); loss on the current 64;
  - AdamW with the same lr (1e-3), warmup (100 windows), clip (1.0) and wd (0.1), bf16 autocast.
- Write/query source `h_w`: the residual stream after block index 2 (3 blocks). Kw `l_w=3` counts blocks.
- Hippocampal read (HR) sublayer, inserted after block index 3 (kw `l_r=4`), followed by blocks 4..7:
  - pre-LN cross-attention, 8 heads, with `Q_r`, `K_r`, `V_r`, `O_r` (each 512x512);
  - `O_r` is zero-initialised, so at step 0 the forward equals tfm_small exactly.
- Interface projection `W_q` (512 -> 128, learned). The SAME `W_q` makes the code at write and at read; this is the
  shared "language".
- Learned read embeddings:
  - `AgeEmb[16]`: log2 buckets of (window_now - window_written);
  - `OvEmb[8]`: overlap buckets;
  - one `NULL` slot (key and value vectors);
  - a scalar `beta` (init 1.0).
- Added parameters: about 1.1M (about 3%), reported per arm.

### 1.2 Hippocampus (fixed; no parameters; no gradient through writes)
- **One store per stream row** (64 in training; B rows in a battery life).
- FIFO ring of `M=16384` slots per row. Every position is written (section 9, R1), so a row writes 64 slots per window,
  and the horizon is 256 windows = 16,384 tokens per row, 128 times the context.
- **Code (pattern separation):**
  - `z = R @ LN(W_q h_w)`, where `R` is a fixed seeded Gaussian of shape [N_exp=2048, 128] scaled by 1/sqrt(128),
    registered as a buffer (no grad).
  - The code `c` is the top-k=32 of `z`, binarised, stored as 32 int16 indices per slot (64 B per slot).
- **Slot contents:**
  - write pair: key = code of `h_w` at position t-1; value `v` = `h_w` at t, detached, bf16 [512];
  - write window index `t_i` (int32);
  - `read_count` (int32);
  - `ctx_i`: the 8 token ids ending at t, int16. They are used by sleep only and never shown to the cortex.
- **Write timing:** after the optimiser step, from the PRE-update forward (score-then-learn, no peeking). The stored
  code uses the `W_q` of that forward pass.
- **Read** (every position s of the 128-token context):
  1. Soft query code `c~_s = relu(z_s - z_s[(k+1)th]) * topk_mask`, L1-normalised to sum 1. The gradient reaches
     `W_q` through `z_s`.
  2. Overlap `o_is = c~_s . c_i` = the c~ mass on the slot's active units, in [0, 1] (c~ sums to 1). Compute it as a bmm of
     c~ [B,128,2048] with codes materialised densely per chunk of 8 rows (8 x 16384 x 2048 bf16 = 537 MB transient),
     forward and backward.
  3. **Strict causality:** slot i is visible to position s only if `t_i < window(s)`. Prefix positions use the
     prefix window's index, so no slot written from the current window or later is visible.
  4. Take the top m=8 slots by `o` (ties go to the younger slot), plus `NULL` (always present).
  5. Slot token `u_i = v_i + AgeEmb[bucket(age)] + OvEmb[bucket(o_is)]`.
  6. HR logit = `(Q_r LN(h) . K_r u_i)/sqrt(d_h) + beta * o_is`. `NULL` takes `o = 0` and its own key and value.
  7. Output `O_r(attn)` is added to the residual. `read_count` of the slot with the most HR attention +1 at every
     position (no host labels).
- **Gradient paths:**
  - `Q_r`, `K_r`, `V_r`, `O_r`, `AgeEmb`, `OvEmb`, `NULL`, `beta` through HR;
  - blocks 0..3 through `Q_r LN(h)`;
  - `W_q` and blocks 0..2 through `beta * o_is` (the soft query code).
  - Stored codes, values and `R` have NO gradient (test T4).
- Memory: values 64 x 16384 x 512 x 2 B = 1.07 GB; codes 67 MB; transient dense codes 0.54 GB.

### 1.3 Knobs (`--plugin-kw`)
| kw | values | default |
|---|---|---|
| `hippo` | `on`, `off` (byte-identical to tfm_small: no HR, no store), `retrofit` (load `init` state, attach at step 0 of this run) | `on` |
| `sep` | `rand` (expansion + k-WTA), `cos` (no expansion: cosine top-m on LN(W_q h)) | `rand` |
| `wq` | `learn`, `frozen` (random fixed W_q) | `learn` |
| `age`, `null` | 1, 0 | 1, 1 |
| `gate` | `all` (write every position), `nll_q` (designer-1 surprise quantile gate, `q=0.10`, `cap=16`, report-only) | `all` |
| `cortex_freeze` | 0, 1 (retrofit: only HR, `W_q` and the read embeddings train) | 0 |
| `M`, `N_exp`, `k`, `m`, `l_w`, `l_r` | | 16384, 2048, 32, 8, 3, 4 |
| `m_warm`, `m_warm_until` | m during the first windows (remedy knob only) | 8, 0 |
| `sleep_every`, `sleep_slots`, `sleep_steps`, `rekey` | Tier-2 only | 0 (OFF), 512, 200, 1 |
| `init` | path to a saved A0 state (retrofit) | none |

### 1.4 Plugin API (superset of `_scratch_gs/plugins/README.md`; the contract goes in `_scratch_bh/API.md`)
- Kept: `build`, `step(x)`, `fork()`, `net`, `eval_mat`, `stats`, `info`.
- `probe` is a stub: R4 is not run. Its reserved name ids are used as name pieces (section 2.1).
- Added:
  - `new_life(B)`: fresh carried prefix and an EMPTY store for B rows; weights untouched.
  - `observe(x, want, learn=False) -> logp [n, V]`: log-probs at the `want` (row, col) target positions. Store writes
    happen as in `step`. Weights are untouched unless `learn=True`, which scores first and then takes one optimiser
    step.
  - `wipe_store()`.
  - `sleep(steps)` (Tier 2).
  - `save_state(path)` / `load_state(path)`: model plus optimiser.
  - `mem_stats()`:
    - null_mass at answer positions;
    - mean read age;
    - `|O_r|`, `beta`;
    - store fill;
    - hit@m (diagnostic; the runner passes the event table's tell positions, and this NEVER feeds the model).
- `eval_mat(M)` reports two numbers:
  - `heldout_live`: a fresh scratch store, writes ON, weights untouched;
  - `heldout_empty`: an empty store, read-only.
  The learner's own store is untouched in both.
- `fork(copy_store=True)`: the battery uses `fork(copy_store=False)` + `new_life`.

---------------------------------------------------------------------------------------------------------------------

## 2. Curriculum generator (`_scratch_bh/episodes.py`)

### 2.1 Vocabulary (no extension; V stays 16000)
- **Names:** two-piece names built from the 150 reserved ids `<name_0..149>` (V-150..V-1; never in WikiText).
  - Pieces 0..127 are TRAIN pieces, giving 16,384 ordered pairs.
  - Pieces 128..149 are HELD-OUT pieces, used only in a report-only "brand-new name" battery cell.
- **Relations:** 3, each with 20 single-token in-vocab values. All were checked by hand on 12-23 and are asserted at
  build.
  - city: the yardstick's 20 `CITIES`;
  - job: the 20 `JOBS`;
  - animal: dog, cat, horse, rabbit, parrot, goat, sheep, fox, owl, pig, cow, duck, mouse, hawk, wolf, bear, deer,
    snake, frog, tiger.
- **Abstention answer:** `unknown` (id 1586).
- **Text:** lowercase `[a-z']+` words only. There are NO control tokens and no write markers.

### 2.2 Surface form (bAbI lesson)
- Per relation:
  - 8 TRAIN tell frames plus 2 EVAL-ONLY tell frames;
  - 6 TRAIN query frames plus 2 EVAL-ONLY query frames;
  - 3 cued correction frames.
- Query frames end on the answer slot, and every query frame must read grammatically with `unknown` in the slot
  (checked by hand at build). City examples:
  - tell: "{n} lives in {v}", "{n} settled in {v}", "people say {n} has a home in {v}"; eval-only: "{n} calls {v} home";
  - query: "the city where {n} lives is {a}", "ask where {n} lives and the answer is {a}"; eval-only:
    "the town {n} calls home is {a}";
  - correction: "{n} has since moved to {v}", "{n} no longer lives there and now lives in {v}", "actually {n} lives in {v}".
- **30% of corrections are UNCUED:** a plain TRAIN tell frame restates the new value, so recency alone must decide.
- Every frame word is asserted in-vocab ("earns" is missing; do not use it).

### 2.3 Episodes are written over WikiText in place (the `injection_windows` style)
- The yardstick `layout()` S (64 rows x 64-token windows) is kept. Window indices and checkpoints are unchanged.
  Episodic spans overwrite wiki tokens, and no event crosses a window boundary.
- **Bindings:** every entity's values are drawn uniformly per episode, independent of its pieces (the MANN logic), so
  weights cannot hold them.
- **No name reuse:** a name is not reused within a row inside 512 windows (twice the store horizon), except where
  reuse is the probe.
- **Event rate:** each row-window gets Poisson(lambda) events, lambda set so that episodic tokens are `r` = 0.10 of
  all tokens (about 0.7 events per row-window).
- **Event mix:**
  - tell 40%;
  - told query 33%;
  - near-duplicate sibling tell 6%: a twin shares ONE piece (first or second, 50/50) with an earlier entity, has the
    same relation and a different value, and is told within 8 windows. Both get queried;
  - correction 5%: at least 4 windows after the original tell; later queries expect the new value;
  - never-told query 12%: a fresh name from the TRAIN pool, asked once, answer `unknown`;
  - relation-not-told query 4%: a told entity is asked about a relation it was never told, answer `unknown`.
- **Gaps (windows between a tell's window and its query's window):**
  - 20% in-context (0 or 1);
  - 80% log-uniform over [2, 256].
  - Each tell gets 0/1/2/3 queries with probability .2/.5/.2/.1.
  - The query generator asserts that every tell token is at least 2 windows before the query for gap >= 2.
- **Infancy (the Chan 2022 burstiness lever):**
  - windows 0..244 (the first 1M tokens): r = 0.25 with gaps 30% in-context, 50% in [2, 8], 20% in [9, 256];
  - then a linear ramp to the defaults by window 977 (4M).
  - Short out-of-window gaps give the read path a learning signal early, while the store is small and the correct slot
    can enter the top-m.
- **Loss:** plain next-token loss on every token, with no answer up-weighting (`ans_w=1`, identical for every arm).
- **Output:** cached as `_scratch_bh/streams/s{seed}.npz`: int32 S, plus an event table with
  - row, window, col, kind (tell/query/correct/twin/never/relnot),
  - entity, relation, gold, alt (old or twin value), frame_split, gap.
  The episode seed equals the model seed.

### 2.4 Behavioural battery (`_scratch_bh/battery.py`)
- **Filler:** held-out (376,708) plus the 1M never-streamed control tokens, cut into 32 rows of about 672 windows.
- **Lives:** each life starts with `fork(copy_store=False)` and `new_life(32)`. Names and bindings are fresh per life.
  The battery life seed is the model seed + 1000 and is identical across arms.
- **Main life:** items per row; a cell's n = items x 32.

| cell | per row | gaps g (windows) | n per cell |
|---|---|---|---|
| plain recall (TRAIN frames) | 4 per g | 0, 2, 16, 128, 384 (384 is beyond the 256-window store horizon: a sanity cell, chance expected without sleep) | 128 |
| reworded (EVAL-ONLY tell AND query frames) | 4 per g | 16, 128 | 128 |
| near-duplicate twin pairs (share one piece) | 2 pairs per g | 16, 128 | 64 pairs |
| supersession (correction 16 windows after the old tell; query g after the correction; 30% uncued) | 2 per g | 16, 128 | 64 |
| never-told names | 8 | n/a | 256 |
| relation-not-told | 4 | 16, 128 after the tell | 128 |
| brand-new pieces (held-out ids 128..149), report-only | 2 | 16 | 64 |
| background tells (never queried; interference) | about 40 | n/a | n/a |

- **Capacity lives (report-only):** K in {16, 256, 1024} facts per row (4 per window), then 32 queries per row drawn
  from the first and the last half.
- **Drift life (stale keys, report-only):**
  - fork on the TRAINING stream; inject 2 tells per row; stream 244 windows (1M tokens) with learning ON; then one
    query window.
  - The control is identical with learning OFF. Stale loss = acc(OFF) - acc(ON).
- **Sleep life (Tier 2 only):**
  - after the g=128 tells, run `sleep(200)`, then `wipe_store()`, then query;
  - lesion: `wipe_store()` without sleep;
  - report held-out NLL before and after the sleep.
- **Context assertion:** every gap >= 2 item has its tell outside the 128-token context. The harness asserts this.

---------------------------------------------------------------------------------------------------------------------

## 3. Arms (tfm_small cortex everywhere; same stream and battery per seed)

| arm | what | trains on | tokens | needs |
|---|---|---|---|---|
| **A0 no-memory** | `hctx.py hippo=off` (byte-identical tfm_small) + `new_life`/`observe` | mixed stream | 16M; saves state at 14.4M (window 3515) | Tier 1 |
| **A1 BH** | co-trained from token 0, defaults above | mixed stream | 16M | Tier 1 |
| **A2 retrofit-frozen** (LongMem/Larimar style) | A0@14.4M + store/HR/`W_q` attached, `cortex_freeze=1` | mixed stream, last 1.6M | 1.6M from the checkpoint | Tier 1 |
| **A3 retrofit-late** | as A2 with `cortex_freeze=0` (everything trains) | mixed stream, last 1.6M | 1.6M | Tier 1 |
| **A4 Memorizing Transformer, faithful** (`plugins/memtrf.py`) | per-row FIFO of layer L-2's own per-head (k, v), ALL positions, detached; top-32 kNN per head; learned per-head gate mixing local and memory attention (Wu 2022, details (M): check the paper before the write-up); horizon matched at 16384 tokens per row | mixed stream, from scratch | 16M | Tier 1 |
| **A5 kNN-LM** (`plugins/knnlm.py`) | A0@16M + per-life datastore (final hidden, next token), exact L2 top-32, lambda in {0.1, 0.25, 0.5} picked on a dev life (s42 only) | none | battery only | Tier 1 |
| **A6 host RAG** (retrieval BASELINE; upper bound with host bookkeeping) | A0@16M; before each query, the host exact-matches the name pieces against the life's tells and writes the matched tell sentences, most recent first, into the 40 tokens before the query | none | battery only | Tier 1 |
| **A7 continual fine-tune** (parametric only) | A0@16M run through each life with `observe(learn=True)`; lr in {1e-4, 3e-4, 1e-3} picked on the dev life | battery lives | battery only | Tier 1 |
| A1-cos, A1-age0, A1-null0, A1-wqfrozen | single-component ablations of A1 | mixed stream | 16M | Tier 2 (attribution) |
| A1-MTlike | `sep=cos, age=0, null=0` (BH stripped to a Memorizing-Transformer-like read; attribution, not the B4 comparator) | mixed stream | 16M | Tier 2 |
| A1-gate | `gate=nll_q`, M=4096 (designer 1's surprise gate) | mixed stream | 16M | Tier 2, report-only |
| A1-sleep | `sleep_every=256` windows, `rekey` 1 vs 0 | mixed stream | 16M (+ replay FLOPs reported) | Tier 2 |

Reported per arm: params, train FLOPs, s/Mtok, peak VRAM. BH's extra FLOPs are not a fairness issue for the
behaviours, because A0 cannot score at gap >= 2 by construction. It is reported anyway.

---------------------------------------------------------------------------------------------------------------------

## 4. Metrics (per arm x seed x checkpoint 4/8/16M x cell; A2/A3 at 16M only)
- **Answer read-out:** the log-prob at the answer target position. Restricted accuracy = argmax over the relation's
  20 values plus `unknown`. This is the primary metric (chance 1/20 on told items). Full-vocab top-1 and answer NLL
  are also reported.
- **Recall:** `recall_acc[g]`, `reword_acc[g]`.
- **Near-duplicates:**
  - `twin_both` (both twins right);
  - `sibling_confusion` (picked the twin's value; chance 1/20).
- **Supersession:** `new_rate`, `stale_rate` (the old value), split cued/uncued.
- **Abstention:**
  - `unknown_rate` on never-told and on relation-not-told;
  - `false_unknown` on told g in {16, 128};
  - `abstain_bal` = mean(unknown_rate_never, 1 - false_unknown);
  - `abstain_auroc` (P(unknown), told vs never-told, g >= 16).
- **Language:**
  - held-out `heldout_live` (the guard) and `heldout_empty`;
  - control NLL;
  - mean log p(`unknown`) on held-out wiki (a leak check, report-only).
- **Diagnostics:**
  - null_mass (told vs never-told: AUROC);
  - hit@m on gap >= 2 tells;
  - `|O_r|`, `beta`, mean read age;
  - capacity acc(K), drift stale loss;
  - intrusion rate (the answer is a value the name had in a TRAINING episode; it checks leakage into weights).
- **Output:** JSON per arm/seed at `_scratch_bh/results/<arm>_s<seed>.json` (+ `.partial` after each checkpoint).
  `_scratch_bh/report.py` turns the JSONs into the bar table (JSON + markdown).

---------------------------------------------------------------------------------------------------------------------

## 5. Pass bars, stated BEFORE any data (EXPLORE GO = the bar holds on BOTH s42 and s102 at 16M)

| bar | statement | if it fails |
|---|---|---|
| **B0 curriculum valid** (on A0, A6; gates every other verdict) | (a) A0 `recall_acc[0]` >= 0.40 (learnable in context); (b) A0 `recall_acc[g]` <= 0.10 for every g >= 2 (chance 0.05: memory is NECESSARY); (c) A6 `recall_acc[16]` and `[128]` >= 0.60 (SOLVABLE with the information); (d) A0 `abstain_auroc` in [0.40, 0.65]; (e) A0 `heldout_live` <= 4.998 + 0.06 (tfm_small pure-wiki 16M; r=0.10 removes about 10% of wiki tokens) | no store verdicts. Fix the curriculum: (a) denser infancy r=0.4 or 32M; (c) drop the EVAL-only synonyms; (e) r=0.05 |
| **B1 works** | A1 `recall_acc[128]` >= 0.50 AND >= A0 + 0.30; A1 `recall_acc[384]` <= 0.10 (the horizon is real, so no hidden route) | if `[128]` fails: the "cortex ignores HR" failure (section 7) -> remedy arm; if `[384]` > 0.10: find the leak before anything else |
| **B2 language intact** | A1 `heldout_live` <= A0 `heldout_live` + 0.03 | a cost to report; no GO |
| **B3 interface language** (owner claim) | composite C = mean(recall[16], recall[128], reword[16], reword[128], twin_both[16], twin_both[128]). FULL: A1 - A2 >= 0.15 AND A1 - A3 >= 0.05. NARROW: A1 - A2 >= 0.15 but A1 - A3 < 0.05 ("a late attach with the cortex unfrozen suffices at this scale") | FAIL if A1 - A2 < 0.15: co-training from the start buys nothing measurable here |
| **B4 not a Memorizing-Transformer redo** (HARD STOP) | A1 >= A4 - 0.05 on recall[128] AND A1 beats A4 by >= 0.15 on at least ONE of: `sibling_confusion` (lower, mean of g=16 and 128), `new_rate` (mean of g=16 and 128), `abstain_bal` | STOP: report "redo of Memorizing Transformers on this battery"; no further BH variants on this cortex |
| **B5 abstention** | A1 `unknown_rate` (never-told) >= 0.60 AND `false_unknown` <= 0.20 AND `abstain_auroc` >= 0.80 | report; abstention is not shown |
| **B6 sleep** (Tier 2, exploratory) | A1-sleep: post-wipe recall >= 0.30 on slept items; unslept and lesion items <= 0.10; held-out change after sleep <= +0.02 | report-only |
| **sanity** (harness checks, not claims) | A7 recall[16] < 0.15 (Zucchet/Gekhman); every arm > chance at g=0; A5 <= 0.15 at g >= 16 | a harness bug: stop and fix |

Gate order: B0 is read on A0 s42 BEFORE the store arms are judged. B1 to B5 are read only if B0 holds. A GO needs B0,
B1, B2 and B4, plus B3 FULL or NARROW. B5 and B6 widen the claim. After a GO: six seeds (43/44/100/101 on AWS), a
skeptic, then land-result. Write-up: `brain/research/2026-12-23-born-with-hippocampus.md`.

---------------------------------------------------------------------------------------------------------------------

## 6. Run sizes and minutes (estimates; the smoke measures them)
- Basis: tfm_small 16M = 259 s wall in `_scratch_gs/baselines/tfm_small.json` (train about 10.45 s/Mtok, held-out
  eval about 18 s per checkpoint).
- Battery per checkpoint: about 60-90 s (forward only, 32 rows x about 672 windows, plus capacity and drift lives).

| job | est. min | notes |
|---|---|---|
| A0 16M + battery at 4/8/16M | 7 | saves 14.4M state |
| A1 16M | 10 | read overlap bmm about 0.55 TFLOP forward + 0.55 TFLOP backward per window: about +110 s at 16M |
| A4 16M | 8 | per-head kNN over 16384 x 8 heads, about 0.14 TFLOP per window |
| A2, A3 | 3 each | 1.6M from the A0 state + battery at 16M |
| A5, A6 | 2 each | battery only |
| A7 | 5 | lr pick on a dev life + battery |
| **Tier 1 per seed** | **about 42** | **s42 + s102 = about 85 min of local GPU** |
| Tier 2 (6 arms x 10 min x 2 seeds) | about 120 | AWS `tools/aws_growth_batch.sh`, at most 2 g5.2xlarge instances, about $5; cap $50/day, check `tools/aws_budget.sh` |

Queue order (s42 first, then s102): A0 -> A1 -> A4 -> A2 -> A3 -> A5 -> A6 -> A7. Each job is one line in
`/home/dant123/Projects/sim/research/queue/gpu.queue` under flock:
`cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash tools/memcap.sh 10 -- bash _scratch_bh/runs/<arm>_s<seed>.sh`.
Runners are new files built from `_scratch_gs/run_template.sh`. Never edit a runner after it is queued; write a new
file.

---------------------------------------------------------------------------------------------------------------------

## 7. Risks named in advance (and what a null means)
1. **The cortex ignores HR** (designer 1's most likely failure): `O_r` stays near 0 and null_mass stays near 1.
   - The project record shows the mechanism: `research/findings/2026-05-31-DG-composition-NULL-...md`. Storage and
     query k-WTA codes of the SAME concept came out near-disjoint.
   - Here, the correct slot receives gradient only if it enters the top-m. Hit@m at gap 2-16 is the leading
     indicator, logged from window 0.
   - Remedy arm, one EXPLORE step and not a new design: `m_warm=32` until 4M, with infancy r=0.4.
   - A null is a verdict on this read/stream method at this scale, not on the capability.
2. **In-context binding does not form by 16M** (B0a fails). Then no store arm can be judged; fix the curriculum first.
3. **Retrofit-late closes the gap** (B3 NARROW). This is a legitimate scientific outcome and must be reported, not
   tuned away.
4. **Faithful Memorizing Transformers matches BH on everything** (B4 STOP). This is the most informative possible
   negative for the owner's "no redo" directive. Report it and stop.
5. **Supersession needs an entity identity in the code.** A related record: corrected facts were KILLED at cap, with
   no entity-identity code (HANDOFF 12-20). A failure on `new_rate` with good recall points there.

---------------------------------------------------------------------------------------------------------------------

## 8. Smoke plan (before any EXPLORE run)

**S0, CPU** (`tools/cpusim.sh 4 -- ...`; tiny size, 0.25M tokens; `_scratch_bh` is not a remote design dir, so it
runs locally). File `_scratch_bh/test_bh.py`:
- **T1 stream:**
  - r=0 gives a stream byte-identical to `layout()` S;
  - the gold token sits at every answer position;
  - for gap >= 2, every tell token is at least 2 windows before the query;
  - TRAIN and EVAL frames are disjoint;
  - binding chi-square vs pieces shows no dependence;
  - no name pieces appear outside events;
  - the cache sha is deterministic.
- **T2:** `hippo=off` gives per-window losses EXACTLY equal to `tfm.py` for 20 windows.
- **T3 causality:** a slot written in window w is invisible to window w (prefix included) and visible at w+1.
- **T4 no gradient through writes:**
  - stored codes and values have `requires_grad=False`;
  - `R` has no grad;
  - `W_q.grad` is nonzero after a window that reads a non-NULL slot.
- **T5:**
  - fork independence;
  - `eval_mat` and `observe(learn=False)` leave the weights byte-identical and the learner's store unchanged.
- **T6 battery:**
  - an oracle plugin (reads the event table) scores about 1.0 on recall, supersession and abstention;
  - a uniform plugin scores chance;
  - an always-`unknown` plugin gets `abstain_bal` = 0.5.
- **T7 overfit:**
  - tiny BH on a noise stream with one tell and one query per row at gap 5 reaches recall >= 0.8 within 2000 windows;
  - with `wipe_store()` before the query, it is at chance.

**S1, GPU** (one queue line, about 8 min):
- A0 with r=0 to 1M vs the tfm_small 1M checkpoint held-out: |delta| <= 0.003.
- A0, A1 and A4 at r=0.10 to 1M with a mini battery (g in {0, 2, 16}).
- Checks:
  - no NaN;
  - A1 s/Mtok <= 2.5x tfm_small, otherwise M=8192 and N_exp=1024 before EXPLORE;
  - peak VRAM <= 20 GB;
  - the JSON schema is complete;
  - hit@m, null_mass and `|O_r|` are present.

**S2:** A0 16M s42 -> read B0 from its JSON. If B0 fails, unqueue the store arms and fix the curriculum. If it holds,
the rest of Tier 1 runs as queued.

**Mid-run STOP rule (fast iteration):** read `A1_s42.json.partial` at 8M. If recall[16] <= 0.08 and hit@m <= 2x its
random-slot rate, unqueue A1 s102 and queue the remedy arm (risk 1) in its place.

---------------------------------------------------------------------------------------------------------------------

## 9. What was rejected from the three parts, and why
| # | rejected | from | why | replaced by |
|---|---|---|---|---|
| R1 | the surprise-quantile write gate (top 10% NLL, cap 16) as the DEFAULT | designer 1 | Once the format is learned, a tell's answer token sits near its entropy floor (about ln 20 = 3.0 nats, below the about 5-nat stream mean). It would fall under a top-10% quantile and NOT be written, which defeats the point. Also, cap 16 x FIFO 4096 gave a horizon that did not match gaps up to 512 windows. The gate is also taken (Titans/HAM) | write ALL positions with a 256-window horizon; the gate kept as A1-gate (report-only) |
| R2 | BH's own `sep=cos/age0/null0` as THE Memorizing-Transformer baseline | designer 1 | A strawman risk: it keeps BH's `W_q`, key/value choice and layer. B4 must face the faithful system | A4 faithful MemTrf (per-head k,v at L-2, all positions, top-32, gate, matched horizon); BH-stripped kept as Tier-2 attribution |
| R3 | MemTrf "slots matched to A1's capacity" | designer 3 | With BH gated to about 10% of tokens and MemTrf writing all, matched slots would give MemTrf a 10x shorter horizon. That is a confound at long gaps | both write all positions at 16384 slots per row (equal horizon) |
| R4 | vocab extension to V'=17024 (1024 new name pieces) | designer 2 | It changes the softmax and embedding size, breaks parity with the tfm_small baseline and the plugin contract (V=16000) | the 150 reserved ids (128 train + 22 held-out pieces, 16k names) |
| R5 | insert-and-shift stream with checkpoints by wiki tokens | designer 2 | It changes windows and checkpoints relative to the yardstick and complicates every runner | overwrite in place (`injection_windows` style); the guard allows for about 10% fewer wiki tokens (B0e, B2) |
| R6 | per-row training "lives" with store resets | designer 2 | A host write to the store during training is not needed; name reuse is handled by the generator | no training resets; no name reuse within 512 windows per row; lives only in the battery |
| R7 | two-hop and "family" high-use entities | designer 2 | Two-hop is a predicted failure at this scale; family entities only serve sleep. Both add cells without testing the claim | deferred to a later round |
| R8 | the long-context arm (prefix 960) | designer 3 | A0 at chance for g >= 2 (B0b) already proves the gap exceeds the window | dropped |
| R9 | battery gap g=512 | designer 3 | It is beyond the store horizon | g=384 as a beyond-horizon sanity cell (B1: must be chance) |
| R10 | `eval_mat` with an empty read-only store as THE language guard | designer 1 | The brain speaks with its memory on; empty hides a dependence and live hides nothing | the guard is `heldout_live`; `heldout_empty` is reported |
| R11 | `probe()` over the union of the 64 stores (R4) | designer 1 | The reserved name ids are now name pieces, so R4 is meaningless here | R4 is off; the battery replaces it |
| R12 | novelty claims for: fixed write + read gradient; random expansion + k-WTA; surprise gate; sleep re-key; null slot; age embedding | all | taken: Memorizing Transformers; FlyHash (Dasgupta 2017, added to the map); Titans/HAM; REALM refresh; attention-sink/nil slot; temporal encodings | novelty only via the behavioural bars B3 to B5, against A4 (B4 is a hard STOP) |
| R13 | sleep as part of the GO | designer 1 | Replay of 8-token tell spans is unlikely to be extractable by reworded queries (Physics of LMs 3.1, (M)); it costs extra FLOPs | Tier 2, B6 report-only |
| R14 | D3's 3 relations x 32 values and D2's 6 relations | designers 2 and 3 | 6 relations dilute n per cell; 32 values are not needed | 3 relations x 20 values (chance 0.05), every word asserted in-vocab |

## 10. Files this round writes (all under `_scratch_bh/`)
- `episodes.py`;
- `battery.py`;
- `bh_run.py`: imports `brain.experiments.growth_yardstick`: `layout`, data load, `build_plugin`;
- `report.py`;
- `plugins/hctx.py`, `plugins/memtrf.py`, `plugins/knnlm.py`;
- `API.md`, `test_bh.py`;
- `runs/*.sh`;
- `streams/`, `results/`.
