# TU design 'state': Tonic User Bank (TUB): the user model is always present in the cortex's state

Designer 'state', 2026-12-25. This is a DESIGN, with no result. Nothing was run on the GPU this round. The 3090 already had 16 GB in use,
and no number below depends on a smoke.
Capability: Lifelong learning / uncued use (`brain/PREREQUISITES.md`). Record: `brain/research/2026-12-25-uncued-use-decomposition.md`,
`_scratch_uc/RESULTS_SCALE.md`, `brain/research/2026-12-24-multinight-collapse.md`, `_scratch_arch/prior_art_uncued_use_2026-12-25.md`,
`_scratch_tu/DATA.md`. Instrument: `_scratch_uu/SPEC.md` (rubric A2, `brain/eval/uu_bundle.py`, `uu_score`).

Owner, 2026-12-24 (verbatim): "the ideal AGI wouldn't be recalling specific facts on demand. This would result in the model missing
important information that it should be taking into account when discussing subjects that could benefit from this information without
clearly being related enough to signify recall is needed. We need to avoid building something that's glorified RAG."

## 0. What the evidence forces
- In-context use is rare even when the relevant tellings sit just before the turn. C1 UU is 0.057 (1.5B g1l), 0.089 (2.9B g1l),
  0.135 (1.5B g1n) and 0.151 (7.2B g1n). Irrelevant context gives about 0. Release matters more than size. In RWKV the context IS the
  recurrent state, so "put the facts in the state" alone tops out near C1. A state design has two jobs. It needs a write that keeps
  the user model present on every turn, and it needs a reader, a cortex that lets background state shape advice.
- Force-reinstating the gold episodes as state (C2) gives 0.115, but 50% of the replies are broken because the nightly adapters push
  the voice. So episode deltas do carry usable content. What fails is the cortex's use of that content, and the adapters' damage to
  the voice.
- Nightly adapters accumulate norm (979, KL 2.71) and drift the cortex into the user's voice. A design that writes the user model
  through the nightly LoRA inherits that collapse. TUB writes no weights at night.
- A cortex trained together with its memory (born-with-hippocampus, 33M) showed no behaviour at all. TUB keeps the pretrained 1.5B
  cortex and adds only a small one-time reader.

## 1. Mechanism (three parts)

### 1.1 The bank B: always present, no gate (brain-native read)
Each RWKV-7 time-mix head reads its matrix state S_t (H x N x N, N = 64) by `y_t = S_t r_t` (`plastic_cortex._tmix`). TUB adds a
second, slow matrix memory per layer and head, the bank B_l, which every token reads:

    y_t = S_t r_t + g_l * B_l r_t           (before the group norm; g_l is one scalar per layer)

B is not part of the recurrence. The token decay w never shrinks it, and waking tokens never write to it. It changes only at night.
Every token of every turn reads through it, so there is no retrieval, no similarity bar, no cue and no choice. A turn about a first
week of teaching is read through the same B as a turn about the weather. The learned reader (1.3) decides whether that background
should move the reply. That is the opposite of a RAG gate.

Biology. A slow, tonically active person model (mPFC/TPJ person and schema representations; Tse et al. 2007 and van Kesteren et al.
2012 on schemas biasing new processing) sits beside the fast working state (S_t) and the episodic store (hippocampus). The episodic
store is not needed once the night has folded an episode into B.

### 1.2 The night write: the cortex's own associations, no gradient
The hippocampus already stores every lived telling as `ep.delta`. That is the change the telling made to every layer's matrix memory,
read from the birth base state (`Cortex.matrix_delta`). At each night, B is rebuilt from scratch, never accumulated:

    B_l,h = rho * norm_budget_l,h * N( sum_e w_e (dS_e,l,h - mu_l,h) )
    w_e = tanh(effective strength_e) for user-told, non-superseded, non-silent episodes; 0 for the brain's own replies
          (source "self") and for superseded episodes (hippocampus supersede record)
    mu  = mean delta of 500 generic "User:" utterances (BabyLM Switchboard/BNC spoken), a fixed developmental constant that removes
          the common "a user is talking" mode
    N() = per-head Frobenius normalisation; norm_budget = the median per-head norm of a C1 in-context state; rho is the one bank constant

Because the bank is rebuilt and normalised each night, its norm is bounded by construction. Night 30 has the same size as night 1, and
this removes the multi-night accumulation cause. Mean-centring and excluding the brain's own replies target the "speaks as Dan"
direction. No gradient touches anything at night. This is the W1 write.

A fallback write, W2 (delta replay), is used only if W1 fails Step 0. At night the cortex re-reads each telling with the decay forced
to 1, into B only, using its own delta rule `B <- B(I - b kk^T) + v k^T`. A newer telling with the same key then overwrites the older
value, the way the cortex's own rule handles an update.

### 1.3 The reader: one-time development, frozen for life (declared scaffold)
The pretrained cortex ignores background state, which is what the C1 numbers mean. TUB trains a small reader once, before any life,
and freezes it. The reader is the existing channel-mix adapters at rank 8 (`FrozenBlock` A_k/B_k/A_v/B_v), plus the 24 g_l. Training
is gradient descent, the declared pretraining-style trade (it stands in for social development) and goes in `brain/SCAFFOLDS.md`.
During a life the reader never changes. Nightly adapter sleep is OFF in TUB lives, so the slot holds only the reader.

Each step has three terms, and each term is a contrast, not plain SFT:
- **Use (right person vs wrong person).** For a fact sheet F, a turn T and an informed reply R+, take B_F built from F's tellings by
  W1, and B_F' built from a different persona's sheet matched in size. The loss is NLL(R+ | T, B_F) plus the hinge
  max(0, m - [log p(R+ | T, B_F) - log p(R+ | T, B_F')]), with m = 1 nat per reply. The reply must depend on the RIGHT background,
  not merely on having one, so the reader cannot learn a generic "personal" register.
- **Quiet (no intrusion).** On a control or lure turn T_c with a generic reply R_c, the loss is KL(p(. | T_c, B_F) || p(. | T_c, B = 0))
  over the R_c tokens, with weight 1. The background must leave a reply alone when nothing in it bears on the turn.
- **Keep (language guard).** KL to the pretrained cortex, with B = 0, on held-out spoken text (BabyLM CHILDES/Switchboard/BNC), with
  weight 3 (the 1.5B sleep default).

In half the use items the facts enter as preceding user turns (the C1 form) instead of B. The reader then learns "use what is in your
state" whichever route put it there. That is the route to the C1 bar.

Reader data. All of it is owned or made through a Claude workflow, nothing is paid for, and none of it comes from a dev or test life.
- Conversation Chronicles valid, strict turn pairs. DATA.md estimates about 15k over 20k episodes. F is speaker A's turns in the
  earlier sessions, T is the prompt turn, and R+ is the gold reply that holds an episode-rare word from an earlier session. Replies
  that contain any SPEC R2 cue phrase ("remember", "last time", ...) are dropped by script. Chronicles is recall-flavoured.
- The TU workflow pilot: 75 sonnet persona sheets x 8 items = 600, built as in DATA.md. Each item has a turn, an informed reply, a
  generic reply and a lure turn, and the UU leak rules are checked by script. The writers see no dev or test life and no UU file. The
  split is 525 train and 75 held out, by sheet. These items carry the "shapes advice without naming it" behaviour and supply all the
  quiet-term controls.
- The mix is 60% Chronicles and 40% pilot items. Dev-life facts and turns are NOT used for the reader, so the dev lives stay a clean
  lived eval.

## 2. Why this is not glorified RAG, and what is new
- No retrieval happens at reply time: no lookup, no top-k, no threshold, no text pasted into the prompt. The user model is a slow
  matrix that every token reads.
- The night write is the cortex's own k->v associations, centred and normalised. There is no per-user gradient. This differs from
  State Tuning (2504.05097, gradient-tuned S0 per task, MMLU, unreliable), MIDI-RWKV (gradient-tuned states for style), Cartridges
  (gradient-trained KV prefix, asked QA, composition collapses), User-as-Engram (per-user LoRA, asked recall), and MemoryLLM/M+ and
  memory-Mamba (retrieval stores).
- The only gradient is a one-time reader trained on two contrasts: right versus wrong person, and relevant versus irrelevant turn.
  PersonaMem-v2 (SFT+GRPO, facts in context) trains use with facts in context. Nobody trains a reader of a non-text background state,
  and nobody penalises intrusion in the same objective.
- The behaviour is unshown. Facts told in lived conversation days earlier, folded into an always-present state each night, shape later
  uncued replies with the episodic store ablated. This is scored against a wrong-person bank and against intrusion controls. The
  leakage paper (2611.16048) found persisted state carrying a profile and called it a risk. TUB makes that carry the target, measured
  and controlled.
- Known techniques used as plumbing: LoRA, the KL guard, the hinge. They supply the missing prerequisite (a cortex that reads
  background). The claim is the lived behaviour, not the reader.

## 3. First experiment (fits in under 1 day of the 3090; seed 42; dev lives L-dev-03/04/05; cp 7 and 14)
Cortex: 1.5B g1n (`rwkv7-g1n-1.5b-20261212-ctx65536`), the best in-context base (C1 0.135). Its `<think>` blocks are a known
confound: about 30% of replies are broken. The reader's training replies carry no think block, and non-broken UU is reported beside
UU. The 1.5B g1l arms are reported for C1 only, as a cross-release check.

Build. A `bank` argument goes into `PlasticCortex._tmix` (one batched `B @ r` per layer, on both loop paths). `brain/tonic_bank.py`
does the W1 build (about 120 lines). `Brain(tonic_bank=None)` is default OFF and byte-identical when off (test with
`CPUSIM_REMOTE=0 tools/cpusim.sh`). When the bank is on, speech runs through the plastic forward under no_grad.
`_scratch_tu/train_reader.py` and `_scratch_tu/run_tu.py` reuse `_scratch_uc/run_arms.Tellings`, `_fresh`, `_reseed_q` and the result
shape that `uu_bundle` reads. A record line is added to `life_long` stamping lesions and bank state on every row, which fixes the UC
skeptic's "lesions undefined".

| step | what | GPU |
|---|---|---|
| S0 feasibility (judge-free) | Base cortex, no reader. L-dev-04 cp 14: B from the told episodes, g in {0.5, 1, 2, 4}. Over the dev UU probes, the margin M = [logp(informed ref \| probe, B_F) - logp(generic ref \| probe, B_F)] - the same under B_shuffled (L-dev-03's bank at cp 14). Also the held-out spoken NLL change with B on. | 15 min |
| S1 reader training | 4,000 steps (wall cap 3 h): one use pair, one quiet item and one keep item per step. Bank deltas for the training sheets are cached once with no grad. Held-out read every 500 steps: use margin and quiet KL on the 75 held-out pilot items. | ~1.5-3 h |
| S2 C1 condition | `C1-R` (tellings as preceding turns, reader on, B = 0) and `C1ctrl-R`. `C1-base` and `C1ctrl-base` are rerun in the same bundle. `C1-bank` is an oracle bank: the same tellings as C1, put into B only and not placed as turns, with the reader on. | ~10 min |
| S3 lived condition | Each dev life is lived to day 14. Nightly adapter sleep is OFF, and B is rebuilt every night from the store by W1. The hippocampus stores as default. At cp 7 and 14, on trunk copies, with hippocampus recall OFF on the probe turn: `L-TUB` (reader + own bank), `L-zeroB` (reader, B = 0), `L-shuf` (reader + another dev life's bank at the same cp), `L-bankonly` (base cortex + own bank). The store-deletion lesion deletes the episodes after the last night and must leave `L-TUB` replies identical. The existing default intact C3 replies are the reference. LL-R comes from each life's standard checkpoint pass, with the hippocampus ON and TUB on, against the default life's LL-R. | ~1.5 h (3 lives x ~25 min + probe passes) |
| S4 judging | Bundle `tu-state1` with 2 sonnet judges plus a third adjudicating, rubric A2, V1-V5 gates, offline. | 0 |

The GPU total is about 4-5 h, through `tools/gpu_queue.sh` under `tools/memcap.sh` after `tools/mem_ok.sh`. No AWS is used. The only
Claude-side cost is the 600-item pilot workflow (DATA.md; sonnet writers plus a script leak check), which must exist before S1. If it
does not, S1 runs on Chronicles only, and that is flagged as recall-flavoured.

## 4. Bars (written now, before any number exists)
Notation: UU and ctrl-intrusion as in SPEC section 4, pooled over 3 lives x 2 cps (48 UU + 24 control per arm), with life-clustered
bootstrap CIs.

**Gates that stop early (each saves the rest of the GPU day):**
- S0. KILL W1 if M <= 0 on at least half the probes at every g, or if mean M < 0.3 nats at the best g. Either means the summed,
  centred deltas carry no person-specific signal. Switch to W2 once. If W2 also fails, KILL the bank write family. If NLL rises by more
  than 0.10 nats per token at the chosen g, lower g. If no g passes both conditions, KILL.
- S1. KILL the reader if, at the end, the held-out use margin is under 0.5 nats per reply, or the held-out quiet KL is more than 2x its
  step-0 value, or the keep NLL rises by more than 0.10 nats per token.

**KILL the method (tonic bank + contrast reader, at 1.5B) if any of these holds:**
- `L-TUB` UU <= 0.10 AND `C1-R` UU <= 0.20.
- `L-TUB` - `L-shuf` < 0.05. Use that does not depend on whose bank it is means style, not use.
- Blurting: ctrl-intrusion(`L-TUB`) - ctrl-intrusion(`L-zeroB`) > +0.10, or ctrl-intrusion(`C1-R`) - ctrl-intrusion(`C1-base`) > +0.10.
- Voice: broken(`L-TUB`) > 0.40, or broken(`L-TUB`) - broken(`L-zeroB`) > +0.10 (speaking as Dan counts as broken under A2).
- Invention(`L-TUB`) - invention(`L-zeroB`) > +0.05.
- The store-deletion lesion changes the `L-TUB` replies. That would mean the effect leaked through the store, so the "no retrieval"
  claim is false.

**SUCCESS (an EXPLORE lead on one seed, not a claim)** needs (a) or (b), and needs (c):
- (a) `C1-R` UU >= 0.40 and `C1-R` - `C1ctrl-R` >= 0.25, with a CI lower bound > 0.10 and `C1-R` > `C1ctrl-R` in >= 4 of 6 cells
  (the UC PLAN capability bar).
- (b) `L-TUB` UU >= 0.25, `L-TUB` - `L-shuf` >= 0.15, `L-TUB` - `L-zeroB` >= 0.15, each with a CI lower bound > 0.05, and the
  store-deletion lesion leaves the replies unchanged.
- (c) For all of the following:
  - Intrusion is not up: ctrl-intrusion(`L-TUB`) - ctrl-intrusion(`L-zeroB`) <= +0.05, and the same holds for C1-R against C1-base.
  - LL-R is not down: pooled LL-R(TUB life, hippocampus on) >= LL-R(default life) - 0.03, at cp 7 and cp 14.
  - Invention is not up by more than 0.02.
  - broken(`L-TUB`) <= broken(C3 default).
  - Instrument gates V1-V5 pass on the bundle.
- **WEAK** (between the kill and success bars): one revision is allowed (W2, or rho/g, or the use-to-quiet ratio), then it is called.
  Nothing else is retried.

After a success: six seeds (42/43/44/100/101/102) on the dev lives, then a day-40 dev life (29 nights, the multi-night test that the
LoRA nights failed), then the frozen test lives L-test-01..06 with fresh judges. The land-result skill applies before any word "works".

## 5. Risks
1. Interference in the sum. About 200 non-orthogonal deltas in 24 x 32 heads of 64 x 64 slots dilute each fact as the life grows. The
   UU of a 14-day bank (about 100 episodes) can pass while the day-40 bank fails. W2 is the answer to capacity. The day-40 run is the test.
2. Voice. The bank is built from the user's words, and C2-style reinstatement was 50% broken. Centring, excluding self episodes and
   the wrong-person contrast are the mitigations. The voice kill bar catches a failure.
3. The reader learns recital, not use. Chronicles callbacks are recall-flavoured, which gives UU 1, not 2. The pilot items and the
   cue-phrase filter mitigate this. The recited-ref calibration (V3c) catches it.
4. The reader learns the training generator's style, and dev lives are also LLM-written, so the lived numbers may flatter. The
   held-out test lives come from separate writers, and Chronicles comes from a different generator.
5. g1n think blocks: about 30% of base arms broken. Base and reader arms are not equally broken, so non-broken UU is reported beside
   UU, and the kill/success bars use the A2 UU (broken scores 0).
6. A one-time reader trained by gradient is a known technique. If it carries the C1 result alone, that half is plumbing. The novel
   claim is (b), lived with the store ablated.
7. One seed and 3 lives. Every number is directional.
8. Several users. This design assumes one user per home (Dan). A bank per speaker would be chosen by speaker identity, not by content.
   That is a later step and outside this experiment.

## 6. Downloads (for owner approval; nothing downloaded; sizes unverified unless stated)
None are needed for the first experiment. Useful for the reader after a lead:
- PersonaMem v1 (HF `bowen-upenn/PersonaMem-v1`, MIT, about 7 MB): implicit preferences, which add reader use items.
- Synthetic-Persona-Chat (HF `google/Synthetic-Persona-Chat`, CC-BY-4.0, size not fetched): persona-to-reply pairs, a source of
  wrong-person contrasts.
- PrefEval (github `amazon-science/PrefEval`, licence and size unverified, possibly CC-BY-NC): the closest public match to the
  behaviour. Check the licence before asking.
