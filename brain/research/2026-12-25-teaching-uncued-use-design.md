# Teaching uncued use: evidence, prior art, data, three designs, ranking and plan (2026-12-25)

Status: DESIGN ONLY. EXPLORE, seed 42, dev lives L-dev-03/04/05. Nothing was run on the GPU; no number below is a result of this round.
Detail files: `_scratch_tu/DESIGN_state.md` (TUB), `_scratch_tu/PLAN.md` (ranking, sequence, B1 spec), `_scratch_tu/DATA.md` (data audit),
`_scratch_arch/prior_art_uncued_use_2026-12-22.md` is superseded for this topic by `_scratch_arch/prior_art_uncued_use_2026-12-25.md`.
The CG1 and PDN designs exist only in this note and in the workflow transcript (no separate files).

Owner, 2026-12-24 (verbatim): "the ideal AGI wouldn't be recalling specific facts on demand. This would result in the model missing
important information that it should be taking into account when discussing subjects that could benefit from this information without
clearly being related enough to signify recall is needed. We need to avoid building something that's glorified RAG."

## 1. Evidence that the cortex lacks the capability
Source: `brain/research/2026-12-25-uncued-use-decomposition.md`, `_scratch_uc/RESULTS_SCALE.md` (s42, 3 dev lives, rubric A2, instrument `_scratch_uu/SPEC.md`).
- C1 (the relevant facts told just before the turn, memory off): UU 0.057 (1.5B g1l), 0.089 (2.9B g1l), 0.135 (1.5B g1n), 0.151 (7.2B g1n;
  half the replies broken by unclosed `<think>` blocks). Irrelevant context scores about 0. Bar 0.40.
- Release matters more than size (g1l to g1n at 1.5B beats 1.5B to 2.9B). Size 1.5B to 7.2B moved UU by under 0.10.
- Lived: UU intact 0.000 at day 40, pooled day 14 +0.031 [0, 0.083]; adapter-on arms 50-83% broken (`_scratch_uu/BASELINE.md`).
- Reading: a memory that delivers the fact is not enough, because even a perfectly delivered fact rarely moves an uncued reply. The reader (the
  cortex's use of background state) is the missing prerequisite. Caveats: one seed, 3 lives, coarse CIs; the lived (b/c) split was undecidable.
- Memory side: `2026-12-23-born-with-hippocampus.md` closed the co-training line at 33M (a small trained-from-scratch cortex does not give the
  capability); `2026-12-24-multinight-collapse.md`: nightly adapters accumulate norm and drift into the user's voice (202 of 205 episodes
  are bare "User:" lines; one fresh night is clean at norm 138 / KL 0.35), so nightly LoRA is a poor carrier for a 30-night life.

## 2. Prior art (`_scratch_arch/prior_art_uncued_use_2026-12-25.md`; mostly search snippets, only PersonaMem-v2 and State Tuning fetched)
Taken (plumbing, never our claim):
- Persona in prompt (PersonaChat/MSC); benchmarks PersonaMem, PersonaMem-v2 (implicit preferences in long history; frontier 37-55%), PrefEval,
  LongMemEval, LaMP (asked recall or retrieval).
- PersonaMem-v2 trained Qwen3-4B with SFT+GRPO, 53.8%/56.0%, above GPT-5-Chat. Facts in context or a 2k-token memory text; RL beat SFT.
- Facts in weights: per-user LoRA (User as Engram: recall near perfect, reasoning weak; snippet), PALoRA, LoRA-as-memory, self-distillation
  injection, Cartridges (trained KV prefix, composition collapses). All scored on asked recall.
- Recurrent state: State Tuning on RWKV-7 (gradient-tuned S0 per task, evidence shaky), MIDI-RWKV (states for style), DREAMSTATE; MemoryLLM/M+ and
  memory-Mamba add retrieval stores; leakage paper (2611.16048, snippet) saw persisted state carry a profile and framed it as a risk.
Unshown (the aim): (i) uncued use measured as a behaviour, with intrusion penalised, for a 1-7B recurrent cortex; (ii) facts told in lived
conversation days earlier shaping later free replies, store ablated, no retrieval gate; (iii) a non-text always-present user state written by
nightly consolidation with no per-user gradient; (iv) persistence over 30+ nights with the system's own voice kept.

## 3. Owned data (`_scratch_tu/DATA.md`; counts are heuristics on local files; nothing downloaded)
- Conversation Chronicles valid (CC BY 4.0, 20k episodes): ~15k strict turn pairs by extrapolation (2,978 in a 4,000-episode sample, 38% of
  episodes); recall-flavoured callbacks, so replies with R2 cue phrases are dropped by script.
- LongMemEval oracle (MIT): 30 single-session-preference items (the cleanest spec; report-only OOD set), 78 knowledge-update pairs; rest is cued recall.
- BabyLM 2024 strict: 0 pairs; spoken register and the keep-KL / centring text (Switchboard, BNC, CHILDES).
- Dev lives: evaluation instrument only (70 UU probes with refs); their facts and turns are spare but we do not train on them.
- Excluded from all training: test lives L-test-01..06 and UU files, REALTALK, dev UU probe files.
- Gap, closed by a Claude-via-workflow pilot (no paid generation): 75 sonnet persona sheets x 8 items = 600 items (turn, informed reply, generic
  reply, lure turn), script-checked leak rules, Jaccard > 0.2 dedupe against dev, split 525/75 by sheet. Scale-up 750 sheets / 6,000 items only after a LEAD.

## 4. The three designs
All are one-time or nightly training plus the existing brain; none adds a retrieval trigger or an English rule to brain/.

A. state (TUB, Tonic User Bank). A slow matrix memory B per RWKV-7 layer and head is read on every token (y_t = S_t r_t + g_l B_l r_t, added before
   the group norm). Nothing gates it. B is rebuilt from scratch each night with no gradient as the centred, strength-weighted, norm-bounded sum of
   the cortex's own matrix-memory deltas for user-told episodes (self, superseded and silent episodes get weight 0; fallback W2 = delta-rule replay
   with overwrite). Because it is rebuilt, its norm is the same at night 30 as at night 1; nightly LoRA sleep is OFF in TUB lives. A reader
   (rank-8 channel-mix adapters plus 24 layer gains, a declared developmental scaffold) is trained once and frozen on three terms: use (reply must
   depend on the right person's bank over a wrong person's, hinge 1 nat), quiet (KL to no-bank on control and lure turns), keep (KL to pretrained on
   spoken text). Biology: tonic slow schema/person model (mPFC/TPJ) beside fast working state and episodic store. About 4-5 GPU-h.
B. prereq-CG1 (developmental common-ground LoRA). One-time rank-32 LoRA merged into 1.5B g1n, trained on contrast pairs (fact-present targets the
   informed reply, word-matched fact-absent and lure turns target the generic reply, KL anchor, variable distance), with fake_think and a format-only
   control. Strongest reader; lived facts still reach it only through recall or the nights. Needs a new batched chunk-checkpointed trainer (2-4 days),
   about 8-12 GPU-h, about 700 Claude calls.
C. weights-PDN (Prospective Dream Night). Nights rehearse fact-dependent replies: dream user turns that do not name the fact (news-token filter),
   the frozen teacher samples N replies, keep the highest self-PMI reply above a nightly null, train assistant tokens only, hold held-out KL at kappa
   0.40 by uniform rescale; run once as a development step on Chronicles. Selector depends on a cortex that uses facts in only 6-15% of asks.
   About 12-13 GPU-h, many host constants, inherits nightly-LoRA voice and capacity problems.

## 5. Judge's ranking (1-5 each: gain / owner fit / feasibility / novelty)
1. TUB 3/5/4/5. The only design whose carrier is always read and passes through neither the hippocampal recall gate nor the LoRA nights that
   caused the 12-24 collapse; bound by construction; targets the unshown behaviour.
2. CG1 4(C1)/2(lived), 3/2/2. Becomes TUB's escalation path (reader capacity), not a rival.
3. PDN 2/4/3/3. Parked.
Combination folded into TUB: fake_think on every g1n arm including base; variable tellings-to-turn distance; CG1 format-only control if C1-R passes;
Jaccard dedupe; PDN's self-PMI read as an idle filler; S0 calibrated against the facts-in-context margin M_ctx plus a 3-bank identity read; fact
prefix under no_grad in reader training (about 300 tok/s, 4,000 steps about 2 h).

## 6. Plan (hard call 12-27 EOD, under the 2-days-per-problem rule)
- D1: build B1 (bank read in `PlasticCortex._tmix`, `brain/tonic_bank.py`, `brain/tests/test_tonic_bank.py`, `_scratch_tu/s0_bank.py`; default OFF,
  byte-identical, CPU tests under `CPUSIM_REMOTE=0 tools/cpusim.sh`), then S0 (about 15 min GPU, judge-free). Parallel: pilot workflow and a CPU
  Chronicles pair extractor.
- S0 bars: M_ctx < 0.10 gives no verdict (rerun with the reader); PASS Q = M_bank/M_ctx >= 0.25, ID >= 0.50, M_bank CI lower bound > 0 at a g with
  dNLL <= 0.10; KILL W1 if Q < 0.10 or ID < 0.40 at every g (one W2 try, then the bank-write family is dead).
- D2: B2 `train_reader.py`, reader training (S1, 3 h cap), S2 C1 arms (about 10 min), B3 (`Brain(tonic_bank=None)`, `run_tu.py`), S3 lived
  overnight (3 dev lives to day 14, arms L-TUB / L-zeroB / L-shuf / L-bankonly, store-deletion lesion, LL-R; about 1.5 h).
- D3: blind bundle `tu-state1` (A2, two sonnet judges plus adjudicator), skeptic, then branch.
- Success bar (EXPLORE lead, not a claim): (a) C1-R UU >= 0.40 and C1-R minus C1ctrl-R >= 0.25, or (b) L-TUB UU >= 0.25 with L-TUB minus L-shuf and
  minus L-zeroB each >= 0.15 and the store-deletion lesion leaving replies identical; AND (c) intrusion not up (<= +0.05), LL-R not down (-0.03),
  invention <= +0.02, broken <= default, instrument gates pass.
- Kill: L-TUB UU <= 0.10 and C1-R <= 0.20; no person specificity (< 0.05); blurting (> +0.10); broken > 0.40 or +0.10 over zeroB; invention
  +0.05; lesion changes replies (then "no retrieval" is false).
- Branch: C1-R >= 0.40 and L-TUB >= 0.25 gives six seeds plus a day-40 life; C1-R >= 0.25 but L-TUB < 0.10 gives W2; C1-R < 0.20 gives the
  CG1-scale reader; any intrusion, voice or lesion kill stops.
- After a lead: six seeds (42/43/44/100/101/102), the frozen test lives with fresh judges, land-result, the owner's real-chat check.
- A kill is a verdict on this METHOD (W1 bank plus rank-8 contrast reader at 1.5B), judged against PREREQUISITES before a new method.
- Risks: dilution of about 200 non-orthogonal deltas in a long life; voice from user-word banks; recital instead of use; Claude-written dev and
  train data share a generator style; g1n think blocks (handled by fake_think); one seed and 3 lives only.

## 7. Downloads needing owner approval (none needed for the first experiment; nothing downloaded; sizes from DATA.md, mostly unverified)
- PersonaMem v1: HF bowen-upenn/PersonaMem-v1, MIT, about 7 MB (questions 1.3 MB + contexts 5.6 MB).
- PrefEval: github.com/amazon-science/PrefEval (HF amazon-science/PrefEval), size and licence UNVERIFIED (possibly non-commercial); check first.
- Synthetic-Persona-Chat: HF google/Synthetic-Persona-Chat, CC-BY-4.0, size not fetched.
- flash-linear-attention (pip, MIT, a few MB) only if the CG1-scale escalation stays under 300 tok/s.
- Later only: Conversation Chronicles train (CC BY 4.0, 1.35 GB) if the valid-split pairs prove useful.
