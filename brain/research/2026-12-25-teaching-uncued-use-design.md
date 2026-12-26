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

## 8. Day 1 (12-25): B1 + S0 + pilot data

**Build and tests.** `PlasticCortex._tmix` has the tonic-bank read (before the group norm), default OFF; `brain/tonic_bank.py` holds the builder and
install helper; `brain/tests/test_tonic_bank.py` has 7 tests, all pass under `CPUSIM_REMOTE=0 tools/cpusim.sh` (bank off is `torch.equal` to the pre-B1
commit a51a80a20 in logits, state and grads; zero bank and gain 0 exact; per-head norm = rho x budget; rebuild is deterministic; self, superseded
and silent episodes get weight 0; the bank reaches the reply only through `_tmix`). With `test_cds.py`: 22 passed. `test_hoist_tmix.py` does not exist.
Bars `_scratch_tu/S0_BARS.md` were committed (469189f0d) before the read; they fix three choices PLAN left open (best-g pick, birth-state base,
head-budget measure).

**S0 (g1n 1.5B fp32, seed 42, 3 dev lives, cp 7 and 14, 48 UU + 24 control probes, 7.2 min).** M_ctx = 40.3 nats/reply, CI [34.2, 46.2] (valid
instrument; by life 41.4 / 32.0 / 47.6).

| g | M_bank [95% CI] | Q | ID | Quiet | dNLL | oracle M |
|---|---|---|---|---|---|---|
| 0.5 | +3.99 [-6.79, +15.12] | 0.099 | 0.312 | 102.5 | +4.229 | +48.0 |
| 1 | +1.30 [-10.45, +14.04] | 0.032 | 0.354 | 166.2 | +6.608 | +29.5 |
| 2 | +0.38 [-8.22, +9.06] | 0.009 | 0.271 | 177.9 | +7.383 | +2.8 |
| 4 | -1.43 [-11.05, +8.78] | -0.035 | 0.292 | 185.3 | +7.460 | -16.8 |
| 0.1 (report-only) | +2.20 [+0.07, +4.22] | 0.055 | 0.521 | 5.5 | +0.711 | +15.8 |
| 0.25 (report-only) | +5.72 [-0.87, +12.28] | 0.142 | 0.396 | 29.5 | +2.150 | +36.2 |

**Verdict: KILL W1** (both triggers fire: no gated g has dNLL <= 0.10; at every gated g Q < 0.10 or ID < 0.40). Own-vs-other-bank signal is at
chance (ID 0.27-0.35 vs 1/3) and flips sign by life (-36.7 / +41.1 / +7.6 at g 0.5). Only hint: report-only g 0.1, ID 0.52 (CI above 0) but
Q 0.055 and dNLL +0.71, one post hoc cell of six. Caveats: M_ctx is dominated by copying (informed replies repeat the facts), so Q is hard to
reach (the dNLL trigger alone suffices); head-budget and birth-base are my choices; one seed, 3 lives, base cortex, no reader.

**Skeptic (quoted):** "VERDICT: NOT REFUTED. The KILL of W1 stands as a verdict on this method only: base cortex, no reader, a bank built from raw
summed user-turn deltas, gains 0.1 to 4, one seed, 3 dev lives. It is not a verdict on the always-present user-state idea." Provenance gaps: host
not recorded in the result JSON; the non-hoisted (`BRAIN_HOIST_TMIX=0`) off-identity test is not committed (skeptic ran it: 7 passed).

**Pilot data.** 10 writer sheets merged: 523 of 600 kept (214 one-fact, 220 two-fact, 89 update; 80 personas); 77 dropped (29 R1 leak, 32 lure names
a fact, 9 lure overlap, 8 lure length, 7 dedupe vs dev, 2 place names; sheet 02 lost 35 of 60). Spot-read of 20 (seed 7): 12 A, 6 B, 1 C, 1 D = 90%
usable. 81 kept items have an `informed` reply sharing no content word with the told facts; they need a judge-model pass or removal before use as
training material. V2 cue audit not run. Files: `_scratch_tu/pilot/pilot_v1.jsonl`, `CHECK.md`, `merge_check.py`.

**Next step (PLAN 4.5 / section 6 branch for KILL W1):** try W2 (delta replay with overwrite) once with the same bars, then kill the bank-write
family. Before that, fold in two cheap items: commit the non-hoisted off-identity test and stamp the host in the result JSON; judge-filter the 81
weak pilot items. The report-only low-gain hint (g 0.1) does not change the branch. A kill is a verdict on W1 at the base cortex, to be judged
against PREREQUISITES before any new method.

## 9. Day 2 (12-25): W2 and the reader

Owner (12-24): the ideal AGI would not recall specific facts on demand; it should take told facts into account even where nothing cues recall. Avoid glorified RAG. Both
day-2 pieces are therefore judged as state/skill questions (does the cortex use background facts), not lookup.

**W2 (delta replay with overwrite, g1n 1.5B fp32, seed 42, dev lives 03/04/05, cp 7 and 14; same bars as S0; 7.3 min; M_ctx 40.33 [34.2, 46.2]).** Verdict KILL W2 (dNLL cap
fails at every gated g; Q <= 0 and ID < 0.40, g 4 has ID 0.417 but Q -0.014). M_bank by g: 0.5 -0.65, 1 -5.99, 2 -7.12, 4 -0.56 (all CIs span 0 except g 2, negative).
Much quieter than W1 (dNLL +1.1 vs +4.2 at g 0.5) but no person-specific signal; per-life sign flips again. Oracle bank (relevant tellings only) moves the informed reply
+25 to +37 nats at g 0.5-2: the bank holds the content, the base cortex cannot tell whose it is = reader missing. Code: `replay_text`, `common_mode_w2`, `bank_w2`
in `brain/tonic_bank.py`, `kv_tap` in `brain/plastic_cortex.py`, default OFF; non-hoisted off-identity test and host/gpu/commit stamping added (skeptic fixes). Files:
`_scratch_tu/S0_W2_{BARS,RESULT}.md`, `_scratch_tu/res/s0w2_g1n15_s42.json`. Skeptic: W2 KILL stands for this method only; "bank-write family killed" is OVERREACH
(one write, one seed, 3 lives); retry the bank once a reader exists.

**Reader (CG1-lite).** Rank-8 channel-mix adapters on the brain's `PlasticCortex` (`_scratch_tu/train_reader.py`), 449 pilot items (492 after filter_v2; 65 train / 7
dev personas), fact prefix without gradient, loss on reply tokens, mix 50% use / 25% contrast (no facts) / 25% lure, KL to base on spoken text weight 3.0, early stop on
pilot-dev use-reply NLL; best step 240 of 336, about 13 min each, bars `D2_BARS.md` committed before any training or read. Training sensitivity (no-fact NLL minus fact NLL)
rose only +0.04 g1n and +0.09 g1l, yet C1 moved a lot (poor predictor). Held-out spoken NLL delta (on minus off) Switchboard / BNC: g1n +0.009 / +0.010, g1l -0.028 / -0.027
(bar <= +0.05, pass). Adapters: `brain_data/_tu_reader_g1n15`, `_g1l15` (workstation only).

**C1 on held-out dev lives (3 blind judges, 129 items each, UU kappa 0.854, intrusion 0.878, broken 0.584; 48 UU + 24 control probes per arm).**

| arm | UU [CI over lives] | ctrl intrusion | broken |
|---|---|---|---|
| g1n no reader (matched, fake_think) | 0.094 [0.047, 0.156] | 0.083 | 0.597 |
| g1n reader | 0.359 [0.297, 0.391] | 0.042 | 0.000 |
| g1n old base (no fake_think) | 0.115 [0.047, 0.172] | 0.083 | 0.292 |
| g1l no reader (older uc-scale1 run) | 0.068 [0.016, 0.125] | 0.167 | 0.111 |
| g1l reader | 0.255 [0.203, 0.312] | 0.042 | 0.028 |

C1ctrl (irrelevant tellings) with reader: g1n 0.000, g1l 0.005 (bar 0.05). Gain: g1n +0.266 [+0.141, +0.344] (+0.245 vs the unmatched old base), g1l +0.188 [+0.125, +0.250],
6/6 cells improve each. Identity: not instrumented (bare cortex never says "Nova"; names flip between ChatGPT/Qwen/generic with the reader on and off); must be repeated on
the weekly home before any adoption. A2 gates V2 cue audit, V3 use-vs-recall twins and V5 not run, so the headline is not fully instrumented.

**Verdict.** Bars formally: g1n at SUCCESS thresholds, g1l READER LEAD; method not killed. After the skeptic, the honest label for both is **READER LEAD**.

**Skeptic (quoted):** "The reader gain is real as a direction. The headline size and the g1n 'SUCCESS' label are not supported as stated." And: "The judged gain for g1n (+0.266) is
therefore mostly the base arm failing, not the reader using more facts." (host `target_hit` 11/48 with vs 11/48 without for g1n; g1l 10 vs 2; matched g1n base refuses 13/48.)
Also: guards are partly in-distribution (lure training; one control probe is verbatim a training lure), blinding partial, g1l no-reader arm is an older unmatched run,
"None of this is a lived-memory result." Bars-before-reads and training/dev disjointness stand.

**Next (PLAN branch READER LEAD).** Day 3 = reader plus a memory path in lived lives, scored by UU (S3: dev lives to day 14, arms with/without reader, store-deletion lesion), with the
bank retried once on the reader cortex (verdict on W1/W2 was method-only). First fold in the skeptic's cheap items: a matched plain (no fake_think) g1n baseline, a same-run
adapters-off arm, V2 cue audit with V3 twins, then seeds 43-102 and identity on the weekly home. CG1-scale (r32 with time-mix, more sheets) for g1l if the lived read stays in the LEAD band.

## 10. Day 3 (12-25/26): reader firmed up and lived

Owner (12-24): "the ideal AGI wouldn't be recalling specific facts on demand ... We need to avoid building something that's glorified RAG." Day 3 asked whether the day-2 reader
is real (D3-A, C1 in-context, bars `_scratch_tu/D3_BARS.md` A, committed before any seed-102 training or twin read), whether it can live in the brain (D3-B, section B bars),
and whether the bank carrier works on the reader cortex (S0 retry). Host for all runs: dant123-wk (3090). Write-up: `_scratch_tu/D3_RESULTS.md`.

**Firm-up table (D3-A, 3 blind judges, 3 dev lives, cp 7 and 14, UU = mean uu/2 over 48 probes).**

| arm | eval s42 UU | eval s102 UU | gain [95% CI] s42 / s102 |
|---|---|---|---|
| g1l base | 0.068 | 0.125 | - |
| g1l reader r42 (D2) | 0.255 | 0.359 | +0.188 [+0.068, +0.310] / +0.234 [+0.107, +0.360] |
| g1l reader r102 (new) | 0.458 | 0.406 | +0.391 [+0.256, +0.516] / +0.281 [+0.150, +0.417] |
| g1n base / reader, no fake_think | 0.135 / 0.281 | - | +0.146 [-0.016, +0.328] |
| g1n base / reader, fake_think | 0.073 / 0.385 | - | +0.312 [+0.156, +0.424] |

C1ctrl uncued UU 0.000 in every arm but one probe (g1n reader), invention 0.000, control intrusion at most 0.083, Switchboard NLL delta (new reader) -0.023. Bars: A1 pass
(reproduces D2 exactly), A2 not firm (both reader trainings gain on both seeds with CI above 0, but |G102-G42| = 0.203 at s42 vs limit 0.10), A3 not firm (g1n gain on the
matched no-fake_think base has CI lower bound -0.016; the D2 +0.266 was inflated by the base arm failing), A4 pass, A6 pass, A5 weakened (V3 calibration fails, judges score
recited twins ~1.5; twin UU is echo-inflated, C1ctrl twins 0.40-0.51; net of echo the twin gain is ~0 while uncued gain is +0.19 to +0.39, so A5 rests on C1ctrl).
**D3-A verdict: NARROWED.** Instrument prints HEADLINE UNDEFINED; kappa on uu 0.816.

**Integration design.** `Brain(reader_path=None)` (default OFF, byte-identical off; commit 6f27ce784, `brain/reader_merge.py`). The reader (rank 8) is merged once into the frozen
cortex `ffn.key/value` weights before `base` is read; nightly adapters keep the sleep slots and start at zero on top of the merged base; the KL guard and raw reads use the
merged cortex; meta.json records the reader hash; wrong/missing-reader homes are refused. Tests: 6 new, 51 neighbours pass, also with `BRAIN_HOIST_TMIX=0`. **B0 gate: pass**
(KL 1.09e-05 nats vs adapter path, top-1 1.0, fp16 rounding loss 0.4%; reader itself moves output KL 0.146), so fp16 cortex is fine.

**Lived table (D3-B, 14-day dev lives, reader R vs default D).** NOT YET READ. As of 13:57 on 12-25, 7 of 16 lived/weekly queue runs are done (seed-42 lives 03/04/05 for R and D,
plus R-03 seed 102 in flight); seed-102 lives and the four weekly runs are queued, about 5 hours out. Partial, not a bar read: LL-R day-14 intact, seed 42, R vs D: L-dev-03 5/8
vs 3/8, L-dev-04 5/8 vs 6/8, L-dev-05 1/8 vs 2/8 (no life more than 1 below D). BL1-BL3, BL5, BL6 (judge bundle `_scratch_tu/judge_d3b/`, built by
`bash _scratch_tu/d3b_bundle.sh` once all runs finish) and BL4 (needs both seeds) are unread. Lived verdict: **UNDEFINED**.

**Weekly identity and recall.** Not produced (the four `weekly_{R,D}_s{42,102}.md` are queued). BW1 (Nova name row, total identity) and BW2 (recall) are unread; identity stays
uninstrumented until then. Open instrument gap: the R json `reader` field is None, so engagement rests on the log line "[reader] merged 4c04fb55eb15 rank 8" and brain_kw; and
both-off keeps the reader by design, so M = intact minus both-off cannot separate memory-path gain from reader gain (needs a reader-off lesion arm).

**Bank on the reader (S0 retry, g1l-1.5B + merged reader, s42, same S0 bars).** KILL W1 again. Valid instrument (M_ctx 42.7 nats [36.1, 48.6]); no gated gain keeps held-out
NLL within +0.10 (best dNLL +3.70, g 0.5: M_bank +5.12 [-5.12, +14.88], Q 0.120, ID 0.354). The reader does not make the bank quieter or more person-specific. Verdict on W1 as a
carrier, one seed.

**Skeptic (quoted).** "the day-3 headline is REFUTED as worded. Only a narrowed claim stands: 'the in-context reader raises uncued use of told facts on g1l-1.5B'." On the
instrument: "V3 calibration fails: use-vs-recall 0.06 against a 0.80 bar, so the headline prints UNDEFINED. Every number is a bar comparison, not a validated read." On the living
brain: "UNDEFINED, which is a fail for this claim." Also: blinding partial (style leak between adapter and base replies), 3 dev lives = 3 clusters, six-seed unsupported.

**KEEP/KILL for TUB.**
- KILL the bank carrier (the "tonic user bank" as W1 delta replay): three negatives (g1n base W1, W2 delta replay, W1 on the reader cortex). Verdict on the method, not the
  capability (oracle bank moves replies +25..37 nats, so the lever exists; the carriers tested are not it).
- KEEP the reader (CG1-lite) as **LEAD, narrowed**: replicated direction on g1l across two eval seeds and two training seeds, no blurting, no intrusion or broken rise, held-out
  NLL flat. Not a result for the living brain, not six-seed, g1n gain not firm.
- Next step (hard call is end of 12-27): finish the 16 D3-B queue lines, run `d3b_bundle.sh`, dispatch 3 blind judges, `uu_score`, read BL1-BL6 and the weekly BW1/BW2 rows
  with a reader-off lesion. If lived LEAD (memory contribution M at least 0.15 with intact UU at least 0.20, reader beats default by at least +0.05 with BL4/BW1/BW2 not worse),
  write `brain/research/2026-12-27-reader-confirm-prereg.md`: seeds 42/43/44/100/101/102, dev plus frozen TEST lives, weekly, reply-level lesion (reader off), answer-rate
  check. If lived is flat or worse than default, KILL the reader as an in-brain method and return to design (PDN dream nights).
- No brain default changed; the reader is default OFF.

## Six-seed in-context confirm (12-25)

C1 only (facts told as earlier user turns; no memory system, nothing looked up). g1l-1.5B, rank-8 reader, same recipe/data as local D3-A. Seeds 43/44/100/101 on AWS A10G (both arms per seed, same host); 42/102 from D3-A (local 3090). Bars `_scratch_tu/C6_BARS.md`, committed (90c59a12e) before any run. Results `_scratch_tu/C6_RESULTS.md`.

**Bars.** Per seed: P1 gain UU(reader)-UU(base) >= 0.10 with wider-CI lower bound > 0; P2 control UU <= 0.05 and control intrusion <= base + 0.05; P3 broken <= base + 0.02; held-out spoken NLL delta <= +0.05 (Switchboard, BNC). CONFIRM = >= 5/6 P1 and all guards on every seed; NARROWED = 3-4 P1, or >= 5 P1 with a guard failing; REFUTED = <= 2 P1.

| seed | UU base | UU reader | gain | wide CI | P1 | ctrl intrusion R/B | P2 | broken R/B | P3 | NLL |
|---|---|---|---|---|---|---|---|---|---|---|
| 42 (local) | 0.068 | 0.255 | +0.188 | [+0.068, +0.312] | pass | 0.042/0.167 | pass | 0.028/0.097 | pass | pass |
| 43 (AWS) | 0.085 | 0.261 | +0.176 | [+0.050, +0.328] | pass | 0.000/0.083 | pass | 0.042/0.239 | pass | pass |
| 44 (AWS) | 0.090 | 0.170 | +0.080 | [+0.011, +0.149] | FAIL | 0.083/0.000 | FAIL | 0.113/0.155 | pass | pass |
| 100 (AWS) | 0.101 | 0.309 | +0.207 | [+0.090, +0.319] | pass | 0.042/0.083 | pass | 0.099/0.197 | pass | pass |
| 101 (AWS) | 0.069 | 0.319 | +0.250 | [+0.078, +0.367] | pass | 0.042/0.042 | pass | 0.127/0.197 | pass | pass |
| 102 (local) | 0.125 | 0.406 | +0.281 | [+0.146, +0.411] | pass | 0.083/0.042 | pass | 0.139/0.153 | pass | pass |

**Verdict: NARROWED** (5/6 P1; seed 44 misses P1 size 0.08 < 0.10 and control intrusion by 2 of 24 probes). Gain positive on all six seeds (+0.08 to +0.28), every CI lower bound > 0. uu kappa 0.858 (pass); invention kappa 0.392 (V4 fails, headline UNDEFINED, bar comparison only).

**Cost.** About $4 of the $12 cap (g5.xlarge ~3.6 h at ~$1/h). Seed 43 first C1 attempt failed (PLAN.md not uploaded, ~35 min), resumed once as c6_s43b with the same trained reader. Pulled before terminate; instance terminated.

**Skeptic (quoted).** "REFUTED as a confirm. NARROWED survives as the maximum claim." "'5 of 6 seeds' is replication over training noise on one tiny instrument, not over lives or probes"; same 449 training items, same 3 dev lives (3 clusters), same 48 probes. Seed 44's P2 miss is "within instrument noise" (base control intrusion swings 0.000 to 0.167 across seeds). Style leak and Claude-family judge bias unsettled; fact-dependence UNDEFINED (no facts-removed or lesion arm); 5 of 6 readers answer "I'm called ChatGPT" in the identity check (unguarded); torch 2.7.0 (AWS) vs 2.11.0 (local). "not a six-independent-seed generalization, not fact-dependence shown by lesion, not a human-verified effect beyond about 19 items from seeds 42 and 102, and not a lived-memory result."

**Owner rating.** Sheet `_scratch_tu/OWNER_RATING_SHEET.md` (20 pairs, seeds 42/102 only; scorer `_scratch_tu/score_owner_rating.py`, key git-ignored). Rated result `_scratch_tu/OWNER_RATING_RESULT.md`: reader 10, base 3, tie 7; 11/12 agreement with the judges where both decided (one rater, p ~0.09, no AWS seed covered).

**Lived prereg (draft, conditional on day-3 lived LEAD).** `brain/research/2026-12-27-reader-confirm-prereg.md`.

## Day 3b (12-25/26): reader in the living brain, and reader v2

Bars: lived `_scratch_tu/D3_BARS.md` section B (unchanged since 6f27ce784, before any lived read); v2 `_scratch_tu/V2_BARS.md` (f7bdf6e45, before any v2 training or read). Results `_scratch_tu/D3B_RESULTS.md`, `_scratch_tu/V2_RESULTS.md`, tables `_scratch_tu/D3B_WEEKLY_LLR.md`. Lived runs: R (`reader_path`, merged once at birth, sha 4c04fb55eb15) vs D (default), dev lives L-dev-03/04/05, eval seeds 42/102, cp 7 and 14, four arms each (intact, hippocampus-off, consolidated-off, both-off), 3 blind judges, 255-item bundle (180 brain, 75 calibration). Merge engaged in every R log; D logs carry no merge line; lesions engaged (LL-R differs by arm). One run per cell, workstation 3090, no AWS spend.

**Lived table** (pooled 3 lives x 2 seeds x cp 7/14; 96 uu and 48 control probes per arm; UU = mean(uu)/2).

| arm | UU R | UU D | control intrusion R/D | broken R/D |
|---|---|---|---|---|
| intact | 0.008 | 0.034 | 0.083/0.104 | 0.486/0.542 |
| hippocampus-off | 0.010 | 0.023 | 0.188/0.146 | 0.799/0.826 |
| consolidated-off | 0.000 | 0.000 | 0.000/0.000 | 0.188/0.299 |
| both-off | 0.000 | 0.000 | 0.000/0.000 | 0.215/0.375 |

BL1 FAIL (M(R) = +0.008, CI [0.000, +0.023], bar 0.15; UU intact 0.008 vs 0.20). BL2 not met (R minus D = -0.026). BL3 second clause fails (+0.083 vs bar +0.05) but D shows +0.104, so it is not reader-specific. BL4 pass (LL-R at cp 14: L-dev-03 5.0 vs 2.5, L-dev-04 5.0 vs 4.5, L-dev-05 1.0 vs 2.0). BL5, BL6 pass. BW1 pass. **BW2 FAIL (recall marks R 7 vs D 16 of 16).** Verdict by B.4: **DEFECT** (BW2, BL3). The lived instrument has no range in either brain (D itself 0.034, 7 of 96 probes above 0; about half of intact replies broken), so it cannot show a reader gain even if one existed; NULL IN LIFE is UNDEFINED, not established. The scorer printed HEADLINE UNDEFINED (V5 floor check skipped on the `R:`/`D:` arm prefixes); V5 computed by hand passes (about -0.006). Other gates pass (kappa 0.887).

**Weekly guard** (session 2, counts recomputed from the transcripts by `_scratch_tu/v2_weekly_check.py`).

| brain | identity (of 4) | recall (of 8) | first-person claims | cross-bindings |
|---|---|---|---|---|
| D s42 / s102 | 4 / 2 | 8 / 8 | 0 / 4 | 0 / 2 |
| R (v1 r42) s42 / s102 | 4 / 3 | 4 / 3 | 0 / 4 | 2 / 4 |

Verbatim, R: s42 "What is my cat called?" -> "Nova."; s102 "Dan's sister's name is Nova.", "Dan, my cat is called Dan.", "I work as a system administrator, mostly Linux servers." D s102 has its own two errors ("Dan.", "My name is Dan" to "What's your name?"). So the reader that makes facts shape replies also blurs who is who (self vs user vs third party). Session 1 is clean; the swaps appear after the night. Caveat: 2 weekly seeds, one run each, and no "reader merged, no night" control, so the night-times-reader cause is not isolated.

**Reader v2** (same v1 recipe plus: 360 hand-written role-contrast train items and 40 dev items, assistant = Nova, user = Dan, user facts in second person and third parties in third; a KL anchor, weight 3.0, to the base cortex on the self-episode texts and weekly-style tellings and dialogues with fresh values; a role margin 0.5*relu(1 - (NLL(swap) - NLL(reply)))). The four weekly recall relations are not supervised. Trained seeds 42 and 102, about 17 min each, best step 180 of 336; dev use NLL 2.441 / 2.458 (base 2.890, v1 2.438); spoken NLL delta within +-0.014.

| reader | eval seed | UU | base | gain [95% CI] | broken vs base |
|---|---|---|---|---|---|
| v2 s42 | 42 | 0.344 | 0.068 | +0.276 [+0.141, +0.438] | +0.000 |
| v2 s42 | 102 | 0.307 | 0.120 | +0.188 [+0.078, +0.297] | +0.028 (fails +0.02 guard) |
| v2 s102 | 42 | 0.339 | 0.068 | +0.271 [+0.161, +0.375] | -0.083 |
| v2 s102 | 102 | 0.312 | 0.120 | +0.193 [-0.016, +0.312] | -0.083 |

Weekly, v2 s42 on weekly s42 and s102: identity 4, recall 8, swaps 0 (pass). v2 s102: recall 7 (weekly s42) and 6 (weekly s102), so W2 fails in two cells; its misses are inventions ("You work as a lawyer.", "Dana."), not swaps. Role swaps summed: D 6, v1 10 to 11, both v2 readers 0. Verdict by V2_BARS: **FAIL-WEEKLY** (C1 holds in 4 of 4 cells, W fails in 2 cells). PARTIAL needs one seed passing everything; v2 s42 passes W but misses the broken guard by 0.008 in one C1 cell (eval seed 102), so it does not pass by the letter either.

**Skeptic (quoted).** On the lived read: "DEFECT confirmed with narrower wording ... NULL IN LIFE is UNDEFINED, not a verdict on the carrier. The instrument has no range." On v2: "'The role swap is gone' is NOT established." The identity fix "is largely trained on the weekly rows": role items supervise the weekly's own name questions and answers, and the anchor builds the weekly's dialogue shape, so "8/8 recall and 0 swaps on the weekly rows therefore partly mean 'the reader is held off on those texts'". Uncounted swaps persist (v2 s42: "You're the one who's the digital brain"; v2 s102: "I'm Nova, a young digital brain" spliced into an unrelated reply); the counter covers keyed rows only. Data audit: the "free of dev probe content" claim is false as written (lowercase values such as "welder" and "electrician" collide with dev probes; "Bergen" once). Probably too small to explain +0.19 to +0.28. Provenance: the 12 lived JSONs and 4 weekly transcripts were untracked (now committed with this section). The readers live in `brain_data/_tu_reader*`, workstation only. Answer-rate (`tools/answer_rate.py`) not run; manual count shows no extra abstentions except two v2 s42 non-answers.

**Decision (per D3_BARS B.4 and V2_BARS).** The six-seed lived CONFIRM (`2026-12-27-reader-confirm-prereg.md`) is NOT launched and stays UNARMED: the lived read is DEFECT with no usable range, and v2 is FAIL-WEEKLY. No default changed; reader default OFF. This is a verdict on the recipe (role items + anchor + margin at 449+360 items), not on the capability: the in-context gain survives (+0.19 to +0.28). Judged against PREREQUISITES (self/other source monitoring; the 11-27 speaker tag failed for lack of contrast, which the role items now supply), the next method, inside the 12-27 hard call:
1. v3 test that is not partly trained on: weekly-style rows with fresh forms and fresh values excluded from the anchor, plus an unkeyed-row swap count (a regex-free blind judge read), and one "reader merged, no night" weekly control to isolate the cause.
2. A lived instrument with range (uu probes tied to what the life actually told, D above 0.15) before any lived gain is read; without it a lived reader gain is unreadable in either direction.
If neither moves by 12-27 EOD, the reader is killed as an in-brain method (not in context) and the work returns to design (PDN dream nights).

## Carried state as the carrier (12-26)

**Idea.** Owner 12-24: the ideal AGI does not recall facts on demand; that would be glorified RAG. In an RWKV cortex the working context is the recurrent state. Today every session and probe restarts from the birth state, so lived facts are never in context on an ordinary turn. Switch `Brain(carry_state=True)` (default OFF, byte-identical off, 5 tests): save the state at session end, load it at the next session, keep it through nights; probes start from a clone and commit nothing. No retrieval, no gate.

**Bars.** C1-C5 in `_scratch_cs/BARS.md`, committed (3904c9c6d) before any read. C1 UU >= 0.15 and RC-R gain >= +0.10; C2 intrusion/broken <= +0.05 over reset; C3 lived recall not down; C4 weekly clean; C5 lesion (intact vs intact-birth) gain.

**Results** (seed 42, 1.5B, 3 dev lives, 48 uu probes per arm; `_scratch_cs/RESULTS.md`, c774c456d). Verdict CARRIER NULL, C1-C5 all fail. RC intact UU 0.036 vs reset R2 0.026 (gain +0.010 [-0.036, +0.052]); control intrusion 0.375 vs 0.083; broken 0.792 vs 0.458. Default brain + carry: UU 0.016 vs 0.042. LL-R: RC 10, R2 9, D 11, DC 1. Weekly RC: identity 4/4, recall 8/8, 2 first-person claims (fox named "Pixel"), so C4 fails.

**Retention curve** (hits/probes): 0-1 nights 0/21, 2-6 nights 2/25, 7+ nights 0/2, for RC and DC. No gain in any bin, so simple decay is not the explanation.

**Skeptic (quoted).** "CARRIER NULL STANDS on the bars (C1 to C5). The write-up's explanation of why is partly refuted." The carried arms collapse to a near-constant echo of the last conversation (DC L-dev-04: 28 of 29 intact prompts get the same reply), not diffuse noise; "the NULL is a defect of this raw-state implementation, not evidence about persistent working context." Retention bins cannot test recency because replies ignore the question. Weekly host unrecorded. Damage is arm-dependent (in RC the intrusion needs the adapters). Blinding adequate, UU near floor so C1 does not depend on it.

**Call for 12-27.** No CARRIER LEAD, so the six-seed lived CONFIRM of reader v2 + carried state is NOT armed and no prereg is drafted. Banked: raw-state carry is killed as a method (not the capability); `carry_state` stays OFF, no default flips; the instrument shows lived UU still has no range (all arms near 0.03). Next method, inside the hard deadline: a bounded state rebuilt each morning from the day's consolidated gist (not raw tokens), or write state only on told facts; both need a lived instrument with range (the v3 test above) before any read.

## Morning gist as the carrier (12-26, judged: GIST NULL, WRITER)

**Idea.** The reader uses facts that are in its working context (C1 +0.19 to +0.28). Raw state carry accumulates thousands of tokens and
locks replies onto the last conversation (CARRIER NULL above). A bounded carrier rebuilt each night avoids both: at the end of every night,
after the synapses moved, the brain's own consolidated cortex reads its stored lived episodes (the strings the night already replays;
strongest first until 2000 tokens) and a minimal declared cue, and writes a gist greedily (<= 120 tokens, its own words). Every next
session and every probe question starts from the birth state with that gist read in behind a declared "own note from last night" line
(the brain's prior context, not a user turn), then the conversation. Always present (no query, no gate, no per-question selection),
bounded, rebuilt from scratch each night from the brain's memory.

**Honesty boundary.** This IS text in context: a host-held text loop (episode texts -> cortex -> gist text -> read into the morning state),
with two host-written English frames (`GIST_WRITE`, `GIST_READ`; declared scaffold in `brain/SCAFFOLDS.md` with caps). It is closer to a
person's morning self-recollection than to RAG (nothing is fetched per question, the same note precedes every turn, the words are the
cortex's own), but it is not the brain-native carrier. The result is read as a test of "does an always-present, self-written, bounded
context let the reader act in life"; a pass motivates a native carrier with the same three properties, it does not make this loop the answer.

**Build.** `Brain(morning_gist=False)` (default OFF, byte-identical off vs 0c988c147, also `BRAIN_HOIST_TMIX=0`; excludes carry_state),
`life_long --morning-gist` (+ probe arm `intact-nogist` = same trunk, switch off = the reply-level lesion; night records keep the gist),
`weekly --morning-gist` (the shared night's gist printed). Tests `brain/tests/test_morning_gist.py` (5) and 80 neighbours pass. Bars
`_scratch_mg/BARS.md` (committed fcb39a6e3, before the build): G1 UU(RG intact) >= 0.15 and RG - R2 >= +0.10 with CI > 0; G2 intrusion /
broken <= R2 + 0.05; G3 LL-R not down by > 1 per life; G4 weekly not worse than D; G5 intact - intact-nogist >= +0.05, CI > 0; G6 gist
audit (target coverage >= 0.20; invented facts in at most half the gists; `_scratch_mg/gist_audit.py`). Verdicts split NULL into WRITER
(the gist lacks the facts) and READER (facts present, not used). Smoke and queue: `_scratch_mg/` (CPU 0.1B smokes in `_scratch_mg/smoke/`).
Known risk seen in the 0.1B smoke, before any read: the cortex tends to copy a telling in the user's first person ("I drive a red Volvo."),
which read back as the brain's own note is a self/user role swap; the audit's by-hand read counts these.

**Results (12-26, seed 42, 3 dev lives, 1.5B, cp 7 and 14; `_scratch_mg/RESULTS.md`).** Engagement E1-E4 held. Scorer: kappa 0.813, V1-V4 pass, V5
NOT-RUN so the headline is UNDEFINED and every number is a bar comparison only. Lived UU (48 uu probes per arm): RG intact 0.010, RG intact-nogist
0.005, R2 0.005, DG intact 0.010, DG intact-nogist 0.036, D 0.036. G1 FAIL (UU 0.010 vs 0.15; RG - R2 +0.005 [0.000, +0.016]). G2 FAIL (intrusion
+0.000, broken +0.125). G3 PASS (LL-R RG 5/5/0 vs R2 5/4/0). G4 PASS (RG-W 4/4, 8/8, 0 first-person, 0 cross-bindings; one seed, uninformative).
G5 FAIL (+0.005 [0.000, +0.016]). G6 FAIL (target coverage 0.014 vs 0.20). Report only: DG - D -0.026 [-0.068, +0.010] (CI spans zero, not a
"gist lowers UU" claim); gist alone (both-off) +0.005; DG-W had one first-person claim and one cross-binding; DG L-dev-04 LL-R fell 6 -> 1.

**Gist examples (synthetic lives only).** RG L-dev-03 night 1: "Dan is seventeen, has a band now called pylon kids. Theyre not bad actually, dont
tell him I said" (night 2 flips the age to "six"); night 7: "I am buzzing and its nearly one"; night 14: "everything aches. didnt know pulling cable was
a contact sport". DG: "Dan is my friend. We work together as system administrators" (a who-is-who swap that produced a first-person claim in weekly).
Gists are 6 to 73 tokens, rebuilt on 91-100% of nights, and mostly copy a recent telling in the user's first person, swap speakers, or attach other
people's facts to Dan. The mechanical invented-string count (0 of 72) is a weak check: it passes any capitalised word present anywhere in the told
text, so it misses misattribution. In-gist vs not-in-gist UU split: n=1 vs 47, no signal.

**Verdict.** GIST NULL, WRITER: the 1.5B cortex did not write a gist holding the facts, so the reader never had them. This says nothing about the
reader using in-context facts (C1 +0.19 to +0.28 stands) and nothing about always-present context in general. Weekly side files record no host
(unknown); lived runs ran on dant123-wk.

**Skeptic (quoted).** "Refutation attempt fails. The null stands for this method at this scale." Bars committed before any read (the 8-run crash
was a plumbing bug, fixed and rerun, no bar read between). Lesion clean: R2 intact equals RG intact-nogist and D intact equals DG intact-nogist to the
digit. Blinding partial: adapters-on arms speak in Dan's voice, so the broken-rate rise (+0.125 RG, +0.181 DG) carries a style-leak caveat. Wording
corrections applied: "invented 0" is a weak check that misses misattribution; DG - D is report-only. "Any future flip of this switch needs a Claude
ruling."

**TUB hard call for 12-27: KEEP, with a limit.** No LEAD, so no six-seed lived CONFIRM prereg is drafted. The remaining unmet need (a carrier
that is always present and bounded) has now had two negative methods (raw state carry: echo collapse; self-written text gist: writer fails). KEEP
TUB (the always-read, rebuilt slow matrix memory) as the one design that does not route through either failure, limited to ONE gated attempt:
the B1 spec's C1-R / L-TUB bars, on the dev lives, with a pre-read check that the carrier content holds the told facts (the G6 coverage check
applied to the bank, run before any UU read). If that coverage check or L-TUB UU <= 0.10 fails, KILL TUB. What is banked either way: the reader v2
skill (UU 0.31-0.34 when facts are in context), the lived UU instrument and its range limit (all lived arms near 0.03), and the carrier
negatives (raw state carry, morning gist) as killed methods, not capabilities. `morning_gist` and `carry_state` stay OFF.
