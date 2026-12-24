# Prior-art map: multi-night consolidation without collapse (2026-12-24)

Method: web search + abstract/page fetches only, no downloads. Confidence tags: [F] = fetched page read, [S] = search snippet only (unverified numbers, authors' own claims). Several 2026 preprints are not peer reviewed. Question: what is TAKEN vs UNSHOWN for a deployed LM that consolidates free conversation every night for 30+ nights, keeps its own voice, and keeps facts with the retrieval store ablated.

## 1. Per-area map (behaviour shown, scale, sequential sessions)

| Area | What is actually demonstrated | Scale | Sequential sessions |
|---|---|---|---|
| O-LoRA / InfLoRA / SLAO (orthogonal or merged LoRA) [S] | Task-level retention on classification/NLU benchmarks; plain sequential FT collapses (~28.5 avg on standard CL benchmark, ~7.4 on the 15-task "large number of tasks" order); O-LoRA/SLAO reduce forgetting; SLAO keeps one adapter of constant size | 0.2-7B (T5, Llama-2-7B-chat); InfLoRA is mostly image models | 4 to 15 tasks (SuperNI longer). Tasks are labelled benchmark datasets, not free conversation; no voice measurement |
| EWC / L2-SP / KL-to-base [S] | LoRA "learns less, forgets less" than full FT (Biderman 2024); weight decay/dropout no better than full FT; EWC-LoRA (ICLR 2026) +8.9% over vanilla LoRA | 7B | few tasks. No study of weight penalties over dozens of sessions of free text |
| Rehearsal / generative replay (SSR, SERS) [S] | Self-synthesised rehearsal matches real-data rehearsal on task benchmarks; synthetic samples cover tasks poorly (SERS motivation) | 7B | handful of tasks |
| Lifelong knowledge editing (MEMIT/ROME, WISE, ENCORE, WikiBigEdit) [S] | MEMIT/ROME/R-ROME near-zero within ~250 sequential edits; WISE (side memory, retrieval-like routing) to thousands; ENCORE up to 10,000 edits; WikiBigEdit: retrieval + continual FT with merging beat editors at scale, still forgetting | 7-8B | edits, not nights; edit = structured triple, not conversation |
| Self-edit continual (SEAL, STABLE) [S] | Self-generated finetuning data lifts knowledge incorporation; SEAL authors report earlier tasks decay as edits accumulate (catastrophic forgetting not solved); STABLE adds gated LoRA | 1-8B | tens of edits at most |
| Sleep-like consolidation, 2026 preprints | "Language Models Need Sleep" (Behrouz et al., 2606.03979) [F]: nested-memory architecture "Hope", consolidation stages, sequential class-incremental, SQuAD knowledge incorporation, ARC, math; no count of sleep cycles, no free conversation. Lee et al. 2605.26099 [S]: context to fast weights in SSM blocks, clear KV cache. Sleep-Wake (Zenodo, Feb 2026) [F abstract]: 3B 4-bit LoRA on 8GB laptop, "measurable memory formation", narrow LR window ~1e-4, spaced repetition helps, cycle count unstated, wake store in context. Dennis et al. 2605.24657 [S]: weight consolidation retains 80.4% vs 36.8% for compaction after 3 cycles (authors' own numbers); LatentEvolve 2509.24771 [S] | 1-8B | 3 cycles best stated; mostly unstated; facts/fabricated or benchmark data, not open dialogue |
| Complementary learning systems in LMs (CLAM 2611.20759, Cortex 2610.20399, EVAF 2606.29916) [S] | Hypernetwork-to-adapter state + episodic buffer: parametric consolidation adds +7 to +11 on top of buffer (buffer present, i.e. additive not substitutive); Cortex: context distilled into FFN via KL; EVAF: test-retest of LoRA writes | small-mid | per-session, short horizons; no store-ablated multi-week result found |
| Model collapse from own data | Replace-with-own-output collapses; accumulate real+synthetic stays bounded (Gerstgrasser 2404.01413, theory + several model types); fixed-compute-budget case in between (Kazdan 2410.16713); fresh real data delays but fixed real data cannot prevent (reviews) [S] | small LMs/VAEs/diffusion, some 7B | 5-10 generations typical |
| Persona/identity drift from FT on user text | SPRInG (Gemma-3-4B, LoRA r8, 5 periods, replay buffer 50, BM25 retrieval + logit interpolation) [F]: beats CL baselines on ROUGE for abstract/review writing; no forgetting metric. CharLoRA/QuirkyMind/PsPLUG [S]: adapters hold style; FT suppresses idiosyncratic quirks; prompting drifts over long context. DRIFTLENS (2607.02374) [S] measures memory-induced drift | 4B | 4-5 periods; the "persona" is the user's writing style being imitated, not the system's own voice staying its own |

## 2. TAKEN ground (shown; do not redo)
1. Plain sequential LoRA/FT on many labelled tasks forgets badly; orthogonal subspaces, constant-size merged adapter (SLAO/O-LoRA), EWC-on-LoRA, replay all help on 5-15 task NLU benchmarks.
2. LoRA forgets less than full FT; weight decay/dropout/L2 alone are not enough (Biderman).
3. Model collapse on own data: replace collapses, accumulate (keep real data) bounds error. Our fixed-budget nightly retrain sits in Kazdan's middle regime.
4. Sequential structured-fact edits to thousands (ENCORE, WISE), parametric editors collapse by ~250 edits unregularized.
5. Self-synthesised rehearsal substitutes for stored old data on benchmark tasks.
6. Context-to-weights consolidation beats context compaction for a few cycles (stated by authors), and consolidation on top of an episodic buffer adds a few points (CLAM).
7. Per-user adapters can imitate a user's style for a handful of periods (SPRInG), usually with retrieval.
8. Naming/framing: "sleep", "CLS", "dreaming", "nightly LoRA" are already published; novelty cannot rest on the metaphor.

## 3. UNSHOWN (no source found; the aim for D1/D2)
U1. A deployed LM consolidating FREE CONVERSATION (not labelled tasks, not curated facts) every night for 30+ nights. Longest sequential session counts found: ~15 tasks (CL benchmarks), 5 periods (SPRInG), 3 cycles (Dennis), unstated (Sleep-Wake, Hope). We have 29 nights (life L-dev-04).
U2. Keeping the system's own voice under that regime: the user-text-to-adapter literature measures matching the user's style, and no one measures the failure we saw (replies speaking AS the user in first person, mean reply 31 -> 7 words by day 40). Unmeasured, hence unsolved, not "solved by LoRA".
U3. Facts retained with the retrieval/episode store ablated after many nights. All found consolidation papers either keep the buffer/context (CLAM additive, SPRInG retrieval interpolation, Sleep-Wake facts in context) or test over few cycles. Retention-in-weights alone beyond a few cycles: unshown. (Our consolidated-off arm: ~60 words normal, 0/39 recall.)
U4. Joint criterion: voice + facts-in-weights + general ability, all three at night 30+. No paper reports all three.
U5. Retention curves through nights (our R 0.375 day14, 0.091 day25, 0.128 day40): no published curve of recall vs nights for free-conversation consolidation to compare against; the 11-19 design prediction (dilution/drift) is consistent with replace/fixed-budget collapse theory but nobody measured it on a conversational LM.
U6. Supersession (update a told fact in free text) surviving nights in weights: editing literature handles triples with retrieval/routing; free-text correction unshown (matches our prior U4 gap).

## 4. Implications for the round (not verdicts)
- Gerstgrasser/Kazdan say the lever that bounds drift is data composition: accumulate real data, never train on own replies alone. Check what our nightly mix contains: own generated replies (and user turns as targets, which would explain speaking AS the user) vs retained real/base-distribution text. Known technique = plumbing; the novel part is a brain-native way to pick what to keep.
- Tasks in the literature are labelled with task IDs; our night is unlabelled, so O-LoRA/InfLoRA subspace allocation has no natural unit. Any "one subspace per night" variant is a 30-adapter growth problem (SLAO shows merging into one adapter with order sensitivity).
- Do not retest: orthogonal/merged LoRA per night, EWC/L2/KL-to-base as the main lever, plain self-rehearsal, "sleep" as a metaphor. These are taken or at best incremental on benchmarks.
- Caveat: counts in [S] rows are from search snippets, not paper reads; check any number before citing in a result.

## Sources
O-LoRA arxiv.org/abs/2310.14152; InfLoRA 2404.00228; SLAO/Merge before Forget 2512.23017; EWC-LoRA 2602.17559; LoRA Learns Less 2405.09673; SSR 2403.01244; SERS (NeurIPS 2025 poster 116466); WikiBigEdit 2503.05683; WISE 2405.14768; Lifelong editing regularization 2502.01636; SEAL 2506.10943; STABLE 2510.16089; Sleep (Behrouz) 2606.03979; Sleep (Lee) 2605.26099; Sleep-Wake zenodo.org/records/18778760; Dennis 2605.24657; LatentEvolve 2509.24771; CLAM 2611.20759; Cortex 2610.20399; EVAF 2606.29916; Gerstgrasser 2404.01413; Kazdan 2410.16713; self-consuming loop 2311.16822; SPRInG 2601.09974; DRIFTLENS 2607.02374.
