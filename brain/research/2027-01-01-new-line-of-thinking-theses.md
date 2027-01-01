# Five lenses: theses and adversarial reviews (2027-01-01)

## neuro

### Thesis

**Thesis: consolidation as a reconsolidating write into the cortex's own schema**

**1. The wall.** A language model can absorb a new fact and act on it everywhere only while the fact is in its context. Writing a trickle of experience into weights produces associations that work only in the frame they were trained in. The new value sits beside the old one, and the fact does not spread to related questions.
- RippleEdits (Cohen et al., TACL 2024) found that editors change the target fact but not related ones. A plain in-context baseline scored best.
- Padmanabhan et al. (NeurIPS 2023) distilled entity definitions into weights and still report "a robust gap" between having the fact in context and having it in weights.
- The industry gets around this by keeping the fact in context (RAG, long context, memory agents), which is the "glorified RAG" you ruled out.
- Our own record shows the same wall. Fact in context, UU .34; lived brain, .008 to .034. After sleep at 2.9B the brain still gave the old value for updated facts; switching the adapters off removed it.

**2. Why both tracks stalled, in neuroscience terms.**
- Tse et al. (Science 2007) showed that fast neocortical learning is real, but only when a schema already exists. A new item trained once became hippocampus-independent within 48 hours.
- McClelland (2013) modelled why: an item that fits a schema needs only a small change along directions the cortex already uses.
- **The pretrained track** had the schema but never wrote into it. Sleep rehearsed episode text by gradient descent. The cortex learned to say the episode again, in its original frame, in the user's voice, and on top of the old value. That is rehearsal, not assimilation. Nothing in the loop resembles reconsolidation (Nader 2000; Sevenster 2013 showed that prediction error is needed), so superseded episodes kept being rehearsed as if still true.
- Dream nights v2 had the right situations but the wrong write. Distilling at the output level let gradient descent settle on stock replies: identical targets on up to 78% of a night's items.
- **The from-scratch track** broke Tse's precondition. With no schema, every fact is a poor fit and is learned slowly, so the track fell back to racing on LM loss, where scale wins. This failure was predictable from the prerequisites. It says nothing against growth itself.

**3. The new line of thinking.**
- **Core idea in one sentence:** sleep should rewrite how the cortex perceives the situations where a memory matters, not rehearse the memory.
  - At night the hippocampus replays each new episode into situations the cortex dreams up itself.
  - Where the episode changes what the cortex would do (the prediction error), a local write makes the cortex, with no fact present, form there the internal representation it forms after reading the fact.
  - The write replaces whatever it formed before.
- **Mechanism class:** schema-assimilating, error-gated local plasticity in the cortex itself, with no side store and no adapter.
  - RWKV's channel-mix layers are sparse key-to-value memories.
  - The key is the cortex's own representation of a situation of use, such as "planning Saturday".
  - The value is the gap between the hidden state with the episode reinstated and the hidden state of the current cortex.
  - The write is a closed-form, covariance-protected delta-rule update over a band of layers.
  - Because the target is the gap against the current cortex, an update automatically erases the old value at those keys. Functionally, that is reconsolidation.
- **What is plumbing and what is claimed.** The rank-one / MEMIT-style write is known technique (taken ground in our map). The claim is the behaviour: facts told in passing in lived conversation, the store deleted, the fact then shaping unasked replies in new situations, and corrections cleanly replacing old values over many nights without losing the voice. I found no one who has shown this.
- **Why this can avoid our earlier failures.** The write has no output-level gradient, so stock replies cannot be learned. The keys are situations, not the telling frame. Sun et al. (Nature Neuroscience 2023) argue that consolidation must be gated or it overfits; here the prediction-error gate writes nothing where the fact does not matter.

**4. The first sign, and the smallest build.**
- **What you would notice:** you mention on Monday that you went vegetarian, having talked about steak the week before. The episodic store is then wiped. On Wednesday you ask "what should I cook tonight?" and the reply avoids meat without reciting why. Later, when you correct a fact, the old value never comes back.
- **Build:** one 3090, the 1.5B cortex (or 2.9B in shared mode, about 10 GiB).
  - **Day 0, a few GPU-minutes:** oracle test. Patch only the channel-mix outputs of one layer band with the exact fact-induced deltas on the dev UU probes. Does this reproduce the in-context effect?
  - **Day 1:** write from about 200 dreamed situations (the existing G2 sampler), gated by KL between with-episode and without-episode. Test on held-out real probes with paired log-odds. Controls:
    - an irrelevant fact;
    - shuffled keys;
    - Padmanabhan-style LoRA distillation at equal compute, the taken method, which this must beat;
    - Norwich-to-Leeds revision pairs in frames never written.
  - **Days 2–3:** a 7-night mini-life with the hippocampus deleted after each night. Then your own chat.

**5. Quick falsifiers.**
- The Day-0 oracle recovers less than half of the in-context log-odds gain: the channel is dead and the thesis fails.
- On held-out probes the gain is under a third of the in-context gain, or no better than LoRA distillation: the keys are frame-bound, the same wall relocated.
- Intrusion on irrelevant probes is at least half the relevant gain.
- The stale answer still appears in at least one of five held-out revision frames.
- After 7 nights, held-out NLL is worse by more than 0.05.

**6. Nearest prior art, and what differs.**
- **Dherin et al. 2025 and Mazzawi et al. 2025** show that a context's effect equals an implicit rank-1 MLP patch. Mazzawi et al. condense it into a reusable "thought matrix" for knowledge injection.
  - They key the patch on the prompt and query.
  - Here the keys are the brain's own predicted situations of use, the write corrects against the current cortex (revision), it runs nightly over a lived life with the store deleted, and it is scored on uncued use in dialogue on a recurrent model.
  - I read only their abstract; their evaluation is unchecked.
- **MEMIT / ROME** use subject-token keys and values optimised toward a target object, and RippleEdits shows they do not spread. Here the values come from the cortex's own understanding of the episode, with no target text.
- **Padmanabhan 2023, Cartridges and our dream nights v2** are output-level distillation on contexts generated from the document.
- **Fast weights / Titans**, which you excluded, are decaying or separately trained modules. This is a permanent write into the pretrained weights themselves.

**7. Honest odds and the biggest risk.**
- The Day-0 channel works: about 50%.
- Held-out transfer, given that the channel works: about 30%.
- The whole behaviour visible in your own chat within a week: about 10%.
- **Biggest risk:** the situation representation at one layer is still surface-bound. The frame-locking wall would then move into the keys instead of going away. RWKV may also carry the in-context effect mainly through its time-mix state, which a channel-mix write cannot reach. The Day-0 oracle tests that second risk directly.

Source checks: Tse 2007, Sun 2023, Padmanabhan 2023, RippleEdits, Dherin 2025 and Mazzawi 2025 were checked by web search or abstract fetch. McClelland 2013, Nader 2000 and Sevenster 2013 are cited from memory and were not re-checked this session.

Files behind the in-house numbers:
- /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_f2/s29/NOTES.md
- /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_dn/RESULTS.md
- /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_ro/REPLAY_RESULT.md
- /home/dant123/Projects/sim/_scratch/wt-mixday/brain/research/2026-12-26-dream-nights-v2-design.md
- /home/dant123/Projects/sim/_scratch/wt-mixday/brain/research/2026-12-17-update-wall-oqr-design.md (the earlier reconsolidation attempt, killed because off-slot suppression did not carry over)
- /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_arch/prior_art_uncued_use_2026-12-25.md

Sources:
- [Tse et al. 2007](https://pubmed.ncbi.nlm.nih.gov/17412951/)
- [Sun et al. 2023, Go-CLS](https://www.nature.com/articles/s41593-023-01382-9)
- [Padmanabhan et al. 2023](https://arxiv.org/abs/2306.09306)
- [Cohen et al., RippleEdits](https://aclanthology.org/2024.tacl-1.16/)
- [Dherin et al. 2025](https://arxiv.org/abs/2507.16003)
- [Mazzawi et al. 2025, Transmuting prompts into weights](https://arxiv.org/abs/2510.08734)

### Review

**Verdict: PROMISING-WITH-FIXES.** The behaviour is worth testing, but the mechanism is not new. It combines taken methods with one method we built ourselves and parked, and the proposed tests are weaker than they look.

**(a) Prior art**
- **Deep Context Distillation** (Caccia et al., COLM 2025, arXiv 2503.08727) already trains the cortex to match, at each layer, the hidden states of a teacher that has the document in context, while the student does not. That is the thesis's value, "hidden state with the episode minus hidden state without", trained through LoRA. The authors report it beats next-token training. It is the nearest taken method, and Padmanabhan is the weaker comparison.
- **ICE** (Qi et al., 2406.11194) aligns the no-context model to its own with-context distribution. Its targets are self-induced, so training against the current model overwrites the old value. The thesis's "reconsolidation" is this same property of a least-squares fit against the current model, relabelled.
- The write itself is MEMIT / AlphaEdit, which the thesis admits.
- **Propagation fails:** MQuAKE and RippleEdits show edited facts do not carry to related questions. PropMEND (2506.08920) only roughly doubles multi-hop accuracy, and it needs a hypernetwork trained for that.
- **Sequential collapse:** our multinight map says MEMIT-style editors fall to near zero within about 250 sequential edits.
- **Still unshown, as far as I found:** a fact told in passing in lived dialogue, the store deleted, the fact then shaping unasked replies, and revisions holding over many nights.

**(b) Our own record**
- **The mechanism is already ours.** `kv_write` (6c64ba125, 11-28) is a closed-form, decorrelated outer-product write into the channel-mix value path. Its values are the cortex's own in-context residual differences.
  - At 0.1B the told text was stored (target NLL 6.20 to 1.50), but questions barely retrieved it. Recall was 2/12, exactly the bar, and the file calls it a "form limit (questions not stored)".
  - The 1.5B write-layer test was built (6427fe1d4) and never run (HANDOFF: "parked").
  - So the only new parts are keys taken from dreamed situations and the KL gate.
- **Keys already failed once.** Silent-engram Step 0 (12-03): residual-cosine keys at one layer "does not select a fact at 0.1B or 1.5B". That is the thesis's stated biggest risk, and it has already happened.
- **Reinstatement is a weak teacher.** `_scratch_ro/REPLAY_RESULT.md`: with the oracle episode reinstated into a fresh state, the 1.5B cortex reads out only 7/26 and 8/26. A value built from "episode reinstated" inherits that ceiling. The teacher must be the fact text in context, where UU is .34.
- HSW KILL (12-24): content written into full-forward weights did not reach a frozen speaker. That argues against a band write working without downstream layers also changing.

**(c) Feasibility**
- Yes, in days on one 3090: the harness exists and the Day-0 oracle takes GPU-minutes.
- **Day 0 is close to tautological as written.** Patching a band's outputs with the exact fact-induced deltas on the probes mostly replays in-context computation, so a pass says little. Keep it only as a wiring check; the Day-1 held-out test should decide.
- **Power is marginal.** The in-context ceiling is UU .34, so the one-third bar is about .11. With around 48 judged probes that is borderline, so use paired log-odds plus six seeds before any claim.
- RWKV's time-mix risk is real, but the residual stream does carry the context's effect into the channel-mix inputs, so the key side can work.

**(d) Relabel or proxy?**
- Largely a relabel: DCD's objective, solved MEMIT-style, with ICE's overwrite called "reconsolidation".
- The neuroscience is stretched. McClelland 2013 used interleaved gradient learning, not a one-shot closed-form write. Tse's fast learning still needed the hippocampus at encoding and replay over 48 hours. Nothing here makes the old trace labile when it is reactivated, which is what reconsolidation means. Call it a functional overwrite.
- The dev UU probes are a self-graded proxy; the owner's own chat is the real test.

**Required fixes**
1. The teacher is the fact text in context, not hippocampal reinstatement (30% ceiling).
2. Make two controls mandatory: DCD with LoRA on the same dreamed situations at equal compute, and `kv_write` with keys at the telling position (the 11-28 form). A win must beat both, or the claim becomes "dreamed keys only".
3. Day 0 adds a key check: keys for near-duplicate facts must separate (silent-engram criterion), and a key-to-value map fitted on dreamed situations must transfer to held-out probes.
4. Use the write instead of LoRA sleep, not on top of it. The 2.9B stale answers came from the adapters (adapters-off: stale 0), so stacking leaves that confound in place.
5. Add a sequential-load test: at least 30 nights and more than 250 writes, with held-out NLL and stale answers tracked, to pre-empt the known MEMIT collapse.
6. The stale-answer check must also catch old values that come from the pretrained weights, in frames that were never written.
7. Revise the odds: Day-0 pass about 70% (it tests little); held-out transfer given a pass about 15–20%, given the silent-engram and 0.1B form-limit results.

This is a worthwhile cheap test because it reuses a parked harness and aims at an unshown behaviour. It is not a new line of thinking at the mechanism level. It is the in-house `kv_write` with dreamed keys added.

Sources:
- [Caccia et al., Deep Context Distillation](https://arxiv.org/abs/2503.08727)
- [In-Context Editing (ICE)](https://arxiv.org/abs/2406.11194)
- [PropMEND](https://arxiv.org/pdf/2506.08920)
- [MQuAKE](https://arxiv.org/abs/2305.14795)

Files:
- /home/dant123/Projects/sim/_scratch/wt-mixday/brain/research/2026-11-28-kv-write-prereg-DRAFT.md
- /home/dant123/Projects/sim/_scratch/wt-mixday/brain/research/2026-12-22-write-layer-explore-plan.md
- /home/dant123/Projects/sim/_scratch/wt-mixday/brain/research/2026-12-03-silent-engram-step0.md
- /home/dant123/Projects/sim/_scratch/wt-mixday/brain/research/2026-12-24-hsw-heard-stream-write.md
- /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_ro/REPLAY_RESULT.md
- /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_arch/prior_art_multinight_2026-12-24.md

## theory

### Thesis

THESIS: the brain should keep what it knows on its read path (a state it consults while thinking), not in weights

**1. The wall, stated precisely**

A fact held in context is used through the model's inference. At every token the model's own queries decide whether the fact matters, so relevance is worked out late, over everything the model can represent. A fact written into weights by a gradient step is used through the gradient kernel. To first order, Δf(c′) ∝ K(c′, c_train)·∇ℓ: the fact reaches a new context c′ only as far as c′ looks like the training frame to the network's activations. Relevance is fixed early, when the fact is written. Every weight-writing method turns late relevance into early relevance: fine-tuning, editing, LoRA, replay, and distillation into weights.

This one asymmetry covers each failure mode:
- **Frame-bound facts.** K is mostly surface similarity. Allen-Zhu & Li (2309.14316) find that without paraphrase augmentation, knowledge is memorised but 0% extractable.
- **Reversal curse.** The kernel for A→B does not update the B→A path (Berglund et al. 2309.12288).
- **Ripple failures.** Logical consequences are not close in K. RippleEdits (Cohen et al. 2307.12976) finds that in-context editing beats every weight editor.
- **Interference.** In dense superposed representations, K is not zero for unrelated contexts (McCloskey & Cohen 1989).
- **Retrieval never becomes knowledge.** Its gate is again an early similarity kernel on the query, and the uncued case is exactly the one where the query does not resemble the fact.
- **ICL is general but transient.** Late relevance needs the information in a working set, and that working set is unbounded text.

Lampinen et al. (2505.00661) confirm the asymmetry directly: ICL generalises better than fine-tuning on reversals and syllogisms. Their fix is more data prepared up front, which still works through the kernel.

**What a solution must satisfy.** Let μ be the distribution of contexts in the brain's life and H_t its history. We need a bounded memory m_t with |m_t| = O(1) in t such that:
- KL(p(·|c⊕H_t) ‖ p(·|c; m_t)) ≈ 0 for c ~ μ, including contexts never seen in training;
- later statements supersede earlier ones, as ICL already does;
- the effect is about 0 where H_t is irrelevant.

The first condition is only reachable if m_t is read by the model's own queries. That means it must sit on the read path, not in the weights.

**2. Why both tracks stalled, in these terms**

- **Pretrained track.** Every consolidation step wrote to weights: gradient-replay LoRA, and the dream-nights distillation into LoRA. Dream nights used the same teacher with contexts spread widely, and the hippocampus-off arm scored 0 of 48 uncued asks (`_scratch_dn/RESULTS.md`). That is early relevance behaving as predicted. The stale values at 2.9B have the same cause. The new episode trains new contexts, the old mapping's contexts are never retrained, and weights have no overwrite operation (`_scratch_f2/s29/NOTES.md`). The hippocampus does sit on the read path, but it is gated by cue match and reinstates deltas computed under a different prefix. That fits the roughly 30% read-out ceiling (`_scratch_ro/REPLAY_RESULT.md`).
- **From-scratch track.** At 20–30M parameters there is no in-context reader, so nothing can work out relevance late. Everything was early: counts, e-prop, write layers. VALENCE-2 facts held only in the exact training frame, and two-hop scored 0.08. The late reader is the part that needs scale. So the pretrained cortex is the asset to keep, and the new design belongs in where knowledge lives.

**3. The new line of thinking**

Core idea: weights hold how to think, and a persistent recurrent state holds what is true. Sleep rewrites that state, never the weights, so that reading the state alone reproduces reading the whole relevant life.

Mechanism: an always-on, trained state injection ΔS_L, one per layer and head of RWKV-7's matrix state. It is added at every turn start, with no gate. RWKV-7's state is a delta-rule associative memory read by the cortex's own receptance queries, so facts stored there inherit late relevance. The delta rule also overwrites values by design, which supersession needs.

Each night:

S_{t+1} = argmin_S Σ_c KL(p(·|c; S_t ⊕ E_t) ‖ p(·|c; S)), initialised at S_t.

The sum runs over the day's turns, spontaneous dreams and earlier life turns, and E_t is the day's episodes read as text. After the night the episode store is deleted.

In mechanism class this is state tuning plus context distillation, the Cartridges family. So it is plumbing, not a new part. The claim rests on three things that have not been shown: the behaviour (lived facts used uncued across nights with the store deleted, and corrections that stick); the recursion, where the state is rebuilt from itself plus the day; and the theory's prediction that read-path beats weights on the same data.

**4. First sign, and the smallest build**

- **Sign the owner would notice.** He mentions in passing one evening that he is off dairy. The next day, with the hippocampus store deleted, he asks for dinner ideas. The reply avoids dairy without repeating the fact, and unrelated chat never brings it up. After "I moved to Leeds", the old city never appears again.
- **Build.** Reuse the dream-nights banks, which already hold the teacher's top-64 targets (for example `_scratch/weekly_dn_DVW_s42/_weekly_intact/dream_bank.jsonl`). Replace the LoRA student with ΔS_L, with gradients only into the state, using the 1.5B shared frozen mode.
- **Day 1.** Fit on one night's bank and measure held-out gap closure: the fraction of the teacher-versus-base KL that is closed on held-out uncued probes, state versus LoRA, at matched data and steps.
- **Days 2–3.** 14-day lives on seeds 42, 43 and 44 on the uncued-use probe set (UU), with the hippocampus-off arm and a shuffled-episode arm.

**5. Fast falsifiers**

- **F1 (hours).** Held-out gap closure for the state is no more than 1.5× LoRA's on 3 seeds. That would refute the thesis at this scale.
- **F2.** UU with the store deleted is no higher than the shuffled-episode arm, which would mean a generic bias, not knowledge.
- **F3.** After an update night, the old value appears at least as often as the new one.
- **F4.** After 5 recursive nights, night-1 gap closure falls below 50%, which would mean facts do not compose.

**6. Nearest prior art, and what differs**

- **Cartridges** (Eyuboglu et al. 2506.06266): a KV prefix trained by self-study, built offline over a corpus and tested on QA. Cartridges trained separately collapse when loaded together (2606.04557). Ours is a recurrent state that is lived and rebuilt nightly by recursion, aimed at uncued use and supersession.
- **RWKV state tuning** (2504.05097): tunes the state for a style or task, not a growing body of facts.
- **Prompt Baking** (2409.13697), **SELF-PARAM** (2410.00487) and **Padmanabhan et al.** (2306.09306): distil context into weights, which is the early class this thesis predicts will stay frame-bound.
- **Lampinen et al.:** observe the asymmetry but fix it with more data prepared up front.

**7. Honest odds and the biggest risk**

- P(F1 passes): about 0.45. Cartridges' prefix-over-LoRA result points this way, but I have not verified it from the paper.
- P(the owner-visible sign within a week at 1.5B): about 0.2.
- P(it holds across 30 nights with corrections): about 0.1.
- Scope: this targets the integration wall only. Reasoning and agency are separate walls. It is not AGI.
- Biggest risk: the teacher's ceiling. The cortex's own uncued use with facts in context is .04–.09, or .34 with reader v2, and the state can only match its teacher. After that come state decay and capacity as the fact count grows.

Sources:
- [Prompt Baking](https://arxiv.org/abs/2409.13697)
- [Propagating Knowledge Updates through Distillation](https://arxiv.org/abs/2306.09306)
- [Physics of LMs 3.1](https://arxiv.org/abs/2309.14316)
- [SELF-PARAM](https://arxiv.org/abs/2410.00487)
- [RippleEdits](https://arxiv.org/abs/2307.12976)
- [Lampinen et al.](https://arxiv.org/abs/2505.00661)
- [Cartridges](https://arxiv.org/abs/2506.06266)
- [Cartridges at Scale](https://arxiv.org/pdf/2606.04557)
- [COFFEQA](https://arxiv.org/pdf/2610.12837)

### Review

**Verdict: PROMISING-WITH-FIXES, close to WEAK.** The mechanism is taken ground (the thesis says so itself). The "read path beats weights" prediction has already been shown for asked QA. The theory also has a first-order gap. The claim that survives is a behaviour: uncued use and supersession across nights with the store deleted. That behaviour is unshown (our map U1, `_scratch_arch/prior_art_uncued_use_2026-12-25.md:35`).

**(a) Prior art**
- **Prefix beats LoRA is shown.** Cartridges reports a trained KV prefix beating memory-matched LoRA by 4.5 ChRF and keeping MMLU, where LoRA fell from 54.7 to 45.3 (2506.06266). Novel-WD reports prefix tuning beating LoRA on learning new facts (2408.17070). So F1's "read path > weights on the same data" is partly done already, for asked recall.
- **Close relatives exist.** Context was turned into SSM fast weights during offline "sleep" passes (2605.26099, in our multinight map). MemoryLLM keeps a fixed-size latent memory that is overwritten, read through attention, over about 1M updates (2402.04624). Souping factual knowledge into SSM states is studied in 2505.24033.
- **A possible contradiction.** The reversal-curse paper's appendix B.8 tests prompt tuning. As I recall, the curse persists there, but I did not verify this. If it does, the thesis's core inference fails: a trained state would not inherit ICL's generalisation.

**(b) Record and theory**
1. **The kernel asymmetry does not hold for a trained ΔS.** RWKV reads its state as y = S·r, so a gradient step gives ΔS ∝ Σ err·r(c_train)ᵀ and Δy(c′) ∝ ⟨r(c′), r(c_train)⟩. That is an early similarity kernel on receptance queries, the same class the thesis blames. ICL is general because the fact's keys are computed from the fact's own text. A trained ΔS only gets that if it lands near those keys.
2. **The night objective is close to degenerate.** In RWKV, p(·|c; S_t⊕E_t) is exactly p(·|c; forward(S_t, E_t)). The argmin is simply "keep running the state." It is non-trivial only because ΔS is re-added every turn to beat decay.
3. **The near-analytic solution has already failed.** It failed three times: the TUB W2 bank was KILLED with ID at chance and M ≤ 0 (`_scratch_tu/S0_W2_RESULT.md`). Every-turn reminding reached oracle UU of only .057 against a .25 bar (`brain/research/2026-12-26-every-turn-reminding.md`). Forced reinstatement gave .115, with 50% of replies broken (`_scratch_tu/DESIGN_state.md` §0). The "different prefix" explanation is plausible but untested.
4. **The teacher's signal is small.** UU with facts in context is .057 for 1.5B g1l, .135 for g1n and .151 for 7.2B. Reader v2 raises it to .26–.46. Outside our record, frontier models score only 37–55% on implicit use even with the history in context (PersonaMem-v2). Dream nights distilled a near-empty target: hippocampus-off scored 0/48, and the cued twins only .083 (`_scratch_dn/RESULTS.md`). A new student does not fix an empty target.
5. **The recursion forgets by construction.** The teacher S_t⊕E_t decays what S_t holds while it reads E_t's tokens. Each night therefore distils a partly forgotten version of old facts. F4 may fail by design.

**(c) Feasibility**
The build is yes. A state-only gradient in the 1.5B shared frozen mode is little code, and F1 runs in hours. But F1, as written, measures KL gap closure on the base teacher. A perfect pass there still gives UU around .06–.13, which the owner would not notice. F1 alone is a proxy test. The sign is observable only if reader v2 sits in both the teacher and the student.

**(d) Relabelling**
The mechanism is state tuning plus context distillation, which the thesis admits. The new parts are the framing, the recursion and the target behaviour. Without the fixes below, it drifts back to a self-graded KL proxy.

**Fixes that would make it PROMISING**
1. **Score on UU, not KL.** Make the primary F1 number gap closure on the judged UU instrument. Use a reader-v2 teacher with the facts in context, scored on held-out contexts. Pre-state a kill: stop if that teacher's held-out UU is below .2.
2. **Add an analytic-ΔS arm.** Use the state delta from reading E_t, re-added every turn, as both the initialisation and a control. The trained state must beat it, or this is the closed TUB/reminding line again.
3. **Probe outside the training frame.** Compare trained state, LoRA and analytic ΔS at matched data on paraphrase, reversal and two-hop probes. Point 1 predicts the trained state only reaches contexts whose queries align with the training contexts. Test that directly.
4. **Give the recursion a separate old-life term.** That term should be KL to S_t alone, not to S_t⊕E_t. Report old-fact retention and supersession night by night.
5. **Restate the theory.** Drop "weights are early, state is late." The testable claim is: "a read-path carrier anchored to the facts' own encoded keys generalises where weight writes do not."
6. **Lower the odds.** P(F1 passes against the analytic arm) is about 0.3, not 0.45, given the W2 and reminding results.

Sources:
- [Cartridges](https://arxiv.org/pdf/2506.06266)
- [Novel-WD](https://arxiv.org/html/2408.17070v1)
- [Reversal curse](https://arxiv.org/pdf/2309.12288)
- [MemoryLLM](https://arxiv.org/abs/2402.04624)
- [SSM sleep consolidation](https://arxiv.org/pdf/2605.26099.pdf)
- [SSM state souping](https://arxiv.org/pdf/2505.24033v2)
- [Prefix vs LoRA robustness gap](https://www.emergentmind.com/open-problems/robustness-gap-prefix-tuning-vs-lora-root-cause)

## develop

### Thesis

**THESIS: Learning from your own disagreement (a disequilibrium loop)**

**1. The wall**
Knowledge a model gets after pretraining is stored as associations tied to the frame it was trained in. It is not folded into what the model already believes.
- Facts seen in a single wording are memorised but cannot be extracted. It takes many varied exposures (Allen-Zhu & Li, Physics of LMs 3.1).
- Knowledge added to the weights barely reaches its implications. Padmanabhan et al. (NeurIPS 2023, 2306.09306) report "a robust gap" between putting a fact in context and writing it into parameters.
- New facts are learned slowly and then raise hallucination (Gekhman et al., EMNLP 2024). Ten to 100 contradicting updates can wipe out unrelated knowledge (arXiv 2502.04390).
- Our own case: at 2.9B the brain names the old value after sleep. Facts hold only in the exact training frame. The same cortex uses a fact uncued when it is in context (`_scratch_f2/s29/NOTES.md`).

Why the industry hits it: every method trains the model toward a target text that someone else wrote. The gradient only reaches the pathways active in that frame. The old belief, in every other frame, gets no gradient, so it survives beside the new one. The fixes buy variety with external synthetic text: Active Reading (2508.09494) uses up to about 4B words, and Deductive Closure Training (2401.08574) generates implications. Both are scored on QA. That is a data-and-scale answer.

**2. Why our two tracks stalled**
Kuhl, Tsao & Liu (PNAS 2003): infants learned Mandarin phonetics from a live tutor but not from the same material on DVD.
- **Pretrained track.** This is the DVD condition. The brain hears a telling, with no expectation on record. At night it re-plays what it heard. Its own prior belief is never confronted, so "red Volvo" keeps winning.
- **From-scratch track.** It changed the network but kept the passive loop: corpus in, next-token loss out. On that yardstick a child loses to a transformer too.

Both tracks kept the industry's loop. Neither changed the source of the learning signal.

**3. The new line**
*Core idea:* the brain trains only on the gap between its own two voices, the one with the lived episode reinstated and the one without it, in future situations it invents itself. It rehearses and asks questions exactly where that gap is largest.

This draws on developmental findings: learning driven by violated expectations (Stahl & Feigenson, Science 2015), Piaget's disequilibrium, the self-explanation effect, and pretend play.

*Mechanism class:* self-conflict learning. It has four parts:
1. **Day: log what it believed.** At each telling the brain records its own pre-telling prediction, for example "your car is the red Volvo". That prediction becomes its own negative. During chat, when the reinstated voice and the bare cortex disagree sharply about something it is about to say, it asks instead ("is it still the Volvo?"). The question is triggered by internal conflict, and the answer is a correction the brain brought about itself.
2. **Night: pretend play, not replay.** The bare cortex generates future everyday situations from its own prior: plans, advice, small talk. It never sees the episode text. The brain speaks in each situation twice, with and without reinstatement. The bare voice is trained toward the reinstated voice, weighted by token-level divergence. Its own logged old answer is pushed down.
3. **Learning-progress scheduling** (Oudeyer). The brain revisits the situations where the gap closed least. Closed gaps retire. Gaps that never close become tomorrow's questions.
4. **Trace deletion.** The hippocampal trace is deleted once the gap has closed, so the brain is tested with its store removed.

*Honesty on class:* the carrier is still the nightly adapter, so that part is plumbing. The innovation is where the signal comes from. The behaviour it should produce is unshown: lived facts superseding old ones and shaping unasked replies in free chat, after sleep, with the store deleted. That is gaps U1/U2/U4 in `_scratch_arch/prior_art_uncued_use_2026-12-25.md` and `_scratch_arch/prior_art_lived_learning_2026-12-23.md`.

**4. First sign, and the smallest build**
*What the owner would notice:* "I sold the Volvo, I cycle now." Next day, with the hippocampus off: "Tips for getting to the coast Saturday?" The reply plans a bike route and does not mention the Volvo or parking. During the day, the brain asks one unprompted, natural clarifying question about something it half-knows.

*Build on one 3090.* It uses the 2.9B cortex in shared mode (night peak about 10.2 GiB) and the existing hippocampus.
- **Day 1 (instrument, hours).** On the failed update facts in the 2.9B s102 life, the brain generates 64 situations per fact. Measure whether the divergence between its two voices concentrates on tokens relevant to the fact.
- **Day 2 (nights at equal compute, 480 steps).** Four arms:
  - the current text replay;
  - uniform distillation on the same situations (the Padmanabhan-style control);
  - divergence-weighted distillation without the own-belief negative;
  - the full loop.

  Add a shuffled-fact arm to measure intrusion. Read out new/old and stale counts on the update items and the uncued-use probes, with the store deleted. Use 2 dev seeds, then 6 only if the effect is large.
- **Day 3.** Set a divergence threshold for asking, and count the brain's questions in an owner chat.

**5. Quick falsifiers**
1. **Day 1:** the two voices' divergence does not localise to fact-relevant tokens. Then there is no teacher signal at this scale.
2. **Day 2:** the full loop does not beat the current night on stale updates. Today 2.9B gives the new value on 1 of 5 updated facts and the old one on 5 (the counts overlap), so the full loop must give mostly new values with the store gone.
3. **Day 2:** uniform distillation matches the full loop. Then the "loop" is just known context distillation.
4. Shuffled-fact intrusion rises.

Any one of these, on 2 seeds, kills this method. It is not a verdict on the capability.

**6. Nearest prior art, and what differs**
| Work | What it does | What differs here |
|---|---|---|
| Padmanabhan 2023 | Context distillation from a document; LLM-written transfer set | Teacher is the brain's lived reinstated state, not a document. Situations are self-invented future uses. Divergence weighting plus own-belief negative targets supersession. |
| DCT (2401.08574), Active Reading (2508.09494) | Self-generated implications and study text | Those are scored on QA from documents; here the test is free conversation. |
| LSCP (2604.01951) | Surprise-gated training, checked by the model's own Q&A | Fires on document surprisal; here the trigger is conflict between two internal states, and the check is behaviour in invented situations. |
| Hancock et al. 2019 | Chatbot asks for feedback when it predicts user dissatisfaction | Here asking fires on belief conflict, not predicted satisfaction. |
| BabyLM Interaction track 2025 | An external teacher's feedback | Here the teacher is the brain itself. |

**7. Odds and the biggest risk**
- Stale-update supersession fixed on 6 seeds: about 0.4. The own-belief negative aims straight at the measured defect.
- Uncued use with the store deleted clearly above today's, and visible to the owner: about 0.2.
- This is not AGI. It is a change in where learning signal comes from. If it works, the brain's own two-voice gap is something it can measure at any time, which gives it a growth signal. The owner's weekly verdict stays the judge.

The biggest risk is a weak teacher. The awake voice only uses facts uncued at about 0.07–0.09 with the base 2.9B cortex and 0.31–0.34 with reader v2. Read-out caps at about 30% even given the right episode (`_scratch_ro/REPLAY_RESULT.md`). The loop can only distil what the awake self already does, and the situations it invents at 2.9B may be bland and all alike.

Sources:
- [Padmanabhan et al. 2023](https://arxiv.org/pdf/2306.09306)
- [Deductive Closure Training](https://arxiv.org/abs/2401.08574)
- [Active Reading](https://arxiv.org/abs/2508.09494)
- [Gekhman 2024](https://aclanthology.org/2024.emnlp-main.444)
- [In Praise of Stubbornness](https://arxiv.org/abs/2502.04390)
- [LSCP](https://arxiv.org/abs/2604.01951)
- [Hancock 2019](https://aclanthology.org/P19-1358/)
- [Stahl & Feigenson 2015](https://pubmed.ncbi.nlm.nih.gov/25838378/)
- [Kuhl 2003](https://pubmed.ncbi.nlm.nih.gov/12861072/)
- [BabyLM 2025](https://aclanthology.org/2025.babylm-main.28)

### Review

**Verdict: TAKEN for the night loop (parts 2 to 4), and WEAK as a whole. Only the daytime, conflict-triggered asking (part 1) has not been tried, and it can be tested without training.**

**(a) Prior art**
- **Our own record.** `brain/research/2026-12-26-dream-nights-v2-design.md` already built this and ran it, and the thesis never cites it. It had:
  - the bare cortex dreaming situations (G1 dreams tied to a fact, G2 unrelated dreams);
  - a teacher holding the facts in context and a student without them, trained on top-64 KL;
  - the gap between the two voices logged as KL_tf;
  - a lesion test with the hippocampus off;
  - stale items deleted when a fact is superseded.
- **Literature, uniform distillation on self-written questions.** Kujanpää et al., arXiv 2412.14964 (TMLR 2025) does exactly this.
- **Literature, student answers without context against a teacher with it.** OPCD (2602.12275) does this on the student's own outputs. DiSC applies context distillation to continual knowledge updates.
- **Literature, the two-voice gap as a signal.** Flux-OPD (2607.28022) defines a "contextual difference signal" between a teacher with context and one without, and weights the training by it. That is the divergence weighting.
- **Literature, learning only at the spans that matter.** LoCD (2610.21427) distils only at spans that interaction feedback flags. That is "learn where the gap is largest" from lived interaction.
- **The own-belief negative** is unlikelihood training (Welleck et al. 2020).
- **Learning-progress scheduling** is Oudeyer's method, which is plumbing.
- **Deleting the trace** is our existing hippocampus-off arm.

**(b) Our record refutes most of it**
- **The full-distribution distillation was null.** Dream nights v2 (`_scratch_dn/RESULTS.md`, 12-30): uncued use with the hippocampus off was 0.000 on 48 of 48 questions, the gate number Q was -0.016 pooled (bar 0.05), and the verdict was KILL-DISTILL. The teacher gave identical stock replies on more than 25% of targets on 14 of 36 nights. That is the "weak teacher, bland situations" risk in section 7, already observed.
- **Falsifier 1 (Day 1) is already partly answered at 1.5B.** The gap between the two voices was 0.35 to 0.78 even on unrelated dreams, against 0.86 to 1.59 on fact-related ones. Having the facts in context shifts everything, not only the tokens that carry the fact.
- **The own-belief negative is ruled out.** `2026-12-17-interference-design-round.md` says suppression (unlikelihood, UL-TOLD, UL-QUESTION) trades told recall for false recall at a fixed ratio, because the rank-8 adapters have no cue-selective term.
- **The diagnosis does not match our data.** The thesis says the pretrained prior survives in frames that get no gradient. Our 2.9B data shows the stale "Volvo" was written by earlier nights into the adapters. With adapters off, stale answers drop to 0 and 3 of 5 updates give the new value (`_scratch_f2/s29/NOTES.md`). The defect is our own over-strong nights, not the cortex's belief.
- **A cheaper fix was never tested.** Dream nights v2 rebuilds the adapters every night and deletes superseded items, which removes the stale value. That deletion never ran ("supersede off", 6 to 22 stale bank items per update probe).

**(c) Feasibility**
- It fits on one 3090. Dream-nights code exists, and the 2.9B night in shared mode peaks around 10.2 GiB.
- The Day-2 readout rests on 5 update items per life on 2 seeds. It cannot separate four arms.
- The Day-2 "current text replay" arm is the wrong control. The real control is dream nights with rebuild and supersede-delete at 2.9B.

**(d) Relabelling or proxy retreat**
- The night half is known context distillation (Kujanpää, OPCD, Flux-OPD, LoCD), relabelled as pretend play and disequilibrium.
- The stale count and uncued-probe readout is our own scripted test again, which the owner warned against (11-15). It is not a conversational sign.
- The Kuhl live-versus-DVD analogy does not hold. The brain's "tutor" is its own cortex holding the same telling, so no new information enters.

**The part not yet tried: asking when its own states disagree**
During live chat, the brain would ask a clarifying question when the reinstated voice and the bare cortex disagree sharply. Our earlier question work was different: the 11-18 novelty inquiry fired on surprisal, and CAE (killed 12-24) detected whether the user's turn was a question. Neither fired on internal conflict. Outside, the nearest are Hancock et al. 2019 and the knowledge-conflict literature. Fixes if it is pursued:
1. **Measure first (hours, no training).** On logged lives, check whether the per-turn gap between the two voices at 2.9B predicts the turns where a told fact should bear (AUROC against the blind-judged uncued-use labels). If it does not, stop.
2. **Then the owner decides.** Put the asking behaviour into the owner's real 10-minute chats and judge only by the owner's read of whether the questions are natural and well timed. No probe counts.
3. **Keep the update fix separate.** Fix stale updates by turning on dream-nights rebuild with supersede-delete. That is a bug fix, not novelty.
4. **Drop the rest.** Remove the own-belief negative and divergence-weighted distillation. Their own falsifier 3 (uniform distillation matches the full loop) is effectively pre-answered by the dream-nights null, with the caveat that the null was at 1.5B.
5. **Say what the asking cannot do.** It learns nothing by itself. It is a metacognitive behaviour, not a way past the learning wall.

**On the owner's request:** this thesis does change the source of the training signal, but it is still "the cortex with the fact in context teaches the cortex without it", a loop we ran and killed on 12-30. It is not a new line of thinking.

Sources:
- [Kujanpää et al., Knowledge Injection via Prompt Distillation / Self-Distillation](https://arxiv.org/abs/2412.14964v1)
- [On-Policy Context Distillation](https://arxiv.org/html/2602.12275v1)
- [Flux-OPD](https://www.alphaxiv.org/abs/2607.28022.md)
- [LoCD](https://arxiv.org/pdf/2610.21427)
- [Self-Distillation Enables Continual Learning](https://arxiv.org/pdf/2601.19897)
- [Learning by Distilling Context](https://arxiv.org/pdf/2209.15189)

## contrarian

### Thesis

**THESIS: a fact should work as a predicted consequence, not as a retrieved item**

**1. The wall.** When a model learns a new fact after pretraining, the fact works in the frame it was learned in and almost nowhere else. It can be recalled when asked. It does not spread to its implications, it does not revise the old belief, and it does not shape replies that never ask for it.
- Allen-Zhu & Li (ICML 2024, verified): a fact seen in one form can be memorised yet be 0% extractable. Extraction needs many varied phrasings at training time.
- Padmanabhan et al. (NeurIPS 2023, verified): editing injects atomic facts, but models fail to draw inferences from them. Their context distillation helps, yet a "robust gap" to in-context use remains.
- From memory, not re-checked: RippleEdits, MQuAKE and the reversal curse show the same thing.
- The cause: gradients shape only the mapping from the telling's context. The industry's fix is to list the fact's other contexts ahead of time (augmentation, self-study, distillation). That is costly, the list is never complete, and it is still storing.

**2. Why both our tracks stalled, in these terms.** Both asked the storage question: how do we move the fact to the reply?
- **Pretrained track.** Relevance had to be decided by a cue when reading (retrieval gates, reminding) or by a key when writing. Both are retrieval.
- **Dream nights v2** tried to bake relevance into the weights by listing practice situations. That is Padmanabhan's family, and it came out NULL for us (Q < 0.05, hippocampus-off UU .000).
- **From-scratch track.** It built smarter stores but had no in-context skill and no model of consequences, so it fell back to racing on LM loss.
- **The clue we misread.** Sleep trained on bare "User:" lines made the brain speak as the user. I read this as a sign that sleep already learns a model of the person. We then wired that model into the brain's own voice instead of giving it a separate place.

**3. The new line.**

*Core idea:* knowledge is a model of the world (here, of the person) that the brain runs forward, and a fact affects behaviour only as a predicted consequence of what the brain is about to do.

*Mechanism class:* an internal forward model of the other person, plus rehearsal before speaking.
- **Person model.** A separate plastic module on the same frozen cortex, trained nightly on the user's own turns only.
- **Self.** The reply path stays clean of that training.
- **Each turn:**
  1. The self drafts a reply internally.
  2. The person model predicts how the user would react to it.
  3. The self speaks with that predicted reaction in its working context.
- **Why this could get around the frame limit.** The fact is written in its native frame (the user speaking) and read in the same frame (the user reacting). Working out that a bad knee rules out a hike becomes an ordinary continuation of that person's speech. After that, the self uses it in context, which we know works: reader v2 scored .31-.34.
- **No cue or gate.** Relevance is computed from consequences every turn.
- **Self/other separation.** The structure itself supplies the self/other tag that `brain/PREREQUISITES.md` lists as missing.
- The parts are known plumbing (LoRA, user simulators). The behaviour, lived facts shaping replies uncued through a learned model of one person, is unshown.

**4. First sign and the smallest build.**
- **The sign.** The owner mentions a bad knee. The next day, with the memory store off, he asks for Saturday ideas. The brain steers away from hiking, or says something like "you'd likely say your knee isn't up to it." It is anticipating his reaction, not reciting the fact. The logged predicted reaction is a functional read-out ("what I expected you to say").
- **Day 0, a falsifier with almost no new code (about 1-2 GPU hours, 2.9B shared mode).**
  - Existing dev-life adapters already approximate a person model, since 202 of 205 replayed episodes were bare user lines.
  - Adapters off, reader v2 drafts a reply to each UU probe. Adapters on, the cortex then continues with a "User:" turn.
  - Blind judges score whether that simulated reaction carries the relevant told fact.
  - Controls: adapters off (a generic person), another life's adapters (the wrong person), and irrelevant probes (intrusion).
- **Days 1-3.**
  - Build a default-off rehearse-then-speak flag.
  - Train the person module on user turns only.
  - Run the UU instrument on 3 dev lives with the hippocampus off, against the 1.5B default D (.031-.042) and the in-context ceiling.
  - Cost is about 130 extra tokens a turn, roughly 3 s at 24 ms per token.

**5. What would falsify it quickly.**
- **(a)** On day 0, fact-bearing reactions are below 3× the wrong-person control, or below 15% absolute. That would mean sleep-written facts cannot be expressed even in their native frame. It is a verdict on this class at this scale.
- **(b)** The reactions carry the fact, but final replies use it no more than drafts do, or who-is-who swaps rise above D. That would mean the self cannot read its own rehearsal.
- **(c)** Gains appear only on probes that share words with the telling. That is a cue in disguise.
- **(d)** The person model recites the fact in reaction to everything.

**6. Nearest prior art, and what differs.**
- **CollabLLM** (Wu et al., ICML 2025, verified) forward-simulates a user to score responses. Its simulator is generic, used offline as an RL reward, and carries no knowledge of the particular user.
- **WeClone, TwinVoice and PersonaTwin** build personal twins for imitation or rating prediction. No agent consults them, and they are not its knowledge channel.
- **UP-NRPA** plans with a text profile of the user in the prompt.
- **Padmanabhan and our dream nights v2** distill the fact into the self's weights. Here the fact never enters the self's weights at all.
- One search found no work that fine-tunes a simulator on one person's history and uses it for lookahead. That is search-level evidence only.
- **Biological motive:** the constructive episodic simulation hypothesis (Schacter & Addis 2007) holds that memory exists to simulate futures, not to replay them. Forward models of others (Wolpert et al.) fit the same picture. Both are cited from memory.

**7. Honest odds and the biggest risk.**
- Day-0 falsifier passes: about 35%.
- Lived UU of .15 or more with the store ablated within a week: about 15%.
- This is not AGI. It is a principled attack on one wall that the whole industry hits: knowledge that acts without being asked. If it works, the same move applies to world knowledge (predicted outcomes) and to self-knowledge (the brain predicting its own reactions).
- **The biggest risk:** the frame limit may still hold even in the user's own voice. The person model would then echo its training lines whatever the proposal (intrusion), or the 1.5B/2.9B self would confuse who said what when it reads a simulated user turn.
- **Secondary risk:** at 2.9B sleep writes the old value too strongly, so the person model may predict reactions built on stale facts.

Files this relies on:
- /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_dn/RESULTS.md
- /home/dant123/Projects/sim/_scratch/wt-mixday/brain/research/2026-12-26-dream-nights-v2-design.md
- /home/dant123/Projects/sim/_scratch/wt-mixday/brain/research/2026-12-24-multinight-collapse.md
- /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_f2/s29/NOTES.md
- /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_arch/prior_art_uncued_use_2026-12-25.md

Sources:
- [Allen-Zhu & Li, Physics of LMs 3.1](https://arxiv.org/abs/2309.14316v3)
- [Padmanabhan et al. 2023](https://arxiv.org/abs/2306.09306)
- [CollabLLM](https://arxiv.org/abs/2502.00640)
- [UP-NRPA / personalized planning](https://arxiv.org/pdf/2510.08621)
- [TwinVoice](https://arxiv.org/pdf/2510.25536)
- [PersonaTwin](https://arxiv.org/html/2508.10906)
- [WeClone](https://hashnode.com/posts/weclone-your-chat-history-just-became-your-digital-twin/69de539fb60f792090036fde)

### Review

**Verdict: WEAK as a thesis. The Day-0 falsifier is still worth its ~2 GPU-hours, but only with the fixes below.**

**(a) Prior art**
- The plumbing is taken:
  - GDP-Zero (Yu et al., EMNLP 2023) already has an LLM act as user simulator in open-loop MCTS lookahead before the system replies.
  - CollabLLM (2025) forward-simulates a generic user to score replies.
  - UserLM-R1 (2601.09215) trains user LMs to reason before they speak.
  - LifeSim (2603.12152) and "Training Proactive and Personalized LLM Agents" (2511.02208) use simulators driven by user preferences.
- The behaviour looks unshown at search level: nothing found fine-tunes a simulator on one person's lived turns and uses it for lookahead so that facts get used uncued.
- But our own map already has the killer prior: User as Engram (2606.19172, `_scratch_arch/prior_art_uncued_use_2026-12-25.md` l.19). Per-user LoRA learns direct recall almost perfectly but struggles to reason over the facts. Inferring "knee, so no hike" is exactly that reasoning step. The thesis moves the inference from the self to the person model. It does not remove it.

**(b) Record**
- **The "native frame" claim is false.** The nights trained p(user line | that episode's context). The rehearsal asks for p(user line | a hike draft). Only the speaker tag matches; the context is new, so Allen-Zhu's extraction limit applies unchanged.
- **The nights already make this person model, and it fails.** They replayed 202/205 bare user lines, and D hippocampus-off UU is .005 (`_scratch_dn/RESULTS.md`).
- **Its observed failure mode is intrusion.** It speaks as the user with stock self-facts ("I'm a man with a working scooter and an empty fridge", `brain/research/2026-12-24-multinight-collapse.md` l.11). That is your falsifier (d), already seen.
- **The second stage is overstated.**
  - The .26-.32 in-context score (`_scratch_tu/C6_RESULTS.md`) is reader v2 on C1-format fact prefixes. The base cortex scores only .07-.10 there. A simulated user turn is a format reader v2 was never trained on.
  - Even handing over the right episode gives little: oracle reinstatement UU is .057 (`brain/research/2026-12-26-every-turn-reminding.md`), and the oracle read-out ceiling is about 30% (`_scratch_ro/REPLAY_RESULT.md`).
- **The two stages multiply.** If 30% of reactions carry the fact and the self then uses 30% of those, final UU is about .09. At your Day-0 bar of 15% it is about .05, which is level with D (.031-.042). The Day-0 bar cannot tell a pass from failure.
- **2.9B adds a stale-fact problem.** The nights write old values: updated facts came out new/old 1/5 (`_scratch_f2/s29/NOTES.md`). The person model would predict reactions built on stale facts.

**(c) Feasibility**
- Day 0 runs on one 3090 with code we have: the adapters-off arm exists and shared mode fits 2.9B (night 10.2 GiB).
- Rehearsal costs about 3 s a turn, which is fine.
- The sign could in principle be seen at 1.5B-2.9B, but the arithmetic above says it will sit near the noise floor.

**(d) Relabelled or a proxy?**
- Partly relabelled. The self's draft is the retrieval key into the LoRA, so relevance is still decided by how closely the draft matches the stored contexts. That is a cue computed generatively, which is failure (c) built in.
- Structurally it is GDP-Zero or self-refine with a personalised simulator.
- Day 0 judges simulated reactions, not replies. That is acceptable as a kill gate. It is a retreat to a proxy test if it is ever reported as progress.

**Fixes before Day 0 (all on existing code, no training)**
1. **Measure stage 2 alone first.** Put a gold user reaction (hand-written: "my knee isn't up to it") in the self's context. If final use is below ~.4, the thesis is dead without running stage 1.
2. **Set the stage-1 bar from the product.** Fact-bearing reactions must reach ≥50% absolute (not 15%) and ≥3× the wrong-person control, so that the product can clear .15.
3. **Add a ceiling arm.** Have the base model continue a user turn with the fact in its context. This separates "sleep did not write it" from "a user continuation cannot infer it".
4. **Split probes by word overlap with the telling before scoring.** Report the no-overlap set as the headline, which tests (c) up front.
5. **Add a recitation base rate.** Use a draft on a neutral topic and count user turns that recite any lived fact. The collapse file says this is the default behaviour.
6. **Run at 1.5B, or score update probes separately.** The 2.9B nights write old values, so they confound the read.
7. **Drop the self/other claim.** The structure does not supply a self/other tag by construction; count who-is-who swaps and report the number.

**Odds:** your 35% for Day 0 passing looks high given User as Engram and D-h .005. I would put a Day 0 that passes the fixed bars at about 15%.

Sources:
- [GDP-Zero](https://arxiv.org/abs/2305.13660v2)
- [UserLM-R1](https://arxiv.org/html/2601.09215v1)
- [Training Proactive and Personalized LLM Agents](https://arxiv.org/pdf/2511.02208)
- [LifeSim](https://arxiv.org/pdf/2603.12152)
- [SimUSER](https://arxiv.org/html/2504.12722v1)
- [TWICE](https://arxiv.org/pdf/2602.22222)

## leverage

### Thesis

**THESIS: Learn the person, not the facts**

**1. The wall**
When a model is told something once, the knowledge that ends up in its weights works only in the frame it was learned in. It is also added on top of the old knowledge instead of replacing it.
- **Frame-bound:** in-context learning generalises better than finetuning on reversals, syllogisms and compositions. Finetuning only catches up when the model first writes out its own in-context inferences and trains on those (Lampinen et al. 2025, arXiv 2505.00661).
- **Not revised:** editing methods fail to update the related facts that should change with an edit. A simple in-context baseline does best (RippleEdits, Cohen et al., TACL 2024). Edits made one after another cause gradual, then sudden, forgetting (arXiv 2401.07453). SEAL's self-edits also forget as they pile up (arXiv 2506.10943).
- **Industry response:** they keep new knowledge as text (retrieval, memory notes). Its use then depends on the current question matching a cue.

Our 2.9B brain hit both halves today. It gives old values after sleep, and facts hold only in the exact training frame. The root cause is that a told fact arrives as one expression, and gradient learning only generalises from many.

**2. Why both tracks stalled, in this lens**
Both tracks worked on the labs' problem with the labs' tools, and never used the resource only we have: the same person keeps coming back.
- **Pretrained track:** it stored facts and hoped the voice would pull them into a reply that never asked for them. That is retrieval or editing, where the wall is already mapped.
- **From-scratch track:** it raced on LM loss, where scale wins.
- **Both:** they were graded on tests Claude wrote. `PREREQUISITES.md` marks theory of mind MISSING ("a model of what the friend knows or believes"). Uncued use is a theory-of-mind behaviour, so the failures were expected.
- **The collapse, reread:** at day 40 the adapters made the brain "speak as the user". My reading, not yet tested: training on dialogue builds a model of the user, but the architecture had nowhere to put it except the voice.

**3. The new line**
*Core idea:* knowledge about a person should never be retrieved into a reply. It should be expressed by a learned model of that person, in the same frame it was learned in (their own words), and the voice should answer it the way it answers any direct objection.

*Mechanism class: anticipatory partner simulation.*
1. **Partner model.** An adapter is trained only to predict the owner's own turns. It is kept separate from the voice. Every owner turn is a free training label, with no teacher and no task design. Prediction error on the owner's real next turn is the write signal, so a correction ("Leeds, I told you") lands on the stale belief that caused it.
2. **Rehearsal before speaking.** The voice drafts a reply. The partner model predicts the owner's reaction. The voice then revises. This loop is a declared scaffold for inner rehearsal.
3. **Why it gets past the wall.** "My knee's been bad" was learned as an owner utterance and comes back as an owner utterance ("not with my knee"). There is no frame gap. A hard uncued inference becomes a cued objection one turn back, which is the easier case for small models. That last claim is untested, so the build below has a ceiling arm for it.

The adapter and the rehearsal loop are plumbing. What is new is the behaviour: stored knowledge about one person shapes replies that never asked for it, because the brain anticipates that person. It revises through the person's own corrections, with no text store and no retrieval gate.

**4. First sign, and the smallest build**
*What the owner would notice:* the brain stops proposing things he would reject, and heads off his usual pushback ("...maybe not a hike, with your knee"). Separately, its model of him measurably predicts his real next messages better each week. That second curve is graded on the owner's own words, not on Claude's tests.

*Build (days, one 3090, 1.5B in shared mode, no downloads):*
- **Data:** existing dev lives and their held-out uncued-use probes.
- **Training:** a partner adapter with the loss masked to user turns only; the voice stays frozen.
- **Arms:**
  - the base model simulating the user;
  - a partner trained on a shuffled life (intrusion control);
  - an oracle-reaction arm that inserts the true objection text (ceiling for the revise step);
  - lesion: partner off.
- **Reads, judge-free first:**
  - Surprisal on held-out user turns, by day.
  - The rate at which the simulated reaction raises the relevant fact (or its updated value) when the draft conflicts with it.
  - Only then, blind-judged uncued use of the revised reply.

**5. Fast falsifiers**
1. **Frame-bound person-model:** the partner raises the fact no more often than the shuffled or base partner (margin under about 0.1 on held-out probes).
2. **Broken bridge:** even the oracle reaction does not lift uncued use of the revised reply.
3. **No growth:** surprisal on user turns does not fall across days.
4. **Still stale:** the partner repeats old values as often as the voice does.

Falsifiers 1 or 2 at 1.5B plus one 2.9B check would kill this method class at our scale.

**6. Nearest prior art, and what differs**
| Work | What it does | What differs here |
|---|---|---|
| Lampinen augmented finetuning; deductive-closure training | The model writes inferences after reading, offline | We simulate the person at reply time |
| Aligning LMs from User Interactions (arXiv 2603.12273) | Distills in hindsight from the user's actual follow-up | We learn a standing model of one person and consult it before the follow-up exists |
| User simulators (USP, ChatBench) | Population simulators used to evaluate agents | Ours carries the agent's own knowledge |
| ToMAgent / ToM-agent (arXiv 2501.15355) | Prompted belief-state inference in context | No lived weights in theirs |
| Panza (arXiv 2407.10994) | Imitates the user to write as them | We anticipate the user; we don't speak as them |
| Personalised Firehose LMs (arXiv 2007.09335) | Per-user next-word models | Never used as a dialogue partner's critic |

I found no work where a lived, weight-stored model of one interlocutor carries uncued use and revision. This check is search-snippet level, not full-text reads.

**7. Honest odds and biggest risk**
- About 25% that the partner surfaces relevant facts clearly above controls at 1.5B.
- About 10–15% that this carries through to owner-visible better replies within two weeks.
- Well under 5% that it is a path to anything AGI-like. It is a wedge, not a solution.

The biggest risk is that the person-model is frame-bound in exactly the same way facts are. An adapter trained on "my knee's been bad" may never produce "not with my knee" when a hike is proposed. Falsifier 1 tests exactly that in the first day. A second risk is role confusion: a 1.5B model playing the user may just make things up, and the shuffled-life arm exposes that.

Sources: [Lampinen 2025](https://arxiv.org/abs/2505.00661) · [RippleEdits](https://aclanthology.org/2024.tacl-1.16/) · [Editing at scale forgetting](https://arxiv.org/pdf/2401.07453) · [SEAL](https://arxiv.org/abs/2506.10943) · [Aligning from user interactions](https://arxiv.org/pdf/2603.12273) · [ToM-agent](https://arxiv.org/abs/2501.15355) · [Panza](https://arxiv.org/html/2407.10994v1) · [USP](https://arxiv.org/html/2502.18968v4) · [Firehose](https://arxiv.org/abs/2007.09335)

### Review

**Verdict: WEAK.** The rehearsal mechanism is already published. What is left that would be new (a per-person partner whose facts live in its weights) rests on a claim our own record says will fail. It is worth one cheap kill test, not a new line of research.

**(a) Prior art**
- **The loop is taken.** CToM (arXiv 2610.12872, "Collaborative Theory of Mind: Learning to Self-Revise by Anticipating User Responses") trains a model to draft a reply, predict the user's reaction and revise, with the user's real reply as the prediction target. It reports a lift over plain GRPO (74.1 to 79.6 on collaborative maths) and 8–17% fewer user turns. I have only read its abstract.
- **Other neighbours.**
  - GDP-Zero (EMNLP 2023) simulates the user at reply time to plan responses.
  - PerFine and PREFINE (2510.24469, 2510.21721) use a critic grounded in one user's profile, or a pseudo-user built from their history, to refine replies.
  - HumanLM (2603.03303) and per-user next-message models fine-tuned on individuals' posts (2602.22752) show that fine-tuning on a person's text learns their surface phrasing, not their underlying state.
- **Still open:** a single lived interlocutor whose facts are stored in weights and surface as anticipated objections. But the thesis's own section 6 table missed CToM, the closest work.

**(b) Our record**
1. **The "no frame gap" claim is false.** Producing "not with my knee" in reply to a hike draft is a new frame: it needs the hike-to-knee inference. It is the same uncued-use task, moved into the partner.
   - Even with the facts told in context just before the turn, the cortex volunteers them at UU .042 (1.5B) and .068 (2.9B), and .057–.151 across releases up to 7.2B (`brain/research/2026-12-25-uncued-use-decomposition.md`; HANDOFF 12-25 scale curve).
   - A partner pulling the fact from its weights has a harder job than that in-context upper bound.
2. **The user-voice model already exists, and it produces echoes, not objections.** The slept adapters already hold told content in the user's voice. It came out as verbatim echoes in ordinary chat ("I drive a red Volvo."), not as fitting objections (`2026-12-03-echo-lesion-split.md`, summarised in `2026-12-03-heard-frame-consolidation.md`). The day-40 collapse reached 28–30 of 50 replies in the first person (`2026-12-24-multinight-collapse.md`). That is falsifier 1's risk already observed.
3. **Training on the heard stream was already killed.** Adapters trained only through the heard stream gave intact R 1 vs 10 and hippocampus-off R 0 vs 6 (`2026-12-24-hsw-heard-stream-write.md`). That is not identical to a partner with the loss masked to user turns, but it is close.
4. **Revision has no mechanism.** A gradient on "Leeds, I told you" trains that string in that frame; it does not remove "Norwich". This is the same RippleEdits wall the thesis cites. Our nights already write old values too hard: at 2.9B updated facts came back new 1 / old 5 (`_scratch_f2/s29/NOTES.md`). Expect falsifier 4 to fail.
5. **In favour:** once an objection text is in context, the reader LoRA lifts in-context use to .26–.46 (HANDOFF 12-25/26). So the revise step (the oracle arm) will probably pass, and that tells us little.

**(c) Feasibility**
- Fine. It is a LoRA with the loss masked to user turns plus a two-pass decode, all on existing code, in hours on a 3090 at 1.5B in shared mode. The signal is observable at 1.5B–2.9B.
- The "person-model grows" curve is not: surprisal on a person's text falls under any per-user LM (Firehose, 2007.09335). That is a known result, not growth.

**(d) Known technique or proxy retreat?**
- **Relabelled:** the mechanism is CToM applied to one person, with sleep LoRA as the store.
- **Proxy:** the build trains and grades on the Claude-written dev lives and their probes. That is not "graded on the owner's own words", which the thesis sells as its key difference. There is also far too little real owner chat to train a partner on.

**Fixes needed before any build**
1. **Test falsifier 1 with zero build.** Use the existing slept adapters as the partner. They already speak as the user. On held-out uncued-use probes, put the partner after a conflicting draft and measure the rate at which it raises the fact: adapters-on vs adapters-off vs shuffled life, 6 seeds. If that margin is under 0.1, close the class here.
2. **Pre-state how revision happens.** Either the partner is rebuilt each night from only the newest tellings, or stale values win. Measure new/old values in the partner before claiming it revises.
3. **Drop surprisal-by-day as a growth measure**, or report it against a per-user LM that is just fine-tuned on the same turns.
4. **Cite CToM, and claim only** the lived, single-person, facts-in-weights difference.

**Odds.** The thesis's ~25% for the partner clearly beating controls at 1.5B is too high given the record (in-context upper bound .04–.15, verbatim echoes, stale nights). I would put it nearer 10%.

Sources: [CToM](https://arxiv.org/pdf/2610.12872) · [GDP-Zero](https://aclanthology.org/2023.emnlp-main.439) · [PerFine](https://arxiv.org/html/2510.24469v1) · [PREFINE](https://arxiv.org/pdf/2510.21721v2) · [HumanLM](https://arxiv.org/html/2603.03303v1) · [Per-user comment prediction](https://arxiv.org/pdf/2602.22752) · [UserLM](https://arxiv.org/html/2510.06552v1) · [Firehose](https://arxiv.org/abs/2007.09335)