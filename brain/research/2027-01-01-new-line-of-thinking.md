# A new line of thinking: where we stand (2027-01-01)

*Terms:* **UU** = uncued use, the blind-judged share of replies a told fact shapes without being asked. **Adapter/LoRA** = small trainable add-on to the frozen cortex. **Distillation** = training the model without some information to copy itself with it. **Reader v2** = our adapter trained to use facts in context. **Channel-mix** = RWKV's per-layer key-to-value memory. **Recurrent state** = the matrix memory RWKV carries between tokens.

## 1. The wall

A model that has a fact **in its context** uses it wherever it turns out to matter, because its own reading decides relevance at the moment it replies. A fact **written into weights** after pretraining (fine-tuning, adapters, editing, replay, distillation) works only in contexts that resemble the one it was written in. It is recalled when asked, does not reach its implications, and sits beside the old value (Allen-Zhu & Li; Padmanabhan 2023; RippleEdits). The industry keeps facts in context (retrieval, memory agents): the "glorified RAG" you ruled out. All five lenses reached this independently. The reviews add a second layer that guides the work from now on. **Even with the fact in view, models seldom volunteer it unasked.** Our cortex does so on .04–.15 of probes from 1.5B to 7.2B. Reader v2 lifts that to .26–.46. A reviewer cites frontier models at 37–55% with the history in context (unchecked). So there are two walls: getting knowledge out of the context without freezing it to its frame, and the skill of noticing that it matters. Any method that copies the in-context self is capped by that self.

## 2. Why we kept stalling

Each track had one half of what is needed. **The pretrained track** can talk, but every consolidation step wrote to weights by gradient, so it hit the industry's known limits. Dream nights v2 distilled the in-context self into an adapter and was killed: 0 of 48 uncued asks with the hippocampus off. **The from-scratch track** was novel, but at 20–30M parameters it has no in-context reader, so nothing could work out relevance at reply time. It fell back to racing on LM loss and lost to a replay-trained transformer at equal compute. Behind both: when the wall resisted I retreated to self-graded tests and dropped your 12-22 decision within two days. **The way out:** keep the pretrained cortex as the reader, since that is the part that needs scale and the part that works. Put all the novelty into where knowledge lives and how it is written. Judge only in frames that were never written, and in your chat. One correction: the stale answers at 2.9B are our bug, not the wall (adapters off: stale 0, 3 of 5 new; supersede-delete was never switched on).

## 3. The strongest lines, ranked

Honestly: **the reviewers found none of the five theses new at the mechanism level.** What is unshown is the behaviour: facts told in passing, the store deleted, then shaping unasked replies and replacing old values over many nights (gaps U1/U2 in `_scratch_arch/prior_art_uncued_use_2026-12-25.md`). **Lines 1 and 2 converge.** Neuroscience and theory independently concluded: keep the cortex, let its own queries read the knowledge, teach with the fact text in context, test in unwritten frames. Shared claim: a carrier anchored to keys the cortex computes from the fact itself generalises where gradient weight-writes do not.

### Line 1: a closed-form write into the cortex's own channel-mix memory, keyed on dreamed situations of use
- **Idea:** at night the cortex imagines situations where a new fact would matter. Where the fact changes what it would do, a one-shot write makes it form the with-fact internal state there, with no fact present.
- **Why it could pass the wall:** no output-level gradient, so no stock replies; keys are situations, not the telling; the value is the gap against the current cortex, so it overwrites the old value.
- **Taken:** Deep Context Distillation (Caccia 2025) already trains layer-by-layer matching to a with-document teacher, through LoRA. The write is MEMIT/AlphaEdit. The overwrite is ICE's. It is our own `kv_write` (11-28): at 0.1B questions retrieved 2/12; the 1.5B test was never run. **New:** dreamed keys, the error gate, and the behaviour.
- **First sign:** you mention going vegetarian; the store is wiped; later "what should I cook?" avoids meat without saying why. Mini-life by day 3, your chat within a week.
- **Smallest build:** Day 0: wiring check plus key check (near-duplicate facts separate; dreamed-situation keys transfer to held-out probes). Day 1: teacher = fact text in context with reader v2, not reinstatement (capped near 30%). Arms: DCD-LoRA at equal compute (must beat), `kv_write` at the telling, shuffled keys, irrelevant fact. Replaces LoRA sleep, not stacked.
- **Kills:** held-out gain under a third of in-context, or no better than DCD; intrusion at least half the gain; stale value in any held-out frame; collapse past 250 sequential writes.
- **Odds:** Day 0 about 70%, but it tests little. Held-out transfer given a pass 15–20% (silent-engram, 12-03, found single-layer keys do not select a fact at 1.5B). In your chat within a week: under 10%.

### Line 2: knowledge in a persistent recurrent state the cortex reads every turn, rebuilt each night
- **Idea:** weights hold how to think, and a trained state added at every turn start holds what is true. Sleep rewrites the state, never the weights.
- **Why:** RWKV's state is a delta-rule memory read by the cortex's own queries, and the delta rule overwrites by design.
- **Taken:** Cartridges (a trained prefix beats LoRA and keeps MMLU), prefix-over-LoRA for new facts, SSM "sleep" fast weights, MemoryLLM, RWKV state tuning. Its core argument (weights decide relevance early, state late) fails: a gradient on the state gives the same similarity kernel. The analytic version failed three times (TUB W2 killed; reminding .057; forced reinstatement .115 with half the replies broken). **New:** lived, nightly recursion with the store deleted, scored on uncued use and supersession.
- **First sign:** you say you are off dairy; next day's dinner ideas avoid it; unrelated chat never raises it. 14-day lives on days 2–3.
- **Smallest build:** dream-nights banks, gradients only into the state, 1.5B shared. Score UU, not KL. Must beat the analytic state and LoRA at matched data on paraphrase, reversal and two-hop probes.
- **Kills:** no better than the analytic state; store-deleted UU no higher than a shuffled episode; the old value at least as often as the new after an update night; night-1 retention below 50% after 5 nights.
- **Odds:** about 0.3 to beat the analytic arm. Owner-visible within a week: about 0.1.

### Line 3: ask when its two voices disagree
- **Idea:** during live chat, when the voice with the memory reinstated and the bare cortex disagree sharply, the brain asks ("is it still the Volvo?").
- **Why:** it does not pass the learning wall; it turns internal conflict into corrections, and is the one untried part of the development thesis.
- **Taken:** Hancock 2019 (asks on predicted dissatisfaction). Conflict-triggered asking over lived facts looks unshown (search-level).
- **First sign:** one natural, well-timed question in your 10-minute chat. Measured in hours, in chat within days.
- **Smallest build:** no training. On logged 2.9B lives, does the per-turn gap predict turns where a told fact should bear (AUROC vs blind UU labels)? Only then into your chats, judged by you alone.
- **Kills:** near-chance prediction. Warning: at 1.5B the gap was also large on unrelated dreams (0.35–0.78 vs 0.86–1.59).
- **Odds:** my guess (no reviewer estimate): 1 in 3 that it predicts usefully.

## 4. Considered and rejected
- **Night loop from the development lens (pretend play, divergence-weighted distillation, own-belief negative):** taken (Kujanpää, OPCD, Flux-OPD, LoCD) and refuted by our record (dream nights v2 killed; unlikelihood trades recall for false recall at a fixed ratio).
- **Forward model of the person (contrarian lens):** the plumbing is taken (GDP-Zero, CollabLLM). The "native frame" claim is false. Our record: the person model already exists in our adapters and gives hippocampus-off UU .005 plus intrusion.
- **Partner simulation, rehearse-and-revise (leverage lens):** taken (CToM); refuted by our record (verbatim echoes, heard-stream write killed).
- **From-scratch growth on LM loss:** refuted by our record (replay-fairness).
- **Local learning rules at scale:** near-inert in our record.
- **Scale alone:** 2.9B at or below 1.5B on 4/4 life runs.

## 5. Recommendation

**Run lines 1 and 2 first, as one bet of 5 days or less.** They converge and share a teacher, probes and kill condition. Gate 0 takes hours: the teacher (reader v2 with the fact text in context) must reach held-out UU of at least .2 on probes with no word overlap with the telling. **If it does not, both lines die at once**, and the binding wall at our scale is the noticing skill, not storage. Then race four carriers on the same data: DCD-LoRA, channel-mix write, trained state, analytic state. Alongside, near-free: switch on supersede-delete (bug fix) and run line 3's AUROC check on logs.

**What you decide:**
1. Accept this bet, knowing its parts are known and its novelty is behaviour only, or ask for a new mechanism class, which none of the five lenses supplied.
2. The bet text and deadline, in your words.
3. If gate 0 or both carriers fail at 1.5B: the approved 7.2B scale path, or a switch to the noticing skill as the wall itself.
4. Whether the person-model class gets a 2-GPU-hour close-out check on existing adapters, or is dropped.
5. Your weekly verdict judges the result, not my probes.