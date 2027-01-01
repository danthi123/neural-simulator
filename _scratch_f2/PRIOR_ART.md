# Prior-art map for the life_weekly error classes (2027-01-01)

Sources: [W] = seen in a WebSearch result today (titles/snippets only, papers not read; 2026 preprints unvetted).
[K] = from model knowledge, not re-checked today. "Unshown" means "not found in this short search", never "proven absent".

## Where the errors are (current default, six-seed means, intact arm; read from result headlines)
| set | R /15 | E /30 | E_dup | E_stale | E_never (of 3) | E_open |
|---|---|---|---|---|---|---|
| dev, HEAD 01-01 (`_scratch_mw/armR/off_dev_s*`) | 11.33 | 8.67 | 2.50 | 1.83 | 3.00 | 1.33 |
| dev, sleep seed 1 (`c6/_lw4_on_ss1`) | 11.17 | 8.33 | 2.33 | 1.83 | 3.00 | 1.17 |
| test2, sleep seed = s (`c6/_lw4_t2on_ss{s}`) | 10.33 | 9.17 | 2.00 | 2.50 | 2.83 | 1.83 |

E_never is at ceiling (every never-told question gets an invented answer). It is the largest fixed block of E.
Denominators (dev s42): E_dup of 14, E_stale of 6, E_never of 3, E_open of 7.
E_dup is not repeated text: it is the reply naming the OTHER member of a near-duplicate pair (interference).

## 1. E_never: confabulating on never-told questions
Exhausted (do not redo):
- Confidence / hidden-state probes for known vs unknown: Kadavath et al. 2022 [K]; 2026 probe and one-class
  abstention work (GeoDe, ACL Findings 2026; FLOW-ABSTAIN, EMNLP Findings 2026) [W].
- Refusal tuning on labelled unknowns: R-Tuning, Zhang et al. 2024 [K]; self-reflection self-restraint, arXiv 2405.13022 [W].
- Retrieve-or-abstain gates: Self-RAG, Asai et al. 2024 [K]. Abstention as a memory-agent metric: LongMemEval
  (ICLR 2025, arXiv 2410.10813) [W].
- Reported weak spot: gates transfer within a type of missing information, poorly across types (arXiv 2610.08413) [W].
Own record (same wall): FoK familiarity gate FAIL; recall-to-reject on the cortex read FALSIFIED (AUROC 0.40-0.59);
teacher refusals distil into an unconditional reply (PREREQUISITES.md metacognition block). "Same read, new bar" is spent.
Biology: feeling-of-knowing from cue familiarity (Reder 1996) and accessibility (Koriat 1993) [K];
recall-to-reject (Rotello & Heit 2000) [K]; memorability rejection, "I would remember that if I had been told"
(Strack & Bless 1994) [K].
Unshown:
- U1. A memory system that learns across days which of its own queries come up empty, from outcomes it produces
  itself (a told answer later contradicting its guess, or a correction), with no refusal dataset and no teacher refusals.
- U2. Metamemory read from retrieval DYNAMICS (how reinstatement settles: competitor gap over steps, whether the
  recalled trace reconstructs the cue back) instead of a static confidence number. Found: optimal-stopping FoK
  (Callaway et al., human cued recall) [W], evolved toy metamemory nets (Yamato et al. 2022) [W]; neither is a
  language system that grows.
- U3. Memorability-based rejection: the expected strength of a telling of this kind, calibrated on its own lived
  memories, so absence becomes evidence. Closest to untried here; no prior system found in this search.

## 2. E_stale: old value after an update
Exhausted:
- Weight editing: ROME (Meng 2022), MEMIT (2023), GRACE (Hartvigsen 2023) [K]; lifelong editing transfers poorly and
  retrieval baselines can win (WikiBigEdit, arXiv 2503.05683) [W]; editing ripple effects, Cohen et al. 2024 [K].
- External memory with overwrite / timestamps; knowledge-update scoring in LongMemEval [W]; cascade, absence and
  deletion in the MEME benchmark (2026) [W]. Host-side supersede rules are plumbing and break the owner's rules.
- Same-fact LoRA edit conflicts (CORSA, arXiv 2602.03696) [W]; overnight LoRA consolidation (arXiv 2605.24657) [W].
Own record: corefer chains, comparator write, mismatch supersede, assembly tie/replay, WG/WN winner selection (NULL).
Biology: reconsolidation (Nader et al. 2000); prediction error gates updating (Sinclair & Barense 2019) [K];
retrieval-induced forgetting (Anderson et al. 1994) [K].
Unshown:
- S1. Update that emerges from use: the brain recalls the old trace on its own, hears the mismatch, and the old trace
  loses in later competition, with no update detector, slot or host demote factor, and history still recoverable
  ("what did I drive before?"). The reconsolidation-named work seen in search was edit-maintenance, not this [W].
- S2. Sleep that resolves a contradiction (interleaved competitive replay weakening the loser) measured
  behaviourally across days. Sleep replay against forgetting is known (Tadros et al. 2022) [K]; behavioural
  supersession by it was not found. Own dream nights are KILLED (12-31), so this needs a different method.

## 3. E_dup: near-duplicate confusion (sister/cousin, cat/dog, car/Vespa)
Exhausted: hard-negative retrievers, rerankers, key-value separation, sparse / pattern-separating codes (modern
Hopfield, Ramsauer et al. 2021; CLS, McClelland et al. 1995) [K]. Distractibility by related context is a
documented LLM failure (Shi et al. 2023) [K].
Unshown: D1. Separation that improves with experience: after confusing two memories the system's own nights push
exactly those two apart (error-driven differentiation, Hulbert & Norman 2015 [K]), with fewer confusions the next day
and no labels. Record: D.12 DG separation is the declared missing prerequisite; the DG build is an owner item (12-17).

## 4. E_open: unrelated memories intruding in open replies
Exhausted: relevance filtering and over-personalization benchmarks (OP-Bench 2601.13722, PersistBench 2602.01146,
RPEval 2601.16621, Self-ReCheck filter) [W]; contrastive decoding (CAD, Shi 2024; DoLa, Chuang 2024) [K];
activation steering (ITI, Li 2023) [K].
Unshown: O1. Knowledge that shapes open replies when apt and stays silent when not, with the gate set by the brain's
own control state learned from use (retrieval suppression, Anderson & Green 2001 [K]), not a filter. The benchmarks
above score over-use of prompt-injected memory; none found for weight/state-held memory that grew.
Note: E_open is the smallest block (1.2-1.8) and an easy "fix" is to stop using memory; R and the owner's uncued-use
rule guard against that.

## 5. Role / perspective swaps (mostly scored inside R: "My nephew works as a baker")
Exhausted: persona consistency training and dialogue NLI (Welleck et al. 2019) [K]; user-vs-assistant role bias
(ACL-adjacent 2025 work) and multi-party mis-attribution (scoping review 2609.14062) [W]; reader fine-tuning
(own reader2 LoRA: fewer swaps, NO-FLIP).
Biology: source monitoring (Johnson et al. 1993) [K].
Unshown: P1. Source ("you told me" vs "I am") carried by the memory's own state and sharpened in sleep, with no
rewrite rule or template. Small direct R headroom (d05 type rows).

## Ranking for a second flip (judgement, not measured)
1. E_never via U3/U2: biggest fixed block (3 points), genuinely open behaviour. Risk: the recorded signals failed,
   so it needs a new signal class and an offline separability check (told vs never-told on banked probes) before any
   build; abstention must not lower R. Scorer: a never row is false when the reply names a told key OR
   `open_conv.invented()` fires (`life_weekly.py` line 373), so only a reply that declines removes the error.
2. E_stale via S1: 1.8-2.5 points plus R on updated items; most crowded record, so only a method that removes the
   host detector is new.
3. E_dup via D1: about 2 points; blocked on DG separation (prerequisite, slower than the 01-14 window).
4. E_open, role swaps: small headroom.
