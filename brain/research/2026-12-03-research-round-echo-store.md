# Research round: told-fact echo, content-specific store, forgetting (12-03)

Fired by the lever count: on the echo/drift family today UCD, MSH, P2 (slot keys), the slept-synapse gate (KILL-A) and
HFC all stopped. Workflow: 4 sonnet sweeps (biology of perseveration; biology of storage/forgetting; ML fact-injection
locality; in-house record) + an opus synthesis. Full text: `_scratch/research_round_echo_store.md` (citations from the
agents' knowledge, NOT checked against PubMed; treat as pointers).

## Synthesis ranking (opus) and my ruling
1. Cue-tagged capture (synaptic tagging and capture: mask each episode's replay gradient to the adapter rank units its
   own cue drove at wake; tags expire unless retrieved). RULING: NOT BUILT, a near-repeat of the 11-29 engram allocation
   (`2026-11-29-recall-per-drift-candidates.md` Result 2: masking each episode's replay to its k most excitable rank
   units raised drift and lowered recall: "fewer units carry bigger per-unit changes"). The selection signal differs
   (cue activation at wake vs replay-gradient excitability) but the write (masked, concentrated) and the read
   (unmasked: every unit speaks on every turn, so the echo would remain) are the same.
2. Misfire episodes: an emitted reply that reinstates a told episode while the hippocampal fetch margin is low is
   stored as a context-specific negative and pushed down in sleep (Oppenheim, Dell & Schwartz 2010; Norman 2007;
   closest prior unlikelihood on own outputs, Welleck 2019). Its first check is a detector: does the fetch margin (or
   similarity) at emission separate echo turns from right recall turns (AUC >= 0.8 LEAD, <= 0.65 KILL)? Needs a day-4
   replay with fetch logging (1.5B: GPU or AWS). Output-side: likely limited by the shared carrier (HFC moved the loop).
3. Dream-and-unlearn on self-sampled attractors (Crick & Mitchison 1983): sample the slept cortex on cue-free contexts,
   unlearn what recurs across unrelated contexts, keep cued episodes positive. Re-samples nightly, so it could chase a
   relocated loop; risk: the echoed fact's recall (carrier overlap, W kept 3/5/3).
- Second storage lead from the record: write told facts into the cortex's own recurrent matrix state (translation S1a
  DELTA write, +7 over OFF, p 0.118, a lead only; `2026-11-28-translation-s1a-prereg.md`); note the 11-29 standing-state
  superposition failed (the 12 deltas share one component, common_share 0.88).

## Honest call
The record does not support a sixth output-side suppression lever now: the echo and recall share one carrier (the slept
adapters), and every suppression so far either moved the loop (HFC) or cut right recall with wrong (UCD, C). The missing
prerequisite is a store where a fact lives apart from the speaking frame. Next decision (12-04): choose between (a) the
misfire-detector check (minutes once a 1.5B GPU slot exists; it decides #2 cheaply) and (b) scoping the recurrent-state
DELTA store as the content-specific store at 0.1B. No build tonight: the 3090 is off-limits (owner gaming), and no
design has passed review.
