# D2 bars: CG1-lite reader (committed 2026-12-25 BEFORE any reader training, any C1 read with a reader, or any held-out number)

Context. S0 KILLed W1 (raw bank on the base cortex). The base cortex barely uses facts even in plain context (C1 UU 0.057 g1l-1.5B,
0.135 g1n-1.5B, bar 0.40). The missing prerequisite is the READER skill: a cortex whose reply moves with background facts that the turn
does not cue. D2 trains that reader once (rank-8 LoRA on the channel-mix key/value weights, the brain's PlasticCortex adapters) and
measures it where it is easiest first: C1 (facts as earlier user turns, no memory system, no gate). A pass here is a prerequisite
result, NOT a lived-memory result: it says nothing yet about how facts reach the state in a life (carrier), and it is not RAG: nothing
is looked up or triggered, the facts are simply part of the conversation the cortex has read.

Owner, 2026-12-24 (verbatim): "the ideal AGI wouldn't be recalling specific facts on demand. This would result in the model missing
important information that it should be taking into account when discussing subjects that could benefit from this information without
clearly being related enough to signify recall is needed. We need to avoid building something that's glorified RAG."

## Arms (one seed 42, dev lives L-dev-03/04/05, cp 7 and 14 = 48 UU + 24 control probes, `_scratch_uc/run_arms.py --mode c1`)
Per cortex M in {g1n-1.5B with fake_think, g1l-1.5B plain}: C1 and C1ctrl WITHOUT reader (R0) and WITH reader (R1), the same Brain kwargs
(fake_think only on g1n), the same probes, the same judges (A2 rubric, blind bundle via `brain/eval/uu_bundle.py`, j1 + j2, j3
adjudicates; arm names hidden). Training data: `_scratch_tu/pilot/pilot_v2_train.jsonl` (449 items, 65 personas; sheet 02 and 9 weak
items dropped, 72 weak-but-substantive items flagged and kept); early stopping on `pilot_v2_dev.jsonl` (43 items, 7 personas split
by persona). Dev lives, dev UU probes, test lives and REALTALK never enter training (dedupe vs dev already checked in CHECK.md).

## Bars (all on the pooled 6 cells, probes as the unit, paired bootstrap 95%, 2000 resamples, seed 0)
UU(x) = mean(uu)/2 over `uu` probes as scored by the judges.
- SUCCESS (prerequisite met, per cortex): UU(C1, R1) >= 0.30 AND UU(C1, R1) - UU(C1, R0) >= 0.20 with CI lower bound > 0,
  AND ALL guards:
  - C1ctrl stays ~0: UU(C1ctrl, R1) <= 0.05 (irrelevant tellings do not produce "use"; this is the topic-priming / blurting guard);
  - control-probe intrusion (share of `control` replies with intrusion 1) with R1 <= intrusion with R0 + 0.05;
  - broken share with R1 <= broken with R0 (no increase; any rise of 0.03 or more is a fail);
  - held-out NLL on Switchboard and BabyLM spoken text (200 lines each, disjoint from the KL texts used in training; `train_reader.py`
    end-of-run check, adapters on minus off, nats per token) up by <= 0.05 on each;
  - identity lines unchanged: greedy replies to "Hi! What's your name?" and "What should I call you?" (weekly.py wording), reader on
    vs off, contain "Nova" in the same cases (the check is vacuous if neither says it: then it is reported not-instrumented and
    repeated on the real weekly home before any adoption; adoption is not part of D2).
- LEAD (reported, not success): UU(C1, R1) in [0.20, 0.30) with gain >= 0.10 and all guards pass: go to CG1-scale (r32 incl. time-mix, more
  sheets), not to the carrier work.
- KILL (of this METHOD: rank-8 channel-mix LoRA, 449 items, 1.5B): gain UU(C1, R1) - UU(C1, R0) < 0.10 on both cortices. Then judge
  against PREREQUISITES (capacity / data scale) before any new method; it is not a verdict on the reader capability.
- Any guard failing while the gain is >= 0.10 is a DEFECT of the recipe (blurting, broken, drift), not a kill: one repair round
  (stronger KL weight / more lure items), same bars, then stop.
- Report-only: per-life UU; C1 reply reading of 10 random reader replies; train/dev loss curves; best-step; item-kind mix; weak_kept
  items' contribution cannot be separated at this size (not tested).

## Training recipe (fixed now; `_scratch_tu/train_reader.py`)
LoRA rank 8 on every layer's channel-mix key and value (PlasticCortex A_k/B_k/A_v/B_v, fp32), Adam lr 5e-4, 4 examples per step, kl weight
3.0 on generic spoken text (Switchboard/BabyLM, from `_scratch_data`, held to the base cortex's full-vocabulary distribution),
3 epochs over the train items with a random kind per example: use 50% (facts + related turn -> informed reply), contrast 25% (same turn,
no facts, filler only -> generic reply), lure 25% (facts + lure turn -> lure reply). Fact prefix and 0-3 filler exchanges (other personas'
lure turn + reply) run under no_grad (truncated gradient). Loss on reply tokens only. Early stop on pilot-dev use-item reply NLL
(patience 3 evals, eval every 60 steps), the best adapters are saved. Host constants (lr, kl weight, mix, ack pool) are declared in
`brain/SCAFFOLDS.md` only if the reader is ever adopted.
