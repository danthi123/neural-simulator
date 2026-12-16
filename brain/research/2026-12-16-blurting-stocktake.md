# Blurting stocktake after 22 levers (12-16)

Inputs: three research reports (record synthesis, literature lens, prerequisites/scale lens) and a critic's spot-check.
I re-read HANDOFF.md, ARCHITECTURE.md sections 1-2 and 4, PREREQUISITES.md line 53, SCAFFOLDS.md rows 10-17, the SBL 0b
result, the round-3 DNE result, the qkey read and the savings-trunk diagnosis. All of this is read-only work: nothing
was run. Paths are relative to `_scratch/wt-mixday/brain/` unless stated.

## 0. Plain-language summary

- **What we know.** After sleep, the brain stores what you told it as a general habit of saying it. It does not store
  it as "the answer when asked about X". That is why the same thing that lets it answer you (65/72 told questions with
  the hippocampus off) also makes it blurt.
- **Why 22 methods failed.** Every one tried to switch that habit on and off at the right moment, either from the
  outside or by reading it. There is nothing inside the habit to read, and switching it off also switches the
  knowledge off.
- **The fix has to be at the write.** Sleep must learn "fact given its context", not "say the telling".
  PREREQUISITES.md already lists this as missing: "replay cue form ... NOT-READY. A form-limit NEGATIVE ... is the
  expected failure."
- **My call.** Keep the arc for one more, cheap, decisive read at the write (about 1 GPU-hour, one home). If even an
  oracle cue at write time does not cut blurting, park blurting at 1.5B and move to the 2027 Q1 substrate work. Do not
  add a 23rd wake-side gate.
- **Confidence.** Moderate. The root cause is inferred mostly from readers that found nothing. One positive control
  (the oracle-cue arm below) would turn it into a demonstrated cause or retire it.

## 1. What the 22 levers jointly established

1. **The slept adapters carry both the knowledge and the blurt, and the hippocampus carries neither.** Slept synapses
   off: intrusions 0/72. Hippocampus off: 29/72 intrusions remain, and the fetched episode is unrelated to the echoed
   fact in 63/64 echoes (`research/2026-12-04-intrusion-research-round.md`). With the hippocampus off the brain still
   answers 65/72 told questions, including reworded ones (SBL Step 1 banked OFF arm, `2026-12-15-sbl-step1-prereg.md`).
2. **Deciding whether a turn is a told question is solved, and reaches the oracle ceiling.** On held-out s206-211,
   SBL gets ci 35 against oracle toldlic 35 (INTACT 4), with intrusions 1 vs 21 (`2026-12-15-sbl-0b-prereg.md` lines
   76-77). On the weekly: fox 0 vs 17/18, blurts 0 vs 20 (HANDOFF). The dev-home figures in that file (ci 32, toldlic
   38, line 17) are a different row set and are not comparable.
3. **No reader has found a cue address in the slept contribution, while the frozen cortex has one.**
   - CRL: slept on-minus-off points at the asked episode on 5/96, below shuffled (11/96). The frozen cortex's own deep
     change does so on 57/96 (`2026-12-13-crl-s0a-prereg.md`).
   - OAL: the told key is in the top 1% at its own position on only 5/37 (`2026-12-16-blurt-licence-design-round-3.md`
     section 5).
   - Unit and subspace reads: 0.943 of the told-key lift sits in non-selective units; a separating subspace exists in
     0/24 layers (`experiments/results/blurt_s0/POOLED_READ.txt`).
   - Caveat: these are absences of a reader, not a positive demonstration. CRL's below-shuffle score is the closest
     thing to positive evidence.
4. **Suppression and dose are not cue-specific, so every gain or hold slides along one frontier.**
   - UCD depressed the told value after a foreign cue and after the right cue by the same ratio (0.48x vs 0.57x;
     `2026-12-03-uncoupled-reactivation.md`).
   - HFC: the loop moved to another told sentence.
   - SIRH: any hold toward the frozen readout removes about 1/3 of the lift. SIRH closure was 0.41/0.31 against SHAM
     0.36 (`2026-12-08-blurting-lever-prereg.md` Stage 0b).
   - erm_r's content minus intrusions is 16, below fixed damp:0.5 at 19 (`2026-12-13-erm-r-plumbing-0b-prereg.md`).
   - A partial gain brings the fox back: SBL g_nofire 0.25 gives the fox on 6/6 (HANDOFF).
5. **A gate driven from outside (the hippocampal index) kills knowledge wherever its address misses.**
   - On the weekly, "What do I do for work?" never fires (S_all top-1 is the Volvo row, rho 0.06), and keyed recall
     falls to 49 vs 65/72.
   - With the hippocampus lesioned, SBL keyed recall is 0 vs 65 (SBL Step 1 Result).
   - B*'s top-8 holds the asked fact on only 47/96 reworded questions (`2026-12-15-rmr-gate-0a-result.md`).
   - The literature has the same trade-off in mixture-of-LoRA routers: rephrases fall outside the gate, and gated-off
     knowledge is gone (ELDER arXiv:2408.11869, LEMoE arXiv:2406.20030).
6. **A frozen-state key at one slot encodes frame and person, not fact.**
   - CKG: own group opens on 22/48, frame-sharing false opens on 25/51, gate peaks on person tokens
     (`2026-12-15-ckg-0a-result.md`).
   - DNE is not a clean negative. Its LEAK 0.452 and AUROC 0.000 are length artefacts (round-3 lines 353-355). It fires
     0/28 at the slot.
   - DNE's post-hoc onset read (q99 threshold) fires the own group on 13/28 told rows vs any group on 3/42 open rows.
     That is a lead for whether to speak, not for which fact.
7. **Which sentence captures the replies is unstable and not set by dose.**
   - Replay count does not predict which fact intrudes (Spearman 0.03, intrusion round).
   - s14 night 1 answers 12/58 rows (14/58 on the 3090) with "I'm crocheting a blanket in ochre". On s16 the attractor
     is the brain's own identity sentence "I'm (called) Nova", on 14 rows (`../wt-decay/brain/research/2026-12-11-savings-trunk-diagnosis.md`).
   - So a permanent episode can win the same competition. The savings arc was closed on exactly this collapse.
8. **The record predicted this class of failure.** PREREQUISITES.md line 53 says replay carries the telling text but
   not the question or a brain-made cue: "Readiness: NOT-READY. A form-limit NEGATIVE ... is the expected failure."
   Most of the 22 levers were run while that row was NOT-READY.

## 2. Best-supported root cause and the missing prerequisite

**Root cause (hypothesis, best supported).** Sleep writes each telling as a cue-free marginal: cross-entropy on every
token of `text + "\n\n"` in the "User:" frame (`sleep.py`), into dense, shared rank-8 feed-forward adapters (SCAFFOLDS
row 10). The adapters learn p(telling), a context-free bias toward told tokens and sentences. The only cue-to-fact
addressing anywhere is the frozen cortex building a slot from what it hears (fact 3: 57/96).

Recall and blurting are then one computation: a frozen, cue-built slot filled by a slept, cue-independent prior.
- Asked "what do I do for work?", the frozen cortex opens a job slot and the prior fills it. That is recall, and it
  survives rewording and hippocampus off.
- In "a fox named __", the slot is open and the prior fills it with the cat's name. That is blurting.
- In "I'm feeling __", a first-person sentence slot is open, and the strongest told "I ..." sentence fills it.
- When one sentence's prior is strong enough, it wins every slot. That is the collapse (fact 7).

This explains why both families of fix fail:
- Gates that read the slept term find no address (fact 3).
- Gates fed from outside miss rewordings and silence the knowledge (fact 5).
- Holds and suppression move the whole prior (fact 4).

**Missing prerequisite.** A cue-conditioned write ("replay cue form", PREREQUISITES line 53). Its biological
counterparts are:
- context-bound consolidation: what is stored is fact given encoding context (Howard & Kahana 2002, temporal context
  model);
- novelty-gated plasticity, where what gets written is the part the cortex could not predict.

Near-duplicate separation (PREREQUISITES line 24) is the same gap seen from the store side.

**Honest uncertainty.**
- *The competing reading:* the slept term does carry an address, and we built the wrong readers. Against it: CRL
  scored below shuffle, and UCD showed equal suppression ratios under a manipulation, not a read. It is not excluded.
- *Scale:* 0.1B does not blurt, but it also stores almost nothing (`experiments/results/cds_step0/READ.txt`), so it
  tells us nothing. No 0.4B or 2.9B read of the slot-times-prior split exists. Paraphrase selection is non-monotone
  across sizes (PREREQUISITES line 26). A failure at 1.5B is therefore not a scale verdict either way.
- *Biology:* CLS (McClelland et al. 1995; Kumaran et al. 2016) and Gekhman et al. 2024 (arXiv:2405.05904) both predict
  that fast fitting of arbitrary new facts into dense weights over-generalises. Part of the defect may be the price of
  writing 30-43 tellings into rank-8 weights in one night, whatever the write form.

## 3. Next method classes, ranked by expected value per GPU-hour

Common rules for all three:
- Each first read is EXPLORE on dev homes (s200-205), with no claim.
- Re-sleeping a banked night does not reproduce it, so every read includes a paired re-sleep of the current recipe
  (A vs A', same plan and seed) as the noise floor.
- Run a record check first (`tools/before_you_build.sh`). I found no surprise- or slot-weighted sleep loss in
  `sleep.py` or `research/`. The 11-15 "answer-only" arm was a hippocampal delta, and the 11-29 "masked write" was a
  parameter mask, not a loss mask.
- Times are estimates and unverified. Time the first night and stop if it runs over 2x.

### Rank 1: surprise-carved replay (SCR): a write conditioned on the telling's own context

- **Mechanism (novel part).** At sleep, each replayed telling is weighted per token by the frozen cortex's own
  prediction error on that telling (its surprise, which `modulators.py` already computes for encoding gain), passed
  through a fixed sharp nonlinearity.
  - Tokens the cortex could predict ("I drive a", "My cat is called") get near-zero weight. The unpredicted fact span
    ("red Volvo", "Pixel") carries the loss.
  - The adapters then learn p(fact | the telling's own preceding context), not p(telling).
  - This needs no keyword list, no template and no frame change: the same "User:" text with the brain's own novelty
    signal deciding what is written. It is biologically a novelty-gated write (dopaminergic gating of hippocampal-cortical
    plasticity; Lisman & Grace 2005 [from memory]).
  - The weighting function would be a declared scaffold row (it replaces SCAFFOLDS row 10's uniform loss).
- **Closest priors (plumbing).**
  - Answer-only / completion-only loss masking in fine-tuning.
  - Selective-token language modelling (Rho-1, Lin et al. 2024 [from memory]).
  - In-house: qkey2 q_own, a 0.1B lead. It used the answer-only loss on lived turns, gave user_voice 0.01-0.21 vs
    0.49-0.95 and echo ~0, but "learns nothing for told-only facts" (`research/2026-12-01-qkey-read.md` lines 24-27).
- **Prediction, stated now.**
  - Whole-sentence echoes, the feelings blurt and the night-1 collapse should fall, because the frame tokens are no
    longer written.
  - Slot-level leaks like the fox may survive, because p(Pixel | name slot) is still learned and "a fox named" is
    frame-similar.
  - The read tells us which part of blurting is the cue-free write.
- **First cheap read (<1 GPU-h, one home s200, four nights).** The four arms:
  - A: current night;
  - A': re-sleep of A, the noise floor;
  - SCR;
  - ORACLE: each telling preceded by its own ledger question as cue. This is a ceiling diagnostic only, never in
    `Brain`, and it tests the hypothesis rather than a mechanism.
  - Reads:
    - the existing harness lines (content, intrusions, fox, feelings, collapse group size);
    - hippocampus-off keyed recall, verbatim and reworded;
    - the OAL own-position read (baseline 5/37).
- **Stop/go (fixed before data).**
  - **GO** to s201-205 and then a six-seed prereg if all three hold:
    - SCR open/greet intrusions plus echoes are at most 0.5x of A;
    - SCR hippocampus-off keyed recall is at least 0.85x of A;
    - both differences exceed the A vs A' gap.
  - **STOP SCR** if intrusions fall but recall falls in proportion. That is the dose frontier again: compare against
    damp:0.5.
  - **PARK the hypothesis** if ORACLE also leaves intrusions within the A-A' noise at equal recall. In that case the
    cue-free write is not the cause, and the reading in section 4 applies.

### Rank 2: a conjunctive slept store, gated by the cortex's own matrix memory and trained jointly at sleep

- **Mechanism (novel part).** Each adapter's output is multiplied by a small gate computed from the cortex's own WKV
  matrix state, which is its fast k->v synaptic memory, not token embeddings.
  - The gate and the adapter learn together in sleep. Replayed tellings are the positives. The night's own lived
    non-told turns (SCAFFOLDS row 13's target, "the day's own lived non-episode experience") are the negatives, held to
    the frozen readout.
  - This uses the owner-granted 2nd sleep slot (12-15, activity-dependent allocation).
  - It differs from CKG and DNE in two ways: the key is learned jointly with the content, and it reads the
    associative memory rather than a fixed layer-12 or channel-mix state.
- **Closest priors.**
  - Mixture-of-LoRA routers with deferral (ELDER, LEMoE). Their known failure is the rephrase-vs-locality trade.
  - Memory layers and sparse memory fine-tuning (Berges et al. arXiv:2412.09764; Lin et al. arXiv:2510.15103).
  - Engram allocation.
  - Designed in house as ACS and CREG, never run.
- **First cheap read (<1 GPU-h, one home, two nights: gated vs ungated).**
  - Gate mean on reworded told-question reply positions vs open/greet positions.
  - CRL-style address read (slept on-off points at the asked episode; baselines 5/96 slept, 57/96 frozen).
  - Hippocampus-off keyed recall.
- **Stop/go.**
  - **GO** if all hold:
    - the gate on told rows is at least 2x the gate on open rows;
    - CRL-style address on that home's told rows is at least 50% (vs ~5% today);
    - hippocampus-off recall is at least 0.85x of ungated.
  - **STOP** if any of these:
    - the gate ratio is at most 1.5x;
    - the gate peaks on person or frame tokens, the CKG signature;
    - recall drops by more than 15%.
- **Why second.** CKG and DNE show that the cortex state near a slot mostly encodes frame and person. Joint training is
  the only new ingredient, and the router literature does not show it fixing rephrase coverage. Prior about 0.15.
  - Its value rises if Rank 1 GOes partly (the whole-sentence part fixed, the fox remaining). It would then be aimed at
    the residual slot-level leak.

### Rank 3: learned inhibition from the brain's own blurts

- **Mechanism (novel part).** When a reply blurts and meets a mismatch, the mismatch tags the blurted span in the
  episode. The mismatch is the teacher's or user's correction, which is allowed host code (teacher), or the cortex's own
  surprise at the next user turn.
  - At sleep, tagged spans are replayed in their lived context with the slept readout held to the frozen one at those
    positions only.
  - This is reality filtering learned from experience (Schnider; Anderson & Green 2001, think/no-think). No lever so far
    has learned from the brain's own errors: all used fixed rules.
- **Closest priors.** Unlikelihood training (Welleck et al. 2019 [from memory]); in house, SIRH (holds on dreamed
  turns) and UCD (negative-only).
- **First cheap read (<1 GPU-h, one home, A vs A' vs inhibit).** Use the banked weekly blurts (fox story, feelings) as
  tagged spans. Test on held-out story and feelings prompts and on told questions, verbatim and reworded.
- **Stop/go.**
  - **GO** if held-out intrusions are at most 0.5x of A while hippocampus-off told recall stays at least 0.85x. That
    means it beats UCD's equal-ratio result.
  - **STOP** if told recall falls by the same ratio as intrusions (a UCD repeat), or if blurting relocates to another
    told sentence (an HFC repeat).
- **Why third.** UCD already predicts failure in the current dense adapter. This class only makes sense once the store
  can hold "after this cue" apart from "after that cue". It stacks on Rank 1 or 2 and does not replace them.

**Not ranked (diagnostic, not a method): scale.** A 0.4B or 2.9B read of the slot-times-prior split (CRL address,
UCD ratio) would tell whether a 1.5B negative is a scale verdict. It costs whole lives at a new size. 2.9B fit on the
3090 is unverified, and 0.4B is under-trained at current settings (PREREQUISITES line 48). Run it only if Rank 1's
ORACLE arm is ambiguous.

**Closed, do not re-enter.** Any gate, licence or contrast that reads the slept contribution. Global per-turn gains fed
by the hippocampal index. Single-layer frozen keys or imprints with fixed thresholds. Frozen-readout holds and
dose/schedule changes. Negative-only suppression.

## 4. KEEP / PARK

**Recommendation: KEEP for exactly one decisive read (Rank 1 with its ORACLE arm, about 1 GPU-h on s200, up to
about 5 GPU-h if it GOes to s201-205). Then decide.**

- **ORACLE cuts blurting at equal recall.** The cause is confirmed. Keep the arc, and run SCR (and then Rank 2 for any
  residual fox leak) to a six-seed prereg. This also reopens the savings arc, which was closed only on this collapse.
- **ORACLE does not.** PARK blurting at 1.5B as "dense low-rank one-night consolidation of arbitrary facts
  over-generalises; no write form tested fixes it". Keep SBL (`hilsb`) as the best opt-in mitigation: it removes the
  weekly fox at a known cost to reworded recall. Then move the effort to the 2027 Q1 spiking-substrate row.
  - The write-form question does not go away there: a local rule on the substrate must also write "fact given
    context". The ORACLE and SCR reads are the cheapest way to learn what that rule must do, so they are not wasted
    either way.

Why not park now: 22 levers have all been gates, reads, holds and doses. The one class the record's own PREREQUISITES
row names as missing (the write form) has never had a run at 1.5B. One hour of GPU is cheap against a month of levers.

Why not keep open-ended: every lever has failed against a prior well under 0.5. The milestone row after 12-14 is the
2027 Q1 substrate. The savings, cued-recall and transfer milestone cannot be scored until blurting is fixed or parked.
Lever count discipline: if Rank 1 STOPs, do not open a 24th lever on blurting at 1.5B without a scale read.

## 5. Decision question for the owner

Rank 1's brain-native form (SCR) needs no ruling: it keeps the "User:" telling and changes only which tokens are
written, using the brain's own surprise. One stronger variant does need a ruling. It is the qkey2 q_own form: sleep
replays the brain's own lived (question it heard, its own answer) turns, with the loss on its answer only. It was
refused on 12-10 as an assistant-frame move (`research/2026-12-10-blurting-write-side-round.md` line 249).

**Question:** If SCR GOes only partly, may sleep also replay the brain's own lived question-and-answer turns (loss on
its own answer, in its own speaking turn)? Or is that inside the 11-27 perspective stop line? Without an answer,
I treat it as barred and go from SCR straight to Rank 2.

## 6. Corrections after the memo (Claude, 12-16, record check before building Rank 1)

1. **Rank 1 (SCR) has an in-house prior the memo missed: HFC "mask"** (`2026-12-03-heard-frame-consolidation.md`,
   Step 1', `Brain(sleep_frame_bind="mask")`): the replay CE only from the frozen cortex's surprisal-peak onset on. On
   4-day lives s10-12 it was mixed with no LEAD (n4 open intrusions 3/3/3 vs B 3/4/3; s10 echo cut after day 2, s11/s12
   not). SCR is the soft-weighted form of that hard cut, so its prior is low; it is NOT built.
2. **A scale read exists: 2.9B blurts more, not less** (`2026-11-16-onset-2.9b.md`, commit 279332a30: open-turn loops
   30/72 at 2.9B vs 10/72 at 1.5B on the same GPU). "No 2.9B read" in section 2 is wrong; scale (1.5B -> 2.9B) is not
   the lever.
3. **Decision (Claude, owner-delegated night):** the blurting arc is **PARKED** at this architecture. `hilsb` stays an
   opt-in (it is the only lever that removes blurting, at the costs Step 1 measured). Reopening needs an architectural
   change of the slept store (Rank 2 class) or the owner's answer to section 5's question; no 23rd small lever.
