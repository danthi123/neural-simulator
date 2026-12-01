# Rescope plan: sleep consolidation and the 12-12 gate (2026-12-01, rev 2 after skeptic REJECT; nothing run)

## 1. What limits sleep storage: competing hypotheses, not a diagnosis
Facts. Gradient replay of the telling alone, hippocampus off, recalls 9-10/12 at 0.1B (gradient_rank r5,
`2026-11-29-recall-per-drift-candidates.md`), and 4/4 told facts at 1.5B after one night (weekly 11-27). So telling-keyed weight
writes do reach the question. Fifteen levers stayed on one line of 44-60 recall per unit held-out KL (R1-R4,
`2026-11-28-explore-store-form.md`). The kv write's 2/12 is a verdict on that residual write form only.
- **H-cost:** a fact stored in shared weights costs drift about in proportion, whatever the key. Predicts: question-keyed
  writes sit on the line.
- **H-key:** a write keyed to the context that reads it costs less drift per recalled fact. Predicts: above the line at
  matched drift.
- **H-frame:** the drift is the telling frame and stock reply. Weakened (advantage and surprise weighting stayed on or
  below the line, R1, R4), but the stock reply is what B leaks (below), so it stays open.
S1a's DELTA +7 is NOT evidence for H-key: a retrieval-on oracle, 3 DEV lives at 1.5B, DELTA vs SHAM-DELTA +5, p 0.23
(`translation_s1a/harness_verdict.json`); the superposed standing state (0/12, common share 0.88) fits a cross-talk
reading. A lead only.

## 2. Damage is read from conversation, KL is a screen
Held-out KL cannot be the objective. Test2 K-P cut n15 KL to 0.178x B and the stock leak by 86%, yet added refusal locks
(G8a 2/6, 11 locked nights) and self-name loss (`2026-11-28-test2-read/VERDICT.md`): KL fell while a new defect appeared.
The real defects: B's stock-line leak 231/984, false memory FM-v2 about 0.5 (`bars_B.md`), K-P's refusals, and told names
intruding into open prompts ("a fox named Pixel", weekly 11-27). Every arm is therefore read on a **defect panel** of free
replies: stock leak, refusal, told-name intrusion, user-voice echo, false recall on never-told questions, KL beside. The
two best arms also get a blind whole-transcript read naming the biggest defect. No ratio is an objective.

## 3. Mechanisms: prior art, and which one is novel
Prior-art pass (12-01). Distilling a hippocampus-off cortex toward its reinstated self at retrieved questions is context
distillation ([Snell 2022](https://arxiv.org/abs/2209.15189)), distilled knowledge updates
([Padmanabhan 2023](https://arxiv.org/abs/2306.09306)), deep context distillation
([Caccia 2025](https://arxiv.org/abs/2503.08727)), parametric RAG ([Su 2025](https://arxiv.org/abs/2501.15915)) and
query-keyed training on retrieved text ([Hardt and Sun 2024](https://arxiv.org/abs/2305.18466)). Selecting by access or
surprise is prioritised replay ([SuRe](https://arxiv.org/abs/2511.22367); [frequency sampling](https://arxiv.org/abs/2410.15143)).
Nightly LoRA from the day's talk and sleep/dream phases exist ([2605.24657](https://arxiv.org/abs/2605.24657),
[2606.03979](https://arxiv.org/abs/2606.03979)). Only the lived-retrieval selection rule is left, so
**retrieval-tagged distillation is plumbing**, and so is own-voice restatement (SDFT, SEAL, 2605.24657). Study 1 uses it
as a diagnostic, not as a wall answer.

**Novel candidate: prediction-error-gated reconsolidation** (build after Study 1, under either outcome).
- **Mechanism.** At each live fetch the brain also predicts, hippocampus off, the answer it is speaking. The gap (its own
  prediction error at a real retrieval) tags the episode labile. Only labile episodes replay at night, weighted by that
  gap. When the hippocampus-off error at the question reaches zero across a sleep cycle, the episode is released from
  replay and from the hippocampus. Drift is then spent only on facts the lived day showed the cortex lacks.
- **Biology.** Reconsolidation needs prediction error at retrieval ([Sevenster 2013](https://pubmed.ncbi.nlm.nih.gov/23413355/)).
- **Closest and why it falls short.** SuRe, PER, Rho-1 and our R1/R3 score stored text offline by loss. None gates on
  the error at a real retrieval in a lived day, and none releases on it, so none cuts how many writes a day makes.
- **Uses.** A lived day, the brain's own predictions, hippocampal episodes, sleep cycles. A targeted novelty search
  precedes the build.
- **Role.** Under H-key it gates question-keyed writes; under H-cost it cuts the number of writes, the only lever left.

**Dropped.** Study 2 (restatement): plumbing, and 0.4B's line is no better than 0.1B's while 0.1B makes 2/12 usable cues
(G0Q). Study 3 (product-key overlap): its only action was "do not build memory layers", already the default.

## 4. Study 1: does the key change the cost? (EXPLORE, 0.1B, seeds 7/8)
Pool40-42 CPU via the engine after a real smoke, when the owner frees compute; nothing on the workstation.
Extend `brain/experiments/recall_drift.py` with `brain/sleep_retrieval.py`'s answer-span loss.
- **Day:** tell 12 facts; ask 6 in paraphrase, hippocampus on; the brain's spoken replies are kept.
  **Test:** same-words and paraphrase questions, hippocampus off; the defect panel.
- **Arms, each at lr 1.5e-5, 3e-5, 5e-5 (dose-response):**
  - tell_ref: telling replay (the line).
  - q_rein: asked facts distilled toward the reinstated cortex on answer tokens; a row is used only if the teacher's
    greedy answer is not a first-person copy. Unasked facts replay their telling.
  - q_own (echo control): asked facts trained on the brain's own spoken reply, assistant voice, no reinstatement.
  - q_sham: q_rein with wrong fetches.
  30 jobs at about 4.5 min, about 45 min wall. Every arm gets the same trained-token count per night.
- **Why the target differs from the echo finding.** The memory ceiling's echo (user voice 46 vs 36) came from
  reinstatement at reply time and was a presence effect (SHAM +15). q_rein may write that echo into weights; q_own cannot.
- **Kill:** user-voice share above tell_ref at the same lr on both seeds.
- **Decision rule.** Matched drift: tell_ref's recall interpolated at the arm's held-out KL. Floor: 6/12 hippocampus-off,
  4/6 asked.
  - **H-key supported:** a q arm above the floor and at least 3 items over matched tell_ref at 2 of 3 lrs on both seeds,
    defect panel no worse, q_sham not above. Next: six seeds (42-102, FACTS48 draws), then the PE gate on that write.
  - **H-cost stands:** within 2 items at every lr. Recorded at 0.1B; facts stay hippocampal for answers; the PE gate is
    built on telling replay.
  - **Below:** question keying is dropped.

## 5. Gate handling
The owner's 12-12 gate stays unchanged. The forward-only clause is expected to miss (T0 cosine 0.012-0.036; three-factor
does not descend, T2; the kv solve is not local). The miss is recorded under the gate's own fallback: local-rule milestone
missed, gradient sleep stays the declared scaffold.

**Proposed separate row (owner approval needed; ARCHITECTURE not edited):**
> | 2027-01-15 | A sleep method stores told facts with fewer conversational defects per recalled fact: six seeds at 0.1B
> and 0.4B, hippocampus-off recall at least 6/12, and at matched recall a defect panel (stock leak, refusal, told-name
> intrusion, user voice, false recall) below gradient_rank replay; KL reported. |

**Day-14 consolidation.** The fallback keeps it on the gradient scaffold: recall and the lesion already show at 1.5B
(weekly 11-27), but "high-use facts never wrong" stays unmet (test2 CUE-H 0/6 seeds). The 12-14 life milestone runs on
gradient sleep, and its stock-leak and refusal defects are what Study 1's panel tracks.

## Changes after review
- **H1:** the "key binds" diagnosis is withdrawn; H-cost, H-key, H-frame are stated with predictions, citing r5's 9-10/12.
- **H2:** S1a +7 is caveated: oracle, 3 lives, SHAM p 0.23, cross-talk rival.
- **H3:** echo control q_own, a first-person-copy filter on the q_rein teacher, a user-voice KILL, and why the target differs.
- **H4:** prior-art pass done; retrieval-tagged distillation and restatement are called plumbing; the novel mechanism is
  PE-gated reconsolidation.
- **M1:** 6/12 floor, matched-drift interpolation, matched token count, three-lr dose-response, a 3-item margin.
- **M2:** 12-12 gate unchanged; forward-only miss under its own fallback; any new target is a separate row dated 2027-01-15.
- **M3:** Study 2 dropped (0.4B line not better, plumbing, G0Q 2/12); Study 3 dropped (no action of its own); each Study 1
  outcome names its action; Day-14 effect stated.
- **Transcripts (11-15):** KL demoted to a screen. The objective is a defect panel plus a blind read, because K-P cut KL
  and the leak but added refusals.

## Review status (2026-12-01): REJECTED twice; superseded by Claude's call below
- Review 2 (sonnet): the prediction-error-gated reconsolidation is not novel (LSCP arXiv 2604.01951; retrieval-driven
  memory reconsolidation 2609.16053; labile-window architecture 2605.08538; Pronoza 2025 Hopfield PE update/new) -> plumbing.
  Study 1 leaks (q arms train on the test prompts), the 12-item / 2-seed margin is noise-sized, the defect panel had no
  null, and the evidence summary omitted cells above the band (g_adv2 s8 69, dream0 65-72, r_bfan_lr5e-4 8,8).
- Decision (Claude, delegated): no third revision round. Run only the clean diagnostic (H-key vs H-cost) as EXPLORE with
  the leak fixed: criterion on paraphrase questions of facts whose exact question was never trained (same-words reported
  as a leak check), FACTS48 (48 facts) and seeds 7/8/9, drift compared at measured matched held-out KL, and a win needs a
  defect panel no worse than the tell_ref seed spread plus a blind whole-transcript read. Novelty search comes BEFORE any
  further design; the PE gate is dropped as plumbing.
