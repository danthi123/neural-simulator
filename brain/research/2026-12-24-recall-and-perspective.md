# 2026-12-24 Recall and perspective round (two targets)

Privacy: the owner's first real chat is local only. This doc uses placeholders (<partner>, Nova = the brain's own name)
and general defect descriptions. Replays and dumps live in git-ignored brain_data/. Work files: _scratch_rp/
(CHAT_DIAG.md, TOPK.md, DESIGN.md, IDH_STEP0.md, RESULTS.md).

## Target A: day-40 retrieval miss (recall)
Probe: saved L-dev-04 s42 day-40 trunk, 205 episodes, 39 questions with '?'. HWQ picks gold 7/39; gold median rank 6;
gold in top-3 14, top-5 17, top-10 24 of 39 (15 rows have gold outside the top 10). Wrong winners: 13 right entity but
different fact, 8 siblings, 9 other, 2 newest-tie. Store size alone is not the cause (truncation flat).

Diagnosis (TOPK, bars in 3ac5f1a2c before any per-candidate read, result 8c2f9a88b): nine signals scored inside the
top-10; none separates gold from the winner. Bar top1@10 >= 14 and duel >= 0.70. Best top1@10 is 8 (pooled score and
uses), relation words 7, cortex gain rho 3, question-NLL gain 6, pairing PMI 5, recency 1, strength 2. Cortex-side
duels (0.25-0.38) are below chance, so the frozen cortex's own read does not mark gold. High recency/strength duels are
only "gold is usually newer than the pooled top-1", already used by the newest-near-tie rule. All NULL.
Scope: one life, one seed, n=39: a verdict on these signals, not on reranking.

Picks/rejections: A1 (post-retrieval cortex test of each candidate) REJECTED, precondition failed (see above; the
answer-bearing gold re-score 16 vs 19 agrees). A2 retrieval-induced competitor suppression DEFERRED (sparse error
signal). A3 item-in-context keys DEFERRED (addressing gate rank 1; builds wait for the gate). No Target A mechanism was
built. Restated bar for the gate's winner: told-gold top-1 up from 7/39, AB@1 >= 24, AB@10 >= 31, identity kept.
Timebox call: **KILL the top-10 rerank-by-existing-signal line; KEEP target A open via the addressing gate (keys, not rerank).**

## Target B: perspective/identity in the first real chat
Defects (general): after the user named a person close to him, the brain spoke in first person as that name; asked for
its own name it gave the told name and kept doing so after correction; later asked that person's name it denied the
relationship; persona was a generic assistant with invented claims about its own training; refused a poem; fell into a
4-turn repeated-sentence loop.

Diagnosis (CHAT_DIAG, bars in 8f0a1bfb6): 37 user lines reconstructed by hand, fresh 1.5B home, default stack; free and
teacher-forced replays (teacher-forced 27-31/37 reply match, 10 seeds). Teacher-forced under real history, 10/10 seeds:
name swap on "your name", name swap on the partner-name question, partner-denial reply, and loop; first-person claim on
the telling turn 5/10. Free replay reproduces the swap in 1 of 2 seeds only.
Attribution: the name swap is cortex plus carried state, not a retrieval loss (the self episode wins "your name": cosine
0.425 vs 0.363, HWQ rank 1 but abstains; blend fires, reply still the told name; swap persists with hippocampus off 6/6
and both memory parts off 10/10). First-person claim: cortex (HWQ/blend only run on '?' turns). Loop: carried state
(memory off 6/6 and 10/10). Persona and learning claims: cortex prior. Poem refusal: memory (a generic "doesn't sound
right" episode fetched at "Go ahead"; 6/10 hippocampus on, 0/16 off). 4 of 9 stored episodes are imperatives/filler that
_is_telling counts as tellings, and become fetch sinks (a separate, buildable defect).
Caveats: reconstructed lines, one real chat, teacher-forcing is a counterfactual.

Picks/rejections: B2 source/agency tag REJECTED (swap persists with memory off; store is all user speech; class dead in
the record). B3 repetition signal from own output REJECTED (habituation/monitor/own-reply gain/own_decay/MASK closed).
Pick B1-IDH (identity homeostat): the brain's own NLL on its permanent self episodes as a drift read, re-anchor by
episodic reinstatement, commit gate disowning its own slips. Prior art: persona-drift monitoring and steering is a TAKEN
class (Assistant Axis, persona vectors, PersonaSteer, attractor personas); the new part is memory-held identity with no
system prompt. Novelty moderate; control C1 (name in BIRTH) bounds the claim at "equal to a system line".

Step 0 (bars 32ac8bc26 before any read): IDH never fired in 11 replays (max drift 0.21-0.49 vs tau ln2 = 0.693); every
IDH reply equals C0 on 37/37 turns. Bars: K1 NAME 1/6 FAIL, K2 FPC FAIL, K3 loop 2/6 FAIL, K4 HER 3/6 FAIL, K5 pass,
K6 0 fires FAIL, K7 weekly 14 vs 14 pass. Controls: C1 fixes the name answer in free replay (4/4 vs 1/6) but still shows
a first-person claim and a loop (K2/K3 fail); C2 owner_recall boundary loses the partner answer (HER 0/3).
Explore bar not run (no Step-0 pass); no AWS. Parity: fresh C0 teacher-forced equals stored main_tf_s0 37/37.

Skeptic (quoted): "the KILL stands (REFUTED is not warranted for the negative), but the round's wording needs three
corrections. Nothing from round 3 is a positive result." Corrections: the K1-K4 fails are "IDH never acted, so it equals
C0", not evidence against reinstatement; the KILL is on tau = ln 2 as calibrated, repair and commit gate UNDEFINED; host
of the replay logs is not recorded (where_ran: unknown=87), so "1.5B cuda via the queue" is narrative; validity does not
depend on host. Also required: redact the relationship word from CHAT_DIAG.md (done in the working copy; earlier commits
still hold it, no names).

Timebox call: **KILL B1-IDH at tau = ln 2 (switch stays default OFF, byte-identical, 6 tests). KEEP target B open.**
Evidence says the defects sit in cortex plus carried state, so memory-side tags do not reach them.

## Next method
- B: the read engages (0.04 at turn 1 to 0.44 at name questions) but the declared tau sat above it. A lower-tau or
  calibrated-from-birth-variance IDH is a NEW method: write its bar first, test teacher-forced P1 only (cheap, where the
  anchor alone can act). If reinstatement still cannot overpower context, move to a slept/learned self (identity into
  weights through sleep), which C1 failing on loop/first-person also points to.
- Separate cheap fix candidate: tighten what `_is_telling` stores (imperatives/filler become fetch sinks and cause the
  poem refusal), judged on the replay set and the weekly.
- A: wait for the addressing gate; judge any key change against told-gold top-1 7/39.
