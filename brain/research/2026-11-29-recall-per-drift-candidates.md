# Recall per unit of drift: candidates (2026-11-29, EXPLORE `explore_recall_drift_01b`, no prereg, a map)
**Wall** (`2026-11-28-explore-store-form.md`): at 0.1B recall of 12 told facts rises with adapter movement, and so does
drift; at matched drift the forms recall about 6-8/12. Record check: the CLS reinstatement gate (08-06) and the 08-20
sleep-replay result are old-track; nothing on where the update goes inside a night. Not solved here: the KL-to-pretrained
keep restores the base refusal habit (`results/2026-11-28-fresh-refusal-probe/read.md`); all candidates keep that target.
**One observation that shapes the list.** Each told episode is `User: <fact>\n\nAssistant: Okay, I'll remember that.`
Replay CE trains every token, so much of the update teaches the frame and the stock reply, which then shows at every
`Assistant:` (the held-out drift frame). In the 24-step local smoke the changed cortex's dreams already answer unrelated
user turns with "Okay, I'll remember that." 

## 1. Hippocampal-advantage plasticity (`--adv-power p`), built
- Mechanism: before the night the pretrained cortex reads each episode cold and reinstated (after a first reading). Per
  token, gain = max(0, logp reinstated - logp cold): what only the hippocampus' copy predicts. Replay CE is weighted by
  gain^p (mean 1), so tokens the cortex already predicts stop driving plasticity.
- Biology: CLS (the hippocampus teaches what the cortex cannot predict); prediction-error gating (hippocampal-VTA loop,
  synaptic tagging).
- Closest: context distillation ([Snell 2022](https://arxiv.org/abs/2209.15189)) matches the whole with-context
  distribution on every token; Rho-1 ([Lin 2024](https://arxiv.org/abs/2404.07965)) needs a separately trained reference
  model and picks learnable pretraining tokens. Neither isolates what only the hippocampus holds of a lived episode.
- Uses: a reinstatable episode store; the cortex's own cold vs reinstated predictions.
- Signature: at r5 (rank lr 5e-5) heldout_kl_dev falls with recall about the same; `recall_per_heldout_kl` above the
  r15-r3-r5 line. g_adv2 checks that the effect does not depend on the form.
- Could fail: the name is weighted in the telling form but recall needs it behind a question (form limit); or the stock
  reply was never much of the drift.

## 2. Day-residue dreams, re-dreamt by the changed cortex (`--dream-n 12 --dream-every 80`), built
- Mechanism: 12 dreams of 32 tokens each. The cortex free-runs (T 1.0, top_p 0.7) from the opening tokens of each episode
  (the frame the day was heard in), and the pretrained cortex's reading of each dream joins the keep set. Every 80 steps the
  CURRENT cortex re-dreams, so the KL lands on what the night's changes make the brain say.
- Biology: REM dreams carry day fragments; REM reverse learning (Crick and Mitchison 1983).
- Closest: [SSR (Huang 2024)](https://arxiv.org/abs/2403.01244) synthesises old-task rehearsal between stages;
  [GKD](https://arxiv.org/abs/2306.13649) distils a fixed teacher on student samples. Neither seeds from the new episodes
  nor re-dreams within a night to find its own leaks. Nearest to a known recipe of the four; the new part is the
  day-seeded, per-cycle, on-policy form (dream0, dreamt once by the pretrained cortex, is the off-policy control).
- Uses: the cortex's own generations, a lived day, several cycles in a night.
- Signature: dream80 heldout_kl_dev below r5 and dream0 at the same recall; r15_dream80 tests the low-drift end.
- Could fail: 12 x 32 tokens is too narrow; or dreams carrying the leaked reply fight replay and pull recall down too.

## 3. Consolidation-gated replay over sleep cycles (`--cycles 4 [--stop-ce 0.5]`), built
- Mechanism: four cycles. At each cycle start the cortex (hippocampus off) is scored on each episode by gain-weighted CE
  (nats on the hippocampus-only tokens). Replay draws in proportion to strength x that CE, so weakly held facts get the
  most replay. With stop_ce, a held episode leaves replay, and the night ends when none is left.
- Biology: replay favours weakly learned items ([Schapiro 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6156217));
  sleep cycles; hand-off once the cortex holds an episode.
- Closest: [PER (Schaul 2015)](https://arxiv.org/abs/1511.05952) ranks transitions by TD error to learn faster; no
  store-off scoring of the cortex, no release of a held memory, so no saved update size.
- Uses: sleep cycles, the store's strength, the cortex's own predictions.
- Signature: cyc4 more recall at r5's drift; cyc4_stop r5's recall with steps_run < 240 and lower drift.
- Could fail: telling-form CE is not recall; or 0.5 nats is never reached (smoke: about 5.4 at start, 1.4 at step 16).

## 4. Engram allocation per episode, not built (next if 1-3 move the line)
- Mechanism: for each episode, allocate the rank units most excitable on its context and least active on keep or dream
  text, and mask that episode's replay gradient to them.
- Biology: CREB-excitability memory allocation (Josselyn and Frankland 2018) and co-allocation (Rashid 2016).
- Closest: [HAT (Serra 2018)](https://arxiv.org/abs/1801.01423), PackNet: task-level masks with a task ID; here per
  episode, by the cortex's own excitability at encoding.
- Signature: lower false recall and drift at equal recall. Could fail: 8 units x 12 episodes leaves too little capacity.

## Grid (16 variants x seeds 7, 8; each job at most about 5 min)
References: g_ref, r15_ref, r3_ref, r5_ref (the drift line). Advantage: r5_adv1, r5_adv2, r15_adv2, g_adv2. Cycles:
r5_cyc4, r5_cyc4_stop. Dreams: r5_dream0, r5_dream80, r15_dream80. Combinations: r5_adv2_dream80, r5_adv2_cyc4_stop,
r5_all. Read: above the line = more recall than the references at its own heldout_kl_dev (and generic_kl). Next: the variant
furthest above goes to six seeds against r5 and r15 and to the weekly transcript. Nothing above: these three methods do
not move recall per drift at 0.1B; try candidate 4, then judge against the form limit and 0.4B.

## Result (EXPLORE, 11-29 05:15 UTC, 32/32 jobs, seeds 7 and 8; `results/explore_recall_drift_01b/explore_table.md`)
Reference line (gradient_rank lr 1.5e-5 / 3e-5 / 5e-5): recall 6,8 / 9,8 / 10,9 at held-out KL 0.136-0.184, recall per
held-out KL 44-60. 12 items, 2 seeds: differences under about 2 items are noise.
- Hippocampal advantage: on or below the line for gradient_rank (adv1 11,10 at held-out 0.23/0.22, per-KL 45-48). It lifts
  the plain gradient arm onto the line (g_adv2 7,9 at 0.157/0.131 vs g_ref 3,6 at 0.12), not above it.
- Consolidation-gated cycles: on the line; steps_run 240 shows the night did not end early; cycle and released-episode counts are not recorded, so engagement of cyc4_stop is UNDEFINED (it differs from cyc4 in replay_end, 0.229/0.309 against 0.167/0.172).
- Day-residue dreams: dreamt once by the pretrained cortex (r5_dream0) gives 8,9 at held-out 0.122/0.125 (per-KL 65-72;
  g_adv2 s8 also gives 9 at 0.1305 = 68.95 per held-out KL, above the reference maximum 59.98; on per-generic-KL the
  references are 157-201 and cells above include g_adv2 s8 295.6, r5_adv2 s8 244.5, cyc4_stop s7 232.1, adv2_cyc4_stop s7
  239.5, with seed disagreements: adv2 s7 180 against s8 244.5, cyc4_stop s7 232 against s8 153) but generic KL rises to 0.053/0.064 (r5_ref 0.051/0.045). Re-dreaming (dream80) is worse
  on both. Read: the guard protects what it is applied to; moving guard mass to day-like texts trades conversational drift
  for generic drift. A reallocation, not more recall per total drift.
- Combinations: no gain (r5_all 4,8).
So none of the three moves the recall-per-drift line; the one shift (dreams) moves drift between kinds of text. Next
candidates must change what a fact costs (where it is written), not how the guard or the replay is scheduled.

## Result 2: where written (EXPLORE, 11-29 06:25 UTC, 32/32; `results/explore_where_written_01b/explore_table.md`)
- Engram allocation is worse: concentrating each episode into its k most excitable rank units raises drift and lowers
  recall (r5_k4 recall 5,3 at held-out KL 0.30/0.36; r5_k2 3,3 at 0.37/0.35; locks worse still; r10_k4 5,7 at 0.41/0.39)
  against the dense line (r5 10,9 at 0.18/0.17). Fewer units carry bigger per-unit changes.
- Scale 0.1B -> 0.4B: not shown to move the line (two seeds, 12 items; q_r15_ref s7 recalls 1 against 6 at 0.1B and q_r5_ref s8 is 68.9 per KL against 51.9): 0.4B gradient 5,6 at 0.106/0.109; gradient_rank 3e-5 4,7 at 0.14/0.13;
  5e-5 7,9 at 0.15/0.13 (0.1B: 3,6 at 0.12; 9,8 at 0.15/0.16; 10,9 at 0.18/0.17).
- Three studies, eleven levers: no tested lever clearly left the recall-per-drift line (recall out of 12, 2 seeds, +-2-3 item spread, so "on the line"
  cannot be told from "+20%"). Read: storing facts as weight changes in the shared cortex costs drift roughly in proportion
  for the levers tried; not shown for every method. Next: store in the cortex's own matrix memory (the recurrent state the question
  already reads; translation S1a's DELTA write gave +7 over OFF, exact p 0.118, a lead only, 1.5B, 67 item-lives, a different metric from recall of 12), measured on the same recall/drift axes.

## Result 3: standing state from superposed reinstatement (EXPLORE, 11-29, `results/explore_standing_state_01b/`)
- Recall 0 of 12 at every gain up to held-out KL 0.18 (where gradient_rank recalls 9-10); 1 of 12 at 0.53 and 1.09. Seeds 7 and 8 give identical numbers per variant (zero backward passes, the seed does not enter): n=1 per variant. Zero
  backward passes, as designed. (r15_ref s7 hit the 3 GB smoke-set memcap: rc 137, not retried; the other references
  reproduce the earlier line.)
- Why: the 12 reinstatement deltas share one component (common_share 0.88, mean pairwise cosine 0.75). A linear sum of
  deltas is n x their mean, so the standing state carries the shared part only; the fact-specific parts sum to zero, so
  "centring" cannot help a linear superposition. The +7 of translation S1a may have come from reinstating ONE right episode (an inference, not a measured field).
- Two findings point at the telling frame: the same frame dominates both the reinstatement deltas (88% shared) and, per
  the candidates note, much of the weight update ("Okay, I'll remember that."). Next lever (to design after the 12-01
  reset): encode at storage only what the telling added beyond the cortex's own prediction (surprise-gated hippocampal
  write), so episodes differ in what they write; test it in the state path (content-addressed keys) before weights.

## Next lever built: surprise-gated hippocampal write (`explore_surprise_gate_01b`, not yet run)
`Hippocampus.store(surprise_gate=...)` / `--ss-gate`: each token's matrix-memory write dS_t is weighted by the cortex's
own surprise at it (pow: s^p; top: the q most surprising tokens), rescaled to the plain norm. Local smoke (s7): the 12
deltas' common_share 0.88 -> 0.46 (top10) / 0.69 (pow1), pairwise cos 0.75 -> 0.14 / 0.43; the gate picks " Pixel",
" tea". Unit t10 g 0.25: 0/12 at heldout_kl_dev 0.006 (far less drift per norm), so the grid runs g 0.5-2.

## Result 4: surprise-gated encoding (EXPLORE, 11-29 22:59 UTC; `results/explore_surprise_gate_01b/explore_table.md`)
- The gate makes episodes differ (smoke: common_share 0.877 -> 0.460 at top 10%) and lifts per-KL standing-state recall (t10_m1 11.8 per held-out KL against ungated m05 1.89, 1 item either way; the gated best 2 against ungated best 1 is under the note's own 2-item noise floor), far below the weight line: t10 gain 1 recalls 1 at held-out KL 0.084 (11.8 per unit KL), t10 gain 2
  recalls 2 at 0.44, p2 gain 1 recalls 2 at 0.26; gradient_rank recalls 9-10 at 0.17-0.18 (about 52 per unit KL).
- On the weight path, surprise-weighted replay (r5_sur1) recalls 11 and 10 at held-out 0.256/0.246 (41-43 per unit KL):
  below the line, like the hippocampal-advantage weighting.
- Read: making the writes distinct is necessary but not enough; a single superposed recurrent state holds very few
  facts at 0.1B (cross-talk), about 5x less recall per unit drift than adapter weights. Weight storage stays the most
  efficient form found. Four studies and 15 levers now bound the problem; the next step is the rescope of the 12-12
  gate and of the sleep-consolidation design with all of this in hand (after the 12-01 usage reset).

Skeptic (12-01, sonnet): PARTLY-REFUTED (EXPLORE sections). Every cited number matches the explore tables. Corrected above: (1) "dream0 are the only cells above the line" was false (g_adv2 s8 68.95 per held-out KL; on per-generic-KL several cells above, with seed disagreements), both axes now reported; (2) the line "holds whatever the method" and the 4x scale claim overreached (2 seeds, 12 items, +-2-3 spread; q_r15_ref s7 1 vs 6 at 0.1B); (3) standing-state and surprise-gate s7 and s8 are one deterministic run, n=1 per variant; (4) "lifts recall from 0 to 1-2" is inconsistent (ungated already recalls 1; gated 2 vs 1 is one item), real effect is per-KL (11.8 vs 1.89); (5) cyc4 and cyc4_stop engagement is UNDEFINED (no cycle or released-episode count; "stop threshold never fired" rested only on steps_run 240); (6) the S1a "+7" is not significant (p 0.118), 1.5B and a different metric, and "ONE right episode" is an inference. None of the EXPLORE variants measures refusals or abstentions and all carry the K-P keep target, so no answer-rate claim is possible; add a refusal/abstention column before any is called a sleep recipe. where_ran reports unknown; recorded fields give node pool40/41/42 (CPU) in each `explore.json`, no model hash (A=0 objective 2.6089585 pool vs 2.6089589 local). r15_ref s7 was an OOM (rc 137).
