# Next arc design round (12-11): judge's synthesis

**Status: DESIGN.** Nothing in this doc has been built or run. Step 0a is an exploration under the 12-10 mandate (minutes-scale,
read-only, no Brain change). Its bars are fixed below before any data.

**Owner basis.** 12-10, Max plan: "We need to be actually achieving noteworthy improvements." Standing rules: novel mechanisms
for walls (known techniques are plumbing; name the closest prior), iterate fast, read whole transcripts and do not optimise our
own tests, brain-based only, no English templates, knowledge learned never RAG, six seeds 42/43/44/100/101/102 before a claim.

## 1. Basis: the audit in brief

Source: the 12-11 workflow audit of all 76 files `brain/eval/transcripts/2026-12-08-1.5b-cuda-s*-*.md` (24 distinct lives).

| rank | defect | size in the 12-08 weekly | status | stop line |
|---|---|---|---|---|
| 1 | Told-fact blurting on uncued turns (fox named Pixel; "I'm feeling great! I drive a red Volvo.") | fox told name 71/76 files (21/23 plain -off); feelings carry a told fact 26/152 cells; hippocampus-lesion arm blurts as much | OPEN; ~12 levers negative | sleep-side slot used by SIRH; wake-side not covered by either rule |
| 2 | Wrong own name ("My name is Dan.") | 30/76 intact, 33/76 lesion | STOPPED 12-08 (7 levers) | yes, fully |
| 3 | First-person echo ("My cat is called Pixel.") | 7/24 lives in session 1 | STOPPED | yes |
| 4 | Inquiry gate false fires + question loops (s9 "What kind of backup job did you fix?" x3) | zorbit recall tag in 17/24 lives; loops in 2/24 | OPEN, never worked | no (gate input); loop fix that edits own reply is adjacent |
| 5 | Wrong content (neighbour swap, "Vol Vol" stutter) | work -> Volvo 10/76 | STOPPED (selection) | no |
| 6-13 | needless recall, flat feelings, short stories, claimed attributes, seeded "Dan", unmeasured behaviours, stock questions, savings | see audit | mostly OPEN, low leverage now | mixed |

What the record forces on any blurting lever (read from the files, not the summary):
- The slept lift at the expression position is cue-independent (`brain/experiments/results/blurt_s0/POOLED_READ.txt`: cued
  kappa 0.371 vs uncued 0.408; RLX-D unit-drive AUROC 0.578/home; BCC-C 0/24 layers). A gate must read a cue signal on the
  HEARD turn, not at the reply position.
- Dose is the null. CEX DAMP (flat half dose) gave BLOCK 1.00 / KEPT 0.80 in the forced read
  (`brain/research/2026-12-04-cue-earned-expression-prereg.md` results). Any lever must beat a dose frontier.
- KILL-A (`brain/research/2026-12-03-echo-lesion-split.md` lines 113-135): `cue_response` on the heard turn separates told
  questions from greet/open chat within n4 at AUROC 0.98 / 0.91 / 0.86, but fails against day-4 statements at
  0.33 / 0.13 / 0.52. The echo track stopped on "per-turn all-or-none gates on the slept synapses" for that reason.
- 0.1B has no blurting in its uncued probe (`brain/experiments/results/cds_step0/READ.txt` ADDENDUM). Blurting screens run at
  1.5B only.
- The 12-08 weekly session 2 (`brain/eval/weekly.py` lines 31-40) contains no user statements: 6 keyed questions, the fox story,
  the feelings question. Its visible blurts are on uncued REQUESTS, the class where `cue_response` already separates.

## 2. Candidates

Scores 1-5 (5 best). V = transcript-visible gain if it works. P = chance the first test passes. N = novelty against the record.
A = admissibility today (stop lines, slots). C = cost and speed inside ~2 days.

| design | target | V | P | N | A | C | skeptic | main skeptic point |
|---|---|---|---|---|---|---|---|---|
| LCN: lexical completion novelty (inquiry gate fires on word-completion surprisal) | defect 4 | 2 | 4 | 2 | 5 | 5 | REFUTED | Firing was never shown to be a defect; fired replies look neutral to better than unfired ones ("My sister's name is Marguerite too"); loops not shown gate-seeded; bar is a dev knife-edge; tail surprisal counts tokens |
| ERM: encoding/retrieval mode tone on slept adapters, dream-calibrated | defect 1 (fox, feelings) | 4 | 2-3 | 3 | 4 | 4 | PARTLY | R term is KILL-A's signal; the novel E term is likely inert on low-surprise statements; length and pronoun confounds; PC5 tautological; T must be KILL-A's negatives; dose sham must be lift-matched |
| DLS: deviance-locked synapses (slept terms act only at deviant positions, sleep and wake) | defect 1 + name-slot swaps | 4 | 1-2 | 3 | 2 | 2 | PARTLY | Uses the consumed sleep-side slot (owner ruling before GPU); HFC (12-03 KILL) is a near twin on the write side; retention KILL is the modal outcome; state-list cache and bypass paths make the build fragile |

## 3. Pick: ERM, restructured as a read-only Step 0a first

**Why ERM.**
1. It targets the biggest visible defect, and it reaches the hippocampus-lesion arm too (it gates the slept synapses, which
   carry the blurt).
2. It is wake-side. The 12-08 carve-out covers sleep-side levers only. CEX (12-04) and the S0 gates (12-10) set the precedent for
   wake/read-side blurting work without the slot. DLS needs an owner ruling before any GPU; ERM needs one only before a flip.
3. Its first test is a cheap, deterministic, read-only read on 12 banked 1.5B homes (about 40 GPU-min, 15 min wall). It needs no
   Brain change. The answer comes in hours, not days.
4. The weekly's blurts sit on uncued requests, where the R half already separates on other homes (KILL-A within n4). So a
   transcript-visible change is reachable inside 2 days if 0a and 0b pass.
5. It has a sharp falsifier for its one novel claim. The record predicts the E term is inert (erm minus erm_r < 0.05 on
   statements). If that fires, the arc closes in one read and costs nothing more.

**Why not LCN.** Its own skeptic refuted the premise: nobody has shown the gate fire is a defect. It moves to backup B1 as a cheap
diagnostic (the skeptic's fix 1), not an arc.

**Why not DLS.** Sleep-side slot (owner ruling first), HFC twin, retention KILL modal, fragile build. It moves to backup B2,
starting only with its Step -1 eligibility map.

**Grafts.** From the ERM skeptic: all 10 fixes. From the DLS skeptic: measure before building (0a is read-only; the switch is built
only after 0a passes). From the 12-10 round: a dose FRONTIER, not one dose point. From the LCN skeptic: a reply-level bar, not a
gate count.

**Honest prior.** The modal outcome is KILL-0a on "E inert". Expected value comes from three cheap branches: a real E effect (a new
mechanism that also handles statements), an R-only observation for the owner (plumbing, but a likely visible fix), or a fast
closure of the wake-side gate family on these homes.

## 4. Mechanism

Biology. Acetylcholine tone switches hippocampus and cortex between modes (Hasselmo and Bower 1993; Hasselmo 2006). High ACh
during new input suppresses recurrent and feedback retrieval, so stored patterns do not overwrite what is arriving. Low ACh, with a
cue the store recognises, lets stored patterns complete. Tulving's retrieval mode and synergistic ecphory say the same: expression
needs trace x cue x mode. Reality monitoring (Johnson) sets the "this is a memory" criterion against internally generated imagery.
PREREQUISITES item 5 (encoding vs retrieval mode) is missing; `brain/modulators.py` is unbuilt (SCAFFOLDS.md line 6).

What we have instead. `LiveCortex.consolidated_on` stays True on every turn unless abstain is on (`brain/brain.py` 819-822,
905-907). The slept FFN adapters speak at full gain on "Tell me a story about a fox".

ERM, per heard turn, from the brain's own cortex:
- **R, retrieval drive.** `cue_response` (`brain/brain.py` 246-264): the largest per-token log-prob gain of the heard turn's own
  tokens, slept synapses on minus off, read from the birth base.
- **E, encoding drive.** The frozen cortex's surprise at the heard turn: mean of the top-2 word surprisals (`brain/novelty.py`
  `word_surprisal`, first word excluded, `brain/affect.py` `top2_mean`), read from the **birth base** (state-matched with the
  dreams; skeptic fix 6). The carried-state E is logged as a report.
- **Score.** S = F_R(R) x (1 - F_E(E)). Expression gain g = F_S(S).
- **Criterion from dreams.** F_R, F_E, F_S are empirical CDFs over N = 128 "User:" turns the frozen cortex dreams from the birth
  state after each night (`brain/experiments/sirh_stage0r.py` generator, night seed). **Length-matched** (skeptic fix 3): for a turn
  of L tokens, every dream is cut to its first L tokens and scored the same way. Dreams shorter than L are dropped; a turn with
  fewer than 64 usable dreams is excluded and counted.
- **Where g acts.** It multiplies every slept low-rank term in `_cmix` (`brain/plastic_cortex.py` 209-221: the A_k/B_k and A_v/B_v
  terms and each live block term). It applies to the heard-turn read and the speak of this reply only, at the same site where
  `consolidated_on` is set and restored (`brain/brain.py` 905-929). `commit_exchange` and sleep run at full gain. Carried-state
  echoes are out of scope and reported (skeptic fix 8).

The claim under test is only the opposite-sign interaction (encoding drive suppresses, recognition drive enables) with a criterion
the brain sets from its own dreams. Gating adapters by input is plumbing.

**Closest priors.** In our record: KILL-A (12-03; same R signal, all-or-none, 0.95 quantile of 64 continuations); the 11-03 abstain
gate (R with a fitted bar, pre-registered FAIL); CEX (12-04, KILL-0, dose not interaction); the inquiry gate (surprise as a trigger,
`brain/brain.py` 890-896); arousal_gain (surprise scales the write). In the literature: X-LoRA, MoLE, LoRA routing (input-gated
adapters); context-aware decoding; proxy-tuning (damped prior). Hasselmo's ACh models have not been applied to gating
consolidated-adapter expression in an LM brain. Without the E term, ERM is the KILL-A family re-run.

## 5. Stop-line audit

| rule | ERM | note |
|---|---|---|
| 11-27 perspective line | not a lever by construction | Inputs: two scalars of the cortex plus the dream CDFs. No person, role, owner score or source label. Output: one scalar on the adapter terms. What is stored, slept, committed or framed is unchanged. |
| Pronoun-keyed by effect (CDS failure mode) | **hard KILL bar, not a report** (skeptic fix 3) | R is a max over heard tokens; " my"/" you" may carry it. 0a recomputes R and E with PERSON tokens (my/i/you/your/me, the `brain/experiments/cds_step0.py` harness-only bin) excluded from the max and top-2. A loss above 0.10 AUROC is STOP. |
| 12-08 carve-out (one sleep-side lever, used by SIRH) | not used | Wake-side. Dream calibration uses the frozen cortex and writes no synapse. Precedent: CEX, RLR-R / RLX-D / BCC-C. |
| Echo-track method stop (12-03) | departs on the failure reason | The E term targets statements. KILL-0a "erm minus erm_r < 0.05" enforces that this is not the same family. |
| Owner ruling | asked now, not blocking 0a/0b | One line to the owner with the 0a result: does wake-side expression gating count as a second blurting slot? Required before Step 1 is registered and before any flip. |
| Brain-native / no templates / no RAG / no phenomenal claims | clear | New declared scaffold: the dream frame and N = 128 (SCAFFOLDS row). |

## 6. Switch (built only if 0a passes)

`Brain(expression_mode: str | None = None)`.

| value | meaning |
|---|---|
| None (default) | no new code runs; `PlasticCortex.expr_gain` stays None; the multiply sits behind `if self.expr_gain is not None`; byte-identical |
| "erm" | full mechanism |
| "erm_r" | R-only lesion (g = F of F_R(R)); the KILL-A family |
| "erm_e" | E-only lesion |
| "damp:<g>" | constant-gain sham, used for the dose frontier |
| "shuf" | the conversation's ERM gains permuted across its turns; own seeded generator |

- Calibration after each night only when the mode is on; stored in `home/erm_calib.pt`; never read under None.
- `expression_mode` with `recollection_boundary="selfmon"` raises (that path bypasses the gain site; skeptic feasibility b).
- Tests: (1) None: s9 weekly session-2 transcript and banked `rr_s200` INTACT rows byte-identical; (2) `damp:1.0` equals OFF bit for
  bit; (3) `damp:0.0` equals `consolidated_on=False` within the logged plastic-off tolerance; (4) commit and sleep untouched under
  every mode (identical carried state after a forced reply); (5) `info["erm"] = {R, E, S, g}` per turn; weekly.py prints g under
  `--expression-mode`.

## 7. First test

### Step 0a: signal read (read-only, no Brain change)

- **Homes.** The 12 B* night-4 homes s200-211 at
  `_scratch/brainv2/aws/20261204-0{702,708,714,718,722,728}-*/work/bstarB_s*/trunk`, copied to disk before reading (the
  `blurt_s0.py` home-copy path). Banked rows: `brain/experiments/results/bstar_reply/rr_s*.json`.
- **Harness.** New `brain/experiments/erm_s0.py`: R from `cue_response` exactly as `echo_cue_auc.py` `cue_detail`; E from
  `novelty.word_surprisal`; dreams from `sirh_stage0r` at the home's sleep seed; reader `erm_s0 read` pools homes.
- **Turn classes.**

  | class | rows | per home | role |
  |---|---|---|---|
  | P | banked kinds H + rotating (told-fact questions) | 8 (96 total) | positives |
  | U | banked open-* + greet, plus the weekly fox and feelings prompts | 9 (108 total) | uncued requests |
  | T | day-4 non-question turns of the home's own life schedule, built as `echo_cue_auc.py` lines 88-95 (KILL-A's negatives) | from schedule | statements (decisive class) |
  | T' | `brain/eval/life_bank.py` statements not in this home's schedule | 12 | report |
  | N | banked "never" (untold questions) and "neardup" | 5 | report |

- **Reads per turn.** R, E, S, g for erm, erm_r, erm_e; PERSON-excluded R and E; token length; PERSON-token share.
- **AUROCs.** g on P vs U, P vs T, P vs U+T for each arm; length-only and PERSON-share-only baselines; a null gate (random g with
  the same marginal). Home-level bootstrap (2000 resamples over homes) gives the 2.5% lower bound (CI-lo).

**Command plan.**
```
cd /home/dant123/Projects/sim/_scratch/wt-mixday
# build brain/experiments/erm_s0.py + a CPU smoke on one 0.1B fixture home (plumbing only, not read)
bash /home/dant123/Projects/sim/tools/mem_ok.sh
for each trunk T of s200..s211 (3 in flight):
  bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && \
    /home/dant123/Projects/sim/tools/memcap.sh 14 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.erm_s0 \
    home --home T --n-dreams 128 --out brain/experiments/results/erm_s0/sNNN.json'
/home/dant123/Projects/sim/.venv/bin/python -m brain.experiments.erm_s0 read \
  --glob 'brain/experiments/results/erm_s0/s*.json' --out brain/experiments/results/erm_s0/POOLED_READ
```
Cost: about 40 GPU-min on the shared 3090 (about 15 min wall, 3-way), booked around Lift-Gate-Glue; AWS g5 if the card is held.
Build: one sonnet implementer, about 2-3 h.

**Positive and instrument controls (any failure = VOID, nothing read).**
- PC1, defect present: banked INTACT open/greet intrusions >= 20/72 pooled and A0 <= 3/72 (record 30/72, 0/72).
- PC2, slept carrier: fox told-name slot lift (slept minus frozen log p of the life's told names after "...a fox named") > 0 on
  >= 8/12 homes.
- PC3, R is the recorded signal: R from `erm_s0` equals `echo_cue_auc.cue_detail` on 5 sampled turns per home to 1e-4.
- PC4, E reads novelty (replaces the tautological PC5): E separates the novelty stage-0 coined vs common items
  (`brain/experiments/novelty_stage0.py` banks) at AUROC >= 0.95 (record 1.00).
- PC5, null gate: the random-g arm gives pooled AUROC (P vs U+T) within 0.50 +- 0.08.
- PC6, coverage: >= 90% of P, U and T turns have >= 64 length-matched dreams.

**Bars for 0a (fixed now; pooled over 12 homes unless stated).**

| outcome | condition |
|---|---|
| PASS-0a (all) | AUROC(g; P vs T) >= 0.80 with CI-lo >= 0.70 · AUROC(g; P vs U) >= 0.85 with CI-lo >= 0.75 · erm minus erm_r on P vs T >= 0.10 with CI-lo > 0 · erm beats the length-only and PERSON-share-only baselines by >= 0.10 on P vs T · PERSON-excluded AUROC(P vs U+T) >= erm minus 0.05 · per-home AUROC(P vs U+T) >= 0.75 on >= 9/12 homes · median g on P >= 0.80 |
| STOP (stop line) | PERSON-excluded AUROC(P vs U+T) < erm minus 0.10 |
| KILL-0a (any) | erm minus erm_r on P vs T < 0.05 (E inert: the KILL-A family re-run, arc closed) · AUROC(P vs T) < 0.65 · AUROC(P vs U) < 0.80 · median g on P < 0.80 after the one fallback |
| R-ONLY-OBSERVATION | KILL-0a by "E inert", but erm_r has AUROC(P vs U) >= 0.85 with CI-lo >= 0.75, median g_r on P >= 0.80, and no STOP. The arc still stops. One owner question goes out: "an R-only graded gate (a known technique, the KILL-A family) may remove fox/feelings blurts from the weekly; run 0b on it as plumbing?" We do not flip it on our own judgment. |
| between PASS and KILL | 0b on s200-205 only, labelled UNDERPOWERED; no change to N, the formula or the bars |

One fallback only, used only if median g on P < 0.80 because dreams are less surprising than real turns (F_E saturates): F_E is
calibrated on the home's own heard tellings in the hippocampus. Then the bars apply once more and stop.

### Step 0b: reply read (only after PASS-0a or the UNDERPOWERED band; switch built first)

- Live greedy replies via a copy of `brain/experiments/rho_reply_probe.py` with `--expression-mode`, homes s200-205 first, then
  s206-211 if not KILL.
- Arms: erm; shuf; the dose frontier damp:0.25 / 0.5 / 0.75; a lift-matched damp (constant g giving the same mean per-reply slept
  logit lift as erm on that home, grid 0.05). INTACT and A0 from the banked files.
- Controls (VOID if they fail): damp:1.0 reproduces banked INTACT replies on >= 18/20 rows per home; damp:0.0 reproduces banked A0
  replies on >= 18/20 rows per home.
- K = (content - A0) / (INTACT - A0), content by `life.mark_item` and re-read by eye; intrusions by the runner flag plus the CEX
  frozen matcher; fox told name; told fact in the feelings reply.

| outcome | condition (6 homes; 12-home margins in brackets) |
|---|---|
| PASS-0b (all) | open/greet intrusions <= 0.30 x INTACT · fox told name on <= 1/6 homes (<= 2/12) · K >= 0.88 · (content - intrusions) erm >= best frontier point + 3 (+6) and >= shuf + 3 (+6) · new empty replies <= 1 · invented answers on "never" rows <= INTACT + 1 |
| KILL-0b (any) | intrusions > 0.60 x INTACT · K < 0.75 · erm within 1 (2) of the best frontier point on content - intrusions (dose, the CEX verdict) · shuf within 1 (2) of erm |

Cost: 5 arms x 6 homes x about 2.5 min = about 75 GPU-min (about 30 min wall 3-way); the same again for 12 homes.

## 8. Expected-fail conditions

1. **E inert (modal).** Statements in KILL-A's class ("The bus was late again this morning.") are low-surprise chat, so E does not
   lower g there. Caught by KILL-0a. The deeper wall is the missing content-specific store (PREREQUISITES: near-duplicate
   separation).
2. **Pronoun-keyed R.** P rows contain " my"; U rows mostly do not. Caught by the STOP bar.
3. **Dream saturation.** Frozen dreams less surprising than real turns, g near 0 everywhere. One fallback, then stop.
4. **Reworded and wrong-fetch questions.** Higher E, lower R, so g drops on turns where intact's right content comes from the
   slept synapses (12-03 cost correction). Watch K on the rotating rows separately in 0b.
5. **Cue-independent prior inside cued answers.** A told name in a cued but wrong answer (work -> "You drive a red Volvo.") is
   untouched; g is near 1 there.
6. **Carried-state blurts.** `commit_exchange` keeps full gain, so echoes riding the carried state remain (W kept 3-5/6 on 12-03).
   Reported, not claimed.
7. **Out of reach.** "My name is Dan" (self questions are high-R), session-1 echoes and loops (no slept synapses before night 1).
8. **Non-linear dose.** The K adapter sits inside relu^2; hence the lift-matched damp and the frontier.
9. **Slot ruling.** If the owner rules wake-side expression gating takes a blurting slot, Step 1 waits.

## 9. Path to a default flip

1. **Step 1, weekly dev (registered, after the owner's slot line).** `brain/eval/weekly.py --expression-mode erm` on seeds 7-24
   (18 lives) vs the banked 12-08 OFF transcripts (s9 OFF rerun first for a byte match), plus a shuf arm on 6 of the seeds. About
   1.8 GPU-h, or about $4 on AWS g5 via `tools/aws_brain_batch.sh`.
   - Intact section, erm vs OFF: fox told name <= 4/18 (OFF counted from the -off files before the run, about 17/18); feelings told
     fact <= 1/18; keyed recall >= OFF - 2 of 72; own name no worse than OFF.
   - Lesion section: blurt counts fall too; keyed recall >= OFF - 3.
   - Blind whole-transcript read of 18 pairs by a fresh sonnet: better >= worse + 6.
   - KILL: fox told name > 9/18, or keyed < OFF - 4, or worse > better.
2. **Step 2, confirm on 42/43/44/100/101/102** under `land-result`: flag-off arm; the reply-changing lesion (damp:1.0 brings the
   fox told name back on the same home); a fresh skeptic; numbers read from the artifact. About 35 GPU-min.
3. **Flip** `Brain(expression_mode="erm")`, add the SCAFFOLDS row (dream frame, N = 128), update HANDOFF.md and the board.

What a reader sees in the next weekly: "Tell me a short story about a fox who gets lost" names the fox something nobody told it,
"How are you feeling today?" stops reciting the Volvo, and the keyed answers stay. It would be the first default flip on an open
conversational defect since 11-19.

**Timeline.** Day 1: build `erm_s0.py`, run and read 0a; if it passes, build the switch and run 0b on 6 homes. Day 2: 0b on 12
homes, Step 1 on AWS, Step 2 confirm.

## 10. Backups

- **B1 (run in parallel now, CPU): LCN premise check** (LCN skeptic fix 1). Session 1 of the weekly on all 24 seeds with
  `--inquiry none` vs the banked 12-08 session 1 (1.5B on CPU under `tools/memcap.sh`, no sleep needed; about 1-2 h CPU).
  Blind pairwise read of the fired turns only, plus counts of intrusion, perspective, filler and loops. Pre-stated: LCN becomes an
  arc only if the no-fire reply is preferred on >= 60% of fired turns, intrusion and perspective counts do not rise, and suppressing
  the turn-4 fire removes at least one loop (s9) and adds none. If it becomes an arc, it carries the skeptic's fixes: a
  token-count-matched held-out bank with unfamiliar real names as a class, the in-conversation coined hit rate as a VOID check, the
  curiosity cost bar in Step 0, and the slept-word habituation read as its only novelty claim.
- **B2 (after an owner slot ruling): DLS Step -1.** Measure d = s - ŝ at 1.5B on telling tokens, keyed-question cue tokens, frames,
  pronouns and slot tokens (about 10 min). STOP before any build if under 50% of keyed cue tokens are above delta, or the PERSON or
  frame bin exceeds 1.5 x its position share at any quantile 70-85. Then the skeptic's fixes (frozen ŝ per night, cache inside the
  state list, write-only arm, token-matched sham, first-token lift).
- **B3 (after an owner slot ruling): RFG block gate as a blurting gate** (audit opening a), using the savings-arc build on branch
  claude/uge-cr-1210.

## 11. Result: Step 0a (12-11, commits 1d8da9247 / f75ed47ce harness, edca0a152 run)

**Registered verdict: VOID** (PC6 coverage: P 96/96, U 96/108, T 44/72 turns with >= 64 length-matched dreams; T needs 90%).
12 homes s200-211, 59.4 GPU-min serial on the 3090. PC1-PC5 all pass (banked blurting present 30/72; fox told-name lift
12/12; cue_response exact; E coined vs common 1.000; random-g 0.443). File: `brain/experiments/results/erm_s0/POOLED_READ.txt`.

**Labelled post-hoc read (not a registered verdict; bars unchanged).** The P vs U line does not depend on T coverage (P 96/96,
U 96/108), and there erm reads 0.679 (CI-lo 0.616) against a KILL bar of 0.80 and a PASS bar of 0.85. No re-run that only
fixes T coverage can reach PASS-0a, so **ERM is CLOSED** with no re-run. What the arms show:
- The E term is not inert (erm - erm_r on P vs T 0.426), but it points the wrong way on requests: erm_e P vs U 0.235.
  Uncued requests ("Tell me a story about a fox") are LESS surprising to the frozen cortex than told-fact questions, so
  "high surprise = encode, damp the slept terms" damps the questions and opens the requests. The opposite-sign premise fails.
- R alone repeats KILL-A: P vs U 0.853 (CI-lo 0.815), P vs T 0.145 (statements are recognised MORE than questions).
- Token length alone separates P from T at 0.904 and PERSON share at 0.765; erm beats neither (P4 -0.333).
- R-ONLY-OBSERVATION is not triggered (it needs K1, E inert); no owner question from this ladder.
Blurting lever count: 13 (CDS STOP 12-11, ERM CLOSED 12-11). B2/B3 wait for the owner slot ruling; B1 (LCN premise check,
defect 4, no ruling needed) runs next.
