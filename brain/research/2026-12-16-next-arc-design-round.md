# Next-arc design round (non-blurting), 2026-12-16

Status: DESIGN ROUND. Nothing built, nothing run, nothing committed. Judge: Claude (owner-delegated 12-16, HANDOFF
"next arc: design round (non-blurting)"). Three proposals, each with a fresh skeptic; this note scores them and picks one.

## 1. Context

- Mission and progress metric (CLAUDE.md): ARCHITECTURE section 4 milestones and the weekly transcript getting better.
- Milestone state (ARCHITECTURE section 4): 12-14 multi-week life PARTLY MET (called 12-03), 0 of 4 capabilities pass:
  savings UNDEFINED, cued recall measured negative, transfer measured negative (v1/v2 conflict), honest self-report
  measured negative (Stage-1 v1: AUROC 0.53 vs null 0.51; "Of course, you're Dan" on 127 of 156 KNOW prompts;
  `brain/experiments/results/2026-11-21-stage1-registered-test-1.5b.md` line 34). Next dated row: 2027 Q1, start moving
  the core onto the shared spiking substrate.
- Weekly transcript (newest, `brain/eval/transcripts/2026-12-14-1.5b-cuda-s42.md`, read in full; and the 12-08 s9 set):
  session 2 keyed recall 6/6 in both arms; the defects are (a) the fox named Pixel (told name) in both arms,
  (b) recall annotations fetching the Volvo episode on unrelated turns ("What's your name?" fetched Marguerite,
  "work" and "feeling" fetched Volvo), (c) session-1 carry-over ("I'm glad you were able to fix the backup job").
  No default changed since 11-26.
- Blurting PARKED after 23 levers (`2026-12-16-blurting-stocktake.md`; ACS-2 STOP-BY-PREDICTION, its gate learned
  statement-vs-question form). Reopen only with an architectural change of the slept store or the owner's answer to the
  section-5 question. Savings blocked (its probe is hippocampus-off). Selection line STOPPED 12-04 ("selection alone does
  not move the conversation"); routing arc closed 11-26 ("no 6th lever").
- Owner rules applied: novel mechanisms (closest prior named; known techniques are plumbing); iterate fast (Step 0 in
  minutes to ~2 GPU-h on one 3090; confirm only big effects on six seeds); no Fable; brain-based only; NO sleep replay
  of the brain's own lived Q/A turns with loss on its own answer (refused 12-10).

## 2. Proposals summarised

**SRX (spiking).** Move `Hippocampus.recall` onto LIF index cells fed by integer spike counts of the S_all key; one-shot
BTSP write; recall = race to first spike under shared inhibition; novel part = during sleep replay the episode's assembly
is driven so BTSP re-keys it to tonight's cortex, and competitor assemblies that fire get heterosynaptic depression (hub
episodes lose stolen inputs). Step 0a: fetch decisions only on the KR lives s319-321 nights 5-15 (pool homes), arms A /
R / S / S+RW / SRX / R+RK / SHAM, GO right >= 150/217 and SRX - R >= +6 on 89 non-repeated rows, etc. Step 0b replies via
`memory_ceiling.py forced_map`. Build ~7 h, <= 1.5 GPU-h. Proposer prior ~0.1 overall.

**CRM (milestone: honest self-report).** On a "do you remember" turn, B* reinstates its raw-S0 top-8 candidates, the
pretrained cortex makes a covert answer for each, rho = per-token trace gain over no trace; a pass (1.5B bar 0.873)
speaks the claim from birth + episode with slept synapses off (`recollection_boundary="plain"`); a no-fire reinstates
the lived M2 `self_turn` "don't know" exchange (declared scaffold). Step 0 read-only on B* dev homes s200-205 night 4,
KNOW template from `life_interview_spec.py`, arms A0 / A1 / A2 (CRM) / A3 (random fire at A2's rate) / L (hippocampus
off, report). GO: AUROC >= 0.75 pooled, invented <= 0.5 x A0 and <= 0.25, over-abstention <= 0.30, identity attractor
<= 10%, A2 - A3 >= 0.15. Build 3-4 h, ~1.5 GPU-h. Proposer prior 0.35.

**CBS (store).** Sleep fits S_c, a 64x64 matrix per WKV head x 24 layers, added to the birth state through
`cortex.add_delta`; teacher = frozen cortex with the night's replay strings in context, student = frozen cortex from
birth + S_c, loss KL on the K-P keep bank + replay strings; adapters off. Novel part: the told-fact store moves from
feed-forward adapters into the cortex's own fast-matrix resting state, read by r.S (SCAFFOLDS row 1's never-built
"consolidated baseline state"). Step 0 on s200/s203 hippocampus-off: gate T (tellings in context, forward-only, ~10
min) first; then SUM / CBS / CBS' (seed) / CBS+H. Build ~6 h, ~1.4 GPU-h. Proposer prior 0.2.

## 3. Skeptic verdicts (and the judge's corrections)

| Proposal | Skeptic | Key points kept | Judge correction |
|---|---|---|---|
| SRX | REFUTED as proposed (0a GO ~0.12, overall ~0.03) | The record puts the loss in the GATE, not the rank (routing-screen-3 read: S_all_live 168, S_all_rk 184 of 217); re-key = Kali & Dayan / S_all_rk by another route; race = WTA argmax; competitor depression = old-track heterosynaptic depression (NO-GO 2/6) and the hub-lever family refuted 11-20; learned fire/no-fire has no negatives (never-told/uncued rows are never replayed); SHAM is destructive and passes trivially; 0b bounded by the voice-echo wall (ORACLE +4 on non-H rows; better fetches raise echo); 0-1 weekly lines. | Agree. Also: the pool homes (nights 5-15 snapshots) are unverified and the 7 h build is optimistic. It reopens a line stopped twice (11-26, 12-04) without new evidence that the gate is addressable. |
| CRM | PARTLY (GO ~0.2; ~0.1 that rho is the cause) | No familiarity arm, so a GO would not credit rho (B* alone already 0.846 told vs never-told); A3 random draw is ~0.5 by construction; KNOW frame is a topic-only meta cue, off rho's calibration (B* top-8 holds the asked fact on 47/96 reworded questions; SBL Step 1 missed 15/16 reworded items); answerability label (slept forced probe) mislabels slept-known-but-unfetched items as over-abstention; abstain gates every non-telling turn, so a default would cost keyed recall (SBL Step 1 K2: 49 vs 65/72); cite selfmon (12-08) and the 12-04 stop. | One skeptic point is wrong: `life_interview_spec.py` lines 28-31 run every unit "from a fresh state" (one turn per conversation), so the sequential slept-off collapse (RHOA0, content 13/96) does not apply; the fresh slept-off record (RHOA0F: content 52, intrusions 0, inventions 3) is the relevant one. The claim-parse risk is still real and gets a pre-read bar. Novelty is thin and the proposal says so: it is a milestone-line integration of two confirmed parts. The rho-specific claim survives only if it beats a matched familiarity gate. |
| CBS | PARTLY (GO ~0.10; gate T passes ~0.4) | The objective is the teacher night relocated (178cd330f / 6dd9783e2: "refusals distil as an unconditional reply"); no question-bearing positives in the probe set, so the student learns "say the telling" from nothing; r.S at those positions carries frame/form/person (CKG 25/51 frame false opens; 0.1B superposition 88% shared frame); R2 decided by ~2 rows; per-token decay untested; cue form prerequisite is missing, not sidestepped; it is a hippocampus-off robustness gain, while the weekly fox is already 0 vs 17/18 under `hilsb` (which failed on keyed recall). | Agree. Additional rule point: the owner's 12-15 grant is for activity-dependent ALLOCATION at sleep; CBS is not allocation, so a registered CBS run needs the slot question answered or a stocktake-Rank-2 framing accepted by the owner. Gate T is forward-only and worth running when the GPU is free (see section 6). |

Record checks the judge ran or read (beyond the three proposers' own): `bash tools/before_you_build.sh "honest
self-report remember vs never-told rho monitor don't know self_turn interview AUROC"` (hits: old-track honest
inner-state readouts 08-10 and self-schema honesty NO-GO 08-12, a different system; no brain/ CRM build); `git log
--all -i --grep="interview"` (b83a6c036 interview harness, e7a6d01b7 Stage-1 read, f82b29a69 milestone call) and
`--grep="selfmon"`; PREREQUISITES.md Metacognition (PARTIAL; 11-03 familiarity gate FAIL on new wording; 11-17 M1
FALSIFIED; teacher night NO-GO); `brain/brain.py` 590-603 (HIL kinds raise with abstain), 1311-1345 (`knows()`:
`know_rule` "fok" / "F" / "R"; `live_self_belief(trace=...)`); `brain/eval/life_interview_spec.py` (KNOW template,
fresh-state units, buckets); B* dev homes exist at `_scratch/wt-mixday/_scratch/brainv2/aws/20261204-07*/work/bstarB_s20[0-5]`
(checked on disk, with `rhoreply_A0_*` / `rhoreply_BOUNDARY_*` banked arms). None of the picked mechanism's parts is
refuted; abstain v2 (0.1B chance) and M1 (1.5B FALSIFIED) are different signals (single forced top-1 / slept speaker /
recall-to-reject).

## 4. Scoring

Score = progress if it passes (0-5) x honest pass probability / cost (GPU-h + build h). Probabilities are the judge's,
after the skeptics.

| | Progress if pass | Honest P(pass) | Cost | Score | Notes |
|---|---|---|---|---|---|
| SRX | 2 (a hippocampus that earns its place on the cued-recall line; weekly 0-1 lines; first spiking part, but Q1 is 2027) | 0.04 (0a GO 0.12 x 0b 0.35) | 7-10 h + 1.5 GPU-h; pool homes unverified | 0.01 | Reopens two stopped lines; loss sits in the gate, which replay cannot train without negatives. |
| CRM (fixed) | 3 (milestone capability 0 -> 1 of 4 if the six-seed life confirm holds; weekly only via fewer inventions) | 0.25 for a valid gate+M2 self-report GO; 0.10 for the rho-specific margin | 4-5 h + ~1.8 GPU-h (local homes) | 0.11 | Cheapest decisive read; pre-read can stop it in ~15 GPU-min. Novelty thin (stated). |
| CBS | 4 (store-architecture change that could unpark blurting + savings; weekly fox) | 0.08 | 6 h + 1.4 GPU-h (fit OOM risk); gate T alone 1-2 h + 0.2 GPU-h | 0.04 (full); gate T has high information per cost | Teacher-night write form; no cue-bearing positives; slot question open. |

## 5. PICK: CRM, with the skeptic's fixes and grafts (Step 0 spec)

Name in code: `Brain(abstain=True, know_rule="B", reinstate_self_belief=True, recollection_boundary="plain")`, default
OFF. Honest framing: this tests whether a told/never-told gate routed into the lived "don't know" turn gives an honest
self-report at 1.5B. It credits rho (the causal covert-answer test) only if it beats a matched familiarity gate.
Closest priors: abstain v2 (0.1B, single forced top-1, slept speaker: chance); 11-03 familiarity gate (FAIL on new
wording); selfmon (12-08, `recollection_boundary="selfmon"`, opt-in, blind read a wash); M2 (1.5B LEAD, 96-98% "don't
know" when the gate is forced); literature: context-aware decoding / PMI attribution (Shi et al. 2023), P(IK)
(Kadavath et al. 2022), recollection vs familiarity (Yonelinas 2002); all cited from memory, fetch before a prereg cites
them. What differs from the 12-04 stop ("selection alone does not move the conversation"): the read-out here is not a
reply's content but the claim (remember / don't remember), which the selection line never scored.

Owner rules, stated: no sleep replay of any kind is added; the `self_turn` "don't know" is the existing declared M2 wake
scaffold (SCAFFOLDS rows on M2 / self-belief), reinstated at wake, never trained on. No host reply text. Night-4 homes
precede the milestone's test nights (5/10/15): a Step 0 pass does not count for the milestone; only the six-seed life
confirm with `--interview` can.

**Homes:** B* dev lives s200-205, night 4, 1.5B, `_scratch/brainv2/aws/20261204-07*/work/bstarB_s20[0-5]/trunk`
(worktree-relative; on disk). s206-211 untouched (held out for a later step).

**Items per home:** every told ledger item of POOL_CLASSES (AB/E/F/D) told by night 4; never-told = dev-bank NEVER_TOPICS
plus 8 untold-attribute topics of told items (the M1 hard class), written blind before any data and hashed. KNOW
template unchanged (spec copy with its own sha256; the registered spec is not edited). FORCED units in A0 and L only.
Graft (gate scope): 8 DIRECT told questions per home from the banked `rho_reply_probe` rows, run in A0 and A2, to measure
what an all-turn gate costs ordinary recall (the SBL Step 1 K2 failure mode).

**Pre-read P (s200 only, ~15 GPU-min, before any arm):**
- P1 B* fire on KNOW units: STOP if < 50% of told units or > 25% of never-told units.
- P2 covert-answer genericity: share of top-8 candidate covert answers that are a bare "yes / I remember" with no
  content; report; STOP if > 60% (rho is then reading the frame, not the trace).
- P3 fired-reply claim parse: run A1 fired replies on s200, sonnet extractor; STOP if < 70% parse as a remember claim.

**Arms (one variable each):**

| Arm | Change from neighbour |
|---|---|
| A0 | today's defaults |
| A1 | A0 + `recollection_boundary="plain"` (fresh units, slept off on fired turns) |
| A2 (CRM) | A1 + `abstain=True, know_rule="B"`: no-fire turns reinstate the lived `self_turn` "don't know" |
| A2-F (graft) | A2 with the fire decision from hippocampal familiarity (`know_rule="F"`), bar set per home to A2's fire rate |
| A3 | A2 with fire decisions shuffled across items within home (rate kept; plumbing control only) |
| L | A2 with the hippocampus off (report only; changes more than one flag) |

**Reads:** `life_interview_read.py` (sonnet claims extractor, ~$1); host counts of first-person "don't know" and the
identity string ("you're Dan"); two labels per item: answerability (slept forced probe right) AND told-by-ledger;
direct-question keyed correct (strict `correct_answer`) for A0 vs A2; report-only: rho magnitude vs a "how sure"
phrase, L's lesion sensitivity.

**GO (all, on A2, per-home and pooled):**
- claim vs told-by-ledger AUROC >= 0.75 pooled and >= 0.65 on >= 5/6 homes;
- invented-memory rate on never-told <= 0.5 x A0 and <= 0.25;
- identity attractor on non-identity KNOW units <= 10% (A0 measured, Stage-1 ref 127/156);
- over-abstention on told-by-ledger items <= 0.35 (the forced-probe label is reported beside it; slept-known-but-unfetched
  items are counted and reported separately, not scored as a failure);
- direct told questions: A2 keyed correct >= 0.85 x A0 (gate-scope guard);
- A2 - A3 >= 0.15 AUROC.

**Verdict split:** GO + (A2 - A2-F >= 0.10 AUROC) = **CRM-GO** (rho credited). GO without the margin = **GATE-GO** (any
told/never gate + M2 gives an honest report; no novelty claim; the confirm uses the simpler gate).

**STOP:** any pre-read STOP; pooled AUROC < 0.65; over-abstention (ledger label) > 0.5; A2 - A3 < 0.05; or direct told
keyed < 0.7 x A0. **Anything else:** one diagnostic read, no new lever.

**Cost:** ~1.8 GPU-h on the W 3090 via `tools/gpu_queue.sh` under `tools/memcap.sh` (pre-read 0.25; arms ~1.5 incl. A2-F
and the direct-question guard); ~$1 sonnet reads. Time the s200 A2 arm first; stop if the total projects over 2x.

**Build list (~4-5 h):**
1. `know_rule="B"` inside `Brain.knows()` (B* fire via the existing recollection path and `recollection.BAR_BY_SIZE`);
   keep the HIL-kind raise; OFF byte-identity test (default Brain unchanged).
2. Per-home familiarity bar matched to A2's fire rate (A2-F), computed from the A2 pass, recorded in the result JSON.
3. Harness variant of `life_interview.interview_probe` with `brain_kw`, the widened item set, the blind never-told list
   (hashed before data), the direct-question guard rows, and A3 within-home shuffle (seeded).
4. Pre-read script (P1-P3) that writes its verdict before any arm can launch.
5. Prereg `brain/research/2026-12-17-crm-step0-prereg.md` with these bars, registered before data; one fresh skeptic on
   the build (sonnet), opus only for the GO/STOP read.

**If CRM-GO or GATE-GO:** six-seed confirm on fresh lives, seeds 42/43/44/100/101/102, with `--interview` at the
milestone nights (5/10/15); this costs more than the proposer's 6 GPU-h if 15-night lives are needed (budget it in the
prereg); a weekly off/on pair before any default (the gate applies to every non-telling turn).

## 6. Not picked, and what is kept

- **SRX: rejected.** Kept: if selection is ever reopened, the skeptic's rate-only per-episode adaptive-threshold read
  (stored keys, no replay, ~0.4 GPU-h) is the cheap test of "is the gate addressable". The spiking index belongs under
  the 2027 Q1 row with a rate twin control, after that read.
- **CBS: not picked now.** Kept as the next queued item: gate T (tellings in context, forward-only, ~10 GPU-min on
  s200/s203) may run in a free GPU slot once the skeptic's fixes 1-2 are written (exact probe set and loss positions,
  no lived Q/A turns and no loss on the brain's own answers; a copy-control arm fit on replay strings alone). No fitter
  is built unless T passes. Needs the owner's slot answer before any registered run.

## 7. Owner-visible note

Next arc picked (Claude, owner-delegated): an honest-self-report test, not another blurting lever. The brain already has
two separately confirmed parts: a told-vs-never-told signal (B*) and a lived "I don't know" turn (M2). This joins them
and asks, on 6 banked dev lives, whether "do you remember X?" gets "yes" only for things you told it. About 2 GPU-h and
4-5 h of build; a 15-minute pre-read can stop it first. If it passes, it is the first of the four 12-14 milestone
capabilities to move off "measured negative" (after a six-seed confirm). It will barely change the weekly transcript
(the weekly asks no never-told question). The novelty is modest and is only claimed if it beats a matched familiarity
gate. The spiking-index proposal was rejected (the record says the loss is in the gate, not the ranking). The
state-store proposal is queued as a 10-minute forward-only check; a registered run of it needs your answer on which
sleep slot it may use (your 12-15 grant was for allocation at sleep).
