# Decision brief: go back to a faithful brain sim that learns language from experience? (2026-12-22)

For the owner. Plain language, short. Not committed. Nothing was run; no GPU was used (CPU reads only).
Sources: `2026-12-22-biology-track-functional-audit.md`, `2026-12-22-blocker-record-audit.md`,
`2026-12-22-faithful-language-sameday-experiment.md` (the design), and its independent CHECK. Claims cite a path, a
commit or a paper. UNKNOWN means unsettled. Citations marked (unverified) were not checked against the source.

## 1. The question

Your words today: if nobody has solved letting a language model keep learning from experience, maybe a language model
is not the answer, and we need a faithful brain sim with an architecture close enough to a real brain that language
can develop from experience.

So the question has two parts:
1. Can a brain-like learner (local learning rules, no backprop) learn language from experience at all?
2. If so, can it be done on one RTX 3090 (24 GB), on a timeline that matters?

## 2. What our own record says

- **No brain-like learner in the record has ever beaten a fair trigram on real text.** Every model that crossed the
  trigram was trained by backprop through time (BPTT).
  - Local e-prop on WikiText-2: 3.180 nats vs trigram 2.804, a loss of 0.376
    (`research/findings/2026-07-14-eprop-recurrent-synthesis-CONTROLS-REFUTED.md`). Six seeds later: refuted
    (`2026-08-17-wave1-emerge-stream-eprop-6-NEGATIVE.md`).
  - Fixed spiking reservoir + local read-out: beat n-grams on a toy grammar 6/6, but on real text stayed n-gram-bound
    (`2026-07-11-SCALE-CAPSTONE-...md`).
  - HTM (Hebbian sequence memory): memorises, held-out 0.000 vs chance 0.25 (`2026-08-11-...htm-memorises-...md`).
  - Predictive coding: NEGATIVE / VOID (`2026-05-16-generator-P-...NEGATIVE.md`, `2026-05-18-...VOID-...md`).
- **The "own voice" arc (08-08 to 09-19, 68 findings) was all BPTT.** Its best result beat the trigram by +0.05 nats
  on Simple Wikipedia; on broad text (WikiText-103) it lost by 0.29-0.57 at every depth
  (`2026-09-04-fluency-scale-wt103-linattn-below-trigram-...md`). Retired 09-19 as falsified three ways.
- **The new core's local-rule round (11-28 to 12-02)** was fact recall on a pretrained cortex, not language from
  scratch. Six rules got 0-2 of 12 facts; at 0.1B, six seeds: local 0.17/12 vs gradient 3.83/12 (ab840e9c5). Never
  tried at 1.5B (blocker audit K6).
- **"The language model cannot learn from experience" is overstated for our brain.** Gradient sleep does write
  experience into it, but it damages the model over a life: KL at night 15 is 12.8-17.2x night 1 on 6/6 seeds
  (blocker audit K5). So the real problem is learning *without damage*, and learning *locally*.
- **Never run anywhere in the record:** a local learner trained from scratch at a size and token budget where gradient
  models do beat the trigram, against the same network trained by BPTT. The 09-18 finding names this as the untested
  risk (`2026-09-18-scaling-go-no-go-...md`).
- **One old control was invalid.** The 07-14 "sign-flipped credit gives the same gain" used a fixed random feedback
  matrix; a flipped random matrix is just another random matrix (Lillicrap et al. 2016, Nat Commun). So that verdict
  never actually tested broken credit. Its reading is UNKNOWN until re-run.

## 3. What the field says

**Learning rules on language**
- No learner that is local all the way down has a published language-model result anywhere near backprop (UNKNOWN /
  none found).
- Closest partly-local result: SOLO, perplexity 22.21 vs 20.93 for backprop at 2B parameters (+6%), but it still uses
  backprop inside each module (Yin et al. 2026, arXiv 2609.35440; unverified).
- Spiking language models (e.g. SpikeGPT, Zhu et al., TMLR 2024) are trained by backprop or distilled from
  transformers.
- e-prop (Bellec et al. 2020, Nat Commun 11:3625) came close to BPTT on phoneme recognition, not language modelling.
- Predictive coding matches backprop only on image classification so far (Pinchetti et al. 2024, arXiv 2407.01163).

**Faithful brain sims: none learned its behaviour**
| sim | size | learned from experience? |
|---|---|---|
| Fly whole brain (Shiu et al. 2024, Nature 634:210) | ~130k neurons, ~50M synapses | no, weights copied from the connectome |
| Spaun (Eliasmith et al. 2012, Science) | 2.5M neurons | no, weights computed by its framework |
| GeNN macaque cortex on 1 GPU (Knight & Nowotny 2021, Nat Comput Sci) | 4.13M neurons, 24.2B synapses | no; the trick needs fixed synapses |
| K computer (RIKEN 2013) | 1.73B neurons | no; 2,400x slower than real time |

Copying weights is not an option for language: the only human connectome is ~1 mm³ (Shapson-Coe et al. 2024, Science).

**What language takes in a real brain**
- One hemisphere is enough: a boy (Alex) with no speech until 9 learned language with his right hemisphere alone after
  left hemidecortication (Vargha-Khadem et al. 1997, Brain 120:159). That is ~8x10^9 cortical neurons.
- Words heard: about 3-4x10^7 by age 3, ~6x10^7 by age 5 (Frank 2023, Trends Cogn Sci).
- Neurons alone are not enough: parrots and finches have many forebrain neurons but no grammar (Olkowicz et al. 2016,
  PNAS); a trained chimpanzee showed no syntax (Terrace et al. 1979, Science). Architecture and inborn wiring matter.
- Brains are not blank slates either: much of their ability is wired in by evolution before any learning (Zador 2019,
  Nat Commun 10:3770, "A critique of pure learning"). That is the biological basis of our 11-02 ruling that the
  pretrained cortex stands in for "evolution and childhood".

## 4. Honest feasibility on one 3090

| | one hemisphere (enough for language) | one 3090 |
|---|---|---|
| neurons | ~8x10^9 | ~3x10^5-3x10^6 (honeybee scale) |
| plastic synapses | ~7.5x10^13 | ~3x10^9 (8 bytes each); ~25,000x short |
| memory traffic at ~1 Hz | ~600 TB/s | 0.94 TB/s; ~640x short |
| one run to "age 3" | ~7.5x10^21 synaptic events | **~2,000 years** if bandwidth-bound (corrected from "240"), even if it fit |

Two gaps at once:
1. **No known learning rule** produces language without backprop, at any scale (UNKNOWN whether one exists).
2. **No scale:** about 4 orders of magnitude short of one hemisphere (also `docs/SCIENCE_ROADMAP.md` l.694).

Even with the right rule, the experience must be lived: 3 years of input is 3 years of wall clock unless the sim runs
~1,000x faster than real time. A 3090 can test a candidate rule at bee-to-songbird scale on toy skills. It cannot
produce conversation today, in weeks, or (by this arithmetic) in years.

## 5. The same-day experiment (design corrected per CHECK)

**What it tests:** the one thing never tested: can a brain-faithful learner (e-prop + Kolen-Pollack feedback, no
backprop, no weight transport) learn language from scratch nearly as well as backprop, on the same network and data?

- Data: TinyStories, 3.7M training tokens, one pass (about 4 months of a child's words). 2,000-word vocabulary.
- Network: one recurrent layer, 1,024 units (2,048 in a scale check). New file `brain/experiments/faithful_lm_sameday.py`
  (~180 lines).
- Arms: trigram (floor); BPTT (ceiling); **eprop_kp** (the faithful learner); eprop_rf; eprop_sym (diagnostic);
  eprop_kp_flip; fixed reservoir; **plus a new norm-matched random-signal arm** (CHECK fix 1).
- Pass bar (fixed before running; G = gradient's gain over trigram, F = faithful learner's gain):
  - VOID if G < 0.15 nats mean or < 0.10 in any seed.
  - PASS: F >= 0.5·G in 5/6 seeds and on the mean; beats the trigram 6/6; the flip, fixed **and random-signal** arms
    each >= 0.05 nats worse 6/6 **with a stability check** (so "credit is real" cannot be faked by divergence); curve
    still falling.
  - FAIL: F < 0.25·G in 5/6, or F <= 0 in 4/6. PARTIAL in between.
- Corrections required before code (from CHECK):
  1. Random-signal arm + stability check (above). Main hole in the original pass bar.
  2. Unit test: random non-zero W_out (zero makes the cosine undefined); check both E and W_rec at W_rec=0.
  3. If eprop_sym also fails or hurts, read it as "e-prop's time approximation fails here", not as a feedback problem.
  4. State how the trigram is fed (corpus chunks as "sentences"; add-1 unigram is the record's fair control).
  5. Fix line ref (`_LC_WORD_RE` is l.161); run once with `python -m` (no `__init__.py` in `brain/experiments/`).
  6. Store input traces sparsely (one-hot input) to cut memory traffic ~40% and keep the 2,048-unit check feasible.
- Budget: 3.6 to 4+ GPU-hours. Expect to drop eprop_rf from stage 2. K3 calls a provisional FAIL after 3 seeds if F <
  0.25·G on all three.
- **Blocker: the GPU is busy.** At 08:27 a job not launched by this workflow (`QWEN_HANDOVER_2026-12-20 ...
  step0_v2.py --model 1.5b --seed 7`, pid 81626, ~18 GB, running 1h08m) holds the card. Pausing it is your call.
  Started by ~11:00 it gives a verdict by ~16:00; if it starts after ~12:00, the verdict is 3 seeds, provisional.

**What each outcome means**
- **PASS:** "no brain-like rule learns language" becomes false at this scale. A faithful-learner research track becomes
  real. It does not close the ~4-orders scale gap, so it does not justify dropping the pretrained cortex today. It
  would justify scaling the rule up over weeks, and later using it for the brain's after-birth learning.
- **FAIL, eprop_sym also fails:** credit over time is the wall. Verdict on e-prop and KP (methods, not the capability);
  the next try needs a new method class.
- **FAIL, eprop_sym passes:** the gap is a better local feedback signal; narrower, same decision today.
- **PARTIAL:** a lead, not a decision changer. **VOID:** UNKNOWN; nothing changes.

Even a PASS is a 1-layer rate network on synthetic stories, not spikes and not a child hearing speech (declared limits).

## 6. Options and realistic timelines

| option | what it is | first answer | conversation? |
|---|---|---|---|
| **A. Faithful sim from scratch** | spiking/rate brain, local rules, learns language from raw experience | today's experiment says whether the rule class works at 1k units; scaling it is weeks to months of research | Not on one 3090 by the arithmetic above (UNKNOWN on any hardware: no rule known). You would lose the talking brain for the foreseeable future. |
| **B. Hybrid (current, 11-02 ruling)** | frozen pretrained cortex = evolution and childhood; everything after birth learned by brain-faithful systems (hippocampus, sleep, entity units). Reversible if a local rule reaches the same quality (DECISION l.8) | ongoing; flip #1 landed 12-19 (7529574c7); Rank 2 entity units and forgetting are next | yes, today |
| **C. Write-layer test** | the direct test of your premise: a plastic layer on the frozen cortex written by a forward-only local rule, so experience is learned without damaging the model. Harness, 77 CPU tests and specs exist (`brain/research/2026-11-28-kv-write-prereg-DRAFT.md`, 6c64ba125), never run; local rules never tried at 1.5B (K6) | 1-2 days (EXPLORE at 1.5B, 2 seeds), within the 2-day cap | yes; it would become how the hybrid learns |

A and C are not exclusive: A is a 4-GPU-hour experiment; C is a 1-2 day build on the existing harness.

## 7. Claude's view (recommendation, not a decision)

- **Do not switch the main track to a faithful sim from scratch.** Today nothing in the record or the field shows a
  brain-like rule learning language, and even with one, a 3090 is ~4 orders of magnitude and ~2,000 run-years short.
  Switching would trade a brain that talks now for one that may not talk for years.
- **Run the same-day experiment anyway, today, if you free the GPU.** It is cheap (~4 GPU-h), answers the one question
  the record never asked fairly, and is the evidence that would justify a faithful track later. A PASS would be a real
  scientific result.
- **Then run the write-layer test (option C) at 1.5B.** It is the direct answer to "a language model cannot keep
  learning from experience": learning from experience, locally, without the damage gradient sleep causes. It fits the
  11-02 ruling, which is itself biologically defensible (brains start pre-wired by evolution; Zador 2019).
- Your call: whether to pause the job on the GPU now, and whether the hybrid counts as "faithful enough".
