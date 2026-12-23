# Growth-curve yardstick: four learners on one single-pass WikiText-103 stream (2026-12-22)

**Status.** EXPLORE, built and run 12-22 on host `dant123-wk` (one 3090, via `tools/gpu_queue.sh`). This is a yardstick,
not a mechanism test. It measures existing learners so that a new architecture has bars to beat on the owner's primary
metric, growth over time (VALENCE-2 Amendment G). Seeds: 3 (42/43/44) for the two n=1024 networks. The n=8192 network
has 1 seed (42), and the trigram is deterministic. No six-seed claim is made.
**Code.** `brain/experiments/growth_yardstick.py`; CPU tests `brain/tests/test_growth_yardstick.py` (6 tests).
**Results.** `brain/experiments/results/growth_yardstick/`: `report.json` (all readouts plus a `preconditions` block)
and `report.md` (the tables below); `runs/` holds the per-arm, per-seed files; `picks/` holds smokes and lr picks;
`scripts/` holds the queued commands.
**Record read first.** `tools/before_you_build.sh "growth curve streaming single pass forgetting language model
baselines"`; `brain/research/2026-12-22-faithful-language-sameday-experiment.md` (Amendment B: the local gain is learned
edges on a fixed random recurrent net); the Amendment G growth protocol in
`brain/research/2026-12-22-growth-native-architecture-design.md`.

## 1. What was run

**One stream for every arm.**
- WikiText-103 raw train, tokenized with the record's word tokenizer (lowercase `[a-z']+`, so numbers and punctuation
  are dropped). This gives **83.8M** train tokens, not 103M.
- Vocabulary: 16,000 ids, fixed for all arms. That is the 15,849 most frequent words of the first 10M train tokens
  (file order), plus `<unk>`, plus 150 reserved novel-name ids. `<unk>` is 7.8% of train and 7.5% of held-out.
- The last 1M train tokens are a **never-streamed control** set.
- The rest (82.8M) is cut into 64 contiguous shards that are read in parallel. One update covers 64 streams x 64
  tokens = 4,096 tokens, the same layout as `faithful_lm_sameday`.
- Every token is seen **once**: there are no epochs. Every arm, the trigram included, has consumed exactly the same
  token set at every checkpoint (tested).
- Checkpoints are at 1, 2, 4, 8, 16, 32 and 64M tokens, plus the end of the stream at **81.8M**. The end is short of
  the planned ~100M for two reasons: the tokenizer gives 83.8M tokens, and 1M tokens plus 3 windows are held back
  after the last checkpoint for its uptake fork.

**Arms.**

| arm | what learns | lr / wd | note |
|---|---|---|---|
| `kn3` | modified Kneser-Ney trigram. Counts are added as the stream passes, and each checkpoint is scored with the counts so far | n/a | discounts use the closed form on the current counts (x1.0, the Amendment B dev pick). No dev tuning |
| `bptt_n1024` | everything, by truncated BPTT (window 64) | **0.0003** / 0.01 | the specified 0.003 failed at V=16k (held-out 8.23 at 1M, then 8.14 at 2M, with the online loss rising). lr was picked on the first 2M stream tokens only, from {1e-4, 3e-4, 1e-3, 3e-3}, by online loss |
| `eprop_kp_E_n1024` | E, bias, readout, and the B_kp feedback. W_rec stays frozen at its random init (spectral radius 1) | 0.01 / 0.05 | the Amendment B pick, stable in the smoke |
| `eprop_kp_E_n8192` | same rule, on a fixed random recurrent net 8x wider | **0.001** / 0.05 | the specified 0.01 diverged at n=8192 (held-out 8.72 at 1M, then 8.92 at 2M). lr was picked on the first 2M from {3e-4, 1e-3, 3e-3} |

TF32 matmuls are on. A float32 check on the first 2M gave the same numbers (bptt at 0.003 fails either way: held-out 8.21/8.34 in float32 vs 8.23/8.14 in TF32;
eprop: the same to within 0.002), so TF32 is not the cause of the bptt failure. The output bias starts uniform, so no
arm peeks at future unigram counts.

The eprop arms use the exact Amendment A6 update. The one change is the B x V x n input-eligibility trace, which would
take 4.2 GB at n=1024 and 34 GB at n=8192. It is replaced by a ring of the last 4 windows' (ids, decayed weights). This
is exact whenever the ring covers the history (tested against the dense trace). Otherwise the dropped weight is at
most 0.97^256, about 4e-4.

**Readouts.**
- **R1:** held-out NLL on WikiText val+test. Under this tokenizer that is all **376,704** tokens, not the 1M asked for,
  because val+test is that small. The never-streamed train-tail control (1M) is a second held-out set, and its numbers
  agree with R1 to within about 0.05.
- **Online (prequential) NLL:** each window is scored before the learner updates on it. For the trigram, the counts
  are frozen within each 1M bin.
- **R2:** least-squares slope of held-out NLL against log2(tokens) over the last 3 checkpoints, in nats per doubling.
  The rule fixed in the report: growth is alive if the slope is below -0.01.
- **R3:** NLL on the first 1M streamed tokens at every checkpoint. "Right after they were seen" is the 1M row. Also
  reported is the specific memory: NLL(never-streamed control) - NLL(first 1M). A value above 0 means the learner knows
  those particular texts better than unseen text of the same kind.
- **R4 uptake:** measured on a **fork** of the learner at each checkpoint, so the main life never sees the facts.
  - There are 150 reserved names (never in the stream or the held-out sets; tested). Each name gets a fact
    `<name> of <city> was a <job>`, drawn from 20 cities and 19 jobs.
  - Names A (50) are shown once and names B (50) three times, written over stream text in 3 consecutive updates.
    Names C (50) are never shown.
  - The probe is 8 tokens of neutral context plus the fact, scored on the city (1 word after the name, so a trigram can
    reach it) and on the job (4 words after the name).
  - Uptake = NLL(C) - NLL(A or B) on the same fork. It is read right after the injection and again after the fork has
    streamed 1M more tokens.
  - The same 150 facts are used at every checkpoint, so the rows show whether learning a new fact gets easier with
    experience.

**Compute.** About 2.8 GPU-h in total. Smokes and lr picks took about 18 min. The full runs took bptt about 16.5 min
per seed, eprop n=1024 about 9.3 min per seed, and eprop n=8192 74 min (peak 15.2 GB VRAM). The trigram took 6.6 CPU-min.

**Validity.** `report.json` -> `verdict.status` = **GO** with no undefined reasons. Every run passed these preconditions:
- host recorded and the same data sha;
- the same checkpoints and the full stream (no cap);
- finite;
- names absent from the stream and the held-out sets;
- E-only arms kept `dWrec == 0.0` exactly and moved E;
- BPTT moved W_rec.

## 2. Results

**R1 held-out NLL (WikiText val+test, nats/word; mean (min-max) over seeds)**

| tokens | kn3 (1 seed) | bptt_n1024 (3 seeds) | eprop_kp_E_n1024 (3 seeds) | eprop_kp_E_n8192 (1 seed) |
|---|---|---|---|---|
| 1M | 5.857 | 6.828 (6.825-6.832) | 5.858 (5.842-5.871) | 5.952 |
| 2M | 5.671 | 6.655 (6.644-6.662) | 5.595 (5.582-5.603) | 5.660 |
| 4M | 5.503 | 6.371 (6.348-6.411) | 5.409 (5.390-5.419) | 5.418 |
| 8M | 5.345 | 6.020 (5.948-6.090) | 5.322 (5.288-5.351) | 5.200 |
| 16M | 5.221 | 5.560 (5.528-5.618) | 5.324 (5.306-5.347) | 5.036 |
| 32M | 5.100 | 5.306 (5.300-5.316) | 5.247 (5.199-5.305) | 4.888 |
| 64M | 4.960 | 4.911 (4.907-4.916) | 5.300 (5.237-5.359) | 4.749 |
| 81.8M | 4.920 | 4.831 (4.821-4.835) | 5.222 (5.190-5.244) | 4.710 |

**Prequential (score-then-learn) NLL on the last 1M stream tokens before the checkpoint (seed mean)**

| tokens | kn3 (1 seed) | bptt_n1024 (3 seeds) | eprop_kp_E_n1024 (3 seeds) | eprop_kp_E_n8192 (1 seed) |
|---|---|---|---|---|
| 1M | 9.680 | 6.899 | 6.016 | 6.151 |
| 2M | 5.888 | 6.655 | 5.474 | 5.595 |
| 4M | 5.330 | 6.373 | 5.196 | 5.228 |
| 8M | 5.353 | 5.925 | 5.189 | 5.138 |
| 16M | 5.039 | 5.358 | 5.008 | 4.839 |
| 32M | 5.077 | 5.150 | 5.065 | 4.808 |
| 64M | 5.061 | 4.933 | 5.139 | 4.754 |
| 81.8M | 4.964 | 4.825 | 5.066 | 4.673 |

**R2 slope of held-out NLL per doubling of experience (nats; negative = still improving)**

| interval | kn3 (1 seed) | bptt_n1024 (3 seeds) | eprop_kp_E_n1024 (3 seeds) | eprop_kp_E_n8192 (1 seed) |
|---|---|---|---|---|
| 1M->2M | -0.186 | -0.174 | -0.263 | -0.292 |
| 2M->4M | -0.168 | -0.283 | -0.186 | -0.242 |
| 4M->8M | -0.158 | -0.352 | -0.087 | -0.218 |
| 8M->16M | -0.124 | -0.460 | +0.002 | -0.164 |
| 16M->32M | -0.121 | -0.253 | -0.078 | -0.148 |
| 32M->64M | -0.140 | -0.395 | +0.053 | -0.139 |
| 64M->81.8M | -0.113 | -0.228 | -0.218 | -0.109 |
| **last 3 ckpts (fit)** | **-0.134** (-0.134) | **-0.361** (-0.353, -0.365, -0.365) | **-0.002** (+0.019, -0.029, +0.003) | **-0.133** (-0.133) |

**R3 NLL on the FIRST 1M streamed tokens (right after = the 1M row)**

| tokens | kn3 (1 seed) | bptt_n1024 (3 seeds) | eprop_kp_E_n1024 (3 seeds) | eprop_kp_E_n8192 (1 seed) |
|---|---|---|---|---|
| 1M | 3.069 | 6.763 (6.759-6.768) | 4.401 (4.394-4.413) | 4.580 |
| 2M | 3.223 | 6.666 (6.653-6.674) | 4.774 (4.771-4.779) | 4.619 |
| 4M | 3.376 | 6.406 (6.385-6.434) | 5.062 (5.048-5.074) | 4.639 |
| 8M | 3.525 | 6.027 (5.999-6.062) | 5.251 (5.217-5.281) | 4.656 |
| 16M | 3.664 | 5.661 (5.586-5.709) | 5.360 (5.346-5.381) | 4.701 |
| 32M | 3.791 | 5.380 (5.244-5.523) | 5.305 (5.263-5.365) | 4.747 |
| 64M | 3.906 | 5.071 (4.978-5.119) | 5.371 (5.306-5.433) | 4.755 |
| 81.8M | 3.942 | 4.947 (4.897-5.030) | 5.298 (5.265-5.320) | 4.750 |

**R3 specific memory of the first 1M: NLL(never-streamed train tail) - NLL(first 1M) (nats; >0 = remembers)**

| tokens | kn3 (1 seed) | bptt_n1024 (3 seeds) | eprop_kp_E_n1024 (3 seeds) | eprop_kp_E_n8192 (1 seed) |
|---|---|---|---|---|
| 1M | +2.770 | +0.041 | +1.465 | +1.373 |
| 2M | +2.445 | -0.025 | +0.835 | +1.059 |
| 4M | +2.126 | -0.033 | +0.373 | +0.806 |
| 8M | +1.829 | -0.032 | +0.098 | +0.576 |
| 16M | +1.558 | -0.076 | -0.015 | +0.354 |
| 32M | +1.311 | -0.039 | -0.035 | +0.164 |
| 64M | +1.057 | +0.040 | -0.040 | +0.017 |
| 81.8M | +0.987 | -0.037 | -0.027 | +0.008 |

**R4 uptake, city (1 word after the name: trigram-reachable): recall NLL of shown names (A 1x, B 3x) vs never-shown control names C; gain = NLL(C) - NLL(A/B), nats (seed mean)**

| tokens | kn3 (1 seed) imm 1x / 3x | kn3 +1M 1x / 3x | bptt_n1024 (3 seeds) imm 1x / 3x | bptt_n1024 +1M 1x / 3x | eprop_kp_E_n1024 (3 seeds) imm 1x / 3x | eprop_kp_E_n1024 +1M 1x / 3x | eprop_kp_E_n8192 (1 seed) imm 1x / 3x | eprop_kp_E_n8192 +1M 1x / 3x |
|---|---|---|---|---|---|---|---|---|
| 1M | +5.90 / +7.17 | +6.30 / +7.50 | +0.01 / +0.08 | +0.05 / +0.18 | +0.18 / +0.95 | +0.58 / +2.07 | +0.15 / +0.82 | +0.52 / +1.74 |
| 2M | +6.30 / +7.50 | +6.49 / +7.67 | +0.06 / +0.19 | +0.02 / +0.05 | +0.30 / +1.13 | +0.75 / +2.42 | +0.24 / +0.81 | +0.50 / +1.57 |
| 4M | +6.55 / +7.70 | +6.65 / +7.77 | -0.10 / +0.10 | +0.04 / +0.05 | +0.51 / +1.14 | +1.37 / +3.23 | +0.10 / +0.50 | +0.80 / +1.91 |
| 8M | +6.84 / +7.93 | +6.90 / +7.97 | +0.23 / +0.15 | +0.15 / +0.23 | +0.94 / +1.79 | +2.09 / +3.92 | +0.21 / +0.61 | +0.85 / +2.37 |
| 16M | +6.99 / +8.00 | +6.98 / +7.99 | +0.09 / +0.17 | +0.11 / +0.17 | +0.89 / +1.98 | +2.49 / +4.62 | +0.03 / +0.78 | +0.91 / +2.95 |
| 32M | +7.08 / +8.02 | +7.09 / +8.02 | +0.04 / +0.03 | -0.02 / +0.12 | +1.22 / +1.84 | +2.71 / +4.91 | +0.24 / +0.91 | +0.97 / +3.32 |
| 64M | +7.24 / +8.09 | +7.25 / +8.10 | +0.04 / +0.12 | +0.01 / +0.25 | +1.17 / +2.21 | +3.16 / +5.39 | +0.29 / +0.93 | +1.05 / +3.26 |
| 81.8M | +7.31 / +8.12 | +7.32 / +8.12 | +0.02 / +0.15 | +0.05 / +0.24 | +1.22 / +2.13 | +3.13 / +5.19 | +0.35 / +0.87 | +1.15 / +3.12 |

**R4 uptake, job (4 words after the name): recall NLL of shown names (A 1x, B 3x) vs never-shown control names C; gain = NLL(C) - NLL(A/B), nats (seed mean)**

| tokens | kn3 (1 seed) imm 1x / 3x | kn3 +1M 1x / 3x | bptt_n1024 (3 seeds) imm 1x / 3x | bptt_n1024 +1M 1x / 3x | eprop_kp_E_n1024 (3 seeds) imm 1x / 3x | eprop_kp_E_n1024 +1M 1x / 3x | eprop_kp_E_n8192 (1 seed) imm 1x / 3x | eprop_kp_E_n8192 +1M 1x / 3x |
|---|---|---|---|---|---|---|---|---|
| 1M | +0.42 / +0.53 | +0.39 / +0.51 | +0.11 / +0.12 | +0.19 / +0.21 | +0.04 / +0.49 | +0.55 / +1.46 | +0.15 / +0.52 | +0.50 / +1.42 |
| 2M | +0.39 / +0.51 | +0.36 / +0.48 | +0.23 / +0.26 | +0.15 / +0.11 | +0.47 / +0.81 | +0.30 / +1.51 | +0.29 / +0.70 | +0.25 / +1.16 |
| 4M | +0.35 / +0.48 | +0.33 / +0.46 | +0.26 / +0.25 | +0.15 / +0.10 | +0.35 / +0.78 | +0.65 / +1.88 | +0.26 / +0.53 | +0.53 / +1.68 |
| 8M | +0.31 / +0.43 | +0.31 / +0.43 | +0.20 / +0.10 | +0.14 / +0.13 | +0.45 / +0.76 | +0.60 / +1.87 | +0.20 / +0.41 | +0.26 / +1.77 |
| 16M | +0.24 / +0.33 | +0.25 / +0.32 | -0.06 / +0.00 | +0.07 / +0.15 | +0.48 / +1.00 | +1.06 / +2.19 | +0.05 / +0.50 | +0.82 / +2.07 |
| 32M | +0.21 / +0.26 | +0.22 / +0.25 | +0.07 / -0.04 | +0.09 / +0.07 | +0.42 / +0.74 | +0.83 / +1.98 | -0.03 / +0.18 | +0.39 / +1.83 |
| 64M | +0.18 / +0.16 | +0.18 / +0.16 | +0.10 / -0.03 | +0.15 / +0.06 | +1.05 / +1.09 | +0.94 / +1.95 | +0.19 / +0.26 | +0.71 / +1.73 |
| 81.8M | +0.18 / +0.14 | +0.18 / +0.14 | +0.12 / +0.00 | +0.24 / +0.20 | +0.70 / +0.93 | +1.00 / +1.89 | +0.22 / +0.41 | +0.68 / +1.74 |

**R4 absolute recall NLL right after injection (city: A 1x / B 3x / C control; ln 20 = 3.00 is chance among the 20 cities)**

| tokens | kn3 (1 seed) | bptt_n1024 (3 seeds) | eprop_kp_E_n1024 (3 seeds) | eprop_kp_E_n8192 (1 seed) |
|---|---|---|---|---|
| 1M | 1.94 / 0.67 / 7.84 | 9.24 / 9.17 / 9.25 | 6.95 / 6.18 / 7.13 | 6.86 / 6.19 / 7.01 |
| 2M | 1.86 / 0.65 / 8.15 | 9.32 / 9.18 / 9.38 | 6.81 / 5.98 / 7.11 | 6.99 / 6.41 / 7.22 |
| 4M | 1.78 / 0.64 / 8.33 | 9.39 / 9.20 / 9.29 | 6.50 / 5.86 / 7.00 | 6.75 / 6.35 / 6.84 |
| 8M | 1.71 / 0.62 / 8.55 | 8.96 / 9.04 / 9.19 | 6.50 / 5.65 / 7.43 | 7.49 / 7.09 / 7.70 |
| 16M | 1.63 / 0.62 / 8.62 | 8.59 / 8.52 / 8.68 | 5.75 / 4.67 / 6.64 | 7.34 / 6.59 / 7.36 |
| 32M | 1.55 / 0.62 / 8.64 | 8.31 / 8.32 / 8.35 | 5.32 / 4.70 / 6.54 | 7.52 / 6.86 / 7.76 |
| 64M | 1.48 / 0.63 / 8.72 | 8.40 / 8.33 / 8.44 | 5.28 / 4.25 / 6.46 | 7.84 / 7.20 / 8.13 |
| 81.8M | 1.44 / 0.63 / 8.75 | 8.67 / 8.54 / 8.69 | 5.04 / 4.12 / 6.26 | 7.80 / 7.28 / 8.14 |

**R4 absolute recall NLL 1M stream tokens after injection (city: A 1x / B 3x / C control)**

| tokens | kn3 (1 seed) | bptt_n1024 (3 seeds) | eprop_kp_E_n1024 (3 seeds) | eprop_kp_E_n8192 (1 seed) |
|---|---|---|---|---|
| 1M | 1.86 / 0.65 / 8.15 | 9.47 / 9.34 / 9.52 | 7.68 / 6.18 / 8.26 | 8.34 / 7.12 / 8.86 |
| 2M | 1.82 / 0.64 / 8.31 | 9.23 / 9.20 / 9.25 | 7.19 / 5.53 / 7.95 | 8.41 / 7.34 / 8.91 |
| 4M | 1.76 / 0.64 / 8.41 | 8.85 / 8.84 / 8.89 | 6.81 / 4.95 / 8.18 | 8.19 / 7.08 / 8.99 |
| 8M | 1.70 / 0.62 / 8.60 | 8.88 / 8.80 / 9.03 | 6.86 / 5.03 / 8.95 | 7.99 / 6.47 / 8.84 |
| 16M | 1.62 / 0.62 / 8.61 | 8.25 / 8.19 / 8.36 | 5.89 / 3.76 / 8.38 | 7.19 / 5.15 / 8.10 |
| 32M | 1.55 / 0.62 / 8.64 | 8.03 / 7.88 / 8.01 | 5.60 / 3.39 / 8.31 | 6.76 / 4.40 / 7.72 |
| 64M | 1.47 / 0.63 / 8.72 | 8.37 / 8.14 / 8.39 | 5.21 / 2.98 / 8.37 | 6.90 / 4.69 / 7.95 |
| 81.8M | 1.44 / 0.63 / 8.76 | 8.46 / 8.26 / 8.51 | 5.11 / 3.05 / 8.24 | 6.82 / 4.85 / 7.97 |

## 3. Plain-language reading for the owner

**Which learner keeps growing.**
- **BPTT (n=1024)** grows fastest at the end: -0.36 nats per doubling over the last 3 checkpoints, on 3/3 seeds.
  - It starts worst. At the only stable lr (0.0003) it is slow early, and it is still behind the trigram at 32M.
  - It passes the trigram between 32M and 64M and ends at 4.831 (trigram 4.920).
  - Its curve is still bending down, with no sign of a plateau.
- **E-only local learner, wide (n=8192)** grows steadily: -0.29 per doubling early, easing to -0.11 at the end. Its late slope is
  the same as the trigram's (-0.133 vs -0.134).
  - It is **best on held-out at every checkpoint from 8M on**, and ends at **4.710**.
  - So widening the fixed random network kept the local learner growing.
  - Only 1 seed.
- **Trigram** grows by counting, at a steady -0.11 to -0.19 per doubling. At 82M it has 29.7M trigram types, so its
  memory grows almost linearly with experience.

**Which plateaus.**
- **E-only local learner, n=1024** is flat from 8M on: 5.32 at 8M, 5.22 at 81.8M, with a last-3 slope of -0.002 on
  3/3 seeds (+0.019, -0.029, +0.003).
- A small fixed random network with only input and readout edges learned runs out of room after about 8M words. The
  same rule on an 8x wider fixed network does not.
- So the plateau is a capacity limit of that network, not of the rule. This fits Amendment B, where n=2048 eprop_kp did not beat n=1024
  at 3.7M tokens: at that budget the extra width was not yet needed.

**Which forgets (R3, the first 1M tokens).**
- **Trigram** keeps a large specific memory of what it saw: +0.99 nats better on the first 1M than on unseen text, even
  at 82M. It still dilutes: its NLL on those tokens rose from 3.07 right after to 3.94.
- **E-only n=1024 forgets.**
  - It memorises strongly at first (+1.47 nats of specific memory at 1M).
  - All of that is gone by 16M.
  - At the end its NLL on the first 1M is **0.90 nats worse than right after it saw them** (4.40 to 5.30), and it is
    no better than on unseen text.
- **E-only n=8192 loses the specific advantage too** (+1.37 to +0.01). In absolute terms, though, it is only 0.17 nats
  worse on those tokens than right after (4.58 to 4.75). Most of the lost "advantage" is unseen text catching up, not
  the old text being lost.
- **BPTT never forms a specific memory.** The advantage is about 0 at every checkpoint. Its NLL on the first 1M keeps
  improving (6.76 to 4.95) only because it improves everywhere. Nothing specific is stored, so nothing specific can be
  forgotten.

**Which takes up new things, and whether that gets easier with experience (R4).**
- **Trigram:** near-perfect one-shot binding of the very next word.
  - City NLL is 1.4-1.9 nats after one showing and 0.6 after three. Chance among the 20 cities is 3.0.
  - It never fades (+1M is unchanged).
  - It is **blind beyond 2 words**: the job gain is only +0.1-0.5, and it shrinks with experience.
  - Its uptake does not get faster with experience. The small rise in "gain" comes from the control baseline drifting.
- **BPTT: essentially no uptake** (about 0.0-0.25 nats at every checkpoint). One or three small-lr gradient steps
  cannot store a new fact.
- **E-only local learner: the only arm whose uptake grows with experience.**
  - n=1024, three showings, read 1M later:
    - city gain rises from +2.07 at 1M to +5.19 at 81.8M;
    - absolute recall improves from 6.18 to 3.05 nats while the controls stay near 8.3;
    - the job binding across a 4-word gap is +1.9, which the trigram cannot do.
  - At n=8192 the same trend is weaker (+1.74 to +3.12), at its 10x smaller lr.
  - Caveat: recall is better 1M tokens after injection than right after it. Part of that is Adam momentum, which keeps
    moving the name rows for roughly 10 more updates after the last showing. This is not shown to be consolidation.

**What a new architecture must beat (bars from this yardstick, same stream, same readouts).**
1. **Growth:** held-out at 81.8M **< 4.71** (best arm here). Last-3 slope **<= -0.13 per doubling** (trigram, n=8192),
   with BPTT's -0.36 showing that a steeper slope is possible. It must not plateau the way n=1024 E-only does.
2. **Retention:** NLL on the first 1M at 81.8M no more than **+0.17** above right-after (n=8192), AND a specific memory
   of the early texts of more than **+0.5 nats** at 81.8M. Only the trigram has one (+0.99). No network arm keeps any.
3. **Uptake:**
   - one-shot city recall within reach of the trigram (**<= 1.9 nats after 1x, <= 0.65 after 3x, held 1M later**);
   - long-range binding (job, 4 words) **> +1.9 nats** at 3x (E-only n=1024);
   - uptake that **rises with experience**, as E-only's does (+2.1 to +5.2), which the trigram's and BPTT's do not.
4. Do all three at once. Each bar is met by some arm here, and **no arm meets more than one**:
   - the trigram has retention and one-shot uptake, but only for adjacent words;
   - BPTT has growth only;
   - wide E-only has the best loss and growing uptake, but no retention of specifics.

## 4. Caveats
- Seeds: 3 for the n=1024 arms, 1 for n=8192. EXPLORE only.
- One lr, picked on the first 2M tokens, held constant for the whole life, with no schedule.
  - BPTT at one shared lr is a weak early learner here: 0.003 is unstable at V=16k, and 0.0003 is slow.
  - A per-group lr or warmup would likely move its curve left. So the BPTT row is "streaming BPTT at one lr", not the
    best BPTT.
  - n=8192 runs at a 10x smaller lr than n=1024, which also lowers its one-shot uptake.
- The novel names start with random, untrained input embeddings (N(0,1)). In BPTT these large random inputs disturb the
  state, so its probe NLLs sit near 9. This is part of why its uptake is near 0.
- Held-out is 377k tokens (the tokenizer drops punctuation and numbers). The stream ends at 81.8M, not 100M.
- The trigram's online loss is coarse (counts frozen per 1M bin). Its R1/R3/R4 use the exact counts at each checkpoint.
- These are rate units, not spikes, with one recurrent layer and word-level text. The yardstick says nothing about
  bytes or compute per token. The trigram's table grows linearly, and the networks are fixed size.

## Follow-up (12-22, EXPLORE): width curve, lr control, and a sparse wide arm `eprop_kp_E_sparse`

Owner question: "if n=8192 beat n=1024, what about a much higher n?" Confounds: lr (0.001 vs 0.01), 8x parameters and compute,
dense O(n*V) per token forever. Queued (seed 42, full stream): dense eprop_kp_E n=2048 and 4096 (lr 0.003, picked on the first 2M),
n=1024 at lr 0.001 (lr control), sparse n=8192 k=1024 and n=65536 k=1024 / k=256 (lr 0.01, picked on the first 2M by online loss;
grid edge, 65536 pick is a near tie with 0.003).
Sparse arm = k-winner-take-all over blocks of 64 units (exactly k active), fixed sparse recurrence (128 targets per unit),
readout and learning only through active units, lazy factored-RMS optimiser (no first moment; unused blocks never decayed;
Ein rows decay only when the word is seen); bf16 + stochastic rounding for the three V x n matrices at n=65536 only.
Code `brain/experiments/growth_sparse.py`; the e-prop gradients equal the dense arm exactly when k=n (test).
Measured (steady, per window of 4096 tokens): sparse n=8192 0.16 s, n=65536 0.51 s (k=1024) / 0.43 s (k=256); dense n=8192 ~0.34 s.
**Predictions (written before the runs finish):** (1) dense width curve improves with n at the picked lr but less than the 1024->8192 gap suggested,
because part of that gap was lr; the lr-0.001 n=1024 control forgets less than the lr-0.01 n=1024 run (first-1M change < +0.9) and ends worse than 4.83 BPTT.
(2) sparse n=8192 k=1024 lands between dense n=1024 and dense n=8192 (about 4.8-5.1) with less forgetting than dense n=1024.
(3) sparse n=65536 k=1024 beats sparse n=8192 by < 0.15 nats and stays above dense n=8192 (4.71); k=256 is worse than k=1024 by 0.1-0.3.
(4) the first-1M forgetting of the sparse arms is smaller than the dense arms' at equal held-out NLL (lazy decay + sparse overlap).

**Follow-up result (12-23):** the n=8192 gain was mostly learning rate (n=1024 at lr 0.001 ends 4.770 vs 4.710 at n=8192, 5.222 at lr 0.01); seeds 42/43/44 at n=8192 = 4.710/4.716/4.711; the sparse arm lost to dense at every size. See `2026-12-22-reservoir-width-scaling.md` (RESULT) and `brain/experiments/results/reservoir_width/`.
