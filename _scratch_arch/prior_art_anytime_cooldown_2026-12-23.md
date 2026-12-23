# Prior art: anytime LR schedules / cooldown without a known end (2026-12-23)

Question: our tfm_small (33M, AdamW, constant lr 1e-3) loses ~0.2 nats (16M) to ~0.3 nats (81.8M) vs an ORACLE linear cooldown over the last 20% of a KNOWN end.
A continually growing learner has no known end. Can we be near the oracle at EVERY read, while keeping plasticity?
Verification tag: [V] = checked by web search this round (abstract/snippet level); [M] = from memory, not re-checked, treat numbers as approximate.

## 1. TAKEN GROUND

| # | Work | What it does | vs tuned cosine / linear cooldown |
|---|---|---|---|
| 1 | Zhai 2022 (ViT scaling), Hu 2024 MiniCPM (WSD) [M/V] | Warmup-Stable-Decay / trapezoidal: constant LR, then short decay (~10%) branch off any stable checkpoint. | Matches or beats cosine at the decayed point. The undecayed stable checkpoint is NOT good; the benefit appears only after a branch decay. Anytime only in the "fork and decay" sense (costs extra compute, and the fork is a separate model). |
| 2 | Hägele et al. 2024, arXiv 2405.18392 (NeurIPS 2024) [V] | Constant LR + cooldown (1/sqrt, linear) vs cosine; reuse one stable run for many lengths; SWA/averaging along the trajectory. | Cooldown equivalent or better than cosine. Averaging improves the trajectory with no extra cost, but they report averaging alone does NOT replace the cooldown at the end (stated qualitatively [M]; recheck numbers). |
| 3 | Defazio et al. 2024, Schedule-Free SGD/AdamW, arXiv 2405.15682 (NeurIPS 2024 oral) [V] | Interpolation + averaging (y = (1-b)z + b x; evaluate at x). No stopping time T needed, anytime by construction. Won AlgoPerf 2024 self-tuning. | Claims to match or beat tuned cosine across tasks (ResNet-50, transformers, up to LLM-ish scale). Author-side evidence. Needs warmup, and its own beta/lr tuning. |
| 4 | Song, Baek, Ahn, Yun 2025, "Through the River", arXiv 2507.09846 (NeurIPS 2025) [V] | Explains SF-AdamW as moving along the river without decay or explicit averaging; evaluated for LM pretraining. | Reported as competitive with WSD/cosine at the end and better ANYTIME than WSD (WSD only good after decay). Not shown to equal the oracle at every read at our scale, and nothing on non-stationary streams. |
| 5 | Defazio et al. 2026 "ScheduleFree+", arXiv 2605.19095 [V, snippet only] | LR-free + schedule-free for LLMs. | Vendor claim: beats WSD, and linear decay edges WSD when tuned to the same horizon. Large claimed gains at 1000 tok/param; did not read details. Caveat: author-side. |
| 6 | Weight averaging: Polyak-Ruppert 1992; SWA (Izmailov 2018); EMA; LAWA (Kaddour 2022); Sanyal et al. 2023 "Early weight averaging meets high learning rates for LLM pretraining" (arXiv 2306.03241) [V/M] | Average iterates of a high-LR run; LAWA = window of recent checkpoints. | Sanyal: LAWA/EMA beat the raw high-LR run and win at high LR. Ajroldi, Orvieto, Geiping 2025 "When, where and why to average weights" (ICML 2025, arXiv 2502.06761) [V]: on AlgoPerf, averaging IMPROVES over no-averaging, but replacing the LR decay with LAWA/EMA gives worse results; best = averaging + annealing. This is the key external evidence that a pure EMA does not match an oracle cooldown. Our own _scratch_gs/late/ema.py is this arm (eval-only swap). |
| 7 | Wen et al. 2024, river-valley view of WSD, arXiv 2410.05192 (ICLR 2025) [V] | Theory (conjecture): stable phase advances along the river, high LR bounces across the valley; decay reveals progress. Proposes WSD-S (reuse decays of earlier checkpoints, one main branch). | Explains why the cooldown is worth a constant offset in loss; WSD-S outperforms WSD and cyclic cosine for multi-budget checkpoints from 0.1B to 1.2B. Still needs a decay that drops LR (and forks or resumes). |
| 8 | Infinite LR schedules, Ibrahim et al. 2024 "Simple and scalable strategies to continually pre-train LLMs" (arXiv 2403.08763) and Singh et al. 2025 "Beyond Cosine Decay" (arXiv 2503.02844, CoLLAs 2025) [V] | Warmup -> cooldown to a constant plateau -> constant -> optional final anneal; checkpoint before anneal is kept so training continues. | Competitive with repeated cosine for continual pretraining on shifting data; replay still essential against forgetting. Anneal is a branch, not a continuous read-out; no per-read oracle comparison. Higher plateau LR with shorter cooldown does better. |
| 9 | Rewarming (Gupta et al. 2023 "Continual pre-training of LLMs: how to (re)warm your model", Ibrahim 2024) [M] | Re-raise LR when new data arrives, then decay. | Cures the loss of plasticity at low LR but gives the transient forgetting spike; this is the "no-end" cost our learner would pay if it cooled and then adapted. |
| 10 | SGDR warm restarts (Loshchilov & Hutter 2017); cyclic cosine; snapshot ensembles (Huang 2017) [M] | Periodic cosine cycles; the end of each cycle is a good point. | Good only at cycle ends (so "anytime" only at scheduled ends); WSD-S paper shows it is beaten by WSD-S for multi-budget. |
| 11 | LR-free: D-Adaptation (Defazio & Mishchenko 2023), Prodigy (Mishchenko & Defazio 2023), DoG (Ivgi et al. 2023) [M] | Estimate the distance-to-solution to set a base LR. | Remove the LR peak tuning, not the cooldown; they usually still use a schedule (cosine/linear). Competitive with tuned LR on small/medium tasks. |
| 12 | Hypergradient LR (Baydin et al. 2018), meta-learned LR schedules [M] | Online gradient on the LR itself. | Helpful for constant-ish LR tuning; known to have a short-horizon bias, tends to shrink LR too fast and not match a tuned schedule. Nothing against an oracle cooldown. |
| 13 | Increase batch instead of decaying LR (Smith, Kindermans, Le 2017; critical batch / noise scale McCandlish 2018; AdaScale Johnson 2020) [M] | Same SGD noise-scale reduction via batch growth. | Equivalent noise schedule in theory; costs more compute per step. For a single-pass stream with fixed tokens it is a different trade: batch growth = fewer updates. In prequential streaming it reduces learning-per-token, not free. |
| 14 | Loss of plasticity: Dohare et al. 2024 (Nature, continual backprop), Lyle et al. 2023 (understanding plasticity loss), Kumar et al. 2023 (implicit under-parameterization) [M] | Long non-stationary training loses ability to learn; fixes: continual backprop, shrink-and-perturb, L2-init, LN. | Relevant because low LR is a plasticity limit and weight norm growth/dead units compound it. A cooled model also loses fact uptake; shows both effects. No link to anytime cooldown reported. |
| 15 | Other anytime-ish items: Hägele "1/sqrt" cooldown shape; Schaipp et al. 2025 "The surprising agreement between convex optimization theory and learning-rate scheduling for LLM training" (arXiv 2501.18965) [M] | Bounds explain WSD/linear-to-zero; propose theory-guided schedule re-use and LR transfer. | Gives theoretical support for linear-to-zero as near-optimal. Also an "anytime" bound via averaging, not shown to match in practice. |
| 16 | "Anytime Training with Schedule-Free Spectral Optimization" arXiv 2605.23061 (2026) [V, snippet only] | Schedule-free + Muon-type optimizer, anytime. | Snippet reports WSD underperforms tuned cosine at both horizons; further numbers unread. |

## 2. What the literature says about whether schedule-free/EMA already match the oracle

- Schedule-Free (3,4,5): author and follow-up claims say it matches or beats a tuned cosine/linear at the END, for vision, AlgoPerf and LM tasks, at scales up to hundreds of millions of params, with training horizons that are known to the baseline. Not yet checked at 33M/81.8M tokens single pass with prequential reads; nothing reports it against an oracle linear cooldown ending exactly at EVERY read.
- EMA/LAWA/SWA (6): consistently BELOW the cooled model when the cooled model uses a real LR decay (Ajroldi 2025 [V]; Hägele [M]). Typical reported size: averaging recovers a part of the decay gain, not all. Quantity is not stated here; we measure it ourselves with late/ema.py.
- So: schedule-free is the one genuine claim of an anytime method at the oracle level; it is untested on our case (single pass, non-stationary, fact uptake, topic shift). EMA is a known partial.

## 3. OPEN GAPS (nobody has shown these)

1. A learner within a small fraction of the oracle-cooled loss at EVERY read point of ONE continuing run (not at fork points, not at scheduled cycle ends), with NO extra compute branch, and keeping full plasticity afterwards (the post-read prequential NLL not hurt). The literature compares at the end, or after branching.
2. Evaluation on a NON-STATIONARY stream: benefit that survives a topic shift (WikiText -> TinyStories) and does not cost fact uptake (rec1x/rec3x) or retention. Infinite-LR papers test shifts, but only with replay and with the annealed branch discarded; no one reports the cooled-model's plasticity (uptake) versus the constant-LR model's.
3. Measuring the PLASTICITY price of cooldown itself (fact uptake in a cooled vs constant-LR model) - a cooled model has low LR so it learns new facts slowly; "anytime + plastic" requires a decoupling of the eval/read model from the learning model. EMA is that decoupling; its gap to the oracle is the quantity to beat.
4. LOCAL / per-unit rules: every cited method uses a GLOBAL scalar schedule or global averaging. A per-parameter or per-unit rule (e.g. step size set by each unit's own gradient noise or stability, a per-unit slow/fast pair where the slow weight is the read-out) has no direct reference result for LMs. Closest: Adam's per-parameter scaling, hypergradient per-parameter LR [M], D-Adapt/Prodigy global scalars, SF's global beta.
5. A noise-driven (not clock-driven) cooldown: LR adapted to measured gradient noise/loss-curvature so that "cooldown" happens when the river-valley oscillation is big, and re-warms when surprise (loss spike on topic shift) is detected. Related only: AdaScale / critical-batch (clock-free but batch-based), hypergradients (short-horizon-biased). No LM result matching the oracle.
6. Replay interaction: oracle gain with replay (3.869 vs 4.228 at 81.8M) is similar in size to without; the combined anytime + replay + non-stationary stream case is untested.
7. A strict "read-time-only" cost: a method that gets the cooldown gain by modifying only what is read (fast weights decayed copy), keeping training weights at full LR, at constant memory and constant extra compute. EMA is a first attempt; WSD-S and LAWA need checkpoints, SF needs a second weight copy. A model-free, rule-based, read-time cooled twin is not in the literature at scale.

## 4. Implication for the design round

- Baselines to beat, in order: (a) raw constant lr, (b) EMA (late/ema.py, in hand), (c) schedule-free AdamW (not yet in our code; cheap to write as a NEW plugin wrapper, not editing tfm.py), (d) oracle cooldown (known end).
- Claim target: close >=70% of the (const -> oracle) gap at each of 1/2/4/8/16M+ reads, with fact uptake (rec1x/rec3x) and ts0.5/ts2 no worse than constant lr, six seeds before generalization.
- Do not call it novel because a part is unpublished; novelty is by BEHAVIOUR (gaps 1-3); mechanisms in gaps 4-5 (per-unit, noise-driven) are where a new mechanism could sit.

## Sources (searched 2026-12-23)
- https://arxiv.org/abs/2405.18392 (Hagele 2024)
- https://arxiv.org/abs/2405.15682 (Schedule-Free)
- https://arxiv.org/abs/2507.09846 (Through the River)
- https://arxiv.org/abs/2605.19095 (ScheduleFree+)
- https://arxiv.org/abs/2410.05192 (Wen, river valley / WSD-S)
- https://arxiv.org/abs/2503.02844 and https://arxiv.org/abs/2403.08763 (infinite LR; Ibrahim)
- https://arxiv.org/abs/2502.06761 (Ajroldi, averaging)
- https://arxiv.org/abs/2306.03241 (Sanyal LAWA)
- https://arxiv.org/abs/2605.23061 (anytime schedule-free spectral)
