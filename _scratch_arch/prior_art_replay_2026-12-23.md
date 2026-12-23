# Replay prior-art map (owner, 2026-12-23) — GROUND TO STEER AWAY FROM, not designs to borrow
Source: owner's Claude Doc "Replay in continual learning: taken ground and open gaps",
https://claude.ai/artifact/DRcRBiSqQffdjWpcYVUVjm (~18 papers incl. one survey; not a full search).
Owner: "Treat it as ground to steer away from, not designs to borrow: novelty is the goal."

## Open gaps (no published answer found)
1. Replay that DRIVES GROWTH (decides where/when to add capacity), not only retention in a fixed-size net.
2. Replay with NO STORED TEXT at LM scale (generative replay shown only on MNIST/SVHN; Hayes et al.: barely explored).
3. PARTIAL, ORDERED, SURPRISE-WEIGHTED replay of stream fragments (Hayes et al.: partial replay "not explored in deep
   learning"; closest = FOREVER 2026, scheduled by update size).
4. OFFLINE consolidation with LOCAL rules that BEATS rehearsal (SRC/Tadros 2022 trails rehearsal, small nets).
5. A benefit that SURVIVES EQUAL COMPUTE (Prabhu 2023: at fixed compute no CL method beat plain uniform replay).
6. MANY UPDATES PER TOKEN WITHOUT LOSING PLASTICITY, without resets (D'Oro 2023 needs resets; Dohare 2024).

## Taken ground (an idea that reduces to one of these is NOT novel)
raw experience replay (Chaudhry 2019, Rolnick 2019); logit replay (DER, Buzzega 2020); generative replay (Shin 2017);
sleep-like Hebbian consolidation on noise (SRC, Tadros 2022); LLM continual-pretraining replay + LR rewarm/redecay
(Ibrahim 2024); Mix-Review on single-pass streams (OCKL 2023); forgetting-curve scheduled replay (FOREVER 2026,
arXiv 2601.03938); targeted rationed replay (arXiv 2409.19245); high replay ratio with resets (D'Oro 2023).
Cross-cutting failure modes: stability gap (De Lange 2023), loss of plasticity (Dohare 2024).

## Fairness rules (apply to every replay arm)
- Up to ~4 epochs of repeats ~= fresh data (Muennighoff 2023): 2x steps from replay ~= 2x data.
- Report UPDATES PER STREAM TOKEN for every arm; give the transformer the same ratio (tfm_replay) or run the hybrid at 1.
- Compare at MATCHED FLOPs, replay passes counted (Prabhu 2023), and report wall-clock s/Mtok (Kaddour 2023).
- Stream time: a replaying method must keep up with the single pass (Ghunaim 2023).
- LR schedule matched to the budget: a 16M score from a run whose schedule ends at 16M (Hoffmann 2022; Kaddour 2023).
  Our tfm_small (and the e-prop arms) use CONSTANT lr after warmup, no decay, no averaging — so neither arm is read
  mid-cosine, but neither gets a cooldown either; a cooldown-to-16M arm for both settles it.
- Evaluate continuously (stability gap): the yardstick is prequential (score-then-learn), `preq` every ~1M tokens.

## Correction to the map's last section
The map attributes the replay lead to g1c3. g1c3 (counts + e-prop n1024) has NO replay; its 16M lead (4.916 vs 4.998)
is lost on the full stream (4.524 vs 4.477). The replay arm is g4c4 (g3c3 hybrid + uniform replay rep=1.0, ~2 updates
per stream token): 16M 4.517 vs tfm_small 4.998. The four fairness runs apply to g4c4.
