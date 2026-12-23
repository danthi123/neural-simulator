# Owner prior-art map 12-23: designs whose loss keeps improving late (doc: https://claude.ai/artifact/VrJqCxy6UvGc1R5xRjr3XB)
Target: tfm_small passes g1c3 near 32M (full stream 4.477 vs 4.524). Leads, cheapest first:
1. RESIDUAL ON COUNTS (Li et al. 2022 "N-gram is back" arXiv 2210.14431; Drozdov et al. 2022 arXiv 2210.15859): counts as fixed
   logits, network trained only on the residual (logit-space sum), per-token gate keyed on context count (a few buckets,
   learned online). Published gains small (WT103 18.9->18.2 ppl, multi-pass). Test: g1c3 vs g1c3-residual, full stream, slope 16->81.8M.
2. SCORE AVERAGED WEIGHTS (Schedule-Free, Defazio 2024 arXiv 2405.15682; Hagele 2024 arXiv 2405.18392): EMA of weights used only
   for held-out scoring removes the constant-step noise floor at every checkpoint (a cooldown tuned to 81.8M would distort the
   slope). Fairness: tfm_small is constant lr after warmup, no averaging (same as e-prop) -> apply EMA to ALL arms.
3. KEEP UNITS PLASTIC (Dohare et al. Nature 2024 arXiv 2306.13812; shrink-and-perturb Ash & Adams 2020 arXiv 1910.08475):
   reinit least-used units. Evidence is from task sequences; FIRST check unit usage at 16M vs 81.8M.
4. GROW MID-STREAM (G_stack, Du et al. NeurIPS 2024 arXiv 2405.15319: grown 7B matched loss at 194B vs 300B tokens). Our width
   sweep flattens past n=4096 at fixed lr, so only with the step size retuned per size.
5. SHARED-READOUT LOCAL LEARNING (SOLO, Yin et al. 2026 arXiv 2609.35440): within 0.64-1.01 ppl of backprop at 340M-2B / 15B tokens;
   the gap forms by ~2B tokens then stays flat (single seed). Still backprop inside each module. Moon et al. 2026 (arXiv 2610.04867):
   the gap more than doubles from 2 to 4 greedy blocks.
Weaker: dynamic evaluation (held-out scoring rules it out), bigger count models (counts look like the cap), memory layers /
Engram / PEER / Titans / TTT (Dec 22 map), greedy local blocks alone.
