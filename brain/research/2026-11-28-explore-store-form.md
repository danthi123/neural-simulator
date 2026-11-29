# EXPLORE: why does the rank form store told facts better? (2026-11-28, spec `explore_store_form_01b`, no prereg, a map)
**Question.** On the 01b dev ref unit (0.1B, seed 7, commit 71b6e990), gradient_rank recalls 10/12 and plain gradient 3/12 (false recall 2 vs 1, generic KL 0.051 vs 0.032, held-out-dev KL 0.184 vs 0.122, replay end 0.164 vs 0.157, adapter norm 22.4 vs 17.3; numbers from `dev_units/ref_s7_*.json`). Why?
**What differs, and nothing else.** Plain: A random (A_k ~ N(0,1/C), A_v ~ N(0,1/hidden)), B = 0, A and B learned, Adam lr 5e-4. Rank: A = 0, B fixed random N(0,1/r), A learned only, Adam lr 5e-5. Same: 240 steps, KL weight 1, every layer, rank 8, episodes, replay RNG. Per-step delta size is about the same (lr ratio 0.1 x sqrt(C/r) of about 9.8), so the main suspect is the form, not the step size: plain starts with B = 0, so A gets no gradient at first and its norm barely moves (13.87 -> 14.46). In practice plain learns an output map from 8 fixed random input features, while rank learns *which inputs* fire 8 fixed output directions.
**Grid (13 variants x seeds 7, 8; one arm per job, about 4.5 min, about 40 min wall on 3 nodes).** lr: g_lr5e-5, g_lr1.5e-3, r_lr5e-4, r_lr1.5e-5. Steps: g_steps480. Learned side, at matched scale and lr: g_freezeA (fixed random input, learned output) vs r_bfan_lr5e-4 (learned input, fixed random output with unit-norm rows). Which factor starts at zero: g_ref vs r_learnB_fan_lr5e-4 (the exact transpose: both learn). Fixed-B scale: r_bfan (rank lr). Freezing B: r_learnB, r_learnB_lr5e-4. Plus g_ref and r_ref as replicates.
**What each answer makes us try next.**
- Learned input wins (r_bfan_lr5e-4 high, g_freezeA low, the transpose g_ref-like): storage needs learned keys. Next, the kv_write / three-factor family puts its plasticity on A (the input selectivity) and makes A-first the default sleep form. Then run six seeds on the swap before any claim.
- The zero-start side decides it (r_learnB_fan_lr5e-4 high with both learning): B = 0 at the start is the defect. Next, flip PlasticCortex's init to A = 0 with B random, behind a flag, and rerun sleep_probe and the weekly transcript.
- lr or steps close the gap (g_lr1.5e-3 or g_steps480 reaches about 10): plain is just under-trained. Next, retune the default sleep lr and steps, not the form, checking KL against the cap.
- The scale of fixed B decides it (r_bfan far below r_ref, but r_bfan_lr5e-4 recovers): the effective step size matters. Next, normalise the per-factor step, then redo the line above.
- None separates (seed 8 contradicts seed 7, or everything is close to 3): the 10/12 was seed luck. Next, stop here and do not build on the rank form.

## Result (EXPLORE, 11-29 01:46 UTC, 26/26 jobs, seeds 7 and 8, `results/explore_store_form_01b/explore_table.md`)
- The 10/12 is mostly update size, not a better storage form. At matched drift the arms are close: gradient_rank at
  lr 1.5e-5 recalls 6 and 8 (generic KL 0.038/0.043, held-out 0.136/0.150) against plain gradient 3 and 6 (0.032/0.037,
  0.122/0.120) and plain gradient with 480 steps 4 and 8 (0.037/0.031). The reference gradient_rank (10 and 9) pays about
  40% more drift (generic 0.051/0.045, held-out 0.18/0.17).
- Scale of the fixed output factor B decides it: small B at lr 5e-5 recalls 2 and 2; small B at lr 5e-4 recalls 8 and 8.
  Learning B or not changes nothing (r_learnB 11, 9). The exact transpose of the plain arm recalls 5 and 8 (plain 3, 6).
- Plain gradient cannot be pushed by lr: 1.5e-3 recalls 5 and 1 with held-out KL 0.69. Seed noise is large (12 items).
- So the wall is a recall-versus-drift trade-off: storing a fact moves general language about as much as it stores the
  fact. The next question is how to store more recall per unit of drift, not which learning rule.
