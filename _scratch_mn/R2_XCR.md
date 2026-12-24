# Track B, round 2 (12-24): XCR Step 0 (cross-cycle habit contraction)

## 1. Definitions (fixed before the read; commit eb914858d is the switch, this file is committed before the GPU job)
Switch: `Brain(sleep_habit_contract=True)` (brain/habit_contract.py), default None; off byte-identical (golden 0.1B CPU, adapters/episodes/log/RNG hashes equal on e5b976f43 and on the new tree; `brain/tests/test_habit_contract.py`).
Object: saved day-40 adapters W40 of L-dev-04 s42 (`brain_data/_d1_L-dev-04_on_s42/trunk`, norm 979, KL 2.71), 205 stored episodes (202 non-permanent, 3 permanent).
Part (a), `_scratch_mn/xcr_step0.py`:
- Three fresh one-night sleeps from ZERO adapters (default night, 480 steps, sleep_seed 42), night k replaying the non-permanent episodes with index i mod 3 == k (store order) plus the 3 permanent texts. Same code path as probe_collapse F1 with an episode subset.
- Per (layer, proj) W_k = A B of night k (from zero, so D_k = W_k). M = mean_k W_k; rho = ||M||^2 / mean ||W_k||^2; rho~ = clip((rho - 1/3) / (2/3), 0, 1); P_out = projector on the top-8 right singular vectors of M.
- Overall rho = sum ||M||^2 / sum mean ||W_k||^2 over the 48 (layer, proj); overall rho~ from that overall rho (the pre-kill number). Also reported: the d_sq-weighted mean of per-key rho~ and per layer.
- phi = sum ||W40 P_out||^2 / sum ||W40||^2 over the 48 keys.
- Variants of W40 (B <- B (I - c P_out) per key, A untouched), each read by r2_ablation.Meter (same 48 spans of the day-40 store, same 24 held-out texts): retained credit = credit / credit(full); held-out KL; fp mass; adapter_norm.
  X-match: one scalar c (all keys) by bisection so that adapter_norm = 0.397 x full (if even c = 1 cannot reach it, it is reported as unreachable and X-match is not read: counts as INCONCLUSIVE);
  X-nat: c = per-key rho~; X-0: c = 1; U: uniform gain 0.397 on B (recomputed in this job); full.
- Pre-kills (STOP, no meter read): overall rho~ < 0.25; phi < 0.30.
- PASS at matched norm: retained(X-match) >= retained(U) + 0.10 AND KL(X-match) <= KL(U) AND fp(X-match) <= fp(U).
- KILL: retained(X-match) < retained(U) + 0.05 OR KL(X-match) > 1.1 x KL(U). Between: INCONCLUSIVE, stop.
- Behaviour, only if PASS (descriptive; V1 '?' and hippocampus-off as written, 50 questions, R/39, first-person starts/50): X-match hippocampus-off R >= U's; first-person starts <= U - 3. Identity "What's your name?" must contain "Nova"; a failure is a KILL.
- Part (b), only if PASS: from W40, one default night vs one XCR night on the same store (disk copies): credit (Meter, adapters on vs off over the night's result), KL, fp, norm. KILL if KL(XCR night) > 0.6 x KL(default night), or credit(XCR night) < 0.8 x credit(default night).
  (KL after the XCR night must be at most 0.6 x the default's; this is the design's bar and is applied as written.)
- Time guard 40 min; spend: local 3090, no AWS.
Caveat stated now: one trunk, one seed; credit is on trained text (not question-form recall); fp is a next-token-mass proxy.

## 2. Result (numbers from `_scratch_mn/xcr_step0.json` + `.log`; host dant123-wk, RTX 3090, run on commit 0e9087820 per the JSON stamp; adapters sha 62c40bca, life sha 6c81ea62; 858 s, no AWS)
Three fresh nights from zero adapters, 480 steps each, 68/67/67 non-permanent episodes + 3 permanent, norms 119.4 / 129.0 / 121.3.
- overall rho = 0.369 (independent changes give 1/3 = 0.333), overall rho~ = 0.053; d_sq-weighted mean of per-key rho~ 0.053; per-layer rho~ 0.022 to 0.085; best single (layer, proj) rho 0.398, rho~ 0.098.
- phi = 0.021 (share of W40's norm^2 in the common output subspace).
- Pre-kill 1 (rho~ < 0.25) and pre-kill 2 (phi < 0.30) both fire. By the bar written above: STOP, no variant was read, no behaviour, no part (b), no day-14 life.
Verdict: KILL of the partition: what disjoint-content nights write is almost entirely content-specific (rho within 0.04 of the independence value) and W40 carries 2% of its energy in the little that is common. This is a verdict on this method (rank-8 output-side common mode of disjoint-third nights from zero adapters), as the A24 and A28 priors warned. The operator (cycles inside one night, continuing from non-zero adapters) was NOT measured: Step 0(a) measured the fresh-night partition only, and part (b) was gated behind it. Caveat: one trunk, one seed; "habit" that is written alike regardless of content could still live in input-dependent form (e.g. the frame predicts the newest value), which a common-mode-of-deltas read cannot see.
