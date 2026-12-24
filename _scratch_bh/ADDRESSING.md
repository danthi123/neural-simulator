# Round 3 (2026-12-24): is the cross-window failure addressing, read-path gradient, or value content?

Status EXPLORE, no prereg, bars in SPEC.md untouched. All numbers are read from `results_r3/addr_*.json` (script `addressing.py`,
run script `runs/r3_addr.sh`, logs `logs/r3_*.log`). Seed 42, curriculum C1, main battery life (32 rows, 128 told items per gap, all alive in the ring
for g 2/16/128; g=384 slots are overwritten by the 16384-slot FIFO ring (256 windows), so g=384 is not measurable and the battery's hit_at_m over g>=2
includes recycled slots: a small bias toward 0).

## What ran
- A0 C1 retrained to 8M tokens with the 8M state saved (`states/r3_A0_s42_8M.pt`; battery g0 0.977, matches round 2 at 8M).
- A1 C1 retrained to 8M with states at 4M and 8M (`r3_A1_s42_4M/8M.pt`). Reproduction vs round 2: 8M recall g0 0.969 = 0.969, hit_at_m_16 0.008 vs 0.016;
  4M is NOT bitwise (g0 0.422 vs 0.062; hit_at_m_16 0.242 vs 0.281), the 4M binding onset is seed-noisy. The 16M state is the round-2 file.
- A0 has no interface, so the A1 interface (Wq, R) was attached at its random init to the A0-8M cortex (codes = random projection of the layer-3 state).
- Per told item at the query read position: top-32 code of the query vs the code STORED at the told slot (what was written), set overlap |a&b|/32, soft overlap o
  (what beta multiplies), rank of the told slot among all visible slots (o plus the tiebreak), chance = mean over all visible slots of the same row;
  attention on NULL and on the told slot; ridge probe (5-fold CV) of the stored value vector -> told value; oracle read (told slot forced into the m=8 read set at the query, diagnostic only).
- Code: `plugins/hctx.py` gets `_oracle` (default None, byte-identical off; `test_bh.py` 20/20 pass under cpusim).

## Numbers (set overlap tell-vs-query / chance, rank median of ~16384 visible, hit = rank<=8, chance 0.0005)
| state | g | overlap told | overlap chance | rank median | rank<=8 | rank<=64 | attn NULL | attn on told slot (if in set) | acc normal | acc oracle slot |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 8M (random Wq) | 2/16/128 | 0.073/0.074/0.082 | 0.072/0.073/0.072 | 8663/9041/7307 | 0/0.008/0.008 | 0.016/0.023/0.023 | 0.005 | n/a | 0.047/0.039/0.055 | n/a (Or=0) |
| A1 4M | 2 | 0.315 | 0.031 | 19.5 | 0.219 | 0.734 | 0.978 | 0.0014 | 0.078 | 0.078 |
| A1 4M | 16 | 0.305 | 0.033 | 22 | 0.227 | 0.695 | 0.974 | 0.0014 | 0.031 | 0.031 |
| A1 4M | 128 | 0.288 | 0.034 | 24 | 0.211 | 0.688 | 0.971 | 0.0010 | 0.031 | 0.031 |
| A1 8M | 2 | 0.094 | 0.058 | 4443 | 0.016 | 0.070 | 0.996 | 0.0001 | 0.047 | 0.047 |
| A1 8M | 16 | 0.088 | 0.057 | 3392 | 0.000 | 0.039 | 0.995 | 0.0000 | 0.031 | 0.031 |
| A1 8M | 128 | 0.089 | 0.058 | 3665 | 0.000 | 0.000 | 0.996 | n/a | 0.047 | 0.047 |
| A1 16M | 2 | 0.167 | 0.068 | 1126 | 0.055 | 0.203 | 0.988 | 0.0011 | 0.000 | 0.000 |
| A1 16M | 16 | 0.154 | 0.072 | 1071 | 0.047 | 0.172 | 0.987 | 0.0004 | 0.000 | 0.000 |
| A1 16M | 128 | 0.142 | 0.069 | 2086 | 0.023 | 0.141 | 0.987 | 0.0000 | 0.016 | 0.016 |
Value probe (stored value vector of the told slot -> told value, chance 0.05): A0-8M 0.37, A1 4M 0.45, 8M 0.39, 16M 0.72 (ridge, n=420; a weak linear probe, a floor).
Oracle pass: forcing the told slot into the read set leaves accuracy and p(gold) unchanged at every checkpoint (4M 0.078/0.031/0.031 both ways; 16M identical), the told slot gets
attention 0.0000-0.0006 and NULL keeps 0.97-0.996 of the mass. Total cost: about 6 min of GPU.

## Reading
1. Addressing was NOT the failure at 4M. The learned Wq made tell and query codes overlap 0.29-0.31 against a 0.03 chance, the told slot ranked ~20th of 16384 (rank<=64 for 69-73%),
   at all gaps up to 128. The addressing wall of the 2026-05-31 DG record did not appear at 4M. The cortex never read it: NULL held 0.97-0.98 of attention at 4M and the told slot got 0.001.
2. Addressing then degrades: overlap 0.31 -> 0.09 (8M, rank median 3400-4400, hit ~0) -> 0.15 (16M, rank ~1100-2100). The chance overlap doubles (0.03 -> 0.06-0.07): the code
   concentrates on popular units. This is a second defect that follows the loss of read-path use (nothing in the objective keeps the told key near the query key once the read does not pay).
3. Forced-slot (oracle) read changes nothing, so the read path ignores the content even when the slot is in the set. The A0-8M random-interface control shows the layer-3 state
   alone does not address (overlap = chance): the interface training did the 4M addressing work, so the failure is not "the cortex state has no name information in it".
4. Value content: the stored vector is the layer-3 state of the value token itself and a linear probe reads the told value above chance (0.37-0.72 vs 0.05) at every state.
   Not the limit, though the probe is weak and does not show the read path can decode it.

## Ranked cause
1. READ-PATH GRADIENT (dominant, present from 4M): NULL absorbs 0.97-0.996 of attention, the told slot gets <=0.0014 even when addressed and even when forced. The cortex learned to answer
   in-context at gap 0-1 (A0 binds at 4-8M) and the store read is used for wiki NLL (empty +0.117, shuffled +0.250), so nothing pushes the read toward told facts;
   the weight mask covers gap<=1 only, and gap 2-8 told queries are 15% of infancy queries.
2. ADDRESSING DEGRADES after 4M (secondary, a consequence): overlap 0.31 -> 0.09 -> 0.15, chance overlap x2.
3. VALUE CONTENT: ruled out as the first limit (probe 0.37-0.72 vs 0.05); not fully excluded.
Not tested here (no claim): that a read trained with the told slot in the set (teacher-forced inclusion for gap>=2 queries in infancy, a scaffold to declare in `brain/SCAFFOLDS.md`)
would learn to use it. The inference-time oracle failing does not answer that, because the Vr/Kr/Or path has never received a told-fact gradient.

## Verdict: KEEP, one more step only (hard limit: end of 12-25, then KILL with what is banked)
Why: the addressing wall is not the limit at 4M (the cheapest hypothesis, killed by measurement), and a specific, testable cause is named (read-path never rewarded for the told slot).
New limit: ONE A1 run (s42, 8M tokens, ~6 min) with a teacher-side scaffold: for told queries with gap 2-8 in infancy, force the told slot into the read set during training only
(`_oracle` already supports it) and weight the answer; success = recall_acc_16 >= 0.30 at 8M WITHOUT the forcing at evaluation, and told-slot attention > 0.05 with NULL < 0.8.
If that fails, KILL BH: banked = C1 curriculum (in-context binding at 4-8M), the harness and battery, A0/A1/A4 negatives at 16M, this addressing decomposition (addressing fine at 4M,
read path never used, addressing then decays), and the 8M/4M states.
