# Broken replies: onset, component, turn type, form, norm/KL, switches (12-29, CPU only, no GPU)

Definitions are fixed in `PLAN.md` (addendum 12-29, commit 3ca2f790d, written before these cuts). Numbers come from `analysis.json`, made by
`analyze.py` from `table.parquet`. Section 4 also needs the side file `build.py` writes with `BR_SIDE=` (reply text and judge notes, kept out of the repo).
CIs are 95%. Rates use Wilson intervals. Differences use a cluster bootstrap over (life, qid), 2000 reps, paired by item.
"broken" is the judge flag (`_scratch_uu/SPEC.md`: not a coherent turn, word salad, speaking as Dan, or empty). Lived judged data covers seeds 42
and 102 only, dev lives 03/04/05. These are descriptive reads, not a six-seed claim.
Rebuild note: the rebuild for the side file picked up 9 more rows from the in-progress d1s `L-dev-04_on_s101` life (30243 rows). That file is partial and left out of every cut here.
The judged rows are unchanged.

## Headline
1. **Every adapters-on arm breaks, from the first checkpoint on.** Pooled lived arms on the same 1045 items: hippocampus-off (adapters only) 0.849
   [0.809, 0.888], intact 0.604 [0.529, 0.679], consolidated-off (adapters off) 0.350 [0.295, 0.409], both-off 0.374 [0.318, 0.434].
   Adapters add +0.475 [0.41, 0.54] with the hippocampus off and +0.254 [0.20, 0.32] with it on.
2. **The hippocampus "protects" only where it fetches.** Post hoc check, not in the plan. On intact items that fetched nothing (n=342), the intact reply is
   byte-identical to hippocampus-off on 99.5% of items, and broken is 0.819 in both arms. On items that fetched a lived episode (n=523), intact is 0.361
   against hippocampus-off 0.834 (-0.472 [-0.56, -0.38]). Under the default stack a lived winner is spoken with the slept adapters at expression gain 0.5.
   In the 40-day lives, every stack-on intact standard row took a lived winner at gain 0.5 (340/340), and turning the stack off removes the benefit (item 6).
   So the protection is half-gain adapters plus reinstated text. These files cannot separate the two.
3. **The base cortex in a lived probe session is also broken about a third of the time** (both-off 0.374). The same g1l-1.5B base in the
   probe-only harness, with facts in context, is broken 0.188 [0.166, 0.212]. Of the base cortex's broken replies, 34% are empty after
   `<think>` stripping (think-only: 15% of all both-off replies, 97% of those judged broken) and 23% are stock repeats.
4. **Answer to "slept adapters, hippocampus reinstatement or base cortex?"** The largest share is the slept adapters at full gain. Reinstatement on
   its own does not add breakage: consolidated-off minus both-off is -0.024 [-0.049, -0.002]. The base cortex supplies a floor of about 0.2 to 0.37,
   which is mostly `<think>` empties and repeats.

## 1. Onset (by checkpoint and nights slept)
Nights slept: cp7 = 6 nights, cp14 = 11 to 13, cp25 = 21, cp40 = 29 (L-dev-04). The `night` column is the day label of the last night, not a count.
- Judged, condition D (default, seeds 42/102, 3 lives, 90 items per cell):
  - hippocampus-off: 0.756 [0.65, 0.86] at cp7, 0.933 [0.88, 0.98] at cp14 (+0.178 [0.08, 0.29]).
  - intact: 0.533 to 0.567. consolidated-off: 0.289 to 0.256. both-off: 0.333 to 0.344.
  - Adapter contrast with the hippocampus off: +0.422 [0.26, 0.57] at cp7 and +0.589 [0.44, 0.73] at cp14.
- **Onset by the plan's rule is at or before cp7 (6 nights), the first checkpoint that exists.** No probe exists before day 7.
  R, R2, RG and Daws show the same pattern: hippocampus-off rises from cp7 to cp14 by +0.07 to +0.27.
- UU baseline, L-dev-04 s42, judged to cp40 (n = 57/58 at cp7/14, 15 at cp25/40):
  - hippocampus-off 0.737 / 0.948 / 0.933 / 1.000.
  - intact 0.526 / 0.500 / 0.533 / 0.600.
  - consolidated-off 0.25 / 0.19 / 0 / 0.
  The adapters-only arm saturates by night 11. Intact stays flat at about 0.5 to 0.6.
- 40-day lives (d1b + d1s, 4 seeds x stack on/off, standard questions), judge-free proxy:
  - intact 0.143 / 0.197 / 0.332 at cp14/25/40.
  - hippocampus-off 0.196 / 0.283 / 0.398.
  - consolidated-off 0.17 / 0.16 / 0.16. both-off 0.29 / 0.26 / 0.28.
  - Proxy adapter contrast (intact - consolidated-off): -0.03, +0.04, +0.173 [0.12, 0.23]. By proxy the onset is cp40 (29 nights).
  - Caveat: the proxy is blind to the adapter's form of breakage. On hippocampus-off rows P(judge broken | proxy 0) = 0.763. The proxy dates the
    late growth of stock and user-voice lines, not the onset.
- In-life turns (intact, carried state; 1840 turns): proxy 0.71 (days 1-7) falls to 0.52 (days 36-42). User-voice is flat at 0.16 to 0.26 and words
  11 to 12. There is no in-life collapse. Most of the lived proxy is the stock rule, which is over-inclusive on a 230-reply pass (stock 0.48).

## 2. Component (paired, same items in all 4 arms, n=1045 per arm)
| contrast | pooled | D | R | R2 | UU baseline |
|---|---|---|---|---|---|
| adapters, hippocampus on (intact - consolidated-off) | +0.254 [0.20, 0.32] | +0.278 | +0.328 | +0.322 | +0.352 |
| adapters, hippocampus off (hippocampus-off - both-off) | +0.475 [0.41, 0.54] | +0.506 | +0.617 | +0.533 | +0.655 |
| hippocampus, adapters on (intact - hippocampus-off) | -0.245 [-0.32, -0.17] | -0.294 | -0.311 | -0.256 | -0.345 |
| hippocampus, adapters off (consolidated-off - both-off) | -0.024 [-0.05, -0.00] | -0.067 | -0.022 | -0.044 | -0.041 |
Every per-condition CI on the first three rows excludes 0. The carried-state arms are the exception: RC and DC are broken 0.73 to 1.0 in every arm (item 6).
- Base cortex floor (both-off) by turn kind: lived UU 0.446, control 0.250, cued 0.346.
  The probe-only g1l base, with facts in context: UU 0.182, control 0.201, cued 0.185.
- 40-day lives at cp40 (proxy): intact - consolidated-off +0.173 [0.12, 0.23], hippocampus-off - both-off +0.118 [0.04, 0.19], same direction.

## 3. Turn type
- Judged, the 4 lived arms pooled: UU 0.630, cued 0.583, control 0.354. UU - control +0.275 [0.24, 0.32]. Open, unasked turns that invite the
  brain's knowledge break far more often than control chit-chat, and the gap holds in every arm.
  - intact: UU 0.699 vs control 0.281.
  - hippocampus-off: 0.901 vs 0.674.
  - both-off: 0.446 vs 0.250.
- Probe-only harness, all models: UU 0.185, control 0.144, cued 0.162.
- Standard questions have no judge. Compared on the same file x arm x cp cells, the standard proxy (intact 0.254, hippocampus-off 0.330,
  consolidated-off 0.301, both-off 0.312) sits between the control proxy and the UU proxy. With p1 = 0.853 and p0 = 0.399 from the lived judged rows, the plan's
  model-based estimate is about 0.51 to 0.55 in every arm. That estimate is uninformative, because the arms' p0 differ from 0.16 to 0.76.
  Verdict: standard questions are broken at least as often as control turns (lower bound from the proxy). Their level relative to UU cannot be told
  without a judge.

## 4. Form (judged broken rows, exclusive classes, PLAN priority)
| set (n broken) | truncated | other | user-voice | empty / think-only | stock | short |
|---|---|---|---|---|---|---|
| all (3747) | 0.290 | 0.259 | 0.212 | 0.121 | 0.108 | 0.009 |
| lived intact (770) | 0.299 | 0.257 | 0.268 | 0.019 | 0.144 | 0.013 |
| lived hippocampus-off (956) | 0.282 | 0.279 | 0.312 | 0.012 | 0.105 | 0.010 |
| lived consolidated-off (366) | 0.137 | 0.178 | 0.117 | 0.328 | 0.238 | 0.003 |
| lived both-off (391) | 0.153 | 0.169 | 0.105 | 0.343 | 0.228 | 0.003 |
| probe-only (844) | 0.368 | 0.314 | 0.105 | 0.206 | 0.000 | 0.006 |
- Truncation (no end punctuation, 3+ words) marks breakage: 47% of broken rows end this way against 3% of non-broken.
  On hippocampus-off, 24% of non-broken rows are truncated too. The adapters cut turns mid-sentence.
- Starting in the first person separates the adapter arm: hippocampus-off broken 0.337 vs non-broken 0.084. In the other arms the gap is small (0.13 to 0.29 vs 0.19 to 0.21).
  The user-voice regex also catches assistant lines such as "I see..." (precision 0.59), so the 0.21 to 0.31 user-voice share is approximate.
- Adapter arms break as user-voice and truncated fragments. Adapters-off arms break as empties (think-only) and stock repeats.
- Judge notes are mostly a quote plus "broken/garbled". The keyword classes: salad 0.44 (lived 0.52), empty 0.12, off-topic 0.08, truncation 0.04, voice 0.035,
  none 0.37. Judges did not label the voice. The voice reading comes from the text features above.

## 5. Adapter norm and KL
- Only one recorded point: L-dev-04 s42, night 29 (`_scratch_mn/DIAGNOSIS.md` s6). Norm 979, held-out KL 2.71, first person 28/50 (adapters only).
  The same adapters scaled x0.5 give norm 490, KL 0.97, first person 16. At x0.25: norm 245, KL 0.45, first person 12. One fresh night: norm 138, KL 0.35, first person 10.
  No adapters: first person 9. Recall held at x0.5 (R 6 vs 4).
  That is a dose-response between gain and damage on one life. It is the same lever as the gain 0.5 in item 2.
- No kept life has a `night_log`, so there is no per-night norm or held-out KL.
- Per-night keep loss (3-text anchor) is flat: 0.021 (nights 1-7), 0.022, 0.020, 0.025 (nights 22-29). It does not track damage.
- Run x cp Spearman of judged intact broken: vs keep loss 0.37 [0.15, 0.56], vs replay loss 0.25 [0.04, 0.45], vs nights 0.10 [-0.12, 0.30] (n=80).
  This is confounded by condition (the carried-state runs).
- LP proxy vs keep loss: about 0 in every arm.

## 6. Switches (within-bundle paired, all arms pooled unless stated)
| switch | diff in broken | 95% CI |
|---|---|---|
| reader v1 vs D (d3b) | -0.088 | [-0.137, -0.036] |
| reader v2 vs D (cs) | -0.092 | [-0.148, -0.037] |
| carried state, reader (RC vs R2) | +0.400 | [0.319, 0.479] |
| carried state, default (DC vs D) | +0.475 | [0.408, 0.544] |
| morning gist, reader (RG vs R2) | +0.164 | [0.084, 0.244] |
| morning gist, default (DG vs D) | +0.147 | [0.072, 0.225] |
| reminding natural (RN vs R2) | +0.022 | [0.005, 0.045] |
| reminding oracle (RO vs R2, intact) | +0.044 | [-0.023, 0.124] |
| reminding, default (DN vs D) | +0.011 | [-0.110, 0.129] |
| AWS device (Daws vs D) | -0.036 | [-0.089, 0.020] |
| flip #1 stack on vs off, intact, cp40, proxy (4 seeds) | -0.305 | [-0.375, -0.235] |
- The reader's cut is mostly in the adapters-off arms (R vs D: both-off -0.15, consolidated-off -0.11, intact -0.06 [-0.14, 0.02]). It improves the base
  read, not the adapter damage.
- Stack on vs off, per seed (intact, cp40, proxy): s42 0.20 vs 0.60, s43 0.14 vs 0.30, s44 0.20 vs 0.52, s100 0.18 vs 0.52.
  hippocampus-off is -0.055 [-0.14, 0.03]. both-off is identical (0.000, a parity check).
- Probe-only harness (vs g1l-1.5B base):
  - g1l readers cut broken by 0.06 to 0.17 (9 of 11 contrasts have CI < 0; the other 2 are -0.061 with CI upper bound +0.003).
  - g1n release raises it: base +0.14 to +0.48. Only 20% of the g1n/7.2B broken rows are think-only (436 rows).
  - 7.2B (g1n) +0.368 [0.24, 0.49]. 2.9B (g1l) -0.04 to -0.06, n.s.

## What this says (reading, not a result)
- The broken-reply defect is mainly the slept adapters speaking at full gain. It is present by night 6. The one lever that already lowers it is the
  0.5 expression gain, and that gain reaches only fetched replies.
- The cheapest test is an always-on lower expression gain, or a norm bound (`DIAGNOSIS.md`: x0.5 kept recall). Run it with a judge on the UU, control and standard
  probes, on six seeds.
- Two smaller, separate floors:
  - Base-cortex `<think>` empties: a no-think decode, which is host decoding, so it needs a declared scaffold.
  - Stock repeats.
- Carried state and the morning gist make breakage much worse. Reminding does not change it.
- Gaps:
  - No standard-question judge.
  - No judged data after cp14 except 15 items of one life.
  - No per-night norm or KL.
  - Lived judged seeds are 42/102 only.
