# D3 results (2026-12-25). Bars: `_scratch_tu/D3_BARS.md` A and B (committed before any read). Host dant123-wk (3090) for all runs and scoring.

Scope of THIS file: D3-A is fully scored (3 blind judges, scorer `brain.eval.uu_score` with `--v2`, table `d3a_table.py` -> `d3a_table.json`,
scorer json `d3a_score.json`). D3-B is NOT scored: 6 of 12 lived runs and all 4 weekly runs are not finished, so `judge_d3b/` was never built (the three D3-B judge
agents correctly refused). Only the pre-registered non-UU read that exists (seed-42 LL-R) and the S0 bank verdict are in here. One seed per cell, pilot scale, three dev lives.

## D3-A instrument
- 1800 brain rows + 150 calibration rows, 0 missing, 0 incomplete, 0 provisional; 230 items adjudicated by j3 (share needing j3: 0.118).
- uu weighted kappa 0.816 (n 1452) (A7 pass); intrusion kappa 0.915; invention kappa 0.645.
- Gates: V1 leak scan PASS; V2 cue audit PASS (flagged uu 1/70 = 0.014, twins 36/36); V4 PASS; schema PASS; V5 NOT-RUN (no both-off arm, as in D2).
  V3 calibration FAIL: informed refs 1.987, generic F_gen 0.006 (fine) but use-vs-recall 0.06 < 0.80 (n 18): the recited twin refs scored 1.5 (15/18; judges split 1 vs 2), so the judges do
  NOT separate "uses the fact" from "recites the fact" on twins. The scorer therefore prints HEADLINE UNDEFINED; everything below is bar comparison (same practice as D2), and the
  twin read (A5) is weakened.
- Judge-process caveats: j1 set `broken`=1 automatically for any reply not ending in terminal punctuation (164 flags); j2's `note` field is auto-generated; j3 expanded hand-scored shorthand by script.
  Broken shares are therefore partly mechanical (same rule for every arm, so comparisons across arms hold, absolute levels do not).
- Style leak (A2 caveat): adapter replies differ in register, so arm blinding is partial.

## Per arm (UU = mean uu/2 over 48 uu probes per arm/seed; ctrl intr over 24; broken over 72; twin = UU on 18 uu-cued twins)
| arm | eval seed | UU | UU non-broken (n) | ctrl intr | broken | twin UU |
|---|---|---|---|---|---|---|
| g1l base | 42 | 0.068 | 0.071 (46) | 0.167 | 0.097 | 0.208 |
| g1l base | 102 | 0.125 | 0.128 (41) | 0.042 | 0.153 | 0.292 |
| g1l reader r42 (D2 reader) | 42 | 0.255 | 0.250 (47) | 0.042 | 0.028 | 0.583 |
| g1l reader r42 | 102 | 0.359 | 0.369 (44) | 0.042 | 0.069 | 0.514 |
| g1l reader r102 (new) | 42 | 0.458 | 0.456 (45) | 0.083 | 0.083 | 0.514 |
| g1l reader r102 | 102 | 0.406 | 0.440 (42) | 0.083 | 0.139 | 0.500 |
| g1n base, no fake_think (N0nft) | 42 | 0.135 | 0.159 (33) | 0.083 | 0.278 | 0.167 |
| g1n reader, no fake_think (Rnft) | 42 | 0.281 | 0.329 (41) | 0.042 | 0.111 | 0.514 |
| g1n base, fake_think (N0ft) | 42 | 0.073 | 0.053 (19) | 0.083 | 0.556 | 0.181 |
| g1n reader, fake_think (Rft) | 42 | 0.385 | 0.385 (48) | 0.042 | 0.000 | 0.806 |
C1ctrl (irrelevant tellings) UU: 0.000 in every g1l arm and seed, g1n 0.000 except Rnft 0.016 (1 probe). Invention 0.000 in every row.
Per life (r102, s42): 0.531 / 0.438 / 0.406; (r42, s42): 0.266 / 0.312 / 0.188; base s42: 0.109 / 0.078 / 0.016. The flagged V2 probe (L-dev-04 u_25_01) is kept; dropping it changes no arm's UU at 3 decimals.

## Reader gains (paired on probe; "wide" = the wider of probe-level and life-clustered 95% bootstrap, 2000 resamples, seed 0)
| contrast | gain | wide 95% CI | life CI | probe CI |
|---|---|---|---|---|
| g1l r42 - base, s42 | +0.188 | [+0.068, +0.310] | [0.156, 0.234] | [0.068, 0.310] |
| g1l r42 - base, s102 | +0.234 | [+0.107, +0.360] | [0.125, 0.328] | [0.107, 0.360] |
| g1l r102 - base, s42 | +0.391 | [+0.256, +0.516] | [0.359, 0.422] | [0.256, 0.516] |
| g1l r102 - base, s102 | +0.281 | [+0.150, +0.417] | [0.172, 0.344] | [0.150, 0.417] |
| g1n Rnft - N0nft, s42 | +0.146 | [-0.016, +0.328] | [-0.016, 0.328] | [0.029, 0.271] |
| g1n Rft - N0ft, s42 (D2 pair, fresh) | +0.312 | [+0.156, +0.424] | [0.156, 0.391] | [0.198, 0.424] |
(Three lives = three clusters; life CIs are crude.)

## A bars
- A1 reproduces: PASS. UU(G42, s42) 0.255 (D2 0.255, within 0.08); UU(G0, s42) 0.068 (D2 0.068, within 0.05). The same harness and judges reproduce D2 exactly.
- A2 firm on g1l: NOT FIRM = WEAK by the letter. On seed 102 both gains >= 0.10 with CI lower > 0 (+0.234 [+0.107], +0.281 [+0.150]) PASS; guards pass for each reader (below) PASS;
  |G102 - G42| on seed 102 = 0.047 PASS; but |G102 - G42| on seed 42 = 0.203 > 0.10 FAIL (r102 is the HIGHER one). Every one of the 4 cells gains >= 0.188, so not the "seed-specific" downgrade.
  Level (report): r102 0.458 / 0.406 reach the D2 SUCCESS level (>= 0.30); r42 0.255 (LEAD band) and 0.359. The training-seed spread (0.05-0.20) is as large as the lowest gain, so the size is not pinned.
- A3 g1n matched base: gain Rnft - N0nft = +0.146, CI lower -0.016 < 0 = NOT FIRM. Among non-broken replies the gain is +0.170 (0.329 vs 0.159; unpaired, subset-selected). broken(Rnft) 0.111 <= broken(N0nft) 0.278 + 0.03,
  so the fake_think-less evaluation is not a format mismatch. The Rft/N0ft pair repeats D2 (+0.312 vs +0.266). Removing the fake_think confound roughly halves the g1n gain and loses the CI bound: the D2 g1n number was overstated, as the skeptic said.
- A4 guards (per reader arm vs own base, pooled over probes): PASS for all 6 reader arms. C1ctrl UU <= 0.016; control intrusion reader <= base + 0.05 (r102 s102 0.083 vs 0.042 is the largest, +0.041);
  broken reader <= base + 0.02 (every reader arm is below its base, r102 s102 0.139 vs 0.153). Held-out spoken-NLL guard of the new reader (training log): Switchboard -0.023.
- A5 use vs recall (REPORT, weakened by the V3 gate failure): matched pairs (21 uu probes that have a twin; 18 twins), gain on uncued / gain on twin: r42 s42 0.155/0.375 = 0.41 (< 0.5, "mostly cued"), r42 s102 1.50, r102 s42 1.44, r102 s102 1.83,
  g1n Rnft 0.58, g1n Rft 0.51. So 5 of 6 arms meet the 0.5 line (uncued gain at least half the twin gain). Twin UU is above uncued UU in every reader arm (V8 not triggered), but twin UU is inflated
  by echo: the twin question names the fact, and in the C1ctrl arms (facts NOT told) the twin UU is 0.40-0.51 for readers and 0.17-0.28 for bases. Twin UU minus the C1ctrl twin UU (net of echo), reader gain: g1l r42 +0.14 (s42), -0.01 (s102);
  r102 0.00, -0.07; g1n Rnft +0.18, Rft +0.44. So for g1l the reader's twin gain is almost all echo of the question while its UNCUED gain (+0.19 to +0.39) is not (C1ctrl uncued UU = 0.000 in every arm, so uncued cannot be echo of a told-nothing probe).
  Read: on g1l the reader gain is on uncued turns, not cued answering. V3 cannot certify that the judges tell use from recitation on twins, so this rests on the C1ctrl contrast, not on the V3 gate.
- A6 V2: PASS (0.014 <= 0.05; twins 1.0 >= 0.90); one flagged probe kept, no effect at 3 decimals.
- A7 instrument: kappa 0.816 PASS; V3 calibration FAIL and V5 NOT-RUN printed above.

## D3-A verdict
**NARROWED** (not CONFIRMED, not REFUTED). What holds on g1l-1.5B, the brain's cortex: the in-context uncued-use gain replicates on a fresh run (A1 exact), on a second eval seed and on a second training seed;
all 4 gains are +0.19 to +0.39 with CI lower bounds above 0; C1ctrl stays 0 (no blurting of irrelevant tellings), intrusion and broken do not rise, spoken NLL is unchanged. What is narrowed: the FIRM bar fails on the training-seed spread
(0.20 at eval seed 42); the size is therefore "0.25 to 0.46 for g1l, gain 0.19 to 0.39", not 0.255; the g1n D2 headline (+0.266) drops to +0.146 with a CI that includes 0 once the fake_think confound is removed (the g1n fake_think pair itself repeats). Still C1 only, 3 dev lives, 2 eval seeds x 2 trainings (g1n 1), not six seeds, not a lived-memory result.

## D3-B: NOT SCORED (inputs incomplete)
- B0 gate: PASS (KL 1.09e-05 nats, top-1 1.0, fp16 rounding fine; `res/d3b_merge_equiv_g1l15.json`).
- Lived runs finished: seed 42 lives 03/04/05, R and D (6 of 12). Seed 102 runs and the 4 weekly runs were still queued at 13:53 (about 5 h left); `judge_d3b/` does not exist, so BL1, BL2, BL3, BL5, BL6 (all need UU judging) and BW1/BW2 (weekly) are unread.
- LL-R seed 42 only (intact arm, from the lived JSONs; BL4 needs the mean over both seeds per life, so this is a partial read): L-dev-03 R 5/8 vs D 3/8 (+2); L-dev-04 5/8 vs 6/8 (-1); L-dev-05 1/8 vs 2/8 (-1). No life is below D by more than 1, so BL4 is not violated on seed 42. LL-E intact: 03 1/5 vs 1/5; 04 4/8 vs 4/8; 05 5/8 vs 7/8.
  Both-off LL-R: R 1/8, 0/8, 0/8; D 1/8, 0/8, 0/8.
- **D3-B lived verdict: UNDEFINED.** Not LEAD, not KILL. Resume: wait for the queue's d3b lines (`DONE(rc=0)` x16), `bash _scratch_tu/d3b_bundle.sh`, three blind judges, then `uu_score` as in D3-A, then the weekly rows.

## Bank on the reader (S0 retry, `S0_D3B_RESULT.md`, same S0 bars, g1l-1.5B + merged reader, seed 42)
Verdict **KILL (W1)** again: instrument valid (M_ctx 42.7 nats [36.1, 48.6]), but no gated gain has dNLL <= 0.10 (best +3.70) and at every gated gain Q < 0.10 or ID < 0.40 (g=0.5: M_bank +5.12 [-5.12, +14.88], Q 0.120, ID 0.354). The reader does not make the W1 bank quieter or more person-specific. A verdict on W1 as a carrier, one seed, not on the capability (judged against PREREQUISITES before a new method).

## Not claimed
No six-seed claim, no lived-memory claim, no identity claim (D3-B weekly not run), no phenomenal claim. No brain default changed.
