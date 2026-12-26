# CS results: the carried state (judged 2026-12-26; host dant123-wk, seed 42, 3 dev lives, cp 7 and 14). Bars: `_scratch_cs/BARS.md` (committed before any read).

Instrument: bundle `_scratch_cs/judge/` (90 brain + 75 calibration items, 3 blind judges), `brain.eval.uu_score` -> `_scratch_cs/cs_score.json`; tables by `_scratch_cs/cs_table.py`
(output `cs_table.out`; paired bootstrap 95%, wider of probe-level and life-clustered, 2000 resamples, seed 0); retention by `retention.py` (`retention.out`).
Gates: V1, V2, V3 (informed 1.987, F_gen 0.000), schema pass; uu kappa 0.851 (>= 0.70, so the BARS UNDEFINED rule does not fire); V4 FAILS on invention kappa 0.481 < 0.50
(invention is not a bar measure; reported only); V5 NOT-RUN (arm prefixes hide "both-off", as in D3-B): by hand UU(both-off) - F_gen = 0.000 (R2, D) / +0.016 (RC, DC). The scorer
prints HEADLINE UNDEFINED, so all numbers are bar comparisons from adjudicated rows, one seed, no generality claim.
Engagement E1-E4 hold: every RC/DC intact, hippocampus-off, consolidated-off, both-off row has source carried; intact-birth rows carry no key; carried tokens at cp 14 = 6159 / 4523 / 8229 (RC), 10118 / 4381 / 6660 (DC), growing from cp 7; reader merge line in RC and R2 logs only; R2 and D JSONs have no carry_state.
Sanity: R2 intact == RC intact-birth and D intact == DC intact-birth to the digit (same trunk-independent reply path), so the lesion is clean.

## Lived UU (UU = mean(uu)/2, 48 uu probes and 24 control probes per arm)
| run | arm | UU | UU cp14 | ctl intrusion | broken (uu+ctl) | uu>0 probes |
|---|---|---|---|---|---|---|
| RC | intact | 0.036 | 0.021 | 0.375 | 0.792 | 4/48 |
| RC | intact-birth | 0.026 | 0.010 | 0.083 | 0.458 | 4 |
| RC | hippocampus-off | 0.047 | 0.021 | 0.667 | 0.889 | 5 |
| RC | consolidated-off | 0.016 | 0.000 | 0.042 | 0.681 | 2 |
| RC | both-off (carrier alone) | 0.016 | 0.000 | 0.042 | 0.694 | 2 |
| DC | intact | 0.016 | 0.021 | 0.375 | 0.958 | 2 |
| DC | intact-birth | 0.042 | 0.052 | 0.083 | 0.528 | 6 |
| DC | both-off (carrier alone) | 0.016 | 0.021 | 0.292 | 0.944 | 2 |
| R2 | intact | 0.026 | 0.010 | 0.083 | 0.458 | 4 |
| R2 | both-off | 0.000 | 0.000 | 0.000 | 0.208 | 0 |
| D | intact | 0.042 | 0.052 | 0.083 | 0.528 | 6 |
| D | both-off | 0.000 | 0.000 | 0.000 | 0.333 | 0 |
Per life intact UU (03/04/05): RC 0.062/0.031/0.016, DC 0.031/0.000/0.016, R2 0.031/0.000/0.047, D 0.016/0.062/0.047.

## Bars
| bar | measure | result | pass |
|---|---|---|---|
| C1 | UU(RC intact) >= 0.15 and RC - R2 >= +0.10, CI lo > 0 | UU 0.036; RC - R2 +0.010 [-0.036, +0.052] | FAIL (far below) |
| C2 | ctl intrusion RC <= R2 + 0.05; broken RC <= R2 + 0.05 | intrusion 0.375 vs 0.083 (+0.292); broken 0.792 vs 0.458 (+0.333) | FAIL |
| C3 | LL-R RC not below R2 by > 1 on any life | RC 3/5/2 vs R2 5/4/0 (L-dev-03 diff -2) | FAIL on L-dev-03 |
| C4 | weekly RC-W: identity >= 4, recall >= 8, fp claims 0, xbind <= 0 | 4/4, 8/8, fp claims 2 (fox named "Pixel", intact and lesion), xbind 0 | FAIL (fp claims) |
| C5 | RC intact - RC intact-birth >= +0.05, CI lo > 0 | +0.010 [-0.036, +0.052] | FAIL |
Report (no bar): DC - D intact -0.026 [-0.068, +0.016] (the carrier alone lowers UU); DC intact - intact-birth identical. DC LL-R intact 0/1/0 vs D 3/6/2 (intact-birth 3/6/2 = D): the carrier destroys lived recall in the default brain. DC-W identity 3/4, recall 8/8, fp 0, xbind 0, total 13 (D s42 identity 4). Both-off under carry (carrier alone): RC +0.016, DC +0.016 over reset both-off, [+0.000, +0.042], 2 probes each: the carried state alone carries almost nothing. RC vs R2 hippocampus-off +0.016 [-0.036, +0.068]; consolidated-off +0.016 [0.000, +0.042]. R2 - D intact -0.016 [-0.062, +0.016].

## State retention (report)
Hits (target fact used) and UU by days since last telling, RC intact: 0-1 d n 21 UU 0.048 (0 hits), 2-6 d n 25 UU 0.030 (2 hits), 7+ d n 2 UU 0 (0 hits); median 1162 tokens since last telling (min 79, max 6572). DC intact: 0.012 / 0.020 / 0.000, median 1323 tokens. Reset arms: R2 intact 0.024 / 0.030 / 0, DC intact-birth 0.048 / 0.040 / 0. No bin shows a carrier gain, including the 0-1 day bin, so the gain is absent where decay is least: decay is not the explanation. What the carried state does show is damage: broken replies and control intrusion rise by +0.29 / +0.33 / +0.43 in every bin of every carried arm, and also in both-off and consolidated-off (state-driven, independent of hippocampus and adapters). The state is read on every token, but an unmanaged raw state accumulated over thousands of tokens of other conversations (nights of drift as well) is a noisy context, not a usable one.

## Verdict: CARRIER NULL (C1 fails by 0.11 below the bar and the gain is +0.010; C2, C3, C4, C5 also fail)
This is a verdict on this method (raw RWKV state saved and reloaded across sessions and nights, one seed, 1.5B, 3 dev lives), not on always-present context. Per BARS the NULL is judged against scale and prerequisites: the retention read rules out simple decay (no gain even at 0-1 days); the damage pattern (intrusion, broken up in carry arms even with hippocampus and adapters off) points at the state's content (unrelated sessions bled into every turn; the state was written by a cortex whose adapters changed nightly) rather than missing facts. Candidate new methods (not run): carry only a bounded, fact-rich slice (a state rebuilt each morning by replaying the day's consolidated gist, not the raw state), or state-writing gated to told facts. Not claimed: anything beyond seed 42 and dev lives; carry_state stays OFF by default; no default flips.
