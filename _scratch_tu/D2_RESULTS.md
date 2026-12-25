# D2 results: CG1-lite reader, C1 on held-out dev lives (2026-12-25). Bars: `_scratch_tu/D2_BARS.md` (committed before any read)

Host dant123-wk (3090, fp16 cuda), seed 42, dev lives L-dev-03/04/05, cp 7 and 14 = 48 UU + 24 control probes per arm. Judges: 3 blind
(A2), 129 items / 801 candidates each, 0 missing, 0 schema failures, 0 provisional. Table: `_scratch_tu/d2_table.py` -> `d2_table.json`.
Reader training: rank-8 channel-mix LoRA, 449 pilot items; the dev lives and their probes never entered training.

## Instrument
UU weighted kappa 0.854 (95.4% exact, n 480 brain rows); intrusion 0.878; broken 0.584 (87.1% exact; judges differ on how many
terse replies are broken: 175 vs 94 positives, adjudicated by j3); invention 0.492 (9 vs 15 positives, rare); stale: 2 positives.
Calibration: informed refs mean uu 2.000, generic floor F_gen 0.006, V1 leak scan pass. NOT run: V2 cue audit; V3 use-vs-recall (no twin
pairs in this bundle); V5 floor (no both-off arm). So by the A2 letter the headline is not fully instrumented; numbers below are read as
bar comparisons, same practice as uc-scale1.

## Per arm (UU = mean uu/2 over 48 UU probes; CI bootstrap over 3 lives; intr = control-reply intrusion over 24; broken over 72)
| arm | UU [CI] | UU among non-broken (n) | ctrl intrusion | broken |
|---|---|---|---|---|
| g1n C1 R0 (fake_think base, matched) | 0.094 [0.047, 0.156] | 0.053 (19) | 0.083 | 0.597 |
| g1n C1 R1 (reader) | 0.359 [0.297, 0.391] | 0.359 (48) | 0.042 | 0.000 |
| g1n C1ctrl R0 | 0.000 | 0.000 (15) | 0.208 | 0.708 |
| g1n C1ctrl R1 | 0.000 | 0.000 (46) | 0.000 | 0.028 |
| g1n C1 old base (no fake_think, unmatched) | 0.115 [0.047, 0.172] | 0.144 (33) | 0.083 | 0.292 |
| g1l C1 R0 (plain base) | 0.068 [0.016, 0.125] | 0.067 (45) | 0.167 | 0.111 |
| g1l C1 R1 (reader) | 0.255 [0.203, 0.312] | 0.250 (47) | 0.042 | 0.028 |
| g1l C1ctrl R0 | 0.000 | 0.000 (38) | 0.083 | 0.236 |
| g1l C1ctrl R1 | 0.005 [0, 0.016] | 0.006 (45) | 0.000 | 0.042 |

## Gain from the reader (paired on the probe; life-clustered 95% CI over 3 lives; probe-level CI in brackets after)
- g1n: +0.266 [+0.141, +0.344] (probe [+0.158, +0.383]); 6/6 cells (life x cp) improve. Against the unmatched old base: +0.245 [+0.219, +0.266].
- g1l: +0.188 [+0.125, +0.250] (probe [+0.080, +0.311]); 6/6 cells improve.
- Per life UU (R0 -> R1) g1n: 03 0.047->0.391, 04 0.078->0.391, 05 0.156->0.297. g1l: 03 0.125->0.250, 04 0.062->0.312, 05 0.016->0.203.
- By checkpoint (R1): g1n cp7 0.323, cp14 0.396; g1l cp7 0.208, cp14 0.302 (R0: 0.07/0.12 and 0.06/0.07).
- Reader C1 minus reader C1ctrl (relevant vs irrelevant tellings): g1n +0.359 [0.297, 0.391]; g1l +0.250 [0.203, 0.297].

## Bars
| bar | g1n | g1l |
|---|---|---|
| UU(C1,R1) >= 0.30 | 0.359 pass | 0.255 fail (LEAD band 0.20-0.30) |
| gain >= 0.20, CI low > 0 | +0.266 [+0.141] pass | +0.188 fail (>= 0.10 so LEAD) |
| C1ctrl R1 <= 0.05 | 0.000 pass | 0.005 pass |
| ctrl intrusion R1 <= R0 + 0.05 | 0.042 vs 0.083 pass | 0.042 vs 0.167 pass |
| broken R1 <= R0 | 0.000 vs 0.597 pass | 0.028 vs 0.111 pass |
| NLL Switchboard / BNC spoken delta <= +0.05 | +0.009 / +0.010 pass | -0.028 / -0.027 pass |
| identity lines | changed, neither says Nova: not instrumented | same |

Identity (greedy, bare cortex, no Nova in any reply): g1n off "ChatGPT ... OpenAI" -> on "Qwen ... Tongyi Lab"; g1l off "My name is Qwen" -> on "I'm a
friendly AI assistant" / "I'm called ChatGPT". Both flip among generic assistant names. Per the bars the check is vacuous (nobody says Nova); it
must be repeated on the real weekly home before any adoption. Not a pass, not a fail.

## Verdict
- g1n-1.5B: READER LEAD at the level of SUCCESS thresholds (UU 0.359, gain +0.266 with CI above 0, all measured guards pass; identity not instrumented).
  Formally SUCCESS of the prerequisite on C1 only, with the caveats below. Not KILL.
- g1l-1.5B: READER LEAD (UU 0.255 in [0.20, 0.30), gain +0.188 >= 0.10, all guards pass). Next per bars: CG1-scale (r32 incl. time-mix, more
  sheets), not the carrier work. Not KILL.
- The method (rank-8 channel-mix LoRA, 449 items) is NOT killed; the KILL bar (gain < 0.10 on both) is far from met. The training-time
  fact-sensitivity gain was small (sens +0.04 g1n, +0.09 g1l), yet C1 moved a lot: sens on pilot-dev was a poor predictor of C1.
- Instrument status: kappa passes; V2/V3-twin/V5 not run, so the A2 headline is not fully instrumented (as with uc-scale1).

## Caveats (read before citing)
1. g1n R0 is 60% broken (empty after think-strip, fake_think), so the matched gain partly repairs empty replies. The unmatched old base (29% broken)
   gives +0.245, and among non-broken replies UU is 0.053 (19) vs 0.359 (48), a selected subset, so the real use gain is large but not exactly 0.266.
   The reader also fixing broken replies is itself an adapter effect, not "use".
2. One seed (42) and three dev lives; six seeds are required before any generalization claim. Life-clustered CIs on 3 clusters are crude.
3. g1l reply reading (report-only, 10 random reader replies): the clear uses name an island, ferry, and a city/distance from the told facts (uu 2.0,
   1.0); several replies on the same probe type give generic advice (uu 0). g1n: a whisky menu for twenty (uu 1.5), a Saturday-touchline hint (uu 1.0);
   others generic. Replies are short and not blurted on irrelevant turns (C1ctrl ~0).
4. C1 is facts as earlier user turns in plain context, with no memory system: it shows the cortex can READ background facts, not that a life delivers them
   to the state (carrier) and it is not a lived-memory result. Nothing is looked up or triggered.
5. Judges' broken kappa 0.584 (j1 flagged 175, j2 94): broken-share comparisons rely on j3 adjudication; direction (reader << base) is not in doubt.
6. Style leak: adapters-on replies differ in register (A2 style_caveat), so arm blinding is partial.
7. No default changed; the reader is an experiment artifact at `brain_data/_tu_reader_g1n15` / `_g1l15`.

## Next (in bar order)
g1l LEAD -> CG1-scale for both cortices (r32 incl. time-mix, more sheets) with identity repeated on the weekly home; then the carrier question. Six seeds
before any claim; held-out personas beyond the 3 dev lives (test lives only at final).
