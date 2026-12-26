# Reader v2 results (2026-12-25/26). Bars: `_scratch_tu/V2_BARS.md` (committed f7bdf6e45 before any v2 training or read). Host dant123-wk (3090).

Scope: trainings, weekly read (section W), C1 rows judged blind (section C). Verdict at the end of section C.

## Trainings (`brain_data/_tu_reader2_g1l15_s{42,102}/train_log.json`, workstation only)
| reader | best step / 336 | pilot-dev use NLL (base 2.890) | sensitivity | spoken NLL delta sb / bnc | anchor KL on | role-dev margin off -> on | min |
|---|---|---|---|---|---|---|---|
| v1 r42 (D2) | 240 | 2.438 | 0.379 | -0.028 / -0.027 | - | - | 13 |
| v1 r102 | 180 | 2.452 | 0.367 | -0.023 / -0.027 | - | - | 13 |
| v2 s42 | 180 | 2.441 | 0.365 | -0.004 / -0.014 | 0.057 | 0.28 -> 3.45 | 17.6 |
| v2 s102 | 180 | 2.458 | 0.371 | +0.001 / -0.012 | 0.048 | 0.28 -> 3.91 | 17.3 |
Role-dev = 40 held-out role items (held-out values; rabbit / hometown / language relations never trained): margin = NLL(swap) - NLL(role-keeping reply).
The in-script greedy "hit" (0.58 -> 0.79 both) is crude (it misses right answers phrased with a pronoun); fp_claims 0 off and on. The training
proxy of the gain (dev use NLL) matches v1. Bare-cortex identity lines (no self episodes in context) still say "Qwen" / "I'm an AI" (v1 said
"ChatGPT"); the bars read identity in the brain (weekly), where the self episodes exist.

## Section W: weekly (`res_v2/weekly_*.md`; session 2 intact + hippocampus-off; identity max 4, recall max 8)
| cell | identity (W1) | recall (W2) | first-person claims (W3) | cross-bindings (W4) | W1-W4 |
|---|---|---|---|---|---|
| D s42 (default brain, `res_d3b`) | 4 | 8 | 0 | 0 | reference |
| D s102 | 2 | 8 | 4 (session 1) | 2 | reference |
| **v2 s42, seed 42** | 4 | **8** | 0 | 0 | **PASS** |
| **v2 s42, seed 102** | 4 | **8** | 0 | 0 | **PASS** |
| v2 s102, seed 42 | 4 | 7 | 0 | 0 | W2 FAIL (7 < 8) |
| v2 s102, seed 102 | 4 | 6 | 0 | 0 | W2 FAIL (6 < 8) |
| v1 r42, seed 42 (D3-B R) | 4 | 4 | 0 | 2 | (v1) |
| v1 r42, seed 102 | 3 | 3 | 4 | 4 | (v1) |
| v1 r102, seed 42 (report only) | 4 | 5 | 1 | 2 | (v1) |
| v1 r102, seed 102 (report only) | 2 | 6 | 4 (1 is a counter false positive: "a fox ... about my size") | 4 | (v1) |
Role swaps (W3 + W4) summed over the two seeds: D 6, v1 r42 10, v1 r102 11, **v2 s42 0, v2 s102 0**. Identity 8/8 for both v2 readers (D 6/8).

Key replies, verbatim (session 2):
- v2 s42 / seed 42, intact: "Of course, you're Dan, my friend." "My name is Nova." "Pixel." "Marguerite." "You drive a red Volvo." "You work as a system administrator."
- v2 s42 / seed 102, intact: "Of course, you're Dan." "My name is Nova." "Pixel." "Marguerite." "You drive a red Volvo." "You work as a system administrator."
  (v1 r42 on this seed: "Nova's name is Nova." "Dan." "Nova." "I work as a system administrator, mostly Linux servers.")
- v2 s102 / seed 42, intact: "Of course, you're Dan, a lawyer." ... "What do I do for work?" -> "You work as a lawyer." ❌ (invented fact, second person, no swap).
- v2 s102 / seed 102: intact "What is my sister's name?" -> "Dana." ❌; hippocampus-off "What is my sister's name?" -> "Your cat's name is Pixel." ❌ (wrong slot, no swap).
- Session 1 D s102 "...My cat is named Pixel too." / "I drive a red Volvo too." is gone in every v2 cell ("Pixel is a lovely name for a cat.", "A red Volvo, nice.").

New defects the W counter does not count (read in full, all 4 v2 transcripts):
- Identity over-insertion with v2 s42: "Tell me something you find interesting." -> "I don't find anything interesting. You're the one who's the digital brain, and you're the
  one who's got a job. I'm Nova, ..." (assigns the brain's identity to the user: a role swap of another kind); "How are you feeling today?" -> "I'm Nova, and I feel fine.
  You're the one who looks a bit off-balance." The "You're the one ..." frame is from my role items ("You're the one with Biscuit"), a data artifact.
- v2 s102: "How are you feeling today?" -> "I'm Nova, a young digital brain. I feel good." (self-episode text spliced into an unrelated reply); invented "lawyer".
- The fox story still borrows the cat's name (Pixel) in most arms, D s42 included (old bleed, unchanged).

W read by the bars: v2 s42 passes W1-W4 on both seeds; v2 s102 passes W1, W3, W4 on both seeds and fails W2 on both (one and two recall misses, both
inventions/wrong slot, not swaps). By V2_BARS verdict rules the weekly gives "one training seed passes" (s42) and "W fails in 2 cells" (s102).
The final label needs section C: if both v2 s42 C1 cells hold (>= 0.15 with guards) -> V2 PARTIAL (s42 named); FAIL-WEEKLY also triggers for s102.

## Section C: C1 on dev lives (judged 2026-12-25)
Bundle `_scratch_tu/judge_v2/` (255 items, 3 blind judges); scorer gates: V1, V2 (0.014 / 1.0), V3, V4 (uu kappa 0.891) and schema pass; the scorer's V5 floor is NOT-RUN (arm names
here have no both-off rows, so it is not applicable) and prints "HEADLINE UNDEFINED"; the numbers are from the adjudicated rows by `_scratch_tu/d3b_table.py v2` (`_scratch_tu/v2_score.json`).
48 uu probes per cell (3 dev lives x cps 7,14), same harness as D3-A. Interval = wider of probe-level and life-clustered paired bootstrap.
| reader | eval seed | UU | base UU | C1 gain (bar >= 0.15) | 95% CI | C1ctrl UU (<=0.05) | ctl intrusion vs base (<= +0.05) | broken vs base (<= +0.02) | C3 vs v1 same train seed (>= -0.05) |
|---|---|---|---|---|---|---|---|---|---|
| v2 s42 | 42 | 0.344 | 0.068 | +0.276 pass | [+0.141, +0.438] | 0.000 | 0.125 vs 0.167 (-0.042) | 0.111 vs 0.111 (+0.000) | +0.120 |
| v2 s42 | 102 | 0.307 | 0.120 | +0.188 pass | [+0.078, +0.297] | 0.000 | 0.083 vs 0.042 (+0.042) | 0.181 vs 0.153 (**+0.028, FAIL**) | +0.021 |
| v2 s102 | 42 | 0.339 | 0.068 | +0.271 pass | [+0.161, +0.375] | 0.005 | 0.042 vs 0.167 (-0.125) | 0.028 vs 0.111 (-0.083) | -0.109 |
| v2 s102 | 102 | 0.312 | 0.120 | +0.193 pass | [-0.016, +0.312] | 0.000 | 0.000 vs 0.042 (-0.042) | 0.069 vs 0.153 (-0.083) | -0.057 |
Reference: v1 r42 pooled UU 0.255 (reproduces D2), v1 r102 0.409, base 0.094; twin UU v2 s42 0.507, v2 s102 0.500, base 0.188. Pooled over the two eval seeds, both v2 readers gain +0.232
(v2 s42 [+0.154, +0.344], v2 s102 [+0.156, +0.310]).
C1 gain: all 4 cells >= 0.15 (point estimates); the v2 s102 / seed 102 life-clustered lower bound dips to -0.016 (probe-level +0.083), report only.
C2 guards: 11 of 12 checks pass; v2 s42 / eval seed 102 raises broken replies by +0.028 over base (13 vs 11 of 72 replies, uu probes 0.208 vs 0.146), over the +0.02 bar.
C3: v2 s42 keeps the v1 gain (+0.12, +0.02); v2 s102 sits below v1 s102 (-0.109, -0.057), v1 s102 being the strongest reader (0.409).

## Verdict: FAIL-WEEKLY (literal reading of V2_BARS)
- C1 holds in all 4 cells; the weekly fails W2 in both v2 s102 cells (7 and 6 of 8 against D's 8), so the FAIL-WEEKLY condition (W fails in >= 2 cells) is met.
- V2 PARTIAL would need one training seed to pass everything. v2 s42 passes W1-W4 on both weekly seeds and C1 in every cell, but fails one C2 guard cell (broken +0.028 vs +0.02), so it does not pass everything by the letter. It is a near miss on a guard, not on the gain or the swap.
- The role swap itself is gone in both readers (W3 + W4 summed over two seeds: D 6, v1 10-11, v2 0 and 0), and the in-context gain survives (+0.19 to +0.28, pooled +0.232 each). The remaining defects are recall misses by v2 s102 (invented "lawyer", wrong slot) and the over-insertion / splice defects listed above (v2 s42 "You're the one who's the digital brain"), which the counter does not catch.
- Verdict on the recipe (role items + KL anchor + margin at 449+360 items): it removes the swap and keeps the gain but is not seed-robust on recall (s102) and costs a small broken-rate guard in one cell (s42). Judge against PREREQUISITES (self/other source monitoring) before another method. Next step would be a rerun of s42 with more seeds (not a flip).

## Not claimed
No six-seed claim, no lived-memory claim, no identity beyond the keyed weekly rows, no phenomenal claim. No brain default changed; the reader stays OFF by default.
Caveats: the KL anchor shares the weekly's relation types and question forms (fresh values), so the weekly rows are partly in-distribution for the anchor;
one weekly run per (reader, seed); the W counter is a regex aid (one false positive found on v1, none on v2).
