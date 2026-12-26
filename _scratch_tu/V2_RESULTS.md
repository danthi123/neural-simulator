# Reader v2 results (2026-12-25/26). Bars: `_scratch_tu/V2_BARS.md` (committed f7bdf6e45 before any v2 training or read). Host dant123-wk (3090).

Scope: trainings done; weekly read here (section W, counted by `_scratch_tu/v2_weekly_check.py`, no judges needed); C1 rows run and bundled
blind (`_scratch_tu/judge_v2/`), NOT judged yet, so section C is UNREAD and the overall verdict is pending.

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

## Section C: C1 on dev lives (UNREAD, judging pending)
12 v2 runs done (`res_v2/L-dev-0{3,4,5}_c1_g1l_v2r{42,102}_s{42,102}.json`, rc 0). Blind bundle `_scratch_tu/judge_v2/` built by
`bash _scratch_tu/v2_bundle.sh`: 30 result files (D3-A g1l base, v1 r42, v1 r102 + v2 s42, v2 s102; eval seeds 42 and 102), 255 items (180 brain + 75
calibration), 34 identical candidates merged, no arm name in the bundle; key `_scratch_data/lives/uu/keys/v2.key.json` (git-ignored). Next: 3 blind judges
(A2 rubric, `JUDGE_PROMPT.md` in the bundle) -> judge{1,2,3}.json -> `uu_score` (command at the bottom of `v2_bundle.sh`) -> C1/C2/C3 table.

## Not claimed
No six-seed claim, no lived-memory claim, no identity beyond the keyed weekly rows, no phenomenal claim. No brain default changed; the reader stays OFF by default.
Caveats: the KL anchor shares the weekly's relation types and question forms (fresh values), so the weekly rows are partly in-distribution for the anchor;
one weekly run per (reader, seed); the W counter is a regex aid (one false positive found on v1, none on v2).
