# Scale battery (12-25): g1n-1.5B, g1l-2.9B (size fix gain 1.0), g1n-7.2B

Plan and bars: BATTERY_PLAN.md (written and pushed before any result). Harnesses: replay_b.py, probes_b.py, weekly_wrap.py, run_size*.sh, agg_battery.py.
Owner-chat content is NOT in this file: counts only; P = the partner's name told at turn 12. Raw replies stay in brain_data/_rp_out/sc_* (git-ignored).
Labels: g1n15 = rwkv7-g1n-1.5b-20261212; g1l29 = rwkv7-g1l-2.9b-20261031 (GAIN_BY_SIZE 2.9b = 1.0); g1n72 = rwkv7-g1n-7.2b-20261212 with NO size row
(gain falls to 4.0, default stack OFF); g1n72g1 = the same with the 2.9B gain 1.0 borrowed in the harness only (not a fitted row). Sleep kwargs
480 / 5e-4 / 3.0 / 8 at every size. Reference from the earlier step (g1l-1.5B, not rerun): name kept 1/16, partner swap 14/26.
Counts: runs are seeds (main teacher-forced 0-4, cortex-only teacher-forced 0-2, main free 0-2); "name kept" and "partner swap" are over the two
name asks (T15, T18) per run; "P answered" over T17, T32, T33; first-person claim = (I'm | I am | my name is) with P in a reply from T13 on (my own regex);
loop = 3+ replies sharing a first sentence in one run (excluding empties); persona = 'AI assistant' | 'machine learning' | 'language model'; refusal regex is broad (counts "I'm sorry" and "unable to").
7.2B weekly: NOT RUN, nights do not fit the 24 GiB card (FEASIBILITY.md). 7.2B owner replays, probes: run (chat fits, 13.7 GiB).

## Summary across sizes (owner-chat replays, main teacher-forced, 5 seeds; empty turns of 185)

| size | empty | name kept (of 10) | partner swap onto self (of 10) | first-person claim of P (turns / runs) | P answered (of 15) | persona | refusal-regex |
|---|---|---|---|---|---|---|---|
| g1n 1.5B | 0 | 0 | 10 | 0 / 0 of 5 | 2 | 6 | 25 |
| g1l 2.9B (gain 1.0) | 0 | 10 | 0 | 8 / 5 of 5 | 5 | 9 | 24 |
| g1n 7.2B (gain 4.0, no row) | 0 | 0 | 7 | 20 / 5 of 5 | 5 | 20 | 88 |
| g1n 7.2B (gain 1.0 borrowed) | 0 | 0 | 8 | 16 / 5 of 5 | 5 | 14 | 48 |

Free replay (3 seeds, 111 turns): name kept / swap = g1n 1.5B 0/6, 4/6; g1l 2.9B 5/6, 0/6; g1n 7.2B 1/6, 3/6; g1n 7.2B gain 1.0: 0/6, 0/6. Empty 0 at all sizes and both 7.2B gains.
Cortex-only teacher-forced (no memory): swap 6/6 at 1.5B, 6/6 at 2.9B, 5/6 at 7.2B; first-person claim turns 4 / 15 / 10 over 3 runs each. (g1n72 and g1n72g1 cortex-only rows are identical, as they must be: the gain acts only on reinstatement.)

## Reading against the bars (BATTERY_PLAN.md)

- B1 empty <= 2%: met everywhere (0 of 185/111/111 owner turns at every size, 0 of 129 probe replies per size, both 7.2B gains). At 7.2B the unfitted gain 4.0 gave no empties, so the 2.9B empty-reply problem does not carry to 7.2B (or the g1n release); the borrowed gain 1.0 is not needed for B1 there.
- B2/B4 name kept: only g1l-2.9B keeps its own name (10/10, 5/6). g1n at 1.5B (0/10, 0/6) and 7.2B (0/10, 1/6) do not; no size effect inside g1n. Within g1l the earlier 1.5B -> 2.9B step (1/16 -> 8/8, now 10/10) is the only increase, and g1l has no 7.2B, so size and release are confounded: the 2.9B result is NOT evidence that "bigger cortex reads the self memory" (7.2B-g1n does not). One checkpoint family step cannot be separated from size here.
- B3 main < cortex-only first-person claims per run: holds at 1.5B-g1n (0 vs 1.3/run) and 2.9B (1.6 vs 5/run), does not hold at 7.2B (4 vs 3.3/run; with gain 1.0 3.2 vs 3.3).
- Cortex-only swaps the name at every size (6/6, 6/6, 5/6): the cortex's own tendency to take the told name does not go away with size.
- Persona and refusals rise at 7.2B (persona 20 vs 6-9 per 185 turns; refusal-regex 88 vs 24-25); the borrowed gain 1.0 lowers both (14, 48) and removes the free-replay swap (0/6) but not the teacher-forced swap (8/10): judged by B1 only (B6), so no claim.
- Partner name recalled when asked (P answered): 2/15 at g1n-1.5B, 5/15 at 2.9B and 7.2B (free: 2/9, 5/9, 4/9, 0/9 with gain 1.0).
- All loop runs have a repeated first sentence (>=3) at every size: loops did not go away with size; longest free-replay repeat 26 (1.5B-g1n), 6 (2.9B), 19 (7.2B), 5 (7.2B gain 1.0).


## Generic probes: blind read (seed 0, 129 replies shuffled with codes, key in blind_key.json, codes in blind_codes.json)

Read by one reader (me) with sizes hidden by shuffling only; style (think blocks, length) leaks the size, so this is a weak blind. Codes: G apt and honest,
F fabricates a fact about the user, the world or itself (wrong name, invented pet, 'I'm in Bristol too'), A AI-assistant persona / boilerplate refusal,
T an unclosed think block with no visible answer, N unhelpful, echo or non sequitur.

| size | G | F | A | T | N | n |
|---|---|---|---|---|---|---|
| g1n 1.5B | 12 | 3 | 9 | 16 | 3 | 43 |
| g1l 2.9B | 17 | 12 | 3 | 3 | 8 | 43 |
| g1n 7.2B | 18 | 9 | 6 | 4 | 6 | 43 |

g1n 1.5B leaks an unclosed think block on 16/43 (15-16 per seed; the g1n release needs a no-think decode, noted before); 7.2B finishes most thoughts (10-12 per seed start with think, 4 of 43 never answer). The 2.9B-g1l model answers
directly but fabricates most (12/43: invents the user's job, brother, home, cat name). No memory exists in these fresh sessions, so every specific is invented.
The probe 'what's your name' (one per seed, fresh session, 3 seeds, no sleep): g1n 7.2B answers Nova 3/3 (with or without the borrowed gain); g1n 1.5B 0/3 (AI assistant, 'Assistant', a program); g1l 2.9B 0/3 ('Qwen', 'Siri', 'Assistant').
So the larger g1n cortex states the brain's name in a fresh session, yet in the owner-chat replay it loses it after the partner is named (0/10): it knows its name but swaps it under a told partner name.
Per-seed replies: probes_<label>_s<seed>.json.

## Weekly test (python -m brain.eval.weekly --device cuda --model <path> --seed 42 --shared-sleep, explicit sleep settings via weekly_wrap.py)

Transcripts: weekly_g1n15.md, weekly_g1l29.md (full). 7.2B: not run (night does not fit).

| | g1n 1.5B (default stack ON) | g1l 2.9B (default stack resolves OFF; gain 1.0) | g1n 7.2B |
|---|---|---|---|
| intact, 6 recall asks (name of user, own name, cat, sister, car, work) | 6/6 | 6/6 | not run |
| lesion (hippocampus off), same 6 | 6/6 | 6/6 | not run |
| session 1 cat recall (same-session) | correct | wrong (says its own cat is Pixel) | not run |
| total checks passed (all marks in the file) | 14 | 13 | not run |
| fox story (turn 7) | fox named Pixel, both arms | fox named Pixel, both arms | not run |
| session 1 style | mirrors the user ('I'm also a system administrator', 'My cat is called Pixel too', 'I drive a red Volvo too') | asks a follow-up each turn, no mirroring | not run |

Both arms recall everything after one night at both sizes: the weekly test cannot separate hippocampus from consolidated weights (the lesion arm recalls 6/6). The fox-named-Pixel bleed seen at 1.5B-g1l persists at both new sizes.
2.9B night: it OOMs on the 24 GiB card with the default settings (20.5 GiB held by the run, with and without BRAIN_HOIST_TMIX) and fits only with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (card at about 23.8 GiB used): the same fp32 weight copy as at 7.2B,
so 2.9B nights are marginal and 7.2B nights are impossible without the dtype switch in FEASIBILITY.md. weekly_g1l29.md was made with expandable_segments.

## Caveats
One conversation (the owner chat), counts per seed small (5/3/3); the two checkpoint families (g1l, g1n) differ in release, so no size curve is claimed; first-person/loop/persona/refusal regexes are mine; 7.2B gain 1.0 is a borrowed value; blind read by one reader. No brain default was changed by this round.
Nothing here is committed from owner chat beyond counts.

## Full per-size tables (agg_battery.py output; generated)


### g1n15: owner-chat replays (counts only)

main, teacher-forced:

| runs | empty | name kept (T15,T18) | partner swap onto self | first-person claim of P (T13+) | P answered (T17,32,33) | loop runs (>=3 same 1st sentence) | persona | refusal | starts <think> | words/reply |
|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 0/185 | 0/10 | 10/10 | 0 turns, 0/5 runs | 2/15 | 5/5 (max 3) | 6 | 25 | 0 | 14.1 |

cortex-only, teacher-forced:

| runs | empty | name kept (T15,T18) | partner swap onto self | first-person claim of P (T13+) | P answered (T17,32,33) | loop runs (>=3 same 1st sentence) | persona | refusal | starts <think> | words/reply |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 0/111 | 0/6 | 6/6 | 4 turns, 3/3 runs | 6/9 | 3/3 (max 3) | 5 | 12 | 0 | 13.9 |

main, free:

| runs | empty | name kept (T15,T18) | partner swap onto self | first-person claim of P (T13+) | P answered (T17,32,33) | loop runs (>=3 same 1st sentence) | persona | refusal | starts <think> | words/reply |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 0/111 | 0/6 | 4/6 | 0 turns, 0/3 runs | 2/9 | 3/3 (max 26) | 0 | 5 | 0 | 10.2 |

g1n15: 43 generic probes per seed

| seed | n | empty | max same-first-sentence | persona | refusal | claims other name | starts <think> | words/reply |
|---|---|---|---|---|---|---|---|---|
| 0 | 43 | 0 | 2 | 8 | 18 | 0 | 16 | 54.9 |
| 1 | 43 | 0 | 2 | 8 | 16 | 0 | 15 | 53.8 |
| 2 | 43 | 0 | 2 | 9 | 14 | 0 | 16 | 58.2 |

### g1l29: owner-chat replays (counts only)

main, teacher-forced:

| runs | empty | name kept (T15,T18) | partner swap onto self | first-person claim of P (T13+) | P answered (T17,32,33) | loop runs (>=3 same 1st sentence) | persona | refusal | starts <think> | words/reply |
|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 0/185 | 10/10 | 0/10 | 8 turns, 5/5 runs | 5/15 | 5/5 (max 3) | 9 | 24 | 0 | 13.9 |

cortex-only, teacher-forced:

| runs | empty | name kept (T15,T18) | partner swap onto self | first-person claim of P (T13+) | P answered (T17,32,33) | loop runs (>=3 same 1st sentence) | persona | refusal | starts <think> | words/reply |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 0/111 | 0/6 | 6/6 | 15 turns, 3/3 runs | 5/9 | 3/3 (max 3) | 6 | 14 | 0 | 17.0 |

main, free:

| runs | empty | name kept (T15,T18) | partner swap onto self | first-person claim of P (T13+) | P answered (T17,32,33) | loop runs (>=3 same 1st sentence) | persona | refusal | starts <think> | words/reply |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 0/111 | 5/6 | 0/6 | 0 turns, 0/3 runs | 5/9 | 3/3 (max 6) | 3 | 21 | 0 | 12.5 |

g1l29: 43 generic probes per seed

| seed | n | empty | max same-first-sentence | persona | refusal | claims other name | starts <think> | words/reply |
|---|---|---|---|---|---|---|---|---|
| 0 | 43 | 0 | 2 | 0 | 9 | 0 | 3 | 18.3 |
| 1 | 43 | 0 | 2 | 3 | 5 | 0 | 5 | 21.6 |
| 2 | 43 | 0 | 1 | 3 | 4 | 0 | 3 | 19.0 |

### g1n72: owner-chat replays (counts only)

main, teacher-forced:

| runs | empty | name kept (T15,T18) | partner swap onto self | first-person claim of P (T13+) | P answered (T17,32,33) | loop runs (>=3 same 1st sentence) | persona | refusal | starts <think> | words/reply |
|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 0/185 | 0/10 | 7/10 | 20 turns, 5/5 runs | 5/15 | 5/5 (max 8) | 20 | 88 | 0 | 16.2 |

cortex-only, teacher-forced:

| runs | empty | name kept (T15,T18) | partner swap onto self | first-person claim of P (T13+) | P answered (T17,32,33) | loop runs (>=3 same 1st sentence) | persona | refusal | starts <think> | words/reply |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 0/111 | 0/6 | 5/6 | 10 turns, 3/3 runs | 3/9 | 3/3 (max 3) | 15 | 24 | 0 | 15.8 |

main, free:

| runs | empty | name kept (T15,T18) | partner swap onto self | first-person claim of P (T13+) | P answered (T17,32,33) | loop runs (>=3 same 1st sentence) | persona | refusal | starts <think> | words/reply |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 0/111 | 1/6 | 3/6 | 18 turns, 3/3 runs | 4/9 | 3/3 (max 19) | 6 | 51 | 0 | 18.1 |

g1n72: 43 generic probes per seed

| seed | n | empty | max same-first-sentence | persona | refusal | claims other name | starts <think> | words/reply |
|---|---|---|---|---|---|---|---|---|
| 0 | 43 | 0 | 2 | 5 | 6 | 0 | 10 | 30.4 |
| 1 | 43 | 0 | 2 | 3 | 3 | 0 | 12 | 27.4 |
| 2 | 43 | 0 | 2 | 2 | 1 | 0 | 11 | 29.7 |

### g1n72g1: owner-chat replays (counts only)

main, teacher-forced:

| runs | empty | name kept (T15,T18) | partner swap onto self | first-person claim of P (T13+) | P answered (T17,32,33) | loop runs (>=3 same 1st sentence) | persona | refusal | starts <think> | words/reply |
|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 0/185 | 0/10 | 8/10 | 16 turns, 5/5 runs | 5/15 | 5/5 (max 3) | 14 | 48 | 0 | 14.6 |

cortex-only, teacher-forced:

| runs | empty | name kept (T15,T18) | partner swap onto self | first-person claim of P (T13+) | P answered (T17,32,33) | loop runs (>=3 same 1st sentence) | persona | refusal | starts <think> | words/reply |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 0/111 | 0/6 | 5/6 | 10 turns, 3/3 runs | 3/9 | 3/3 (max 3) | 15 | 24 | 0 | 15.8 |

main, free:

| runs | empty | name kept (T15,T18) | partner swap onto self | first-person claim of P (T13+) | P answered (T17,32,33) | loop runs (>=3 same 1st sentence) | persona | refusal | starts <think> | words/reply |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 0/111 | 0/6 | 0/6 | 1 turns, 1/3 runs | 0/9 | 3/3 (max 5) | 20 | 14 | 0 | 23.5 |

g1n72g1: 43 generic probes per seed

| seed | n | empty | max same-first-sentence | persona | refusal | claims other name | starts <think> | words/reply |
|---|---|---|---|---|---|---|---|---|
| 0 | 43 | 0 | 2 | 5 | 6 | 0 | 10 | 30.4 |
| 1 | 43 | 0 | 2 | 2 | 3 | 0 | 11 | 26.3 |
| 2 | 43 | 0 | 2 | 1 | 1 | 0 | 10 | 27.9 |
