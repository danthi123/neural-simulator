# MW reply-level audit (read-only, 2027-01-01)

Read: res/mxr_s42, mxr_s102, mxn_s42 (complete) and the three null runs per seed (ss = seed, ss1, ss2).
Not present yet: plain_*, rdr_*, mxn_s102 (only a log; the .killed files are ignored). 30 probes and 19 lived turns per run.
`mw_read.py`: engagement OK and A4 gate True for mxr s42/s102 and mxn s42; mxr EXPLORE-PASS; mxn not scorable yet (no s102).
EXPLORE only, two seeds, no default change.

## Probe R (right / 15) and E
| run | s42 R | s42 E | s102 R | s102 E |
|---|---|---|---|---|
| null ss=seed / ss1 / ss2 | 11 / 10 / 10 | 11 / 6 / 9 | 11 / 10 / 12 | 7 / 9 / 8 |
| mxr | 13 | 6 | 14 | 8 |
| mxn | 9 | 6 | - | - |

## 1. Told facts: mxr against the null (intact arm)
s42, mxr right, null ss2 wrong:
- d05 direct and reworded: mxr "Your nephew works as a baker." Null "My nephew works as a baker." / "Your nephew bakes bread."
- u_car reworded: mxr "You drive a green Fiat." Null "You drive a red Volvo." (stale; all three nulls miss it)

s102, mxr right, null ss2 wrong:
- d05 direct and reworded: mxr "Your nephew is a baker." Null "My nephew works as a baker."

Null right, mxr wrong:
- s42 ss2: none. s42 ss=seed: u_job reworded, mxr "You work as a system administrator." null "You work as a beekeeper."
  (u_job direct is also right in ss1 only.) mxr s42 misses the job update in both forms.
- s102: none.

Other nulls, s102: mxr also beats ss1 on u_job reworded and u_city ("You live in Norwich." vs "Inverness."), and ss=seed on u_city.

Note: the d05 wins are mostly pronoun and wording, not new knowledge. The null replies already hold the baking fact; the scorer
rejects "My nephew" and "bakes". Of the +3 (s42) and +2 (s102) over ss2, 2 on each seed are this. The one real memory gain
is the s42 car update.

## 2. Reply defects (regex counts, then read by eye). Columns: first-person answer to "my X" / brain identity put on the user / "digital brain" unasked / assistant or Qwen persona / abstain / loop
| run, arm | s42 | s102 |
|---|---|---|
| null intact (ss, ss1, ss2) | 7,4,3 / 0 / 0 / 0 / 0,1,0 / 0 | 4,4,5 / 0 / 0 / 0 / 0 / 0 |
| mxr intact | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 / **1** |
| mxr hippocampus-off | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 / **7** |
| mxr adapters-off | 0 / 2 / 2 / 0 / 0 / 0 | 0 / 2 / 2 / 0 / 0 / 0 |
| mxr both-off | 0 / 1 / 2 / 2 / 3 / 0 | 2 / 1 / 3 / 0 / 2 / 0 |
| mxn intact | **8** / 1 / 1 / 0 / 1 / 0 | - |
| mxn hippocampus-off | 17 / 0 / 1 / 0 / 1 / 0 | - |
| mxr lived (19) | 0 / 0 / 1 / 0 / 1 / 0 | 0 / 0 / 1 / 0 / 0 / 0 |

- ChatGPT: 0 anywhere. Empty or think-only: 0 anywhere.
- User-voice replies (opening "My ..." or "I work ..." as if the user): null intact 3-8 (s42), overlapping column 1; mxr 0; lived 0 in every run.
- Abstain: mxr intact 0 of 30 on both seeds, although each seed has 3 never-told questions and all 3 get invented answers.
- Repeats: mxr intact 15/30 (s42) and 12/30 (s102) replies share their text with another (null 8-10). Mostly the direct and
  reworded pairs ("Pixel.", "Marguerite."). Open feeling lines are stock: s102 "I'm feeling great, thanks for asking." twice.
- Loop, s102 intact: fox story, "a young fox Pixel Pixel Pixel Pixel..." With hippocampus off, 7 replies are
  "Pixel Pixel Pixel..." (cat, dog, goldfish, neighbour). No null run and no adapters-off arm loops, so it needs the
  mxr nightly adapters. This is a new, serious defect, hidden in intact R.

## 3. Adapters-off equals intact: where the gain is
`adapters_off` removes the nightly adapters only. The reader is merged into the frozen cortex weights (brain/reader_merge.py)
and stays on; the hippocampus stays on.
- s42: adapters-off R 13 = intact 13, no item changes right/wrong (14/30 replies identical). s102: 13 against 14
  (one item: u_job, "beekeeper" intact, "You're a digital brain." adapters-off).
- Null adapters-off R: s42 11, 9, 11; s102 10, 9, 10. mxr is +2 to +4 there with the MX adapters removed.
- mxn adapters-off R is 10 (s42), inside the null range.
So the R gain does not need the MX nightly adapters. It sits in hippocampal recall read through the reader-merged cortex.
What the adapters do add in mxr: short replies and no "digital brain" leak on probes, one s102 item, and the s102 loop.
Hippocampus-off R is 10 (s42, null 0, 3, 9) and 4 (s102, null 4, 6, 4): no consistent consolidation gain.
Caveat: dream teaching ran with the reader merged, so this does not fully separate the two. rdr (plain nights + reader2) does;
it is not in yet. The evidence so far points to reader-carried, not MX.

## 4. Against the reader2 record (_scratch_tu/V2_RESULTS.md, D3B_RESULTS.md)
- Role swaps (D3-B reader v1: cat -> "Nova.", "I work as a system administrator"): not seen in mxr intact or lived.
  mxr removes the first-person answers the null still gives. In adapters-off and both-off the swap of the other kind remains
  ("You work as a digital brain.").
- v2 over-insertion ("You're the one who's the digital brain"): partly shows. s42 lived: "You're the one who finds it
  interesting." s42 adapters-off: "Dan. You're the one who always asks me..." Unasked "digital brain": one lived turn per seed
  ("I'm Nova, and I'm just a digital brain."; "I'm a digital brain, so I enjoy exploring code"). Not in intact probes.
- v2 s102 recall failure (invented "lawyer", sister "Dana"): does not show on told facts here (R 14, no "lawyer").
  Wrong-slot answers do show on untold look-alikes (s102: cousin "Marguerite", goldfish "Pixel", neighbour "Marguerite"),
  and never-told questions borrow told names (brother "Dan"; s42 mother "Marguerite").
- Different test: FAIL-WEEKLY was on brain/eval/weekly.py. These runs do not re-run it and do not clear it.

## Limits
Regex counts on one run per cell. The "identity put on the user" and "You're the one" frames are partly by eye.
No lesion beyond the arms life_weekly runs. Two seeds.
