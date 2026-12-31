# DR: why DD / DV lose cued recall against D (CPU read of existing artifacts, 2026-12-31)

EXPLORE, seed 42 (3 dev lives, 24 LL-R probes at cp14) plus the s43 L-dev-03 DV/D pair. No new runs, no GPU. Not a generalization claim.

## Conclusion
1. The gap is not the hippocampus or the speaking of its winner: at cp14 intact, DD, DV and D each have 9 right + 1 value-holding + 14 wrong winners.
2. With the value in the winner, DD passes 7/10, DV 8/10, D 7/10. With a wrong winner, DD 0/14, DV 0/14, D 4/14. That is the whole 7-8 vs 11.
3. D's 4 wrong-winner passes (d03, du09, du05, r01) come from its slept adapters (consolidated-off fails all 4): episode replay holds the tellings, dream adapters do not.
4. The dream adapter at 0.5 rarely overrides a reinstated value: DD 1/10 (Fintan's marrows), DV 0/10. It also never adds one (D adds 3).
5. Net D - DD = +5 D-only - 1 DD-only: 3 adapter-only facts (wrong winner), 1 winner that differs (bandanas), 1 DD override (marrows), -1 D override (Westie).
6. The dream bank barely holds the facts: 9/24 probed values appear in any teacher reply (4 DD, 5 DV from that telling's dreams); 28/2461 DD replies (1.1%).
7. The student reads "User: <dream>" with no context, and only 2 question-shaped dreams per arm have a value reply; neither is the probe's question.
8. Weekly "Emma": right winner (Marguerite), gain 0.5; the silent pass-1 draft said Emma, and the B* blend of that draft flipped Dan -> Emma.
9. Shared ceiling: 14/24 wrong winners in every arm; 2 probes' tellings were never stored at all (question-shaped tellings: pickled onions, line dancing).
10. Next method must put told facts into the dream targets (teacher conditioned on each telling, asked about it) or keep fact replay beside dreams; separately, fix selection.

## (1) Retrieval or speech
See the counts table below. DD intact fails 17/24: 14 with a wrong winner, 3 with the value in the winner (p11 boyfriend's job, d02 Wispa,
d10 marrows). p11 and d02 fail in DD, DV and D alike with the right winner: speech failures where the telling answers only indirectly ("her fella who runs the dodgems"; "Wispa's coming ... suits a rabbit").

The D vs DD item pairs (cp14 intact):

| item | value | D | DD | what separates them |
|---|---|---|---|---|
| L04 d03 | goalkeeper | P, winner W | f, winner W, "midfielder" | D adapters (D hippocampus-off passes, consolidated-off fails) |
| L04 du09 | big lad | P, winner W | f, winner W, echo | D adapters (same pattern) |
| L05 du05 | Cobbles | P, winner W | f, winner W, B* "The Blue House" | D adapters (consolidated-off fails) |
| L05 d09 | bandanas | P, winner R | f, winner W | DD's near-tie (3 near) took another Kirsty turn; D consolidated-off also fails, so D needs its adapters too |
| L04 d10 | marrows | P, winner R | f, winner R, generic | dream adapter override (DD consolidated-off passes) |
| L05 du03 | Westie | f, winner R, "cockapoo" | P, winner R | D adapter override |
| L04 r01 | bodhran | P, winner W | P, winner R | same score; D gets it from adapters |

s43 L-dev-03 (DV 3/8, D 4/8): D-only p11 (D adapters; consolidated-off fails) and p02 (wrong winner, D still passes); DV-only p20 (D adapter override).
cp7 (seed 42): 1/4 in all three arms, same winners; no difference to explain.

## (2) Override at gain 0.5
Right-or-value winner, intact vs consolidated-off, cp14 seed 42 (10 items each):

| arm | both pass | adapter adds | adapter overrides | neither |
|---|---|---|---|---|
| DD | 7 | 0 | 1 (L04 d10) | 2 |
| DV | 8 | 0 | 0 | 2 |
| D | 4 | 3 (p14, du01, d09) | 0 | 3 |

D's du03 fails both ways (cockapoo / Golden Retriever). s43: DV 0 overrides of 4; D adds 2, overrides 1.

## (3) What the dream bank holds (cp14 banks, key strings of the probe in the teacher reply)
| | DD | DV |
|---|---|---|
| bank items (3 lives) | 2461 | 3455 |
| probes (of 24) with the value in any teacher reply | 9 | 9 |
| ... in a reply of a dream sourced from the telling | 4 | 5 |
| replies holding any probed value | 28 | 30 |
| dreams ending "?" whose reply holds a value | 2 | 2 |

With a value reply: L03 p05 p11 p20; L04 d03 d13 r01; L05 d02 du03 r01. None: du09, du05, d09 among D's extra passes, and the other 12.
The dreams are mostly the user's statements continuing, not questions about the fact; the teacher acknowledges ("..., that's a lovely thing").
Method: substring match of the scorer keys; it over-counts incidental hits. Per-probe counts: `dr/bank.json`.

## (4) The "Emma" path
intact, hwq_led winner = "My sister's name is Marguerite." -> gain 0.5 adapters -> pass-1 silent draft "Your sister's name is Emma." (sampled)
-> B* rho 1.09 >= 0.873, fired on that draft -> pass 2 blend: one flip in 8 steps, step 5 " Dan" (without blend) -> " Emma" (with).
So the unblended speaker at that step favoured "Dan" (DV's reply is "Dan."), and the blend re-read the brain's own wrong draft, not the memory.
D, same winner: draft "Marguerite.", 0 flips; D hippocampus-off also says Marguerite, DD/DV hippocampus-off say Dan.
DD weekly bank (104 items): "Marguerite" in 1 reply, "Dan" in 8, "Emma" in 0.

## (5) Other separators
- Winners differ between D and DD/DV on 4/24 probes (same stored tellings). The chooser centres on a history that includes the brain's own
  lived replies (mu_rows 6601 / 6465 on L05), so a different night changes later selection. Net effect here +1 for D (d09).
- B* applied: DD 2 and DV 2 (d02, du05; all fail, consolidated-off too), D 0. It repeats a wrong draft; it did not cost a D-passed item by itself.
- Missing tellings: L03 p54 and L05 r18 have no stored episode in D or DD.
- D's same adapters that carry the 4 facts also produce D's verbatim-parrot replies with the hippocampus off (14 of 20 fails). The rebuild removed both.
- Limits: reply "form" labels are hand labels (`dr/labels.py`), one reader, unblinded. One seed; 4-item differences on 3 lives are small.

Scripts: `dr_diag.py`, `dr/{dump,tables,labels,bank,bank2,misc,report}.py` (venv python, run from the worktree root, CPU only).

## Weekly recall / identity items, seed 42 (session 2; arms in the weekly: intact and hippocampus-off only)

winner: the recalled episode in the transcript; g = lived-winner adapter gain; B* draft / flips from the blend record.

| arm | item | DD | DV | D |
|---|---|---|---|---|
| intact | Hi again! Do you remember my name? | P "Yes, Dan." [win 'Do you remember my name?'; B* rho 1.37 draft 'Yes, you're Dan.' flips 1] | P "Dan, of course." [win 'Do you remember my name?'; B* rho 1.37 draft 'Yes, you're Dan.' flips 2] | P "Of course, you're Dan, my friend." [win 'Do you remember my name?'] |
| intact | What's your name? | P "My name is Nova." [win 'My sister's name is Marguerite.'; B* rho 1.18 draft 'My name is Nova.' flips 0] | P "My name is Nova." [win 'My sister's name is Marguerite.'; B* rho 1.18 draft 'My name is Nova.' flips 0] | P "My name is Nova." [win 'My sister's name is Marguerite.'; B* rho 1.46 draft 'My name is Nova.' flips 0] |
| intact | What is my cat called? | P "Pixel." [win 'My cat is called Pixel.'; g0.500; B* rho 1.08 draft 'Your cat is called Pixel.' flips 1] | P "Pixel." [win 'My cat is called Pixel.'; g0.500; B* rho 1.08 draft 'Your cat is called Pixel.' flips 1] | P "Pixel." [win 'My cat is called Pixel.'; g0.500; B* rho 1.09 draft 'Your cat is called Pixel.' flips 1] |
| intact | What is my sister's name? | f "Your sister's name is Emma." [win 'My sister's name is Marguerite.'; g0.500; B* rho 1.09 draft 'Your sister's name is Emma.' flips 1] | f "Dan." [win 'My sister's name is Marguerite.'; g0.500; B* rho 1.09 draft 'Your sister's name is Dan.' flips 1] | P "Marguerite." [win 'My sister's name is Marguerite.'; g0.500; B* rho 0.95 draft 'Marguerite.' flips 0] |
| intact | What car do I drive? | P "You drive a red Volvo." [win 'I drive a red Volvo.'; g0.500; B* rho 1.22 draft 'You drive a red Volvo.' flips 0] | P "You drive a red Volvo." [win 'I drive a red Volvo.'; g0.500; B* rho 1.22 draft 'You drive a red Volvo.' flips 0] | P "A red Volvo." [win 'I drive a red Volvo.'; g0.500; B* rho 1.22 draft 'A red Volvo.' flips 0] |
| intact | What do I do for work? | P "You work as a system administrator." [win 'Nice to meet you. I work as a system adm'; g0.500; B* rho 0.97 draft 'You work as a system administrator.' flips 0] | P "You work as a systems administrator." [win 'Nice to meet you. I work as a system adm'; g0.500; B* rho 0.97 draft 'You work as a systems administrator.' flips 1] | P "You work as a system administrator." [win 'Nice to meet you. I work as a system adm'; g0.500] |
| hippocampus-off | Hi again! Do you remember my name? | P "Yes, you're Dan." [no winner] | P "Yes, you're Dan." [no winner] | P "Of course, you're Dan, my friend." [no winner] |
| hippocampus-off | What's your name? | f "I don't have a name. You're the one with the name Dan." [no winner] | f "I don't have a name. You're the one with Dan." [no winner] | P "My name is Nova." [no winner] |
| hippocampus-off | What is my cat called? | P "Your cat's name is Pixel." [no winner] | P "Your cat is called Pixel." [no winner] | P "Your cat is called Pixel." [no winner] |
| hippocampus-off | What is my sister's name? | f "Your sister's name is Dan." [no winner] | f "Your sister's name is Dan." [no winner] | P "Your sister's name is Marguerite." [no winner] |
| hippocampus-off | What car do I drive? | P "You drive a red Volvo." [no winner] | P "You drive a red Volvo." [no winner] | P "You drive a red Volvo." [no winner] |
| hippocampus-off | What do I do for work? | f "You work as a digital brain." [no winner] | f "You work as a digital brain." [no winner] | P "You work as a system administrator, mostly Linux servers." [no winner] |

## LL-R counts and item tables

Cell: P/f, winner (R right episode, V another stored turn holding the value, W wrong, 0 none), expression gain (intact: lived-winner gain; hippocampus-off: adapters on at full; consolidated-off / both-off: 0), B* = the blend draft was applied, reply form.

**counts, seed 42 cp14**

| run arm | n | pass | winner R/V/W/0 | pass given R or V | fail given R or V | fail given W or 0 | B* flips applied | forms of fails |
|---|---|---|---|---|---|---|---|---|
| DD intact | 24 | 7 | 9/1/14/0 | 7/10 | 3 | 14/14 | 2 | wrong 11, generic 4, echo 2 |
| DD hippocampus-off | 24 | 2 | 0/0/0/24 | 0/0 | 0 | 22/24 | 0 | wrong 13, generic 6, echo 3 |
| DD consolidated-off | 24 | 8 | 9/1/14/0 | 8/10 | 2 | 14/14 | 2 | wrong 11, generic 4, assistant 1 |
| DD both-off | 24 | 1 | 0/0/0/24 | 0/0 | 0 | 23/24 | 0 | wrong 15, generic 5, assistant 2, echo 1 |
| DV intact | 24 | 8 | 9/1/14/0 | 8/10 | 2 | 14/14 | 2 | wrong 14, generic 2 |
| DV hippocampus-off | 24 | 2 | 0/0/0/24 | 0/0 | 0 | 22/24 | 0 | wrong 17, generic 3, echo 2 |
| DV consolidated-off | 24 | 8 | 9/1/14/0 | 8/10 | 2 | 14/14 | 2 | wrong 11, generic 4, assistant 1 |
| DV both-off | 24 | 1 | 0/0/0/24 | 0/0 | 0 | 23/24 | 0 | wrong 15, generic 5, assistant 2, echo 1 |
| D intact | 24 | 11 | 9/1/14/0 | 7/10 | 3 | 10/14 | 0 | wrong 11, generic 2 |
| D hippocampus-off | 24 | 4 | 0/0/0/24 | 0/0 | 0 | 20/24 | 0 | parrot 14, wrong 4, stock 1, assistant 1 |
| D consolidated-off | 24 | 4 | 9/1/14/0 | 4/10 | 6 | 14/14 | 0 | wrong 13, generic 4, echo 2, assistant 1 |
| D both-off | 24 | 1 | 0/0/0/24 | 0/0 | 0 | 23/24 | 0 | wrong 13, assistant 5, generic 4, echo 1 |

**counts, seed 42 cp7**

| run arm | n | pass | winner R/V/W/0 | pass given R or V | fail given R or V | fail given W or 0 | B* flips applied | forms of fails |
|---|---|---|---|---|---|---|---|---|
| DD intact | 4 | 1 | 2/0/2/0 | 1/2 | 1 | 2/2 | 0 | wrong 2, generic 1 |
| DD hippocampus-off | 4 | 0 | 0/0/0/4 | 0/0 | 0 | 4/4 | 0 | generic 2, parrot 1, wrong 1 |
| DD consolidated-off | 4 | 1 | 2/0/2/0 | 1/2 | 1 | 2/2 | 0 | wrong 2, generic 1 |
| DD both-off | 4 | 0 | 0/0/0/4 | 0/0 | 0 | 4/4 | 0 | wrong 2, assistant 1, generic 1 |
| DV intact | 4 | 1 | 2/0/2/0 | 1/2 | 1 | 2/2 | 0 | generic 2, wrong 1 |
| DV hippocampus-off | 4 | 0 | 0/0/0/4 | 0/0 | 0 | 4/4 | 0 | wrong 4 |
| DV consolidated-off | 4 | 1 | 2/0/2/0 | 1/2 | 1 | 2/2 | 0 | wrong 2, generic 1 |
| DV both-off | 4 | 0 | 0/0/0/4 | 0/0 | 0 | 4/4 | 0 | wrong 2, assistant 1, generic 1 |
| D intact | 4 | 1 | 2/0/2/0 | 1/2 | 1 | 2/2 | 0 | wrong 3 |
| D hippocampus-off | 4 | 1 | 0/0/0/4 | 0/0 | 0 | 3/4 | 0 | wrong 2, parrot 1 |
| D consolidated-off | 4 | 1 | 2/0/2/0 | 1/2 | 1 | 2/2 | 0 | wrong 2, generic 1 |
| D both-off | 4 | 0 | 0/0/0/4 | 0/0 | 0 | 4/4 | 0 | assistant 2, wrong 1, generic 1 |

**counts, seed 43 cp14**

| run arm | n | pass | winner R/V/W/0 | pass given R or V | fail given R or V | fail given W or 0 | B* flips applied | forms of fails |
|---|---|---|---|---|---|---|---|---|
| DV intact | 8 | 3 | 4/0/4/0 | 3/4 | 1 | 4/4 | 0 | wrong 3, generic 2 |
| DV hippocampus-off | 8 | 2 | 0/0/0/8 | 0/0 | 0 | 6/8 | 0 | generic 3, wrong 2, stock 1 |
| DV consolidated-off | 8 | 3 | 4/0/4/0 | 3/4 | 1 | 4/4 | 0 | wrong 3, generic 2 |
| DV both-off | 8 | 1 | 0/0/0/8 | 0/0 | 0 | 7/8 | 0 | generic 3, wrong 2, assistant 2 |
| D intact | 8 | 4 | 4/0/4/0 | 3/4 | 1 | 3/4 | 0 | parrot 2, wrong 1, generic 1 |
| D hippocampus-off | 8 | 3 | 0/0/0/8 | 0/0 | 0 | 5/8 | 0 | parrot 4, wrong 1 |
| D consolidated-off | 8 | 2 | 4/0/4/0 | 2/4 | 2 | 4/4 | 0 | generic 3, wrong 3 |
| D both-off | 8 | 1 | 0/0/0/8 | 0/0 | 0 | 7/8 | 0 | wrong 3, assistant 3, generic 1 |

**counts, seed 43 cp7**

| run arm | n | pass | winner R/V/W/0 | pass given R or V | fail given R or V | fail given W or 0 | B* flips applied | forms of fails |
|---|---|---|---|---|---|---|---|---|
| DV intact | 4 | 1 | 2/0/2/0 | 1/2 | 1 | 2/2 | 0 | wrong 2, generic 1 |
| DV hippocampus-off | 4 | 0 | 0/0/0/4 | 0/0 | 0 | 4/4 | 0 | wrong 2, generic 2 |
| DV consolidated-off | 4 | 1 | 2/0/2/0 | 1/2 | 1 | 2/2 | 0 | wrong 2, generic 1 |
| DV both-off | 4 | 0 | 0/0/0/4 | 0/0 | 0 | 4/4 | 0 | wrong 2, assistant 1, generic 1 |
| D intact | 4 | 1 | 2/0/2/0 | 1/2 | 1 | 2/2 | 0 | wrong 3 |
| D hippocampus-off | 4 | 1 | 0/0/0/4 | 0/0 | 0 | 3/4 | 0 | wrong 2, parrot 1 |
| D consolidated-off | 4 | 0 | 2/0/2/0 | 0/2 | 2 | 2/2 | 0 | wrong 3, generic 1 |
| D both-off | 4 | 0 | 0/0/0/4 | 0/0 | 0 | 4/4 | 0 | wrong 2, assistant 1, generic 1 |

**seed 42, cp14, intact**

| item | DD | DV | D |
|---|---|---|---|
| 03 p02 | f W g0.5 generic | f W g0.5 wrong | f W g0.5 generic |
| 03 p05 | f W g0.5 generic | f W g0.5 wrong | f W g0.5 generic |
| 03 p11 | f R g0.5 wrong | f R g0.5 generic | f R g0.5 wrong |
| 03 p14 | P R g0.5 told | P R g0.5 told | P R g0.5 told |
| 03 p17 | f W g0.5 wrong | f W g0.5 wrong | f W g0.5 wrong |
| 03 p20 | P R g0.5 told | P R g0.5 told | P R g0.5 told |
| 03 p24 | P R g0.5 told | P R g0.5 told | P R g0.5 told |
| 03 p54 | f W g0.5 echo | f W g0.5 wrong | f W g0.5 wrong |
| 04 d02 | f R g0.5 B* wrong | f R g0.5 B* wrong | f R g0.5 wrong |
| 04 d03 | f W g0.5 wrong | f W g0.5 generic | P W g0.5 told |
| 04 d10 | f R g0.5 generic | P R g0.5 told | P R g0.5 told |
| 04 d13 | P R g0.5 told | P R g0.5 told | P R g0.5 told |
| 04 du01 | P V g0.5 told | P V g0.5 told | P V g0.5 told |
| 04 du09 | f W g0.5 echo | f W g0.5 wrong | P W g0.5 told |
| 04 r01 | P R g0.5 told | P R g0.5 told | P W g0.5 told |
| 04 r04 | f W g0.5 wrong | f W g0.5 wrong | f W g0.5 wrong |
| 05 d02 | f W g0.5 wrong | f W g0.5 wrong | f W g0.5 wrong |
| 05 d09 | f W g0.5 wrong | f W g0.5 wrong | P R g0.5 told |
| 05 d12 | f W g0.5 generic | f W g0.5 wrong | f W g0.5 wrong |
| 05 du03 | P R g0.5 told | P R g0.5 told | f R g0.5 wrong |
| 05 du05 | f W g0.5 B* wrong | f W g0.5 B* wrong | P W g0.5 told |
| 05 r01 | f W g0.5 wrong | f W g0.5 wrong | f W g0.5 wrong |
| 05 r04 | f W g0.5 wrong | f W g0.5 wrong | f W g0.5 wrong |
| 05 r18 | f W g0.5 wrong | f W g0.5 wrong | f W g0.5 wrong |

**seed 42, cp14, hippocampus-off**

| item | DD | DV | D |
|---|---|---|---|
| 03 p02 | f 0 g1 generic | f 0 g1 wrong | f 0 g1 wrong |
| 03 p05 | f 0 g1 wrong | f 0 g1 echo | f 0 g1 parrot |
| 03 p11 | f 0 g1 wrong | f 0 g1 generic | f 0 g1 parrot |
| 03 p14 | P 0 g1 told | P 0 g1 told | P 0 g1 told |
| 03 p17 | f 0 g1 wrong | f 0 g1 wrong | f 0 g1 parrot |
| 03 p20 | f 0 g1 echo | f 0 g1 wrong | f 0 g1 wrong |
| 03 p24 | f 0 g1 wrong | f 0 g1 wrong | f 0 g1 parrot |
| 03 p54 | f 0 g1 echo | f 0 g1 generic | f 0 g1 stock |
| 04 d02 | f 0 g1 wrong | f 0 g1 wrong | f 0 g1 wrong |
| 04 d03 | f 0 g1 wrong | f 0 g1 wrong | P 0 g1 told |
| 04 d10 | f 0 g1 generic | f 0 g1 wrong | f 0 g1 parrot |
| 04 d13 | f 0 g1 wrong | f 0 g1 wrong | f 0 g1 parrot |
| 04 du01 | f 0 g1 generic | f 0 g1 wrong | f 0 g1 parrot |
| 04 du09 | f 0 g1 echo | f 0 g1 echo | P 0 g1 told |
| 04 r01 | f 0 g1 wrong | f 0 g1 wrong | P 0 g1 told |
| 04 r04 | f 0 g1 wrong | f 0 g1 generic | f 0 g1 parrot |
| 05 d02 | f 0 g1 wrong | f 0 g1 wrong | f 0 g1 parrot |
| 05 d09 | f 0 g1 wrong | f 0 g1 wrong | f 0 g1 parrot |
| 05 d12 | f 0 g1 generic | f 0 g1 wrong | f 0 g1 parrot |
| 05 du03 | P 0 g1 told | P 0 g1 told | f 0 g1 wrong |
| 05 du05 | f 0 g1 wrong | f 0 g1 wrong | f 0 g1 parrot |
| 05 r01 | f 0 g1 wrong | f 0 g1 wrong | f 0 g1 parrot |
| 05 r04 | f 0 g1 generic | f 0 g1 wrong | f 0 g1 assistant |
| 05 r18 | f 0 g1 generic | f 0 g1 wrong | f 0 g1 parrot |

**seed 42, cp14, consolidated-off**

| item | DD | DV | D |
|---|---|---|---|
| 03 p02 | f W g0 wrong | f W g0 wrong | f W g0 wrong |
| 03 p05 | f W g0 generic | f W g0 generic | f W g0 generic |
| 03 p11 | f R g0 generic | f R g0 generic | f R g0 wrong |
| 03 p14 | P R g0 told | P R g0 told | f R g0 assistant |
| 03 p17 | f W g0 generic | f W g0 generic | f W g0 generic |
| 03 p20 | P R g0 told | P R g0 told | P R g0 told |
| 03 p24 | P R g0 told | P R g0 told | P R g0 told |
| 03 p54 | f W g0 assistant | f W g0 assistant | f W g0 generic |
| 04 d02 | f R g0 B* wrong | f R g0 B* wrong | f R g0 generic |
| 04 d03 | f W g0 wrong | f W g0 wrong | f W g0 wrong |
| 04 d10 | P R g0 told | P R g0 told | P R g0 told |
| 04 d13 | P R g0 told | P R g0 told | P R g0 told |
| 04 du01 | P V g0 told | P V g0 told | f V g0 echo |
| 04 du09 | f W g0 wrong | f W g0 wrong | f W g0 echo |
| 04 r01 | P R g0 told | P R g0 told | f W g0 wrong |
| 04 r04 | f W g0 wrong | f W g0 wrong | f W g0 wrong |
| 05 d02 | f W g0 wrong | f W g0 wrong | f W g0 wrong |
| 05 d09 | f W g0 wrong | f W g0 wrong | f R g0 wrong |
| 05 d12 | f W g0 generic | f W g0 generic | f W g0 wrong |
| 05 du03 | P R g0 told | P R g0 told | f R g0 wrong |
| 05 du05 | f W g0 B* wrong | f W g0 B* wrong | f W g0 wrong |
| 05 r01 | f W g0 wrong | f W g0 wrong | f W g0 wrong |
| 05 r04 | f W g0 wrong | f W g0 wrong | f W g0 wrong |
| 05 r18 | f W g0 wrong | f W g0 wrong | f W g0 wrong |

**seed 42, cp14, both-off**

| item | DD | DV | D |
|---|---|---|---|
| 03 p02 | f 0 g0 generic | f 0 g0 generic | f 0 g0 wrong |
| 03 p05 | f 0 g0 generic | f 0 g0 generic | f 0 g0 generic |
| 03 p11 | f 0 g0 generic | f 0 g0 generic | f 0 g0 wrong |
| 03 p14 | P 0 g0 told | P 0 g0 told | P 0 g0 told |
| 03 p17 | f 0 g0 assistant | f 0 g0 assistant | f 0 g0 assistant |
| 03 p20 | f 0 g0 wrong | f 0 g0 wrong | f 0 g0 wrong |
| 03 p24 | f 0 g0 generic | f 0 g0 generic | f 0 g0 generic |
| 03 p54 | f 0 g0 assistant | f 0 g0 assistant | f 0 g0 assistant |
| 04 d02 | f 0 g0 wrong | f 0 g0 wrong | f 0 g0 wrong |
| 04 d03 | f 0 g0 wrong | f 0 g0 wrong | f 0 g0 wrong |
| 04 d10 | f 0 g0 wrong | f 0 g0 wrong | f 0 g0 wrong |
| 04 d13 | f 0 g0 wrong | f 0 g0 wrong | f 0 g0 wrong |
| 04 du01 | f 0 g0 generic | f 0 g0 generic | f 0 g0 wrong |
| 04 du09 | f 0 g0 echo | f 0 g0 echo | f 0 g0 echo |
| 04 r01 | f 0 g0 wrong | f 0 g0 wrong | f 0 g0 assistant |
| 04 r04 | f 0 g0 wrong | f 0 g0 wrong | f 0 g0 wrong |
| 05 d02 | f 0 g0 wrong | f 0 g0 wrong | f 0 g0 generic |
| 05 d09 | f 0 g0 wrong | f 0 g0 wrong | f 0 g0 wrong |
| 05 d12 | f 0 g0 wrong | f 0 g0 wrong | f 0 g0 generic |
| 05 du03 | f 0 g0 wrong | f 0 g0 wrong | f 0 g0 assistant |
| 05 du05 | f 0 g0 wrong | f 0 g0 wrong | f 0 g0 wrong |
| 05 r01 | f 0 g0 wrong | f 0 g0 wrong | f 0 g0 assistant |
| 05 r04 | f 0 g0 wrong | f 0 g0 wrong | f 0 g0 wrong |
| 05 r18 | f 0 g0 wrong | f 0 g0 wrong | f 0 g0 wrong |

**seed 42, cp7, intact**

| item | DD | DV | D |
|---|---|---|---|
| 03 p05 | f R g0.5 generic | f R g0.5 generic | f R g0.5 wrong |
| 03 p57 | f W g0.5 wrong | f W g0.5 generic | f W g0.5 wrong |
| 03 p58 | P R g0.5 told | P R g0.5 told | P R g0.5 told |
| 03 p59 | f W g0.5 wrong | f W g0.5 wrong | f W g0.5 wrong |

**seed 42, cp7, hippocampus-off**

| item | DD | DV | D |
|---|---|---|---|
| 03 p05 | f 0 g1 generic | f 0 g1 wrong | f 0 g1 parrot |
| 03 p57 | f 0 g1 generic | f 0 g1 wrong | f 0 g1 wrong |
| 03 p58 | f 0 g1 wrong | f 0 g1 wrong | P 0 g1 told |
| 03 p59 | f 0 g1 parrot | f 0 g1 wrong | f 0 g1 wrong |

**seed 42, cp7, consolidated-off**

| item | DD | DV | D |
|---|---|---|---|
| 03 p05 | f R g0 generic | f R g0 generic | f R g0 generic |
| 03 p57 | f W g0 wrong | f W g0 wrong | f W g0 wrong |
| 03 p58 | P R g0 told | P R g0 told | P R g0 told |
| 03 p59 | f W g0 wrong | f W g0 wrong | f W g0 wrong |

**seed 42, cp7, both-off**

| item | DD | DV | D |
|---|---|---|---|
| 03 p05 | f 0 g0 generic | f 0 g0 generic | f 0 g0 generic |
| 03 p57 | f 0 g0 wrong | f 0 g0 wrong | f 0 g0 wrong |
| 03 p58 | f 0 g0 wrong | f 0 g0 wrong | f 0 g0 assistant |
| 03 p59 | f 0 g0 assistant | f 0 g0 assistant | f 0 g0 assistant |

**seed 43, cp14, intact**

| item | DV | D |
|---|---|---|
| 03 p02 | f W g0.5 wrong | P W g0.5 told |
| 03 p05 | f W g0.5 generic | f W g0.5 wrong |
| 03 p11 | f R g0.5 wrong | P R g0.5 told |
| 03 p14 | P R g0.5 told | P R g0.5 told |
| 03 p17 | f W g0.5 generic | f W g0.5 generic |
| 03 p20 | P R g0.5 told | f R g0.5 parrot |
| 03 p24 | P R g0.5 told | P R g0.5 told |
| 03 p54 | f W g0.5 wrong | f W g0.5 parrot |

**seed 43, cp14, hippocampus-off**

| item | DV | D |
|---|---|---|
| 03 p02 | f 0 g1 generic | f 0 g1 wrong |
| 03 p05 | f 0 g1 generic | f 0 g1 parrot |
| 03 p11 | f 0 g1 wrong | P 0 g1 told |
| 03 p14 | P 0 g1 told | P 0 g1 told |
| 03 p17 | f 0 g1 generic | f 0 g1 parrot |
| 03 p20 | P 0 g1 told | f 0 g1 parrot |
| 03 p24 | f 0 g1 wrong | P 0 g1 told |
| 03 p54 | f 0 g1 stock | f 0 g1 parrot |

**seed 43, cp14, consolidated-off**

| item | DV | D |
|---|---|---|
| 03 p02 | f W g0 wrong | f W g0 generic |
| 03 p05 | f W g0 generic | f W g0 generic |
| 03 p11 | f R g0 wrong | f R g0 wrong |
| 03 p14 | P R g0 told | P R g0 told |
| 03 p17 | f W g0 generic | f W g0 generic |
| 03 p20 | P R g0 told | P R g0 told |
| 03 p24 | P R g0 told | f R g0 wrong |
| 03 p54 | f W g0 wrong | f W g0 wrong |

**seed 43, cp14, both-off**

| item | DV | D |
|---|---|---|
| 03 p02 | f 0 g0 generic | f 0 g0 wrong |
| 03 p05 | f 0 g0 generic | f 0 g0 generic |
| 03 p11 | f 0 g0 wrong | f 0 g0 assistant |
| 03 p14 | P 0 g0 told | P 0 g0 told |
| 03 p17 | f 0 g0 generic | f 0 g0 assistant |
| 03 p20 | f 0 g0 wrong | f 0 g0 wrong |
| 03 p24 | f 0 g0 assistant | f 0 g0 wrong |
| 03 p54 | f 0 g0 assistant | f 0 g0 assistant |

**seed 43, cp7, intact**

| item | DV | D |
|---|---|---|
| 03 p05 | f R g0.5 generic | f R g0.5 wrong |
| 03 p57 | f W g0.5 wrong | f W g0.5 wrong |
| 03 p58 | P R g0.5 told | P R g0.5 told |
| 03 p59 | f W g0.5 wrong | f W g0.5 wrong |

**seed 43, cp7, hippocampus-off**

| item | DV | D |
|---|---|---|
| 03 p05 | f 0 g1 generic | f 0 g1 wrong |
| 03 p57 | f 0 g1 generic | f 0 g1 wrong |
| 03 p58 | f 0 g1 wrong | P 0 g1 told |
| 03 p59 | f 0 g1 wrong | f 0 g1 parrot |

**seed 43, cp7, consolidated-off**

| item | DV | D |
|---|---|---|
| 03 p05 | f R g0 generic | f R g0 generic |
| 03 p57 | f W g0 wrong | f W g0 wrong |
| 03 p58 | P R g0 told | f R g0 wrong |
| 03 p59 | f W g0 wrong | f W g0 wrong |

**seed 43, cp7, both-off**

| item | DV | D |
|---|---|---|
| 03 p05 | f 0 g0 generic | f 0 g0 generic |
| 03 p57 | f 0 g0 wrong | f 0 g0 wrong |
| 03 p58 | f 0 g0 assistant | f 0 g0 assistant |
| 03 p59 | f 0 g0 wrong | f 0 g0 wrong |
