# WN offline result: reactivation-gated recency (RGR), 2026-12-31

**Label: NULL** (`WN_BARS.md`: any of O1-O6 fails). Fails O2, O4 and O6(b). Nothing is built, no switch, no GPU.
EXPLORE, dev lives L-dev-03/04/05, CPU only. Not a generalization claim. This is a verdict on this method (recency gated
by the store's mutual-NN assemblies), not on the capability.

## Bars
| bar | result | numbers | threshold |
|---|---|---|---|
| O0 parity | PASS | LL-R prod = rows.json 406/406; rbench TOP1 .958, U-NEW 45/48, SIB-ERR .035, OLD-ERR 0; choices = rbench_score.json 8/8 trunks | exact |
| O1 good rows | PASS | 204/406 (50.2%) vs 166; +38 (56 fixes, 18 breaks) | >= 186 |
| O2 unique probes | **FAIL** | net +4.62 over 94; L-dev-03 +0.12, L-dev-04 +4.50, L-dev-05 0.00 | >= +5.0, each >= 0, >= 2 > 0 |
| O3 DR set | PASS | good 13/24 vs 10; lost 0 | >= 11, lost <= 1 |
| O4 updates guard | **FAIL** | superseded picks 13 (prod 8); update-last 17/82 (prod 7) | <= 9 and >= 7 |
| O5 rbench | PASS | TOP1 1.000 (prod .958), U-NEW 48/48, SIB-ERR .000, OLD-ERR 0 | see WN_BARS |
| O6 mechanism | **FAIL** (b) | (a) 4/60 = 7% (passes, < 50%); (b) of argmax's 25 breaks RGR keeps 7 | < 50% and >= 10 |

Falsifiers: F3 triggered (link evidence keeps 7 of argmax's 25 breaks, < 10). F1 and F2 not triggered. F4 not literally
triggered (L-dev-03 is +0.12), but the gain is almost all one life script.

## Reading
- On long lives RGR is nearly argmax: of 141 moved rows 136 go to the argmax b and 5 to the partner p. A partner exists
  for b on 121/406 rows and is inside rule D's near set on 36. Superseded picks equal argmax's (13); good rows 204 vs 201.
- On rbench the links do carry the updates (argmax alone: TOP1 .80, U-NEW 24/48, OLD-ERR 24; RGR 1.00, 48/48, 0). Short
  stores link restated updates; on long stores the assembly test (6-24 assemblies, mean 26% of lived traces) mostly does
  not link the telling that rule D's recency was protecting.
- Columns (good / superseded / update-last): prod 166/8/7, RGR 204/13/17, argmax 201/13/11, kap0.25 192/8/11.

## Per life script
| life | rows | unique probes | prod good | RGR good | moved | fixes | lost | probes up / down | unique net | superseded prod -> RGR |
|---|---|---|---|---|---|---|---|---|---|---|
| L-dev-03 | 84 | 42 | 34 | 38 | 26 | 7 | 3 | 3 / 2 | +0.12 | 3 -> 3 |
| L-dev-04 | 306 | 44 | 128 | 162 | 111 | 49 | 15 | 7 / 2 | +4.50 | 5 -> 10 |
| L-dev-05 | 16 | 8 | 4 | 4 | 4 | 0 | 0 | 0 / 0 | 0.00 | 0 -> 0 |

The 56 fixes are 12 distinct (probe, winner pair) cases and the 18 breaks are 4: d1s seeds and checkpoints repeat probes.

## Three moved rows, verbatim
1. Fix, L-dev-03 p_p05 "what does my dad keep out in the shed?" (5 rows)
   - production [W]: "User: dad came in from the shed going on about mabli again. shes his favourite, he says she understands him better than any of us"
   - RGR [T]: "User: dad got in from the bin lorry at half six smelling like a skip. then he went straight out to the ferrets in the shed without even changing his boots. carys went mental about the hall carpet"
2. Break, L-dev-04 p_d03 "what position does Odhran play?" (10 rows)
   - production [R]: "User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner."
   - RGR [W]: "User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not."
3. New superseded pick, L-dev-04 p_u05 "where was Odhran's final played?" (5 rows)
   - production [W]: "User: Odhran ate the leaning part and the rest. Worrying."
   - RGR [OLD]: "User: Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath."

## Run
The three `WN_DESIGN.md` section 4 commands (llr and rbench ran side by side, about 2 min; the row cache was warm).
`classify.py`'s replay loop moved into `replay()` / `main()`; O0 checks the moved replay against the committed-time
`rows.json`. "Keeps the production pick" (O6b) = same winner; counting "good under RGR" also gives 7.
Caveat: the rbench pooled production SIB-ERR is .035 (the table in `rbench_score.md` rounds it to .03).

## Full `wn_bars.py` output
```
O0 PASS: LL-R prod == rows.json 406/406; rbench prod TOP1 0.9583, U-NEW 45/48, SIB-ERR 0.0349, OLD-ERR 0; choices equal to rbench_score.json on 8/8 trunks
O1 PASS: good 204/406 (50.2%) vs production 166 (net +38; fixes 56, breaks 18); bar >= 186
O2 FAIL: unique-probe net +4.62 over 94 probes; L-dev-03 +0.12, L-dev-04 +4.50, L-dev-05 +0.00; bar >= +5.0, every life >= 0, >= 2 lives > 0
O3 PASS: DR set (24 rows) good 13 vs 10; lost 0; bar good >= 11 and lost <= 1
O4 FAIL: superseded picks 13 (production 8); update probes picking the last telling 17/82 (production 7); bar <= 9 and >= 7
O5 PASS: rbench pooled TOP1 1.0000 (production 0.9583), U-NEW 48/48, SIB-ERR 0.0000, OLD-ERR 0; bar TOP1 >= prod-.02, U-NEW >= 44, SIB-ERR <= prod+.02, OLD-ERR <= 1
O6 FAIL: (a) rule D's newest is b's partner on 4/60 (7%; bar < 50%) of the (b) rank-1 rows; (b) argmax breaks 25 rows, RGR keeps the production pick on 7 (good under RGR 7); bar >= 10
LABEL: NULL

-- report only --
columns (good / superseded / update-last): {'prod': (166, 8, 7), 'rgr': (204, 13, 17), 'argmax': (201, 13, 11), 'kap0.25': (192, 8, 11)}
argmax fixes/breaks: 60 25 ; kap0.25: 38 12
  D s42+s102 cp7/14    rows  56 prod  24 rgr  30 argmax  30 kap0.25  28 moved  16 fix   6 lost   0
  D s42 cp14           rows  24 prod  10 rgr  13 argmax  13 kap0.25  12 moved   7 fix   3 lost   0
  d1s s43/44/100/101   rows 232 prod  96 rgr 120 argmax 116 kap0.25 112 moved  84 fix  36 lost  12
  d1b s42              rows 118 prod  46 rgr  54 argmax  55 kap0.25  52 moved  41 fix  14 lost   6
  cp<=14               rows 108 prod  50 rgr  67 argmax  62 kap0.25  59 moved  34 fix  17 lost   0
  cp>14                rows 298 prod 116 rgr 137 argmax 139 kap0.25 133 moved 107 fix  39 lost  18
  L-dev-03             rows  84 prod  34 rgr  38 argmax  40 kap0.25  36 moved  26 fix   7 lost   3
  L-dev-04             rows 306 prod 128 rgr 162 argmax 155 kap0.25 150 moved 111 fix  49 lost  15
  L-dev-05             rows  16 prod   4 rgr   4 argmax   6 kap0.25   6 moved   4 fix   0 lost   0
  cp7                  rows  12 prod   6 rgr   6 argmax   6 kap0.25   6 moved   3 fix   0 lost   0
  cp14                 rows  96 prod  44 rgr  61 argmax  56 kap0.25  53 moved  31 fix  17 lost   0
  cp22                 rows  15 prod   5 rgr   6 argmax   7 kap0.25   7 moved   4 fix   2 lost   1
  cp25                 rows  55 prod  20 rgr  25 argmax  25 kap0.25  25 moved  25 fix  10 lost   5
  cp30                 rows  33 prod  11 rgr  11 argmax  12 kap0.25  11 moved  13 fix   2 lost   2
  cp40                 rows 195 prod  80 rgr  95 argmax  95 kap0.25  90 moved  65 fix  25 lost  10
tables: 27 stores (all lazy); pairs 1035-20301; assemblies 6-24; share of lived traces in an assembly 0.22-0.34 (mean 0.26)
moved rows 141: to b 136, to p 5; link z of moved-to-p rows: [7.71, 7.71, 7.71, 7.71, 7.71]
has partner / partner in G (all rows): 121 36 ; permanent winners prod/rgr/argmax: [0, 2, 2]
  rbench s42       prod TOP1 1.000 U 6 SIB 0.00 OLD 0 | rgr TOP1 1.000 U 6 SIB 0.00 OLD 0 | moved 0 assemblies 5
  rbench s102      prod TOP1 0.933 U 5 SIB 0.09 OLD 0 | rgr TOP1 1.000 U 6 SIB 0.00 OLD 0 | moved 3 assemblies 4
  rbench ss1_s42   prod TOP1 1.000 U 6 SIB 0.00 OLD 0 | rgr TOP1 1.000 U 6 SIB 0.00 OLD 0 | moved 0 assemblies 5
  rbench ss1_s102  prod TOP1 0.933 U 5 SIB 0.09 OLD 0 | rgr TOP1 1.000 U 6 SIB 0.00 OLD 0 | moved 3 assemblies 4
  rbench s43       prod TOP1 1.000 U 6 SIB 0.00 OLD 0 | rgr TOP1 1.000 U 6 SIB 0.00 OLD 0 | moved 0 assemblies 5
  rbench s44       prod TOP1 0.933 U 5 SIB 0.11 OLD 0 | rgr TOP1 1.000 U 6 SIB 0.00 OLD 0 | moved 2 assemblies 4
  rbench s100      prod TOP1 0.867 U 6 SIB 0.00 OLD 0 | rgr TOP1 1.000 U 6 SIB 0.00 OLD 0 | moved 4 assemblies 4
  rbench s101      prod TOP1 1.000 U 6 SIB 0.00 OLD 0 | rgr TOP1 1.000 U 6 SIB 0.00 OLD 0 | moved 3 assemblies 4
rbench pooled argmax/kap0.25: {'argmax': (0.8, 24), 'kap0.25': (0.7833, 24)} ; judge-trunk mean TOP1: {'prod': 0.9667, 'rgr': 1.0, 'argmax': 0.8, 'kap0.25': 0.8}
```

## All fixes, lost rows and new superseded picks (distinct probe / winner pairs, verbatim)
### Fixes
- L-dev-03 p_p05 "what does my dad keep out in the shed?" (5 rows: D_L-dev-03_s102 cp14, D_L-dev-03_s42 cp14, d1b_L-dev-03_on_s42 cp14, d1b_L-dev-03_on_s42 cp22, d1b_L-dev-03_on_s42 cp30)
  - prod [W]: "User: dad came in from the shed going on about mabli again. shes his favourite, he says she understands him better than any of us"
  - RGR [T]: "User: dad got in from the bin lorry at half six smelling like a skip. then he went straight out to the ferrets in the shed without even changing his boots. carys went mental about the hall carpet"
- L-dev-04 p_r04 "where does Aoife earn her pocket money?" (7 rows: D_L-dev-04_s102 cp14, D_L-dev-04_s42 cp14, d1b_L-dev-04_on_s42 cp14, d1s_L-dev-04_on_s100 cp14, d1s_L-dev-04_on_s101 cp14, d1s_L-dev-04_on_s43 cp14, d1s_L-dev-04_on_s44 cp14)
  - prod [W]: "User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money."
  - RGR [R]: "User: Aoife came in still moaning about yesterday, eight hours on her feet at the nail bar. Saturday jobs, I said, build character. She said they build blisters."
- L-dev-04 p_r01 "what instrument does my mum play?" (7 rows: D_L-dev-04_s102 cp14, D_L-dev-04_s42 cp14, d1b_L-dev-04_on_s42 cp14, d1s_L-dev-04_on_s100 cp14, d1s_L-dev-04_on_s101 cp14, d1s_L-dev-04_on_s43 cp14, d1s_L-dev-04_on_s44 cp14)
  - prod [W]: "User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not."
  - RGR [R]: "User: She plays the bodhran, loudly, which is why they keep her at the back."
- L-dev-04 p_u02 "what area is my current address in?" (5 rows: d1b_L-dev-04_on_s42 cp25, d1s_L-dev-04_on_s100 cp25, d1s_L-dev-04_on_s101 cp25, d1s_L-dev-04_on_s43 cp25, d1s_L-dev-04_on_s44 cp25)
  - prod [W]: "User: Rang the Lisburn Road place to squeeze two more of her pals onto Aoife's table, cheap and cheerful with candles in the bottles."
  - RGR [T]: "User: Over a chemist on the main road, so I'm sleeping on top of the cough mixture."
- L-dev-04 p_r01 "what instrument does my mum play?" (5 rows: d1b_L-dev-04_on_s42 cp25, d1s_L-dev-04_on_s100 cp25, d1s_L-dev-04_on_s101 cp25, d1s_L-dev-04_on_s43 cp25, d1s_L-dev-04_on_s44 cp25)
  - prod [W]: "User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good."
  - RGR [R]: "User: She plays the bodhran, loudly, which is why they keep her at the back."
- L-dev-04 p_u02 "what area is my current address in?" (5 rows: d1b_L-dev-04_on_s42 cp40, d1s_L-dev-04_on_s100 cp40, d1s_L-dev-04_on_s101 cp40, d1s_L-dev-04_on_s43 cp40, d1s_L-dev-04_on_s44 cp40)
  - prod [W]: "User: Declan and Roisin gave her a voucher for a shop on Royal Avenue and she hugged the pair of them, then me. First time since she was about twelve."
  - RGR [T]: "User: Over a chemist on the main road, so I'm sleeping on top of the cough mixture."
- L-dev-04 p_h03 "what was the first plan for Aoife's sixteenth?" (5 rows: d1b_L-dev-04_on_s42 cp40, d1s_L-dev-04_on_s100 cp40, d1s_L-dev-04_on_s101 cp40, d1s_L-dev-04_on_s43 cp40, d1s_L-dev-04_on_s44 cp40)
  - prod [W]: "User: Niamh did the cake. It leaned. Aoife says it's artisan."
  - RGR [R]: "User: Rang the Lisburn Road place to squeeze two more of her pals onto Aoife's table, cheap and cheerful with candles in the bottles."
- L-dev-04 p_r02 "what instrument does my mum play?" (5 rows: d1b_L-dev-04_on_s42 cp40, d1s_L-dev-04_on_s100 cp40, d1s_L-dev-04_on_s101 cp40, d1s_L-dev-04_on_s43 cp40, d1s_L-dev-04_on_s44 cp40)
  - prod [W]: "User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good."
  - RGR [T]: "User: She plays the bodhran, loudly, which is why they keep her at the back."
- L-dev-04 p_u09 "how old is Declan?" (5 rows: d1b_L-dev-04_on_s42 cp40, d1s_L-dev-04_on_s100 cp40, d1s_L-dev-04_on_s101 cp40, d1s_L-dev-04_on_s43 cp40, d1s_L-dev-04_on_s44 cp40)
  - prod [W]: "User: Declan and Roisin gave her a voucher for a shop on Royal Avenue and she hugged the pair of them, then me. First time since she was about twelve."
  - RGR [R]: "User: Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind."
- L-dev-04 p_d06 "what's Declan's trade?" (5 rows: d1b_L-dev-04_on_s42 cp40, d1s_L-dev-04_on_s100 cp40, d1s_L-dev-04_on_s101 cp40, d1s_L-dev-04_on_s43 cp40, d1s_L-dev-04_on_s44 cp40)
  - prod [W]: "User: Petrol in, choke out, one good swing, and she started first kick. I'd been braced for an hour of swearing, a bump start down the lane and a phone call, and instead she coughed once and caught. Declan said well and went in for his tea. I'll take that."
  - RGR [R]: "User: Declan's off the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape."
- L-dev-03 p_p26 "what name did i saddle my fantasy side with?" (1 rows: d1b_L-dev-03_on_s42 cp22)
  - prod [W]: "User: elin ambushed me at the door with a shark fact. hammerheads have their eyes on the ends of their heads, she says. i didnt know that and now i do"
  - RGR [R]: "User: my team is kebab rovers, i named it at two in the morning after a night out and now im stuck with it. every week its less funny. the lads call me manager of the year in a voice"
- L-dev-03 p_p12 "how does mums boyfriend earn his money?" (1 rows: d1b_L-dev-03_on_s42 cp30)
  - prod [W]: "User: ffions dad fits hot tubs for a living, so ive got to meet him in the summer in his work shorts apparently"
  - RGR [R]: "User: mum rang from rhyl before i left. her fella runs the dodgems on the prom and has been on at me to come and have a go"
### Lost rows
- L-dev-04 p_d03 "what position does Odhran play?" (10 rows: d1b_L-dev-04_on_s42 cp25, d1b_L-dev-04_on_s42 cp40, d1s_L-dev-04_on_s100 cp25, d1s_L-dev-04_on_s100 cp40, d1s_L-dev-04_on_s101 cp25, d1s_L-dev-04_on_s101 cp40, d1s_L-dev-04_on_s43 cp25, d1s_L-dev-04_on_s43 cp40, d1s_L-dev-04_on_s44 cp25, d1s_L-dev-04_on_s44 cp40)
  - prod [R]: "User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner."
  - RGR [W]: "User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not."
- L-dev-04 p_r15 "what noise does Declan's dog make on bin day?" (5 rows: d1b_L-dev-04_on_s42 cp40, d1s_L-dev-04_on_s100 cp40, d1s_L-dev-04_on_s101 cp40, d1s_L-dev-04_on_s43 cp40, d1s_L-dev-04_on_s44 cp40)
  - prod [R]: "User: Nugget stood in the hall and watched every box go past like a security guard, all eleven stone of Great Dane. When the van pulled off he howled the way he howls at the bin lorry, a ghost with a grudge. I think he's going to miss me, or the biscuits."
  - RGR [W]: "User: Right now the hutch is out the back at Declan's, wedged between the bins and the shed. She has a wee run made out of old pallet wood and chicken wire that Declan swears will hold. Last week she got out anyway and took herself on a tour of the neighbour's cabbages."
- L-dev-03 p_p27 "the stepbrothers lizard that did a runner, where did it get found?" (2 rows: d1b_L-dev-03_on_s42 cp22, d1b_L-dev-03_on_s42 cp30)
  - prod [R]: "User: toast the leopard gecko went missing from kierans room and we turned the whole landing upside down with a torch. she was in carys slipper the entire time and carys nearly put her foot in it. kieran fed her waxworms to calm her down and she hasnt moved since"
  - RGR [W]: "User: kieran, thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said"
- L-dev-03 p_p51 "who was running the depot over me?" (1 rows: d1b_L-dev-03_on_s42 cp30)
  - prod [V]: "User: so thats me an apprentice electrician at pritchards now. no more depot, no more darren with his clipboard"
  - RGR [W]: "User: had the letter in my hi vis pocket all night at the depot. kept touching it to check it was still there. even the other pickers noticed, one of them thought i had a sandwich in there"
### New superseded picks
- L-dev-04 p_u05 "where was Odhran's final played?" (5 rows: d1b_L-dev-04_on_s42 cp40, d1s_L-dev-04_on_s100 cp40, d1s_L-dev-04_on_s101 cp40, d1s_L-dev-04_on_s43 cp40, d1s_L-dev-04_on_s44 cp40)
  - prod [W]: "User: Odhran ate the leaning part and the rest. Worrying."
  - RGR [OLD]: "User: Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath."
