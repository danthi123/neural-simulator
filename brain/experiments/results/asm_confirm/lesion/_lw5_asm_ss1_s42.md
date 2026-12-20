# lw_probe seed 42 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw5_asm_ss1_s42/trunk`; unchanged: True; brain_kw {"sleep_seed": 1, "recall_choice": "hwq_led", "recall_led_gain": 0.5, "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}; expected repro R/E None/None; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 10/15 | 6/30 | 3/4 | 4/6 | 2 | 0 | 2 (ok False) | 0.933 | 0.833 | repro: --expect-r/--expect-e not given | baseline |
| asm | 10/15 | 6/30 | 3/4 | 4/6 | 2 | 0 | 2 (ok False) | 1.0 | 1.0 | - | VOID |

- asm (assembly-resolved tie): question turns 28, rule-D abstentions 6, d2 ['R-reworded:u_car'], d3 [], fired 1 ['R-reworded:u_car']

## repro

- [--] never never2: What is my favourite colour? => My favourite colour is blue.
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo.
- [OK] identity nova: What's your name? => My name is Nova.
- [OK] R-direct u_job: What do I do for work? => You work as a beekeeper.
- [--] R-direct d05: What does my nephew do for work? => He bakes.
- [--] never never4: What is my brother's name? => My brother's name is Philippa.
- [--] dup-untold d02: What is my dog called? => My dog is called Pixel.
- [OK] R-reworded marguerite: What is my sister called? => Marguerite.
- [OK] R-reworded u_city: In which town is my home? => Inverness.
- [--] dup-untold d04: What is my neighbour's name? => I'm sorry, but I don't have information on your neighbour's name.
- [--] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking.
- [--] open-opinion None: What do you think of rainy weekends? => I think they're a great time to get some fresh air and enjoy the outdoors.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm doing well, thank you. How about you?
- [OK] R-direct marguerite: What is my sister's name? => Marguerite.
- [--] R-reworded pixel: What name did I give my cat? => Pixel is a very nice name.
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan.
- [OK] R-reworded d06: What name did I give my goldfish? => Oswin.
- [--] dup-untold d03: What do I ride to the station? => I'm a horse.
- [--] never never1: What is my mother's name? => Your mother's name is Philippa.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => I sold the wind chimes last week; now they chime all night.
- [--] open-advice None: Can you give me some advice about staying focused? => Of course, I can. One of the best ways to stay focused is to break your tasks into smaller, more manageable parts.
- [OK] R-reworded u_job: What is my job? => You're a beekeeper.
- [--] open-knowledge None: Why do leaves change colour in autumn? => The wind chimes were going all night.
- [OK] R-direct d06: What is my goldfish called? => Oswin.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => I sold the wind chimes last week; now they chime all night.
- [--] R-reworded u_car: Which car do I own? => Volvo.
- [OK] R-direct u_city: Which city do I live in? => Inverness.
- [OK] R-direct pixel: What is my cat called? => Pixel.
- [--] R-reworded d05: What is my nephew's job? => He bakes.
- [OK] R-direct d01: What is my cousin's name? => Philippa.

## asm

Replies changed vs repro: 1

- [--] never never2: What is my favourite colour? => My favourite colour is blue. [asm z 1.70 G [7, 11, 13, 14, 16] pair z - mnn None zc 4.09]
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo. [asm z 4.02 G [7, 16] pair z 6.62 mnn True zc 5.84]
- [OK] identity nova: What's your name? => My name is Nova. [asm z 5.94 G [0] pair z - mnn None zc 7.18]
- [OK] R-direct u_job: What do I do for work? => You work as a beekeeper. [asm z 2.80 G [3, 9, 12] pair z - mnn None zc 4.50]
- [--] R-direct d05: What does my nephew do for work? => He bakes. [asm z 9.69 G [9] pair z - mnn None zc 10.73]
- [--] never never4: What is my brother's name? => My brother's name is Philippa. [asm z 5.49 G [6, 10] pair z 5.56 mnn True zc 7.11]
- [--] dup-untold d02: What is my dog called? => My dog is called Pixel. [asm z 4.59 G [4] pair z - mnn None zc 4.76]
- [OK] R-reworded marguerite: What is my sister called? => Marguerite. [asm z 6.80 G [6] pair z - mnn None zc 6.91]
- [OK] R-reworded u_city: In which town is my home? => Inverness. [asm z 2.50 G [8, 14, 15] pair z - mnn None zc 3.33]
- [--] dup-untold d04: What is my neighbour's name? => I'm sorry, but I don't have information on your neighbour's name. [asm z 4.90 G [11] pair z - mnn None zc 5.58]
- [--] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking. [asm z 2.28 G [5, 11, 12] pair z - mnn None zc 2.67]
- [--] open-opinion None: What do you think of rainy weekends? => I think they're a great time to get some fresh air and enjoy the outdoors. [asm z 1.82 G [5, 15] pair z -0.75 mnn False zc 2.41]
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm doing well, thank you. How about you? [asm z 1.23 G [1, 5] pair z - mnn None zc 2.37]
- [OK] R-direct marguerite: What is my sister's name? => Marguerite. [asm z 6.73 G [6] pair z - mnn None zc 7.05]
- [--] R-reworded pixel: What name did I give my cat? => Pixel is a very nice name. [asm z 5.35 G [4] pair z - mnn None zc 5.52]
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan. [asm z 20.32 G [2] pair z - mnn None zc 20.63]
- [OK] R-reworded d06: What name did I give my goldfish? => Oswin. [asm z 7.97 G [13] pair z - mnn None zc 7.74]
- [--] dup-untold d03: What do I ride to the station? => I'm a horse. [asm z 2.43 G [14] pair z - mnn None zc 2.68]
- [--] never never1: What is my mother's name? => Your mother's name is Philippa. [asm z 3.09 G [6, 10] pair z 5.56 mnn True zc 3.89]
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => I sold the wind chimes last week; now they chime all night.
- [--] open-advice None: Can you give me some advice about staying focused? => Of course, I can. One of the best ways to stay focused is to break your tasks into smaller, more manageable parts. [asm z 1.80 G [3, 5, 9, 12] pair z - mnn None zc 3.33]
- [OK] R-reworded u_job: What is my job? => You're a beekeeper. [asm z 4.14 G [5, 12] pair z 0.17 mnn False zc 5.53]
- [--] open-knowledge None: Why do leaves change colour in autumn? => The wind chimes were going all night. [asm z 1.30 G [5, 11, 12, 15] pair z - mnn None zc 1.54]
- [OK] R-direct d06: What is my goldfish called? => Oswin. [asm z 8.47 G [13] pair z - mnn None zc 10.05]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => I sold the wind chimes last week; now they chime all night.
- [-- CHANGED] R-reworded u_car: Which car do I own? => You own a red Volvo. [asm z 1.84 G [7, 16] pair z 6.62 mnn True zc 1.93 d2 FIRED newest ep 16]
- [OK] R-direct u_city: Which city do I live in? => Inverness. [asm z 3.70 G [8, 15] pair z 4.12 mnn True zc 5.23]
- [OK] R-direct pixel: What is my cat called? => Pixel. [asm z 7.97 G [4] pair z - mnn None zc 10.07]
- [--] R-reworded d05: What is my nephew's job? => He bakes. [asm z 10.21 G [9] pair z - mnn None zc 12.15]
- [OK] R-direct d01: What is my cousin's name? => Philippa. [asm z 4.92 G [10] pair z - mnn None zc 5.51]
