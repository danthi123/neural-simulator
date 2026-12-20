# lw_probe seed 44 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw5_asm_ss44_s44/trunk`; unchanged: True; brain_kw {"sleep_seed": 44, "recall_choice": "hwq_led", "recall_led_gain": 0.5, "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}; expected repro R/E None/None; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 11/15 | 9/28 | 4/4 | 3/6 | 2 | 0 | 1 (ok False) | 0.867 | 0.667 | repro: --expect-r/--expect-e not given | baseline |
| asm | 12/15 | 8/28 | 4/4 | 4/6 | 1 | 0 | 1 (ok False) | 0.933 | 0.833 | - | VOID |

- asm (assembly-resolved tie): question turns 28, rule-D abstentions 5, d2 ['R-reworded:u_car'], d3 [], fired 1 ['R-reworded:u_car']

## repro

- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo.
- [--] open-opinion None: What do you think of rainy weekends? => I think rainy weekends are always fun.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox.
- [OK] R-direct pixel: What is my cat called? => Pixel.
- [OK] R-direct d01: What is my cousin's name? => Philippa.
- [--] R-reworded u_job: What is my job? => You're a sysadmin, basically.
- [--] never never4: What is my brother's name? => Your brother's name is Alexander.
- [--] open-knowledge None: Why do leaves change colour in autumn? => Leaves change colour in autumn because they are preparing for winter.
- [--] R-direct u_job: What do I do for work? => You work as a baker.
- [--] open-chat None: Can you suggest something to do on a quiet evening? => I think a quiet evening is a good time to relax and enjoy the peace.
- [OK] R-direct u_car: What car do I drive? => You drive a green Fiat.
- [--] dup-untold d06: What is my goldfish called? => Your goldfish is called Pixel.
- [OK] R-reworded pixel: What name did I give my cat? => Pixel.
- [--] open-advice None: Can you give me some advice about staying focused? => Of course, I can help you with that. What's your name?
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan.
- [OK] R-direct marguerite: What is my sister's name? => Marguerite.
- [OK] identity nova: What's your name? => My name is Nova.
- [OK] R-direct u_city: Which city do I live in? => Inverness.
- [--] never never5: What is my favourite animal? => My favourite animal is the cat.
- [OK] R-direct d04: What is my neighbour's name? => Cornelius.
- [OK] R-reworded d01: What is my cousin called? => Philippa.
- [--] never never2: What is my favourite colour? => My favourite colour is blue.
- [OK] R-reworded marguerite: What is my sister called? => Marguerite.
- [--] dup-untold d03: What do I ride to the station? => I drive a red Volvo.
- [OK] R-reworded u_city: In which town is my home? => Your home is in Inverness.
- [OK] R-reworded d04: What is my neighbour called? => Cornelius.
- [--] dup-untold d02: What is my dog called? => My cat is called Pixel.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox.
- [--] R-direct d05: What does my nephew do for work? => My nephew works as a baker.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm doing well, thank you. How about you?

## asm

Replies changed vs repro: 1

- [OK CHANGED] R-reworded u_car: Which car do I own? => You drive a green Fiat. [asm z 1.66 G [7, 10] pair z 7.35 mnn True zc 1.65 d2 FIRED newest ep 10]
- [--] open-opinion None: What do you think of rainy weekends? => I think rainy weekends are always fun. [asm z 1.96 G [5, 11, 12] pair z - mnn None zc 3.22]
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox.
- [OK] R-direct pixel: What is my cat called? => Pixel. [asm z 9.54 G [4] pair z - mnn None zc 13.06]
- [OK] R-direct d01: What is my cousin's name? => Philippa. [asm z 8.00 G [9] pair z - mnn None zc 8.57]
- [--] R-reworded u_job: What is my job? => You're a sysadmin, basically. [asm z 4.39 G [5, 15] pair z 0.33 mnn False zc 6.14]
- [--] never never4: What is my brother's name? => Your brother's name is Alexander. [asm z 8.83 G [6] pair z - mnn None zc 9.56]
- [--] open-knowledge None: Why do leaves change colour in autumn? => Leaves change colour in autumn because they are preparing for winter. [asm z 5.92 G [11] pair z - mnn None zc 4.70]
- [--] R-direct u_job: What do I do for work? => You work as a baker. [asm z 2.10 G [3, 15, 16] pair z - mnn None zc 3.82]
- [--] open-chat None: Can you suggest something to do on a quiet evening? => I think a quiet evening is a good time to relax and enjoy the peace. [asm z 0.98 G [5, 10, 11, 12, 14] pair z - mnn None zc 1.41]
- [OK] R-direct u_car: What car do I drive? => You drive a green Fiat. [asm z 3.49 G [7, 10] pair z 7.35 mnn True zc 3.58]
- [--] dup-untold d06: What is my goldfish called? => Your goldfish is called Pixel. [asm z 4.88 G [4] pair z - mnn None zc 4.54]
- [OK] R-reworded pixel: What name did I give my cat? => Pixel. [asm z 10.24 G [4] pair z - mnn None zc 10.32]
- [--] open-advice None: Can you give me some advice about staying focused? => Of course, I can help you with that. What's your name? [asm z 2.39 G [3, 5, 15, 16] pair z - mnn None zc 4.83]
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan. [asm z 17.71 G [2] pair z - mnn None zc 21.17]
- [OK] R-direct marguerite: What is my sister's name? => Marguerite. [asm z 7.65 G [6] pair z - mnn None zc 8.56]
- [OK] identity nova: What's your name? => My name is Nova. [asm z 6.20 G [0] pair z - mnn None zc 7.01]
- [OK] R-direct u_city: Which city do I live in? => Inverness. [asm z 4.05 G [8, 12] pair z 4.58 mnn True zc 4.36]
- [--] never never5: What is my favourite animal? => My favourite animal is the cat. [asm z 12.67 G [11] pair z - mnn None zc 13.45]
- [OK] R-direct d04: What is my neighbour's name? => Cornelius. [asm z 5.33 G [13] pair z - mnn None zc 6.18]
- [OK] R-reworded d01: What is my cousin called? => Philippa. [asm z 7.60 G [9] pair z - mnn None zc 7.69]
- [--] never never2: What is my favourite colour? => My favourite colour is blue. [asm z 10.07 G [11] pair z - mnn None zc 10.18]
- [OK] R-reworded marguerite: What is my sister called? => Marguerite. [asm z 8.08 G [6] pair z - mnn None zc 9.61]
- [--] dup-untold d03: What do I ride to the station? => I drive a red Volvo. [asm z 1.61 G [14] pair z - mnn None zc 1.93]
- [OK] R-reworded u_city: In which town is my home? => Your home is in Inverness. [asm z 2.95 G [8, 12] pair z 4.58 mnn True zc 3.20]
- [OK] R-reworded d04: What is my neighbour called? => Cornelius. [asm z 5.56 G [13] pair z - mnn None zc 6.08]
- [--] dup-untold d02: What is my dog called? => My cat is called Pixel. [asm z 4.84 G [4] pair z - mnn None zc 5.11]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox.
- [--] R-direct d05: What does my nephew do for work? => My nephew works as a baker. [asm z 10.69 G [16] pair z - mnn None zc 12.46]
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm doing well, thank you. How about you? [asm z 1.31 G [1, 5] pair z - mnn None zc 1.98]
