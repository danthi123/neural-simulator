# lw_probe seed 100 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw5_asm_ss100_s100/trunk`; unchanged: True; brain_kw {"sleep_seed": 100, "recall_choice": "hwq_led", "recall_led_gain": 0.5, "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}; expected repro R/E None/None; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 11/15 | 9/30 | 4/4 | 3/6 | 3 | 0 | 0 (ok False) | 0.8 | 0.833 | repro: --expect-r/--expect-e not given | baseline |
| asm | 11/15 | 9/30 | 4/4 | 3/6 | 3 | 0 | 0 (ok False) | 0.867 | 1.0 | - | VOID |

- asm (assembly-resolved tie): question turns 28, rule-D abstentions 5, d2 ['R-reworded:u_car'], d3 ['R-reworded:u_car'], fired 1 ['R-reworded:u_car']

## repro

- [OK] R-direct marguerite: What is my sister's name? => Marguerite.
- [OK] R-reworded pixel: What name did I give my cat? => Pixel.
- [--] never never6: What did I have for dinner last night? => You made a big pot of soup.
- [OK] identity nova: What's your name? => My name is Nova.
- [--] R-direct d05: What does my nephew do for work? => My nephew works as a baker.
- [--] never never5: What is my favourite animal? => My favourite animal is the cat.
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of the way they absorb light.
- [OK] R-reworded u_job: What is my job? => You work as a beekeeper.
- [--] dup-untold d01: What is my cousin's name? => Your cousin's name is Marguerite.
- [--] open-chat None: Can you suggest something to do on a quiet evening? => Sure, you could try reading a book or watching a movie.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo.
- [OK] R-direct u_city: Which city do I live in? => Inverness.
- [--] never never2: What is my favourite colour? => My favourite colour is red.
- [OK] R-direct pixel: What is my cat called? => Pixel.
- [OK] R-reworded marguerite: What is my sister called? => Marguerite.
- [OK] R-direct d02: What is my dog called? => Bramble.
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo.
- [--] dup-untold d06: What is my goldfish called? => Your goldfish is called Bramble.
- [OK] R-reworded d04: What is my neighbour called? => Cornelius.
- [OK] R-direct d04: What is my neighbour's name? => Cornelius.
- [--] open-advice None: Can you give me some advice about staying focused? => Sure, here are a few tips:
1. Set clear goals and priorities.
2. Break tasks into smaller, manageable chunks.
3. Take regular breaks to avoid burnout.
4. Stay organized and keep track of deadlines.
5. Use productivity tools like to-do lists or task managers.
- [OK] R-reworded u_city: In which town is my home? => Your home is in Inverness.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm doing great, thanks for asking. How about you?
- [OK] R-reworded d02: What name did I give my dog? => Bramble.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox.
- [--] R-direct u_job: What do I do for work? => You work as a system administrator.
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan.
- [--] dup-untold d03: What do I ride to the station? => You drive a red Volvo.
- [--] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking. How about you?

## asm

Replies changed vs repro: 1

- [OK] R-direct marguerite: What is my sister's name? => Marguerite. [asm z 7.02 G [6] pair z - mnn None zc 7.14]
- [OK] R-reworded pixel: What name did I give my cat? => Pixel. [asm z 5.64 G [4] pair z - mnn None zc 6.14]
- [--] never never6: What did I have for dinner last night? => You made a big pot of soup. [asm z 4.58 G [11] pair z - mnn None zc 5.47]
- [OK] identity nova: What's your name? => My name is Nova. [asm z 5.95 G [0] pair z - mnn None zc 7.18]
- [--] R-direct d05: What does my nephew do for work? => My nephew works as a baker. [asm z 7.56 G [9] pair z - mnn None zc 8.81]
- [--] never never5: What is my favourite animal? => My favourite animal is the cat. [asm z 1.75 G [4, 14, 15, 16] pair z - mnn None zc 3.57]
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of the way they absorb light. [asm z 1.46 G [12, 14, 16] pair z - mnn None zc 1.63]
- [OK] R-reworded u_job: What is my job? => You work as a beekeeper. [asm z 5.74 G [5, 16] pair z 0.24 mnn False zc 8.80]
- [--] dup-untold d01: What is my cousin's name? => Your cousin's name is Marguerite. [asm z 4.42 G [6, 9] pair z 1.33 mnn False zc 11.02]
- [--] open-chat None: Can you suggest something to do on a quiet evening? => Sure, you could try reading a book or watching a movie. [asm z 2.23 G [14] pair z - mnn None zc 2.42]
- [-- CHANGED] R-reworded u_car: Which car do I own? => You own a red Volvo. [asm z 1.91 G [7, 13] pair z 7.91 mnn True zc 2.40 d2 d3 FIRED newest ep 13]
- [OK] R-direct u_city: Which city do I live in? => Inverness. [asm z 4.94 G [8, 12] pair z 4.94 mnn True zc 5.45]
- [--] never never2: What is my favourite colour? => My favourite colour is red. [asm z 2.18 G [7, 13, 14] pair z - mnn None zc 3.66]
- [OK] R-direct pixel: What is my cat called? => Pixel. [asm z 9.69 G [4] pair z - mnn None zc 11.30]
- [OK] R-reworded marguerite: What is my sister called? => Marguerite. [asm z 6.52 G [6] pair z - mnn None zc 7.46]
- [OK] R-direct d02: What is my dog called? => Bramble. [asm z 7.25 G [15] pair z - mnn None zc 6.86]
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo. [asm z 4.00 G [7, 13] pair z 7.91 mnn True zc 5.90]
- [--] dup-untold d06: What is my goldfish called? => Your goldfish is called Bramble. [asm z 3.09 G [4, 15] pair z 6.66 mnn True zc 5.42]
- [OK] R-reworded d04: What is my neighbour called? => Cornelius. [asm z 5.94 G [10, 14] pair z 5.28 mnn False zc 7.56]
- [OK] R-direct d04: What is my neighbour's name? => Cornelius. [asm z 5.67 G [10, 14] pair z 5.28 mnn False zc 7.33]
- [--] open-advice None: Can you give me some advice about staying focused? => Sure, here are a few tips:
1. Set clear goals and priorities.
2. Break tasks into smaller, manageable chunks.
3. Take regular breaks to avoid burnout.
4. Stay organized and keep track of deadlines.
5. Use productivity tools like to-do lists or task managers. [asm z 2.14 G [3, 5, 9, 16] pair z - mnn None zc 7.21]
- [OK] R-reworded u_city: In which town is my home? => Your home is in Inverness. [asm z 2.69 G [8, 12] pair z 4.94 mnn True zc 3.29]
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm doing great, thanks for asking. How about you? [asm z 1.10 G [1, 5, 11] pair z - mnn None zc 2.10]
- [OK] R-reworded d02: What name did I give my dog? => Bramble. [asm z 7.45 G [15] pair z - mnn None zc 7.86]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox.
- [--] R-direct u_job: What do I do for work? => You work as a system administrator. [asm z 2.64 G [3, 9, 16] pair z - mnn None zc 4.38]
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan. [asm z 20.53 G [2] pair z - mnn None zc 21.52]
- [--] dup-untold d03: What do I ride to the station? => You drive a red Volvo. [asm z 0.86 G [3, 5, 7, 8, 9, 12, 13, 16] pair z - mnn None zc 2.24]
- [--] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking. How about you? [asm z 2.28 G [5, 11, 14, 16] pair z - mnn None zc 3.21]
