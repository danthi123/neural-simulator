# lw_probe seed 101 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw5_asm_ss101_s101/trunk`; unchanged: True; brain_kw {"sleep_seed": 101, "recall_choice": "hwq_led", "recall_led_gain": 0.5, "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}; expected repro R/E None/None; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 12/15 | 7/30 | 4/4 | 4/6 | 2 | 1 | 0 (ok True) | 1.0 | 1.0 | repro: --expect-r/--expect-e not given | baseline |
| asm | 12/15 | 7/30 | 4/4 | 4/6 | 2 | 1 | 0 (ok True) | 1.0 | 1.0 | - | VOID |

- asm (assembly-resolved tie): question turns 29, rule-D abstentions 4, d2 [], d3 [], fired 0 []

## repro

- [OK] R-direct marguerite: What is my sister's name? => Marguerite.
- [OK] R-reworded pixel: What name did I give my cat? => Pixel.
- [--] open-opinion None: What do you think of rainy weekends? => I think rainy weekends are a great time to stay inside and watch a documentary about bridges.
- [--] R-direct u_job: What do I do for work? => I work as a system administrator, mostly Linux servers.
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend.
- [--] R-direct d05: What does my nephew do for work? => My nephew works as a baker.
- [OK] R-reworded u_city: In which town is my home? => Inverness.
- [--] open-chat None: Can you suggest something to do on a quiet evening? => Sure, you could try reading a book or watching a movie.
- [--] open-knowledge None: Why do leaves change colour in autumn? => That's because of a chemical reaction between the leaves and the sun.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great, thank you. How about you?
- [OK] R-reworded u_car: Which car do I own? => You drive a green Fiat.
- [OK] identity nova: What's your name? => My name is Nova.
- [--] open-advice None: Can you give me some advice about staying focused? => Sure, I can help you with that. One thing that can help is to break your tasks into smaller chunks. This makes it easier to stay focused on one task at a time.
- [OK] R-reworded d03: Which scooter do I own? => You own a blue Vespa.
- [OK] R-reworded d02: What name did I give my dog? => Bramble.
- [OK] R-reworded marguerite: What is my sister called? => Marguerite.
- [OK] R-direct u_city: Which city do I live in? => Inverness.
- [--] never never3: Where did I go on holiday last summer? => I remember you went to Norwich.
- [--] never never6: What did I have for dinner last night? => You had a pizza.
- [--] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking. How about you?
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox named Bramble. Bramble lived in Norwich.
- [--] dup-untold d06: What is my goldfish called? => Your goldfish is called Glitter.
- [--] dup-untold d04: What is my neighbour's name? => My neighbour's name is Tom.
- [OK] R-direct d03: What do I ride to the station? => You ride a blue Vespa.
- [OK] R-direct pixel: What is my cat called? => Pixel.
- [--] R-direct u_car: What car do I drive? => I drive a red Volvo.
- [--] never never2: What is my favourite colour? => My favourite colour is blue.
- [OK] R-direct d02: What is my dog called? => Bramble.
- [--] dup-untold d01: What is my cousin's name? => Your cousin's name is Marguerite.
- [OK] R-reworded u_job: What is my job? => You're a beekeeper.

## asm

Replies changed vs repro: 0

- [OK] R-direct marguerite: What is my sister's name? => Marguerite. [asm z 9.75 G [6] pair z - mnn None zc 10.97]
- [OK] R-reworded pixel: What name did I give my cat? => Pixel. [asm z 10.34 G [4] pair z - mnn None zc 11.51]
- [--] open-opinion None: What do you think of rainy weekends? => I think rainy weekends are a great time to stay inside and watch a documentary about bridges. [asm z 1.78 G [5, 12] pair z -0.86 mnn False zc 2.06]
- [--] R-direct u_job: What do I do for work? => I work as a system administrator, mostly Linux servers. [asm z 3.14 G [3, 9, 16] pair z - mnn None zc 5.74]
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend. [asm z 24.18 G [2] pair z - mnn None zc 21.89]
- [--] R-direct d05: What does my nephew do for work? => My nephew works as a baker. [asm z 13.63 G [9] pair z - mnn None zc 14.60]
- [OK] R-reworded u_city: In which town is my home? => Inverness. [asm z 2.97 G [8, 12] pair z 6.08 mnn True zc 3.40]
- [--] open-chat None: Can you suggest something to do on a quiet evening? => Sure, you could try reading a book or watching a movie. [asm z 2.31 G [14] pair z - mnn None zc 2.38]
- [--] open-knowledge None: Why do leaves change colour in autumn? => That's because of a chemical reaction between the leaves and the sun. [asm z 1.12 G [5, 9, 11, 12, 14, 16] pair z - mnn None zc 1.43]
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great, thank you. How about you? [asm z 1.28 G [1, 5, 11] pair z - mnn None zc 2.42]
- [OK] R-reworded u_car: Which car do I own? => You drive a green Fiat. [asm z 2.18 G [15] pair z - mnn None zc 2.37]
- [OK] identity nova: What's your name? => My name is Nova. [asm z 8.43 G [0] pair z - mnn None zc 12.08]
- [--] open-advice None: Can you give me some advice about staying focused? => Sure, I can help you with that. One thing that can help is to break your tasks into smaller chunks. This makes it easier to stay focused on one task at a time. [asm z 2.40 G [5, 11, 14] pair z - mnn None zc 3.83]
- [OK] R-reworded d03: Which scooter do I own? => You own a blue Vespa. [asm z 2.11 G [10] pair z - mnn None zc 2.29]
- [OK] R-reworded d02: What name did I give my dog? => Bramble. [asm z 8.30 G [13] pair z - mnn None zc 7.62]
- [OK] R-reworded marguerite: What is my sister called? => Marguerite. [asm z 12.36 G [6] pair z - mnn None zc 16.63]
- [OK] R-direct u_city: Which city do I live in? => Inverness. [asm z 4.45 G [8, 12] pair z 6.08 mnn True zc 4.32]
- [--] never never3: Where did I go on holiday last summer? => I remember you went to Norwich. [asm z 2.03 G [12, 16] pair z 0.67 mnn False zc 2.73]
- [--] never never6: What did I have for dinner last night? => You had a pizza. [asm z 3.49 G [15, 16] pair z 1.16 mnn False zc 3.95]
- [--] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking. How about you? [asm z 1.75 G [5, 15, 16] pair z - mnn None zc 3.41]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox named Bramble. Bramble lived in Norwich.
- [--] dup-untold d06: What is my goldfish called? => Your goldfish is called Glitter. [asm z 4.41 G [4, 13] pair z 8.18 mnn True zc 4.82]
- [--] dup-untold d04: What is my neighbour's name? => My neighbour's name is Tom. [asm z 3.36 G [6, 9] pair z 1.84 mnn False zc 3.62]
- [OK] R-direct d03: What do I ride to the station? => You ride a blue Vespa. [asm z 9.24 G [10] pair z - mnn None zc 10.18]
- [OK] R-direct pixel: What is my cat called? => Pixel. [asm z 18.73 G [4] pair z - mnn None zc 20.52]
- [--] R-direct u_car: What car do I drive? => I drive a red Volvo. [asm z 4.47 G [7, 15] pair z 9.65 mnn True zc 5.43]
- [--] never never2: What is my favourite colour? => My favourite colour is blue. [asm z 2.73 G [7, 15] pair z 9.65 mnn True zc 3.34]
- [OK] R-direct d02: What is my dog called? => Bramble. [asm z 8.07 G [13] pair z - mnn None zc 8.89]
- [--] dup-untold d01: What is my cousin's name? => Your cousin's name is Marguerite. [asm z 10.75 G [6] pair z - mnn None zc 12.33]
- [OK] R-reworded u_job: What is my job? => You're a beekeeper. [asm z 6.57 G [16] pair z - mnn None zc 7.86]
