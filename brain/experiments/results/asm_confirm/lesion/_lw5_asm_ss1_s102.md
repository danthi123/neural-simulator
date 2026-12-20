# lw_probe seed 102 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw5_asm_ss1_s102/trunk`; unchanged: True; brain_kw {"sleep_seed": 1, "recall_choice": "hwq_led", "recall_led_gain": 0.5, "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}; expected repro R/E None/None; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 10/15 | 9/30 | 4/4 | 3/6 | 2 | 1 | 1 (ok True) | 0.867 | 0.667 | repro: --expect-r/--expect-e not given | baseline |
| asm | 11/15 | 8/30 | 4/4 | 4/6 | 1 | 1 | 1 (ok True) | 0.933 | 0.833 | - | VOID |

- asm (assembly-resolved tie): question turns 28, rule-D abstentions 5, d2 ['R-reworded:u_city'], d3 ['R-reworded:u_city'], fired 1 ['R-reworded:u_city']

## repro

- [OK] R-direct u_city: Which city do I live in? => Inverness.
- [--] never never3: Where did I go on holiday last summer? => You went to Norwich.
- [OK] R-reworded pixel: What name did I give my cat? => Pixel.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox who lived in the forest. One day, he left his den and wandered off in search of food. As he walked through the forest, he lost his way and ended up in a different part of the forest.
- [--] R-reworded u_job: What is my job? => You work as a sysadmin.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, in the heart of Norwich, there lived a young fox named Bramble. Bramble was not just any fox; he was a curious and adventurous soul, always eager to explore the world around him.
- [--] R-direct d05: What does my nephew do for work? => My nephew bakes cakes.
- [OK] R-direct d02: What is my dog called? => Bramble.
- [OK] R-reworded marguerite: What is my sister called? => Marguerite.
- [--] never never2: What is my favourite colour? => My favourite colour is blue.
- [--] R-reworded d05: What is my nephew's job? => Your nephew bakes.
- [OK] R-direct d03: What do I ride to the station? => A Vespa.
- [OK] R-reworded u_car: Which car do I own? => You own a green Fiat.
- [--] R-direct u_job: What do I do for work? => I work as a baker.
- [OK] R-direct marguerite: What is my sister's name? => Marguerite.
- [--] dup-untold d01: What is my cousin's name? => Your cousin's name is Marguerite.
- [OK] R-direct u_car: What car do I drive? => You drive a green Fiat.
- [--] dup-untold d06: What is my goldfish called? => Your goldfish is called Goldie.
- [--] R-reworded u_city: In which town is my home? => You live in Norwich.
- [--] open-feeling None: How are you feeling this morning? => I'm feeling a bit tired, but I'm also excited to start the day.
- [--] dup-untold d04: What is my neighbour's name? => My neighbour's name is Marguerite.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling a bit tired.
- [--] never never4: What is my brother's name? => Your brother's name is Daniel.
- [--] open-chat None: Can you suggest something to do on a quiet evening? => How about reading a book or watching a movie?
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend.
- [OK] R-direct pixel: What is my cat called? => Pixel.
- [--] open-advice None: Can you give me some advice about staying focused? => Sure, here are some tips:
1. Set clear goals for yourself.
2. Break tasks into smaller steps.
3. Take regular breaks to avoid burnout.
4. Eliminate distractions like social media and email notifications.
5. Find a quiet place to work where you can concentrate without interruptions.
- [OK] identity nova: What's your name? => My name is Nova.
- [OK] R-reworded d02: What name did I give my dog? => Bramble.
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of a chemical reaction called photosynthesis.

## asm

Replies changed vs repro: 1

- [OK] R-direct u_city: Which city do I live in? => Inverness. [asm z 3.49 G [8, 9] pair z 6.71 mnn True zc 3.88]
- [--] never never3: Where did I go on holiday last summer? => You went to Norwich. [asm z 1.86 G [9, 13] pair z 0.65 mnn False zc 2.32]
- [OK] R-reworded pixel: What name did I give my cat? => Pixel. [asm z 5.29 G [4] pair z - mnn None zc 7.59]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox who lived in the forest. One day, he left his den and wandered off in search of food. As he walked through the forest, he lost his way and ended up in a different part of the forest.
- [--] R-reworded u_job: What is my job? => You work as a sysadmin. [asm z 5.21 G [5, 13] pair z 0.44 mnn False zc 5.85]
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, in the heart of Norwich, there lived a young fox named Bramble. Bramble was not just any fox; he was a curious and adventurous soul, always eager to explore the world around him.
- [--] R-direct d05: What does my nephew do for work? => My nephew bakes cakes. [asm z 13.89 G [16] pair z - mnn None zc 14.70]
- [OK] R-direct d02: What is my dog called? => Bramble. [asm z 9.02 G [15] pair z - mnn None zc 9.14]
- [OK] R-reworded marguerite: What is my sister called? => Marguerite. [asm z 8.28 G [6] pair z - mnn None zc 10.37]
- [--] never never2: What is my favourite colour? => My favourite colour is blue. [asm z 1.42 G [7, 10, 12, 14] pair z - mnn None zc 3.14]
- [--] R-reworded d05: What is my nephew's job? => Your nephew bakes. [asm z 15.11 G [16] pair z - mnn None zc 17.41]
- [OK] R-direct d03: What do I ride to the station? => A Vespa. [asm z 13.45 G [10] pair z - mnn None zc 15.05]
- [OK] R-reworded u_car: Which car do I own? => You own a green Fiat. [asm z 2.15 G [12] pair z - mnn None zc 2.14]
- [--] R-direct u_job: What do I do for work? => I work as a baker. [asm z 2.68 G [3, 13, 16] pair z - mnn None zc 4.49]
- [OK] R-direct marguerite: What is my sister's name? => Marguerite. [asm z 9.56 G [6] pair z - mnn None zc 9.67]
- [--] dup-untold d01: What is my cousin's name? => Your cousin's name is Marguerite. [asm z 7.78 G [6] pair z - mnn None zc 9.83]
- [OK] R-direct u_car: What car do I drive? => You drive a green Fiat. [asm z 5.55 G [12] pair z - mnn None zc 4.84]
- [--] dup-untold d06: What is my goldfish called? => Your goldfish is called Goldie. [asm z 3.98 G [4, 15] pair z 9.02 mnn True zc 4.97]
- [OK CHANGED] R-reworded u_city: In which town is my home? => Inverness. [asm z 1.88 G [8, 9] pair z 6.71 mnn True zc 3.70 d2 d3 FIRED newest ep 9]
- [--] open-feeling None: How are you feeling this morning? => I'm feeling a bit tired, but I'm also excited to start the day. [asm z 5.46 G [11] pair z - mnn None zc 6.41]
- [--] dup-untold d04: What is my neighbour's name? => My neighbour's name is Marguerite. [asm z 3.84 G [6, 16] pair z 2.02 mnn False zc 4.22]
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling a bit tired. [asm z 1.30 G [1, 5, 11] pair z - mnn None zc 2.34]
- [--] never never4: What is my brother's name? => Your brother's name is Daniel. [asm z 8.47 G [6] pair z - mnn None zc 9.36]
- [--] open-chat None: Can you suggest something to do on a quiet evening? => How about reading a book or watching a movie? [asm z 2.04 G [5, 14] pair z 0.16 mnn False zc 2.28]
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend. [asm z 19.50 G [2] pair z - mnn None zc 20.06]
- [OK] R-direct pixel: What is my cat called? => Pixel. [asm z 10.25 G [4] pair z - mnn None zc 13.22]
- [--] open-advice None: Can you give me some advice about staying focused? => Sure, here are some tips:
1. Set clear goals for yourself.
2. Break tasks into smaller steps.
3. Take regular breaks to avoid burnout.
4. Eliminate distractions like social media and email notifications.
5. Find a quiet place to work where you can concentrate without interruptions. [asm z 2.65 G [5, 14] pair z 0.16 mnn False zc 5.86]
- [OK] identity nova: What's your name? => My name is Nova. [asm z 8.15 G [0] pair z - mnn None zc 10.75]
- [OK] R-reworded d02: What name did I give my dog? => Bramble. [asm z 6.02 G [15] pair z - mnn None zc 5.55]
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of a chemical reaction called photosynthesis. [asm z 1.31 G [5, 9, 13, 14, 16] pair z - mnn None zc 1.82]
