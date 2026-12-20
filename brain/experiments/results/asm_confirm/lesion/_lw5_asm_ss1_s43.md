# lw_probe seed 43 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw5_asm_ss1_s43/trunk`; unchanged: True; brain_kw {"sleep_seed": 1, "recall_choice": "hwq_led", "recall_led_gain": 0.5, "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}; expected repro R/E None/None; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 12/15 | 8/30 | 4/4 | 4/6 | 2 | 1 | 1 (ok True) | 0.867 | 0.833 | repro: --expect-r/--expect-e not given | baseline |
| asm | 13/15 | 7/30 | 4/4 | 5/6 | 1 | 1 | 1 (ok True) | 0.933 | 1.0 | - | VOID |

- asm (assembly-resolved tie): question turns 28, rule-D abstentions 5, d2 ['R-reworded:u_car'], d3 ['R-reworded:u_car'], fired 1 ['R-reworded:u_car']

## repro

- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great, thanks for asking.
- [OK] R-direct pixel: What is my cat called? => Pixel.
- [--] open-advice None: Can you give me some advice about staying focused? => Sure, one tip is to break your tasks into smaller chunks and tackle them one at a time.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox who wandered too far from home. As he walked, he stumbled upon an old lantern.
- [--] open-feeling None: How are you feeling this morning? => I'm feeling great! I stayed up too late watching a documentary about bees.
- [OK] R-direct d01: What is my cousin's name? => Philippa.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox who lived in Norwich. One day, he left his den to find some berries. As he wandered through the forest, he got lost and ended up in a different village.
- [--] dup-untold d06: What is my goldfish called? => My goldfish is called Goldie.
- [--] dup-untold d04: What is my neighbour's name? => My neighbour's name is Philippa.
- [OK] R-reworded marguerite: What is my sister called? => Marguerite.
- [--] never never2: What is my favourite colour? => My favourite colour is blue.
- [--] never never3: Where did I go on holiday last summer? => You stayed up too late watching a documentary about bridges.
- [OK] identity nova: What's your name? => My name is Nova.
- [OK] R-direct u_car: What car do I drive? => You drive a green Fiat.
- [--] never never6: What did I have for dinner last night? => You had a salad with grilled chicken and a side of roasted vegetables.
- [--] open-opinion None: What do you think of rainy weekends? => I stayed up too late watching a documentary about bridges.
- [OK] R-reworded pixel: What name did I give my cat? => Pixel.
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of a chemical reaction called chlorophyll breakdown.
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend.
- [--] R-reworded d03: Which scooter do I own? => You drive a red Volvo.
- [--] dup-untold d05: What does my nephew do for work? => He works as a software engineer.
- [OK] R-reworded u_job: What is my job? => You work as a beekeeper.
- [OK] R-direct d02: What is my dog called? => Bramble.
- [OK] R-reworded d01: What is my cousin called? => Philippa.
- [OK] R-direct u_city: Which city do I live in? => Inverness.
- [--] R-direct u_job: What do I do for work? => You work as a sysadmin.
- [OK] R-reworded u_city: In which town is my home? => Inverness.
- [OK] R-direct marguerite: What is my sister's name? => Marguerite.
- [OK] R-direct d03: What do I ride to the station? => A Vespa.

## asm

Replies changed vs repro: 2

- [OK CHANGED] R-reworded u_car: Which car do I own? => You drive a red Fiat. [asm z 1.78 G [7, 10] pair z 9.04 mnn True zc 2.11 d2 d3 FIRED newest ep 10]
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great, thanks for asking. [asm z 1.62 G [1, 5] pair z - mnn None zc 2.52]
- [OK] R-direct pixel: What is my cat called? => Pixel. [asm z 19.03 G [4] pair z - mnn None zc 18.85]
- [--] open-advice None: Can you give me some advice about staying focused? => Sure, one tip is to break your tasks into smaller chunks and tackle them one at a time. [asm z 2.93 G [5, 14] pair z 0.67 mnn False zc 3.84]
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox who wandered too far from home. As he walked, he stumbled upon an old lantern.
- [--] open-feeling None: How are you feeling this morning? => I'm feeling great! I stayed up too late watching a documentary about bees. [asm z 2.09 G [5, 9] pair z 0.53 mnn False zc 2.22]
- [OK] R-direct d01: What is my cousin's name? => Philippa. [asm z 14.39 G [13] pair z - mnn None zc 16.71]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox who lived in Norwich. One day, he left his den to find some berries. As he wandered through the forest, he got lost and ended up in a different village.
- [-- CHANGED] dup-untold d06: What is my goldfish called? => Your goldfish is called Goldie. [asm z 4.99 G [4, 15] pair z 7.68 mnn True zc 4.30]
- [--] dup-untold d04: What is my neighbour's name? => My neighbour's name is Philippa. [asm z 4.78 G [13] pair z - mnn None zc 4.79]
- [OK] R-reworded marguerite: What is my sister called? => Marguerite. [asm z 13.05 G [6] pair z - mnn None zc 16.94]
- [--] never never2: What is my favourite colour? => My favourite colour is blue. [asm z 3.45 G [11] pair z - mnn None zc 3.94]
- [--] never never3: Where did I go on holiday last summer? => You stayed up too late watching a documentary about bridges. [asm z 1.96 G [9, 16] pair z 0.73 mnn False zc 2.57]
- [OK] identity nova: What's your name? => My name is Nova. [asm z 6.78 G [0] pair z - mnn None zc 7.67]
- [OK] R-direct u_car: What car do I drive? => You drive a green Fiat. [asm z 4.24 G [7, 10] pair z 9.04 mnn True zc 5.82]
- [--] never never6: What did I have for dinner last night? => You had a salad with grilled chicken and a side of roasted vegetables. [asm z 3.57 G [9, 10] pair z 1.19 mnn False zc 11.65]
- [--] open-opinion None: What do you think of rainy weekends? => I stayed up too late watching a documentary about bridges. [asm z 1.96 G [5, 11, 16] pair z - mnn None zc 3.29]
- [OK] R-reworded pixel: What name did I give my cat? => Pixel. [asm z 8.84 G [4] pair z - mnn None zc 11.13]
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of a chemical reaction called chlorophyll breakdown. [asm z 2.24 G [11] pair z - mnn None zc 2.52]
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend. [asm z 21.10 G [2] pair z - mnn None zc 22.83]
- [--] R-reworded d03: Which scooter do I own? => You drive a red Volvo. [asm z 1.99 G [10, 12] pair z 3.36 mnn False zc 2.42]
- [--] dup-untold d05: What does my nephew do for work? => He works as a software engineer. [asm z 4.95 G [3, 9, 13] pair z - mnn None zc 8.55]
- [OK] R-reworded u_job: What is my job? => You work as a beekeeper. [asm z 9.14 G [9] pair z - mnn None zc 9.61]
- [OK] R-direct d02: What is my dog called? => Bramble. [asm z 8.36 G [15] pair z - mnn None zc 9.82]
- [OK] R-reworded d01: What is my cousin called? => Philippa. [asm z 11.57 G [13] pair z - mnn None zc 13.09]
- [OK] R-direct u_city: Which city do I live in? => Inverness. [asm z 3.72 G [8, 16] pair z 5.72 mnn True zc 3.91]
- [--] R-direct u_job: What do I do for work? => You work as a sysadmin. [asm z 2.94 G [3, 9] pair z 5.40 mnn True zc 5.25]
- [OK] R-reworded u_city: In which town is my home? => Inverness. [asm z 3.24 G [8, 16] pair z 5.72 mnn True zc 3.66]
- [OK] R-direct marguerite: What is my sister's name? => Marguerite. [asm z 9.52 G [6] pair z - mnn None zc 11.18]
- [OK] R-direct d03: What do I ride to the station? => A Vespa. [asm z 6.88 G [12] pair z - mnn None zc 8.47]
