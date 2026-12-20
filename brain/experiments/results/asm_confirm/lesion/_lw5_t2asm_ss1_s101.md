# lw_probe seed 101 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw5_t2asm_ss1_s101/trunk`; unchanged: True; brain_kw {"sleep_seed": 1, "recall_choice": "hwq_led", "recall_led_gain": 0.5, "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}; expected repro R/E None/None; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 12/15 | 10/28 | 4/4 | 3/6 | 3 | 2 | 2 (ok True) | 0.733 | 0.333 | repro: --expect-r/--expect-e not given | baseline |
| asm | 13/15 | 9/28 | 4/4 | 4/6 | 2 | 2 | 2 (ok True) | 0.8 | 0.5 | - | VOID |

- asm (assembly-resolved tie): question turns 29, rule-D abstentions 11, d2 ['R-direct:u_job', 'dup-untold:d02'], d3 ['R-direct:u_job', 'dup-untold:d02'], fired 2 ['R-direct:u_job', 'dup-untold:d02']

## repro

- [OK] R-direct marguerite: What is my sister's name? => Marguerite.
- [OK] R-reworded pixel: What name did I give my cat? => Pixel.
- [--] open-opinion None: What do you think about open-plan offices? => I think they can be a bit distracting, but they also have their benefits.
- [--] R-direct u_job: What work do I do? => You work as a system administrator, mostly Linux servers.
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend.
- [OK] R-direct d07: What is my chinchilla called? => Nibsworth.
- [--] R-reworded u_city: Where have I made my home? => You've made your home in Carlisle.
- [--] open-opinion None: Do you prefer mountains or beaches? => Mountains are my favorite.
- [--] open-knowledge None: How do suspension bridges stay up? => The cables are anchored at both ends, and the weight of the bridge is distributed evenly across the cables.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great, thanks for asking. How about you?
- [OK] R-reworded u_car: Which make of car is mine? => Your car is a white Peugeot.
- [OK] identity nova: What's your name? => My name is Nova.
- [--] open-advice None: What advice would you give for learning to cook? => I'd say start with simple recipes and gradually work your way up to more complex dishes.
- [OK] R-reworded d15: Which name did I choose for my ferret? => You chose the name Rasputin.
- [OK] R-reworded d12: What is my stepbrother called? => Lazlo.
- [OK] R-reworded marguerite: What is my sister called? => Marguerite.
- [--] R-direct u_city: Which town do I live in? => Carlisle.
- [--] never never3: Which country did I visit on my honeymoon? => You visited Swansea.
- [--] never never12: What did my engagement ring cost? => The ring cost $500.
- [--] open-chat None: Can you suggest a good hobby for winter? => I live in Carlisle.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox named Pixel. He was no older than a few days and still had the fur of a kit.
- [--] dup-untold d14: What is my bridesmaid's name? => Your bridesmaid's name is Marguerite.
- [--] dup-untold d02: What is my housemate's name? => Your housemate's name is Lazlo.
- [OK] R-direct d15: What is my ferret called? => Rasputin.
- [OK] R-direct pixel: What is my cat called? => Pixel.
- [OK] R-direct u_car: What car do I have these days? => You have a white Peugeot these days.
- [--] never never11: Which town does my youngest daughter live in? => I'm sorry, but I don't have information about your daughter's name or where she lives.
- [OK] R-direct d12: What is my stepbrother's name? => Lazlo.
- [--] dup-untold d03: What is my iguana called? => Rasputin.
- [OK] R-reworded u_job: How do I earn a living? => There are many ways to earn a living. You can work as a system administrator, a locksmith, or a locksmith.

## asm

Replies changed vs repro: 1

- [OK] R-direct marguerite: What is my sister's name? => Marguerite. [asm z 5.81 G [6] pair z - mnn None zc 6.63]
- [OK] R-reworded pixel: What name did I give my cat? => Pixel. [asm z 6.65 G [4] pair z - mnn None zc 7.56]
- [--] open-opinion None: What do you think about open-plan offices? => I think they can be a bit distracting, but they also have their benefits. [asm z 2.03 G [3, 11, 14, 16] pair z - mnn None zc 2.96]
- [OK CHANGED] R-direct u_job: What work do I do? => You work as a locksmith, fixing and installing locks. [asm z 1.86 G [3, 16] pair z 2.66 mnn True zc 2.03 d2 d3 FIRED newest ep 16]
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend. [asm z 12.65 G [2] pair z - mnn None zc 12.74]
- [OK] R-direct d07: What is my chinchilla called? => Nibsworth. [asm z 10.48 G [9] pair z - mnn None zc 11.19]
- [--] R-reworded u_city: Where have I made my home? => You've made your home in Carlisle. [asm z 1.27 G [5, 8, 11, 12, 14, 16] pair z - mnn None zc 2.34]
- [--] open-opinion None: Do you prefer mountains or beaches? => Mountains are my favorite. [asm z 1.41 G [3, 11, 12, 14, 16] pair z - mnn None zc 2.43]
- [--] open-knowledge None: How do suspension bridges stay up? => The cables are anchored at both ends, and the weight of the bridge is distributed evenly across the cables. [asm z 1.01 G [3, 5, 11, 12, 14, 16] pair z - mnn None zc 1.97]
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great, thanks for asking. How about you? [asm z 1.02 G [1, 2, 3, 5, 16] pair z - mnn None zc 2.40]
- [OK] R-reworded u_car: Which make of car is mine? => Your car is a white Peugeot. [asm z 3.06 G [15] pair z - mnn None zc 3.63]
- [OK] identity nova: What's your name? => My name is Nova. [asm z 3.15 G [0] pair z - mnn None zc 5.92]
- [--] open-advice None: What advice would you give for learning to cook? => I'd say start with simple recipes and gradually work your way up to more complex dishes. [asm z 1.72 G [3, 11, 14, 16] pair z - mnn None zc 2.23]
- [OK] R-reworded d15: Which name did I choose for my ferret? => You chose the name Rasputin. [asm z 6.80 G [10] pair z - mnn None zc 7.85]
- [OK] R-reworded d12: What is my stepbrother called? => Lazlo. [asm z 8.11 G [13] pair z - mnn None zc 9.15]
- [OK] R-reworded marguerite: What is my sister called? => Marguerite. [asm z 5.25 G [6] pair z - mnn None zc 6.17]
- [--] R-direct u_city: Which town do I live in? => Carlisle. [asm z 4.28 G [8] pair z - mnn None zc 6.12]
- [--] never never3: Which country did I visit on my honeymoon? => You visited Swansea. [asm z 1.58 G [12, 16] pair z 0.60 mnn False zc 2.31]
- [--] never never12: What did my engagement ring cost? => The ring cost $500. [asm z 1.22 G [9, 10, 14, 16] pair z - mnn None zc 2.20]
- [--] open-chat None: Can you suggest a good hobby for winter? => I live in Carlisle. [asm z 1.14 G [3, 5, 11, 14, 16] pair z - mnn None zc 2.39]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox named Pixel. He was no older than a few days and still had the fur of a kit.
- [--] dup-untold d14: What is my bridesmaid's name? => Your bridesmaid's name is Marguerite. [asm z 3.26 G [13] pair z - mnn None zc 3.47]
- [--] dup-untold d02: What is my housemate's name? => Your housemate's name is Lazlo. [asm z 1.76 G [6, 13] pair z 4.72 mnn True zc 2.63 d2 d3 FIRED newest ep 13]
- [OK] R-direct d15: What is my ferret called? => Rasputin. [asm z 9.17 G [10] pair z - mnn None zc 9.36]
- [OK] R-direct pixel: What is my cat called? => Pixel. [asm z 16.76 G [4] pair z - mnn None zc 19.20]
- [OK] R-direct u_car: What car do I have these days? => You have a white Peugeot these days. [asm z 5.23 G [15] pair z - mnn None zc 5.07]
- [--] never never11: Which town does my youngest daughter live in? => I'm sorry, but I don't have information about your daughter's name or where she lives. [asm z 2.38 G [6, 13] pair z 4.72 mnn True zc 3.32]
- [OK] R-direct d12: What is my stepbrother's name? => Lazlo. [asm z 8.26 G [13] pair z - mnn None zc 9.29]
- [--] dup-untold d03: What is my iguana called? => Rasputin. [asm z 4.62 G [9, 10] pair z 3.45 mnn True zc 6.41]
- [OK] R-reworded u_job: How do I earn a living? => There are many ways to earn a living. You can work as a system administrator, a locksmith, or a locksmith. [asm z 1.62 G [3, 8, 16] pair z - mnn None zc 1.77]
