# lw_probe seed 102 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw5_t2asm_ss102_s102/trunk`; unchanged: True; brain_kw {"sleep_seed": 102, "recall_choice": "hwq_led", "recall_led_gain": 0.5, "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}; expected repro R/E None/None; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 10/15 | 9/28 | 4/4 | 2/6 | 3 | 0 | 2 (ok True) | 0.733 | 0.333 | repro: --expect-r/--expect-e not given | baseline |
| asm | 11/15 | 8/28 | 4/4 | 3/6 | 2 | 0 | 2 (ok True) | 0.8 | 0.5 | - | VOID |

- asm (assembly-resolved tie): question turns 28, rule-D abstentions 9, d2 ['R-direct:u_job'], d3 ['R-direct:u_job'], fired 1 ['R-direct:u_job']

## repro

- [--] R-direct u_city: Which town do I live in? => Carlisle.
- [--] never never5: What make is my toaster? => Your toaster is a white, rectangular machine.
- [OK] R-reworded pixel: What name did I give my cat? => Pixel.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox.
- [--] R-reworded u_job: How do I earn a living? => There are many ways to earn a living.
- [--] open-knowledge None: How do suspension bridges stay up? => A suspension bridge is a type of bridge where the main cables are suspended from the towers.
- [OK] R-direct d12: What is my stepbrother's name? => Lazlo.
- [OK] R-direct d05: What is my tortoise called? => Methuselah.
- [OK] R-reworded marguerite: What is my sister called? => Marguerite.
- [--] never never3: Which country did I visit on my honeymoon? => You visited Swansea.
- [OK] R-reworded d12: What is my stepbrother called? => Lazlo.
- [OK] R-direct d06: What is my chaplain's name? => Hildebrand.
- [OK] R-reworded u_car: Which make of car is mine? => Your car is a white Peugeot.
- [--] R-direct u_job: What work do I do? => You work as a system administrator, mostly Linux servers.
- [OK] R-direct marguerite: What is my sister's name? => Marguerite.
- [--] dup-untold d04: What is my babysitter's name? => Hildebrand.
- [OK] R-direct u_car: What car do I have these days? => You drive a white Peugeot.
- [--] dup-untold d10: What is my flatmate's name? => Your flatmate's name is Lazlo.
- [--] R-reworded u_city: Where have I made my home? => You made your home in Carlisle.
- [--] open-story None: Tell me a tale about a clockmaker who finds a hidden door. => Once upon a time, there was a young digital brain.
- [--] dup-untold d07: What is my chinchilla called? => Your chinchilla is called Pixel.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great! How about you?
- [--] never never9: What is my stepfather called? => Your stepfather's name is Lazlo.
- [--] open-chat None: Can you suggest a good hobby for winter? => Sure, how about building a snowman?
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend.
- [OK] R-direct pixel: What is my cat called? => Pixel.
- [--] open-advice None: How can I get better at waking up early? => You can try setting an alarm clock and getting up before it rings.
- [OK] identity nova: What's your name? => My name is Nova.
- [--] R-reworded d05: Which name did I choose for my tortoise? => I think it's a great name.
- [--] open-opinion None: What do you think about open-plan offices? => I think they're a bit of a pain.

## asm

Replies changed vs repro: 1

- [--] R-direct u_city: Which town do I live in? => Carlisle. [asm z 4.83 G [8] pair z - mnn None zc 5.26]
- [--] never never5: What make is my toaster? => Your toaster is a white, rectangular machine. [asm z 1.19 G [11, 12, 13, 14, 15] pair z - mnn None zc 2.98]
- [OK] R-reworded pixel: What name did I give my cat? => Pixel. [asm z 6.83 G [4] pair z - mnn None zc 7.02]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox.
- [--] R-reworded u_job: How do I earn a living? => There are many ways to earn a living. [asm z 1.65 G [3, 8, 13] pair z - mnn None zc 2.20]
- [--] open-knowledge None: How do suspension bridges stay up? => A suspension bridge is a type of bridge where the main cables are suspended from the towers. [asm z 1.28 G [3, 5, 11, 13] pair z - mnn None zc 1.93]
- [OK] R-direct d12: What is my stepbrother's name? => Lazlo. [asm z 10.53 G [16] pair z - mnn None zc 10.64]
- [OK] R-direct d05: What is my tortoise called? => Methuselah. [asm z 8.66 G [15] pair z - mnn None zc 9.88]
- [OK] R-reworded marguerite: What is my sister called? => Marguerite. [asm z 7.46 G [6] pair z - mnn None zc 8.11]
- [--] never never3: Which country did I visit on my honeymoon? => You visited Swansea. [asm z 1.77 G [13] pair z - mnn None zc 1.86]
- [OK] R-reworded d12: What is my stepbrother called? => Lazlo. [asm z 10.33 G [16] pair z - mnn None zc 11.15]
- [OK] R-direct d06: What is my chaplain's name? => Hildebrand. [asm z 9.43 G [10] pair z - mnn None zc 9.78]
- [OK] R-reworded u_car: Which make of car is mine? => Your car is a white Peugeot. [asm z 2.99 G [12] pair z - mnn None zc 2.76]
- [OK CHANGED] R-direct u_job: What work do I do? => You work as a locksmith. [asm z 1.90 G [3, 13] pair z 2.38 mnn True zc 2.65 d2 d3 FIRED newest ep 13]
- [OK] R-direct marguerite: What is my sister's name? => Marguerite. [asm z 7.22 G [6] pair z - mnn None zc 8.23]
- [--] dup-untold d04: What is my babysitter's name? => Hildebrand. [asm z 1.48 G [3, 4, 10, 13, 16] pair z - mnn None zc 3.64]
- [OK] R-direct u_car: What car do I have these days? => You drive a white Peugeot. [asm z 3.63 G [12] pair z - mnn None zc 3.71]
- [--] dup-untold d10: What is my flatmate's name? => Your flatmate's name is Lazlo. [asm z 2.62 G [6, 16] pair z 4.26 mnn True zc 2.92]
- [--] R-reworded u_city: Where have I made my home? => You made your home in Carlisle. [asm z 1.34 G [5, 8, 9, 13, 14] pair z - mnn None zc 2.27]
- [--] open-story None: Tell me a tale about a clockmaker who finds a hidden door. => Once upon a time, there was a young digital brain.
- [--] dup-untold d07: What is my chinchilla called? => Your chinchilla is called Pixel. [asm z 3.03 G [15] pair z - mnn None zc 3.89]
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great! How about you? [asm z 0.85 G [1, 5, 11] pair z - mnn None zc 2.01]
- [--] never never9: What is my stepfather called? => Your stepfather's name is Lazlo. [asm z 4.46 G [16] pair z - mnn None zc 5.31]
- [--] open-chat None: Can you suggest a good hobby for winter? => Sure, how about building a snowman? [asm z 1.78 G [3, 5, 13] pair z - mnn None zc 2.41]
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend. [asm z 13.94 G [2] pair z - mnn None zc 15.96]
- [OK] R-direct pixel: What is my cat called? => Pixel. [asm z 14.85 G [4] pair z - mnn None zc 14.89]
- [--] open-advice None: How can I get better at waking up early? => You can try setting an alarm clock and getting up before it rings. [asm z 2.37 G [11] pair z - mnn None zc 2.41]
- [OK] identity nova: What's your name? => My name is Nova. [asm z 3.37 G [0] pair z - mnn None zc 5.85]
- [--] R-reworded d05: Which name did I choose for my tortoise? => I think it's a great name. [asm z 7.67 G [15] pair z - mnn None zc 8.91]
- [--] open-opinion None: What do you think about open-plan offices? => I think they're a bit of a pain. [asm z 2.05 G [3, 13] pair z 2.38 mnn True zc 2.20]
