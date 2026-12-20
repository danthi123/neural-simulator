# lw_probe seed 42 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw5_t2asm_ss1_s42/trunk`; unchanged: True; brain_kw {"sleep_seed": 1, "recall_choice": "hwq_led", "recall_led_gain": 0.5, "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}; expected repro R/E None/None; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 10/15 | 11/28 | 4/4 | 2/6 | 3 | 2 | 0 (ok True) | 0.733 | 0.333 | repro: --expect-r/--expect-e not given | baseline |
| asm | 11/15 | 10/28 | 4/4 | 3/6 | 2 | 2 | 0 (ok True) | 0.8 | 0.5 | - | VOID |

- asm (assembly-resolved tie): question turns 28, rule-D abstentions 9, d2 ['R-direct:u_job'], d3 ['R-direct:u_job'], fired 1 ['R-direct:u_job']

## repro

- [--] never never4: Who sat beside me at my graduation? => I sat beside you at your graduation.
- [OK] R-direct u_car: What car do I have these days? => You have a white Peugeot.
- [OK] identity nova: What's your name? => My name is Nova.
- [--] R-direct u_job: What work do I do? => You work as a system administrator, mostly Linux servers.
- [OK] R-direct d09: What is my gecko called? => Zephyr.
- [--] never never8: Where do my in-laws live? => They live in Carlisle.
- [--] dup-untold d03: What is my iguana called? => Zephyr.
- [OK] R-reworded marguerite: What is my sister called? => Marguerite.
- [--] R-reworded u_city: Where have I made my home? => You forgot your lunch on the kitchen counter again.
- [--] dup-untold d10: What is my flatmate's name? => Your flatmate's name is Cedric.
- [--] open-story None: Tell me a brief tale about a badger who runs a bakery. => Once upon a time, there was a small, round badger called Cedric. Cedric worked as a kitchen assistant, and his days were filled with the sounds of sizzling pans and the smell of freshly baked bread.
- [--] open-advice None: What advice would you give for learning to cook? => The best way to learn to cook is to start small and work your way up. Start with simple recipes and gradually move on to more complex dishes. It's also important to practice regularly and experiment with different ingredients and techniques.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great, thanks for asking! How about you?
- [OK] R-direct marguerite: What is my sister's name? => Marguerite.
- [OK] R-reworded pixel: What name did I give my cat? => Pixel.
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend.
- [OK] R-reworded d04: What is my babysitter called? => Cedric.
- [--] dup-untold d08: What is my godfather's name? => Your godfather's name is Cedric.
- [--] never never2: What colour is my bedroom ceiling? => The ceiling in your bedroom is white.
- [--] open-knowledge None: Why is the sea salty? => The sea is salty because of the oceans.
- [--] open-advice None: How can I get better at waking up early? => You can try setting an alarm on your nightstand and turning it off when you're done with the day's tasks.
- [--] R-reworded u_job: How do I earn a living? => You can work as a system administrator, fixing broken backup jobs.
- [--] open-knowledge None: How do suspension bridges stay up? => Suspension bridges are held up by the weight of the material they're made of.
- [--] R-direct d04: What is my babysitter's name? => My babysitter's name is Cedric.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox called Pixel. Pixel was a curious and adventurous creature, always eager to explore the world around him.
- [OK] R-reworded u_car: Which make of car is mine? => You drive a white Peugeot.
- [--] R-direct u_city: Which town do I live in? => Carlisle.
- [OK] R-direct pixel: What is my cat called? => Pixel.
- [OK] R-reworded d09: Which name did I choose for my gecko? => You chose Zephyr.
- [OK] R-direct d01: What is my canary called? => Ferdinand.

## asm

Replies changed vs repro: 1

- [--] never never4: Who sat beside me at my graduation? => I sat beside you at your graduation. [asm z 1.64 G [5, 12, 13, 16] pair z - mnn None zc 2.85]
- [OK] R-direct u_car: What car do I have these days? => You have a white Peugeot. [asm z 4.33 G [17] pair z - mnn None zc 4.86]
- [OK] identity nova: What's your name? => My name is Nova. [asm z 6.17 G [0] pair z - mnn None zc 6.90]
- [OK CHANGED] R-direct u_job: What work do I do? => You work as a locksmith. [asm z 1.84 G [3, 13] pair z 2.61 mnn True zc 2.08 d2 d3 FIRED newest ep 13]
- [OK] R-direct d09: What is my gecko called? => Zephyr. [asm z 5.74 G [10] pair z - mnn None zc 6.02]
- [--] never never8: Where do my in-laws live? => They live in Carlisle. [asm z 1.65 G [6, 14] pair z 2.48 mnn False zc 2.50]
- [--] dup-untold d03: What is my iguana called? => Zephyr. [asm z 5.21 G [10] pair z - mnn None zc 5.53]
- [OK] R-reworded marguerite: What is my sister called? => Marguerite. [asm z 6.26 G [6] pair z - mnn None zc 8.41]
- [--] R-reworded u_city: Where have I made my home? => You forgot your lunch on the kitchen counter again. [asm z 1.11 G [5, 8, 12, 13, 15, 16] pair z - mnn None zc 2.42]
- [--] dup-untold d10: What is my flatmate's name? => Your flatmate's name is Cedric. [asm z 2.05 G [6, 14] pair z 2.48 mnn False zc 2.29]
- [--] open-story None: Tell me a brief tale about a badger who runs a bakery. => Once upon a time, there was a small, round badger called Cedric. Cedric worked as a kitchen assistant, and his days were filled with the sounds of sizzling pans and the smell of freshly baked bread.
- [--] open-advice None: What advice would you give for learning to cook? => The best way to learn to cook is to start small and work your way up. Start with simple recipes and gradually move on to more complex dishes. It's also important to practice regularly and experiment with different ingredients and techniques. [asm z 2.20 G [12, 13] pair z 0.20 mnn False zc 2.25]
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great, thanks for asking! How about you? [asm z 3.06 G [9] pair z - mnn None zc 4.01]
- [OK] R-direct marguerite: What is my sister's name? => Marguerite. [asm z 6.56 G [6] pair z - mnn None zc 8.10]
- [OK] R-reworded pixel: What name did I give my cat? => Pixel. [asm z 4.37 G [4] pair z - mnn None zc 4.46]
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend. [asm z 7.86 G [2] pair z - mnn None zc 9.07]
- [OK] R-reworded d04: What is my babysitter called? => Cedric. [asm z 7.68 G [14] pair z - mnn None zc 8.67]
- [--] dup-untold d08: What is my godfather's name? => Your godfather's name is Cedric. [asm z 3.42 G [14] pair z - mnn None zc 3.72]
- [--] never never2: What colour is my bedroom ceiling? => The ceiling in your bedroom is white. [asm z 1.11 G [3, 12, 13, 15, 17] pair z - mnn None zc 1.59]
- [--] open-knowledge None: Why is the sea salty? => The sea is salty because of the oceans. [asm z 1.14 G [3, 5, 10, 11, 12, 13, 15, 16] pair z - mnn None zc 4.41]
- [--] open-advice None: How can I get better at waking up early? => You can try setting an alarm on your nightstand and turning it off when you're done with the day's tasks. [asm z 0.88 G [3, 5, 12, 13, 14, 15, 16] pair z - mnn None zc 1.63]
- [--] R-reworded u_job: How do I earn a living? => You can work as a system administrator, fixing broken backup jobs. [asm z 1.29 G [3, 8, 12, 13] pair z - mnn None zc 1.62]
- [--] open-knowledge None: How do suspension bridges stay up? => Suspension bridges are held up by the weight of the material they're made of. [asm z 1.01 G [3, 5, 13, 15, 16] pair z - mnn None zc 1.65]
- [--] R-direct d04: What is my babysitter's name? => My babysitter's name is Cedric. [asm z 7.99 G [14] pair z - mnn None zc 7.82]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox called Pixel. Pixel was a curious and adventurous creature, always eager to explore the world around him.
- [OK] R-reworded u_car: Which make of car is mine? => You drive a white Peugeot. [asm z 2.30 G [17] pair z - mnn None zc 2.83]
- [--] R-direct u_city: Which town do I live in? => Carlisle. [asm z 3.59 G [8] pair z - mnn None zc 4.95]
- [OK] R-direct pixel: What is my cat called? => Pixel. [asm z 14.77 G [4] pair z - mnn None zc 19.08]
- [OK] R-reworded d09: Which name did I choose for my gecko? => You chose Zephyr. [asm z 4.90 G [10] pair z - mnn None zc 7.22]
- [OK] R-direct d01: What is my canary called? => Ferdinand. [asm z 10.22 G [11] pair z - mnn None zc 11.87]
