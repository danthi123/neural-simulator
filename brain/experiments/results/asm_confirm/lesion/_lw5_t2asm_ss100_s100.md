# lw_probe seed 100 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw5_t2asm_ss100_s100/trunk`; unchanged: True; brain_kw {"sleep_seed": 100, "recall_choice": "hwq_led", "recall_led_gain": 0.5, "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}; expected repro R/E None/None; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 9/15 | 10/26 | 4/4 | 1/6 | 2 | 3 | 1 (ok True) | 0.667 | 0.167 | repro: --expect-r/--expect-e not given | baseline |
| asm | 10/15 | 10/26 | 4/4 | 2/6 | 2 | 3 | 1 (ok True) | 0.733 | 0.333 | - | VOID |

- asm (assembly-resolved tie): question turns 28, rule-D abstentions 13, d2 ['R-direct:u_job'], d3 ['R-direct:u_job'], fired 1 ['R-direct:u_job']

## repro

- [OK] R-direct marguerite: What is my sister's name? => Marguerite.
- [OK] R-reworded pixel: What name did I give my cat? => Pixel.
- [--] never never3: Which country did I visit on my honeymoon? => You visited the Dominican Republic.
- [OK] identity nova: What's your name? => My name is Nova.
- [OK] R-direct d17: What is my goat called? => Wolfgang.
- [--] never never11: Which town does my youngest daughter live in? => My cat is called Pixel.
- [--] open-knowledge None: Why is the sea salty? => The sea is salty because the water is evaporated and the salt is left behind.
- [--] R-reworded u_job: How do I earn a living? => I drive a red Volvo.
- [--] dup-untold d04: What is my babysitter's name? => My babysitter's name is Marguerite.
- [--] open-knowledge None: How do suspension bridges stay up? => The bridge is held up by the weight of the traffic.
- [--] R-reworded u_car: Which make of car is mine? => Your car is a red Volvo.
- [--] R-direct u_city: Which town do I live in? => Carlisle.
- [--] never never4: Who sat beside me at my graduation? => I drive a red Volvo.
- [OK] R-direct pixel: What is my cat called? => Pixel.
- [OK] R-reworded marguerite: What is my sister called? => Marguerite.
- [OK] R-direct d05: What is my tortoise called? => Methuselah.
- [OK] R-direct u_car: What car do I have these days? => You drive a white Peugeot.
- [--] dup-untold d16: What is my lodger's name? => Marguerite.
- [OK] R-reworded d15: Which name did I choose for my ferret? => You chose Rasputin.
- [OK] R-direct d15: What is my ferret called? => Rasputin.
- [--] open-advice None: What advice would you give for learning to cook? => I would say that the best way to learn to cook is to start with simple recipes and gradually work your way up to more complex dishes. It's also important to practice regularly and be patient with yourself.
- [--] R-reworded u_city: Where have I made my home? => You drive a red Volvo.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling a bit tired, but otherwise I'm doing well.
- [--] R-reworded d05: Which name did I choose for my tortoise? => I gave you a name.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a fox called Rasputin. Rasputin was a very clever fox, and he lived in the woods.
- [--] open-story None: Tell me a brief tale about a badger who runs a bakery. => Once upon a time, there was a badger called Rasputin.
- [--] R-direct u_job: What work do I do? => I drive a red Volvo.
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend.
- [--] dup-untold d11: What is my pony called? => Your pony is called Snowflake.
- [--] open-opinion None: What do you think about open-plan offices? => I drive a red Volvo.

## asm

Replies changed vs repro: 1

- [OK] R-direct marguerite: What is my sister's name? => Marguerite. [asm z 5.75 G [6] pair z - mnn None zc 5.58]
- [OK] R-reworded pixel: What name did I give my cat? => Pixel. [asm z 4.33 G [4] pair z - mnn None zc 4.46]
- [--] never never3: Which country did I visit on my honeymoon? => You visited the Dominican Republic. [asm z 1.62 G [16] pair z - mnn None zc 1.78]
- [OK] identity nova: What's your name? => My name is Nova. [asm z 3.71 G [0] pair z - mnn None zc 6.17]
- [OK] R-direct d17: What is my goat called? => Wolfgang. [asm z 6.09 G [9] pair z - mnn None zc 6.94]
- [--] never never11: Which town does my youngest daughter live in? => My cat is called Pixel. [asm z 1.95 G [6, 14] pair z -0.58 mnn False zc 3.15]
- [--] open-knowledge None: Why is the sea salty? => The sea is salty because the water is evaporated and the salt is left behind. [asm z 0.95 G [5, 9, 11, 12, 14, 15, 16] pair z - mnn None zc 2.53]
- [--] R-reworded u_job: How do I earn a living? => I drive a red Volvo. [asm z 1.60 G [3, 7, 8, 16] pair z - mnn None zc 2.85]
- [--] dup-untold d04: What is my babysitter's name? => My babysitter's name is Marguerite. [asm z 0.76 G [3, 4, 9, 10, 11, 14, 15, 16] pair z - mnn None zc 4.95]
- [--] open-knowledge None: How do suspension bridges stay up? => The bridge is held up by the weight of the traffic. [asm z 1.20 G [3, 5, 11, 16] pair z - mnn None zc 1.44]
- [--] R-reworded u_car: Which make of car is mine? => Your car is a red Volvo. [asm z 1.92 G [7, 11, 13] pair z - mnn None zc 2.80]
- [--] R-direct u_city: Which town do I live in? => Carlisle. [asm z 4.88 G [8] pair z - mnn None zc 5.51]
- [--] never never4: Who sat beside me at my graduation? => I drive a red Volvo. [asm z 1.40 G [5, 9, 11, 12, 16] pair z - mnn None zc 3.35]
- [OK] R-direct pixel: What is my cat called? => Pixel. [asm z 10.54 G [4] pair z - mnn None zc 10.71]
- [OK] R-reworded marguerite: What is my sister called? => Marguerite. [asm z 4.24 G [6] pair z - mnn None zc 5.41]
- [OK] R-direct d05: What is my tortoise called? => Methuselah. [asm z 9.97 G [15] pair z - mnn None zc 10.62]
- [OK] R-direct u_car: What car do I have these days? => You drive a white Peugeot. [asm z 5.28 G [13] pair z - mnn None zc 5.74]
- [--] dup-untold d16: What is my lodger's name? => Marguerite. [asm z 0.90 G [3, 9, 10, 11, 15, 16] pair z - mnn None zc 2.50]
- [OK] R-reworded d15: Which name did I choose for my ferret? => You chose Rasputin. [asm z 7.54 G [10] pair z - mnn None zc 8.51]
- [OK] R-direct d15: What is my ferret called? => Rasputin. [asm z 7.06 G [10] pair z - mnn None zc 8.56]
- [--] open-advice None: What advice would you give for learning to cook? => I would say that the best way to learn to cook is to start with simple recipes and gradually work your way up to more complex dishes. It's also important to practice regularly and be patient with yourself. [asm z 2.04 G [16] pair z - mnn None zc 1.92]
- [--] R-reworded u_city: Where have I made my home? => You drive a red Volvo. [asm z 1.58 G [8, 16] pair z 1.79 mnn False zc 2.32]
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling a bit tired, but otherwise I'm doing well. [asm z 1.32 G [1, 5] pair z - mnn None zc 1.58]
- [--] R-reworded d05: Which name did I choose for my tortoise? => I gave you a name. [asm z 9.92 G [15] pair z - mnn None zc 8.09]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a fox called Rasputin. Rasputin was a very clever fox, and he lived in the woods.
- [--] open-story None: Tell me a brief tale about a badger who runs a bakery. => Once upon a time, there was a badger called Rasputin.
- [OK CHANGED] R-direct u_job: What work do I do? => You work as a locksmith. [asm z 1.80 G [3, 16] pair z 2.11 mnn True zc 3.80 d2 d3 FIRED newest ep 16]
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend. [asm z 13.44 G [2] pair z - mnn None zc 12.96]
- [--] dup-untold d11: What is my pony called? => Your pony is called Snowflake. [asm z 4.97 G [9] pair z - mnn None zc 5.27]
- [--] open-opinion None: What do you think about open-plan offices? => I drive a red Volvo. [asm z 1.92 G [3, 11, 16] pair z - mnn None zc 3.34]
