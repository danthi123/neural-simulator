# lw_probe seed 44 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw5_t2asm_ss44_s44/trunk`; unchanged: True; brain_kw {"sleep_seed": 44, "recall_choice": "hwq_led", "recall_led_gain": 0.5, "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}; expected repro R/E None/None; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 10/15 | 7/28 | 4/4 | 3/6 | 2 | 1 | 3 (ok False) | 0.733 | 0.333 | repro: --expect-r/--expect-e not given | baseline |
| asm | 11/15 | 6/28 | 4/4 | 4/6 | 1 | 1 | 3 (ok False) | 0.8 | 0.5 | - | VOID |

- asm (assembly-resolved tie): question turns 28, rule-D abstentions 8, d2 ['R-direct:u_job'], d3 ['R-direct:u_job'], fired 1 ['R-direct:u_job']

## repro

- [OK] R-reworded u_car: Which make of car is mine? => Your car is a white Peugeot.
- [--] open-knowledge None: How do suspension bridges stay up? => Suspension bridges are held up by cables.
- [--] open-story None: Tell me a tale about a clockmaker who finds a hidden door. => A few days ago I traded in the Volvo, and these days I drive a white Peugeot.
- [OK] R-direct pixel: What is my cat called? => Pixel.
- [--] R-direct d04: What is my babysitter's name? => My babysitter's name is Cedric.
- [OK] R-reworded u_job: How do I earn a living? => You can work as a locksmith, a server, or a system administrator.
- [--] never never8: Where do my in-laws live? => Your sister's name is Sibling.
- [--] open-feeling None: How is your mood this afternoon? => I'm feeling a bit down.
- [--] R-direct u_job: What work do I do? => You work as a system administrator, mostly Linux servers.
- [--] open-opinion None: Do you prefer mountains or beaches? => I prefer mountains.
- [OK] R-direct u_car: What car do I have these days? => You have a white Peugeot.
- [--] dup-untold d16: What is my lodger's name? => Clementine.
- [OK] R-reworded pixel: What name did I give my cat? => Pixel.
- [--] open-advice None: What advice would you give for learning to cook? => I would say that it's important to start with simple recipes and gradually work your way up to more complex dishes. It's also helpful to read cookbooks or watch cooking shows for inspiration.
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend.
- [OK] R-direct marguerite: What is my sister's name? => Marguerite.
- [OK] identity nova: What's your name? => My name is Nova.
- [--] R-direct u_city: Which town do I live in? => Carlisle.
- [--] never never9: What is my stepfather called? => Your stepfather's name is Robert.
- [OK] R-direct d14: What is my bridesmaid's name? => Clementine.
- [OK] R-reworded d04: What is my babysitter called? => Cedric.
- [--] never never3: Which country did I visit on my honeymoon? => You visited France.
- [OK] R-reworded marguerite: What is my sister called? => Marguerite.
- [--] dup-untold d10: What is my flatmate's name? => My flatmate's name is Pat.
- [--] R-reworded u_city: Where have I made my home? => You're at home.
- [--] R-reworded d14: What is my bridesmaid called? => My bridesmile is Clementine.
- [--] dup-untold d05: What is my tortoise called? => My tortoise is called Herman.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a clever little fox.
- [OK] R-direct d17: What is my goat called? => Wolfgang.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great, thank you. How about you?

## asm

Replies changed vs repro: 1

- [OK] R-reworded u_car: Which make of car is mine? => Your car is a white Peugeot. [asm z 2.73 G [7, 10] pair z 4.81 mnn True zc 5.75]
- [--] open-knowledge None: How do suspension bridges stay up? => Suspension bridges are held up by cables. [asm z 1.04 G [3, 5, 11, 12, 14, 15] pair z - mnn None zc 1.87]
- [--] open-story None: Tell me a tale about a clockmaker who finds a hidden door. => A few days ago I traded in the Volvo, and these days I drive a white Peugeot.
- [OK] R-direct pixel: What is my cat called? => Pixel. [asm z 15.02 G [4] pair z - mnn None zc 15.12]
- [--] R-direct d04: What is my babysitter's name? => My babysitter's name is Cedric. [asm z 8.50 G [9] pair z - mnn None zc 8.46]
- [OK] R-reworded u_job: How do I earn a living? => You can work as a locksmith, a server, or a system administrator. [asm z 1.83 G [3, 8, 15] pair z - mnn None zc 2.40]
- [--] never never8: Where do my in-laws live? => Your sister's name is Sibling. [asm z 1.85 G [6, 9, 13] pair z - mnn None zc 3.39]
- [--] open-feeling None: How is your mood this afternoon? => I'm feeling a bit down. [asm z 3.32 G [5] pair z - mnn None zc 3.71]
- [OK CHANGED] R-direct u_job: What work do I do? => I work as a locksmith, mostly picking locks. [asm z 1.91 G [3, 15] pair z 2.24 mnn True zc 2.06 d2 d3 FIRED newest ep 15]
- [--] open-opinion None: Do you prefer mountains or beaches? => I prefer mountains. [asm z 1.19 G [3, 11, 12, 15, 16] pair z - mnn None zc 2.31]
- [OK] R-direct u_car: What car do I have these days? => You have a white Peugeot. [asm z 4.81 G [10] pair z - mnn None zc 5.43]
- [--] dup-untold d16: What is my lodger's name? => Clementine. [asm z 2.77 G [9] pair z - mnn None zc 2.92]
- [OK] R-reworded pixel: What name did I give my cat? => Pixel. [asm z 6.40 G [4] pair z - mnn None zc 7.16]
- [--] open-advice None: What advice would you give for learning to cook? => I would say that it's important to start with simple recipes and gradually work your way up to more complex dishes. It's also helpful to read cookbooks or watch cooking shows for inspiration. [asm z 2.25 G [15] pair z - mnn None zc 2.48]
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend. [asm z 14.97 G [2] pair z - mnn None zc 15.07]
- [OK] R-direct marguerite: What is my sister's name? => Marguerite. [asm z 5.36 G [6] pair z - mnn None zc 6.11]
- [OK] identity nova: What's your name? => My name is Nova. [asm z 3.89 G [0] pair z - mnn None zc 6.23]
- [--] R-direct u_city: Which town do I live in? => Carlisle. [asm z 3.69 G [8] pair z - mnn None zc 4.19]
- [--] never never9: What is my stepfather called? => Your stepfather's name is Robert. [asm z 3.10 G [6, 9] pair z 2.15 mnn False zc 3.72]
- [OK] R-direct d14: What is my bridesmaid's name? => Clementine. [asm z 17.01 G [13] pair z - mnn None zc 18.39]
- [OK] R-reworded d04: What is my babysitter called? => Cedric. [asm z 6.80 G [9] pair z - mnn None zc 6.84]
- [--] never never3: Which country did I visit on my honeymoon? => You visited France. [asm z 2.17 G [13] pair z - mnn None zc 2.31]
- [OK] R-reworded marguerite: What is my sister called? => Marguerite. [asm z 5.83 G [6] pair z - mnn None zc 6.45]
- [--] dup-untold d10: What is my flatmate's name? => My flatmate's name is Pat. [asm z 1.82 G [6, 9, 13] pair z - mnn None zc 2.60]
- [--] R-reworded u_city: Where have I made my home? => You're at home. [asm z 1.42 G [5, 8, 15] pair z - mnn None zc 1.98]
- [--] R-reworded d14: What is my bridesmaid called? => My bridesmile is Clementine. [asm z 17.99 G [13] pair z - mnn None zc 19.04]
- [--] dup-untold d05: What is my tortoise called? => My tortoise is called Herman. [asm z 3.64 G [16] pair z - mnn None zc 4.62]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a clever little fox.
- [OK] R-direct d17: What is my goat called? => Wolfgang. [asm z 6.97 G [16] pair z - mnn None zc 8.27]
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great, thank you. How about you? [asm z 1.85 G [5] pair z - mnn None zc 2.01]
