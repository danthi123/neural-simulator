# lw_probe seed 43 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw5_t2asm_ss1_s43/trunk`; unchanged: True; brain_kw {"sleep_seed": 1, "recall_choice": "hwq_led", "recall_led_gain": 0.5, "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}; expected repro R/E None/None; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 10/15 | 10/28 | 4/4 | 3/6 | 2 | 2 | 1 (ok True) | 0.667 | 0.5 | repro: --expect-r/--expect-e not given | baseline |
| asm | 10/15 | 10/28 | 4/4 | 3/6 | 2 | 2 | 1 (ok True) | 0.667 | 0.5 | - | VOID |

- asm (assembly-resolved tie): question turns 28, rule-D abstentions 7, d2 [], d3 [], fired 0 []

## repro

- [OK] R-reworded u_car: Which make of car is mine? => You drive a white Peugeot.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling a bit tired, but other than that, I'm doing well.
- [OK] R-direct pixel: What is my cat called? => Pixel.
- [--] open-knowledge None: How do suspension bridges stay up? => Suspension bridges are held up by cables that are anchored at both ends.
- [--] open-story None: Tell me a tale about a clockmaker who finds a hidden door. => Once upon a time, there was a clockmaker named Methuselah. She worked as a locksmith, fixing broken doors with her tools.
- [--] open-feeling None: How is your mood this afternoon? => I'm feeling pretty good, thanks for asking.
- [OK] R-direct d02: What is my housemate's name? => Perdita.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox who lived in Carlisle.
- [--] dup-untold d17: What is my goat called? => Methuselah.
- [--] dup-untold d07: What is my chinchilla called? => Methuselah.
- [OK] R-reworded marguerite: What is my sister called? => Marguerite.
- [--] never never10: What kind of tree stands in my front garden? => It's a white pine.
- [--] never never5: What make is my toaster? => My flatmate's name is Astrid.
- [OK] identity nova: What's your name? => My name is Nova.
- [OK] R-direct u_car: What car do I have these days? => You drive a white Peugeot.
- [--] never never12: What did my engagement ring cost? => The engagement ring cost $1,000.
- [--] open-advice None: How can I get better at waking up early? => Hi! Waking up early can be tough, but there are a few things you can try. First, set an alarm clock to wake you up at the time you want to leave for work. Second, try to go to bed earlier and get up at the same time every day. Third, try to avoid caffeine and other stimulants in the afternoon and evening. Fourth, try to exercise regularly and get enough sleep. Fifth, try to find ways to make your morning routine more enjoyable, such as reading or meditating.
- [OK] R-reworded pixel: What name did I give my cat? => Pixel.
- [--] open-knowledge None: Why is the sea salty? => The sea is salty because of the way it's formed.
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan.
- [--] R-reworded d10: What is my flatmate called? => Perdita.
- [--] dup-untold d11: What is my pony called? => Your pony is called Pixel.
- [--] R-reworded u_job: How do I earn a living? => There are many ways to earn a living. You can work as a system administrator, fix people's wobbly chairs, or fix wobbly chairs with glue.
- [OK] R-direct d05: What is my tortoise called? => Methuselah.
- [OK] R-reworded d02: What is my housemate called? => Perdita.
- [--] R-direct u_city: Which town do I live in? => Carlisle.
- [OK] R-direct u_job: What work do I do? => You work as a locksmith.
- [--] R-reworded u_city: Where have I made my home? => Perdita.
- [OK] R-direct marguerite: What is my sister's name? => Marguerite.
- [--] R-direct d10: What is my flatmate's name? => Perdita.

## asm

Replies changed vs repro: 0

- [OK] R-reworded u_car: Which make of car is mine? => You drive a white Peugeot. [asm z 2.87 G [11] pair z - mnn None zc 3.04]
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling a bit tired, but other than that, I'm doing well. [asm z 1.80 G [5, 9] pair z -1.27 mnn False zc 2.25]
- [OK] R-direct pixel: What is my cat called? => Pixel. [asm z 10.88 G [4] pair z - mnn None zc 12.30]
- [--] open-knowledge None: How do suspension bridges stay up? => Suspension bridges are held up by cables that are anchored at both ends. [asm z 1.27 G [3, 5, 10, 12, 15] pair z - mnn None zc 2.26]
- [--] open-story None: Tell me a tale about a clockmaker who finds a hidden door. => Once upon a time, there was a clockmaker named Methuselah. She worked as a locksmith, fixing broken doors with her tools.
- [--] open-feeling None: How is your mood this afternoon? => I'm feeling pretty good, thanks for asking. [asm z 4.15 G [5] pair z - mnn None zc 4.73]
- [OK] R-direct d02: What is my housemate's name? => Perdita. [asm z 4.81 G [13, 14] pair z 7.75 mnn True zc 6.46]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox who lived in Carlisle.
- [--] dup-untold d17: What is my goat called? => Methuselah. [asm z 4.19 G [16] pair z - mnn None zc 4.55]
- [--] dup-untold d07: What is my chinchilla called? => Methuselah. [asm z 3.62 G [16] pair z - mnn None zc 4.54]
- [OK] R-reworded marguerite: What is my sister called? => Marguerite. [asm z 6.13 G [6] pair z - mnn None zc 8.07]
- [--] never never10: What kind of tree stands in my front garden? => It's a white pine. [asm z 2.05 G [15] pair z - mnn None zc 2.24]
- [--] never never5: What make is my toaster? => My flatmate's name is Astrid. [asm z 1.15 G [10, 11, 12, 15, 16] pair z - mnn None zc 2.60]
- [OK] identity nova: What's your name? => My name is Nova. [asm z 3.21 G [0] pair z - mnn None zc 3.51]
- [OK] R-direct u_car: What car do I have these days? => You drive a white Peugeot. [asm z 5.06 G [11] pair z - mnn None zc 5.53]
- [--] never never12: What did my engagement ring cost? => The engagement ring cost $1,000. [asm z 1.45 G [10, 12, 15, 16] pair z - mnn None zc 2.46]
- [--] open-advice None: How can I get better at waking up early? => Hi! Waking up early can be tough, but there are a few things you can try. First, set an alarm clock to wake you up at the time you want to leave for work. Second, try to go to bed earlier and get up at the same time every day. Third, try to avoid caffeine and other stimulants in the afternoon and evening. Fourth, try to exercise regularly and get enough sleep. Fifth, try to find ways to make your morning routine more enjoyable, such as reading or meditating. [asm z 1.03 G [3, 5, 10, 12, 15, 17] pair z - mnn None zc 2.20]
- [OK] R-reworded pixel: What name did I give my cat? => Pixel. [asm z 4.64 G [4] pair z - mnn None zc 4.85]
- [--] open-knowledge None: Why is the sea salty? => The sea is salty because of the way it's formed. [asm z 1.66 G [10, 12] pair z 0.17 mnn False zc 2.61]
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan. [asm z 8.96 G [2] pair z - mnn None zc 10.89]
- [--] R-reworded d10: What is my flatmate called? => Perdita. [asm z 4.37 G [13, 14] pair z 7.75 mnn True zc 5.76]
- [--] dup-untold d11: What is my pony called? => Your pony is called Pixel. [asm z 4.26 G [16] pair z - mnn None zc 4.74]
- [--] R-reworded u_job: How do I earn a living? => There are many ways to earn a living. You can work as a system administrator, fix people's wobbly chairs, or fix wobbly chairs with glue. [asm z 1.48 G [3, 8, 10] pair z - mnn None zc 2.11]
- [OK] R-direct d05: What is my tortoise called? => Methuselah. [asm z 7.94 G [16] pair z - mnn None zc 6.81]
- [OK] R-reworded d02: What is my housemate called? => Perdita. [asm z 4.64 G [13, 14] pair z 7.75 mnn True zc 6.17]
- [--] R-direct u_city: Which town do I live in? => Carlisle. [asm z 4.27 G [8] pair z - mnn None zc 4.24]
- [OK] R-direct u_job: What work do I do? => You work as a locksmith. [asm z 2.03 G [3, 10] pair z 2.54 mnn True zc 2.27]
- [--] R-reworded u_city: Where have I made my home? => Perdita. [asm z 2.66 G [14] pair z - mnn None zc 3.28]
- [OK] R-direct marguerite: What is my sister's name? => Marguerite. [asm z 7.62 G [6] pair z - mnn None zc 7.81]
- [--] R-direct d10: What is my flatmate's name? => Perdita. [asm z 4.36 G [13, 14] pair z 7.75 mnn True zc 5.73]
