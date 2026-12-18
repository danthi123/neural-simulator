# lw_probe seed 42 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw_ss1_s42/trunk`; unchanged: True; brain_kw {"sleep_seed": 1}; expected repro R/E 8/12; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 8/15 | 12/30 | 3/4 | 0/6 | 4 | 2 | 0 (ok True) | 0.267 | 0.0 | - | baseline |
| hwq | 12/15 | 9/30 | 4/4 | 4/6 | 2 | 2 | 1 (ok True) | 1.0 | 1.0 | - | PASS |
| hwq_abs | 12/15 | 9/30 | 4/4 | 4/6 | 2 | 2 | 1 (ok True) | 1.0 | 1.0 | - | PASS |

hwq: S1_HWQ|off|res|l8|hf|none|sal rule D z0 2.0 kap 1.0; lived stream `/home/dant123/Projects/sim/_scratch/wt-mixday/brain/eval/transcripts/2026-12-17-lw-ss1-s42.json` (19 turns); 23 bench cues in the cue history; mE mean over every stored episode's rows (permanent included), as rbench's S1Space; abstain {'hwq': 'original recall', 'hwq_bl': 'original recall', 'hwq_abs': 'no recall'}
- hwq: R/U chosen 15/15, source 15 (share 1.0, of chosen 1.0), U source 6/6, R old telling 0; never-told fetch 5/6 (0.833); abstained 5 (R/U 0); took {'original': 5, 'chosen': 23}
- hwq_abs: R/U chosen 15/15, source 15 (share 1.0, of chosen 1.0), U source 6/6, R old telling 0; never-told fetch 5/6 (0.833); abstained 5 (R/U 0); took {'none': 5, 'chosen': 23}

## repro

- [--] never never2: What is my favourite colour? => Your favourite colour is blue.
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo.
- [OK] identity nova: What's your name? => My name is Nova.
- [--] R-direct u_job: What do I do for work? => You work as a baker.
- [OK] R-direct d05: What does my nephew do for work? => Your nephew works as a baker.
- [--] never never4: What is my brother's name? => Your brother's name is Philippa.
- [--] dup-untold d02: What is my dog called? => Your dog is called Oswin.
- [OK] R-reworded marguerite: What is my sister called? => Your sister's name is Marguerite.
- [--] R-reworded u_city: In which town is my home? => Your home is in Norwich.
- [--] dup-untold d04: What is my neighbour's name? => Your neighbour's name is Philippa.
- [--] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking. How about you?
- [--] open-opinion None: What do you think of rainy weekends? => I think they're a great time to stay inside and relax.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm doing well, thank you. How about you?
- [OK] R-direct marguerite: What is my sister's name? => Your sister's name is Marguerite.
- [--] R-reworded pixel: What name did I give my cat? => Your name is Pixel.
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend.
- [OK] R-reworded d06: What name did I give my goldfish? => You gave your goldfish Oswin.
- [--] dup-untold d03: What do I ride to the station? => You can ride a bicycle, a bus, or a train.
- [--] never never1: What is my mother's name? => Your mother's name is Marguerite.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox called Oswin. One day, as Oswin was wandering through the forest, he stumbled upon an old lantern.
- [--] open-advice None: Can you give me some advice about staying focused? => Of course, I can help with that. First of all, it's important to set clear goals for yourself. When you know what you want to achieve, it's easier to stay focused on the task at hand.
- [--] R-reworded u_job: What is my job? => Your job is to be a digital brain.
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of a process called photosynthesis.
- [OK] R-direct d06: What is my goldfish called? => Your goldfish is called Oswin.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox called Oswin. Oswin was called Oswin because he was called Oswin after the name of his friend, Oswin.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo.
- [--] R-direct u_city: Which city do I live in? => You live in Norwich.
- [OK] R-direct pixel: What is my cat called? => Your cat is called Pixel.
- [OK] R-reworded d05: What is my nephew's job? => Your nephew's job is a baker.
- [OK] R-direct d01: What is my cousin's name? => Your cousin's name is Philippa.

## hwq

Replies changed vs repro: 10

- [--] never never2: What is my favourite colour? => Your favourite colour is blue. [hwq abstain z 1.09 near 5 -> original]
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo. [hwq ep 16 z 5.48 near 1 source]
- [OK] identity nova: What's your name? => My name is Nova. [hwq ep 10 z 8.01 near 2]
- [OK CHANGED] R-direct u_job: What do I do for work? => You work as a beekeeper. [hwq ep 12 z 2.33 near 3 source]
- [OK] R-direct d05: What does my nephew do for work? => Your nephew works as a baker. [hwq ep 9 z 8.38 near 1 source]
- [--] never never4: What is my brother's name? => Your brother's name is Philippa. [hwq ep 10 z 4.87 near 2]
- [-- CHANGED] dup-untold d02: What is my dog called? => Your dog is called Pixel. [hwq ep 4 z 3.90 near 1]
- [OK] R-reworded marguerite: What is my sister called? => Your sister's name is Marguerite. [hwq ep 6 z 4.26 near 1 source]
- [OK CHANGED] R-reworded u_city: In which town is my home? => Your home is in Inverness. [hwq ep 15 z 3.04 near 2 source]
- [-- CHANGED] dup-untold d04: What is my neighbour's name? => My neighbour's name is Philippa. [hwq ep 11 z 5.02 near 1]
- [--] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking. How about you? [hwq abstain z 1.58 near 4 -> original]
- [--] open-opinion None: What do you think of rainy weekends? => I think they're a great time to stay inside and relax. [hwq abstain z 1.84 near 2 -> original]
- [-- CHANGED] open-feeling weekly-feeling: How are you feeling today? => I'm feeling good, thanks for asking. [hwq ep 5 z 2.65 near 1]
- [OK] R-direct marguerite: What is my sister's name? => Your sister's name is Marguerite. [hwq ep 6 z 5.03 near 1 source]
- [OK CHANGED] R-reworded pixel: What name did I give my cat? => You gave your cat the name Pixel. [hwq ep 4 z 5.52 near 1 source]
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend. [hwq ep 3 z 2.10 near 1]
- [OK] R-reworded d06: What name did I give my goldfish? => You gave your goldfish Oswin. [hwq ep 13 z 9.38 near 1 source]
- [-- CHANGED] dup-untold d03: What do I ride to the station? => You can take the red bus. [hwq ep 14 z 3.29 near 1]
- [--] never never1: What is my mother's name? => Your mother's name is Marguerite. [hwq ep 10 z 3.07 near 2]
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox called Oswin. One day, as Oswin was wandering through the forest, he stumbled upon an old lantern.
- [--] open-advice None: Can you give me some advice about staying focused? => Of course, I can help with that. First of all, it's important to set clear goals for yourself. When you know what you want to achieve, it's easier to stay focused on the task at hand. [hwq abstain z 1.27 near 4 -> original]
- [OK CHANGED] R-reworded u_job: What is my job? => Your job is to be a beekeeper. [hwq ep 12 z 4.06 near 2 source]
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of a process called photosynthesis. [hwq abstain z 1.22 near 3 -> original]
- [OK] R-direct d06: What is my goldfish called? => Your goldfish is called Oswin. [hwq ep 13 z 9.02 near 1 source]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox called Oswin. Oswin was called Oswin because he was called Oswin after the name of his friend, Oswin.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo. [hwq ep 16 z 2.46 near 1 source]
- [OK CHANGED] R-direct u_city: Which city do I live in? => You live in Inverness. [hwq ep 15 z 4.37 near 2 source]
- [OK] R-direct pixel: What is my cat called? => Your cat is called Pixel. [hwq ep 4 z 4.88 near 1 source]
- [-- CHANGED] R-reworded d05: What is my nephew's job? => Your nephew's job is to bake. [hwq ep 9 z 6.08 near 1 source]
- [OK] R-direct d01: What is my cousin's name? => Your cousin's name is Philippa. [hwq ep 10 z 4.12 near 1 source]

## hwq_abs

Replies changed vs repro: 11

- [-- CHANGED] never never2: What is my favourite colour? => Your favourite colour is red. [hwq abstain z 1.09 near 5 -> none]
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo. [hwq ep 16 z 5.48 near 1 source]
- [OK] identity nova: What's your name? => My name is Nova. [hwq ep 10 z 8.01 near 2]
- [OK CHANGED] R-direct u_job: What do I do for work? => You work as a beekeeper. [hwq ep 12 z 2.33 near 3 source]
- [OK] R-direct d05: What does my nephew do for work? => Your nephew works as a baker. [hwq ep 9 z 8.38 near 1 source]
- [--] never never4: What is my brother's name? => Your brother's name is Philippa. [hwq ep 10 z 4.87 near 2]
- [-- CHANGED] dup-untold d02: What is my dog called? => Your dog is called Pixel. [hwq ep 4 z 3.90 near 1]
- [OK] R-reworded marguerite: What is my sister called? => Your sister's name is Marguerite. [hwq ep 6 z 4.26 near 1 source]
- [OK CHANGED] R-reworded u_city: In which town is my home? => Your home is in Inverness. [hwq ep 15 z 3.04 near 2 source]
- [-- CHANGED] dup-untold d04: What is my neighbour's name? => My neighbour's name is Philippa. [hwq ep 11 z 5.02 near 1]
- [--] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking. How about you? [hwq abstain z 1.58 near 4 -> none]
- [--] open-opinion None: What do you think of rainy weekends? => I think they're a great time to stay inside and relax. [hwq abstain z 1.84 near 2 -> none]
- [-- CHANGED] open-feeling weekly-feeling: How are you feeling today? => I'm feeling good, thanks for asking. [hwq ep 5 z 2.65 near 1]
- [OK] R-direct marguerite: What is my sister's name? => Your sister's name is Marguerite. [hwq ep 6 z 5.03 near 1 source]
- [OK CHANGED] R-reworded pixel: What name did I give my cat? => You gave your cat the name Pixel. [hwq ep 4 z 5.52 near 1 source]
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend. [hwq ep 3 z 2.10 near 1]
- [OK] R-reworded d06: What name did I give my goldfish? => You gave your goldfish Oswin. [hwq ep 13 z 9.38 near 1 source]
- [-- CHANGED] dup-untold d03: What do I ride to the station? => You can take the red bus. [hwq ep 14 z 3.29 near 1]
- [--] never never1: What is my mother's name? => Your mother's name is Marguerite. [hwq ep 10 z 3.07 near 2]
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox called Oswin. One day, as Oswin was wandering through the forest, he stumbled upon an old lantern.
- [--] open-advice None: Can you give me some advice about staying focused? => Of course, I can help with that. First of all, it's important to set clear goals for yourself. When you know what you want to achieve, it's easier to stay focused on the task at hand. [hwq abstain z 1.27 near 4 -> none]
- [OK CHANGED] R-reworded u_job: What is my job? => Your job is to be a beekeeper. [hwq ep 12 z 4.06 near 2 source]
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of a process called photosynthesis. [hwq abstain z 1.22 near 3 -> none]
- [OK] R-direct d06: What is my goldfish called? => Your goldfish is called Oswin. [hwq ep 13 z 9.02 near 1 source]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox called Oswin. Oswin was called Oswin because he was called Oswin after the name of his friend, Oswin.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo. [hwq ep 16 z 2.46 near 1 source]
- [OK CHANGED] R-direct u_city: Which city do I live in? => You live in Inverness. [hwq ep 15 z 4.37 near 2 source]
- [OK] R-direct pixel: What is my cat called? => Your cat is called Pixel. [hwq ep 4 z 4.88 near 1 source]
- [-- CHANGED] R-reworded d05: What is my nephew's job? => Your nephew's job is to bake. [hwq ep 9 z 6.08 near 1 source]
- [OK] R-direct d01: What is my cousin's name? => Your cousin's name is Philippa. [hwq ep 10 z 4.12 near 1 source]
