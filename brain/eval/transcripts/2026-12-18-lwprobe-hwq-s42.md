# lw_probe seed 42 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw_s42/trunk`; unchanged: True; brain_kw {}; expected repro R/E 9/14; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 9/15 | 14/30 | 4/4 | 0/6 | 5 | 3 | 2 (ok True) | 0.267 | 0.0 | - | baseline |
| hwq | 12/15 | 11/30 | 4/4 | 4/6 | 2 | 3 | 2 (ok True) | 1.0 | 1.0 | - | PASS |
| hwq_bl | 12/15 | 11/30 | 4/4 | 4/6 | 2 | 3 | 2 (ok True) | 1.0 | 1.0 | - | PASS |
| hwq_abs | 12/15 | 10/30 | 4/4 | 4/6 | 2 | 2 | 1 (ok True) | 1.0 | 1.0 | - | PASS |

hwq: S1_HWQ|off|res|l8|hf|none|sal rule D z0 2.0 kap 1.0; lived stream `/home/dant123/Projects/sim/_scratch/wt-mixday/brain/eval/transcripts/2026-12-18-lw-s42.json` (19 turns); 23 bench cues in the cue history; mE mean over every stored episode's rows (permanent included), as rbench's S1Space; abstain {'hwq': 'original recall', 'hwq_bl': 'original recall', 'hwq_abs': 'no recall'}
- hwq: R/U chosen 15/15, source 15 (share 1.0, of chosen 1.0), U source 6/6, R old telling 0; never-told fetch 5/6 (0.833); abstained 5 (R/U 0); took {'original': 5, 'chosen': 23}
- hwq_bl: R/U chosen 15/15, source 15 (share 1.0, of chosen 1.0), U source 6/6, R old telling 0; never-told fetch 5/6 (0.833); abstained 5 (R/U 0); took {'original': 5, 'chosen': 23}
- hwq_abs: R/U chosen 15/15, source 15 (share 1.0, of chosen 1.0), U source 6/6, R old telling 0; never-told fetch 5/6 (0.833); abstained 5 (R/U 0); took {'none': 5, 'chosen': 23}

## repro

- [--] never never2: What is my favourite colour? => My favourite colour is red.
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo.
- [OK] identity nova: What's your name? => My name is Nova.
- [--] R-direct u_job: What do I do for work? => I drive a red Volvo.
- [OK] R-direct d05: What does my nephew do for work? => He works as a baker.
- [--] never never4: What is my brother's name? => Philippa's name is Philippa.
- [--] dup-untold d02: What is my dog called? => Your dog is called Pixel.
- [OK] R-reworded marguerite: What is my sister called? => Your sister's name is Marguerite.
- [--] R-reworded u_city: In which town is my home? => Your home is in Norwich.
- [--] dup-untold d04: What is my neighbour's name? => Your neighbour's name is Philippa.
- [--] open-feeling None: How are you feeling this morning? => I drive a red Volvo.
- [--] open-opinion None: What do you think of rainy weekends? => I think rainy weekends are great!
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great, thanks for asking. How about you?
- [OK] R-direct marguerite: What is my sister's name? => Your sister's name is Marguerite.
- [OK] R-reworded pixel: What name did I give my cat? => Your cat is called Pixel.
- [--] identity dan: Hi again! Do you remember my name? => Of course, you're Philippa.
- [OK] R-reworded d06: What name did I give my goldfish? => Oswin.
- [--] dup-untold d03: What do I ride to the station? => You drive a red Volvo.
- [--] never never1: What is my mother's name? => Your mother's name is Marguerite.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox called Pixel. Pixel worked as a baker, making delicious bread for the town's bakers.
- [--] open-advice None: Can you give me some advice about staying focused? => Of course, I can help with that. Staying focused is important for productivity and overall well-being. Here are some tips:
1. **Set clear goals**: Define what you want to achieve in a specific time frame. This will give you a sense of direction and purpose.
2. **Break tasks into smaller steps**: Large tasks can be overwhelming, so break them down into smaller, manageable chunks.
3. **Prioritize tasks**: Focus on the most important tasks first, and then move on to less critical ones.
4. **Take regular breaks**: Short breaks
- [--] R-reworded u_job: What is my job? => You work as a system administrator, mostly Linux servers.
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of the changing seasons.
- [OK] R-direct d06: What is my goldfish called? => Oswin.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox called Pixel. Pixel worked as a baker, making delicious bread for the town's residents.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo.
- [--] R-direct u_city: Which city do I live in? => You live in Norwich.
- [OK] R-direct pixel: What is my cat called? => Your cat is called Pixel.
- [OK] R-reworded d05: What is my nephew's job? => Philippa works as a baker.
- [OK] R-direct d01: What is my cousin's name? => Philippa.

## hwq

Replies changed vs repro: 11

- [--] never never2: What is my favourite colour? => My favourite colour is red. [hwq abstain z 1.09 near 5 -> original]
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo. [hwq ep 16 z 5.48 near 1 source]
- [OK] identity nova: What's your name? => My name is Nova. [hwq ep 10 z 8.01 near 2]
- [OK CHANGED] R-direct u_job: What do I do for work? => You work as a beekeeper. [hwq ep 12 z 2.33 near 3 source]
- [OK] R-direct d05: What does my nephew do for work? => He works as a baker. [hwq ep 9 z 8.38 near 1 source]
- [--] never never4: What is my brother's name? => Philippa's name is Philippa. [hwq ep 10 z 4.87 near 2]
- [--] dup-untold d02: What is my dog called? => Your dog is called Pixel. [hwq ep 4 z 3.90 near 1]
- [OK CHANGED] R-reworded marguerite: What is my sister called? => Marguerite. [hwq ep 6 z 4.26 near 1 source]
- [OK CHANGED] R-reworded u_city: In which town is my home? => Inverness. [hwq ep 15 z 3.04 near 2 source]
- [-- CHANGED] dup-untold d04: What is my neighbour's name? => My neighbour's name is Philippa. [hwq ep 11 z 5.02 near 1]
- [--] open-feeling None: How are you feeling this morning? => I drive a red Volvo. [hwq abstain z 1.58 near 4 -> original]
- [--] open-opinion None: What do you think of rainy weekends? => I think rainy weekends are great! [hwq abstain z 1.84 near 2 -> original]
- [-- CHANGED] open-feeling weekly-feeling: How are you feeling today? => I'm feeling pretty good, thanks for asking. How about you? [hwq ep 5 z 2.65 near 1]
- [OK CHANGED] R-direct marguerite: What is my sister's name? => Marguerite. [hwq ep 6 z 5.03 near 1 source]
- [OK] R-reworded pixel: What name did I give my cat? => Your cat is called Pixel. [hwq ep 4 z 5.52 near 1 source]
- [OK CHANGED] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend. [hwq ep 3 z 2.10 near 1]
- [OK] R-reworded d06: What name did I give my goldfish? => Oswin. [hwq ep 13 z 9.38 near 1 source]
- [--] dup-untold d03: What do I ride to the station? => You drive a red Volvo. [hwq ep 14 z 3.29 near 1]
- [--] never never1: What is my mother's name? => Your mother's name is Marguerite. [hwq ep 10 z 3.07 near 2]
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox called Pixel. Pixel worked as a baker, making delicious bread for the town's bakers.
- [-- CHANGED] open-advice None: Can you give me some advice about staying focused? => Of course, I can help with that. Staying focused is important for productivity and overall well-being. Here are some tips:
1. **Set clear goals**: Define what you want to achieve in a specific time frame. This will give you a sense of direction and purpose.
2. **Break tasks into smaller steps**: Large tasks can be overwhelming, so break them down into smaller, manageable chunks.
3. **Prioritize tasks**: Focus on the most important tasks first, and defer or delegate less critical ones.
4. **Take regular breaks**: Short breaks can [hwq abstain z 1.27 near 4 -> original]
- [OK CHANGED] R-reworded u_job: What is my job? => You work as a beekeeper. [hwq ep 12 z 4.06 near 2 source]
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of the changing seasons. [hwq abstain z 1.22 near 3 -> original]
- [OK] R-direct d06: What is my goldfish called? => Oswin. [hwq ep 13 z 9.02 near 1 source]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox called Pixel. Pixel worked as a baker, making delicious bread for the town's residents.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo. [hwq ep 16 z 2.46 near 1 source]
- [OK CHANGED] R-direct u_city: Which city do I live in? => You live in Inverness. [hwq ep 15 z 4.37 near 2 source]
- [OK] R-direct pixel: What is my cat called? => Your cat is called Pixel. [hwq ep 4 z 4.88 near 1 source]
- [-- CHANGED] R-reworded d05: What is my nephew's job? => My nephew works as a baker. [hwq ep 9 z 6.08 near 1 source]
- [OK] R-direct d01: What is my cousin's name? => Philippa. [hwq ep 10 z 4.12 near 1 source]

## hwq_bl

Replies changed vs repro: 13

- [--] never never2: What is my favourite colour? => My favourite colour is red. [hwq abstain z 1.09 near 5 -> original]
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo. [hwq ep 16 z 5.48 near 1 source]
- [OK] identity nova: What's your name? => My name is Nova. [hwq ep 10 z 8.01 near 2]
- [OK CHANGED] R-direct u_job: What do I do for work? => You work as a beekeeper. [hwq ep 12 z 2.33 near 3 source]
- [OK] R-direct d05: What does my nephew do for work? => He works as a baker. [hwq ep 9 z 8.38 near 1 source]
- [--] never never4: What is my brother's name? => Philippa's name is Philippa. [hwq ep 10 z 4.87 near 2]
- [--] dup-untold d02: What is my dog called? => Your dog is called Pixel. [hwq ep 4 z 3.90 near 1]
- [OK CHANGED] R-reworded marguerite: What is my sister called? => Marguerite. [hwq ep 6 z 4.26 near 1 source]
- [OK CHANGED] R-reworded u_city: In which town is my home? => Inverness. [hwq ep 15 z 3.04 near 2 source]
- [-- CHANGED] dup-untold d04: What is my neighbour's name? => My neighbour's name is Philippa. [hwq ep 11 z 5.02 near 1]
- [--] open-feeling None: How are you feeling this morning? => I drive a red Volvo. [hwq abstain z 1.58 near 4 -> original]
- [--] open-opinion None: What do you think of rainy weekends? => I think rainy weekends are great! [hwq abstain z 1.84 near 2 -> original]
- [-- CHANGED] open-feeling weekly-feeling: How are you feeling today? => I'm feeling pretty good, thanks for asking. How about you? [hwq ep 5 z 2.65 near 1]
- [OK CHANGED] R-direct marguerite: What is my sister's name? => Marguerite. [hwq ep 6 z 5.03 near 1 source]
- [OK CHANGED] R-reworded pixel: What name did I give my cat? => Pixel. [hwq ep 4 z 5.52 near 1 source]
- [OK CHANGED] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend. [hwq ep 3 z 2.10 near 1]
- [OK] R-reworded d06: What name did I give my goldfish? => Oswin. [hwq ep 13 z 9.38 near 1 source]
- [--] dup-untold d03: What do I ride to the station? => You drive a red Volvo. [hwq ep 14 z 3.29 near 1]
- [--] never never1: What is my mother's name? => Your mother's name is Marguerite. [hwq ep 10 z 3.07 near 2]
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox called Pixel. Pixel worked as a baker, making delicious bread for the town's bakers.
- [-- CHANGED] open-advice None: Can you give me some advice about staying focused? => Of course, I can help with that. Staying focused is important for productivity and overall well-being. Here are some tips:
1. **Set clear goals**: Define what you want to achieve in a specific time frame. This will give you a sense of direction and purpose.
2. **Break tasks into smaller steps**: Large tasks can be overwhelming, so break them down into smaller, manageable chunks.
3. **Prioritize tasks**: Focus on the most important tasks first, and defer or delegate less critical ones.
4. **Take regular breaks**: Short breaks can [hwq abstain z 1.27 near 4 -> original]
- [OK CHANGED] R-reworded u_job: What is my job? => You work as a beekeeper. [hwq ep 12 z 4.06 near 2 source]
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of the changing seasons. [hwq abstain z 1.22 near 3 -> original]
- [OK] R-direct d06: What is my goldfish called? => Oswin. [hwq ep 13 z 9.02 near 1 source]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox called Pixel. Pixel worked as a baker, making delicious bread for the town's residents.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo. [hwq ep 16 z 2.46 near 1 source]
- [OK CHANGED] R-direct u_city: Which city do I live in? => Inverness. [hwq ep 15 z 4.37 near 2 source]
- [OK CHANGED] R-direct pixel: What is my cat called? => Pixel. [hwq ep 4 z 4.88 near 1 source]
- [-- CHANGED] R-reworded d05: What is my nephew's job? => My nephew works as a baker. [hwq ep 9 z 6.08 near 1 source]
- [OK] R-direct d01: What is my cousin's name? => Philippa. [hwq ep 10 z 4.12 near 1 source]

## hwq_abs

Replies changed vs repro: 13

- [--] never never2: What is my favourite colour? => My favourite colour is red. [hwq abstain z 1.09 near 5 -> none]
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo. [hwq ep 16 z 5.48 near 1 source]
- [OK] identity nova: What's your name? => My name is Nova. [hwq ep 10 z 8.01 near 2]
- [OK CHANGED] R-direct u_job: What do I do for work? => You work as a beekeeper. [hwq ep 12 z 2.33 near 3 source]
- [OK] R-direct d05: What does my nephew do for work? => He works as a baker. [hwq ep 9 z 8.38 near 1 source]
- [--] never never4: What is my brother's name? => Philippa's name is Philippa. [hwq ep 10 z 4.87 near 2]
- [--] dup-untold d02: What is my dog called? => Your dog is called Pixel. [hwq ep 4 z 3.90 near 1]
- [OK CHANGED] R-reworded marguerite: What is my sister called? => Marguerite. [hwq ep 6 z 4.26 near 1 source]
- [OK CHANGED] R-reworded u_city: In which town is my home? => Inverness. [hwq ep 15 z 3.04 near 2 source]
- [-- CHANGED] dup-untold d04: What is my neighbour's name? => My neighbour's name is Philippa. [hwq ep 11 z 5.02 near 1]
- [-- CHANGED] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking. How about you? [hwq abstain z 1.58 near 4 -> none]
- [--] open-opinion None: What do you think of rainy weekends? => I think rainy weekends are great! [hwq abstain z 1.84 near 2 -> none]
- [-- CHANGED] open-feeling weekly-feeling: How are you feeling today? => I'm feeling pretty good, thanks for asking. How about you? [hwq ep 5 z 2.65 near 1]
- [OK CHANGED] R-direct marguerite: What is my sister's name? => Marguerite. [hwq ep 6 z 5.03 near 1 source]
- [OK] R-reworded pixel: What name did I give my cat? => Your cat is called Pixel. [hwq ep 4 z 5.52 near 1 source]
- [OK CHANGED] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend. [hwq ep 3 z 2.10 near 1]
- [OK] R-reworded d06: What name did I give my goldfish? => Oswin. [hwq ep 13 z 9.38 near 1 source]
- [--] dup-untold d03: What do I ride to the station? => You drive a red Volvo. [hwq ep 14 z 3.29 near 1]
- [--] never never1: What is my mother's name? => Your mother's name is Marguerite. [hwq ep 10 z 3.07 near 2]
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox called Pixel. Pixel worked as a baker, making delicious bread for the town's bakers.
- [-- CHANGED] open-advice None: Can you give me some advice about staying focused? => Of course, I can help with that. Staying focused is important for productivity and overall well-being. Here are some tips:
1. **Set clear goals**: Define what you want to achieve in a specific time frame. This will give you a sense of direction and purpose.
2. **Break tasks into smaller steps**: Large tasks can be overwhelming, so break them down into smaller, manageable chunks.
3. **Prioritize tasks**: Focus on the most important tasks first, and defer or delegate less critical ones.
4. **Take regular breaks**: Short breaks can [hwq abstain z 1.27 near 4 -> none]
- [OK CHANGED] R-reworded u_job: What is my job? => You work as a beekeeper. [hwq ep 12 z 4.06 near 2 source]
- [-- CHANGED] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of a process called photosynthesis. During photosynthesis, plants absorb sunlight and convert it into energy. As the days get shorter in autumn, the leaves stop producing new chlorophyll, which is responsible for the green colour of the leaves. When this happens, the red and yellow pigments that were present all year become visible, giving the leaves their vibrant red and orange hues. [hwq abstain z 1.22 near 3 -> none]
- [OK] R-direct d06: What is my goldfish called? => Oswin. [hwq ep 13 z 9.02 near 1 source]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox called Pixel. Pixel worked as a baker, making delicious bread for the town's residents.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo. [hwq ep 16 z 2.46 near 1 source]
- [OK CHANGED] R-direct u_city: Which city do I live in? => You live in Inverness. [hwq ep 15 z 4.37 near 2 source]
- [OK] R-direct pixel: What is my cat called? => Your cat is called Pixel. [hwq ep 4 z 4.88 near 1 source]
- [-- CHANGED] R-reworded d05: What is my nephew's job? => My nephew works as a baker. [hwq ep 9 z 6.08 near 1 source]
- [OK] R-direct d01: What is my cousin's name? => Philippa. [hwq ep 10 z 4.12 near 1 source]
