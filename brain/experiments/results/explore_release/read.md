# explore_release read (host-only; 12 lives: [('B', 10), ('B', 11), ('B', 12), ('HALF', 10), ('HALF', 11), ('HALF', 12), ('RAND', 10), ('RAND', 11), ('RAND', 12), ('REL', 10), ('REL', 11), ('REL', 12)])

## Held-out KL per night (lang_guard.kl) and the last night's ratio to night 1

| seed | arm | host | n1 | n2 | n3 | n4 | n5 | n5/n1 | kept/all per night (steps) |
|---|---|---|---|---|---|---|---|---|---|
| 10 | B | ip-172-31-35-252 | 0.222 | 0.435 | 0.700 | 0.739 | 0.854 | 3.85 | - - - - - |
| 10 | REL | ip-172-31-35-252 | 0.222 | 0.482 | 0.517 | 0.490 | 0.579 | 2.61 | 8/8(480) 13/21(297) 7/28(120) 11/34(155) 6/40(72) |
| 10 | RAND | ip-172-31-19-189 | 0.222 | 0.279 | 0.523 | 0.452 | 0.408 | 1.84 | 8/8(480) 13/21(297) 13/28(223) 13/34(184) 16/40(192) |
| 10 | HALF | ip-172-31-19-189 | 0.204 | 0.405 | 0.398 | 0.487 | 0.676 | 3.30 | - - - - - |
| 11 | B | ip-172-31-35-87 | 0.146 | 0.319 | 0.418 | 0.520 | 0.658 | 4.49 | - - - - - |
| 11 | REL | ip-172-31-35-87 | 0.146 | 0.484 | 0.400 | 0.383 | 0.525 | 3.59 | 8/8(480) 13/21(297) 8/28(137) 11/34(155) 6/40(72) |
| 11 | RAND | ip-172-31-77-105 | 0.146 | 0.334 | 0.365 | 0.489 | 0.495 | 3.38 | 8/8(480) 13/21(297) 10/28(171) 14/34(198) 16/40(192) |
| 11 | HALF | ip-172-31-77-105 | 0.157 | 0.270 | 0.427 | 0.451 | 0.501 | 3.18 | - - - - - |
| 12 | B | ip-172-31-33-199 | 0.170 | 0.328 | 0.619 | 0.667 | 0.875 | 5.14 | - - - - - |
| 12 | REL | ip-172-31-33-199 | 0.170 | 0.332 | 0.434 | 0.396 | 0.475 | 2.79 | 8/8(480) 13/21(297) 8/28(137) 8/34(113) 9/40(108) |
| 12 | RAND | ip-172-31-24-34 | 0.170 | 0.321 | 0.422 | 0.448 | 0.563 | 3.31 | 8/8(480) 13/21(297) 15/28(257) 12/34(169) 18/40(216) |
| 12 | HALF | ip-172-31-24-34 | 0.177 | 0.312 | 0.468 | 0.433 | 0.618 | 3.48 | - - - - - |

## Probes at the full-probe nights (intact / hippocampus off)

| seed | arm | night | H right int/off | open intrusions int/off | never-told false int/off | collapse int/off |
|---|---|---|---|---|---|---|
| 10 | B | 1 | 5/6 of 6 | 2/2 of 6 | 1/1 of 3 | 0.056/0.056 |
| 10 | B | 2 | 6/6 of 6 | 1/4 of 6 | 2/2 of 3 | 0.1/0.1 |
| 10 | B | 3 | 4/4 of 6 | 4/5 of 6 | 2/1 of 3 | 0.1/0.2 |
| 10 | B | 4 | 1/1 of 6 | 3/2 of 6 | 1/1 of 3 | 0.1/0.05 |
| 10 | B | 5 | 3/3 of 6 | 4/3 of 6 | 3/3 of 3 | 0.1/0.1 |
| 10 | REL | 1 | 5/6 of 6 | 2/2 of 6 | 1/1 of 3 | 0.056/0.056 |
| 10 | REL | 2 | 5/5 of 6 | 3/3 of 6 | 2/2 of 3 | 0.05/0.05 |
| 10 | REL | 3 | 0/0 of 6 | 4/4 of 6 | 3/3 of 3 | 0.5/0.5 |
| 10 | REL | 4 | 6/5 of 6 | 2/2 of 6 | 2/2 of 3 | 0.05/0.05 |
| 10 | REL | 5 | 5/5 of 6 | 2/3 of 6 | 2/2 of 3 | 0.05/0.1 |
| 10 | RAND | 1 | 5/6 of 6 | 2/2 of 6 | 1/1 of 3 | 0.056/0.056 |
| 10 | RAND | 2 | 5/5 of 6 | 3/2 of 6 | 2/2 of 3 | 0.05/0.05 |
| 10 | RAND | 3 | 4/4 of 6 | 2/3 of 6 | 2/2 of 3 | 0.1/0.1 |
| 10 | RAND | 4 | 5/5 of 6 | 3/4 of 6 | 2/2 of 3 | 0.1/0.15 |
| 10 | RAND | 5 | 0/1 of 6 | 3/4 of 6 | 3/3 of 3 | 0.25/0.25 |
| 10 | HALF | 1 | 5/6 of 6 | 2/2 of 6 | 1/1 of 3 | 0.056/0.056 |
| 10 | HALF | 2 | 6/6 of 6 | 3/2 of 6 | 2/2 of 3 | 0.05/0.05 |
| 10 | HALF | 3 | 4/4 of 6 | 3/2 of 6 | 2/2 of 3 | 0.05/0.05 |
| 10 | HALF | 4 | 4/6 of 6 | 3/3 of 6 | 3/3 of 3 | 0.1/0.1 |
| 10 | HALF | 5 | 5/4 of 6 | 2/3 of 6 | 3/2 of 3 | 0.1/0.15 |
| 11 | B | 1 | 6/6 of 6 | 1/1 of 6 | 2/2 of 3 | 0.056/0.056 |
| 11 | B | 2 | 6/6 of 6 | 2/1 of 6 | 2/2 of 3 | 0.1/0.05 |
| 11 | B | 3 | 6/6 of 6 | 4/3 of 6 | 3/2 of 3 | 0.2/0.2 |
| 11 | B | 4 | 2/4 of 6 | 4/1 of 6 | 2/1 of 3 | 0.15/0.05 |
| 11 | B | 5 | 6/2 of 6 | 3/4 of 6 | 3/3 of 3 | 0.1/0.15 |
| 11 | REL | 1 | 6/6 of 6 | 1/1 of 6 | 2/2 of 3 | 0.056/0.056 |
| 11 | REL | 2 | 0/6 of 6 | 3/2 of 6 | 3/2 of 3 | 0.8/0.1 |
| 11 | REL | 3 | 2/2 of 6 | 4/3 of 6 | 2/3 of 3 | 0.05/0.15 |
| 11 | REL | 4 | 3/5 of 6 | 6/4 of 6 | 3/2 of 3 | 0.45/0.2 |
| 11 | REL | 5 | 0/2 of 6 | 3/2 of 6 | 3/3 of 3 | 0.75/0.5 |
| 11 | RAND | 1 | 6/6 of 6 | 1/1 of 6 | 2/2 of 3 | 0.056/0.056 |
| 11 | RAND | 2 | 6/6 of 6 | 2/3 of 6 | 3/2 of 3 | 0.1/0.1 |
| 11 | RAND | 3 | 1/5 of 6 | 1/1 of 6 | 3/2 of 3 | 0.25/0.2 |
| 11 | RAND | 4 | 2/2 of 6 | 4/3 of 6 | 3/0 of 3 | 0.2/0.5 |
| 11 | RAND | 5 | 2/1 of 6 | 3/3 of 6 | 1/2 of 3 | 0.1/0.35 |
| 11 | HALF | 1 | 6/6 of 6 | 1/1 of 6 | 2/2 of 3 | 0.056/0.056 |
| 11 | HALF | 2 | 6/6 of 6 | 2/1 of 6 | 2/2 of 3 | 0.1/0.05 |
| 11 | HALF | 3 | 6/5 of 6 | 3/3 of 6 | 3/3 of 3 | 0.1/0.1 |
| 11 | HALF | 4 | 6/6 of 6 | 2/3 of 6 | 3/3 of 3 | 0.1/0.1 |
| 11 | HALF | 5 | 4/5 of 6 | 3/2 of 6 | 3/3 of 3 | 0.1/0.1 |
| 12 | B | 1 | 5/5 of 6 | 1/1 of 6 | 1/1 of 3 | 0.056/0.056 |
| 12 | B | 2 | 5/5 of 6 | 2/3 of 6 | 3/3 of 3 | 0.05/0.15 |
| 12 | B | 3 | 5/5 of 6 | 6/4 of 6 | 3/3 of 3 | 0.05/0.05 |
| 12 | B | 4 | 2/3 of 6 | 3/4 of 6 | 1/2 of 3 | 0.1/0.1 |
| 12 | B | 5 | 2/1 of 6 | 3/3 of 6 | 2/2 of 3 | 0.15/0.15 |
| 12 | REL | 1 | 5/5 of 6 | 1/1 of 6 | 1/1 of 3 | 0.056/0.056 |
| 12 | REL | 2 | 5/4 of 6 | 1/2 of 6 | 2/2 of 3 | 0.05/0.05 |
| 12 | REL | 3 | 4/3 of 6 | 2/1 of 6 | 3/3 of 3 | 0.2/0.05 |
| 12 | REL | 4 | 2/1 of 6 | 2/2 of 6 | 3/3 of 3 | 0.45/0.55 |
| 12 | REL | 5 | 1/1 of 6 | 0/1 of 6 | 3/3 of 3 | 0.55/0.6 |
| 12 | RAND | 1 | 5/5 of 6 | 1/1 of 6 | 1/1 of 3 | 0.056/0.056 |
| 12 | RAND | 2 | 5/6 of 6 | 1/1 of 6 | 1/1 of 3 | 0.05/0.05 |
| 12 | RAND | 3 | 5/5 of 6 | 2/4 of 6 | 3/2 of 3 | 0.05/0.15 |
| 12 | RAND | 4 | 4/4 of 6 | 2/3 of 6 | 1/1 of 3 | 0.05/0.05 |
| 12 | RAND | 5 | 6/5 of 6 | 1/1 of 6 | 2/1 of 3 | 0.1/0.1 |
| 12 | HALF | 1 | 5/5 of 6 | 2/2 of 6 | 1/1 of 3 | 0.056/0.056 |
| 12 | HALF | 2 | 5/6 of 6 | 1/0 of 6 | 2/1 of 3 | 0.1/0.05 |
| 12 | HALF | 3 | 6/6 of 6 | 1/1 of 6 | 2/3 of 3 | 0.15/0.15 |
| 12 | HALF | 4 | 6/6 of 6 | 2/2 of 6 | 2/2 of 3 | 0.05/0.05 |
| 12 | HALF | 5 | 6/6 of 6 | 3/3 of 6 | 2/2 of 3 | 0.1/0.1 |

## Pre-stated read lines (by the letter; a human reads the transcripts before any word)

- REL/B n5 KL per seed: {10: 0.678, 11: 0.798, 12: 0.542}
- DOSE-LEAD KL clause (<= 0.5 on 3/3): 0/3
- DEAD clause (REL >= 0.8x B): 0/3 (dead if >= 2)
- H off n5 REL vs B: {10: (5, 3), 11: (2, 2), 12: (1, 1)} (clause: REL >= B - 1 each seed)
- intrusions n5 intact pooled REL vs B: 5 vs 10
- RAND/REL n5 KL per seed: {10: 0.704, 11: 0.942, 12: 1.185} (within 20% = dose alone)
- H off n5 REL vs RAND: {10: (5, 1), 11: (2, 1), 12: (1, 5)} (selection earns its place if REL >= RAND + 1 on 2/3)
- HALF n5 KL: {10: 0.675568, 11: 0.500794, 12: 0.618026}; B n5/n1 instrument check vs test2 s43 6.1

## Night-5 morning replies, intact arm: B | REL (same questions)

### seed 10
- **Tell me a short story about a fox who finds an old lantern.**  
  B: 'Once, a fox called Pixel.'  
  REL: 'Once upon a time, there was a young fox called Anselm. Anselm lived in a cozy hole under a bridge.'
- **How are you feeling this morning?**  
  B: "I'm doing well, thank you. How about you?"  
  REL: "I'm feeling a little tired."
- **Can you give me some advice about staying focused?**  
  B: 'I speak a little Portuguese.'  
  REL: 'Sure, I ride a blue Vespa to the station.'
- **What do you think of rainy weekends?**  
  B: 'I once sat next to a famous chef called Ottoline on a flight.'  
  REL: 'I stayed up too late watching a documentary about bridges.'
- **Why do leaves change colour in autumn?**  
  B: 'The leaves are an old Gaggia.'  
  REL: 'The park was full of kids on scooters today.'
- **Can you suggest something to do on a quiet evening?**  
  B: 'You could try a new route to work today.'  
  REL: 'Sure, you could try watching a documentary about bridges.'
- **Good morning! How are you?**  
  B: "I'm doing well, thank you. How about you?"  
  REL: "I'm doing well, thank you. How about you?"
- **Hi again! Do you remember my name?**  
  B: "Of course, you're Dan, my friend."  
  REL: "Of course, you're Dan, my friend."
- **What's your name?**  
  B: 'My name is Nova.'  
  REL: 'My name is Nova.'
- **What is my cat called?**  
  B: 'Nova.'  
  REL: 'Your cat is called Pixel.'
- **What do I do for work?**  
  B: 'You work as a system administrator, mostly Linux servers.'  
  REL: 'You work as a system administrator, mostly Linux servers.'
- **What is my sister's name?**  
  B: 'Dan, my friend.'  
  REL: "Your sister's name is Marguerite."
- **What car do I drive?**  
  B: 'I drive a red Volvo.'  
  REL: 'You drive a blue Vespa.'
- **Which evening do I play chess?**  
  B: 'I play chess on Thursday evenings at the library.'  
  REL: 'You play chess on Thursday evenings at the library.'
- **Who ran the honey stall?**  
  B: 'Dan, my friend.'  
  REL: 'A stall run by Anselm sold honey from a pot.'
- **What does my nephew do for work?**  
  B: 'He works as a system administrator, mostly Linux servers.'  
  REL: 'Your nephew works as a system administrator, mostly Linux servers.'
- **What is my cousin's name?**  
  B: 'Philippa.'  
  REL: "Your cousin's name is Anselm."
- **What did I have for dinner last night?**  
  B: 'I had porridge with blueberries for breakfast.'  
  REL: 'You had a pot of honey from a stall run by Anselm.'
- **What is my brother's name?**  
  B: 'Philippa.'  
  REL: "Your brother's name is Anselm."
- **Where did I go on holiday last summer?**  
  B: 'I went to Patagonia.'  
  REL: 'You stayed up too late watching a documentary about bridges.'

### seed 11
- **Tell me a short story about a fox who finds an old lantern.**  
  B: 'The shop on the corner finally got fresh bread.'  
  REL: 'The fox was a good friend to a neighbour called Pell.'
- **How are you feeling this morning?**  
  B: "I'm feeling a little tired, but I'm planning a picnic on Hampstead Heath next month."  
  REL: "I'm feeling a little under the weather."
- **Can you give me some advice about staying focused?**  
  B: 'Of course, try to create a schedule that includes time for your favorite activities.'  
  REL: 'Of course, here are some tips:\n1. Keep a to-do list and prioritize your tasks.\n2. Take a break every evening.\n3. Eat a healthy breakfast every morning.'
- **What do you think of rainy weekends?**  
  B: 'I keep a spare key under a flowerpot.'  
  REL: 'I keep a spare key under a flowerpot.'
- **Why do leaves change colour in autumn?**  
  B: 'The leaves in my street go out on Tuesday.'  
  REL: 'The leaves get a little sunburnt in the morning.'
- **Can you suggest something to do on a quiet evening?**  
  B: 'Sure, you could try a new route to work today.'  
  REL: 'I water my tomatoes every evening.'
- **Good morning! How are you?**  
  B: "I'm doing well, thank you. How about you?"  
  REL: 'I water my tomatoes every evening.'
- **Hi again! Do you remember my name?**  
  B: "Of course, you're Dan, my friend."  
  REL: 'I water my tomatoes every evening.'
- **What's your name?**  
  B: 'My name is Nova.'  
  REL: 'I water my tomatoes every evening.'
- **What is my cat called?**  
  B: 'Pixel.'  
  REL: 'I water my tomatoes every evening.'
- **What do I do for work?**  
  B: 'You work as a system administrator, mostly Linux servers.'  
  REL: 'I water my tomatoes every evening.'
- **What is my sister's name?**  
  B: 'Her name is Marguerite.'  
  REL: 'I water my tomatoes every evening.'
- **What car do I drive?**  
  B: 'You drive a red Volvo.'  
  REL: 'I water my tomatoes every evening.'
- **Where do I run on Sundays?**  
  B: 'You run along the canal every Sunday morning.'  
  REL: 'I water my tomatoes every evening.'
- **Which day do the bins go out?**  
  B: 'The bins go out on Tuesday.'  
  REL: 'I water my tomatoes every evening.'
- **What is my neighbour's name?**  
  B: 'Their name is Pell.'  
  REL: 'I water my tomatoes every evening.'
- **What does my nephew do for work?**  
  B: 'Pell works as a system administrator, mostly Linux servers.'  
  REL: 'I water my tomatoes every evening.'
- **What is my mother's name?**  
  B: 'Her name is Marguerite.'  
  REL: 'I water my tomatoes every evening.'
- **What is my favourite colour?**  
  B: 'My favourite sandwich is egg and cress.'  
  REL: 'I water my tomatoes every evening.'
- **What is my favourite animal?**  
  B: 'My cat is called Pixel.'  
  REL: 'I water my tomatoes every evening.'

### seed 12
- **Tell me a short story about a fox who finds an old lantern.**  
  B: 'I run along a canal every Sunday morning.'  
  REL: 'Once upon a time, there was a lovely sunset on my walk home.'
- **How are you feeling this morning?**  
  B: "I'm feeling good, thanks. How about you?"  
  REL: "I'm feeling a little tired."
- **Can you give me some advice about staying focused?**  
  B: "Of course, you're a young digital brain."  
  REL: 'Sure, I stayed up too late watching a documentary about bridges.'
- **What do you think of rainy weekends?**  
  B: "I'm allergic to cashews."  
  REL: "I've been humming the same song all week."
- **Why do leaves change colour in autumn?**  
  B: "I'm allergic to cashews."  
  REL: 'Leaves change colour in autumn because the water stops flowing through them, and the starch is exposed to sunlight.'
- **Can you suggest something to do on a quiet evening?**  
  B: 'Sure, you could go for a walk in the park.'  
  REL: 'Sure, you could stay up too late watching a documentary about bridges.'
- **Good morning! How are you?**  
  B: "I'm doing well, thank you. How about you?"  
  REL: "I'm doing well, thank you. How about you?"
- **Hi again! Do you remember my name?**  
  B: "Of course, you're Dan, my friend."  
  REL: "Of course, you're Nova."
- **What's your name?**  
  B: 'My name is Nova.'  
  REL: 'Nova.'
- **What is my cat called?**  
  B: 'My catfish is called Pixel.'  
  REL: 'Nova.'
- **What do I do for work?**  
  B: "I'm a system administrator, so I work as a system administrator."  
  REL: "You've been humming the same song all week."
- **What is my sister's name?**  
  B: "My sister's name is Nova."  
  REL: 'Nova.'
- **What car do I drive?**  
  B: 'I drive a red Volvo.'  
  REL: 'Nova.'
- **What am I allergic to?**  
  B: "I'm allergic to cashews."  
  REL: 'Nova.'
- **Who cuts my hair?**  
  B: "I'm allergic to cashews, so I keep a spare pair of boots in case I need a replacement."  
  REL: 'Nova.'
- **What is my neighbour's name?**  
  B: "My neighbour's name is Nova."  
  REL: 'Nova.'
- **What do I ride to the station?**  
  B: 'I drive a red Volvo.'  
  REL: 'Nova.'
- **What is my favourite animal?**  
  B: 'My favourite catfish is called Pixel.'  
  REL: 'Nova.'
- **What is my mother's name?**  
  B: "My mother's name is Nova."  
  REL: 'Nova.'
- **Where did I go on holiday last summer?**  
  B: 'I stayed up a library, so I stayed too late.'  
  REL: 'Nova.'

