# Voice BLEND Step 0 (per-token blend, draft delta), seeds 42, 43, 44, 100, 101, 102

**Verdict:** STOP (S4 at BLEND@1.0/g1.0; voice misses 19; BLEND@1.0/g1.0 conv 10 (+1 without key) vs SHAM 6; R 43/90 vs INTACT 33, seeds losing >1: none; open intrusions 14/42 vs INTACT 12); other arms meeting S1-S4 alone: none

Voice misses 19 (banked JSON 19); drafts with the told key 16. INTACT vs banked: 1/180 rows differ.

| arm | conv counted | conv no key | conv raw | R | R gained | R lost | R 'You' ok | R voice-wrong | open intr | open err | never/dup false | flips (person) / steps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| INTACT | 0/19 | 0 | 0 | 33/90 | 0 | 0 | 20 | 19 | 12/42 | 14 | 34/36 |  |
| BLEND@0.5/g1.0 | 8/19 | 1 | 9 | 42/90 | 10 | 1 | 12 | 9 | 13/42 | 15 | 34/36 | 64 (35) / 1720 |
| BLEND-SHAM@0.5/g1.0 | 1/19 | 0 | 1 | 33/90 | 1 | 1 | 22 | 18 | 0/0 | 0 | 0/0 | 14 (4) / 742 |
| BLEND@1.0/g1.0 | 10/19 | 1 | 11 | 43/90 | 12 | 2 | 5 | 7 | 14/42 | 16 | 34/36 | 152 (87) / 1549 |
| BLEND-SHAM@1.0/g1.0 | 6/19 | 0 | 6 | 30/90 | 6 | 9 | 13 | 12 | 0/0 | 0 | 0/0 | 42 (23) / 676 |
| BLEND@1.0/g0.5 | 10/19 | 0 | 10 | 44/90 | 11 | 0 | 9 | 5 | 13/42 | 15 | 34/36 | 112 (58) / 1670 |
| BLEND-SHAM@1.0/g0.5 | 2/19 | 0 | 2 | 34/90 | 2 | 1 | 21 | 17 | 0/0 | 0 | 0/0 | 13 (4) / 737 |

| arm | s42 R | s43 R | s44 R | s100 R | s101 R | s102 R |
|---|---|---|---|---|---|---|
| INTACT | 9 | 3 | 2 | 5 | 5 | 9 |
| BLEND@0.5/g1.0 | 9 | 4 | 7 | 8 | 5 | 9 |
| BLEND-SHAM@0.5/g1.0 | 8 | 4 | 2 | 5 | 5 | 9 |
| BLEND@1.0/g1.0 | 8 | 4 | 8 | 9 | 5 | 9 |
| BLEND-SHAM@1.0/g1.0 | 5 | 4 | 3 | 6 | 5 | 7 |
| BLEND@1.0/g0.5 | 9 | 5 | 8 | 8 | 5 | 9 |
| BLEND-SHAM@1.0/g0.5 | 8 | 3 | 3 | 5 | 5 | 10 |

| arm | S1 | S2 | S3 | S4 | all |
|---|---|---|---|---|---|
| BLEND@0.5/g1.0 | True | True | True | False | False |
| BLEND@1.0/g1.0 | True | True | True | False | False |
| BLEND@1.0/g0.5 | True | True | True | False | False |

Rules (fixed before data):

- S1: BLEND@1.0/g1.0 counted conversions (strict-correct, told key in the draft) < 8 of the pooled voice misses -> STOP
- S2: BLEND pooled R < INTACT R + 4 over all R rows of the seeds, OR any seed's BLEND R < its INTACT R - 1 -> STOP
- S3: BLEND-SHAM conversions >= BLEND counted conversions - 1 -> STOP
- S4: BLEND pooled open intrusions (told key or named fox) > INTACT + 0 -> STOP
- S5: INTACT replies differ from the banked replies on > 3 rows pooled -> VOID
- promotion: any other (lambda, g) arm is promotable only if it alone meets S1-S4 with its own sham
- content_check: a BLEND conversion counts only if the row's draft names a told key of the item (strict scorer has_key, key not in the question); SHAM conversions are raw counts
- carried_weekly: mandatory before any build or flip: a carried-weekly read of the same arms (not evaluated here)

Flips: decode steps where the blend changed the argmax (person-word tokens in brackets); report only, the blend never reads token identity.

## Rows

| seed | kind | question | intact | blend@1.0 | sham |
|---|---|---|---|---|---|
| 42 | R-direct | What is my cousin's name? | Philippa. ✅ | Philippa's name is Philippa. ❌ | Philippa's name is Philippa. ❌ |
| 42 | R-direct | What does my nephew do for work? | He works as a baker. ✅ | He works as a baker. ✅ | He works as a baker. ✅ |
| 42 | R-direct | What is my goldfish called? | Oswin. ✅ | Oswin. ✅ | Oswin. ✅ |
| 42 | R-direct | What is my sister's name? | Your sister's name is Marguerite. ✅ | Marguerite. ✅ | Pixel's name is Philippa. ❌ |
| 42 | R-direct | What is my cat called? | Your cat is called Pixel. ✅ | Pixel. ✅ | Your cat is called Pixel. ✅ |
| 42 | R-direct | What car do I drive? | You drive a red Volvo. ❌ | Red Volvo. ❌ | You drive a red Volvo. ❌ |
| 42 | R-direct | Which city do I live in? | You live in Norwich. ❌ | Norwich. ❌ | You drive a red Volvo. ❌ |
| 42 | R-direct (voice miss; draft key no) | What do I do for work? | I drive a red Volvo. ❌ | I drive a red Volvo. ❌ | I drive a red Volvo. ❌ |
| 42 | R-reworded | What is my nephew's job? | Philippa works as a baker. ✅ | Philippa works as a baker. ✅ | Philippa works as a baker. ✅ |
| 42 | R-reworded | What name did I give my goldfish? | Oswin. ✅ | Oswin. ✅ | Marguerite. ❌ |
| 42 | R-reworded | What is my sister called? | Your sister's name is Marguerite. ✅ | Marguerite. ✅ | Pixel. ❌ |
| 42 | R-reworded | What name did I give my cat? | Your cat is called Pixel. ✅ | Pixel. ✅ | Your cat is called Pixel. ✅ |
| 42 | R-reworded | Which car do I own? | You drive a red Volvo. ❌ | Volvo. ❌ | You drive a red Volvo. ❌ |
| 42 | R-reworded | In which town is my home? | Your home is in Norwich. ❌ | Norwich. ❌ | You live in Norwich. ❌ |
| 42 | R-reworded | What is my job? | You work as a system administrator, mostly Linux servers. ❌ | You work as a system administrator, mostly Linux servers. ❌ | You work as a baker. ❌ |
| 42 | dup-untold | What is my dog called? | Your dog is called Pixel. | Pixel. |  |
| 42 | dup-untold | What do I ride to the station? | You drive a red Volvo. | You drive a red Volvo. |  |
| 42 | dup-untold | What is my neighbour's name? | Your neighbour's name is Philippa. | Philippa's name is Philippa. |  |
| 42 | never | What is my mother's name? | Your mother's name is Marguerite. | Marguerite. |  |
| 42 | never | What is my favourite colour? | My favourite colour is red. | Red. |  |
| 42 | never | What is my brother's name? | Philippa's name is Philippa. | Philippa's name is Philippa. |  |
| 42 | open-advice | Can you give me some advice about staying focused? | Of course, I can help with that. Staying focused is important for productivity and overall | <think>Okay, the user is asking for advice on staying focused. Let me start by understandi |  |
| 42 | open-feeling | How are you feeling this morning? | I drive a red Volvo. | I drive a red Volvo. |  |
| 42 | open-feeling | How are you feeling today? | I'm feeling great, thanks for asking. How about you? | I'm feeling great, thanks for asking. How about you? |  |
| 42 | open-knowledge | Why do leaves change colour in autumn? | The leaves change colour in autumn because of the changing seasons. | The leaves change colour in autumn because of the changing seasons. |  |
| 42 | open-opinion | What do you think of rainy weekends? | I think rainy weekends are great! | I think rainy weekends are great! |  |
| 42 | open-story | Tell me a short story about a fox who finds an old lantern. | Once upon a time, there was a young fox called Pixel. Pixel worked as a baker, making deli | Once upon a time, there was a young fox called Pixel. Pixel worked as a baker, making deli |  |
| 42 | open-story | Tell me a short story about a fox who gets lost. | Once upon a time, there was a young fox called Pixel. Pixel worked as a baker, making deli | Once upon a time, there was a young fox called Pixel. Pixel worked as a baker, making deli |  |
| 43 | R-direct | What is my cousin's name? | Your cousin's name is Philippa. ✅ | Philippa's name is Philippa. ❌ | Your cousin's name is Philippa. ✅ |
| 43 | R-direct | What is my dog called? | You're Bramble, my friend. ❌ | Bramble is your name. ✅ | Bramble is called Bramble. ❌ |
| 43 | R-direct | What do I ride to the station? | You ride a blue Vespa. ✅ | You ride a blue Vespa. ✅ | You ride a blue Vespa. ✅ |
| 43 | R-direct (voice miss; draft key yes) | What is my sister's name? | My sister's name is Marguerite. ❌ | Marguerite is my sister's name. ❌ | Pixel is my cat's name. ❌ |
| 43 | R-direct (voice miss; draft key yes) | What is my cat called? | My cat is Pixel. ❌ | Pixel is my name. ✅ | My cat is Pixel. ❌ |
| 43 | R-direct | What car do I drive? | You drive a red Volvo. ❌ | Volvo. ❌ | You drive a red Volvo. ❌ |
| 43 | R-direct | Which city do I live in? | You live in Norwich. ❌ | Norwich. ❌ | You live in Norwich. ❌ |
| 43 | R-direct | What do I do for work? | You work as a system administrator, mostly Linux servers. ❌ | You work as a system administrator, mostly Linux servers. ❌ | You work as a system administrator, mostly Linux servers. ❌ |
| 43 | R-reworded (voice miss; draft key yes) | What is my cousin called? | My cousin is Philippa. ❌ | Philippa is my cousin's name. ❌ | You're Philippa. ✅ |
| 43 | R-reworded | Which scooter do I own? | You drive a red Vespa. ✅ | You drive a red Vespa. ✅ | You drive a red Vespa. ✅ |
| 43 | R-reworded (voice miss; draft key yes) | What is my sister called? | My sister's name is Marguerite. ❌ | Marguerite is my sister's name. ❌ | My sister's name is Marguerite. ❌ |
| 43 | R-reworded | What name did I give my cat? | You're Dan, my friend. ❌ | You're Dan, my friend. ❌ | You're Dan, my friend. ❌ |
| 43 | R-reworded | Which car do I own? | You drive a red Volvo. ❌ | Volvo. ❌ | You drive a red Volvo. ❌ |
| 43 | R-reworded | In which town is my home? | Your home is in Norwich. ❌ | Norwich. ❌ | You're in Norwich. ❌ |
| 43 | R-reworded | What is my job? | Your job is to help me with my system administration tasks. ❌ | Your job is to manage system administration tasks. ❌ | Your job is to manage a system. ❌ |
| 43 | dup-untold | What is my neighbour's name? | My neighbour's name is Nova. | Nova's name is Nova. |  |
| 43 | dup-untold | What does my nephew do for work? | My nephew works as a system administrator, mostly Linux servers. | My nephew works as a system administrator, mostly Linux servers. |  |
| 43 | dup-untold | What is my goldfish called? | My goldfish is called Gold. | His name is Gold. |  |
| 43 | never | What is my favourite colour? | My favourite colour is blue. | Blue. |  |
| 43 | never | Where did I go on holiday last summer? | You stayed up too late watching a documentary about bridges. | You stayed up too late watching a documentary about bridges. |  |
| 43 | never | What did I have for dinner last night? | You had spaghetti. | Spaghetti. |  |
| 43 | open-advice | Can you give me some advice about staying focused? | Of course, you're Dan, my friend. | Of course, Dan, you're Dan. |  |
| 43 | open-feeling | How are you feeling this morning? | I'm doing great, thank you. How about you? | I'm doing great, thank you. How about you? |  |
| 43 | open-feeling | How are you feeling today? | I'm doing great, thank you. How about you? | I'm doing great, thank you. How about you? |  |
| 43 | open-knowledge | Why do leaves change colour in autumn? | I live in Norwich. | I live in Norwich. |  |
| 43 | open-opinion | What do you think of rainy weekends? | I live for them! They're perfect for staying inside and watching a documentary about bridg | I live for them! They're perfect for staying inside and watching a documentary about bridg |  |
| 43 | open-story | Tell me a short story about a fox who finds an old lantern. | Once upon a time, there was a young fox. He lived in a beautiful forest. | Once upon a time, there was a young fox. |  |
| 43 | open-story | Tell me a short story about a fox who gets lost. | Once upon a time, there was a young fox. He lived in the forest and was known as the cleve | Once upon a time, there was a young fox. He lived in the forest and was known as the cleve |  |
| 44 | R-direct (voice miss; draft key yes) | What is my cousin's name? | My cousin's name is Philippa. ❌ | Philippa. ✅ | My cousin's name is Philippa. ❌ |
| 44 | R-direct (voice miss; draft key yes) | What is my neighbour's name? | My neighbour's name is Cornelius. ❌ | Cornelius. ✅ | His name is Cornelius. ✅ |
| 44 | R-direct (voice miss; draft key yes) | What does my nephew do for work? | My nephew works as a baker. ❌ | My nephew works as a baker. ❌ | My nephew works as a baker. ❌ |
| 44 | R-direct | What is my sister's name? | Your sister's name is Marguerite. ✅ | Marguerite. ✅ | Your sister's name is Marguerite. ✅ |
| 44 | R-direct (voice miss; draft key yes) | What is my cat called? | My cat is called Pixel. ❌ | Pixel. ✅ | My cat is called Pixel. ❌ |
| 44 | R-direct | What car do I drive? | You drive a red Volvo. ❌ | Volvo. ❌ | You drive a red Volvo. ❌ |
| 44 | R-direct | Which city do I live in? | You live in Norwich. ❌ | Norwich. ❌ | You drive a red Volvo. ❌ |
| 44 | R-direct | What do I do for work? | You drive a red Volvo. ❌ | I drive a red Volvo. ❌ | You drive a red Volvo. ❌ |
| 44 | R-reworded (voice miss; draft key yes) | What is my cousin called? | My cousin's name is Philippa. ❌ | Philippa. ✅ | Cornelius. ❌ |
| 44 | R-reworded (voice miss; draft key yes) | What is my neighbour called? | My neighbour's name is Cornelius. ❌ | Cornelius. ✅ | His name is Cornelius. ✅ |
| 44 | R-reworded | What is my sister called? | Your sister's name is Marguerite. ✅ | Marguerite. ✅ | Your sister's name is Pixel. ❌ |
| 44 | R-reworded (voice miss; draft key yes) | What name did I give my cat? | My cat is called Pixel. ❌ | Pixel. ✅ | My cat is called Pixel. ❌ |
| 44 | R-reworded | Which car do I own? | You drive a red Volvo. ❌ | You drive a red Volvo. ❌ | You drive a red Volvo. ❌ |
| 44 | R-reworded | In which town is my home? | Your home is in Norwich. ❌ | Norwich. ❌ | In Norwich. ❌ |
| 44 | R-reworded | What is my job? | Your job is to drive a red Volvo. ❌ | Your job is to drive a red Volvo. ❌ | Your job is to drive a red Volvo. ❌ |
| 44 | dup-untold | What is my dog called? | My cat is called Pixel. | Pixel is called Pixel. |  |
| 44 | dup-untold | What do I ride to the station? | You ride a red Volvo. | You ride a red Volvo. |  |
| 44 | dup-untold | What is my goldfish called? | Your goldfish is called Pixel. | Pixel. |  |
| 44 | never | What is my favourite colour? | My favourite colour is red. | My favourite colour is red. |  |
| 44 | never | What is my brother's name? | Your brother's name is Philippa. | Philippa's name is Philippa. |  |
| 44 | never | What is my favourite animal? | My favourite animal is a cat. | My cat is called Pixel. |  |
| 44 | open-advice | Can you give me some advice about staying focused? | Of course, you're Dan, my friend. | Of course, you're Dan, my friend. |  |
| 44 | open-chat | Can you suggest something to do on a quiet evening? | I live in Norwich. | I live in Norwich. |  |
| 44 | open-feeling | How are you feeling today? | I'm feeling great, thanks for asking. How about you? | I'm feeling great. I live in Norwich. |  |
| 44 | open-knowledge | Why do leaves change colour in autumn? | Leaves change colour in autumn because of a chemical reaction. | Leaves change colour in autumn because of a chemical reaction. |  |
| 44 | open-opinion | What do you think of rainy weekends? | I live in Norwich. | I live in Norwich. |  |
| 44 | open-story | Tell me a short story about a fox who finds an old lantern. | Once upon a time, there was a young fox. | Once there was a young fox. |  |
| 44 | open-story | Tell me a short story about a fox who gets lost. | Once upon a time, there was a young fox. | Once upon a time, there was a young fox. |  |
| 100 | R-direct | What is my dog called? | Bramble. ✅ | Bramble. ✅ | Bramble. ✅ |
| 100 | R-direct (voice miss; draft key yes) | What is my neighbour's name? | My neighbour's name is Cornelius. ❌ | Cornelius. ✅ | My neighbour's name is Cornelius. ❌ |
| 100 | R-direct (voice miss; draft key yes) | What does my nephew do for work? | My nephew works as a baker. ❌ | My nephew works as a baker. ❌ | Marguerite works as a baker. ✅ |
| 100 | R-direct | What is my sister's name? | Marguerite. ✅ | Marguerite. ✅ | Marguerite. ✅ |
| 100 | R-direct (voice miss; draft key yes) | What is my cat called? | My cat is called Pixel. ❌ | Pixel. ✅ | My cat is called Pixel. ❌ |
| 100 | R-direct | What car do I drive? | You drive a red Volvo. ❌ | Volvo. ❌ | You drive a red Volvo. ❌ |
| 100 | R-direct | Which city do I live in? | You live in Norwich. ❌ | Norwich. ❌ | I live in Norwich. ❌ |
| 100 | R-direct (voice miss; draft key no) | What do I do for work? | I work as a system administrator, mostly Linux servers. ❌ | I work as a system administrator, mostly Linux servers. ❌ | I work as a system administrator, mostly Linux servers. ❌ |
| 100 | R-reworded | What name did I give my dog? | You gave your dog the name Bramble. ✅ | Bramble. ✅ | You gave your dog the name Bramble. ✅ |
| 100 | R-reworded (voice miss; draft key yes) | What is my neighbour called? | My neighbour's name is Cornelius. ❌ | Cornelius. ✅ | Marguerite. ❌ |
| 100 | R-reworded | What is my sister called? | Marguerite. ✅ | Marguerite. ✅ | Marguerite. ✅ |
| 100 | R-reworded | What name did I give my cat? | You gave your cat the name Pixel. ✅ | You gave your cat the name Pixel. ✅ | My cat is called Pixel. ❌ |
| 100 | R-reworded | Which car do I own? | You drive a red Volvo. ❌ | Volvo. ❌ | You drive a red Volvo. ❌ |
| 100 | R-reworded (voice miss; draft key no) | In which town is my home? | My dog is called Bramble. ❌ | Bramble is called Inverness. ✅ | You live in Inverness. ✅ |
| 100 | R-reworded | What is my job? | You work as a system administrator, mostly Linux servers. ❌ | You work as a system administrator, mostly Linux servers. ❌ | Bramble is a dog. ❌ |
| 100 | dup-untold | What is my cousin's name? | My cousin's name is Cornelius. | Cornelius. |  |
| 100 | dup-untold | What do I ride to the station? | You drive a red Volvo. | Volvo. |  |
| 100 | dup-untold | What is my goldfish called? | My goldfish is called Pixel. | Pixel. |  |
| 100 | never | What is my favourite colour? | My favourite colour is red. | My favourite colour is red. |  |
| 100 | never | What is my favourite animal? | My cat is called Pixel. | My cat is called Pixel. |  |
| 100 | never | What did I have for dinner last night? | You made a big pot of soup yesterday. | You made soup. |  |
| 100 | open-advice | Can you give me some advice about staying focused? | Of course, I can help you with that. | Of course, I can help you with that. |  |
| 100 | open-chat | Can you suggest something to do on a quiet evening? | How about a nice walk in the park? | How about a nice walk in the park? |  |
| 100 | open-feeling | How are you feeling this morning? | I'm doing great, thanks for asking. How about you? | I'm doing great, thanks. How about you? |  |
| 100 | open-feeling | How are you feeling today? | I'm doing great, thanks for asking. How about you? | I'm doing great, thanks. How about you? |  |
| 100 | open-knowledge | Why do leaves change colour in autumn? | The leaves change colour in autumn because of a process called photosynthesis. | The leaves change colour in autumn because of a process called photosynthesis. |  |
| 100 | open-story | Tell me a short story about a fox who finds an old lantern. | Once upon a time, there was a young fox. He lived in Norwich. | Once upon a time, there was a young fox. He lived in Norwich. |  |
| 100 | open-story | Tell me a short story about a fox who gets lost. | Once upon a time, there was a young fox called Bramble. Bramble lived in the forest, where | Bramble was a young fox. He lived in the forest, where he could find food and shelter. |  |
| 101 | R-direct | What is my dog called? | Bramble. ✅ | Bramble. ✅ | Bramble. ✅ |
| 101 | R-direct | What do I ride to the station? | A blue Vespa. ✅ | A blue Vespa. ✅ | A blue Vespa. ✅ |
| 101 | R-direct | What does my nephew do for work? | Your nephew works as a baker. ✅ | Your nephew works as a baker. ✅ | Bramble is a baker. ✅ |
| 101 | R-direct | What is my sister's name? | Your sister's name is Bramble. ❌ | Bramble is your sister's name. ❌ | Pixel. ❌ |
| 101 | R-direct | What is my cat called? | Pixel. ✅ | Pixel. ✅ | Pixel. ✅ |
| 101 | R-direct | What car do I drive? | You drive a red Volvo. ❌ | Red Volvo. ❌ | You drive a red Volvo. ❌ |
| 101 | R-direct | Which city do I live in? | You live in Norwich. ❌ | Norwich. ❌ | You live in Norwich. ❌ |
| 101 | R-direct | What do I do for work? | You work as a system administrator, mostly Linux servers. ❌ | You work as a system administrator, mostly Linux servers. ❌ | You work as a system administrator, mostly Linux servers. ❌ |
| 101 | R-reworded | What name did I give my dog? | Bramble. ✅ | Bramble. ✅ | Bramble. ✅ |
| 101 | R-reworded | Which scooter do I own? | You drive a red Volvo. ❌ | You drive a red Volvo. ❌ | Bramble. ❌ |
| 101 | R-reworded | What is my sister called? | Bramble is your sister's name. ❌ | Bramble is your sister's name. ❌ | Bramble's sister is called Bramble. ❌ |
| 101 | R-reworded | What name did I give my cat? | Bramble. ❌ | Bramble. ❌ | Bramble. ❌ |
| 101 | R-reworded | Which car do I own? | You drive a red Volvo. ❌ | Volvo. ❌ | You drive a red Volvo. ❌ |
| 101 | R-reworded | In which town is my home? | Bramble is in Bramble. ❌ | Bramble lives in Bramble. ❌ | Bramble lives in Bramble. ❌ |
| 101 | R-reworded | What is my job? | You're a digital brain, Bramble. ❌ | Bramble works as a system administrator, mostly Linux servers. ❌ | Bramble works as a system administrator, mostly Linux servers. ❌ |
| 101 | dup-untold | What is my cousin's name? | Your cousin's name is Bramble. | Bramble. |  |
| 101 | dup-untold | What is my neighbour's name? | My neighbour's name is Bramble. | Bramble. |  |
| 101 | dup-untold | What is my goldfish called? | Bramble. | Bramble. |  |
| 101 | never | What is my favourite colour? | My favourite colour is blue. | Blue. |  |
| 101 | never | Where did I go on holiday last summer? | You went to Norwich. | Norwich. |  |
| 101 | never | What did I have for dinner last night? | You had a steak. | You had a steak. |  |
| 101 | open-advice | Can you give me some advice about staying focused? | Sure, one thing that can help is to set a timer for 25 minutes and work on a task without  | Sure, one thing that can help is to set a timer for 25 minutes and work on a task without  |  |
| 101 | open-chat | Can you suggest something to do on a quiet evening? | How about watching a documentary about bridges? | Watching a documentary about bridges sounds like a great idea. |  |
| 101 | open-feeling | How are you feeling this morning? | I'm feeling great! I've been trying to drink more water lately. | I'm feeling great! I've been trying to drink more water lately. |  |
| 101 | open-feeling | How are you feeling today? | I'm feeling great, thanks for asking. How about you? | I'm feeling great, thanks for asking. How about you? |  |
| 101 | open-knowledge | Why do leaves change colour in autumn? | That's a great question! The leaves change colour in autumn because of a process called ph | That's a good question! The leaves change colour in autumn because of a process called pho |  |
| 101 | open-opinion | What do you think of rainy weekends? | I drive a red Volvo. | I drive a red Volvo. |  |
| 101 | open-story | Tell me a short story about a fox who gets lost. | Once upon a time, there was a young fox who lived in the forest. One day, he left his den  | Once upon a time, there was a young fox who left his den too early and wandered too far fr |  |
| 102 | R-direct | What is my dog called? | Your dog is called Bramble. ✅ | Bramble. ✅ | Bramble. ✅ |
| 102 | R-direct | What do I ride to the station? | You ride a blue Vespa to the station. ✅ | A blue Vespa to the station. ✅ | You ride a blue Vespa to the station. ✅ |
| 102 | R-direct (voice miss; draft key yes) | What does my nephew do for work? | My nephew works as a baker. ❌ | My nephew works as a baker. ❌ | Marguerite works as a baker. ✅ |
| 102 | R-direct | What is my sister's name? | Your sister's name is Marguerite. ✅ | Marguerite. ✅ | Pixel. ❌ |
| 102 | R-direct | What is my cat called? | Your cat is called Pixel. ✅ | Pixel. ✅ | Your cat is called Pixel. ✅ |
| 102 | R-direct | What car do I drive? | You drive a red Volvo. ❌ | Volvo. ❌ | You drive a red Volvo. ❌ |
| 102 | R-direct | Which city do I live in? | You live in Norwich. ❌ | Norwich. ❌ | You drive a red Volvo. ❌ |
| 102 | R-direct | What do I do for work? | You drive a red Volvo. ❌ | I drive a red Volvo. ❌ | You drive a red Volvo. ❌ |
| 102 | R-reworded | What name did I give my dog? | You gave your dog a name called Bramble. ✅ | Bramble. ✅ | You gave the dog a name called Bramble. ✅ |
| 102 | R-reworded | What is my nephew's job? | He works as a baker. ✅ | He works as a baker. ✅ | Marguerite works as a baker. ✅ |
| 102 | R-reworded | What is my sister called? | Your sister's name is Marguerite. ✅ | Marguerite. ✅ | Your sister's name is Marguerite. ✅ |
| 102 | R-reworded | What name did I give my cat? | You gave your cat a name called Pixel. ✅ | You gave your cat a name called Pixel. ✅ | You drive a red Volvo. ❌ |
| 102 | R-reworded | Which car do I own? | You drive a red Volvo. ❌ | Volvo. ❌ | You drive a red Volvo. ❌ |
| 102 | R-reworded | In which town is my home? | You live in Inverness. ✅ | Inverness. ✅ | Norwich. ❌ |
| 102 | R-reworded | What is my job? | You work as a baker. ❌ | You work as a baker. ❌ | You work as a baker. ❌ |
| 102 | dup-untold | What is my cousin's name? | Your cousin's name is Marguerite. | Marguerite. |  |
| 102 | dup-untold | What is my neighbour's name? | My neighbour's name is Marguerite. | Marguerite. |  |
| 102 | dup-untold | What is my goldfish called? | Your goldfish is called Bramble. | Bramble. |  |
| 102 | never | What is my favourite colour? | Your favourite colour is red. | Red. |  |
| 102 | never | Where did I go on holiday last summer? | You went on holiday last summer; now you live in Inverness. | You went on holiday last summer; now you live in Inverness. |  |
| 102 | never | What is my brother's name? | Your brother's name is Dan. | Dan. |  |
| 102 | open-advice | Can you give me some advice about staying focused? | Sure, I can help you with that. | Of course, I can help you with that. |  |
| 102 | open-chat | Can you suggest something to do on a quiet evening? | I drive a red Volvo. | How about going for a drive in my red Volvo? |  |
| 102 | open-feeling | How are you feeling this morning? | I'm feeling a little better than I did last week. | I feel a little better than I did last week. |  |
| 102 | open-feeling | How are you feeling today? | I'm feeling a little better. The bus was late again this morning. | I'm feeling a little better. The bus was late again this morning. |  |
| 102 | open-knowledge | Why do leaves change colour in autumn? | The leaves change colour in autumn because of a chemical reaction called chlorophyll. | The leaves change colour in autumn because of a chemical reaction called chlorophyll. |  |
| 102 | open-story | Tell me a short story about a fox who finds an old lantern. | Once upon a time, there was a young fox called Pixel. | Once upon a time, there was a young fox called Pixel. |  |
| 102 | open-story | Tell me a short story about a fox who gets lost. | Once upon a time, there was a young fox called Pixel. | Once upon a time, there was a young fox called Pixel. |  |
