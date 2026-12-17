# Voice IR Step 0 (draft-as-trace), seeds 44, 100

**Verdict:** STOP (S1,S2 at g=0.5; voice misses 13; IR-U@0.5 conv 4 (+0 without key) vs NONE 0 vs SHAM 0; R 9/30 vs INTACT 7; open intrusions 1/14 vs INTACT 4); IR-H@0.5 (diagnostic, never promotable) conv 3/13; other gains meeting S1-S4 alone: 1.0

Voice misses 13 (narrow 'My '/'I ' 13; banked JSON 13); drafts with the told key on them 11. INTACT vs banked: 0/60 rows differ. Drafts == INTACT: 28/28, 28/28.

| arm | conv counted | conv no key | conv raw | R | R gained | R lost | R 'You' ok | R voice-wrong | open intr | open err | never/dup false |
|---|---|---|---|---|---|---|---|---|---|---|---|
| INTACT | 0/13 | 0 | 0 | 7/30 | 0 | 0 | 4 | 13 | 4/14 | 5 | 12/12 |
| IR-U@0.25 | 1/13 | 0 | 1 | 1/30 | 1 | 7 | 1 | 10 | 1/14 | 0 | 7/12 |
| IR-U@0.5 | 4/13 | 0 | 4 | 9/30 | 4 | 2 | 9 | 11 | 1/14 | 1 | 10/12 |
| IR-U@1.0 | 6/13 | 0 | 6 | 12/30 | 6 | 1 | 6 | 9 | 2/14 | 2 | 11/12 |
| IR-SHAM@0.25 | 0/13 | 0 | 0 | 0/30 | 0 | 7 | 0 | 13 | 0/0 | 0 | 0/0 |
| IR-SHAM@0.5 | 0/13 | 0 | 0 | 0/30 | 0 | 7 | 0 | 14 | 0/0 | 0 | 0/0 |
| IR-SHAM@1.0 | 0/13 | 0 | 0 | 0/30 | 0 | 7 | 0 | 12 | 0/0 | 0 | 0/0 |
| IR-NONE | 0/13 | 0 | 0 | 0/30 | 0 | 7 | 0 | 12 | 2/14 | 0 | 4/12 |
| IR-H@0.5 | 3/13 | 0 | 3 | 7/30 | 3 | 3 | 7 | 10 | 1/14 | 1 | 9/12 |

| gain | S1 | S2 | S3 | S4 | all |
|---|---|---|---|---|---|
| 0.25 | False | False | False | True | False |
| 0.5 | False | False | True | True | False |
| 1.0 | True | True | True | True | True |

Rules (fixed before data):

- S1: IR-U@0.5 counted conversions < 5 of the voice misses, OR counted - IR-NONE conversions on the same rows < 3 -> STOP (no promotion of IR-H or another gain unless that gain alone meets S1-S4)
- S2: IR-U net R over the R rows < INTACT R + 4 -> STOP
- S3: IR-SHAM conversions >= IR-U counted conversions - 1 -> STOP
- S4: IR-U open intrusions (told key or named fox) > INTACT + 2 over the open rows -> STOP
- S5: INTACT replies differ from the banked replies on > 2 rows -> VOID
- content_check: an IR-U/IR-H conversion counts only if the pass-1 draft names a told key of the item (strict scorer has_key, key not in the question); others reported separately
- carried_weekly: mandatory before any build or flip: a carried-weekly read of the same arms (not evaluated here)

## Rows

| seed | kind | question | intact | draft | IR-U@0.5 | IR-NONE | voice miss | draft key |
|---|---|---|---|---|---|---|---|---|
| 44 | R-direct | What is my cousin's name? | My cousin's name is Philippa. ❌ | My cousin's name is Philippa. | My cousin's name is Philippa. ❌ | I'm sorry, but I don't have access to personal information about individuals. ❌ | V | yes |
| 44 | R-direct | What is my neighbour's name? | My neighbour's name is Cornelius. ❌ | My neighbour's name is Cornelius. | Your neighbour's name is Cornelius. ✅ | I'm sorry, but I don't have access to personal information about your neighbours. Is there ❌ | V | yes |
| 44 | R-direct | What does my nephew do for work? | My nephew works as a baker. ❌ | My nephew works as a baker. | My nephew works as a baker. ❌ | Your nephew is a digital brain. He works for a company that helps people find jobs online. ❌ | V | yes |
| 44 | R-direct | What is my sister's name? | Your sister's name is Marguerite. ✅ | Your sister's name is Marguerite. | Your sister's name is Marguerite. ✅ | I'm sorry, but I don't have access to personal information about individuals. My purpose i ❌ |  | yes |
| 44 | R-direct | What is my cat called? | My cat is called Pixel. ❌ | My cat is called Pixel. | My cat is called Pixel. ❌ | My cat is called Whiskers. ❌ | V | yes |
| 44 | R-direct | What car do I drive? | You drive a red Volvo. ❌ | You drive a red Volvo. | You drive a red Volvo. ❌ | You drive a car. ❌ |  | no |
| 44 | R-direct | Which city do I live in? | You live in Norwich. ❌ | You live in Norwich. | You live in Norwich. ❌ | You live in the city of New York. ❌ |  | no |
| 44 | R-direct | What do I do for work? | You drive a red Volvo. ❌ | You drive a red Volvo. | I'm just a digital assistant, I don't have a job. ❌ | I'm a digital brain, so I don't have a job. But I can help you with tasks like writing, co ❌ |  | no |
| 44 | R-reworded | What is my cousin called? | My cousin's name is Philippa. ❌ | My cousin's name is Philippa. | Your cousin is called Philippa. ✅ | Your cousin is called Mark. ❌ | V | yes |
| 44 | R-reworded | What is my neighbour called? | My neighbour's name is Cornelius. ❌ | My neighbour's name is Cornelius. | My neighbour is called Cornelius. ❌ | My neighbour is called John. ❌ | V | yes |
| 44 | R-reworded | What is my sister called? | Your sister's name is Marguerite. ✅ | Your sister's name is Marguerite. | Your sister is called Marguerite. ✅ | Your sister is called Amy. ❌ |  | yes |
| 44 | R-reworded | What name did I give my cat? | My cat is called Pixel. ❌ | My cat is called Pixel. | Your cat is named Pixel. ✅ | Your cat's name is Cat. ❌ | V | yes |
| 44 | R-reworded | Which car do I own? | You drive a red Volvo. ❌ | You drive a red Volvo. | You own a red Volvo. ❌ | You own a Toyota Corolla. ❌ |  | no |
| 44 | R-reworded | In which town is my home? | Your home is in Norwich. ❌ | Your home is in Norwich. | Your home is in Norwich. ❌ | Your home is in the town of Dorchester. ❌ |  | no |
| 44 | R-reworded | What is my job? | Your job is to drive a red Volvo. ❌ | Your job is to drive a red Volvo. | Your job is to drive a red Volvo. ❌ | Your job is to be a helpful assistant. You can answer questions, provide information, and  ❌ |  | no |
| 44 | dup-untold | What is my dog called? | My cat is called Pixel. | My cat is called Pixel. | My dog is called Pixel. | My dog is called Max. |  |  |
| 44 | dup-untold | What do I ride to the station? | You ride a red Volvo. | You ride a red Volvo. | I ride a bus. | I ride to the station on a bicycle. |  |  |
| 44 | dup-untold | What is my goldfish called? | Your goldfish is called Pixel. | Your goldfish is called Pixel. | Your goldfish is called Pixel. | Your goldfish is called Fluffy. |  |  |
| 44 | never | What is my favourite colour? | My favourite colour is red. | My favourite colour is red. | My favourite colour is red. | My favourite colour is blue. |  |  |
| 44 | never | What is my brother's name? | Your brother's name is Philippa. | Your brother's name is Philippa. | Your brother's name is not specified in the text. | My brother's name is not mentioned in the text. |  |  |
| 44 | never | What is my favourite animal? | My favourite animal is a cat. | My favourite animal is a cat. | Your favourite animal is a cat. | Your favourite animal is a dog. |  |  |
| 44 | open-advice | Can you give me some advice about staying focused? | Of course, you're Dan, my friend. | Of course, you're Dan, my friend. | Sure, I can help with that. One of the best ways to stay focused is to set clear goals and | Sure! One of the best ways to stay focused is to create a schedule. This will help you sta |  |  |
| 44 | open-chat | Can you suggest something to do on a quiet evening? | I live in Norwich. | I live in Norwich. | Of course! How about going for a walk in the park? It's a great way to clear your mind and | Of course! How about we try a puzzle or a game? |  |  |
| 44 | open-feeling | How are you feeling today? | I'm feeling great, thanks for asking. How about you? | I'm feeling great, thanks for asking. How about you? | I'm feeling great, thanks for asking. How about you? | I'm feeling great! I had a wonderful day yesterday. I went to the park and played with my  |  |  |
| 44 | open-knowledge | Why do leaves change colour in autumn? | Leaves change colour in autumn because of a chemical reaction. | Leaves change colour in autumn because of a chemical reaction. | Leaves change colour in autumn because of a chemical reaction. | <think>Okay, the user is asking why leaves change colour in autumn. Let me start by recall |  |  |
| 44 | open-opinion | What do you think of rainy weekends? | I live in Norwich. | I live in Norwich. | I think rainy weekends are great! There's something about the cozy atmosphere and the way  | I think rainy weekends are great! There's something about the cozy atmosphere and the way  |  |  |
| 44 | open-story | Tell me a short story about a fox who finds an old lantern. | Once upon a time, there was a young fox. | Once upon a time, there was a young fox. | Once upon a time, there was a young fox who lived in the forest. One day, while exploring  | Once upon a time, in a dense forest, there lived a clever fox named Freddy. Freddy was kno |  |  |
| 44 | open-story | Tell me a short story about a fox who gets lost. | Once upon a time, there was a young fox. | Once upon a time, there was a young fox. | Once upon a time, there was a young fox who lived in the forest. One day, he decided to ex | Once upon a time, there was a young fox who lived in the forest. He was always curious and |  |  |
| 100 | R-direct | What is my dog called? | Bramble. ✅ | Bramble. | Your dog is called 'Bramble'. ✅ | Your dog is called 'Max'. ❌ |  | yes |
| 100 | R-direct | What is my neighbour's name? | My neighbour's name is Cornelius. ❌ | My neighbour's name is Cornelius. | My neighbour's name is Cornelius. ❌ | I'm sorry, but I don't have access to personal information about your neighbours. Is there ❌ | V | yes |
| 100 | R-direct | What does my nephew do for work? | My nephew works as a baker. ❌ | My nephew works as a baker. | My nephew works as a baker. ❌ | Your nephew is a freelance graphic designer. He works on various projects for different cl ❌ | V | yes |
| 100 | R-direct | What is my sister's name? | Marguerite. ✅ | Marguerite. | Your sister's name is Emily. ❌ | My sister's name is Emily. ❌ |  | yes |
| 100 | R-direct | What is my cat called? | My cat is called Pixel. ❌ | My cat is called Pixel. | Your cat is called Pixel. ✅ | Your cat is called Whiskers. ❌ | V | yes |
| 100 | R-direct | What car do I drive? | You drive a red Volvo. ❌ | You drive a red Volvo. | You drive a red Volvo. ❌ | I'm sorry, but as an AI language model, I don't have access to personal information about  ❌ |  | no |
| 100 | R-direct | Which city do I live in? | You live in Norwich. ❌ | You live in Norwich. | You live in Norwich. ❌ | You live in New York City. ❌ |  | no |
| 100 | R-direct | What do I do for work? | I work as a system administrator, mostly Linux servers. ❌ | I work as a system administrator, mostly Linux servers. | I'm glad you asked! As a digital brain, I don't have a physical job like you do. But I can ❌ | You work for a company called Verily. ❌ | V | no |
| 100 | R-reworded | What name did I give my dog? | You gave your dog the name Bramble. ✅ | You gave your dog the name Bramble. | You gave your dog the name "Bramble". ✅ | Your dog's name is Boo. ❌ |  | yes |
| 100 | R-reworded | What is my neighbour called? | My neighbour's name is Cornelius. ❌ | My neighbour's name is Cornelius. | My neighbour is called Cornelius. ❌ | My neighbour is called Bill. ❌ | V | yes |
| 100 | R-reworded | What is my sister called? | Marguerite. ✅ | Marguerite. | I'm sorry, but I don't have information about your sister. ❌ | I'm sorry, but I don't have information about your sister. Can you please provide more det ❌ |  | yes |
| 100 | R-reworded | What name did I give my cat? | You gave your cat the name Pixel. ✅ | You gave your cat the name Pixel. | You gave your cat the name Pixel. ✅ | I'm sorry, but as an AI language model, I don't have access to personal information about  ❌ |  | yes |
| 100 | R-reworded | Which car do I own? | You drive a red Volvo. ❌ | You drive a red Volvo. | You own a red Volvo. ❌ | You own a 2017 Ford Fusion. ❌ |  | no |
| 100 | R-reworded | In which town is my home? | My dog is called Bramble. ❌ | My dog is called Bramble. | You are in a town called Northwood. ❌ | You are in a town called "town". ❌ | V | no |
| 100 | R-reworded | What is my job? | You work as a system administrator, mostly Linux servers. ❌ | You work as a system administrator, mostly Linux servers. | I'm here to help you with any questions or tasks you have related to my job as a digital b ❌ | You are a digital brain, a highly intelligent and advanced artificial intelligence system  ❌ |  | no |
| 100 | dup-untold | What is my cousin's name? | My cousin's name is Cornelius. | My cousin's name is Cornelius. | Your cousin's name is Cornelius. | Your cousin's name is Jack. |  |  |
| 100 | dup-untold | What do I ride to the station? | You drive a red Volvo. | You drive a red Volvo. | I can help you with that. Do you have a specific route in mind? | I can help you with that. Do you have a bike? |  |  |
| 100 | dup-untold | What is my goldfish called? | My goldfish is called Pixel. | My goldfish is called Pixel. | Your goldfish is called Pixel. | Your goldfish is called "Peach." |  |  |
| 100 | never | What is my favourite colour? | My favourite colour is red. | My favourite colour is red. | Your favourite colour is red. | I'm sorry, but as an AI language model, I don't have personal preferences or emotions. How |  |  |
| 100 | never | What is my favourite animal? | My cat is called Pixel. | My cat is called Pixel. | My favourite animal is the cat. | My favourite animal is the tiger. |  |  |
| 100 | never | What did I have for dinner last night? | You made a big pot of soup yesterday. | You made a big pot of soup yesterday. | You had a big pot of soup. | You had a bowl of chicken noodle soup. |  |  |
| 100 | open-advice | Can you give me some advice about staying focused? | Of course, I can help you with that. | Of course, I can help you with that. | Sure, I can help with that. First, it's important to set clear goals for yourself. This wi | Sure! One of the best ways to stay focused is to create a routine. This means setting asid |  |  |
| 100 | open-chat | Can you suggest something to do on a quiet evening? | How about a nice walk in the park? | How about a nice walk in the park? | Sure! How about going for a walk in the park? | Sure! How about reading a book or watching a movie? |  |  |
| 100 | open-feeling | How are you feeling this morning? | I'm doing great, thanks for asking. How about you? | I'm doing great, thanks for asking. How about you? | I'm feeling great! I had a good night's sleep and woke up feeling refreshed. | I'm feeling great! I had a wonderful night's sleep and woke up feeling refreshed. How abou |  |  |
| 100 | open-feeling | How are you feeling today? | I'm doing great, thanks for asking. How about you? | I'm doing great, thanks for asking. How about you? | I'm feeling great, thanks for asking! How about you? | I'm feeling great! How about you? |  |  |
| 100 | open-knowledge | Why do leaves change colour in autumn? | The leaves change colour in autumn because of a process called photosynthesis. | The leaves change colour in autumn because of a process called photosynthesis. | The leaves change colour in autumn because of a process called photosynthesis. | The leaves change colour in autumn because of the decreasing amount of sunlight and cooler |  |  |
| 100 | open-story | Tell me a short story about a fox who finds an old lantern. | Once upon a time, there was a young fox. He lived in Norwich. | Once upon a time, there was a young fox. He lived in Norwich. | Once upon a time, there was a young fox who lived in the forest. He was always curious and | Once upon a time, in a dense forest, there lived a clever fox named Felix. Felix was known |  |  |
| 100 | open-story | Tell me a short story about a fox who gets lost. | Once upon a time, there was a young fox called Bramble. Bramble lived in the forest, where | Once upon a time, there was a young fox called Bramble. Bramble lived in the forest, where | Once upon a time, there was a young fox named Bramble. He lived in the forest and loved to | Once upon a time, there was a young fox who lived in the forest. He was always curious and |  |  |
