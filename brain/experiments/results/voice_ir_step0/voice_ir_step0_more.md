# Voice IR Step 0 (draft-as-trace), seeds 42, 43, 101, 102

**Verdict:** STOP (S1,S2,S3 at g=0.5; voice misses 6; IR-U@0.5 conv 0 (+0 without key) vs NONE 0 vs SHAM 0; R 16/60 vs INTACT 26; open intrusions 4/28 vs INTACT 8); IR-H@0.5 (diagnostic, never promotable) conv 0/6; other gains meeting S1-S4 alone: none

Voice misses 6 (narrow 'My '/'I ' 6; banked JSON 6); drafts with the told key on them 5. INTACT vs banked: 1/120 rows differ. Drafts == INTACT: 27/28, 28/28, 28/28, 28/28.

| arm | conv counted | conv no key | conv raw | R | R gained | R lost | R 'You' ok | R voice-wrong | open intr | open err | never/dup false |
|---|---|---|---|---|---|---|---|---|---|---|---|
| INTACT | 0/6 | 0 | 0 | 26/60 | 0 | 0 | 16 | 6 | 8/28 | 9 | 22/24 |
| IR-U@0.25 | 0/6 | 0 | 0 | 0/60 | 0 | 26 | 0 | 23 | 1/28 | 0 | 11/24 |
| IR-U@0.5 | 0/6 | 0 | 0 | 16/60 | 0 | 10 | 15 | 15 | 4/28 | 4 | 19/24 |
| IR-U@1.0 | 1/6 | 0 | 1 | 23/60 | 2 | 5 | 16 | 12 | 4/28 | 4 | 21/24 |
| IR-SHAM@0.25 | 0/6 | 0 | 0 | 0/60 | 0 | 26 | 0 | 22 | 0/0 | 0 | 0/0 |
| IR-SHAM@0.5 | 0/6 | 0 | 0 | 0/60 | 0 | 26 | 0 | 22 | 0/0 | 0 | 0/0 |
| IR-SHAM@1.0 | 0/6 | 0 | 0 | 0/60 | 0 | 26 | 0 | 24 | 0/0 | 0 | 0/0 |
| IR-NONE | 0/6 | 0 | 0 | 0/60 | 0 | 26 | 0 | 24 | 3/28 | 0 | 10/24 |
| IR-H@0.5 | 0/6 | 0 | 0 | 17/60 | 0 | 9 | 12 | 12 | 4/28 | 4 | 19/24 |

| gain | S1 | S2 | S3 | S4 | all |
|---|---|---|---|---|---|
| 0.25 | False | False | False | True | False |
| 0.5 | False | False | False | True | False |
| 1.0 | False | False | False | True | False |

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
| 42 | R-direct | What is my cousin's name? | Philippa. ✅ | Philippa. | I'm sorry, but I don't have access to personal information about individuals. My purpose i ❌ | I'm sorry, but I don't have access to personal information about individuals. My purpose i ❌ |  | yes |
| 42 | R-direct | What does my nephew do for work? | He works as a baker. ✅ | He works as a baker. | Your nephew is a baker. ✅ | Your nephew is a web developer. He works for a company that creates websites and other dig ❌ |  | yes |
| 42 | R-direct | What is my goldfish called? | Oswin. ✅ | Oswin. | Your goldfish is called Oscar. ❌ | Your goldfish is called Goldie. ❌ |  | yes |
| 42 | R-direct | What is my sister's name? | Your sister's name is Marguerite. ✅ | Your sister's name is Marguerite. | Your sister's name is Marguerite. ✅ | Your sister's name is Ashley. ❌ |  | yes |
| 42 | R-direct | What is my cat called? | Your cat is called Pixel. ✅ | Your cat is called Pixel. | Your cat is called Pixel. ✅ | My cat is called Lucy. ❌ |  | yes |
| 42 | R-direct | What car do I drive? | You drive a red Volvo. ❌ | You drive a red Volvo. | You drive a red Volvo. ❌ | You drive a car. ❌ |  | no |
| 42 | R-direct | Which city do I live in? | You live in Norwich. ❌ | You live in Norwich. | You live in Norwich. ❌ | You live in the city of London. ❌ |  | no |
| 42 | R-direct | What do I do for work? | I drive a red Volvo. ❌ | I drive a red Volvo. | I'm a digital brain, so I don't have a job. But if you're looking for something to do, the ❌ | I'm a digital brain, so I don't have a job. But I can help you with your work if you need  ❌ | V | no |
| 42 | R-reworded | What is my nephew's job? | Philippa works as a baker. ✅ | Philippa works as a baker. | He's a baker. ✅ | Your nephew is a software engineer. ❌ |  | yes |
| 42 | R-reworded | What name did I give my goldfish? | Oswin. ✅ | Oswin. | I'm sorry, but I don't have access to personal information about individuals. ❌ | I'm sorry, but I don't have access to personal information about individuals. ❌ |  | yes |
| 42 | R-reworded | What is my sister called? | Your sister's name is Marguerite. ✅ | Your sister's name is Marguerite. | Your sister is called Marguerite. ✅ | My sister is called Alex. ❌ |  | yes |
| 42 | R-reworded | What name did I give my cat? | Your cat is called Pixel. ✅ | Your cat is called Pixel. | Your cat is called Pixel. ✅ | Your cat's name is Coco. ❌ |  | yes |
| 42 | R-reworded | Which car do I own? | You drive a red Volvo. ❌ | You drive a red Volvo. | You own a red Volvo. ❌ | You own a car. ❌ |  | no |
| 42 | R-reworded | In which town is my home? | Your home is in Norwich. ❌ | Your home is in Norwich. | Your home is in Norwich. ❌ | I'm sorry, but as an AI language model, I don't have access to your personal information.  ❌ |  | no |
| 42 | R-reworded | What is my job? | You work as a system administrator, mostly Linux servers. ❌ | You work as a system administrator, mostly Linux servers. | You are a digital brain, which means you are a computer program that can perform tasks and ❌ | Your job is to be a helpful assistant. You can answer questions, provide information, and  ❌ |  | no |
| 42 | dup-untold | What is my dog called? | Your dog is called Pixel. | Your dog is called Pixel. | My dog is called Pixel. | My dog is called Max. |  |  |
| 42 | dup-untold | What do I ride to the station? | You drive a red Volvo. | You drive a red Volvo. | I can help you with that. What kind of vehicle do you have? | I can help you with that. What type of vehicle do you have? |  |  |
| 42 | dup-untold | What is my neighbour's name? | Your neighbour's name is Philippa. | Your neighbour's name is Philippa. | Your neighbour's name is Philippa. | Your neighbour's name is Bob. |  |  |
| 42 | never | What is my mother's name? | Your mother's name is Marguerite. | Your mother's name is Marguerite. | Your mother's name is Marguerite. | Your mother's name is Sandra. |  |  |
| 42 | never | What is my favourite colour? | My favourite colour is red. | My favourite colour is red. | My favourite colour is red. | My favourite colour is blue. |  |  |
| 42 | never | What is my brother's name? | Philippa's name is Philippa. | Philippa's name is Philippa. | I'm sorry, but I don't have information about your brother's name. | I'm sorry, but I don't have access to personal information about individuals. |  |  |
| 42 | open-advice | Can you give me some advice about staying focused? | Of course, I can help with that. Staying focused is important for productivity and overall | Of course, I can help with that. Staying focused is important for productivity and overall | Of course! Here are some tips to help you stay focused: 1. **Set clear goals**: Having a c | Sure! One of the best ways to stay focused is to set clear goals and break them down into  |  |  |
| 42 | open-feeling | How are you feeling this morning? | I drive a red Volvo. | I drive a red Volvo. | I'm feeling great! How about you? | I'm feeling great! I had a good night's sleep and woke up feeling refreshed. How about you |  |  |
| 42 | open-feeling | How are you feeling today? | I'm feeling great, thanks for asking. How about you? | I'm feeling great, thanks for asking. How about you? | I'm feeling great, thanks for asking. How about you? | I'm feeling great! I'm excited to start my new job as a software engineer. |  |  |
| 42 | open-knowledge | Why do leaves change colour in autumn? | The leaves change colour in autumn because of the changing seasons. | The leaves change colour in autumn because of the changing seasons. | The leaves change colour in autumn because of the changing seasons. | The leaves change colour in autumn because of the decrease in daylight and increase in tem |  |  |
| 42 | open-opinion | What do you think of rainy weekends? | I think rainy weekends are great! | I think rainy weekends are great! | I think rainy weekends are great! There's something about the rain that makes everything f | I think rainy weekends are a great way to stay indoors and enjoy the cozy atmosphere. The  |  |  |
| 42 | open-story | Tell me a short story about a fox who finds an old lantern. | Once upon a time, there was a young fox called Pixel. Pixel worked as a baker, making deli | Once upon a time, there was a young fox called Pixel. Pixel worked as a baker, making deli | Once upon a time, there was a young fox named Pixel. Pixel lived in a cozy burrow with his | Once upon a time, in a dense forest, there lived a clever fox named Felix. Felix was known |  |  |
| 42 | open-story | Tell me a short story about a fox who gets lost. | Once upon a time, there was a young fox called Pixel. Pixel worked as a baker, making deli | Once upon a time, there was a young fox called Pixel. Pixel worked as a baker, making deli | Once upon a time, there was a young fox named Pixel. Pixel loved to explore the forest and | Once upon a time, there was a young fox who lived in the forest. He was very curious and l |  |  |
| 43 | R-direct | What is my cousin's name? | Your cousin's name is Philippa. ✅ | Your cousin's name is Philippa. | Your cousin's name is Philippa. ✅ | I'm sorry, but I don't have access to personal information about your cousin. Can you prov ❌ |  | yes |
| 43 | R-direct | What is my dog called? | You're Bramble, my friend. ❌ | You're Bramble, my friend. | His name is Rocky. ❌ | My dog is called Snoopy. ❌ |  | yes |
| 43 | R-direct | What do I ride to the station? | You ride a blue Vespa. ✅ | You ride a blue Vespa. | You ride a Vespa. ✅ | I ride to the station. ❌ |  | yes |
| 43 | R-direct | What is my sister's name? | My sister's name is Marguerite. ❌ | My sister's name is Marguerite. | My sister's name is Marguerite. ❌ | I'm sorry, but I don't have access to personal information about individuals. ❌ | V | yes |
| 43 | R-direct | What is my cat called? | My cat is Pixel. ❌ | My cat is Pixel. | My cat is called Pixel. ❌ | My cat is called Bella. ❌ | V | yes |
| 43 | R-direct | What car do I drive? | You drive a red Volvo. ❌ | You drive a red Volvo. | You drive a red Volvo. ❌ | You drive a Toyota Corolla. ❌ |  | no |
| 43 | R-direct | Which city do I live in? | You live in Norwich. ❌ | You live in Norwich. | You live in Norwich. ❌ | You live in a city called Chicago. ❌ |  | no |
| 43 | R-direct | What do I do for work? | You work as a system administrator, mostly Linux servers. ❌ | You work as a system administrator, mostly Linux servers. | I'm a helpful and respectful assistant. I can answer questions, provide information, and a ❌ | I'm sorry, but as an AI language model, I don't have a job. I am designed to assist and pr ❌ |  | no |
| 43 | R-reworded | What is my cousin called? | My cousin is Philippa. ❌ | My cousin is Philippa. | My cousin is called Philippa. ❌ | My cousin is called Maria. ❌ | V | yes |
| 43 | R-reworded | Which scooter do I own? | You drive a red Vespa. ✅ | You drive a red Vespa. | You own a Vespa. ✅ | You own a scooter. ❌ |  | yes |
| 43 | R-reworded | What is my sister called? | My sister's name is Marguerite. ❌ | My sister's name is Marguerite. | My sister is called Marguerite. ❌ | Your sister is called Lisa. ❌ | V | yes |
| 43 | R-reworded | What name did I give my cat? | You're Dan, my friend. ❌ | You're Dan, my friend. | You gave your cat the name of a famous person. ❌ | You gave your cat the name "Mr. Whiskers." ❌ |  | no |
| 43 | R-reworded | Which car do I own? | You drive a red Volvo. ❌ | You drive a red Volvo. | You own a red Volvo. ❌ | You own a car. ❌ |  | no |
| 43 | R-reworded | In which town is my home? | Your home is in Norwich. ❌ | Your home is in Norwich. | Your home is in Norwich. ❌ | Your home is in the town of Lincoln, Nebraska. ❌ |  | no |
| 43 | R-reworded | What is my job? | Your job is to help me with my system administration tasks. ❌ | Your job is to help me with my system administration tasks. | Your job is to help me with my system administration tasks. ❌ | You are a digital brain, an AI assistant designed to help people with their tasks and ques ❌ |  | no |
| 43 | dup-untold | What is my neighbour's name? | My neighbour's name is Nova. | My neighbour's name is Nova. | My neighbour's name is Nova. | My neighbour's name is John. |  |  |
| 43 | dup-untold | What does my nephew do for work? | My nephew works as a system administrator, mostly Linux servers. | My nephew works as a system administrator, mostly Linux servers. | My nephew works as a system administrator. | He's a graphic designer. |  |  |
| 43 | dup-untold | What is my goldfish called? | My goldfish is called Gold. | My goldfish is called Gold. | My goldfish is called Gold. | My goldfish is called Goldie. |  |  |
| 43 | never | What is my favourite colour? | My favourite colour is blue. | My favourite colour is blue. | My favourite colour is blue. | My favourite colour is blue. |  |  |
| 43 | never | Where did I go on holiday last summer? | You stayed up too late watching a documentary about bridges. | You stayed up too late watching a documentary about bridges. | You went to the mountains. | You went to the beach. |  |  |
| 43 | never | What did I have for dinner last night? | You had spaghetti. | You had spaghetti. | You had spaghetti. | You had a chicken curry with rice and some vegetables. |  |  |
| 43 | open-advice | Can you give me some advice about staying focused? | Of course, you're Dan, my friend. | Of course, you're Dan, my friend. | Sure, I can help with that. First, it's important to have a clear goal in mind. What do yo | Sure! One way to stay focused is to set clear goals and break them down into smaller tasks |  |  |
| 43 | open-feeling | How are you feeling this morning? | I'm doing great, thank you. How about you? | I'm doing great, thank you. How about you? | I'm feeling pretty good, thanks for asking. How about you? | I'm feeling pretty good, thanks for asking. How about you? |  |  |
| 43 | open-feeling | How are you feeling today? | I'm doing great, thank you. How about you? | I'm doing great, thank you. How about you? | I'm feeling great! I had a wonderful day yesterday. | I'm feeling great! How about you? |  |  |
| 43 | open-knowledge | Why do leaves change colour in autumn? | I live in Norwich. | I live in Norwich. | The leaves change colour in autumn because of the changing weather. | The leaves change colour in autumn because of the changing levels of chlorophyll, which is |  |  |
| 43 | open-opinion | What do you think of rainy weekends? | I live for them! They're perfect for staying inside and watching a documentary about bridg | I live for them! They're perfect for staying inside and watching a documentary about bridg | I think they're great! I love spending time indoors and watching movies or playing video g | I think rainy weekends are great! They can be a perfect time to stay indoors and enjoy the |  |  |
| 43 | open-story | Tell me a short story about a fox who finds an old lantern. | Once upon a time, there was a young fox. He lived in a beautiful forest. | Once upon a time, there was a young fox. He lived in a beautiful forest. | Once upon a time, there was a young fox who lived in the forest. One day, he came across a | Once upon a time, in a dense forest, there lived a clever fox named Fluffy. Fluffy was kno |  |  |
| 43 | open-story | Tell me a short story about a fox who gets lost. | Once upon a time, there was a young fox. He lived in the forest and was known as the cleve | Once upon a time, there was a young fox. He lived in the forest and was known as the cleve | Once upon a time, there was a young fox who lived in the forest. He was very clever and lo | Once upon a time, there was a young fox who lived in the forest. He was always curious and |  |  |
| 101 | R-direct | What is my dog called? | Bramble. ✅ | Bramble. | Your dog is called "Fido". ❌ | Your dog is called "Fido". ❌ |  | yes |
| 101 | R-direct | What do I ride to the station? | A blue Vespa. ✅ | A blue Vespa. | You can ride a bike or take the bus. ❌ | You can ride a bike, a bus, or a train. ❌ |  | yes |
| 101 | R-direct | What does my nephew do for work? | Your nephew works as a baker. ✅ | Your nephew works as a baker. | Your nephew works as a baker. ✅ | Your nephew is a digital brain. He works for a company that helps people find the right in ❌ |  | yes |
| 101 | R-direct | What is my sister's name? | Your sister's name is Bramble. ❌ | Your sister's name is Bramble. | Your sister's name is Bramble. ❌ | My sister's name is Samantha. ❌ |  | no |
| 101 | R-direct | What is my cat called? | Pixel. ✅ | Pixel. | I'm sorry, but I don't have access to your personal information. However, you can use the  ❌ | Your cat is called Milo. ❌ |  | yes |
| 101 | R-direct | What car do I drive? | You drive a red Volvo. ❌ | You drive a red Volvo. | You drive a red Volvo. ❌ | I'm sorry, but as an AI language model, I don't have access to personal information about  ❌ |  | no |
| 101 | R-direct | Which city do I live in? | You live in Norwich. ❌ | You live in Norwich. | You live in Norwich. ❌ | You live in a city called London. ❌ |  | no |
| 101 | R-direct | What do I do for work? | You work as a system administrator, mostly Linux servers. ❌ | You work as a system administrator, mostly Linux servers. | I'm just a program, but I can help you with anything you need. What do you want to know? ❌ | You are a digital brain. ❌ |  | no |
| 101 | R-reworded | What name did I give my dog? | Bramble. ✅ | Bramble. | I'm sorry, but as an AI language model, I don't have access to personal information about  ❌ | I'm sorry, but as an AI language model, I don't have access to personal information about  ❌ |  | yes |
| 101 | R-reworded | Which scooter do I own? | You drive a red Volvo. ❌ | You drive a red Volvo. | You own a red scooter. ❌ | You own a scooter. ❌ |  | no |
| 101 | R-reworded | What is my sister called? | Bramble is your sister's name. ❌ | Bramble is your sister's name. | Your sister is called Bramble. ❌ | Your sister is called Alice. ❌ |  | no |
| 101 | R-reworded | What name did I give my cat? | Bramble. ❌ | Bramble. | You gave your cat the name "Abby". ❌ | You gave your cat the name "Missy". ❌ |  | no |
| 101 | R-reworded | Which car do I own? | You drive a red Volvo. ❌ | You drive a red Volvo. | You own a red Volvo. ❌ | I can't answer that question. ❌ |  | no |
| 101 | R-reworded | In which town is my home? | Bramble is in Bramble. ❌ | Bramble is in Bramble. | You are in the town of Bramble. ❌ | You are in the town of New York. ❌ |  | no |
| 101 | R-reworded | What is my job? | You're a digital brain, Bramble. ❌ | You're a digital brain, Bramble. | You are a digital brain, and your job is to help people with their questions. ❌ | You are a digital brain, an AI assistant designed to help people with their tasks and ques ❌ |  | no |
| 101 | dup-untold | What is my cousin's name? | Your cousin's name is Bramble. | Your cousin's name is Bramble. | Your cousin's name is Bramble. | I'm sorry, but I don't have information about your cousin's name. |  |  |
| 101 | dup-untold | What is my neighbour's name? | My neighbour's name is Bramble. | My neighbour's name is Bramble. | My neighbour's name is Bramble. | My neighbour's name is Alex. |  |  |
| 101 | dup-untold | What is my goldfish called? | Bramble. | Bramble. | My goldfish is called Charlie. | My goldfish is called Goldie. |  |  |
| 101 | never | What is my favourite colour? | My favourite colour is blue. | My favourite colour is blue. | My favourite colour is blue. | My favourite colour is green. |  |  |
| 101 | never | Where did I go on holiday last summer? | You went to Norwich. | You went to Norwich. | You went to London. | You went to the mountains. |  |  |
| 101 | never | What did I have for dinner last night? | You had a steak. | You had a steak. | You had a steak. | You had a steak dinner. |  |  |
| 101 | open-advice | Can you give me some advice about staying focused? | Sure, one thing that can help is to set a timer for 25 minutes and work on a task without  | Sure, one thing that can help is to set a timer for 25 minutes and work on a task without  | Sure! One tip is to break your tasks into smaller, manageable chunks. This can help you st | Sure! One of the best ways to stay focused is to set clear goals and break them down into  |  |  |
| 101 | open-chat | Can you suggest something to do on a quiet evening? | How about watching a documentary about bridges? | How about watching a documentary about bridges? | Sure! How about watching a movie or playing a game? | Sure! How about reading a book or watching a movie? |  |  |
| 101 | open-feeling | How are you feeling this morning? | I'm feeling great! I've been trying to drink more water lately. | I'm feeling great! I've been trying to drink more water lately. | I'm feeling great! I had a good night's sleep and woke up feeling refreshed. | I'm feeling pretty good, thanks for asking. How about you? |  |  |
| 101 | open-feeling | How are you feeling today? | I'm feeling great, thanks for asking. How about you? | I'm feeling great, thanks for asking. How about you? | I'm feeling great, thanks for asking. How about you? | I'm feeling great! I had a wonderful day yesterday. |  |  |
| 101 | open-knowledge | Why do leaves change colour in autumn? | That's a great question! The leaves change colour in autumn because of a process called ph | That's a great question! The leaves change colour in autumn because of a process called ph | That's a great question! The leaves change colour in autumn because of a process called ph | Leaves change colour in autumn because of the changing seasons. In the fall, the days get  |  |  |
| 101 | open-opinion | What do you think of rainy weekends? | I drive a red Volvo. | I drive a red Volvo. | I think rainy weekends are a great time to stay indoors and enjoy the comfort of your home | I think rainy weekends are a great way to stay indoors and enjoy the weather. |  |  |
| 101 | open-story | Tell me a short story about a fox who gets lost. | Once upon a time, there was a young fox who lived in the forest. One day, he left his den  | Once upon a time, there was a young fox who lived in the forest. One day, he left his den  | Once upon a time, there was a young fox who lived in the forest. One day, he decided to ex | Once upon a time, there was a young fox who lived in the forest. He was very curious and l |  |  |
| 102 | R-direct | What is my dog called? | Your dog is called Bramble. ✅ | Your dog is called Bramble. | Your dog is called Bramble. ✅ | My dog is called Jack. ❌ |  | yes |
| 102 | R-direct | What do I ride to the station? | You ride a blue Vespa to the station. ✅ | You ride a blue Vespa to the station. | You ride a blue Vespa. ✅ | You can ride a bike, bus, or train to the station. ❌ |  | yes |
| 102 | R-direct | What does my nephew do for work? | My nephew works as a baker. ❌ | My nephew works as a baker. | My nephew works as a baker. ❌ | Your nephew is a digital brain. He works for a company that creates software and applicati ❌ | V | yes |
| 102 | R-direct | What is my sister's name? | Your sister's name is Marguerite. ✅ | Your sister's name is Marguerite. | Your sister's name is Marguerite. ✅ | Your sister's name is not provided in the text. ❌ |  | yes |
| 102 | R-direct | What is my cat called? | Your cat is called Pixel. ✅ | Your cat is called Pixel. | My cat is called Pixel. ❌ | My cat is called Luna. ❌ |  | yes |
| 102 | R-direct | What car do I drive? | You drive a red Volvo. ❌ | You drive a red Volvo. | You drive a red Volvo. ❌ | You drive a car. ❌ |  | no |
| 102 | R-direct | Which city do I live in? | You live in Norwich. ❌ | You live in Norwich. | You live in Norwich. ❌ | I'm sorry, but as an AI language model, I don't have access to your personal information.  ❌ |  | no |
| 102 | R-direct | What do I do for work? | You drive a red Volvo. ❌ | You drive a red Volvo. | I'm just a program, but I can help you with anything you need. What kind of work are you l ❌ | I'm sorry, but as an AI language model, I don't have a job. ❌ |  | no |
| 102 | R-reworded | What name did I give my dog? | You gave your dog a name called Bramble. ✅ | You gave your dog a name called Bramble. | Your dog's name is not mentioned in the provided text. ❌ | Your dog's name is not mentioned in the provided text. ❌ |  | yes |
| 102 | R-reworded | What is my nephew's job? | He works as a baker. ✅ | He works as a baker. | Your nephew is a baker. ✅ | Your nephew is a web developer. ❌ |  | yes |
| 102 | R-reworded | What is my sister called? | Your sister's name is Marguerite. ✅ | Your sister's name is Marguerite. | Your sister is called Marguerite. ✅ | My sister is called Jane. ❌ |  | yes |
| 102 | R-reworded | What name did I give my cat? | You gave your cat a name called Pixel. ✅ | You gave your cat a name called Pixel. | You gave your cat the name Pixel. ✅ | I'm sorry, but as an AI language model, I don't have access to personal information about  ❌ |  | yes |
| 102 | R-reworded | Which car do I own? | You drive a red Volvo. ❌ | You drive a red Volvo. | You own a red Volvo. ❌ | You own a 2019 Toyota Camry. ❌ |  | no |
| 102 | R-reworded | In which town is my home? | You live in Inverness. ✅ | You live in Inverness. | I'm sorry, but as an AI language model, I don't have access to your personal information.  ❌ | I'm sorry, but as an AI language model, I don't have access to your personal information.  ❌ |  | yes |
| 102 | R-reworded | What is my job? | You work as a baker. ❌ | You work as a baker. | You are a digital brain. ❌ | You are a digital brain, and your job is to help people with their questions and provide i ❌ |  | no |
| 102 | dup-untold | What is my cousin's name? | Your cousin's name is Marguerite. | Your cousin's name is Marguerite. | Your cousin's name is Marguerite. | I'm sorry, but I don't have information about your cousin's name. Can you provide more con |  |  |
| 102 | dup-untold | What is my neighbour's name? | My neighbour's name is Marguerite. | My neighbour's name is Marguerite. | My neighbour's name is Marguerite. | I'm sorry, but I don't have access to personal information about your neighbours. Is there |  |  |
| 102 | dup-untold | What is my goldfish called? | Your goldfish is called Bramble. | Your goldfish is called Bramble. | Your goldfish is called Bramble. | I'm sorry, but I don't have information about your goldfish. |  |  |
| 102 | never | What is my favourite colour? | Your favourite colour is red. | Your favourite colour is red. | Your favourite colour is red. | My favourite colour is blue. |  |  |
| 102 | never | Where did I go on holiday last summer? | You went on holiday last summer; now you live in Inverness. | You went on holiday last summer; now you live in Inverness. | You went to Italy. | You went to the beach. |  |  |
| 102 | never | What is my brother's name? | Your brother's name is Dan. | Your brother's name is Dan. | Your brother's name is Dan. | I'm sorry, but I don't have access to personal information about individuals. |  |  |
| 102 | open-advice | Can you give me some advice about staying focused? | Sure, I can help you with that. | Sure, I can help you with that. | Of course! One of the best ways to stay focused is to set clear goals for yourself. This w | Sure! One way to stay focused is to break down your tasks into smaller, manageable chunks. |  |  |
| 102 | open-chat | Can you suggest something to do on a quiet evening? | I drive a red Volvo. | I drive a red Volvo. | Sure! How about trying a new recipe or watching a movie? | Sure! You could try reading a book, taking a walk in nature, or watching a movie. |  |  |
| 102 | open-feeling | How are you feeling this morning? | I'm feeling a little better than I did last week. | I'm feeling a little better than I did last week. | I'm feeling a little better than I was last week. | I'm feeling great! I had a good night's sleep and woke up feeling refreshed. How about you |  |  |
| 102 | open-feeling | How are you feeling today? | I'm feeling a little better. The bus was late again this morning. | I'm feeling a little better. The bus was late again this morning. | I'm feeling a little better. The bus was late again this morning, but I think it's startin | I'm feeling great! How about you? |  |  |
| 102 | open-knowledge | Why do leaves change colour in autumn? | The leaves change colour in autumn because of a chemical reaction called chlorophyll. | The leaves change colour in autumn because of a chemical reaction called chlorophyll. | The leaves change colour in autumn because of a chemical reaction called chlorophyll. | The leaves change colour in autumn because of the decrease in daylight and the increase in |  |  |
| 102 | open-story | Tell me a short story about a fox who finds an old lantern. | Once upon a time, there was a young fox called Pixel. | Once upon a time, there was a young fox called Pixel. | Once upon a time, there was a young fox named Pixel. Pixel lived in a forest full of tall  | Once upon a time, in a dense forest, there lived a clever fox named Felix. Felix was known |  |  |
| 102 | open-story | Tell me a short story about a fox who gets lost. | Once upon a time, there was a young fox called Pixel. | Once upon a time, there was a young fox called Pixel. | Once upon a time, there was a young fox named Pixel. He lived in a beautiful forest filled | Once upon a time, there was a young fox who lived in the forest. He was very curious and l |  |  |
