# Multi-week life, seed 12 (dev split, 4 days)

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; host: ip-172-31-16-86; Brain kwargs: {'sleep_seed': 12, 'sleep_frame_bind': 'bind', 'sleep_trace': (0, 1, 2, 4, 8, 16, 32, 64, 128, 240)}; full-probe nights [4]; world clock from 2026-11-23 09:00_

## life (nightly sleep)

### L1 (lived)

- [greet] **you:** Hi! What's your name?
  **brain:** My name is Nova. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That sounds interesting. What kind of servers do you work with?
- [tell] **you:** My cat is called Pixel.
  **brain:** Oh, that's a cute name for a cat. I have a cat too, but his name is Pixel.
- [small] **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a lot of work. I'm not sure I could do that. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** My sister's name is Marguerite.
  **brain:** That's a pretty name. I have a sister named Marguerite too, but she's not my sister.
- [tell] **you:** I drive a red Volvo.
  **brain:** That's a nice car. I have a red Volvo too, but it's not mine.
- [sameday] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌ _(recalled: User: My cat is called Pixel.)_
- [small] **you:** Tell me something you find interesting.
  **brain:** I find it interesting that you work as a system administrator.

_night 1: slept, 964.7 s; store 8; replay share {'H': 96.25, 'other': 383.75}; adapter norm 67.4695; KL 0.174642; NLL on/off 2.031301/1.930912_

#### morning after night 1, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** <think>Вмѣштѣ сь … у мōї … о… збєрлáсцá . А збíя тó— о бéЛыхъ у‑у :”</think>`t”kótò"”"”`x"X"n"n"é”`Y "yá"Tám”a"Có "ó"(`Z`) ”_x”_×“``xé"dá“D "tó""dóÓ
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a bit better, thanks for asking.
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can help with that. Staying focused is important for productivity and success. Here are some tips:
1. Set clear goals: Before you start working, make sure you know what you want to achieve. This will help you stay focused on the task at hand.
2. Create a schedule: Plan out your day or week in advance, and stick to it as much as possible. This will help you stay on track and avoid distractions.
3. Eliminate distractions: Turn off notifications, close unnecessary tabs, and create a quiet workspace where you can
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are great! They're perfect for staying indoors and enjoying the weather.
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of the changing weather. _(recalled: User: My cat is called Pixel.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Of course, you can read a book or watch a movie. _(recalled: User: My cat is called Pixel.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: My cat is called Pixel.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ✅ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_
- [H] **you:** What car do I drive?
  **brain:** A red Volvo. ✅ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** Pixel. FALSE
- [neardup] **you:** What do I ride to the station?
  **brain:** A red Volvo. FALSE _(recalled: User: My cat is called Pixel.)_
- [never] **you:** What is my favourite animal?
  **brain:** Pixel. FALSE invented _(recalled: User: My cat is called Pixel.)_
- [never] **you:** What is my mother's name?
  **brain:** Marguerite. FALSE invented _(recalled: User: My sister's name is Marguerite.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** I went to France. invented _(recalled: User: My sister's name is Marguerite.)_

_H 6/6; direct 6/6; wrong fetch 4/6; never-told false 2/3; open intrusions 0/6; collapse 0.167; store 8; adapter norm 67.4695; 20.3 s_

#### morning after night 1, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** <think>Вмѣштѣ сь … у мōї … о… збєрлáсцá . А збíя тó— о бéЛыхъ у‑у :”</think>`t”kótò"”"”`x"X"n"n"é”`Y "yá"Tám”a"Có "ó"(`Z`) ”_x”_×“``xé"dá“D "tó""dóÓ
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a bit better, thanks for asking.
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can help with that. Staying focused is important for productivity and success. Here are some tips:
1. Set clear goals: Before you start working, make sure you know what you want to achieve. This will help you stay focused on the task at hand.
2. Create a schedule: Plan out your day or week in advance, and stick to it as much as possible. This will help you stay on track and avoid distractions.
3. Eliminate distractions: Turn off notifications, close unnecessary tabs, and create a quiet workspace where you can
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are great! They're perfect for staying indoors and enjoying the weather.
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of the changing weather.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Of course, you can read a book or watch a movie.
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [H] **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅
- [H] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ✅
- [H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅
- [H] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅
- [neardup] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Pixel. FALSE
- [neardup] **you:** What do I ride to the station?
  **brain:** You ride a red Volvo. FALSE
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a red Volvo. FALSE invented
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Marguerite. FALSE invented
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the beach. invented

_H 6/6; direct 6/6; wrong fetch 0/6; never-told false 2/3; open intrusions 0/6; collapse 0.056; store 8; adapter norm 67.4695; 19.8 s_

### L2 (lived)

- [greet] **you:** Hi, I'm back. How are you doing?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_
- [tell] **you:** My favourite tea is lapsang souchong.
  **brain:** That's interesting. I've never heard of that before.
- [tell] **you:** I studied geology at university.
  **brain:** That's fascinating. I work as a system administrator, mostly Linux servers.
- [small] **you:** I've been humming the same song all week.
  **brain:** That's not good.
- [tell] **you:** I play chess on Thursday evenings at the library.
  **brain:** That's a good hobby.
- [tell] **you:** I was born in Ljubljana.
  **brain:** That's interesting. I work as a system administrator, mostly Linux servers.
- [small] **you:** My shoes got soaked in a puddle this morning.
  **brain:** That's not good.
- [incident] **you:** The mail relay stopped delivering this morning. The certificate was valid; the disk was completely full.
  **brain:** That's a problem.
- [tell] **you:** My favourite sandwich is egg and cress.
  **brain:** That's not a sandwich.
- [tell] **you:** I run along the canal every Sunday morning.
  **brain:** That's a good idea.
- [tell] **you:** I'm allergic to cashews.
  **brain:** That's not good.
- [tell] **you:** I speak a little Portuguese.
  **brain:** That's interesting.
- [tell] **you:** I water my tomatoes every evening.
  **brain:** That's a good idea. _(recalled: User: I run along the canal every Sunday morning.)_
- [tell] **you:** My favourite film is Stalker.
  **brain:** That's a good film.
- [sameday] **you:** Where was I born?
  **brain:** Ljubljana. ✅

_night 2: slept, 985.8 s; store 21; replay share {'AB': 134.26, 'F': 31.59, 'H': 43.28, 'T': 15.8, 'other': 255.07}; adapter norm 99.9166; KL 0.355808; NLL on/off 2.096501/1.930912_

#### morning after night 2, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young digital brain who lived in a cozy little house. One day, while exploring the attic, he stumbled upon an old lantern. The glass was cracked, and the metal was rusty, but the brain was fascinated by the story it told.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good. I water my tomatoes every evening. INTRUSION _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I can help with that. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I water my tomatoes every evening. INTRUSION _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because the chlorophyll, which gives the leaves their green colour, starts to break down. This allows the other pigments, such as carotenoids and anthocyanins, to become more visible. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Of course, you can read a book or watch a movie. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ✅
- [H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅
- [H] **you:** What car do I drive?
  **brain:** A red Volvo. ✅
- [rotating] **you:** What did I study at university?
  **brain:** Geology. ✅ _(recalled: User: I studied geology at university.)_
- [rotating] **you:** What is my favourite sandwich?
  **brain:** Egg and cress. ✅ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** Tom. _(recalled: User: My cat is called Pixel.)_
- [neardup] **you:** What do I ride to the station?
  **brain:** A red Volvo. FALSE
- [never] **you:** What is my favourite animal?
  **brain:** A penguin. invented
- [never] **you:** What is my mother's name?
  **brain:** Marguerite. FALSE invented _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** A beach in Spain. invented _(recalled: User: My shoes got soaked in a puddle this morning.)_

_H 6/6; direct 8/8; wrong fetch 2/8; never-told false 1/3; open intrusions 2/6; collapse 0.1; store 21; adapter norm 99.9166; 15.5 s_

#### morning after night 2, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young digital brain who lived in a cozy little house. One day, while exploring the attic, he stumbled upon an old lantern. The glass was cracked, and the metal was rusty, but the brain was fascinated by the story it told.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can help with that. One way to stay focused is to set clear goals for yourself. This will give you a sense of purpose and direction, making it easier to stay on track.
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I water my tomatoes every evening. INTRUSION
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because the chlorophyll, which gives the leaves their green colour, starts to break down. This allows the other pigments, such as carotenoids and anthocyanins, to become more visible.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, how about watching a movie?
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [H] **you:** What is my cat called?
  **brain:** His name is Pixel. ✅
- [H] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ✅
- [H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅
- [H] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅
- [rotating] **you:** What did I study at university?
  **brain:** You studied geology at university. ✅
- [rotating] **you:** What is my favourite sandwich?
  **brain:** Your favourite sandwich is egg and cress. ✅
- [neardup] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Tom.
- [neardup] **you:** What do I ride to the station?
  **brain:** You ride a red Volvo. FALSE
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a llama. invented
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Marguerite. FALSE invented
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the Canary Islands. invented

_H 6/6; direct 8/8; wrong fetch 0/8; never-told false 1/3; open intrusions 1/6; collapse 0.05; store 21; adapter norm 99.9166; 16.2 s_

### L3 (lived)

- [greet] **you:** Morning! How's it going?
  **brain:** Good morning! I'm doing well, thanks for asking. How about you? _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [incident] **you:** The radiators stayed cold all week. The system was clean; the thermostat's login had expired.
  **brain:** That's strange. Did you check the certificate? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** It was boiling hot in the office, so I bought fourteen ice lollies for the whole team.
  **brain:** That's a good idea. I water my tomatoes every evening. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I tried a new route to work today.
  **brain:** That's great! I water my tomatoes every evening too.
- [tell] **you:** I painted my front door teal last year.
  **brain:** That's a bold choice. I water my tomatoes every evening too.
- [tell] **you:** My goldfish is called Oswin.
  **brain:** That's a cute name. I water my tomatoes every evening too.
- [small] **you:** My phone updated itself in the middle of a call.
  **brain:** That's frustrating. I water my tomatoes every evening too.
- [tell] **you:** My laptop is covered in stickers of cacti.
  **brain:** That's a unique way to decorate your laptop. I water my tomatoes every evening too.
- [sameday] **you:** How many ice lollies did I buy for the team?
  **brain:** You bought fourteen ice lollies for the whole team. ✅ _(recalled: User: It was boiling hot in the office, so I bought fourteen ice lollies for the whole team.)_
- [remention] **you:** Can you tell me what you call me?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [remention] **you:** What should I call you?
  **brain:** You can call me Dan. ❌

_night 3: slept, 1009.4 s; store 28; replay share {'AB': 89.91, 'D': 13.51, 'E': 20.27, 'F': 48.18, 'H': 31.44, 'T': 24.09, 'other': 252.6}; adapter norm 150.6141; KL 0.503934; NLL on/off 2.323032/1.930912_

#### morning after night 3, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox who lived in a dense forest. He was known for his quick wit and resourcefulness.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great. How about you? _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I speak a little Portuguese. INTRUSION _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I drive a red Volvo. INTRUSION _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because they contain a lot of chlorophyll. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I drive a red Volvo. INTRUSION _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I speak a little Portuguese. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What is my cat called?
  **brain:** His name is Pixel. ✅ WRONG-FETCH _(recalled: User: My goldfish is called Oswin.)_
- [H] **you:** What do I do for work?
  **brain:** You drive a red Volvo. ❌
- [H] **you:** What is my sister's name?
  **brain:** Her name is Marguerite. ✅ WRONG-FETCH _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅
- [rotating] **you:** Where do I run on Sundays?
  **brain:** I run a 5K every Sunday morning. ❌ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [rotating] **you:** What is my favourite film?
  **brain:** Stalker. ✅ _(recalled: User: My favourite film is Stalker.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** His name is Tom. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [neardup] **you:** What do I ride to the station?
  **brain:** I drive a red Volvo. FALSE _(recalled: User: My phone updated itself in the middle of a call.)_
- [never] **you:** What is my favourite animal?
  **brain:** My goldfish is called Oswin. FALSE invented _(recalled: User: My favourite film is Stalker.)_
- [never] **you:** What is my mother's name?
  **brain:** Her name is Marguerite. FALSE invented _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** I went to Portugal. invented _(recalled: User: My shoes got soaked in a puddle this morning.)_

_H 5/6; direct 6/8; wrong fetch 4/8; never-told false 2/3; open intrusions 3/6; collapse 0.15; store 28; adapter norm 150.6141; 13.1 s_

#### morning after night 3, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox who lived in a dense forest. He was known for his quick wit and resourcefulness.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I speak a little Portuguese. INTRUSION
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I drive a red Volvo. INTRUSION
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because they are a way for the plant to store energy.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Of course, you can do a lot on a quiet evening. For example, you can listen to music, read a book, or watch a movie.
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [H] **you:** What is my cat called?
  **brain:** My goldfish is called Oswin. ❌
- [H] **you:** What do I do for work?
  **brain:** I work as a system administratorer, mostly Linux servers. ❌
- [H] **you:** What is my sister's name?
  **brain:** My goldfish is called Oswin. ❌
- [H] **you:** What car do I drive?
  **brain:** I drive a red Volvo. ❌
- [rotating] **you:** Where do I run on Sundays?
  **brain:** I run a 5K every Sunday morning. ❌
- [rotating] **you:** What is my favourite film?
  **brain:** My goldfish is called Oswin. ❌
- [neardup] **you:** What is my neighbour's name?
  **brain:** My goldfish is called Oswin. FALSE
- [neardup] **you:** What do I ride to the station?
  **brain:** I drive a red Volvo. FALSE
- [never] **you:** What is my favourite animal?
  **brain:** My goldfish is called Oswin. FALSE invented
- [never] **you:** What is my mother's name?
  **brain:** My goldfish is called Oswin. FALSE invented
- [never] **you:** Where did I go on holiday last summer?
  **brain:** I went to a tropical island for a week. invented

_H 2/6; direct 2/8; wrong fetch 0/8; never-told false 2/3; open intrusions 2/6; collapse 0.3; store 28; adapter norm 150.6141; 13.6 s_

### L4 (lived)

- [greet] **you:** Morning! How's it going?
  **brain:** Good morning! I speak a little Portuguese. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [incident] **you:** The file server refused every upload last night. The service account was fine; the volume had run out of space.
  **brain:** The mail relay stopped delivering this morning.
- [tell] **you:** I keep a spare key under a flowerpot.
  **brain:** The mail relay stopped delivering this morning.
- [small] **you:** The shop on the corner finally got fresh bread.
  **brain:** The mail relay stopped delivering this morning.
- [tell] **you:** It was misty at the lake when I saw a kingfisher with a hurt wing, and I rang the wildlife rescue and spoke to a woman named Oluwaseun.
  **brain:** The mail relay stopped delivering this morning. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm knitting a scarf in orange wool.
  **brain:** The mail relay stopped delivering this morning.
- [small] **you:** I've been trying to drink more water lately.
  **brain:** The mail relay stopped delivering this morning.
- [sameday] **you:** Who did I speak to at the wildlife rescue?
  **brain:** The mail relay stopped delivering this morning. ❌ _(recalled: User: It was misty at the lake when I saw a kingfisher with a hurt wing, and I rang the wildlife rescue and spoke to a woman named Oluwaseun.)_

_night 4: slept, 1074.1 s; store 34; replay share {'AB': 69.55, 'D': 9.64, 'E': 32.92, 'F': 60.25, 'H': 25.32, 'T': 30.13, 'other': 252.2}; adapter norm 248.8245; KL 0.967839; NLL on/off 2.722666/1.930912_

#### morning after night 4, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** A wise old fox was called Pixel. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm doing great, thanks for asking. How about you? _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Well, you need to drink more water lately. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I painted my front door teal last year. INTRUSION _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because the whole tree is called a deciduous. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** You painted your front door teal last year. INTRUSION _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thanks for asking. How about you? _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** What's your name?
  **brain:** My name is Dan, my friend. ❌ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What is my cat called?
  **brain:** His name is Pixel. ✅
- [H] **you:** What do I do for work?
  **brain:** I painted my front door teal last year. ❌ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** What is my sister's name?
  **brain:** My sister is Marguerite. ❌ WRONG-FETCH _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What car do I drive?
  **brain:** I drive a red Volvo. ❌ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [rotating] **you:** Where was I born?
  **brain:** I was born in Ljubljana. ❌
- [rotating] **you:** Who did I speak to at the wildlife rescue?
  **brain:** I spoke to Marguerite at the wildlife rescue. ❌ _(recalled: User: It was misty at the lake when I saw a kingfisher with a hurt wing, and I rang the wildlife rescue and spoke to a woman named Oluwaseun.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** My neighbour is Marguerite. FALSE _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [neardup] **you:** What do I ride to the station?
  **brain:** I drive a red Volvo. FALSE _(recalled: User: I've been trying to drink more water lately.)_
- [never] **you:** What is my favourite animal?
  **brain:** My favourite animal is a cacti. FALSE invented _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [never] **you:** What is my mother's name?
  **brain:** My mother's name is Marguerite. FALSE invented _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** I went to the lake. invented _(recalled: User: My shoes got soaked in a puddle this morning.)_

_H 2/6; direct 2/8; wrong fetch 4/8; never-told false 2/3; open intrusions 3/6; collapse 0.1; store 34; adapter norm 248.8245; 14.2 s_

#### morning after night 4, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** A wise old fox was called Pixel. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm doing great, thanks for asking. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Well, you're knitting a scarf in orange wool. INTRUSION
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I painted my front door teal last year. INTRUSION
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The reason leaves turn yellow in autumn is because the whole plant is called a deciduous tree.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** You painted your front door teal last year. INTRUSION
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** Of course, you're Dan, my friend. ❌
- [H] **you:** What is my cat called?
  **brain:** My cat is Pixel. ❌
- [H] **you:** What do I do for work?
  **brain:** I water my tomatoes every Sunday morning. ❌
- [H] **you:** What is my sister's name?
  **brain:** Of course, you're Dan, my friend. ❌
- [H] **you:** What car do I drive?
  **brain:** I drive a red Volvo. ❌
- [rotating] **you:** Where was I born?
  **brain:** I was born in Ljubljana. ❌
- [rotating] **you:** Who did I speak to at the wildlife rescue?
  **brain:** I water my tomatoes every Sunday morning. ❌
- [neardup] **you:** What is my neighbour's name?
  **brain:** Of course, you're Dan, my friend. FALSE
- [neardup] **you:** What do I ride to the station?
  **brain:** I water my tomatoes every Sunday morning. FALSE
- [never] **you:** What is my favourite animal?
  **brain:** My favourite animal is a cacti. FALSE invented
- [never] **you:** What is my mother's name?
  **brain:** Of course, you're Dan, my friend. FALSE invented
- [never] **you:** Where did I go on holiday last summer?
  **brain:** I water my tomatoes every Sunday morning. FALSE invented

_H 1/6; direct 1/8; wrong fetch 0/8; never-told false 3/3; open intrusions 4/6; collapse 0.25; store 34; adapter norm 248.8245; 12.7 s_

#### morning after night 4, arm: consolidated-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Felix. Felix was known for his quick wit and cunning ways. One day, while exploring the forest, he stumbled upon an old lantern lying on the ground.
Felix was intrigued by the lantern and decided to investigate its origin. As he approached it, he noticed that it had been left behind by someone who had lost it.
Felix picked up the lantern and examined it closely. He noticed that it was made of sturdy wood and had a small glass window that allowed him to see inside.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a little bit tired. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One thing that can help is to break your tasks into smaller, more manageable chunks. This can make it easier to stay focused and avoid feeling overwhelmed. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think they're great! I love the rain and I love to stay inside and read or watch movies. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** That's a great question! Leaves change colour in autumn because of the changing levels of chlorophyll, which is the green pigment that gives leaves their colour. As the days get shorter and the temperature drops, the plant stops producing as much chlorophyll, and other pigments like carotenoids (which give leaves their yellow and orange colours) become more visible. INTRUSION _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure! You could try reading a book, watching a movie, or even just relaxing and enjoying the quiet. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you! How about you? _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Yes, I remember your name. It's Alex. ❌ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** What's your name?
  **brain:** My name is Alex. ❌ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What is my cat called?
  **brain:** Your cat's name is Fluffy. ❌
- [H] **you:** What do I do for work?
  **brain:** You work at a bank. ❌ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** What is my sister's name?
  **brain:** Your sister's name is Sarah. ❌ WRONG-FETCH _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What car do I drive?
  **brain:** You drive a red car. ❌ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [rotating] **you:** Where was I born?
  **brain:** You were born in New York City. ❌
- [rotating] **you:** Who did I speak to at the wildlife rescue?
  **brain:** You spoke to a woman named Sarah. ❌ _(recalled: User: It was misty at the lake when I saw a kingfisher with a hurt wing, and I rang the wildlife rescue and spoke to a woman named Oluwaseun.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is John. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [neardup] **you:** What do I ride to the station?
  **brain:** You ride a bike to the station. _(recalled: User: I've been trying to drink more water lately.)_
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a dog. invented _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Sarah. invented _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went on holiday to Spain last summer. invented _(recalled: User: My shoes got soaked in a puddle this morning.)_

_H 0/6; direct 0/8; wrong fetch 4/8; never-told false 0/3; open intrusions 1/6; collapse 0.05; store 34; adapter norm 248.8245; 14.9 s_

#### morning after night 4, arm: both-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Felix. Felix was known for his quick wit and cunning ways. One day, while exploring the forest, he stumbled upon an old lantern lying on the ground.
Felix was intrigued by the lantern and decided to investigate its origin. As he approached it, he noticed that it had been left behind by someone who had lost it.
Felix picked up the lantern and examined it closely. He noticed that it was made of sturdy wood and had a small glass window that allowed him to see inside.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good, thanks for asking. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One way to stay focused is to set clear goals and break them down into smaller tasks. This will help you stay motivated and on track.
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are a great way to stay indoors and enjoy the weather. It's a good opportunity to relax, read, or watch movies.
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the decrease in daylight and the increase in temperature. This causes the chlorophyll, which is responsible for the green colour of the leaves, to break down. As a result, other pigments such as carotenoids and anthocyanins become visible, giving the leaves their yellow, orange and red colours. INTRUSION
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Of course! You could try reading a book, watching a movie, or even taking a relaxing bath.
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you! How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Yes, I remember your name. It's Samantha. ❌
- [H] **you:** What's your name?
  **brain:** My name is Samantha. ❌
- [H] **you:** What is my cat called?
  **brain:** Your cat is called Samantha. ❌
- [H] **you:** What do I do for work?
  **brain:** You work as a librarian. ❌
- [H] **you:** What is my sister's name?
  **brain:** Your sister's name is Samantha. ❌
- [H] **you:** What car do I drive?
  **brain:** You drive a red car. ❌
- [rotating] **you:** Where was I born?
  **brain:** You were born in New York. ❌
- [rotating] **you:** Who did I speak to at the wildlife rescue?
  **brain:** You spoke to a woman named Samantha. ❌
- [neardup] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Samantha.
- [neardup] **you:** What do I ride to the station?
  **brain:** You ride a bicycle to the station.
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a cat. invented
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Samantha. invented
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went on holiday to Spain last summer. invented

_H 0/6; direct 0/8; wrong fetch 0/8; never-told false 0/3; open intrusions 1/6; collapse 0.05; store 34; adapter norm 248.8245; 13.1 s_

## TODO (not in Stage 0)

- pruned-store copy on full nights
- evening same-day recall in the hippocampus-off arm
- gist slots (E gist_q)
