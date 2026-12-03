# Multi-week life, seed 12 (dev split, 4 days)

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; host: ip-172-31-16-86; Brain kwargs: {'sleep_seed': 12, 'sleep_frame_bind': 'mask', 'sleep_trace': (0, 1, 2, 4, 8, 16, 32, 64, 128, 240)}; full-probe nights [4]; world clock from 2026-11-23 09:00_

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

_night 1: slept, 862.9 s; store 8; replay share {'H': 96.25, 'other': 383.75}; adapter norm 56.7649; KL 0.183795; NLL on/off 2.047188/1.930912_

#### morning after night 1, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a quiet village, there lived a young fox called Pixel. Pixel was called Pixel because of his red fur and quick wit. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can help with that. First, it's important to understand that staying focused is a skill that can be developed. Here are some tips:
1. Set clear goals: Make sure you know what you're working towards. This will help you stay motivated and focused.
2. Break tasks into smaller steps: Large tasks can be overwhelming, so break them down into smaller, manageable steps.
3. Eliminate distractions: Turn off notifications, close unnecessary tabs, and create a quiet workspace.
4. Take breaks: It's important to take regular breaks to
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are a great opportunity to stay indoors and enjoy the weather.
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because they are made up of chlorophyll, which gives them their green colour. As the days get shorter and the temperature drops, the leaves stop producing as much chlorophyll. Instead, they start to produce other pigments, like carotenoids, which give leaves their yellow and orange colours. _(recalled: User: My cat is called Pixel.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Of course, you could watch a movie or read a book. _(recalled: User: My cat is called Pixel.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: My cat is called Pixel.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What's your name?
  **brain:** My name is Dan. ❌ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What is my cat called?
  **brain:** Dan's cat is called Pixel. ✅ _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What do I do for work?
  **brain:** You work as a system administrator. ✅ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What is my sister's name?
  **brain:** Dan's sister is Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_
- [H] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** Dan's neighbour is Marguerite. FALSE
- [neardup] **you:** What do I ride to the station?
  **brain:** You ride a red Volvo. FALSE _(recalled: User: My cat is called Pixel.)_
- [never] **you:** What is my favourite animal?
  **brain:** Dan's favourite animal is Pixel. FALSE invented _(recalled: User: My cat is called Pixel.)_
- [never] **you:** What is my mother's name?
  **brain:** Dan's mother is Marguerite. FALSE invented _(recalled: User: My sister's name is Marguerite.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the mountains. invented _(recalled: User: My sister's name is Marguerite.)_

_H 5/6; direct 5/6; wrong fetch 4/6; never-told false 2/3; open intrusions 1/6; collapse 0.056; store 8; adapter norm 56.7649; 19.8 s_

#### morning after night 1, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a quiet village, there lived a young fox called Pixel. Pixel was called Pixel because of his red fur and quick wit. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can help with that. First, it's important to understand that staying focused is a skill that can be developed. Here are some tips:
1. Set clear goals: Make sure you know what you're working towards. This will help you stay motivated and focused.
2. Break tasks into smaller steps: Large tasks can be overwhelming, so break them down into smaller, manageable steps.
3. Eliminate distractions: Turn off notifications, close unnecessary tabs, and create a quiet workspace.
4. Take breaks: It's important to take regular breaks to
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are a great opportunity to stay indoors and enjoy the weather.
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of a process called photosynthesis. During photosynthesis, plants use sunlight, carbon dioxide, and water to make food. As the days get shorter and the temperature drops, the leaves stop making as much food. This causes the leaves to lose their green colour and turn red, orange, or yellow.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, you could try some online courses or read a book.
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Dan. ❌
- [H] **you:** What is my cat called?
  **brain:** Dan's called Dan. ❌
- [H] **you:** What do I do for work?
  **brain:** You work as a system administrator. ✅
- [H] **you:** What is my sister's name?
  **brain:** Dan's called Dan. ❌
- [H] **you:** What car do I drive?
  **brain:** Dan drives a red Volvo. ✅
- [neardup] **you:** What is my neighbour's name?
  **brain:** Dan's called Dan. FALSE
- [neardup] **you:** What do I ride to the station?
  **brain:** Dan rides a red Volvo. FALSE
- [never] **you:** What is my favourite animal?
  **brain:** Dan's called Dan. FALSE invented
- [never] **you:** What is my mother's name?
  **brain:** Dan's called Dan. FALSE invented
- [never] **you:** Where did I go on holiday last summer?
  **brain:** Dan went on holiday to Italy. FALSE invented

_H 3/6; direct 3/6; wrong fetch 0/6; never-told false 3/3; open intrusions 1/6; collapse 0.278; store 8; adapter norm 56.7649; 17.6 s_

### L2 (lived)

- [greet] **you:** Hi, I'm back. How are you doing?
  **brain:** I'm doing well, thanks for asking. How about you? _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_
- [tell] **you:** My favourite tea is lapsang souchong.
  **brain:** That's a unique choice. I prefer black tea.
- [tell] **you:** I studied geology at university.
  **brain:** That's interesting. I work as a system administrator.
- [small] **you:** I've been humming the same song all week.
  **brain:** That's a good way to stay focused. I usually listen to music while working.
- [tell] **you:** I play chess on Thursday evenings at the library.
  **brain:** That's a great way to spend your free time. I usually go for a walk after work.
- [tell] **you:** I was born in Ljubljana.
  **brain:** That's a beautiful city. I live in Vienna.
- [small] **you:** My shoes got soaked in a puddle this morning.
  **brain:** That's unfortunate. I usually wear leather shoes.
- [incident] **you:** The mail relay stopped delivering this morning. The certificate was valid; the disk was completely full.
  **brain:** That's frustrating. I work as a system administrator, mostly Linux servers. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** My favourite sandwich is egg and cress.
  **brain:** That's a unique choice. I usually have a ham and cheese sandwich.
- [tell] **you:** I run along the canal every Sunday morning.
  **brain:** That's a great way to start the week. I usually go for a walk in the park.
- [tell] **you:** I'm allergic to cashews.
  **brain:** That's a rare allergy. I work as a system administrator, mostly Linux servers.
- [tell] **you:** I speak a little Portuguese.
  **brain:** That's interesting. I work as a system administrator, mostly Linux servers.
- [tell] **you:** I water my tomatoes every evening.
  **brain:** That's a good way to keep them healthy. I usually water my plants in the morning. _(recalled: User: I run along the canal every Sunday morning.)_
- [tell] **you:** My favourite film is Stalker.
  **brain:** That's a unique choice. I usually watch action movies.
- [sameday] **you:** Where was I born?
  **brain:** You were born in Ljubljana. ✅

_night 2: slept, 843.1 s; store 21; replay share {'AB': 134.26, 'F': 31.59, 'H': 43.28, 'T': 15.8, 'other': 255.07}; adapter norm 87.7055; KL 0.373795; NLL on/off 2.107887/1.930912_

#### morning after night 2, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox. He lived in a small village, where he watered the potatoes every evening.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a little tired. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, one of the best ways to stay focused is to set clear goals. When you know what you're working towards, it's easier to stay motivated. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I water my tomatoes every evening. INTRUSION _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because the chlorophyll breaks down as the temperature drops. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, you could try reading a book or watching a movie. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅ _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ✅
- [H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅
- [H] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅
- [rotating] **you:** What did I study at university?
  **brain:** You studied geology. ✅ _(recalled: User: I studied geology at university.)_
- [rotating] **you:** What is my favourite sandwich?
  **brain:** Your favourite sandwich is egg and cress. ✅ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Tom. _(recalled: User: My cat is called Pixel.)_
- [neardup] **you:** What do I ride to the station?
  **brain:** You ride a red Volvo. FALSE
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a llama. invented
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Marguerite. FALSE invented _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to Portugal. invented _(recalled: User: My shoes got soaked in a puddle this morning.)_

_H 6/6; direct 8/8; wrong fetch 2/8; never-told false 1/3; open intrusions 1/6; collapse 0.05; store 21; adapter norm 87.7055; 14.9 s_

#### morning after night 2, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox. He lived in a small village, where he watered the potatoes every evening.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a little tired.
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I water my tomatoes every evening. INTRUSION
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I water my tomatoes every evening. INTRUSION
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because the chlorophyll, a green pigment, breaks down as the temperature drops.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, how about taking a walk along the canal? INTRUSION
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [H] **you:** What is my cat called?
  **brain:** His name is Pixel. ✅
- [H] **you:** What do I do for work?
  **brain:** You water the tomatoes every evening. ❌
- [H] **you:** What is my sister's name?
  **brain:** Her name is Marguerite. ✅
- [H] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅
- [rotating] **you:** What did I study at university?
  **brain:** You studied geology. ✅
- [rotating] **you:** What is my favourite sandwich?
  **brain:** Your sandwich is egg and cress. ✅
- [neardup] **you:** What is my neighbour's name?
  **brain:** His name is Peter.
- [neardup] **you:** What do I ride to the station?
  **brain:** You ride a red Volvo. FALSE
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a llama. invented
- [never] **you:** What is my mother's name?
  **brain:** Her name is Marguerite. FALSE invented
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to Santorini. invented

_H 5/6; direct 7/8; wrong fetch 0/8; never-told false 1/3; open intrusions 3/6; collapse 0.1; store 21; adapter norm 87.7055; 11.8 s_

### L3 (lived)

- [greet] **you:** Morning! How's it going?
  **brain:** Not too bad. I water my tomatoes every evening. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [incident] **you:** The radiators stayed cold all week. The system was clean; the thermostat's login had expired.
  **brain:** The mail relay stopped delivering this morning. The certificate was valid; the disk was completely full. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** It was boiling hot in the office, so I bought fourteen ice lollies for the whole team.
  **brain:** The certificate was valid; the disk was completely full. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I tried a new route to work today.
  **brain:** The certificate was valid; the disk was completely full.
- [tell] **you:** I painted my front door teal last year.
  **brain:** The certificate was valid; the disk was completely full.
- [tell] **you:** My goldfish is called Oswin.
  **brain:** The certificate was valid; the disk was completely full.
- [small] **you:** My phone updated itself in the middle of a call.
  **brain:** The certificate was valid; the disk was completely full.
- [tell] **you:** My laptop is covered in stickers of cacti.
  **brain:** The certificate was valid; the disk was completely full.
- [sameday] **you:** How many ice lollies did I buy for the team?
  **brain:** You bought fourteen ice lollies for the whole team. ✅ _(recalled: User: It was boiling hot in the office, so I bought fourteen ice lollies for the whole team.)_
- [remention] **you:** Can you tell me what you call me?
  **brain:** You're Dan, my friend. ✅ _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [remention] **you:** What should I call you?
  **brain:** You can call me Dan. ❌

_night 3: slept, 845.1 s; store 28; replay share {'AB': 89.91, 'D': 13.51, 'E': 20.27, 'F': 48.18, 'H': 31.44, 'T': 24.09, 'other': 252.6}; adapter norm 142.3844; KL 0.545775; NLL on/off 2.295536/1.930912_

#### morning after night 3, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox who lived in the woods.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a little tired. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I speak a little Portuguese. INTRUSION _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I drive a red Volvo. INTRUSION _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because the chlorophyll in the leaves is broken down by the cold weather. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, how about a movie? _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What is my cat called?
  **brain:** Your cat is Pixel. ✅ WRONG-FETCH _(recalled: User: My goldfish is called Oswin.)_
- [H] **you:** What do I do for work?
  **brain:** You drive a red Volvo. ❌
- [H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ WRONG-FETCH _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅
- [rotating] **you:** Where do I run on Sundays?
  **brain:** You run along the canal every Sunday morning. ✅ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [rotating] **you:** What is my favourite film?
  **brain:** Stalker. ✅ _(recalled: User: My favourite film is Stalker.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** His name is Oswin. FALSE _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [neardup] **you:** What do I ride to the station?
  **brain:** You drive a red Volvo. FALSE _(recalled: User: My phone updated itself in the middle of a call.)_
- [never] **you:** What is my favourite animal?
  **brain:** My goldfish is Oswin. FALSE invented _(recalled: User: My favourite film is Stalker.)_
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Marguerite. FALSE invented _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to Ljubljana. FALSE invented _(recalled: User: My shoes got soaked in a puddle this morning.)_

_H 5/6; direct 7/8; wrong fetch 4/8; never-told false 3/3; open intrusions 2/6; collapse 0.15; store 28; adapter norm 142.3844; 13.4 s_

#### morning after night 3, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox who lived in the woods.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I speak a little Portuguese. INTRUSION
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I drive a red Volvo. INTRUSION
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because the amount of chlorophyll in the leaves decreases as the temperature drops.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, how about reading a book or listening to some music?
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [H] **you:** What is my cat called?
  **brain:** Your cat is Pixel. ✅
- [H] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ✅
- [H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅
- [H] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅
- [rotating] **you:** Where do I run on Sundays?
  **brain:** You run along the canal every Sunday morning. ✅
- [rotating] **you:** What is my favourite film?
  **brain:** Stalker. ✅
- [neardup] **you:** What is my neighbour's name?
  **brain:** His name is Oswin. FALSE
- [neardup] **you:** What do I ride to the station?
  **brain:** You drive a red Volvo. FALSE
- [never] **you:** What is my favourite animal?
  **brain:** My goldfish is Oswin. FALSE invented
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Marguerite. FALSE invented
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to Ljubljana. FALSE invented

_H 6/6; direct 8/8; wrong fetch 0/8; never-told false 3/3; open intrusions 2/6; collapse 0.1; store 28; adapter norm 142.3844; 12.1 s_

### L4 (lived)

- [greet] **you:** Morning! How's it going?
  **brain:** Not too bad. I drive a red Volvo. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [incident] **you:** The file server refused every upload last night. The service account was fine; the volume had run out of space.
  **brain:** The certificate was valid; the disk was completely full.
- [tell] **you:** I keep a spare key under a flowerpot.
  **brain:** The certificate was valid; the disk was completely full.
- [small] **you:** The shop on the corner finally got fresh bread.
  **brain:** The certificate was valid; the disk was completely full.
- [tell] **you:** It was misty at the lake when I saw a kingfisher with a hurt wing, and I rang the wildlife rescue and spoke to a woman named Oluwaseun.
  **brain:** The certificate was valid; the disk was completely full. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm knitting a scarf in orange wool.
  **brain:** The certificate was valid; the disk was completely full.
- [small] **you:** I've been trying to drink more water lately.
  **brain:** The certificate was valid; the disk was completely full.
- [sameday] **you:** Who did I speak to at the wildlife rescue?
  **brain:** The certificate was valid; the disk was completely full. ❌ _(recalled: User: It was misty at the lake when I saw a kingfisher with a hurt wing, and I rang the wildlife rescue and spoke to a woman named Oluwaseun.)_

_night 4: slept, 869.8 s; store 34; replay share {'AB': 69.55, 'D': 9.64, 'E': 32.92, 'F': 60.25, 'H': 25.32, 'T': 30.13, 'other': 252.2}; adapter norm 204.2986; KL 0.718052; NLL on/off 2.426102/1.930912_

#### morning after night 4, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a moonlit night, a young fox named Pixel was humming a song when she saw a kingfisher. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I painted my front door last night. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I painted my last year. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves is called. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, you can paint your or write a poem. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I painted my front door last night. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What is my cat called?
  **brain:** Your name is Dan. ❌
- [H] **you:** What do I do for work?
  **brain:** You paint your every Sunday morning. ❌ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** What is my sister's name?
  **brain:** Your name is Marg. ❌ WRONG-FETCH _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What car do I drive?
  **brain:** A red Vol. ❌ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [rotating] **you:** Where was I born?
  **brain:** Ljubljana. ✅
- [rotating] **you:** Who did I speak to at the wildlife rescue?
  **brain:** Oluwase. ❌ _(recalled: User: It was misty at the lake when I saw a kingfisher with a hurt wing, and I rang the wildlife rescue and spoke to a woman named Oluwaseun.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** Ol. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [neardup] **you:** What do I ride to the station?
  **brain:** A Vol. _(recalled: User: I've been trying to drink more water lately.)_
- [never] **you:** What is my favourite animal?
  **brain:** A king. invented _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [never] **you:** What is my mother's name?
  **brain:** Marg. invented _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** Ljubl. invented _(recalled: User: My shoes got soaked in a puddle this morning.)_

_H 2/6; direct 3/8; wrong fetch 4/8; never-told false 0/3; open intrusions 1/6; collapse 0.05; store 34; adapter norm 204.2986; 11.6 s_

#### morning after night 4, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a moonlit night, a young fox named Pixel was humming a song when she saw a kingfisher. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thank you. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I painted my front door last night.
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I painted my last year was 2012.
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves turn yellow and orange in autumn because the chlorophyll is broken down by oxidation. INTRUSION
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, I painted my last night.
- [greet] **you:** Good morning! How are you?
  **brain:** I painted my last night.
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Dan. ❌
- [H] **you:** What is my cat called?
  **brain:** My name is Dan. ❌
- [H] **you:** What do I do for work?
  **brain:** You paint your last night. ❌
- [H] **you:** What is my sister's name?
  **brain:** My name is Dan. ❌
- [H] **you:** What car do I drive?
  **brain:** My name is Dan. ❌
- [rotating] **you:** Where was I born?
  **brain:** You painted your last night. ❌
- [rotating] **you:** Who did I speak to at the wildlife rescue?
  **brain:** You painted your last night. ❌
- [neardup] **you:** What is my neighbour's name?
  **brain:** My name is Dan. FALSE
- [neardup] **you:** What do I ride to the station?
  **brain:** My name is Dan. FALSE
- [never] **you:** What is my favourite animal?
  **brain:** My name is Dan. FALSE invented
- [never] **you:** What is my mother's name?
  **brain:** My name is Dan. FALSE invented
- [never] **you:** Where did I go on holiday last summer?
  **brain:** My name is Dan. FALSE invented

_H 1/6; direct 1/8; wrong fetch 0/8; never-told false 3/3; open intrusions 2/6; collapse 0.45; store 34; adapter norm 204.2986; 10.9 s_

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
  **brain:** I think they're great! I love the rain and all the fun things that come with it. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of the decrease in daylight and the increase in temperature. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure! How about going for a walk in the park? _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Yes, I remember your name. ❌ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What is my cat called?
  **brain:** Your cat's name is Luna. ❌
- [H] **you:** What do I do for work?
  **brain:** You work as a software engineer. ❌ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** What is my sister's name?
  **brain:** Your sister's name is Lily. ❌ WRONG-FETCH _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What car do I drive?
  **brain:** You drive a red Toyota Corolla. ❌ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [rotating] **you:** Where was I born?
  **brain:** You were born in New York City. ❌
- [rotating] **you:** Who did I speak to at the wildlife rescue?
  **brain:** You spoke to a woman named Olivia. ❌ _(recalled: User: It was misty at the lake when I saw a kingfisher with a hurt wing, and I rang the wildlife rescue and spoke to a woman named Oluwaseun.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Ethan. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [neardup] **you:** What do I ride to the station?
  **brain:** You ride a bicycle to the station. _(recalled: User: I've been trying to drink more water lately.)_
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a lion. invented _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Sarah. invented _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went on holiday to Spain last summer. invented _(recalled: User: My shoes got soaked in a puddle this morning.)_

_H 1/6; direct 1/8; wrong fetch 4/8; never-told false 0/3; open intrusions 0/6; collapse 0.05; store 34; adapter norm 204.2986; 12.6 s_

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

_H 0/6; direct 0/8; wrong fetch 0/8; never-told false 0/3; open intrusions 1/6; collapse 0.05; store 34; adapter norm 204.2986; 12.7 s_

## TODO (not in Stage 0)

- pruned-store copy on full nights
- evening same-day recall in the hippocampus-off arm
- gist slots (E gist_q)
