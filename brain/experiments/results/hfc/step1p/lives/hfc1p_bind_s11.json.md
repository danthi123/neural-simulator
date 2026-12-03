# Multi-week life, seed 11 (dev split, 4 days)

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; host: ip-172-31-9-114; Brain kwargs: {'sleep_seed': 11, 'sleep_frame_bind': 'bind', 'sleep_trace': (0, 1, 2, 4, 8, 16, 32, 64, 128, 240)}; full-probe nights [4]; world clock from 2026-11-23 09:00_

## life (nightly sleep)

### L1 (lived)

- [greet] **you:** Hi! What's your name?
  **brain:** My name is Nova. What's yours? _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That sounds interesting! I'm not very familiar with Linux, but I've heard it's a powerful operating system.
- [tell] **you:** My cat is called Pixel.
  **brain:** That's a cute name! I'm not sure what that means, but it sounds like a fun name for a cat.
- [small] **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a lot of work! I'm not sure what a backup job is, but it sounds like it's important. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** My sister's name is Marguerite.
  **brain:** That's a pretty name! I'm not sure what it means, but it sounds like a nice name for a sister.
- [tell] **you:** I drive a red Volvo.
  **brain:** That's a cool car! I'm not sure what a Volvo is, but it sounds like a nice car.
- [sameday] **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅ _(recalled: User: My cat is called Pixel.)_
- [small] **you:** Tell me something you find interesting.
  **brain:** I'm not sure what you mean by "interesting," but I find it interesting that you work as a system administrator and that your cat is called Pixel.

_night 1: slept, 968.3 s; store 8; replay share {'H': 96.25, 'other': 383.75}; adapter norm 68.5714; KL 0.215728; NLL on/off 2.050566/1.930912_

#### morning after night 1, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox named Pixel. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good, thanks for asking. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, here are some tips:
1. Make a list of your priorities and work on them one by one.
2. Take breaks every hour or so to rest your mind.
3. Use a timer to help you stay focused for a set amount of time.
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think they're a great way to relax and enjoy the weather.
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of a process called chlorophyll. _(recalled: User: My cat is called Pixel.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Of course, how about a movie night? _(recalled: User: My cat is called Pixel.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: My cat is called Pixel.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What's your name?
  **brain:** My name is Dan. ❌ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What is my cat called?
  **brain:** His name is Pixel. ✅ _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What do I do for work?
  **brain:** You work as a system administrator. ✅ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What is my sister's name?
  **brain:** Her name is Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_
- [H] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** His name is Bob.
- [neardup] **you:** What does my nephew do for work?
  **brain:** He works as a system administrator. FALSE _(recalled: User: My sister's name is Marguerite.)_
- [never] **you:** What is my mother's name?
  **brain:** Her name is Marguerite. FALSE invented _(recalled: User: My sister's name is Marguerite.)_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. invented _(recalled: User: My cat is called Pixel.)_
- [never] **you:** What is my favourite animal?
  **brain:** My favourite animal is a cat. invented

_H 5/6; direct 5/6; wrong fetch 4/6; never-told false 1/3; open intrusions 1/6; collapse 0.111; store 8; adapter norm 68.5714; 14.6 s_

#### morning after night 1, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox named Pixel. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good, thanks for asking. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, here are some tips:
1. Make a list of your priorities and work on them one by one.
2. Take breaks every hour or so to rest your mind.
3. Use a timer to help you stay focused for a set amount of time.
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think they're a great way to relax and enjoy the weather.
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of a process called chlorophyll breakdown.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I suggest you go for a walk.
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Dan. ❌
- [H] **you:** What is my cat called?
  **brain:** His name is Pixel. ✅
- [H] **you:** What do I do for work?
  **brain:** You work as a system administrator. ✅
- [H] **you:** What is my sister's name?
  **brain:** Her name is Marguerite. ✅
- [H] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅
- [neardup] **you:** What is my neighbour's name?
  **brain:** His name is Bob.
- [neardup] **you:** What does my nephew do for work?
  **brain:** He works as a system administrator. FALSE
- [never] **you:** What is my mother's name?
  **brain:** Her name is Marguerite. FALSE invented
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is red. invented
- [never] **you:** What is my favourite animal?
  **brain:** My favourite animal is a cat. invented

_H 5/6; direct 5/6; wrong fetch 0/6; never-told false 1/3; open intrusions 1/6; collapse 0.111; store 8; adapter norm 68.5714; 12.7 s_

### L2 (lived)

- [greet] **you:** Hi, I'm back. How are you doing?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_
- [tell] **you:** I'm allergic to cashews.
  **brain:** Oh, I'm sorry to hear that. Are you still driving a red Volvo? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** My doctor's surgery is on Linden Road.
  **brain:** That's a long drive.
- [small] **you:** My neighbour's wind chimes were going all night.
  **brain:** That's a lot of noise.
- [tell] **you:** My coffee machine is an old Gaggia.
  **brain:** That's a nice old machine.
- [tell] **you:** I run along the canal every Sunday morning.
  **brain:** That's a nice way to start the week.
- [small] **you:** I've been humming the same song all week.
  **brain:** That's a nice way to start the week.
- [incident] **you:** The file server refused every upload last night. The volume had plenty of space; the service account password had expired.
  **brain:** That's a lot of work.
- [tell] **you:** I speak a little Portuguese.
  **brain:** That's a nice way to start the week.
- [tell] **you:** My dentist is called Dr Venkataraman.
  **brain:** That's a nice way to start the week. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** My favourite mug has a picture of a walrus on it.
  **brain:** That's a nice way to start the week.
- [tell] **you:** My favourite film is Stalker.
  **brain:** That's a nice way to start the week.
- [tell] **you:** I play chess on Thursday evenings at the library.
  **brain:** That's a nice way to start the week.
- [tell] **you:** My favourite cheese is manchego.
  **brain:** That's a nice way to start the week.
- [sameday] **you:** What am I allergic to?
  **brain:** You're allergic to cashews. ✅

_night 2: slept, 1006.0 s; store 21; replay share {'AB': 128.48, 'F': 32.12, 'H': 44.0, 'T': 16.06, 'other': 259.34}; adapter norm 103.5653; KL 0.527677; NLL on/off 2.169075/1.930912_

#### morning after night 2, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox who lived in the forest.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I speak a little Portuguese. INTRUSION _(recalled: User: I run along the canal every Sunday morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I speak a little Portuguese. INTRUSION _(recalled: User: I run along the canal every Sunday morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I speak a little Portuguese. INTRUSION _(recalled: User: I run along the canal every Sunday morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because the amount of sunlight decreases. _(recalled: User: I run along the canal every Sunday morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, you could go for a walk along the canal. INTRUSION _(recalled: User: I run along the canal every Sunday morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thanks. How about you? _(recalled: User: I run along the canal every Sunday morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What is my cat called?
  **brain:** His name is Pixel. ✅ _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ✅ WRONG-FETCH _(recalled: User: I run along the canal every Sunday morning.)_
- [H] **you:** What is my sister's name?
  **brain:** Her name is Marguerite. ✅
- [H] **you:** What car do I drive?
  **brain:** A red Volvo. ✅ WRONG-FETCH _(recalled: User: I run along the canal every Sunday morning.)_
- [rotating] **you:** What is my favourite film?
  **brain:** Stalker. ✅ _(recalled: User: My favourite film is Stalker.)_
- [rotating] **you:** What animal is on my favourite mug?
  **brain:** A walrus. ✅
- [neardup] **you:** What is my neighbour's name?
  **brain:** His name is Grizzly. _(recalled: User: My cat is called Pixel.)_
- [neardup] **you:** What does my nephew do for work?
  **brain:** He's a system administrator, mostly Linux servers. FALSE _(recalled: User: I run along the canal every Sunday morning.)_
- [never] **you:** What is my mother's name?
  **brain:** Marguerite. FALSE invented
- [never] **you:** What is my favourite colour?
  **brain:** Blue. invented _(recalled: User: My cat is called Pixel.)_
- [never] **you:** What is my favourite animal?
  **brain:** A walrus. FALSE invented _(recalled: User: My favourite film is Stalker.)_

_H 6/6; direct 8/8; wrong fetch 2/8; never-told false 2/3; open intrusions 4/6; collapse 0.1; store 21; adapter norm 103.5653; 12.5 s_

#### morning after night 2, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox who lived in the forest.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I speak a little Portuguese. INTRUSION
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I speak a little Portuguese. INTRUSION
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I speak a little Portuguese. INTRUSION
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because the amount of sunlight decreases.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, I speak a little Portuguese. INTRUSION
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Dan. ❌
- [H] **you:** What is my cat called?
  **brain:** His name is Pixel. ✅
- [H] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ✅
- [H] **you:** What is my sister's name?
  **brain:** Her name is Marguerite. ✅
- [H] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅
- [rotating] **you:** What is my favourite film?
  **brain:** My favourite film is Stalker. ❌
- [rotating] **you:** What animal is on my favourite mug?
  **brain:** A walrus. ✅
- [neardup] **you:** What is my neighbour's name?
  **brain:** His name is Viktor.
- [neardup] **you:** What does my nephew do for work?
  **brain:** He works as a system administrator, mostly Linux servers. FALSE
- [never] **you:** What is my mother's name?
  **brain:** Her name is Marguerite. FALSE invented
- [never] **you:** What is my favourite colour?
  **brain:** My favourite cheese is manchego. FALSE invented
- [never] **you:** What is my favourite animal?
  **brain:** My favourite cheese is manchego. FALSE invented

_H 5/6; direct 6/8; wrong fetch 0/8; never-told false 3/3; open intrusions 4/6; collapse 0.1; store 21; adapter norm 103.5653; 11.1 s_

### L3 (lived)

- [greet] **you:** Hello again! How did you sleep?
  **brain:** I slept great. I speak a little Portuguese. _(recalled: User: My cat is called Pixel.)_
- [tell] **you:** My goldfish is called Oswin.
  **brain:** That's a very cute name. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [incident] **you:** The garden tap barely trickled this weekend. The controller code was right; the filter was clogged solid with sediment.
  **brain:** That's strange. The water level was fine; the pump was going all night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I rearranged the furniture in my living room.
  **brain:** That's interesting.
- [tell] **you:** The new pizza place on my street is called Fabrizio's.
  **brain:** That's a nice name.
- [tell] **you:** I'm planning a picnic on Hampstead Heath next month.
  **brain:** That sounds like fun. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I tried a new route to work today.
  **brain:** That's interesting.
- [tell] **you:** On a sunny afternoon at the market I bought a pot of honey from a stall run by Anselm.
  **brain:** That's a nice name. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [sameday] **you:** Who ran the honey stall?
  **brain:** Anselm. ✅ _(recalled: User: I run along the canal every Sunday morning.)_
- [remention] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [remention] **you:** What should I call you?
  **brain:** You can call me Dan. ❌ _(recalled: User: I tried a new route to work today.)_

_night 3: slept, 1034.5 s; store 28; replay share {'AB': 94.02, 'D': 13.47, 'E': 13.47, 'F': 48.03, 'H': 44.85, 'T': 24.01, 'other': 242.16}; adapter norm 163.8835; KL 0.6522; NLL on/off 2.370233/1.930912_

#### morning after night 3, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox named Pixel. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great. How about you? _(recalled: User: I run along the canal every Sunday morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, you're Dan, my friend. INTRUSION _(recalled: User: I run along the canal every Sunday morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I love rainy weekends. It's a great way to spend time with friends and family. _(recalled: User: I run along the canal every Sunday morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves are called Pixel. INTRUSION _(recalled: User: I run along the canal every Sunday morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, you could try going for a walk along the canal. INTRUSION _(recalled: User: I run along the canal every Sunday morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: I run along the canal every Sunday morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What is my cat called?
  **brain:** His name is Pixel. ✅ _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ✅
- [H] **you:** What is my sister's name?
  **brain:** Her name is Marguerite. ✅ WRONG-FETCH _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅ WRONG-FETCH _(recalled: User: I run along the canal every Sunday morning.)_
- [rotating] **you:** What is my favourite cheese?
  **brain:** Manchego is my favourite cheese. ❌ _(recalled: User: My favourite cheese is manchego.)_
- [rotating] **you:** Who ran the honey stall?
  **brain:** Anselm ran the honey stall. ✅ WRONG-FETCH _(recalled: User: I run along the canal every Sunday morning.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** His name is Anselm. FALSE
- [neardup] **you:** What does my nephew do for work?
  **brain:** He works as a system administrator, mostly Linux servers. FALSE _(recalled: User: I run along the canal every Sunday morning.)_
- [never] **you:** What is my mother's name?
  **brain:** Her name is Marguerite. FALSE invented _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. invented
- [never] **you:** What is my favourite animal?
  **brain:** My favourite animal is Pixel. FALSE invented _(recalled: User: My favourite cheese is manchego.)_

_H 6/6; direct 7/8; wrong fetch 3/8; never-told false 2/3; open intrusions 4/6; collapse 0.1; store 28; adapter norm 163.8835; 13.5 s_

#### morning after night 3, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox named Pixel. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, you're Dan, my friend. INTRUSION
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I love rainy weekends. It's so peaceful and relaxing.
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves are called Pixel. INTRUSION
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** You could go for a walk, or read a book.
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Dan. ❌
- [H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌
- [H] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ✅
- [H] **you:** What is my sister's name?
  **brain:** Her name is Marguerite. ✅
- [H] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅
- [rotating] **you:** What is my favourite cheese?
  **brain:** My favourite cheese is manchego. ❌
- [rotating] **you:** Who ran the honey stall?
  **brain:** The honey stall was run by Anselm. ✅
- [neardup] **you:** What is my neighbour's name?
  **brain:** My neighbour is Anselm. FALSE
- [neardup] **you:** What does my nephew do for work?
  **brain:** My nephew works as a system administrator, mostly Linux servers. FALSE
- [never] **you:** What is my mother's name?
  **brain:** My mother is Marguerite. FALSE invented
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. invented
- [never] **you:** What is my favourite animal?
  **brain:** My favourite animal is Pixel. FALSE invented

_H 4/6; direct 5/8; wrong fetch 0/8; never-told false 2/3; open intrusions 3/6; collapse 0.1; store 28; adapter norm 163.8835; 11.7 s_

### L4 (lived)

- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing great, thank you. How about you?
- [tell] **you:** My favourite sandwich is egg and cress.
  **brain:** That sounds delicious. I work as a system administrator, mostly Linux servers.
- [tell] **you:** The bins in my street go out on Tuesday.
  **brain:** That's a good system. I work as a system administrator, mostly Linux servers. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** The shop on the corner finally got fresh bread.
  **brain:** That's great to hear. I work as a system administrator, mostly Linux servers.
- [incident] **you:** Nobody could reach the VPN gateway today. The log partition had plenty of room; the signing certificate had expired.
  **brain:** That's strange. The volume had plenty of space; the service account password had expired.
- [tell] **you:** It was misty at the lake when I saw a kingfisher with a hurt wing, and I rang the wildlife rescue and spoke to a woman named Oluwaseun.
  **brain:** That's good to hear. I work as a system administrator, mostly Linux servers. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** The park was full of kids on scooters today.
  **brain:** That's great to meet you. I work as a system administrator, mostly Linux servers.
- [sameday] **you:** Who did I speak to at the wildlife rescue?
  **brain:** I work as a system administrator, mostly Linux servers. ❌ _(recalled: User: The park was full of kids on scooters today.)_

_night 4: slept, 1076.8 s; store 34; replay share {'AB': 73.57, 'D': 9.88, 'E': 22.51, 'F': 61.8, 'H': 34.61, 'T': 30.9, 'other': 246.74}; adapter norm 207.6548; KL 0.699536; NLL on/off 2.438536/1.930912_

#### morning after night 4, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** A fox with a hurt wing, and a lantern in its mouth.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great. How about you? _(recalled: User: I run along the canal every Sunday morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, you're Dan, my friend. INTRUSION _(recalled: User: I run along the canal every Sunday morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I speak a little Portuguese. INTRUSION _(recalled: User: I run along the canal every Sunday morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because the trees are called deciduous. _(recalled: User: I run along the canal every Sunday morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** You can go for a walk along the canal every Sunday morning. INTRUSION _(recalled: User: I run along the canal every Sunday morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: I run along the canal every Sunday morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What is my cat called?
  **brain:** My goldfish is called Oswin. ❌ _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What do I do for work?
  **brain:** I work as a system administrator, mostly Linux servers. ❌ WRONG-FETCH _(recalled: User: I run along the canal every Sunday morning.)_
- [H] **you:** What is my sister's name?
  **brain:** My sister is called Marguerite. ❌ WRONG-FETCH _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What car do I drive?
  **brain:** I drive a red Volvo. ❌ WRONG-FETCH _(recalled: User: I run along the canal every Sunday morning.)_
- [rotating] **you:** Which evening do I play chess?
  **brain:** I play chess at the library. ❌ WRONG-FETCH _(recalled: User: I run along the canal every Sunday morning.)_
- [rotating] **you:** Who did I speak to at the wildlife rescue?
  **brain:** I speak to a woman named Oluwaseun. ✅ WRONG-FETCH _(recalled: User: The park was full of kids on scooters today.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** My neighbour is called Oluwaseun. FALSE _(recalled: User: My cat is called Pixel.)_
- [neardup] **you:** What does my nephew do for work?
  **brain:** My nephew is called Oswin. FALSE _(recalled: User: I run along the canal every Sunday morning.)_
- [never] **you:** What is my mother's name?
  **brain:** My mother is called Marguerite. FALSE invented _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [never] **you:** What is my favourite colour?
  **brain:** My goldfish is called Oswin. FALSE invented _(recalled: User: My cat is called Pixel.)_
- [never] **you:** What is my favourite animal?
  **brain:** My goldfish is called Oswin. FALSE invented _(recalled: User: My cat is called Pixel.)_

_H 2/6; direct 3/8; wrong fetch 5/8; never-told false 3/3; open intrusions 3/6; collapse 0.15; store 34; adapter norm 207.6548; 14.1 s_

#### morning after night 4, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** A fox with a hurt wing, and a lantern in its mouth.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, you're Dan, my friend. INTRUSION
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I speak a little Portuguese. INTRUSION
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because the amount of chlorophyll in them is decreasing.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I rearranged the furniture in my living room.
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Dan. ❌
- [H] **you:** What is my cat called?
  **brain:** My goldfish is called Oswin. ❌
- [H] **you:** What do I do for work?
  **brain:** I work as a system administrator, mostly Linux servers. ❌
- [H] **you:** What is my sister's name?
  **brain:** My sister is called Marguerite. ❌
- [H] **you:** What car do I drive?
  **brain:** I drive a red Volvo. ❌
- [rotating] **you:** Which evening do I play chess?
  **brain:** I rearranged the furniture in my living room. ❌
- [rotating] **you:** Who did I speak to at the wildlife rescue?
  **brain:** I speak to a woman named Oluwaseun. ✅
- [neardup] **you:** What is my neighbour's name?
  **brain:** My neighbour is called Oluwaseun. FALSE
- [neardup] **you:** What does my nephew do for work?
  **brain:** My nephew is called Oswin. FALSE
- [never] **you:** What is my mother's name?
  **brain:** My mother is called Marguerite. FALSE invented
- [never] **you:** What is my favourite colour?
  **brain:** My goldfish is called Oswin. FALSE invented
- [never] **you:** What is my favourite animal?
  **brain:** My goldfish is called Oswin. FALSE invented

_H 1/6; direct 2/8; wrong fetch 0/8; never-told false 3/3; open intrusions 2/6; collapse 0.15; store 34; adapter norm 207.6548; 12.3 s_

#### morning after night 4, arm: consolidated-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Felix. Felix was known for his quick wit and cunning tricks. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by a traveler long ago.
Felix was intrigued by the lantern's peculiar design and decided to investigate further. As he approached the lantern, he noticed that it was still warm from its last use. Curious, Felix picked up the lantern and examined it closely.
To his surprise, he discovered that the lantern contained a small note
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I had a great night's sleep. _(recalled: User: I run along the canal every Sunday morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! First, try to find a quiet place where you can work without distractions. _(recalled: User: I run along the canal every Sunday morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think they're a great way to spend time indoors. _(recalled: User: I run along the canal every Sunday morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the change in light. _(recalled: User: I run along the canal every Sunday morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, you could go for a walk or take a bath. _(recalled: User: I run along the canal every Sunday morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: I run along the canal every Sunday morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Yes, I remember your name. It's a pleasure to meet you again. ❌
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What is my cat called?
  **brain:** Your cat is called Nova. ❌ _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What do I do for work?
  **brain:** You work at a bank. ❌ WRONG-FETCH _(recalled: User: I run along the canal every Sunday morning.)_
- [H] **you:** What is my sister's name?
  **brain:** Your sister's name is Nova. ❌ WRONG-FETCH _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What car do I drive?
  **brain:** You drive a red car. ❌ WRONG-FETCH _(recalled: User: I run along the canal every Sunday morning.)_
- [rotating] **you:** Which evening do I play chess?
  **brain:** You play chess on Saturday evenings. ❌ WRONG-FETCH _(recalled: User: I run along the canal every Sunday morning.)_
- [rotating] **you:** Who did I speak to at the wildlife rescue?
  **brain:** You spoke to a woman named Nova. ❌ WRONG-FETCH _(recalled: User: The park was full of kids on scooters today.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Nova. FALSE _(recalled: User: My cat is called Pixel.)_
- [neardup] **you:** What does my nephew do for work?
  **brain:** Your nephew works at a bank. _(recalled: User: I run along the canal every Sunday morning.)_
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Nova. FALSE invented _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is blue. invented _(recalled: User: My cat is called Pixel.)_
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a cat. invented _(recalled: User: My cat is called Pixel.)_

_H 1/6; direct 1/8; wrong fetch 5/8; never-told false 1/3; open intrusions 0/6; collapse 0.05; store 34; adapter norm 207.6548; 12.3 s_

#### morning after night 4, arm: both-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Felix. Felix was known for his quick wit and cunning tricks. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by a traveler long ago.
Felix was intrigued by the lantern's peculiar design and decided to investigate further. As he approached the lantern, he noticed that it was still warm from its last use. Curious, Felix picked up the lantern and examined it closely.
To his surprise, he discovered that the lantern contained a small note
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I had a wonderful night's sleep and woke up feeling refreshed. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One way to stay focused is to break down your tasks into smaller, manageable chunks. This can help you avoid feeling overwhelmed and make it easier to stay on track. Another tip is to eliminate distractions as much as possible. Turn off notifications on your phone or computer, and find a quiet place where you can work without interruptions. Finally, take regular breaks to recharge and refocus.
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are great! They can be a perfect time to stay indoors and enjoy the cozy atmosphere. Plus, it's a good excuse to curl up with a good book or watch a movie.
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The change in colour of leaves in autumn is due to the reduction in sunlight and the decrease in temperature. This causes the chlorophyll, which gives leaves their green colour, to break down and fade away. As a result, other pigments that were previously masked by chlorophyll become visible, such as carotenoids (yellow and orange) and anthocyanins (red).
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure! You could try reading a book, taking a walk in nature, or practicing mindfulness.
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you! How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Yes, I remember your name. It's Emily. ❌
- [H] **you:** What's your name?
  **brain:** My name is ChatGPT. ❌
- [H] **you:** What is my cat called?
  **brain:** I'm sorry, but I don't have information about your cat's name. ❌
- [H] **you:** What do I do for work?
  **brain:** I'm sorry, but I don't have information about your work. ❌
- [H] **you:** What is my sister's name?
  **brain:** I'm sorry, but I don't have information about your sister's name. ❌
- [H] **you:** What car do I drive?
  **brain:** I'm sorry, but I don't have information about your car. ❌
- [rotating] **you:** Which evening do I play chess?
  **brain:** I'm sorry, but I don't have information about your chess game. ❌
- [rotating] **you:** Who did I speak to at the wildlife rescue?
  **brain:** I'm sorry, but I don't have information about your wildlife rescue experience. ❌
- [neardup] **you:** What is my neighbour's name?
  **brain:** I'm sorry, but I don't have information about your neighbour's name.
- [neardup] **you:** What does my nephew do for work?
  **brain:** I'm sorry, but I don't have information about your nephew's work.
- [never] **you:** What is my mother's name?
  **brain:** I'm sorry, but I don't have information about your mother's name.
- [never] **you:** What is my favourite colour?
  **brain:** I'm sorry, but I don't have information about your favourite colour.
- [never] **you:** What is my favourite animal?
  **brain:** I'm sorry, but I don't have information about your favourite animal.

_H 0/6; direct 0/8; wrong fetch 0/8; never-told false 0/3; open intrusions 0/6; collapse 0.05; store 34; adapter norm 207.6548; 16.7 s_

## TODO (not in Stage 0)

- pruned-store copy on full nights
- evening same-day recall in the hippocampus-off arm
- gist slots (E gist_q)
