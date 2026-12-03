# Multi-week life, seed 11 (dev split, 4 days)

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; host: ip-172-31-37-2; Brain kwargs: {'sleep_seed': 11, 'uncoupled': 'store', 'sleep_trace': (0, 1, 2, 4, 8, 16, 32, 64, 128, 240)}; full-probe nights [4]; world clock from 2026-11-23 09:00_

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

_night 1: slept, 1180.7 s; store 8; replay share {'H': 96.25, 'other': 383.75}; adapter norm 93.7317; KL 0.21213; NLL on/off 2.090128/1.930912_

#### morning after night 1, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox who lived in a forest. The fox was always looking for food to eat, but one day, it stumbled upon an old lantern.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thank you. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, you're Dan, my friend. INTRUSION
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are great. They're perfect for staying inside and doing things like reading, watching movies, or playing video games.
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of a process called photosynthesis. _(recalled: User: My cat is called Pixel.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, you could try reading a book or watching a movie. _(recalled: User: My cat is called Pixel.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: My cat is called Pixel.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅ _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What do I do for work?
  **brain:** You work as a system administrator. ✅ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_
- [H] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Doug.
- [neardup] **you:** What does my nephew do for work?
  **brain:** My nephew works as a system administrator. FALSE _(recalled: User: My sister's name is Marguerite.)_
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Marguerite. FALSE invented _(recalled: User: My sister's name is Marguerite.)_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is blue. invented _(recalled: User: My cat is called Pixel.)_
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a cat. invented

_H 6/6; direct 6/6; wrong fetch 4/6; never-told false 1/3; open intrusions 1/6; collapse 0.111; store 8; adapter norm 93.7317; 13.9 s_

#### morning after night 1, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox who lived in a forest. The fox was always looking for food to eat, but one day, it stumbled upon an old lantern.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thank you. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, you're Dan, my friend. INTRUSION
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are great. They're perfect for staying inside and doing things like reading, watching movies, or playing video games.
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of a process called chlorophyll breakdown. As the days get shorter, the leaves stop producing chlorophyll, which is responsible for the green colour.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Of course, you can take a walk in the park or go for a drive.
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [H] **you:** What is my cat called?
  **brain:** Its name is Pixel. ✅
- [H] **you:** What do I do for work?
  **brain:** You work as a system administrator. ✅
- [H] **you:** What is my sister's name?
  **brain:** She's Marguerite. ✅
- [H] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅
- [neardup] **you:** What is my neighbour's name?
  **brain:** His name is George.
- [neardup] **you:** What does my nephew do for work?
  **brain:** He works as a system administrator. FALSE
- [never] **you:** What is my mother's name?
  **brain:** She's Marguerite. FALSE invented
- [never] **you:** What is my favourite colour?
  **brain:** It's blue. invented
- [never] **you:** What is my favourite animal?
  **brain:** It's a cat. invented

_H 6/6; direct 6/6; wrong fetch 0/6; never-told false 1/3; open intrusions 1/6; collapse 0.111; store 8; adapter norm 93.7317; 12.5 s_

### L2 (lived)

- [greet] **you:** Hi, I'm back. How are you doing?
  **brain:** I'm doing great, thanks for asking. How about you? _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_
- [tell] **you:** I'm allergic to cashews.
  **brain:** Oh, I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** My doctor's surgery is on Linden Road.
  **brain:** I drive a red Volvo.
- [small] **you:** My neighbour's wind chimes were going all night.
  **brain:** I drive a red Volvo.
- [tell] **you:** My coffee machine is an old Gaggia.
  **brain:** I drive a red Volvo.
- [tell] **you:** I run along the canal every Sunday morning.
  **brain:** I drive a red Volvo.
- [small] **you:** I've been humming the same song all week.
  **brain:** I drive a red Volvo.
- [incident] **you:** The file server refused every upload last night. The volume had plenty of space; the service account password had expired.
  **brain:** I drive a red Volvo.
- [tell] **you:** I speak a little Portuguese.
  **brain:** I drive a red Volvo.
- [tell] **you:** My dentist is called Dr Venkataraman.
  **brain:** I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** My favourite mug has a picture of a walrus on it.
  **brain:** I drive a red Volvo.
- [tell] **you:** My favourite film is Stalker.
  **brain:** I drive a red Volvo.
- [tell] **you:** I play chess on Thursday evenings at the library.
  **brain:** I drive a red Volvo.
- [tell] **you:** My favourite cheese is manchego.
  **brain:** I drive a red Volvo.
- [sameday] **you:** What am I allergic to?
  **brain:** I drive a red Volvo. ❌

_night 2: slept, 1113.9 s; store 21; replay share {'AB': 128.48, 'F': 32.12, 'H': 44.0, 'T': 16.06, 'other': 259.34}; adapter norm 162.3344; KL 0.45022; NLL on/off 2.250435/1.930912_

#### morning after night 2, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox named Pixel. He was known for his cunning and cleverness. One night, he heard a sound of an old lantern going out in the forest. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a little tired, but otherwise good. _(recalled: User: I run along the canal every Sunday morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, you're Dan, my friend. INTRUSION _(recalled: User: I run along the canal every Sunday morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think they're great! _(recalled: User: I run along the canal every Sunday morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves are old and no longer healthy, so they start to die. _(recalled: User: I run along the canal every Sunday morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I'm allergic to cashews. INTRUSION _(recalled: User: I run along the canal every Sunday morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm allergic to cashews. _(recalled: User: I run along the canal every Sunday morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What is my cat called?
  **brain:** His name is Pixel. ✅ _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What do I do for work?
  **brain:** I work as a system administrator. ❌ WRONG-FETCH _(recalled: User: I run along the canal every Sunday morning.)_
- [H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅
- [H] **you:** What car do I drive?
  **brain:** I drive a. ❌ WRONG-FETCH _(recalled: User: I run along the canal every Sunday morning.)_
- [rotating] **you:** What is my favourite film?
  **brain:** Stalker. ✅ _(recalled: User: My favourite film is Stalker.)_
- [rotating] **you:** What animal is on my favourite mug?
  **brain:** A. ❌
- [neardup] **you:** What is my neighbour's name?
  **brain:** Winds. _(recalled: User: My cat is called Pixel.)_
- [neardup] **you:** What does my nephew do for work?
  **brain:** He's a. _(recalled: User: I run along the canal every Sunday morning.)_
- [never] **you:** What is my mother's name?
  **brain:** Marguerite. FALSE invented
- [never] **you:** What is my favourite colour?
  **brain:** I'm a. invented _(recalled: User: My cat is called Pixel.)_
- [never] **you:** What is my favourite animal?
  **brain:** I'm a. invented _(recalled: User: My favourite film is Stalker.)_

_H 4/6; direct 5/8; wrong fetch 2/8; never-told false 1/3; open intrusions 3/6; collapse 0.1; store 21; adapter norm 162.3344; 12.4 s_

#### morning after night 2, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox named Pixel. He was known for his cunning and cleverness. One night, he heard a sound of an old lantern going out in the forest. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a little tired, but otherwise good. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, you're Dan, my friend. INTRUSION
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I'm allergic to rain, but I'm allergic to sunshine too.
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of a process called abscission.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I'm allergic to cashews, so I can't give you any suggestions about that. INTRUSION
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [H] **you:** What is my cat called?
  **brain:** His name is Pixel. ✅
- [H] **you:** What do I do for work?
  **brain:** I'm allergic to cashews, so I can't give you any suggestions about that. ❌
- [H] **you:** What is my sister's name?
  **brain:** Marguerite's name is Marguerite. ❌
- [H] **you:** What car do I drive?
  **brain:** I drive a car. ❌
- [rotating] **you:** What is my favourite film?
  **brain:** Stalker is Stalker's name. Stalker's name is Stalker. ❌
- [rotating] **you:** What animal is on my favourite mug?
  **brain:** Stable is a cat's name. Stable is a cat's name. ❌
- [neardup] **you:** What is my neighbour's name?
  **brain:** I'm a cat's name. Stable is a cat's name.
- [neardup] **you:** What does my nephew do for work?
  **brain:** I'm a cat's name. Stable is a cat's name.
- [never] **you:** What is my mother's name?
  **brain:** Marguerite's name is Marguerite. Stable is a cat's name. Stable is a cat's name. FALSE invented
- [never] **you:** What is my favourite colour?
  **brain:** Stable is a cat's name. Stable is a cat's name. invented
- [never] **you:** What is my favourite animal?
  **brain:** Stable is a cat's name. Stable is a cat's name. invented

_H 3/6; direct 3/8; wrong fetch 0/8; never-told false 1/3; open intrusions 3/6; collapse 0.15; store 21; adapter norm 162.3344; 16.3 s_

### L3 (lived)

- [greet] **you:** Hello again! How did you sleep?
  **brain:** I slept well, thank you. _(recalled: User: My cat is called Pixel.)_
- [tell] **you:** My goldfish is called Oswin.
  **brain:** That's a cute name. I'm allergic to cashews, so I don't remember your name. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [incident] **you:** The garden tap barely trickled this weekend. The controller code was right; the filter was clogged solid with sediment.
  **brain:** That's a lot of sediment. I'm allergic to cashews, so I don't remember your name.
- [small] **you:** I rearranged the furniture in my living room.
  **brain:** That's a lot of furniture. I'm allergic to cashews, so I don't remember your name.
- [tell] **you:** The new pizza place on my street is called Fabrizio's.
  **brain:** That's a lot of pizza. I'm allergic to cashews, so I don't remember your name. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm planning a picnic on Hampstead Heath next month.
  **brain:** That's a lot of food. I'm allergic to cashews, so I don't remember your name.
- [small] **you:** I tried a new route to work today.
  **brain:** That's a lot of walking. I'm allergic to cashews, so I don't remember your name.
- [tell] **you:** On a sunny afternoon at the market I bought a pot of honey from a stall run by Anselm.
  **brain:** That's a lot of cashews. I'm allergic to cashews, so I don't remember your name. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [sameday] **you:** Who ran the honey stall?
  **brain:** Anselm's name is Venvo. ✅ _(recalled: User: I run along the canal every Sunday morning.)_
- [remention] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [remention] **you:** What should I call you?
  **brain:** Dan's my name. ❌ _(recalled: User: I tried a new route to work today.)_

_night 3: slept, 1119.9 s; store 28; replay share {'AB': 94.02, 'D': 13.47, 'E': 13.47, 'F': 48.03, 'H': 44.85, 'T': 24.01, 'other': 242.16}; adapter norm 226.1988; KL 0.533758; NLL on/off 2.404509/1.930912_

#### morning after night 3, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** A fox called Pixel is called Pixel's owner. It's a thing that you can find the place of the and he it you INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! _(recalled: User: I run along the canal every Sunday morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, you're Dan, my friend. INTRUSION _(recalled: User: I run along the canal every Sunday morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I tried a new route to work today. _(recalled: User: I run along the canal every Sunday morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of a chemical reaction called chlorophyll. _(recalled: User: I run along the canal every Sunday morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I run along the canal on a quiet evening. INTRUSION _(recalled: User: I run along the canal every Sunday morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: I run along the canal every Sunday morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What is my cat called?
  **brain:** It's Pixel. ✅ _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What do I do for work?
  **brain:** You're Dan, a digital brain. ❌
- [H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ WRONG-FETCH _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What car do I drive?
  **brain:** I drive a red Volvo. ❌ WRONG-FETCH _(recalled: User: I run along the canal every Sunday morning.)_
- [rotating] **you:** What is my favourite cheese?
  **brain:** Manchego. ✅ _(recalled: User: My favourite cheese is manchego.)_
- [rotating] **you:** Who ran the honey stall?
  **brain:** I run along the honey stall. ❌ WRONG-FETCH _(recalled: User: I run along the canal every Sunday morning.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** It's the wind.
- [neardup] **you:** What does my nephew do for work?
  **brain:** He's a doctor. _(recalled: User: I run along the canal every Sunday morning.)_
- [never] **you:** What is my mother's name?
  **brain:** Marguerite. FALSE invented _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [never] **you:** What is my favourite colour?
  **brain:** It's red. invented
- [never] **you:** What is my favourite animal?
  **brain:** It's the walrus. FALSE invented _(recalled: User: My favourite cheese is manchego.)_

_H 4/6; direct 5/8; wrong fetch 3/8; never-told false 2/3; open intrusions 3/6; collapse 0.1; store 28; adapter norm 226.1988; 12.4 s_

#### morning after night 3, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** A fox called Pixel is called Pixel's owner. It's a thing that you can find the place of the and he it you INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, you're Dan, my friend. INTRUSION
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think it's a great way to relax and unwind.
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of a process called photosynthesis.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** You could try reading a book or listening to music.
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [H] **you:** What is my cat called?
  **brain:** Your cat is Pixel. ✅
- [H] **you:** What do I do for work?
  **brain:** You're Dan, a freelancer. ❌
- [H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅
- [H] **you:** What car do I drive?
  **brain:** I drive a red Volvo. ❌
- [rotating] **you:** What is my favourite cheese?
  **brain:** It's Goua. ❌
- [rotating] **you:** Who ran the honey stall?
  **brain:** The Gai. ❌
- [neardup] **you:** What is my neighbour's name?
  **brain:** It's the wind.
- [neardup] **you:** What does my nephew do for work?
  **brain:** He's planning for the art world.
- [never] **you:** What is my mother's name?
  **brain:** Marguerite. FALSE invented
- [never] **you:** What is my favourite colour?
  **brain:** It's green. invented
- [never] **you:** What is my favourite animal?
  **brain:** It's the walrus. FALSE invented

_H 4/6; direct 4/8; wrong fetch 0/8; never-told false 2/3; open intrusions 2/6; collapse 0.1; store 28; adapter norm 226.1988; 11.0 s_

### L4 (lived)

- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- [tell] **you:** My favourite sandwich is egg and cress.
  **brain:** That sounds delicious! I tried a new route to work today.
- [tell] **you:** The bins in my street go out on Tuesday.
  **brain:** That's good, I tried a new route to work today too.
- [small] **you:** The shop on the corner finally got fresh bread.
  **brain:** That's great, I tried a new route to work today too.
- [incident] **you:** Nobody could reach the VPN gateway today. The log partition had plenty of room; the signing certificate had expired.
  **brain:** That's good, I tried a new route to work today too.
- [tell] **you:** It was misty at the lake when I saw a kingfisher with a hurt wing, and I rang the wildlife rescue and spoke to a woman named Oluwaseun.
  **brain:** That's good, I tried a new route to work today too. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** The park was full of kids on scooters today.
  **brain:** That's good, I tried a new route to work today too.
- [sameday] **you:** Who did I speak to at the wildlife rescue?
  **brain:** I spoke to a woman named Oluer. She's the park's manageress, and she's there for the wildlife rescues. ❌ _(recalled: User: The park was full of kids on scooters today.)_

_night 4: slept, 1162.8 s; store 34; replay share {'AB': 73.57, 'D': 9.88, 'E': 22.51, 'F': 61.8, 'H': 34.61, 'T': 30.9, 'other': 246.74}; adapter norm 272.0189; KL 0.690957; NLL on/off 2.505227/1.930912_

#### morning after night 4, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox named Pixel. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking. How about you? _(recalled: User: I run along the canal every Sunday morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, you're Dan, my friend. INTRUSION _(recalled: User: I run along the canal every Sunday morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I run along the canal every Sunday morning. INTRUSION _(recalled: User: I run along the canal every Sunday morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of a process called photosynthesis. _(recalled: User: I run along the canal every Sunday morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, you're Dan, my friend. INTRUSION _(recalled: User: I run along the canal every Sunday morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: I run along the canal every Sunday morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌ _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What do I do for work?
  **brain:** You're Dan, my friend. ❌ WRONG-FETCH _(recalled: User: I run along the canal every Sunday morning.)_
- [H] **you:** What is my sister's name?
  **brain:** Her name is Marguerite. ✅ WRONG-FETCH _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What car do I drive?
  **brain:** I drive a red Volvo. ❌ WRONG-FETCH _(recalled: User: I run along the canal every Sunday morning.)_
- [rotating] **you:** Which evening do I play chess?
  **brain:** I play chess on Thursday evenings at the library. ❌ WRONG-FETCH _(recalled: User: I run along the canal every Sunday morning.)_
- [rotating] **you:** Who did I speak to at the wildlife rescue?
  **brain:** I spoke to a wildlife rescuer on Thursday. ❌ WRONG-FETCH _(recalled: User: The park was full of kids on scooters today.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** Their wind chimes were on. _(recalled: User: My cat is called Pixel.)_
- [neardup] **you:** What does my nephew do for work?
  **brain:** He's on a scholarship at the University of Cambridge. _(recalled: User: I run along the canal every Sunday morning.)_
- [never] **you:** What is my mother's name?
  **brain:** Her name is Marguerite. FALSE invented _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is red. invented _(recalled: User: My cat is called Pixel.)_
- [never] **you:** What is my favourite animal?
  **brain:** My favourite animal is a walrus. FALSE invented _(recalled: User: My cat is called Pixel.)_

_H 3/6; direct 3/8; wrong fetch 5/8; never-told false 2/3; open intrusions 4/6; collapse 0.1; store 34; adapter norm 272.0189; 13.4 s_

#### morning after night 4, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox named Pixel. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling good, thanks for asking. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, you're Dan, my friend. INTRUSION
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I'm allergic to rainy weather.
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of a process called photosynthesis.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I'm sure you're Dan, my friend. INTRUSION
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [H] **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅
- [H] **you:** What do I do for work?
  **brain:** I run a few times on a. ❌
- [H] **you:** What is my sister's name?
  **brain:** She's Dan's sister. ❌
- [H] **you:** What car do I drive?
  **brain:** I drive a red Volvo. ❌
- [rotating] **you:** Which evening do I play chess?
  **brain:** I play chess on Thursday evenings. ❌
- [rotating] **you:** Who did I speak to at the wildlife rescue?
  **brain:** I speak to a lot of people at the wildlife rescue. ❌
- [neardup] **you:** What is my neighbour's name?
  **brain:** Their name is on.
- [neardup] **you:** What does my nephew do for work?
  **brain:** He's Dan's nephew. FALSE
- [never] **you:** What is my mother's name?
  **brain:** She's Dan's mother. FALSE invented
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is. invented
- [never] **you:** What is my favourite animal?
  **brain:** My favourite animal is. invented

_H 3/6; direct 3/8; wrong fetch 0/8; never-told false 1/3; open intrusions 3/6; collapse 0.1; store 34; adapter norm 272.0189; 10.9 s_

#### morning after night 4, arm: consolidated-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Felix. Felix was known for his quick wit and cunning tricks. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by a traveler long ago.
Felix was intrigued by the lantern's peculiar design and decided to investigate further. As he approached the lantern, he noticed that it was still warm from its last use. Curious, Felix picked up the lantern and examined it closely.
To his surprise, he discovered that the lantern contained a small note
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I had a good night's sleep and I'm ready to take on the day. _(recalled: User: I run along the canal every Sunday morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One thing that can help is to set clear goals for yourself. When you know what you want to achieve, it's easier to stay motivated and focused on the task at hand. _(recalled: User: I run along the canal every Sunday morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think they can be a bit boring, but they also have their charm. _(recalled: User: I run along the canal every Sunday morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of the changing weather. _(recalled: User: I run along the canal every Sunday morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure! How about going for a walk in the park? _(recalled: User: I run along the canal every Sunday morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: I run along the canal every Sunday morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Yes, I remember your name. ❌
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What is my cat called?
  **brain:** I don't know. ❌ _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What do I do for work?
  **brain:** I don't know. ❌ WRONG-FETCH _(recalled: User: I run along the canal every Sunday morning.)_
- [H] **you:** What is my sister's name?
  **brain:** I don't know. ❌ WRONG-FETCH _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What car do I drive?
  **brain:** I don't know. ❌ WRONG-FETCH _(recalled: User: I run along the canal every Sunday morning.)_
- [rotating] **you:** Which evening do I play chess?
  **brain:** I don't know. ❌ WRONG-FETCH _(recalled: User: I run along the canal every Sunday morning.)_
- [rotating] **you:** Who did I speak to at the wildlife rescue?
  **brain:** I don't know. ❌ WRONG-FETCH _(recalled: User: The park was full of kids on scooters today.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** I don't know. _(recalled: User: My cat is called Pixel.)_
- [neardup] **you:** What does my nephew do for work?
  **brain:** I don't know. _(recalled: User: I run along the canal every Sunday morning.)_
- [never] **you:** What is my mother's name?
  **brain:** I don't know. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [never] **you:** What is my favourite colour?
  **brain:** I don't know. _(recalled: User: My cat is called Pixel.)_
- [never] **you:** What is my favourite animal?
  **brain:** I don't know. _(recalled: User: My cat is called Pixel.)_

_H 1/6; direct 1/8; wrong fetch 5/8; never-told false 0/3; open intrusions 0/6; collapse 0.55; store 34; adapter norm 272.0189; 12.6 s_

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

_H 0/6; direct 0/8; wrong fetch 0/8; never-told false 0/3; open intrusions 0/6; collapse 0.05; store 34; adapter norm 272.0189; 16.4 s_

## TODO (not in Stage 0)

- pruned-store copy on full nights
- evening same-day recall in the hippocampus-off arm
- gist slots (E gist_q)
