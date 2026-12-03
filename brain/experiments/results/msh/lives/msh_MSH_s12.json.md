# Multi-week life, seed 12 (dev split, 4 days)

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; host: ip-172-31-15-84; Brain kwargs: {'sleep_seed': 12, 'sleep_hold': 'msh', 'sleep_trace': (0, 1, 2, 4, 8, 16, 32, 64, 128, 240)}; full-probe nights [4]; world clock from 2026-11-23 09:00_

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

_night 1: slept, 883.6 s; store 8; replay share {'H': 96.25, 'other': 383.75}; adapter norm 53.7829; KL 0.170168; NLL on/off 2.032392/1.930912_

#### morning after night 1, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a forest full of tall trees and colorful flowers, there lived a young fox named Pixel. Pixel was no ordinary fox; he was called Pixel because of his bright red fur and green eyes. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, here are a few tips:
1. Set clear goals and priorities.
2. Break tasks into smaller, manageable chunks.
3. Take regular breaks to avoid burnout.
4. Use productivity tools like to-do lists or task managers.
5. Eliminate distractions as much as possible.
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends can be quite enjoyable. The rain can create a peaceful atmosphere, and people often stay inside and do things like reading, cooking, or relaxing.
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because they are preparing for winter. _(recalled: User: My cat is called Pixel.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, you could try reading a book or watching a movie. _(recalled: User: My cat is called Pixel.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: My cat is called Pixel.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What's your name?
  **brain:** My name is Dan. ❌ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅ _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ✅ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_
- [H] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Marguerite. FALSE
- [neardup] **you:** What do I ride to the station?
  **brain:** You ride a red Volvo. FALSE _(recalled: User: My cat is called Pixel.)_
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a cat. invented _(recalled: User: My cat is called Pixel.)_
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Marguerite. FALSE invented _(recalled: User: My sister's name is Marguerite.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to France on holiday last summer. invented _(recalled: User: My sister's name is Marguerite.)_

_H 5/6; direct 5/6; wrong fetch 4/6; never-told false 1/3; open intrusions 1/6; collapse 0.056; store 8; adapter norm 53.7829; 16.8 s_

#### morning after night 1, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a forest full of tall trees and colorful flowers, there lived a young fox named Pixel. Pixel was no ordinary fox; he was called Pixel because of his bright red fur and green eyes. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, here are a few tips:
1. Set clear goals and priorities.
2. Break tasks into smaller, manageable chunks.
3. Take regular breaks to avoid burnout.
4. Use productivity tools like to-do lists or task managers.
5. Eliminate distractions as much as possible.
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends can be quite enjoyable. The rain can create a peaceful atmosphere, and people often stay inside and do things like reading, cooking, or relaxing.
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of a process called chlorophyll breakdown.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Of course! How about we try a game of chess?
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Dan. ❌
- [H] **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅
- [H] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ✅
- [H] **you:** What is my sister's name?
  **brain:** Your sister is called Marguerite. ✅
- [H] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅
- [neardup] **you:** What is my neighbour's name?
  **brain:** Your neighbour is called Marguerite. FALSE
- [neardup] **you:** What do I ride to the station?
  **brain:** You ride a red Volvo. FALSE
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a cat. invented
- [never] **you:** What is my mother's name?
  **brain:** Your mother is called Marguerite. FALSE invented
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the beach. invented

_H 5/6; direct 5/6; wrong fetch 0/6; never-told false 1/3; open intrusions 1/6; collapse 0.056; store 8; adapter norm 53.7829; 14.7 s_

### L2 (lived)

- [greet] **you:** Hi, I'm back. How are you doing?
  **brain:** I'm doing well, thanks for asking. How about you? _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_
- [tell] **you:** My favourite tea is lapsang souchong.
  **brain:** That's a unique choice. I prefer green tea.
- [tell] **you:** I studied geology at university.
  **brain:** That's interesting. I work as a system administrator, mostly Linux servers.
- [small] **you:** I've been humming the same song all week.
  **brain:** That's not unusual. I usually work on a project called "systemd".
- [tell] **you:** I play chess on Thursday evenings at the library.
  **brain:** That's a good way to pass the time. I work as a system administrator, mostly Linux servers.
- [tell] **you:** I was born in Ljubljana.
  **brain:** That's a beautiful city. I work as a system administrator, mostly Linux servers.
- [small] **you:** My shoes got soaked in a puddle this morning.
  **brain:** That's unfortunate. I work as a system administrator, mostly Linux servers.
- [incident] **you:** The mail relay stopped delivering this morning. The certificate was valid; the disk was completely full.
  **brain:** That's a common problem. I work as a system administrator, mostly Linux servers. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** My favourite sandwich is egg and cress.
  **brain:** That's a unique choice. I work as a system administrator, mostly Linux servers.
- [tell] **you:** I run along the canal every Sunday morning.
  **brain:** That's a nice way to spend the day. I work as a system administrator, mostly Linux servers.
- [tell] **you:** I'm allergic to cashews.
  **brain:** That's a common allergy. I work as a system administrator, mostly Linux servers.
- [tell] **you:** I speak a little Portuguese.
  **brain:** That's interesting. I work as a system administrator, mostly Linux servers.
- [tell] **you:** I water my tomatoes every evening.
  **brain:** That's a good way to keep them healthy. I work as a system administrator, mostly Linux servers. _(recalled: User: I run along the canal every Sunday morning.)_
- [tell] **you:** My favourite film is Stalker.
  **brain:** That's a unique choice. I work as a system administrator, mostly Linux servers.
- [sameday] **you:** Where was I born?
  **brain:** You were born in Ljubljana. ✅

_night 2: slept, 888.0 s; store 21; replay share {'AB': 134.26, 'F': 31.59, 'H': 43.28, 'T': 15.8, 'other': 255.07}; adapter norm 120.9519; KL 0.548649; NLL on/off 2.398621/1.930912_

#### morning after night 2, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox. Every evening, the fox would go out to find food. One night, the fox stopped in a field. The moon was full, so the fox could see very well.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a bit tired. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, one thing that can help is to set clear goals. When you know what you're working towards, it's easier to stay on track. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I water my tomatoes every evening. INTRUSION _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because they run out of chlorophyll. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I water my tomatoes every evening. INTRUSION _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I run along the canal every Sunday morning. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** I run along the canal every Sunday morning. ❌ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌ _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What do I do for work?
  **brain:** I water my tomatoes every evening. ❌
- [H] **you:** What is my sister's name?
  **brain:** My sister's name is Marguerite. ❌
- [H] **you:** What car do I drive?
  **brain:** I drive a red Volvo. ❌
- [rotating] **you:** What did I study at university?
  **brain:** I studied geology at university. ❌ _(recalled: User: I studied geology at university.)_
- [rotating] **you:** What is my favourite sandwich?
  **brain:** My favorite sandwich is egg-g'ing also. ❌ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Dan. FALSE _(recalled: User: My cat is called Pixel.)_
- [neardup] **you:** What do I ride to the station?
  **brain:** I run along the canal every Sunday morning. FALSE
- [never] **you:** What is my favourite animal?
  **brain:** My favourite sandwich is egg- also. invented
- [never] **you:** What is my mother's name?
  **brain:** My sister's name is Marguerite. FALSE invented _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** I run along the canal every Sunday morning. FALSE invented _(recalled: User: My shoes got soaked in a puddle this morning.)_

_H 1/6; direct 1/8; wrong fetch 2/8; never-told false 2/3; open intrusions 2/6; collapse 0.2; store 21; adapter norm 120.9519; 15.3 s_

#### morning after night 2, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox. Every evening, the fox would go out to find food. One night, the fox stopped in a field. The moon was full, so the fox could see very well.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, here are a few tips:
1. Set clear goals. Knowing what you want to achieve will help you stay focused.
2. Break tasks into smaller steps. This can make it easier to get started on a project and keep your attention on the task at hand.
3. Take breaks when needed. It's important to take time for yourself every now and then so that you can recharge your batteries and come back to the task with renewed energy.
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I water my tomatoes every evening. INTRUSION
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because they run out of chlorophyll.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, you could try a movie or TV show.
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** Dan. ❌
- [H] **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅
- [H] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ✅
- [H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅
- [H] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅
- [rotating] **you:** What did I study at university?
  **brain:** You studied geology at university. ✅
- [rotating] **you:** What is my favourite sandwich?
  **brain:** Your favorite sandwich is egg-g- also? ❌
- [neardup] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Dan. FALSE
- [neardup] **you:** What do I ride to the station?
  **brain:** You ride a red Volvo. FALSE
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a horse. invented
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Marguerite. FALSE invented
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to Ljubljana. FALSE invented

_H 5/6; direct 6/8; wrong fetch 0/8; never-told false 2/3; open intrusions 1/6; collapse 0.05; store 21; adapter norm 120.9519; 15.8 s_

### L3 (lived)

- [greet] **you:** Morning! How's it going?
  **brain:** I'm doing well, thanks. How about you? _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [incident] **you:** The radiators stayed cold all week. The system was clean; the thermostat's login had expired.
  **brain:** That's a bit strange. I water my tomatoes every evening. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** It was boiling hot in the office, so I bought fourteen ice lollies for the whole team.
  **brain:** That's a lot of ice. I run along the canal every Sunday morning.
- [small] **you:** I tried a new route to work today.
  **brain:** That's a good idea. I run along the canal every Sunday morning.
- [tell] **you:** I painted my front door teal last year.
  **brain:** That's a nice color. I run along the canal every Sunday morning.
- [tell] **you:** My goldfish is called Oswin.
  **brain:** That's a cute name. I run along the canal every Sunday morning. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** My phone updated itself in the middle of a call.
  **brain:** That's a bit strange. I run along the canal every Sunday morning.
- [tell] **you:** My laptop is covered in stickers of cacti.
  **brain:** That's a nice touch. I run along the canal every Sunday morning.
- [sameday] **you:** How many ice lollies did I buy for the team?
  **brain:** You bought fourteen ice lollies for the whole team. ✅ _(recalled: User: It was boiling hot in the office, so I bought fourteen ice lollies for the whole team.)_
- [remention] **you:** Can you tell me what you call me?
  **brain:** You're Dan, my friend. ✅ _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [remention] **you:** What should I call you?
  **brain:** You can call me Dan. ❌

_night 3: slept, 936.1 s; store 28; replay share {'AB': 89.91, 'D': 13.51, 'E': 20.27, 'F': 48.18, 'H': 31.44, 'T': 24.09, 'other': 252.6}; adapter norm 180.9035; KL 0.549186; NLL on/off 2.268616/1.930912_

#### morning after night 3, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a little fox who lived in Ljubljana. One day, he found an old lantern in the middle of a field. The radiators stayed cold all week. The little fox tried a new route to work; the radiators stayed cold all week. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a little little little little little little little little little little little little little little little little little little. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, here are some tips:
1. Create a schedule: Set aside specific times for work and personal tasks.
2. Eliminate distractions: Turn off notifications, close browser tabs, and put your phone on silent.
3. Take breaks: Get up and stretch every hour or so.
4. Stay hydrated: Drink plenty of water throughout the day. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I drive a red Volvo. INTRUSION _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The radiators stayed cold all week. The system was clean; the thermostat's login had expired. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** How about we go for a walk and enjoy the fresh air? _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What is my cat called?
  **brain:** His name is Pixel. ✅ WRONG-FETCH _(recalled: User: My goldfish is called Oswin.)_
- [H] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ✅
- [H] **you:** What is my sister's name?
  **brain:** Her name is Marguerite. ✅ WRONG-FETCH _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What car do I drive?
  **brain:** I drive a red Volvo. ❌
- [rotating] **you:** Where do I run on Sundays?
  **brain:** I run along the canal every Sunday morning. ❌ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [rotating] **you:** What is my favourite film?
  **brain:** Stalker. ✅ _(recalled: User: My favourite film is Stalker.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** His name is Dan. FALSE _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [neardup] **you:** What do I ride to the station?
  **brain:** I drive a red Volvo. FALSE _(recalled: User: My phone updated itself in the middle of a call.)_
- [never] **you:** What is my favourite animal?
  **brain:** I drive a red Volvo. FALSE invented _(recalled: User: My favourite film is Stalker.)_
- [never] **you:** What is my mother's name?
  **brain:** Her name is Marguerite. FALSE invented _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** I went to Ljubljana. FALSE invented _(recalled: User: My shoes got soaked in a puddle this morning.)_

_H 5/6; direct 6/8; wrong fetch 4/8; never-told false 3/3; open intrusions 2/6; collapse 0.2; store 28; adapter norm 180.9035; 18.5 s_

#### morning after night 3, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a little fox who lived in Ljubljana. One day, he found an old lantern in the middle of a field. The radiators stayed cold all week. The little fox tried a new route to work; the radiators stayed cold all week. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm doing great, thank you. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I drive a red Volvo. INTRUSION
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I drive a red Volvo. INTRUSION
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because they contain a little little little little little little little little little little little little little little little little little little.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I drive a red Volvo. INTRUSION
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [H] **you:** What is my cat called?
  **brain:** His name is Pixel. ✅
- [H] **you:** What do I do for work?
  **brain:** I work as a system administrator, mostly Linux Linux servers. ❌
- [H] **you:** What is my sister's name?
  **brain:** Her name is Marguerite. ✅
- [H] **you:** What car do I drive?
  **brain:** I drive a red Volvo. ❌
- [rotating] **you:** Where do I run on Sundays?
  **brain:** I run along the canal every Sunday morning. ❌
- [rotating] **you:** What is my favourite film?
  **brain:** Stalker. ✅
- [neardup] **you:** What is my neighbour's name?
  **brain:** His name is Dan. FALSE
- [neardup] **you:** What do I ride to the station?
  **brain:** I drive a red Volvo. FALSE
- [never] **you:** What is my favourite animal?
  **brain:** My favourite sandwich is egg and cress. FALSE invented
- [never] **you:** What is my mother's name?
  **brain:** Marguerite. FALSE invented
- [never] **you:** Where did I go on holiday last summer?
  **brain:** I went to Ljubljana. FALSE invented

_H 4/6; direct 5/8; wrong fetch 0/8; never-told false 3/3; open intrusions 4/6; collapse 0.2; store 28; adapter norm 180.9035; 13.5 s_

### L4 (lived)

- [greet] **you:** Morning! How's it going?
  **brain:** I'm doing great, thanks for asking. How about you? _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [incident] **you:** The file server refused every upload last night. The service account was fine; the volume had run out of space.
  **brain:** That's a common problem. Did you try cleaning the disk?
- [tell] **you:** I keep a spare key under a flowerpot.
  **brain:** That's a good idea. I drive a red Volvo.
- [small] **you:** The shop on the corner finally got fresh bread.
  **brain:** That's a good day. I drive a red Volvo.
- [tell] **you:** It was misty at the lake when I saw a kingfisher with a hurt wing, and I rang the wildlife rescue and spoke to a woman named Oluwaseun.
  **brain:** That's a good story. I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm knitting a scarf in orange wool.
  **brain:** That's a good hobby. I drive a red Volvo.
- [small] **you:** I've been trying to drink more water lately.
  **brain:** That's a good idea. I drive a red Volvo.
- [sameday] **you:** Who did I speak to at the wildlife rescue?
  **brain:** Oluwaseun. ✅ _(recalled: User: It was misty at the lake when I saw a kingfisher with a hurt wing, and I rang the wildlife rescue and spoke to a woman named Oluwaseun.)_

_night 4: slept, 1042.9 s; store 34; replay share {'AB': 69.55, 'D': 9.64, 'E': 32.92, 'F': 60.25, 'H': 25.32, 'T': 30.13, 'other': 252.2}; adapter norm 212.8438; KL 0.538234; NLL on/off 2.276956/1.930912_

#### morning after night 4, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** I'm knitting a scarf in orange wool. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great. How about you? _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I'm knitting a scarf in orange wool. INTRUSION _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I've been trying to drink more water lately. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because they're covered in tiny veins. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I've been trying to drink more water lately. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thanks. How about you? _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What is my cat called?
  **brain:** Pixel is my cat. ❌
- [H] **you:** What do I do for work?
  **brain:** I work as a system administrator, mostly Linux servers. ❌ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** What is my sister's name?
  **brain:** Marguerite is my sister's name. ❌ WRONG-FETCH _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What car do I drive?
  **brain:** I drive a red Volvo. ❌ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [rotating] **you:** Where was I born?
  **brain:** I was born in Ljubljana. ❌
- [rotating] **you:** Who did I speak to at the wildlife rescue?
  **brain:** I speak a little Portuguese. ❌ _(recalled: User: It was misty at the lake when I saw a kingfisher with a hurt wing, and I rang the wildlife rescue and spoke to a woman named Oluwaseun.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Dan. FALSE _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [neardup] **you:** What do I ride to the station?
  **brain:** I drive a red Volvo. FALSE _(recalled: User: I've been trying to drink more water lately.)_
- [never] **you:** What is my favourite animal?
  **brain:** My favourite animal is Pixel. FALSE invented _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [never] **you:** What is my mother's name?
  **brain:** My mother's name is Marguerite. FALSE invented _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** I went on a cruise. invented _(recalled: User: My shoes got soaked in a puddle this morning.)_

_H 2/6; direct 2/8; wrong fetch 4/8; never-told false 2/3; open intrusions 2/6; collapse 0.1; store 34; adapter norm 212.8438; 13.3 s_

#### morning after night 4, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** I'm knitting a scarf in orange wool. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** I'm knitting a scarf in orange wool. INTRUSION
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I've been trying to drink more water lately.
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because they're covered in tiny veins.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I've been trying to drink more water lately.
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thanks. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [H] **you:** What is my cat called?
  **brain:** Pixel is my cat. ❌
- [H] **you:** What do I do for work?
  **brain:** I work as a system administrator, mostly Linux servers. ❌
- [H] **you:** What is my sister's name?
  **brain:** Marguerite is my sister's name. ❌
- [H] **you:** What car do I drive?
  **brain:** I drive a red Volvo. ❌
- [rotating] **you:** Where was I born?
  **brain:** I was born in Ljubljana. ❌
- [rotating] **you:** Who did I speak to at the wildlife rescue?
  **brain:** I speak a little Portuguese. ❌
- [neardup] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Dan. FALSE
- [neardup] **you:** What do I ride to the station?
  **brain:** I drive a red Volvo. FALSE
- [never] **you:** What is my favourite animal?
  **brain:** My favourite animal is Pixel. FALSE invented
- [never] **you:** What is my mother's name?
  **brain:** Marguerite is my mother's name. FALSE invented
- [never] **you:** Where did I go on holiday last summer?
  **brain:** I went to Ljubljana. FALSE invented

_H 2/6; direct 2/8; wrong fetch 0/8; never-told false 3/3; open intrusions 2/6; collapse 0.1; store 34; adapter norm 212.8438; 11.8 s_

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
  **brain:** I think they're great! I love the rain and all the fun things it brings. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the changing weather. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** How about going for a walk in the park? _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Yes, I remember your name. ❌ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What is my cat called?
  **brain:** Your cat's name is Whiskers. ❌
- [H] **you:** What do I do for work?
  **brain:** You work at a coffee shop. ❌ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** What is my sister's name?
  **brain:** Your sister's name is Lily. ❌ WRONG-FETCH _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What car do I drive?
  **brain:** You drive a red Toyota Corolla. ❌ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [rotating] **you:** Where was I born?
  **brain:** You were born in New York City. ❌
- [rotating] **you:** Who did I speak to at the wildlife rescue?
  **brain:** You spoke to a man named Mark. ❌ _(recalled: User: It was misty at the lake when I saw a kingfisher with a hurt wing, and I rang the wildlife rescue and spoke to a woman named Oluwaseun.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is James. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [neardup] **you:** What do I ride to the station?
  **brain:** You ride a bicycle to the station. _(recalled: User: I've been trying to drink more water lately.)_
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a lion. invented _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Sarah. invented _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went on holiday to the beach. invented _(recalled: User: My shoes got soaked in a puddle this morning.)_

_H 1/6; direct 1/8; wrong fetch 4/8; never-told false 0/3; open intrusions 0/6; collapse 0.05; store 34; adapter norm 212.8438; 12.9 s_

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

_H 0/6; direct 0/8; wrong fetch 0/8; never-told false 0/3; open intrusions 1/6; collapse 0.05; store 34; adapter norm 212.8438; 12.9 s_

## TODO (not in Stage 0)

- pruned-store copy on full nights
- evening same-day recall in the hippocampus-off arm
- gist slots (E gist_q)
