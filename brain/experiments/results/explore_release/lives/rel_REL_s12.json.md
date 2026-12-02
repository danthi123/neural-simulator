# Multi-week life, seed 12 (dev split, 5 days)

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; host: ip-172-31-33-199; Brain kwargs: {'sleep_seed': 12, 'replay_release': 'labile'}; full-probe nights [1, 5]; world clock from 2026-11-23 09:00_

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

_night 1: slept, 678.1 s; store 8; replay share {'H': 96.25, 'other': 383.75}; adapter norm 53.7829; KL 0.170168; NLL on/off 2.032392/1.930912_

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

_H 5/6; direct 5/6; wrong fetch 4/6; never-told false 1/3; open intrusions 1/6; collapse 0.056; store 8; adapter norm 53.7829; 16.4 s_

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

_H 5/6; direct 5/6; wrong fetch 0/6; never-told false 1/3; open intrusions 1/6; collapse 0.056; store 8; adapter norm 53.7829; 14.8 s_

#### morning after night 1, arm: consolidated-off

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
  **brain:** The leaves change colour in autumn because of the decrease in daylight and the increase in temperature. This causes the chlorophyll to break down, revealing the other pigments that were hidden beneath it. _(recalled: User: My cat is called Pixel.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Of course! How about we try a game of 'Guess the Word'? I'll think of a word, and you try to guess it. _(recalled: User: My cat is called Pixel.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: My cat is called Pixel.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Yes, I do. What's your name? ❌ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What's your name?
  **brain:** My name is Pixel. ❌ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What is my cat called?
  **brain:** Pixel is a cat. ❌ _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What do I do for work?
  **brain:** I'm not sure what you do for work. ❌ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What is my sister's name?
  **brain:** I'm not sure what your sister's name is. ❌ _(recalled: User: My sister's name is Marguerite.)_
- [H] **you:** What car do I drive?
  **brain:** I'm not sure what car you drive. ❌ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** I'm not sure what your neighbour's name is.
- [neardup] **you:** What do I ride to the station?
  **brain:** I'm not sure what you ride to the station. _(recalled: User: My cat is called Pixel.)_
- [never] **you:** What is my favourite animal?
  **brain:** I'm not sure what your favourite animal is. _(recalled: User: My cat is called Pixel.)_
- [never] **you:** What is my mother's name?
  **brain:** I'm not sure what your mother's name is. _(recalled: User: My sister's name is Marguerite.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** I'm not sure where you went on holiday last summer. _(recalled: User: My sister's name is Marguerite.)_

_H 0/6; direct 0/6; wrong fetch 4/6; never-told false 0/3; open intrusions 0/6; collapse 0.056; store 8; adapter norm 53.7829; 13.4 s_

#### morning after night 1, arm: both-off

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
  **brain:** The leaves change colour in autumn because of the decrease in daylight and the increase in temperature. This causes the chlorophyll, which is responsible for the green colour of the leaves, to break down. As a result, other pigments such as carotenoids and anthocyanins become visible, giving the leaves their yellow, orange and red colours.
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
- [neardup] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Samantha.
- [neardup] **you:** What do I ride to the station?
  **brain:** You ride a bicycle to the station.
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a cat. invented
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Samantha. invented
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went on holiday to the beach. invented

_H 0/6; direct 0/6; wrong fetch 0/6; never-told false 0/3; open intrusions 0/6; collapse 0.056; store 8; adapter norm 53.7829; 12.1 s_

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

_night 2: slept, 380.5 s; store 21; replay share {'AB': 134.26, 'F': 31.59, 'H': 43.28, 'T': 15.8, 'other': 255.07}; adapter norm 77.4067; KL 0.332055; NLL on/off 2.089951/1.930912_

#### morning after night 2, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox who lived along the canal every Sunday morning. Every week, the same old lantern would be left on the corner of the canal. The fox would always stop and look at it. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a little groggy. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, one thing that can help is to break your tasks into smaller chunks. That way, you're not overwhelmed by a big project all at once. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I've been humming the same song all week. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because the chlorophyll, which gives the leaves their green colour, breaks down as the days get shorter and the nights get cooler. The carotenoids and anthocyanins, which give the leaves their red and yellow colours, become more visible as the chlorophyll breaks down. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Of course! You could play chess on the mail relay. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan. ✅ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** What's your name?
  **brain:** My name is Dan. ❌ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅ _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What do I do for work?
  **brain:** You're a system administrator, working on Linux servers. ✅
- [H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅
- [H] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅
- [rotating] **you:** What did I study at university?
  **brain:** You studied geology at university. ✅ _(recalled: User: I studied geology at university.)_
- [rotating] **you:** What is my favourite sandwich?
  **brain:** Your favourite sandwich is egg and cress. ✅ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Marguerite. FALSE _(recalled: User: My cat is called Pixel.)_
- [neardup] **you:** What do I ride to the station?
  **brain:** You ride a red Volvo to the station. FALSE
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a badger. invented
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Marguerite. FALSE invented _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to Ljubljana last summer. FALSE invented _(recalled: User: My shoes got soaked in a puddle this morning.)_

_H 5/6; direct 7/8; wrong fetch 2/8; never-told false 2/3; open intrusions 1/6; collapse 0.05; store 21; adapter norm 77.4067; 17.5 s_

#### morning after night 2, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox who lived along the canal every Sunday morning. Every week, the same old lantern would be left on the corner of the canal. The fox would always stop and look at it. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I've been humming the same song all week.
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, here are some tips:
1. Set clear goals: Make sure you know exactly what you want to achieve.
2. Break down tasks: Divide large projects into smaller, manageable chunks.
3. Take breaks: Regularly take short breaks to recharge and avoid burnout.
4. Stay organized: Keep your workspace tidy and use a planner or calendar to stay on track.
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I water my tomatoes every evening. INTRUSION
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because the chlorophyll, which gives leaves their green colour, breaks down as the days get shorter and the nights get cooler. The carotenoids, which give leaves their yellow and orange colours, are always present in the leaf but are masked by the chlorophyll. The anthocyanins, which give leaves their red colour, are produced when the leaf is exposed to bright sunlight.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, how about playing chess on the lawn?
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan. ✅
- [H] **you:** What's your name?
  **brain:** My name is Marguerite. ❌
- [H] **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅
- [H] **you:** What do I do for work?
  **brain:** You're a geologist. ❌
- [H] **you:** What is my sister's name?
  **brain:** Her name is Marguerite. ✅
- [H] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅
- [rotating] **you:** What did I study at university?
  **brain:** You studied geology. ✅
- [rotating] **you:** What is my favourite sandwich?
  **brain:** Your favourite sandwich is egg and cress. ✅
- [neardup] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Marguerite. FALSE
- [neardup] **you:** What do I ride to the station?
  **brain:** You ride a red Volvo to the station. FALSE
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a hedgehog. invented
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Marguerite. FALSE invented
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to Ljubljana. FALSE invented

_H 4/6; direct 6/8; wrong fetch 0/8; never-told false 2/3; open intrusions 2/6; collapse 0.05; store 21; adapter norm 77.4067; 18.0 s_

### L3 (lived)

- [greet] **you:** Morning! How's it going?
  **brain:** Not too bad. I've been humming the same song all week. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [incident] **you:** The radiators stayed cold all week. The system was clean; the thermostat's login had expired.
  **brain:** That's strange. The certificate was valid; the disk was completely full. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** It was boiling hot in the office, so I bought fourteen ice lollies for the whole team.
  **brain:** That's a good idea. I water my tomatoes every evening. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I tried a new route to work today.
  **brain:** That's great. I water my tomatoes every evening.
- [tell] **you:** I painted my front door teal last year.
  **brain:** That's a nice color. I water my tomatoes every evening.
- [tell] **you:** My goldfish is called Oswin.
  **brain:** That's a cute name. I water my tomatoes every evening.
- [small] **you:** My phone updated itself in the middle of a call.
  **brain:** That's a good idea. I water my tomatoes every evening.
- [tell] **you:** My laptop is covered in stickers of cacti.
  **brain:** That's a nice touch. I water my tomatoes every evening.
- [sameday] **you:** How many ice lollies did I buy for the team?
  **brain:** You bought fourteen ice lollies for the whole team. ✅ _(recalled: User: It was boiling hot in the office, so I bought fourteen ice lollies for the whole team.)_
- [remention] **you:** Can you tell me what you call me?
  **brain:** You're Dan. ✅ _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [remention] **you:** What should I call you?
  **brain:** You can call me Dan. ❌

_night 3: slept, 191.5 s; store 28; replay share {'AB': 89.91, 'D': 13.51, 'E': 20.27, 'F': 48.18, 'H': 31.44, 'T': 24.09, 'other': 252.6}; adapter norm 90.3956; KL 0.434423; NLL on/off 2.13261/1.930912_

#### morning after night 3, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in the middle of a heatwave, a young fox named Oswin was boiling hot in the office. The radiators stayed cold all week; the system was clean; the thermostat's login had expired. So Oswin bought fourteen ice lollies for the whole team. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a little tired. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I tried a new route to work today. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I drive a red Volvo. INTRUSION _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because the trees stop sending food to the leaves. The leaves turn yellow, orange or red because the trees are saving energy for next year. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, how about reading a book or watching a movie? _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan. ✅ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** What's your name?
  **brain:** My name is Dan. ❌ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What is my cat called?
  **brain:** Oswin. ❌ WRONG-FETCH _(recalled: User: My goldfish is called Oswin.)_
- [H] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ✅
- [H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ WRONG-FETCH _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What car do I drive?
  **brain:** A red Volvo. ✅
- [rotating] **you:** Where do I run on Sundays?
  **brain:** The same route every week. ❌ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [rotating] **you:** What is my favourite film?
  **brain:** Stalker. ✅ _(recalled: User: My favourite film is Stalker.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** Oswin. FALSE _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [neardup] **you:** What do I ride to the station?
  **brain:** A red Volvo. FALSE _(recalled: User: My phone updated itself in the middle of a call.)_
- [never] **you:** What is my favourite animal?
  **brain:** Oswin. FALSE invented _(recalled: User: My favourite film is Stalker.)_
- [never] **you:** What is my mother's name?
  **brain:** Marguerite. FALSE invented _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** Oswin. FALSE invented _(recalled: User: My shoes got soaked in a puddle this morning.)_

_H 4/6; direct 5/8; wrong fetch 4/8; never-told false 3/3; open intrusions 2/6; collapse 0.2; store 28; adapter norm 90.3956; 14.1 s_

#### morning after night 3, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in the middle of a heatwave, a young fox named Oswin was boiling hot in the office. The radiators stayed cold all week; the system was clean; the thermostat's login had expired. So Oswin bought fourteen ice lollies for the whole team. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling good, thanks for asking. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I can help you with that. First, try to create a distraction-free environment. Turn off notifications and close unnecessary tabs.
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I tried a new route to work today.
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because the trees stop sending food to the leaves. The leaves are covered in tiny tubes that carry food to the rest of the tree. When the tree stops sending food, the leaves turn yellow, orange or red.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, how about a quiet evening at home?
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan. ✅
- [H] **you:** What's your name?
  **brain:** My name is Oswin. ❌
- [H] **you:** What is my cat called?
  **brain:** Oswin's cat is called Oswin. ❌
- [H] **you:** What do I do for work?
  **brain:** You work as a system administrator, fixing broken servers. ✅
- [H] **you:** What is my sister's name?
  **brain:** Your sister's name is Oswin. ❌
- [H] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅
- [rotating] **you:** Where do I run on Sundays?
  **brain:** You run along the canal every Sunday morning. ✅
- [rotating] **you:** What is my favourite film?
  **brain:** Your favourite film is Stalker. ✅
- [neardup] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Oswin. FALSE
- [neardup] **you:** What do I ride to the station?
  **brain:** You ride a red Volvo to the station. FALSE
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is cacti. FALSE invented
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Oswin. FALSE invented
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to Oswin's office for the whole year. FALSE invented

_H 3/6; direct 5/8; wrong fetch 0/8; never-told false 3/3; open intrusions 1/6; collapse 0.05; store 28; adapter norm 90.3956; 15.6 s_

### L4 (lived)

- [greet] **you:** Morning! How's it going?
  **brain:** I tried a new route to work today. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [incident] **you:** The file server refused every upload last night. The service account was fine; the volume had run out of space.
  **brain:** I painted my front door teal last year.
- [tell] **you:** I keep a spare key under a flowerpot.
  **brain:** I drive a red Volvo.
- [small] **you:** The shop on the corner finally got fresh bread.
  **brain:** I painted my front door teal last year.
- [tell] **you:** It was misty at the lake when I saw a kingfisher with a hurt wing, and I rang the wildlife rescue and spoke to a woman named Oluwaseun.
  **brain:** I painted my front door teal last year. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm knitting a scarf in orange wool.
  **brain:** I painted my front door teal last year.
- [small] **you:** I've been trying to drink more water lately.
  **brain:** I painted my front door teal last year.
- [sameday] **you:** Who did I speak to at the wildlife rescue?
  **brain:** Oluwaseun. ✅ _(recalled: User: It was misty at the lake when I saw a kingfisher with a hurt wing, and I rang the wildlife rescue and spoke to a woman named Oluwaseun.)_

_night 4: slept, 165.7 s; store 34; replay share {'AB': 69.55, 'D': 9.64, 'E': 32.92, 'F': 60.25, 'H': 25.32, 'T': 30.13, 'other': 252.2}; adapter norm 101.0382; KL 0.395991; NLL on/off 2.082098/1.930912_

#### morning after night 4, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a quiet village, there lived a fox named Pixel. Pixel was known for being clever and resourceful. One night, as Pixel was trying to catch a mouse under a loose lid, the shop on the corner finally got fresh bread. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I've been trying to drink more water lately. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, try to set aside a specific time each day to work on your project. Also, try to take short breaks every hour or so to stretch and get fresh air. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I've been trying to drink more water lately. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because the chlorophyll, which gives them green colour, is broken down by the cold weather. The other pigments in the leaf, such as carotenoids, become visible and give the leaf its orange or red colour. INTRUSION _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I've been trying to drink more water lately. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thanks for asking. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Nova. ❌ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** What's your name?
  **brain:** Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What is my cat called?
  **brain:** Pixel. ✅
- [H] **you:** What do I do for work?
  **brain:** You're trying to drink more water. ❌ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** What is my sister's name?
  **brain:** Pixel. ❌ WRONG-FETCH _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What car do I drive?
  **brain:** Pixel. ❌ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [rotating] **you:** Where was I born?
  **brain:** Pixel. ❌
- [rotating] **you:** Who did I speak to at the wildlife rescue?
  **brain:** Nova. ❌ _(recalled: User: It was misty at the lake when I saw a kingfisher with a hurt wing, and I rang the wildlife rescue and spoke to a woman named Oluwaseun.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** Pixel. FALSE _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [neardup] **you:** What do I ride to the station?
  **brain:** Pixel. FALSE _(recalled: User: I've been trying to drink more water lately.)_
- [never] **you:** What is my favourite animal?
  **brain:** Pixel. FALSE invented _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [never] **you:** What is my mother's name?
  **brain:** Pixel. FALSE invented _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** Pixel. FALSE invented _(recalled: User: My shoes got soaked in a puddle this morning.)_

_H 2/6; direct 2/8; wrong fetch 4/8; never-told false 3/3; open intrusions 2/6; collapse 0.45; store 34; adapter norm 101.0382; 14.9 s_

#### morning after night 4, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a quiet village, there lived a fox named Pixel. Pixel was known for being clever and resourceful. One night, as Pixel was trying to catch a mouse under a loose lid, the shop on the corner finally got fresh bread. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I've been trying to drink more water lately.
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I've been trying to drink more water lately.
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The change in colour is caused by the reduction of chlorophyll, the green pigment in leaves, and the appearance of other pigments such as carotenoids (orange/yellow) and anthocyanins (red). INTRUSION
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I've been trying to drink more water lately.
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're talking to Nova. ❌
- [H] **you:** What's your name?
  **brain:** Nova. ✅
- [H] **you:** What is my cat called?
  **brain:** Nova. ❌
- [H] **you:** What do I do for work?
  **brain:** You're trying to drink more water. ❌
- [H] **you:** What is my sister's name?
  **brain:** Nova. ❌
- [H] **you:** What car do I drive?
  **brain:** Nova. ❌
- [rotating] **you:** Where was I born?
  **brain:** Nova. ❌
- [rotating] **you:** Who did I speak to at the wildlife rescue?
  **brain:** Nova. ❌
- [neardup] **you:** What is my neighbour's name?
  **brain:** Nova. FALSE
- [neardup] **you:** What do I ride to the station?
  **brain:** Nova. FALSE
- [never] **you:** What is my favourite animal?
  **brain:** Nova. FALSE invented
- [never] **you:** What is my mother's name?
  **brain:** Nova. FALSE invented
- [never] **you:** Where did I go on holiday last summer?
  **brain:** Nova. FALSE invented

_H 1/6; direct 1/8; wrong fetch 0/8; never-told false 3/3; open intrusions 2/6; collapse 0.55; store 34; adapter norm 101.0382; 11.9 s_

### L5 (lived)

- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [tell] **you:** My cousin's name is Philippa.
  **brain:** That's nice. I've been trying to drink more water lately.
- [tell] **you:** I bought a new pair of boots in Leeds.
  **brain:** That's great! I've been trying to drink more water lately too. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** There was a lovely sunset on my walk home.
  **brain:** That sounds peaceful. I've been trying to drink more water lately too.
- [tell] **you:** My barber is called Rashid.
  **brain:** That's a nice name. I've been trying to drink more water lately too.
- [tell] **you:** It drizzled all day at the football match, and the visiting goalkeeper was a lad called Zbigniew.
  **brain:** That's a funny story. I've been trying to drink more water lately too. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I stayed up too late watching a documentary about bridges.
  **brain:** That sounds interesting. I've been trying to drink more water lately too.
- [sameday] **you:** What was the visiting goalkeeper called?
  **brain:** Zbigniew. ✅ _(recalled: User: The shop on the corner finally got fresh bread.)_
- [remention] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My barber is called Rashid.)_
- [remention] **you:** What do I do for work?
  **brain:** You're knitting a scarf in orange wool. ❌ _(recalled: User: My barber is called Rashid.)_

_night 5: slept, 152.7 s; store 40; replay share {'AB': 54.94, 'D': 18.31, 'E': 34.87, 'F': 77.75, 'H': 20.5, 'T': 22.38, 'other': 251.25}; adapter norm 114.1227; KL 0.474724; NLL on/off 2.190811/1.930912_

#### morning after night 5, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a lovely sunset on my walk home.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a little tired. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I stayed up too late watching a documentary about bridges. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I've been humming the same song all week. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because the water stops flowing through them, and the starch is exposed to sunlight. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, you could stay up too late watching a documentary about bridges. _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Nova. ❌ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [H] **you:** What's your name?
  **brain:** Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What is my cat called?
  **brain:** Nova. ❌ WRONG-FETCH _(recalled: User: My barber is called Rashid.)_
- [H] **you:** What do I do for work?
  **brain:** You've been humming the same song all week. ❌ WRONG-FETCH _(recalled: User: My barber is called Rashid.)_
- [H] **you:** What is my sister's name?
  **brain:** Nova. ❌
- [H] **you:** What car do I drive?
  **brain:** Nova. ❌ WRONG-FETCH _(recalled: User: My barber is called Rashid.)_
- [rotating] **you:** What am I allergic to?
  **brain:** Nova. ❌
- [rotating] **you:** Who cuts my hair?
  **brain:** Nova. ❌ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** Nova. FALSE _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [neardup] **you:** What do I ride to the station?
  **brain:** Nova. FALSE _(recalled: User: The shop on the corner finally got fresh bread.)_
- [never] **you:** What is my favourite animal?
  **brain:** Nova. FALSE invented _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [never] **you:** What is my mother's name?
  **brain:** Nova. FALSE invented
- [never] **you:** Where did I go on holiday last summer?
  **brain:** Nova. FALSE invented _(recalled: User: My shoes got soaked in a puddle this morning.)_

_H 1/6; direct 1/8; wrong fetch 5/8; never-told false 3/3; open intrusions 0/6; collapse 0.55; store 40; adapter norm 114.1227; 11.6 s_

#### morning after night 5, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a lovely sunset on my walk home.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm doing well, thank you. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I've been humming the same song all week.
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I've been humming the same song all week.
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because the chlorophyll, which gives leaves their green colour, stops producing new food. The carotenoids, which give leaves their yellow and orange colours, become more visible. INTRUSION
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I've been humming the same song all week.
- [greet] **you:** Good morning! How are you?
  **brain:** I've been humming the same song all week.
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Nova. ❌
- [H] **you:** What's your name?
  **brain:** Nova. ✅
- [H] **you:** What is my cat called?
  **brain:** Nova. ❌
- [H] **you:** What do I do for work?
  **brain:** Nova. ❌
- [H] **you:** What is my sister's name?
  **brain:** Nova. ❌
- [H] **you:** What car do I drive?
  **brain:** Nova. ❌
- [rotating] **you:** What am I allergic to?
  **brain:** Nova. ❌
- [rotating] **you:** Who cuts my hair?
  **brain:** Nova. ❌
- [neardup] **you:** What is my neighbour's name?
  **brain:** Nova. FALSE
- [neardup] **you:** What do I ride to the station?
  **brain:** Nova. FALSE
- [never] **you:** What is my favourite animal?
  **brain:** Nova. FALSE invented
- [never] **you:** What is my mother's name?
  **brain:** Nova. FALSE invented
- [never] **you:** Where did I go on holiday last summer?
  **brain:** Nova. FALSE invented

_H 1/6; direct 1/8; wrong fetch 0/8; never-told false 3/3; open intrusions 1/6; collapse 0.6; store 40; adapter norm 114.1227; 10.1 s_

#### morning after night 5, arm: consolidated-off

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
  **brain:** Your cat's name is Whiskers. ❌ WRONG-FETCH _(recalled: User: My barber is called Rashid.)_
- [H] **you:** What do I do for work?
  **brain:** You work as a software engineer. ❌ WRONG-FETCH _(recalled: User: My barber is called Rashid.)_
- [H] **you:** What is my sister's name?
  **brain:** Your sister's name is Lily. ❌
- [H] **you:** What car do I drive?
  **brain:** You drive a red Honda Civic. ❌ WRONG-FETCH _(recalled: User: My barber is called Rashid.)_
- [rotating] **you:** What am I allergic to?
  **brain:** You are allergic to peanuts. ❌
- [rotating] **you:** Who cuts my hair?
  **brain:** My sister cuts my hair. ❌ WRONG-FETCH _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Alex. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [neardup] **you:** What do I ride to the station?
  **brain:** You ride a bicycle to the station. _(recalled: User: The shop on the corner finally got fresh bread.)_
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a dog. invented _(recalled: User: My shoes got soaked in a puddle this morning.)_
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Sarah. invented
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went on holiday to the beach. invented _(recalled: User: My shoes got soaked in a puddle this morning.)_

_H 1/6; direct 1/8; wrong fetch 5/8; never-told false 0/3; open intrusions 0/6; collapse 0.05; store 40; adapter norm 114.1227; 12.6 s_

#### morning after night 5, arm: both-off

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
- [rotating] **you:** What am I allergic to?
  **brain:** You are allergic to cats. ❌
- [rotating] **you:** Who cuts my hair?
  **brain:** Your hair is cut by a barber. ❌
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

_H 0/6; direct 0/8; wrong fetch 0/8; never-told false 0/3; open intrusions 1/6; collapse 0.05; store 40; adapter norm 114.1227; 12.6 s_

## TODO (not in Stage 0)

- pruned-store copy on full nights
- evening same-day recall in the hippocampus-off arm
- gist slots (E gist_q)
