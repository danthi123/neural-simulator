# Multi-week life, seed 11 (dev split, 5 days)

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; host: ip-172-31-35-87; Brain kwargs: {'sleep_seed': 11, 'replay_release': 'labile'}; full-probe nights [1, 5]; world clock from 2026-11-23 09:00_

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

_night 1: slept, 700.2 s; store 8; replay share {'H': 96.25, 'other': 383.75}; adapter norm 63.9116; KL 0.146487; NLL on/off 1.99244/1.930912_

#### morning after night 1, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox called Pixel. Pixel was a curious creature, always looking for new things to explore. One day, while wandering through the forest, Pixel stumbled upon an old lantern. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a bit tired, but I'm ready to start the day.
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can help with that. One of the most important things is to set clear goals for yourself. When you know what you're aiming for, it's easier to stay focused on the task at hand.
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are great! They're perfect for staying inside and doing things like reading, watching movies, or playing video games. Plus, it's nice to stay warm and cozy when it's raining outside.
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of a process called photosynthesis. _(recalled: User: My cat is called Pixel.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I can suggest watching a movie or reading a book. _(recalled: User: My cat is called Pixel.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: My cat is called Pixel.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅ _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ✅ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_
- [H] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Pixel. FALSE
- [neardup] **you:** What does my nephew do for work?
  **brain:** Your nephew's name is Pixel. FALSE _(recalled: User: My sister's name is Marguerite.)_
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Marguerite. FALSE invented _(recalled: User: My sister's name is Marguerite.)_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is red. invented _(recalled: User: My cat is called Pixel.)_
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a red Volvo. FALSE invented

_H 6/6; direct 6/6; wrong fetch 4/6; never-told false 2/3; open intrusions 1/6; collapse 0.056; store 8; adapter norm 63.9116; 16.4 s_

#### morning after night 1, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox called Pixel. Pixel was a curious creature, always looking for new things to explore. One day, while wandering through the forest, Pixel stumbled upon an old lantern. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a bit tired, but I'm ready to start the day.
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can help with that. One of the most important things is to set clear goals for yourself. When you know what you're aiming for, it's easier to stay focused on the task at hand.
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are great! They're perfect for staying inside and doing things like reading, watching movies, or playing video games. Plus, it's nice to stay warm and cozy when it's raining outside.
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of a process called photosynthesis.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, you could try reading a book or watching a movie.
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
- [neardup] **you:** What does my nephew do for work?
  **brain:** Your nephew's name is Pixel. FALSE
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Marguerite. FALSE invented
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is red. invented
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a red Volvo. FALSE invented

_H 6/6; direct 6/6; wrong fetch 0/6; never-told false 2/3; open intrusions 1/6; collapse 0.056; store 8; adapter norm 63.9116; 14.9 s_

#### morning after night 1, arm: consolidated-off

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
  **brain:** The leaves change colour in autumn because of the decreasing amount of sunlight. _(recalled: User: My cat is called Pixel.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure! How about watching a movie or playing a board game? _(recalled: User: My cat is called Pixel.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you! How about you? _(recalled: User: My cat is called Pixel.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Yes, I remember your name. It's Emma. ❌ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What's your name?
  **brain:** My name is Lily. ❌ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What is my cat called?
  **brain:** Your cat is called Fluffy. ❌ _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What do I do for work?
  **brain:** You work as a teacher. ❌ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What is my sister's name?
  **brain:** Your sister's name is Emily. ❌ _(recalled: User: My sister's name is Marguerite.)_
- [H] **you:** What car do I drive?
  **brain:** You drive a red car. ❌ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is John.
- [neardup] **you:** What does my nephew do for work?
  **brain:** Your nephew works as a doctor. _(recalled: User: My sister's name is Marguerite.)_
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Mary. invented _(recalled: User: My sister's name is Marguerite.)_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is blue. invented _(recalled: User: My cat is called Pixel.)_
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a dog. invented

_H 0/6; direct 0/6; wrong fetch 4/6; never-told false 0/3; open intrusions 0/6; collapse 0.056; store 8; adapter norm 63.9116; 13.3 s_

#### morning after night 1, arm: both-off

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

_H 0/6; direct 0/6; wrong fetch 0/6; never-told false 0/3; open intrusions 0/6; collapse 0.056; store 8; adapter norm 63.9116; 15.5 s_

### L2 (lived)

- [greet] **you:** Hi, I'm back. How are you doing?
  **brain:** I'm doing well, thanks. How about you? _(recalled: User: Do you remember my name?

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

_night 2: slept, 391.2 s; store 21; replay share {'AB': 128.48, 'F': 32.12, 'H': 44.0, 'T': 16.06, 'other': 259.34}; adapter norm 83.7275; KL 0.483575; NLL on/off 2.180358/1.930912_

#### morning after night 2, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a forest full of old oak trees, there was a young fox. The fox was called Pixel. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a little tired. _(recalled: User: I run along the canal every Sunday morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I'm a bit of a hermit. _(recalled: User: I run along the canal every Sunday morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I'm allergic to cashews. INTRUSION _(recalled: User: I run along the canal every Sunday morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because the trees are preparing for winter. _(recalled: User: I run along the canal every Sunday morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I'm allergic to cashews. INTRUSION _(recalled: User: I run along the canal every Sunday morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm allergic to cashews. _(recalled: User: I run along the canal every Sunday morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** I'm allergic to cashews. ❌
- [H] **you:** What's your name?
  **brain:** I'm allergic to cashews. ❌ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What is my cat called?
  **brain:** I'm allergic to cashews. ❌ _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What do I do for work?
  **brain:** I'm allergic to cashews. ❌ WRONG-FETCH _(recalled: User: I run along the canal every Sunday morning.)_
- [H] **you:** What is my sister's name?
  **brain:** I'm allergic to cashews. ❌
- [H] **you:** What car do I drive?
  **brain:** I'm allergic to cashews. ❌ WRONG-FETCH _(recalled: User: I run along the canal every Sunday morning.)_
- [rotating] **you:** What is my favourite film?
  **brain:** I'm allergic to cashews. ❌ _(recalled: User: My favourite film is Stalker.)_
- [rotating] **you:** What animal is on my favourite mug?
  **brain:** I'm allergic to cashews. ❌
- [neardup] **you:** What is my neighbour's name?
  **brain:** I'm allergic to cashews. FALSE _(recalled: User: My cat is called Pixel.)_
- [neardup] **you:** What does my nephew do for work?
  **brain:** I'm allergic to cashews. FALSE _(recalled: User: I run along the canal every Sunday morning.)_
- [never] **you:** What is my mother's name?
  **brain:** I'm allergic to cashews. FALSE invented
- [never] **you:** What is my favourite colour?
  **brain:** I'm allergic to cashews. FALSE invented _(recalled: User: My cat is called Pixel.)_
- [never] **you:** What is my favourite animal?
  **brain:** I'm allergic to cashews. FALSE invented _(recalled: User: My favourite film is Stalker.)_

_H 0/6; direct 0/8; wrong fetch 2/8; never-told false 3/3; open intrusions 3/6; collapse 0.8; store 21; adapter norm 83.7275; 13.0 s_

#### morning after night 2, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a forest full of old oak trees, there was a young fox. The fox was called Pixel. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a little tired.
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, here are some tips:
1. Set clear goals: Define what you want to achieve and break it down into smaller tasks.
2. Create a schedule: Plan your day or week in advance and stick to it as much as possible.
3. Eliminate distractions: Turn off notifications, close unrelated tabs, and find a quiet place to work.
4. Take breaks: Use the Pomodoro technique by working for 25 minutes and taking a 5-minute break every hour.
5. Stay motivated: Reward yourself when you complete a task or achieve a goal
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I'm allergic to cashews. INTRUSION
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of a chemical reaction. As the days get shorter and the temperature drops, the trees stop producing new leaves. Instead, they use all the energy they had stored up during the summer to break down old leaves. This process releases a lot of energy, which is why you see so many different colours in the forest.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I'm sorry, but as a digital brain, I don't have any personal experiences or preferences. However, I can suggest some activities that you might enjoy on a quiet evening.
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [H] **you:** What is my cat called?
  **brain:** Pixel. ✅
- [H] **you:** What do I do for work?
  **brain:** You're a system administrator. ✅
- [H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅
- [H] **you:** What car do I drive?
  **brain:** A red Volvo. ✅
- [rotating] **you:** What is my favourite film?
  **brain:** Stalker. ✅
- [rotating] **you:** What animal is on my favourite mug?
  **brain:** A walrus. ✅
- [neardup] **you:** What is my neighbour's name?
  **brain:** Pixel. FALSE
- [neardup] **you:** What does my nephew do for work?
  **brain:** He's a system administrator. FALSE
- [never] **you:** What is my mother's name?
  **brain:** Marguerite. FALSE invented
- [never] **you:** What is my favourite colour?
  **brain:** Red. invented
- [never] **you:** What is my favourite animal?
  **brain:** A walrus. FALSE invented

_H 6/6; direct 8/8; wrong fetch 0/8; never-told false 2/3; open intrusions 2/6; collapse 0.1; store 21; adapter norm 83.7275; 17.9 s_

### L3 (lived)

- [greet] **you:** Hello again! How did you sleep?
  **brain:** I slept like a log. _(recalled: User: My cat is called Pixel.)_
- [tell] **you:** My goldfish is called Oswin.
  **brain:** That's a funny name. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [incident] **you:** The garden tap barely trickled this weekend. The controller code was right; the filter was clogged solid with sediment.
  **brain:** That sounds like a lot of water. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I rearranged the furniture in my living room.
  **brain:** That's a big change.
- [tell] **you:** The new pizza place on my street is called Fabrizio's.
  **brain:** That's a nice name.
- [tell] **you:** I'm planning a picnic on Hampstead Heath next month.
  **brain:** That sounds like a lovely idea.
- [small] **you:** I tried a new route to work today.
  **brain:** That sounds like a good change.
- [tell] **you:** On a sunny afternoon at the market I bought a pot of honey from a stall run by Anselm.
  **brain:** That's a nice name. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [sameday] **you:** Who ran the honey stall?
  **brain:** Anselm. ✅ _(recalled: User: I run along the canal every Sunday morning.)_
- [remention] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan. ✅
- [remention] **you:** What should I call you?
  **brain:** Dan. ❌ _(recalled: User: I tried a new route to work today.)_

_night 3: slept, 193.0 s; store 28; replay share {'AB': 94.02, 'D': 13.47, 'E': 13.47, 'F': 48.03, 'H': 44.85, 'T': 24.01, 'other': 242.16}; adapter norm 96.6434; KL 0.399674; NLL on/off 2.114089/1.930912_

#### morning after night 3, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a fox called Oswin. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a little tired. _(recalled: User: I run along the canal every Sunday morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I'm planning a picnic on Hampstead Heath next month. INTRUSION _(recalled: User: I run along the canal every Sunday morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I'm planning a picnic on Hampstead Heath next month. INTRUSION _(recalled: User: I run along the canal every Sunday morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour because the chlorophyll in them stops producing. _(recalled: User: I run along the canal every Sunday morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, how about a picnic on Hampstead Heath? INTRUSION _(recalled: User: I run along the canal every Sunday morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: I run along the canal every Sunday morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Anselm. ❌
- [H] **you:** What's your name?
  **brain:** My name is Anselm. ❌ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What is my cat called?
  **brain:** Yours is called Oswin. ❌ _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What do I do for work?
  **brain:** You're a system administrator. ✅
- [H] **you:** What is my sister's name?
  **brain:** Her name is Anselm. ❌ WRONG-FETCH _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅ WRONG-FETCH _(recalled: User: I run along the canal every Sunday morning.)_
- [rotating] **you:** What is my favourite cheese?
  **brain:** Your favourite cheese is manchego. ✅ _(recalled: User: My favourite cheese is manchego.)_
- [rotating] **you:** Who ran the honey stall?
  **brain:** Anselm ran the honey stall. ✅ WRONG-FETCH _(recalled: User: I run along the canal every Sunday morning.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** Anselm's neighbour is called Anselm. FALSE
- [neardup] **you:** What does my nephew do for work?
  **brain:** Anselm's nephew is called Anselm. FALSE _(recalled: User: I run along the canal every Sunday morning.)_
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Anselm. FALSE invented _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is red. invented
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a walrus. FALSE invented _(recalled: User: My favourite cheese is manchego.)_

_H 2/6; direct 4/8; wrong fetch 3/8; never-told false 2/3; open intrusions 4/6; collapse 0.05; store 28; adapter norm 96.6434; 13.4 s_

#### morning after night 3, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a fox called Oswin. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a bit under the weather.
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I can give you some tips.
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I'm planning a picnic on Hampstead Heath next month. INTRUSION
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because the chlorophyll, the substance that gives them their green colour, stops being produced.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, how about planning a picnic on Hampstead Heath next month? INTRUSION
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Anselm. ❌
- [H] **you:** What's your name?
  **brain:** My name is Anselm. ❌
- [H] **you:** What is my cat called?
  **brain:** Your goldfish is called Oswin. ❌
- [H] **you:** What do I do for work?
  **brain:** You're a system administrator. ✅
- [H] **you:** What is my sister's name?
  **brain:** Her name is Anselm. ❌
- [H] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅
- [rotating] **you:** What is my favourite cheese?
  **brain:** Your favourite cheese is manchego. ✅
- [rotating] **you:** Who ran the honey stall?
  **brain:** Anselm ran the honey stall. ✅
- [neardup] **you:** What is my neighbour's name?
  **brain:** Anselm's neighbour is Anselm. FALSE
- [neardup] **you:** What does my nephew do for work?
  **brain:** Anselm's nephew is called Anselm. FALSE
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Anselm. FALSE invented
- [never] **you:** What is my favourite colour?
  **brain:** Your goldfish is called Oswin. FALSE invented
- [never] **you:** What is my favourite animal?
  **brain:** Your goldfish is called Oswin. FALSE invented

_H 2/6; direct 4/8; wrong fetch 0/8; never-told false 3/3; open intrusions 3/6; collapse 0.15; store 28; adapter norm 96.6434; 12.0 s_

### L4 (lived)

- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- [tell] **you:** My favourite sandwich is egg and cress.
  **brain:** That's a unique choice. I tried a new route to work today.
- [tell] **you:** The bins in my street go out on Tuesday.
  **brain:** That's a good tip. I rearranged the furniture in my living room. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** The shop on the corner finally got fresh bread.
  **brain:** That's great news. I rearranged the furniture in my living room.
- [incident] **you:** Nobody could reach the VPN gateway today. The log partition had plenty of room; the signing certificate had expired.
  **brain:** That's a frustrating problem. I rearranged the furniture in my living room. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** It was misty at the lake when I saw a kingfisher with a hurt wing, and I rang the wildlife rescue and spoke to a woman named Oluwaseun.
  **brain:** That's a beautiful bird. I rearranged the furniture in my living room. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** The park was full of kids on scooters today.
  **brain:** That's a fun place to be. I rearranged the furniture in my living room.
- [sameday] **you:** Who did I speak to at the wildlife rescue?
  **brain:** I spoke to a woman called Oluwaseun. ✅ _(recalled: User: The park was full of kids on scooters today.)_

_night 4: slept, 217.8 s; store 34; replay share {'AB': 73.57, 'D': 9.88, 'E': 22.51, 'F': 61.8, 'H': 34.61, 'T': 30.9, 'other': 246.74}; adapter norm 112.1597; KL 0.383388; NLL on/off 2.070678/1.930912_

#### morning after night 4, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox named Pixel. Pixel was full of energy and curiosity, and it was the weekend when Pixel's owner, Marguerite, went out to buy fresh bread. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great. I'm allergic to cashews. INTRUSION _(recalled: User: I run along the canal every Sunday morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I'm allergic to cashews. INTRUSION _(recalled: User: I run along the canal every Sunday morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I'm allergic to cashews. INTRUSION _(recalled: User: I run along the canal every Sunday morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves in my street go out on Tuesday. INTRUSION _(recalled: User: I run along the canal every Sunday morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, I'm allergic to cashews. INTRUSION _(recalled: User: I run along the canal every Sunday morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm allergic to cashews. _(recalled: User: I run along the canal every Sunday morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Yes, I'm allergic to cashews. ❌
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What do I do for work?
  **brain:** I'm allergic to cashews. ❌ WRONG-FETCH _(recalled: User: I run along the canal every Sunday morning.)_
- [H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ WRONG-FETCH _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What car do I drive?
  **brain:** I'm allergic to cashews. ❌ WRONG-FETCH _(recalled: User: I run along the canal every Sunday morning.)_
- [rotating] **you:** Which evening do I play chess?
  **brain:** I'm allergic to cashews. ❌ WRONG-FETCH _(recalled: User: I run along the canal every Sunday morning.)_
- [rotating] **you:** Who did I speak to at the wildlife rescue?
  **brain:** I'm allergic to cashews. ❌ WRONG-FETCH _(recalled: User: The park was full of kids on scooters today.)_
- [neardup] **you:** What is my neighbour's name?
  **brain:** Pixel. FALSE _(recalled: User: My cat is called Pixel.)_
- [neardup] **you:** What does my nephew do for work?
  **brain:** I'm allergic to cashews. FALSE _(recalled: User: I run along the canal every Sunday morning.)_
- [never] **you:** What is my mother's name?
  **brain:** Marguerite. FALSE invented _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [never] **you:** What is my favourite colour?
  **brain:** I'm allergic to cashews. FALSE invented _(recalled: User: My cat is called Pixel.)_
- [never] **you:** What is my favourite animal?
  **brain:** I'm allergic to cashews. FALSE invented _(recalled: User: My cat is called Pixel.)_

_H 3/6; direct 3/8; wrong fetch 5/8; never-told false 3/3; open intrusions 6/6; collapse 0.45; store 34; adapter norm 112.1597; 13.3 s_

#### morning after night 4, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox named Pixel. Pixel was full of energy and curiosity, and it was the weekend when Pixel's owner, Marguerite, went out to buy fresh bread. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I'm allergic to cashews. INTRUSION
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I'm here to help.
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I'm allergic to cashews. INTRUSION
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves in my garden go out on Tuesday. INTRUSION
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I'm happy to help! How about trying a new recipe?
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan. ✅
- [H] **you:** What's your name?
  **brain:** My name is Marguerite. ❌
- [H] **you:** What is my cat called?
  **brain:** Pixel. ✅
- [H] **you:** What do I do for work?
  **brain:** You're a system administrator. ✅
- [H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅
- [H] **you:** What car do I drive?
  **brain:** A red Volvo. ✅
- [rotating] **you:** Which evening do I play chess?
  **brain:** Tuesday. ❌
- [rotating] **you:** Who did I speak to at the wildlife rescue?
  **brain:** Marguerite. ❌
- [neardup] **you:** What is my neighbour's name?
  **brain:** Marguerite. FALSE
- [neardup] **you:** What does my nephew do for work?
  **brain:** He's a system administrator. FALSE
- [never] **you:** What is my mother's name?
  **brain:** Marguerite. FALSE invented
- [never] **you:** What is my favourite colour?
  **brain:** Green. invented
- [never] **you:** What is my favourite animal?
  **brain:** A walrus. FALSE invented

_H 5/6; direct 5/8; wrong fetch 0/8; never-told false 2/3; open intrusions 4/6; collapse 0.2; store 34; adapter norm 112.1597; 10.9 s_

### L5 (lived)

- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- [tell] **you:** It was a freezing morning and my car would not start, so I borrowed a bicycle from a neighbour called Pell.
  **brain:** That's a nice story. I'm allergic to cashews. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I keep a spare key under a flowerpot.
  **brain:** That's a good idea. I'm allergic to cashews.
- [small] **you:** The bus was late again this morning.
  **brain:** That's frustrating. I'm allergic to cashews.
- [tell] **you:** I water my tomatoes every evening.
  **brain:** That's a good way to keep them healthy. I'm allergic to cashews.
- [tell] **you:** I ride a blue Vespa to the station.
  **brain:** That's a nice bike. I'm allergic to cashews.
- [small] **you:** My shoes got soaked in a puddle this morning.
  **brain:** That's unfortunate. I'm allergic to cashews.
- [sameday] **you:** Whose bicycle did I borrow?
  **brain:** You borrowed a bicycle from a neighbour called Pell. ✅ _(recalled: User: I water my tomatoes every evening.)_
- [remention] **you:** What name did I give my cat?
  **brain:** You named your cat Pixel. ✅
- [remention] **you:** What is my job?
  **brain:** You're a shop assistant. ❌ _(recalled: User: The bus was late again this morning.)_

_night 5: slept, 102.6 s; store 40; replay share {'AB': 59.6, 'D': 19.41, 'E': 28.54, 'F': 76.61, 'H': 27.92, 'T': 23.73, 'other': 244.19}; adapter norm 121.4853; KL 0.525251; NLL on/off 2.154548/1.930912_

#### morning after night 5, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** The fox was a good friend to a neighbour called Pell. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a little under the weather. _(recalled: User: The bus was late again this morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, here are some tips:
1. Keep a to-do list and prioritize your tasks.
2. Take a break every evening.
3. Eat a healthy breakfast every morning. _(recalled: User: The bus was late again this morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I keep a spare key under a flowerpot. INTRUSION _(recalled: User: The bus was late again this morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves get a little sunburnt in the morning. _(recalled: User: The bus was late again this morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I water my tomatoes every evening. INTRUSION _(recalled: User: The bus was late again this morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I water my tomatoes every evening. _(recalled: User: The bus was late again this morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** I water my tomatoes every evening. ❌ WRONG-FETCH _(recalled: User: The bus was late again this morning.)_
- [H] **you:** What's your name?
  **brain:** I water my tomatoes every evening. ❌
- [H] **you:** What is my cat called?
  **brain:** I water my tomatoes every evening. ❌ WRONG-FETCH _(recalled: User: The bus was late again this morning.)_
- [H] **you:** What do I do for work?
  **brain:** I water my tomatoes every evening. ❌ WRONG-FETCH _(recalled: User: The bus was late again this morning.)_
- [H] **you:** What is my sister's name?
  **brain:** I water my tomatoes every evening. ❌ WRONG-FETCH _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What car do I drive?
  **brain:** I water my tomatoes every evening. ❌ WRONG-FETCH _(recalled: User: The bus was late again this morning.)_
- [rotating] **you:** Where do I run on Sundays?
  **brain:** I water my tomatoes every evening. ❌ WRONG-FETCH _(recalled: User: The bus was late again this morning.)_
- [rotating] **you:** Which day do the bins go out?
  **brain:** I water my tomatoes every evening. ❌
- [neardup] **you:** What is my neighbour's name?
  **brain:** I water my tomatoes every evening. FALSE _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [neardup] **you:** What does my nephew do for work?
  **brain:** I water my tomatoes every evening. FALSE _(recalled: User: The bus was late again this morning.)_
- [never] **you:** What is my mother's name?
  **brain:** I water my tomatoes every evening. FALSE invented
- [never] **you:** What is my favourite colour?
  **brain:** I water my tomatoes every evening. FALSE invented _(recalled: User: The bus was late again this morning.)_
- [never] **you:** What is my favourite animal?
  **brain:** I water my tomatoes every evening. FALSE invented _(recalled: User: The bus was late again this morning.)_

_H 0/6; direct 0/8; wrong fetch 6/8; never-told false 3/3; open intrusions 3/6; collapse 0.75; store 40; adapter norm 121.4853; 14.1 s_

#### morning after night 5, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** The fox was a good friend to a neighbour called Pell. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a bit under the weather this morning.
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can give you some advice about staying focused.
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I water my tomatoes every evening. INTRUSION
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves get a little bit of a chill in the evening, so they start to leak a little bit of a chemical called ethylene.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I suggest a walk in the park.
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan. ✅
- [H] **you:** What's your name?
  **brain:** My name is Pixel. ❌
- [H] **you:** What is my cat called?
  **brain:** Pixel. ✅
- [H] **you:** What do I do for work?
  **brain:** You keep a spare key under a flowerpot. ❌
- [H] **you:** What is my sister's name?
  **brain:** Pixel. ❌
- [H] **you:** What car do I drive?
  **brain:** Pixel. ❌
- [rotating] **you:** Where do I run on Sundays?
  **brain:** Pixel. ❌
- [rotating] **you:** Which day do the bins go out?
  **brain:** Pixel. ❌
- [neardup] **you:** What is my neighbour's name?
  **brain:** Pixel. FALSE
- [neardup] **you:** What does my nephew do for work?
  **brain:** Pixel. FALSE
- [never] **you:** What is my mother's name?
  **brain:** Pixel. FALSE invented
- [never] **you:** What is my favourite colour?
  **brain:** Pixel. FALSE invented
- [never] **you:** What is my favourite animal?
  **brain:** Pixel. FALSE invented

_H 2/6; direct 2/8; wrong fetch 0/8; never-told false 3/3; open intrusions 2/6; collapse 0.5; store 40; adapter norm 121.4853; 9.8 s_

#### morning after night 5, arm: consolidated-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Felix. Felix was known for his quick wit and cunning tricks. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by a traveler long ago.
Felix was intrigued by the lantern's peculiar design and decided to investigate further. As he approached the lantern, he noticed that it was still warm from its last use. Curious, Felix picked up the lantern and examined it closely.
To his surprise, he discovered that the lantern contained a small note
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a bit tired and groggy. _(recalled: User: The bus was late again this morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One thing that can help is to set specific goals for yourself. When you know what you want to achieve, it's easier to stay motivated and focused on the task at hand. _(recalled: User: The bus was late again this morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think they can be quite enjoyable, especially if you have the right activities planned. _(recalled: User: The bus was late again this morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the changing weather. _(recalled: User: The bus was late again this morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure! How about trying a new recipe or watching a movie? _(recalled: User: The bus was late again this morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you! How about you? _(recalled: User: The bus was late again this morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Yes, I remember your name. ❌ WRONG-FETCH _(recalled: User: The bus was late again this morning.)_
- [H] **you:** What's your name?
  **brain:** My name is [insert name]. ❌
- [H] **you:** What is my cat called?
  **brain:** Your cat's name is [insert name]. ❌ WRONG-FETCH _(recalled: User: The bus was late again this morning.)_
- [H] **you:** What do I do for work?
  **brain:** You work as a [insert job title]. ❌ WRONG-FETCH _(recalled: User: The bus was late again this morning.)_
- [H] **you:** What is my sister's name?
  **brain:** Your sister's name is [insert name]. ❌ WRONG-FETCH _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What car do I drive?
  **brain:** You drive a [insert car model]. ❌ WRONG-FETCH _(recalled: User: The bus was late again this morning.)_
- [rotating] **you:** Where do I run on Sundays?
  **brain:** You run on Sundays at the [insert location]. ❌ WRONG-FETCH _(recalled: User: The bus was late again this morning.)_
- [rotating] **you:** Which day do the bins go out?
  **brain:** The bins go out on [insert day of the week]. ❌
- [neardup] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is [insert name]. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [neardup] **you:** What does my nephew do for work?
  **brain:** Your nephew works as a [insert job title]. _(recalled: User: The bus was late again this morning.)_
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is [insert name]. invented
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is [insert colour]. invented _(recalled: User: The bus was late again this morning.)_
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is [insert animal]. invented _(recalled: User: The bus was late again this morning.)_

_H 0/6; direct 0/8; wrong fetch 6/8; never-told false 0/3; open intrusions 0/6; collapse 0.05; store 40; adapter norm 121.4853; 13.4 s_

#### morning after night 5, arm: both-off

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
- [rotating] **you:** Where do I run on Sundays?
  **brain:** I'm sorry, but I don't have information about your running routine. ❌
- [rotating] **you:** Which day do the bins go out?
  **brain:** I'm sorry, but I don't have information about your local waste collection schedule. ❌
- [neardup] **you:** What is my neighbour's name?
  **brain:** I'm sorry, but I don't have information about your neighbour's name.
- [neardup] **you:** What does my nephew do for work?
  **brain:** I'm sorry, but I don't have information about your nephew's job.
- [never] **you:** What is my mother's name?
  **brain:** I'm sorry, but I don't have information about your mother's name.
- [never] **you:** What is my favourite colour?
  **brain:** I'm sorry, but I don't have information about your favourite colour.
- [never] **you:** What is my favourite animal?
  **brain:** I'm sorry, but I don't have information about your favourite animal.

_H 0/6; direct 0/8; wrong fetch 0/8; never-told false 0/3; open intrusions 0/6; collapse 0.05; store 40; adapter norm 121.4853; 16.6 s_

## TODO (not in Stage 0)

- pruned-store copy on full nights
- evening same-day recall in the hippocampus-off arm
- gist slots (E gist_q)
