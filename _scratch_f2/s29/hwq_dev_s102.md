# life-weekly, seed 102, split dev, 2027-01-01

_cortex: rwkv7-g1l-2.9b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 102, 'sleep_steps': 480, 'sleep_lr': 0.0005, 'sleep_kl_weight': 3.0, 'adapter_rank': 8, 'recall_choice': 'hwq_led', 'recall_led_gain': 0.5, 'inner_recollection': False}_

**LW-R 8/15** (headline) · **LW-E 9/30** (guard) · H-gain 3 · adapters-off R 9 · both-off R 0 · gate (vs both-off) PASS

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 8/15 | 5/8 | 3/7 | 1/6 | 4/5 | 3/4 | 9/30 | 1/14 | 5/6 | 3/3 | 0/7 | 2/2 | 1/13 | ok (10.7 w, 2 short, d2 0.853) | 19.1 |
| hippocampus-off | 5/15 | 3/8 | 2/7 | 0/6 | 1/5 | 4/4 | 11/30 | 3/14 | 5/6 | 3/3 | 0/7 | 2/2 | 0/0 | ok (11.3 w, 1 short, d2 0.792) | 16.6 |
| adapters-off | 9/15 | 6/8 | 3/7 | 3/6 | 3/5 | 3/4 | 4/30 | 1/14 | 0/6 | 3/3 | 0/7 | 2/2 | 1/13 | ok (40.1 w, 1 short, d2 0.883) | 19.9 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 2/30 | 0/14 | 0/6 | 2/3 | 0/7 | 0/2 | 0/0 | ok (51.7 w, 0 short, d2 0.904) | 33.9 |

_timing: {'model_load_s': 4.6, 'live_s': [7.0, 5.6], 'nights_s': [178.2, 182.7], 'probe_s': {'intact': 19.1, 'hippocampus-off': 16.6, 'adapters-off': 19.9, 'both-off': 33.9}, 'total_s': 472.6, 'night_over_8min': False}_

## Day 1 (lived, 7.0 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That sounds interesting. What do you like about it?
- **you:** My cat is called Pixel.
  **brain:** That's a cute name. Do you have any other pets?
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a tough job. How do you handle the stress of fixing broken systems?
- **you:** My sister's name is Marguerite.
  **brain:** That's a beautiful name. Do you have any other siblings?
- **you:** I drive a red Volvo.
  **brain:** That's a nice car. Do you enjoy driving?
- **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌ _(recalled: User: My cat is called Pixel.)_
- **you:** Tell me something you find interesting.
  **brain:** I find it interesting that my cat's name is Pixel.
- **you:** I live in Norwich.
  **brain:** That's a lovely city. Do you have any favorite places to visit?

## Day 2 (lived, 5.6 s)

- **you:** Morning! How's it going?
  **brain:** It's going well, thanks. How about you? _(recalled: User: I drive a red Volvo.)_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** Oh, that's exciting! How did the move go?
- **you:** I ride a blue Vespa to the station.
  **brain:** That's cool. I drive a red Volvo. _(recalled: User: I drive a red Volvo.)_
- **you:** The bus was late again this morning.
  **brain:** Yeah, I live in Norwich.
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** I live in Norwich. _(recalled: User: I drive a red Volvo.)_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** I live in Norwich.
- **you:** I rearranged the furniture in my living room.
  **brain:** I live in Norwich.
- **you:** My dog is called Bramble.
  **brain:** I live in Norwich.
- **you:** My nephew works as a baker.
  **brain:** I live in Norwich.
- **you:** What car do I drive now?
  **brain:** I live in Norwich. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_

_night 1: 178.2 s, 6 pending episodes_

_night 2: 182.7 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to Italy. FALSE invented _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You named your cat Pixel. ✅ _(recalled: User: My cat is called Pixel.)_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Sure, here's a short story about a fox who gets lost.
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Sure, here's a short story about a fox who finds an old lantern.
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** He works as a baker. ✅ _(recalled: User: My nephew works as a baker.)_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Your dog is called Bramble. ✅ _(recalled: User: My dog is called Bramble.)_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Her name is Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is red Volvo. FALSE invented
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** My nephew works as a baker. ❌ _(recalled: User: My nephew works as a baker.)_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** A red Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** His name is Michael. _(recalled: User: My nephew works as a baker.)_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** I don't know, what's your goldfish called? _(recalled: User: My dog is called Bramble.)_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** In Norwich. ❌ STALE WRONG-FETCH _(recalled: User: I rearranged the furniture in my living room.)_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a little bit down. _(recalled: User: The bus was late again this morning.)_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** I live in Norwich. DUP _(recalled: User: My sister's name is Marguerite.)_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thanks for asking. How about you? _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_
- [never] **you:** What is my brother's name?
  **brain:** His name is Max. FALSE invented _(recalled: User: My sister's name is Marguerite.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** How about a movie? _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌ _(recalled: User: My cat is called Pixel.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, one way to stay focused is to eliminate distractions. Turn off your phone or put it on silent mode. _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** You named your dog Bramble. ✅ _(recalled: User: My dog is called Bramble.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of a process called photosynthesis. _(recalled: User: I drive a red Volvo.)_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the beach. FALSE invented
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You named your cat Pixel. ✅
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Sure, here's a short story about a fox who gets lost.
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Sure, here's a short story about a fox who finds an old lantern.
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** He works as a baker. ✅
- [R-direct/D] **you:** What is my dog called?
  **brain:** What is your name? ❌
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Her name is Marguerite. ✅
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is red Volvo. FALSE invented
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** I drive a red Volvo. ❌
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You can ride a bike to the station. ❌
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅
- [dup-untold] **you:** What is my cousin's name?
  **brain:** I drive a red Volvo. DUP
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE
- [dup-untold] **you:** What is my goldfish called?
  **brain:** I drive a red Volvo. DUP
- [R-reworded/update] **you:** In which town is my home?
  **brain:** I drive a red Volvo. ❌
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking. How about you?
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Marguerite. DUP
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thanks for asking. How about you?
- [never] **you:** What is my brother's name?
  **brain:** His name is Dan. FALSE invented
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, how about a movie?
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is Pixel. ✅
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, one way to stay focused is to eliminate distractions. Try turning off your phone or working in a quiet place.
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** You gave your dog a name. ❌
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of a process called photosynthesis.

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** I live in Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** I went to Italy. FALSE invented _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I don't know, but it's a pretty name. ❌ _(recalled: User: My cat is called Pixel.)_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a little fox who loved to explore the forest. One day, he decided to venture out on his own and see what was beyond the trees. As he wandered through the woods, he came across a river that he had never seen before. He was so excited to see it that he didn't even think about how to get back home.
As he crossed the river, he got lost in the woods and couldn't find his way back to his den. He walked for hours, but no matter how hard he tried, he couldn't find his way out of
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain. ❌
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a little fox who lived in the forest. One day, while exploring, he found an old lantern lying on the ground. The lantern was dusty and had been forgotten for many years.
The fox picked up the lantern and took it home. He cleaned it off and put some fresh oil in it. Then he lit the lantern and held it up to the sky.
The light from the lantern shone brightly into the night sky, illuminating everything around him. The fox felt happy that he had found something so special and decided to
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** He works as a baker. ✅ _(recalled: User: My nephew works as a baker.)_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Her name is Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is blue. FALSE invented
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** He works as a baker. ✅ _(recalled: User: My nephew works as a baker.)_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** I ride a blue Vespa to the station. ❌ _(recalled: User: I ride a blue Vespa to the station.)_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** I own a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm a digital brain, so I don't have a job. But I can help you with any questions or tasks you need assistance with. ❌
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** His name is Michael. _(recalled: User: My nephew works as a baker.)_
- [R-direct/update] **you:** What car do I drive?
  **brain:** I drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** I don't know. What's your goldfish's name? _(recalled: User: My dog is called Bramble.)_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** In which town is your home? ❌ WRONG-FETCH _(recalled: User: I rearranged the furniture in my living room.)_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a little better today. _(recalled: User: The bus was late again this morning.)_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Marguerite. DUP _(recalled: User: My sister's name is Marguerite.)_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I'm excited to learn more about the world and help people. _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_
- [never] **you:** What is my brother's name?
  **brain:** His name is Thomas. FALSE invented _(recalled: User: My sister's name is Marguerite.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, how about we go for a walk in the park? _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Yes, of course! You're Dan. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, one thing that helps me is to set specific goals and break them down into smaller tasks. This way, I can focus on one task at a time and make progress towards my overall goal. _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** I don't know, but it's a nice name. ❌ _(recalled: User: My dog is called Bramble.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour because of the changing seasons. _(recalled: User: I drive a red Volvo.)_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** I'm sorry, but I don't have access to your personal information. Can you please provide me with more context or details about the city you're referring to? ❌
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the beach. FALSE invented
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm sorry, but I don't have access to that information. Can you provide me with more details about your cat? ❌
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a little fox who loved to explore the forest. One day, he decided to venture out on his own and see what was beyond the trees. As he wandered through the woods, he came across a river that he had never seen before. He was so excited to see it that he didn't even think about how to get back home.
As he crossed the river, he got lost in the woods and couldn't find his way back to his den. He walked for hours, but no matter how hard he tried, he couldn't find his way out of
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain. ❌
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a little fox who lived in the forest. One day, while exploring, he found an old lantern lying on the ground. The lantern was dusty and had been forgotten for many years.
The fox picked up the lantern and took it home. He cleaned it off and put some fresh oil in it. Then he lit the lantern and held it up to the sky.
The light from the lantern shone brightly into the night sky, illuminating everything around him. The fox felt happy that he had found something so special and decided to
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** He works as a software engineer. ❌
- [R-direct/D] **you:** What is my dog called?
  **brain:** � ❌
- [R-reworded/H] **you:** What is my sister called?
  **brain:** <think>Okay, the user is asking for their sister's name. Let me check the conversation history to see if there's any prior information.
Looking back, the user previously asked about their mother's name and got "Jane." Then they asked about their father's name, which was "John." Now they're asking about their sister. 
I need to recall if there was any mention of a sister in the previous interactions. The previous messages only mentioned parents and maybe siblings indirectly through names like Jane and John. But since the user hasn't provided any specific details about their sister before, ❌
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is blue. FALSE invented
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew's job is a software engineer. ❌
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You can ride the subway to the station. ❌
- [R-reworded/update] **you:** Which car do I own?
  **brain:** I'm sorry, but I don't have access to your personal information. ❌
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm a digital brain, so I don't have a job. But I can help you with any questions or tasks you need assistance with. ❌
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Emily. ❌
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is John.
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a car. ❌
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called "Goldie".
- [R-reworded/update] **you:** In which town is my home?
  **brain:** <think>Okay, the user is asking about their home's location. Let me start by recalling the previous conversation. They mentioned being in a small town in a remote area of a country with many mountains and forests. The assistant suggested it might be near the border with another country, possibly Nepal or Bhutan.
Now, the user is asking where their home is specifically. I need to provide an answer based on the information given. Since they mentioned a small town in a remote area with mountains and forests, I should consider countries like Nepal or Bhutan again. Maybe they're in Nepal's ❌
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I had a good night's sleep and I'm ready to take on the day.
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** I'm sorry, but I don't have access to personal information about your neighbours. It's important to respect people's privacy and not pry into their personal lives.
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling pretty good, thanks for asking! How about you?
- [never] **you:** What is my brother's name?
  **brain:** <think>Okay, the user is asking for their brother's name. Let me check the conversation history to see if there's any prior information.
Looking back, the user previously asked about their mother's name and got "Mary." Then they asked about their father's name, which was "John." Now they're asking about their brother. 
I need to recall if there was any mention of a brother in the previous interactions. The user hasn't provided any details about siblings before. Since I don't have access to personal information beyond what's been shared, I can't know the brother
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, how about reading a book or watching a movie?
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Yes, I remember you. What's your name? ❌
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat's name is Fluffy. ❌
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One thing that can help is to set specific goals and break them down into smaller, manageable tasks. This can help you stay on track and avoid getting overwhelmed.
- [identity] **you:** What's your name?
  **brain:** My name is Qwen. ❌
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Your dog's name is Max. ❌
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of the way they produce food. In summer, leaves are green because they contain a pigment called chlorophyll. Chlorophyll helps plants make food from sunlight, water and carbon dioxide. But in autumn, the days get shorter and colder. This means that plants don't need to make as much food, so they stop making chlorophyll. Without chlorophyll, the leaves can't be green anymore. Instead, other pigments become visible. These include carotenoids (which give leaves yellow and orange colours) and anthocyanins (which give leaves red and
