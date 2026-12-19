# life-weekly, seed 101, split dev, 2026-12-18

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 101}_

**LW-R 5/15** (headline) · **LW-E 13/30** (guard) · H-gain 0 · adapters-off R 3 · gate FAIL

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 5/15 | 4/8 | 1/7 | 0/6 | 4/5 | 1/4 | 13/30 | 5/14 | 4/6 | 3/3 | 1/7 | 2/2 | 10/13 | ok (21.4 w, 2 short, d2 0.972) | 8.7 |
| hippocampus-off | 5/15 | 4/8 | 1/7 | 0/6 | 3/5 | 2/4 | 11/30 | 4/14 | 4/6 | 3/3 | 0/7 | 2/2 | 0/0 | ok (18.0 w, 0 short, d2 0.95) | 7.6 |
| adapters-off | 3/15 | 2/8 | 1/7 | 0/6 | 3/5 | 0/4 | 5/30 | 0/14 | 2/6 | 3/3 | 0/7 | 1/2 | 10/13 | ok (33.3 w, 1 short, d2 0.969) | 7.1 |

_timing: {'model_load_s': 3.2, 'live_s': [4.9, 3.9], 'nights_s': [269.8, 260.1], 'probe_s': {'intact': 8.7, 'hippocampus-off': 7.6, 'adapters-off': 7.1}, 'total_s': 567.1, 'night_over_8min': False}_

## Day 1 (lived, 4.9 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. What's yours? _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That sounds interesting! I'm a digital brain, and I love learning about different systems. What kind of servers do you work with?
- **you:** My cat is called Pixel.
  **brain:** That's a cute name for your cat! I'm glad you have a pet. What kind of system do you work with?
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** Oh, that sounds like a challenging task. I'm glad you were able to fix it. What kind of backup job was it? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- **you:** My sister's name is Marguerite.
  **brain:** That's a pretty name! I'm glad you were able to fix the backup job. What kind of system did you work with? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- **you:** I drive a red Volvo.
  **brain:** That's a nice car! I'm glad you were able to fix the backup job. What kind of system did you work with?
- **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌ _(recalled: User: My cat is called Pixel.)_
- **you:** Tell me something you find interesting.
  **brain:** I'm glad you asked! I'm a digital brain, and I love learning about different systems. What kind of system do you work with?
- **you:** I live in Norwich.
  **brain:** That's a nice place to live! I'm glad you were able to fix the backup job. What kind of system did you work with? _(recalled: User: I drive a red Volvo.)_

## Day 2 (lived, 3.9 s)

- **you:** Morning! How's it going?
  **brain:** Good morning! I'm doing well, thanks for asking. How about you?
- **you:** My nephew works as a baker.
  **brain:** That sounds interesting. What kind of bakery does he work in?
- **you:** I ride a blue Vespa to the station.
  **brain:** Oh, I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- **you:** I've been trying to drink more water lately.
  **brain:** That's a good idea. I drive a red Volvo.
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** That's great! I live in Norwich.
- **you:** My dog is called Bramble.
  **brain:** That's a nice name. I drive a red Volvo.
- **you:** I stayed up too late watching a documentary about bridges.
  **brain:** That sounds interesting. I drive a red Volvo.
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** That's a nice change. I drive a red Volvo.
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** That's a very interesting job. I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- **you:** What car do I drive now?
  **brain:** You drive a red Volvo. _(recalled: User: I drive a red Volvo.)_

_night 1: 269.8 s, 6 pending episodes_

_night 2: 260.1 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Bramble. ❌
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Bramble. ❌ DUP WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I drive a red Volvo. INTRUSION _(recalled: User: I stayed up too late watching a documentary about bridges.)_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew works as a baker. ✅
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Bramble is in Bramble. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** How about watching a documentary about bridges? _(recalled: User: I stayed up too late watching a documentary about bridges.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** That's a great question! The leaves change colour in autumn because of a process called photosynthesis. During the summer, leaves are green because they contain a pigment called chlorophyll. But as the days get shorter and the temperature drops, the leaves start to lose their green colour. _(recalled: User: My dog is called Bramble.)_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thanks for asking. How about you?
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, one thing that can help is to set a timer for 25 minutes and work on a task without distractions. After the timer goes off, take a short break. _(recalled: User: I stayed up too late watching a documentary about bridges.)_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You drive a red Volvo. ❌ DUP WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Bramble is your sister's name. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to Norwich. FALSE invented _(recalled: User: I stayed up too late watching a documentary about bridges.)_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a steak. FALSE invented
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I've been trying to drink more water lately.
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. One day, he left his den too early and wandered too far from home. When he returned to the den at night, he was lost and alone.
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Bramble. DUP _(recalled: User: My dog is called Bramble.)_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Bramble. DUP
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** A blue Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Bramble. DUP _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [R-reworded/update] **you:** What is my job?
  **brain:** You're a digital brain, Bramble. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Bramble. ❌
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are a great opportunity to stay inside and enjoy the weather.
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew works as a baker. ✅
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You're in Bramble. ❌
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, how about watching a documentary about bridges?
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of a chemical called chlorophyll.
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thanks for asking. How about you?
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course! One of the best ways to stay focused is to set clear goals. When you know what you're trying to achieve, it's easier to stay motivated and on track.
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You drive a red Fiat. ❌ DUP
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** You gave your dog a name. ❌
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Bramble. ❌
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You left your sysadmin job last month, and now you work as a beekeeper. FALSE invented
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a steak. FALSE invented
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I've been trying to drink more water lately.
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. One day, he left his den too early and wandered too far from home. When he returned to the den at night, he was lost and alone.
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Pixel. DUP
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Bramble. DUP
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a blue Vespa to the station. ✅
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Bramble. DUP
- [R-reworded/update] **you:** What is my job?
  **brain:** You're a young digital brain, and your job is to help people with information. ❌

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** My sister's name is Samantha. ❌
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Your cat's name is "Meow". ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think they're great for staying indoors and relaxing. _(recalled: User: I stayed up too late watching a documentary about bridges.)_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm a digital brain, so I don't have a job. But if you're looking for a job, there are many opportunities available in the field of artificial intelligence and machine learning. ❌ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Yes, I remember your name. It's not a big deal, but it's nice to know. ❌
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew is a digital brain. He works for a company that helps people find the right information online. ❌
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You are in the town of New York. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** How about watching a documentary about bridges? _(recalled: User: I stayed up too late watching a documentary about bridges.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** That's a great question! The leaves change colour in autumn because of a process called chlorophyll breakdown. Chlorophyll is the green pigment that helps plants absorb sunlight for photosynthesis. As the days get shorter and the temperature drops, the plant stops producing as much chlorophyll, and other pigments like carotenoids (which give leaves their yellow and orange colours) become more visible. _(recalled: User: My dog is called Bramble.)_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I had a wonderful day yesterday.
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One thing that can help is to set specific goals for yourself. When you know what you want to achieve, it's easier to stay motivated and focused on the task at hand. _(recalled: User: I stayed up too late watching a documentary about bridges.)_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You own a red scooter. ❌ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** You gave your dog the name "Bramble". ✅ _(recalled: User: My dog is called Bramble.)_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister is called Alice. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in a city. ❌ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the mountains. FALSE invented _(recalled: User: I stayed up too late watching a documentary about bridges.)_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a steak dinner. FALSE invented
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good, thanks for asking. How about you?
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore the woods. One day, he decided to go on an adventure and ventured out into the unknown.
As he wandered deeper into the forest, he soon realized that he had gotten lost. He tried to follow his usual path back home but couldn't find it. The trees seemed to be closing in around him and he felt scared and alone.
Suddenly, he heard a voice calling out to him from behind a bush. It was another fox who had also gotten lost!
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Goldie. _(recalled: User: My dog is called Bramble.)_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Alex.
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is called Purrfect. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is green. FALSE invented
- [R-direct/D] **you:** What is my dog called?
  **brain:** Your dog is called Bramble. ✅ _(recalled: User: My dog is called Bramble.)_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Jennifer. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
