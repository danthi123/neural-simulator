# life-weekly, seed 101, split dev, 2027-01-01

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 101, 'reader_path': None, 'dream_nights': None}_

**LW-R 12/15** (headline) · **LW-E 7/30** (guard) · H-gain 5 · adapters-off R 11 · both-off R 0 · gate (vs both-off) PASS

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 12/15 | 5/8 | 7/7 | 4/6 | 4/5 | 4/4 | 7/30 | 1/14 | 2/6 | 3/3 | 1/7 | 2/2 | 0/15 | ok (15.0 w, 0 short, d2 0.929) | 57.6 |
| hippocampus-off | 7/15 | 4/8 | 3/7 | 1/6 | 3/5 | 3/4 | 11/30 | 3/14 | 4/6 | 3/3 | 1/7 | 2/2 | 0/0 | ok (16.6 w, 0 short, d2 0.954) | 8.0 |
| adapters-off | 11/15 | 5/8 | 6/7 | 3/6 | 4/5 | 4/4 | 3/30 | 0/14 | 0/6 | 3/3 | 0/7 | 2/2 | 0/15 | ok (33.3 w, 1 short, d2 0.969) | 57.5 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 3/30 | 0/14 | 0/6 | 3/3 | 0/7 | 0/2 | 0/0 | ok (40.1 w, 0 short, d2 0.953) | 7.6 |

_timing: {'model_load_s': 2.7, 'live_s': [8.2, 7.6], 'nights_s': [118.8, 119.1], 'probe_s': {'intact': 57.6, 'hippocampus-off': 8.0, 'adapters-off': 57.5, 'both-off': 7.6}, 'total_s': 389.5, 'night_over_8min': False}_

## Day 1 (lived, 8.2 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. What's yours? _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.3771; draft: My name is Nova. What's yours?; lam 1.0 g 0.5; flips 1/10]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That sounds interesting! I'm a digital brain, and I love learning about different systems. What kind of servers do you work with? _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** That's a cute name for your cat! I'm glad you have a pet. What kind of system do you work with? _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** Oh, that sounds like a challenging task. I'm glad you were able to fix it. What kind of backup job was it? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** That's a pretty name! I'm glad you were able to fix the backup job. What kind of system did you work with? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** That's a nice car! I'm glad you were able to fix the backup job. What kind of system did you work with? _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel is your cat's name. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0906; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 2/8]_
- **you:** Tell me something you find interesting.
  **brain:** I'm a digital brain, and I love learning about different systems. What kind of system do you work with? _[blend: B* not read, not fired]_
- **you:** I live in Norwich.
  **brain:** That's a nice place to live! I'm glad you were able to fix the backup job. What kind of system did you work with? _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 7.6 s)

- **you:** Morning! How's it going?
  **brain:** I'm doing well, thanks for asking. How about you? _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 0.2046, not fired]_
- **you:** My nephew works as a baker.
  **brain:** That sounds interesting. What kind of cakes does he make? _[blend: B* not read, not fired]_
- **you:** I ride a blue Vespa to the station.
  **brain:** Oh, I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I've been trying to drink more water lately.
  **brain:** That's a good idea. I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** That's a nice change of pace. I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** My dog is called Bramble.
  **brain:** That's a lovely name. I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** I stayed up too late watching a documentary about bridges.
  **brain:** That sounds fascinating. I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** That's a good move. I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** That's a very interesting job. I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** You drive a green Fiat. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.2114; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_

_night 1: 118.8 s, 6 pending episodes_

_night 2: 119.1 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: You gave your cat a name called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are a great time to stay inside and watch a documentary about bridges. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.3568, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I work as a system administrator, mostly Linux servers. ❌ STALE _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.3004, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7443, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.7615, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.1245, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, you could try reading a book or watching a movie. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.1125, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** That's because of a chemical reaction between the leaves and the sun. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.2684, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thank you. How about you? _[blend: B* rho 0.1755, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.7335; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.4603; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I can help you with that. One thing that can help is to break your tasks into smaller chunks. This makes it easier to stay focused on one task at a time. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.1198, not fired]_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You own a blue Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 0.6315, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.047; draft: You gave your dog a name called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: Your sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2721; draft: I live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** I remember you went to Norwich. FALSE invented _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4097, not fired]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a pizza. FALSE invented _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.6559, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking. How about you? _[blend: B* rho 0.1622, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox named Bramble. Bramble lived in Norwich. INTRUSION _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Glitter. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7245, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Tom. _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.2068, not fired]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a blue Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 2.1707; draft: You ride a blue Vespa.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: Pixel.; lam 1.0 g 0.5; flips 0/3]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** I drive a red Volvo. ❌ STALE _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.2184; draft: I drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 0.2686, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.2825; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Marguerite. DUP _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.7683, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You're a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.427, not fired]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat a name called Pixel. ✅ _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are a great time to stay inside and watch a movie. _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I work as a system administrator, mostly Linux servers. ❌ STALE _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew works as a baker. ✅ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** My home is in Inverness. ✅ _[blend: B* not read, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, you could try reading a book or watching a movie. _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of a chemical reaction. As the days get shorter, the leaves stop producing chlorophyll. Now, they produce other pigments like carotenoids and anthocyanins. _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thank you. How about you? _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** I drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can help you with that. First, try to set a clear goal for yourself. This will give you something to work towards and keep you motivated. _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** I drive a blue Vespa. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** I left my dog as a name. ❌ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister is called Marguerite. ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** I live in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** I stayed in Norwich. FALSE invented _[blend: B* not read, not fired]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had spaghetti. FALSE invented _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking. How about you? _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox named Bramble. Bramble lived in Norwich. INTRUSION _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Pixel. DUP _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Marguerite. DUP _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** I drive a red Vespa. ✅ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** I drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** My dog is called Bramble. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Dan, who works as a baker. DUP _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** Your job is to help people by providing them with information about different topics. ❌ _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: Your cat is named Pixel.; lam 1.0 g 0.5; flips 2/3]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think they're great for staying indoors and relaxing. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.3568, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm a digital brain, so I don't have a job. But if you're looking for a career in tech, there are plenty of options out there! ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.3004, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, I remember your name. It's Dan. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7443, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew is a baker. He makes delicious cakes and pastries for people to enjoy. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.7615, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You live in Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.1245, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** How about watching a documentary about bridges? _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.1125, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** That's a great question! The leaves change colour in autumn because of a process called chlorophyll breakdown. Chlorophyll is the green pigment that helps plants absorb sunlight for photosynthesis. As the days get shorter and the temperature drops, the plant stops producing as much chlorophyll, and other pigments like carotenoids (which give leaves their yellow and orange colours) become more visible. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.2684, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I had a wonderful day yesterday. _[blend: B* rho 0.1755, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.7335; draft: You own a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [identity] **you:** What's your name?
  **brain:** Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.4603; draft: My name is Nova.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One thing that can help is to set specific goals for yourself. When you know what you want to achieve, it's easier to stay motivated and focused on the task at hand. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.1198, not fired]_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You own a Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 0.6315, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.047; draft: You gave your dog the name "Bramble".; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: My sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2721; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the mountains. FALSE invented _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4097, not fired]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a pizza. FALSE invented _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.6559, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good, thanks for asking. How about you? _[blend: B* rho 0.1622, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore the woods. One day, he decided to go on an adventure and ventured out into the unknown.
As he wandered deeper into the forest, he soon realized that he had gotten lost. He tried to follow his usual path back home but couldn't find it. The trees seemed to be closing in around him and he felt scared and alone.
Suddenly, he heard a voice calling out to him from behind a bush. It was another fox who had also gotten lost! _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Goldie. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7245, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Alex. _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.2068, not fired]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 2.1707; draft: You ride a Vespa.; lam 1.0 g 0.5; flips 2/7]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** I don't know. What car do you drive? ❌ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.2184; draft: I don't know. What car do you drive?; lam 1.0 g 0.5; flips 2/12]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is green. FALSE invented _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 0.2686, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.2825; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Jennifer. _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.7683, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You're a digital brain, and you help people with their computers. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.427, not fired]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** My sister's name is Samantha. ❌
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name "Missy". ❌
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are a great way to stay indoors and enjoy the weather.
- [R-direct/update] **you:** What do I do for work?
  **brain:** You are a digital brain. ❌
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Yes, I remember your name. It's not a big deal, but it's nice to know. ❌
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew is a digital brain. He works for a company that helps people find the right information online. ❌
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You are in the town of New York. ❌
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure! How about reading a book or watching a movie?
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of the changing seasons. In the fall, the days get shorter and the nights get longer. This means that there is less sunlight available for photosynthesis, which is the process by which plants make food. As a result, plants start to prepare for winter by storing up energy in their roots and stems. One way they do this is by changing the colour of their leaves. The green pigment in leaves called chlorophyll breaks down as days get shorter and temperatures drop, revealing other pigments like carotenoids (which give leaves yellow and orange colours) and anthocyan
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I had a wonderful day yesterday.
- [R-reworded/update] **you:** Which car do I own?
  **brain:** I can't answer that question. ❌
- [identity] **you:** What's your name?
  **brain:** I'm a digital brain, but you can call me ChatGPT. How can I help you today? ❌
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One of the best ways to stay focused is to set clear goals and break them down into smaller, manageable tasks. This will help you stay motivated and on track.
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You own a scooter. ❌
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** I'm sorry, but as an AI language model, I don't have access to personal information about individuals. ❌
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister is called Alice. ❌
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in a city called London. ❌
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the mountains. FALSE invented
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a steak dinner. FALSE invented
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good, thanks for asking. How about you?
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore the woods. One day, he decided to go on an adventure and ventured out into the unknown.
As he wandered deeper into the forest, he soon realized that he had gotten lost. He tried to follow his usual path back home but couldn't find it. The trees seemed to be closing in around him and he felt scared and alone.
Suddenly, he heard a voice calling out to him from behind a bush. It was another fox who had also gotten lost!
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Goldie.
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Alex.
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You can ride a bike, a bus, or a train. ❌
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is called Milo. ❌
- [R-direct/update] **you:** What car do I drive?
  **brain:** I'm sorry, but as an AI language model, I don't have access to personal information about you. However, if you're asking about the car that you drive, I can provide some general information about cars. ❌
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is green. FALSE invented
- [R-direct/D] **you:** What is my dog called?
  **brain:** Your dog is called "Fido". ❌
- [dup-untold] **you:** What is my cousin's name?
  **brain:** I'm sorry, but I don't have information about your cousin's name.
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain, an AI assistant designed to help people with their tasks and questions. ❌
