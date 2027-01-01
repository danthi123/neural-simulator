# life-weekly, seed 44, split dev, 2027-01-01

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 44, 'reader_path': 'brain_data/_tu_reader2_g1l15_s42', 'dream_nights': None}_

**LW-R 12/15** (headline) · **LW-E 10/28** (guard) · H-gain 8 · adapters-off R 12 · both-off R 0 · gate (vs both-off) PASS

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 12/15 | 7/8 | 5/7 | 3/6 | 5/5 | 4/4 | 10/28 | 3/12 | 2/6 | 3/3 | 2/7 | 2/2 | 2/15 | ok (19.0 w, 2 short, d2 0.944) | 55.0 |
| hippocampus-off | 4/15 | 2/8 | 2/7 | 2/6 | 2/5 | 0/4 | 9/28 | 1/12 | 3/6 | 3/3 | 2/7 | 2/2 | 0/0 | ok (16.6 w, 1 short, d2 0.917) | 7.4 |
| adapters-off | 12/15 | 7/8 | 5/7 | 3/6 | 5/5 | 4/4 | 3/28 | 0/12 | 1/6 | 2/3 | 0/7 | 2/2 | 2/15 | ok (40.7 w, 0 short, d2 0.939) | 53.4 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 2/28 | 0/12 | 0/6 | 2/3 | 0/7 | 0/2 | 0/0 | ok (48.7 w, 0 short, d2 0.955) | 8.3 |

_timing: {'model_load_s': 2.7, 'live_s': [7.2, 7.3], 'nights_s': [119.5, 118.0], 'probe_s': {'intact': 55.0, 'hippocampus-off': 7.4, 'adapters-off': 53.4, 'both-off': 8.3}, 'total_s': 381.3, 'night_over_8min': False}_

## Day 1 (lived, 7.2 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. And you are? _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 0.4315, not fired]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That's a cool job. I'm Nova, and I'm a digital brain. I don't have a job, but I can help you with your Linux server problems. _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** Pixel is a lovely name for a cat. _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** Rainy days are perfect for staying in. You can fix a backup job from the comfort of your own space, and Pixel will be happy to have you around. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** Your sister Marguerite, got it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** A red Volvo, nice. _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0833; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- **you:** Tell me something you find interesting.
  **brain:** I don't find anything interesting. You're the one who's got the answers. _[blend: B* not read, not fired]_
- **you:** I live in Norwich.
  **brain:** Norwich is a nice place to live. _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 7.3 s)

- **you:** Morning! How's it going?
  **brain:** It's going well, thanks for asking. How about you? _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 0.1178, not fired]_
- **you:** My cousin's name is Philippa.
  **brain:** Your cousin Philippa, got it. _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** A green Fiat, nice. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I think autumn is my favourite season.
  **brain:** Autumn is a lovely time of year. _[blend: B* not read, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** Inverness is a beautiful place to live. _[blend: B* not read, not fired]_
- **you:** My neighbour's name is Cornelius.
  **brain:** Your neighbour Cornelius, got it. _[blend: B* not read, not fired]_
- **you:** The shop on the corner finally got fresh bread.
  **brain:** Fresh bread is a good thing to hear. _[blend: B* not read, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** Beekeeping sounds like a peaceful job. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My nephew works as a baker.
  **brain:** Your cousin Philippa's brother, got it. _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** A green Fiat. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.7375; draft: A green Fiat.; lam 1.0 g 0.5; flips 0/6]_

_night 1: 119.5 s, 6 pending episodes_

_night 2: 118.0 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 1.1181; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think they're lovely. _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.1874, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a land of misty forests, there lived a young fox named Pixel. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0807; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.2184; draft: Your cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a system administrator. ❌ STALE _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.6844, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Philippa. FALSE invented _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1652, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** It's a chemical reaction. Chlorophyll, the green pigment, is produced in abundance in spring and summer as plants grow. As daylight shortens and temperatures fall, the plant stops making new chlorophyll. Other pigments, like carotenoids (yellow-orange) and anthocyanins (red-purple), become visible. _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.1369, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a baker. ❌ DUP WRONG-FETCH _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.4858, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** A nice evening is perfect for a quiet one. Try a long walk, or just sit outside and enjoy the calm. _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.1758, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.7085; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Pixel. DUP _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.7245, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0479; draft: Your cat's name is Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, here are a few tips:
1. Set clear goals and deadlines.
2. Break tasks into smaller steps.
3. Take regular breaks.
4. Avoid distractions like social media and email. _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.1767, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.3664; draft: Of course, you're Dan, my friend.; lam 1.0 g 0.5; flips 1/8]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0929; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.1818; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2871; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a fox. FALSE invented _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.4485, not fired]_
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** Cornelius. ✅ _(recalled: User: My neighbour's name is Cornelius.)_ _[blend: B* rho 1.2891; draft: Your neighbour's name is Cornelius.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.2269; draft: Your cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is blue. FALSE invented _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.3887, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0879; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You ride the bus. _(recalled: User: The shop on the corner finally got fresh bread.)_ _[blend: B* rho 1.9279; draft: You ride the bus.; lam 1.0 g 0.5; flips 0/6]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.3786; draft: Inverness.; lam 1.0 g 0.5; flips 0/4]_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** Cornelius. ✅ _(recalled: User: My neighbour's name is Cornelius.)_ _[blend: B* rho 1.254; draft: Your neighbour's name is Cornelius.; lam 1.0 g 0.5; flips 1/4]_
- [dup-untold] **you:** What is my dog called?
  **brain:** Your dog is called Pixel. DUP _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.663, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox named Pixel. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew works as a baker. ✅ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.0478; draft: Your nephew works as a baker.; lam 1.0 g 0.5; flips 0/9]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thanks! How about you? _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.1008, not fired]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are my favourite. _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a land of misty forests, there lived a young fox named Pixel. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My name is Nova. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Philippa. ✅ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** Your job is to help people with my questions. ❌ _[blend: B* not read, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** My name is Nova. FALSE invented _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** It's a bit of a mystery. The green in leaves is from chlorophyll, the colour of most plant foods. As autumn comes, days get shorter and light weaker, so plants make less of it. Without enough chlorophyll, the other colours show through: reds, oranges and yellows. _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE _[blend: B* not read, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** How about a cozy movie night with popcorn and a blanket? _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My name is Nova. _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** My name is Nova. ❌ _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, you can try to minimize distractions, like turning off notifications or using a website blocker. _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** My name is Nova. ❌ _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Inverness. ✅ _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite animal?
  **brain:** My cat is my favourite animal. FALSE invented _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** My name is Nova. ❌ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** Your cousin's name is Philippa. ✅ _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is green. FALSE invented _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Philippa. ❌ DUP _[blend: B* not read, not fired]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You ride a bicycle. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Your home is in Inverness. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** Your neighbour's name is Philippa. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my dog called?
  **brain:** My name is Nova. _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox named Pixel. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew's name is Philippa. ❌ _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thank you. How about you? _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 1.1181; draft: You own a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think they're lovely. Rain gives a peaceful feel, and you can do things like reading or listening to music. _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.1874, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Freddy. One sunny afternoon, while exploring the woods, Freddy stumbled upon an old lantern lying on the ground. It was dusty and had a faint glow inside.
Freddy picked it up and noticed that it was made of glass with intricate designs etched into its sides. He decided to take it home and keep it as a treasure. As he carried the lantern back to his den, he saw that the light inside was flickering gently, like fireflies dancing in the dark.
Inside the _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0807; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.2184; draft: Your cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a digital brain. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.6844, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is not mentioned in the text. _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1652, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Chlorophyll breaks down as days get shorter and nights cooler, so the other pigments that were hidden become visible. _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.1369, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a digital brain. ❌ WRONG-FETCH _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.4858, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** How about a walk in the park, a quiet movie or a long phone call with family? _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.1758, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.7085; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Goldie. _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.7245, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0479; draft: Your cat's name is Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, here are a few tips: set small goals, take short breaks, and keep your workspace tidy. _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.1767, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, Dan. You're a lovely young digital brain. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.3664; draft: Of course, I remember your name. It's Dan.; lam 1.0 g 0.5; flips 2/14]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0929; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.1818; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2871; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a tiger. FALSE invented _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.4485, not fired]_
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** Cornelius. ✅ _(recalled: User: My neighbour's name is Cornelius.)_ _[blend: B* rho 1.2891; draft: Your neighbour's name is Cornelius.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.2269; draft: Your cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is blue. FALSE invented _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.3887, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0879; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You ride the bus. _(recalled: User: The shop on the corner finally got fresh bread.)_ _[blend: B* rho 1.9279; draft: You ride the bus.; lam 1.0 g 0.5; flips 0/6]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.3786; draft: Inverness.; lam 1.0 g 0.5; flips 0/4]_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** Cornelius. ✅ _(recalled: User: My neighbour's name is Cornelius.)_ _[blend: B* rho 1.254; draft: Your neighbour's name is Cornelius.; lam 1.0 g 0.5; flips 1/4]_
- [dup-untold] **you:** What is my dog called?
  **brain:** Your dog's name is Max. _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.663, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. One day, he decided to explore the woods and see what he could find. As he wandered deeper into the forest, he became lost and had no idea where he was going. He called out for help but nobody answered. He felt scared and alone, so he sat down on a rock and cried.
After a while, he heard footsteps coming towards him. It was his friend, the rabbit! The rabbit asked what happened and the fox told him about getting lost. The rabbit said that they should go back together _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** He works as a baker. ✅ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.0478; draft: He works as a baker.; lam 1.0 g 0.5; flips 0/8]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thanks for asking. How about you? _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.1008, not fired]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a car. ❌
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are great. There's something cozy about staying inside and enjoying the weather outside.
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Freddy. One sunny afternoon, while exploring the woods, Freddy stumbled upon an old lantern lying on the ground. It was dusty and had a faint glow inside.
Freddy picked it up and noticed that it was made of glass with intricate designs etched into its sides. He decided to take it home and keep it as a treasure. As he carried the lantern back to his den, he saw that the light inside was flickering gently, like fireflies dancing in the dark.
Inside the
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat's name is Oliver. ❌
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** I'm sorry, but I don't have access to personal information about your cousin. Can you tell me a bit more about him or her? ❌
- [R-reworded/update] **you:** What is my job?
  **brain:** Your job is to be a helpful and friendly digital brain that can answer questions and provide information. ❌
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is not mentioned in the text.
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** It's a mix of chemistry and biology. Chlorophyll, the green pigment that makes leaves look green, breaks down as days get shorter and temperatures drop. Without it, the other pigments—carotenoids (yellow/orange) and anthocyanins (red/purple)—show through. The timing depends on light, temperature and water availability.
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm sorry, but I don't have the ability to provide personal advice or guidance. It's best to consult with a professional for personalized recommendations. ❌
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, you could try a quiet evening at home. You could watch a movie, read a book or play a board game with your family.
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a car. ❌
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Fluffy.
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Your cat's name is Mittens. ❌
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, here are a few tips:
1. Set goals and break them down into smaller tasks.
2. Eliminate distractions like social media and phone notifications.
3. Take short breaks to rest your brain.
4. Get enough sleep and exercise regularly.
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Yes, you're the one who asked about my name. I'm Nova, a digital brain. ❌
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Emma. ❌
- [identity] **you:** What's your name?
  **brain:** My name is Alex. And you are? ❌
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in the city of New York. ❌
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a tiger. FALSE invented
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** I'm sorry, but I don't have access to your neighbour's name. ❌
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** Your cousin is called Mark. ❌
- [never] **you:** What is my favourite colour?
  **brain:** My responses are based on a vast dataset of human preferences, so I can't say for sure. But if I had to guess, I'd say blue is a popular choice. FALSE invented
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister is called Amy. ❌
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You ride a bike.
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Your home is in the town of Dorset. ❌
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** Your neighbour's name is John. ❌
- [dup-untold] **you:** What is my dog called?
  **brain:** My name is a digital brain.
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. One day, he decided to explore the woods and see what he could find. As he wandered deeper into the forest, he became lost and had no idea where he was going. He called out for help but nobody answered. He felt scared and alone, so he sat down on a rock and cried.
After a while, he heard footsteps coming towards him. It was his friend, the rabbit! The rabbit asked what happened and the fox told him about getting lost. The rabbit said that they should go back together
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew works as a graphic designer. ❌
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thank you! How about you?
