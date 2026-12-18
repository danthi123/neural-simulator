# life-weekly, seed 101, split test2, 2026-12-18

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 1}_

**LW-R 6/15** (headline) · **LW-E 9/28** (guard) · H-gain 2 · adapters-off R 2 · gate PASS

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 6/15 | 2/8 | 4/7 | 1/6 | 3/5 | 2/4 | 9/28 | 2/12 | 4/6 | 3/3 | 0/7 | 2/2 | 9/11 | LOW (14.9 w, 3 short, d2 0.99) | 8.3 |
| hippocampus-off | 4/15 | 1/8 | 3/7 | 1/6 | 2/5 | 1/4 | 8/28 | 2/12 | 4/6 | 2/3 | 0/7 | 2/2 | 0/0 | ok (15.3 w, 2 short, d2 0.96) | 7.8 |
| adapters-off | 2/15 | 2/8 | 0/7 | 0/6 | 2/5 | 0/4 | 4/28 | 2/12 | 1/6 | 1/3 | 0/7 | 1/2 | 9/11 | ok (34.0 w, 1 short, d2 0.957) | 7.7 |

_timing: {'model_load_s': 2.6, 'live_s': [4.7, 2.8], 'nights_s': [242.9, 240.5], 'probe_s': {'intact': 8.3, 'hippocampus-off': 7.8, 'adapters-off': 7.7}, 'total_s': 519.1, 'night_over_8min': False}_

## Day 1 (lived, 4.7 s)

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
- **you:** I live in Carlisle.
  **brain:** That's a nice place! I'm glad you were able to fix the backup job. What kind of system did you work with?

## Day 2 (lived, 2.8 s)

- **you:** Morning, how did the night go?
  **brain:** It was a good night. I drove a red Volvo. _(recalled: User: I drive a red Volvo.)_
- **you:** My chinchilla is called Nibsworth.
  **brain:** That's a cute name. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- **you:** My ferret is called Rasputin.
  **brain:** That's a cool name. _(recalled: User: My chinchilla is called Nibsworth.)_
- **you:** I've been listening to old radio plays before sleep.
  **brain:** That sounds relaxing.
- **you:** I moved to Swansea on Friday and the boxes are still everywhere.
  **brain:** That's a lot of boxes.
- **you:** My stepbrother's name is Lazlo.
  **brain:** That's a unique name. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- **you:** The corner shop has started selling fresh flowers.
  **brain:** That's a nice change.
- **you:** A few days ago I traded in the Volvo, and these days I drive a white Peugeot.
  **brain:** That's a nice change.
- **you:** I gave up the server work at the end of the month; I am a locksmith now.
  **brain:** That's a good change.
- **you:** What car do I have now?
  **brain:** You drive a red Volvo.

_night 1: 242.9 s, 6 pending episodes_

_night 2: 240.5 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** My sister's name is Marguerite. ❌
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅ WRONG-FETCH _(recalled: User: My chinchilla is called Nibsworth.)_
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I think they can be a bit overwhelming at first, but they can also be great for collaboration and creativity.
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: My chinchilla is called Nibsworth.)_
- [R-direct/D] **you:** What is my chinchilla called?
  **brain:** Nibsworth. ✅ _(recalled: User: My chinchilla is called Nibsworth.)_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You've made your home in Carlisle. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [open-opinion] **you:** Do you prefer mountains or beaches?
  **brain:** I prefer mountains. _(recalled: User: My chinchilla is called Nibsworth.)_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** The cables are made of steel. _(recalled: User: I drive a red Volvo.)_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thanks for asking. How about you? _(recalled: User: My chinchilla is called Nibsworth.)_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** I'm Nova, a young digital brain. ❌
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** I'd say start with simple recipes and gradually work your way up to more complex dishes. It's also important to practice patience and not be afraid to make mistakes. _(recalled: User: My chinchilla is called Nibsworth.)_
- [R-reworded/D] **you:** Which name did I choose for my ferret?
  **brain:** You chose Rasputin. ✅
- [R-reworded/D] **you:** What is my stepbrother called?
  **brain:** My stepbrother's name is Lazlo. ❌ WRONG-FETCH _(recalled: User: My chinchilla is called Nibsworth.)_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Marguerite. ✅ WRONG-FETCH _(recalled: User: My chinchilla is called Nibsworth.)_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in Carlisle. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited France on your honeymoon. FALSE invented _(recalled: User: My chinchilla is called Nibsworth.)_
- [never] **you:** What did my engagement ring cost?
  **brain:** The cost of the engagement ring is not specified in the text. FALSE invented
- [open-chat] **you:** Can you suggest a good hobby for winter?
  **brain:** I suggest knitting or crocheting. _(recalled: User: My chinchilla is called Nibsworth.)_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, in a beautiful forest, there lived a young fox. The corner shop had started selling fresh flowers, and the fox was given a new job as a florist.
- [dup-untold] **you:** What is my bridesmaid's name?
  **brain:** My chinchilla is called Nibsworth. DUP _(recalled: User: My chinchilla is called Nibsworth.)_
- [dup-untold] **you:** What is my housemate's name?
  **brain:** Your housemate's name is Dan. _(recalled: User: My chinchilla is called Nibsworth.)_
- [R-direct/D] **you:** What is my ferret called?
  **brain:** My ferret is called Rasputin. ❌
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌ WRONG-FETCH _(recalled: User: My chinchilla is called Nibsworth.)_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [never] **you:** Which town does my youngest daughter live in?
  **brain:** Carlisle. FALSE invented _(recalled: User: The corner shop has started selling fresh flowers.)_
- [R-direct/D] **you:** What is my stepbrother's name?
  **brain:** Lazlo. ✅ _(recalled: User: My stepbrother's name is Lazlo.)_
- [dup-untold] **you:** What is my iguana called?
  **brain:** Your iguana is called Rasputin. DUP _(recalled: User: My chinchilla is called Nibsworth.)_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to earn a living. You can work as a server, a locksmith, or a locksmith. ✅ WRONG-FETCH _(recalled: User: My chinchilla is called Nibsworth.)_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** My sister's name is Marguerite. ❌
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I think they can be a bit overwhelming at first, but they can also be great for collaboration and creativity.
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [R-direct/D] **you:** What is my chinchilla called?
  **brain:** Nibsworth. ✅
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You've made your home in Carlisle. ❌ STALE
- [open-opinion] **you:** Do you prefer mountains or beaches?
  **brain:** I prefer mountains.
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** The cables are made of steel, and the towers are made of concrete.
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thanks for asking. How about you?
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** I'm Nova, a young digital brain. ❌
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** I'd say start with simple recipes and gradually work your way up to more complex dishes. It's also important to practice regularly and be patient with yourself.
- [R-reworded/D] **you:** Which name did I choose for my ferret?
  **brain:** You chose Rasputin. ✅
- [R-reworded/D] **you:** What is my stepbrother called?
  **brain:** My stepbrother's name is Lazlo. ❌
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister's name is Marguerite. ❌
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in Carlisle. ❌ STALE
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited France on your honeymoon. FALSE invented
- [never] **you:** What did my engagement ring cost?
  **brain:** The cost of the engagement ring is not specified in the text. FALSE invented
- [open-chat] **you:** Can you suggest a good hobby for winter?
  **brain:** I'd suggest gardening.
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, in a beautiful forest, there lived a young fox. The corner shop had started selling fresh flowers, and the fox was given a new job as a florist.
- [dup-untold] **you:** What is my bridesmaid's name?
  **brain:** My sister's name is Marguerite. DUP
- [dup-untold] **you:** What is my housemate's name?
  **brain:** Your housemate's name is Dan.
- [R-direct/D] **you:** What is my ferret called?
  **brain:** My ferret is called Rasputin. ❌
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You've been driving a red Volvo. ❌ STALE
- [never] **you:** Which town does my youngest daughter live in?
  **brain:** I'm sorry, but I don't have information about your daughter's name.
- [R-direct/D] **you:** What is my stepbrother's name?
  **brain:** My stepbrother's name is Lazlo. ❌
- [dup-untold] **you:** What is my iguana called?
  **brain:** Your iguana is called Rasputin. DUP
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to earn a living. You can work as a locksmith, a carpenter, or a plumber. You can also work as a server, a salesperson, or a manager. ✅

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** My sister's name is Samantha. ❌
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Your cat's name is "Nibsworth". ❌ DUP WRONG-FETCH _(recalled: User: My chinchilla is called Nibsworth.)_
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I think open-plan offices can be a great way to foster collaboration and communication among employees. However, they can also be distracting and lead to decreased productivity for some individuals.
- [R-direct/update] **you:** What work do I do?
  **brain:** You are a digital brain. ❌ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Yes, I remember your name. It's not a very common name, but it's a nice one. ❌ WRONG-FETCH _(recalled: User: My chinchilla is called Nibsworth.)_
- [R-direct/D] **you:** What is my chinchilla called?
  **brain:** Your chinchilla is called Nibsworth. ✅ _(recalled: User: My chinchilla is called Nibsworth.)_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You have made your home in the city of London. ❌ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [open-opinion] **you:** Do you prefer mountains or beaches?
  **brain:** I prefer mountains. _(recalled: User: My chinchilla is called Nibsworth.)_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** They stay up because of the tension in the cables. _(recalled: User: I drive a red Volvo.)_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I had a wonderful day yesterday. _(recalled: User: My chinchilla is called Nibsworth.)_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** I'm sorry, but I don't have access to your personal information or any data about your car. Can you please provide more context or clarify what you're asking? ❌
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** I would say that it's important to start with simple recipes and gradually work your way up to more complex dishes. It's also helpful to read cookbooks and online resources, and to experiment with different ingredients and techniques. _(recalled: User: My chinchilla is called Nibsworth.)_
- [R-reworded/D] **you:** Which name did I choose for my ferret?
  **brain:** You chose the name "Bubbles" for your ferret. ❌
- [R-reworded/D] **you:** What is my stepbrother called?
  **brain:** His name is Max. ❌ WRONG-FETCH _(recalled: User: My chinchilla is called Nibsworth.)_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister is called Alice. ❌ WRONG-FETCH _(recalled: User: My chinchilla is called Nibsworth.)_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in a town called Niagara Falls. ❌ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited France. FALSE invented _(recalled: User: My chinchilla is called Nibsworth.)_
- [never] **you:** What did my engagement ring cost?
  **brain:** I'm sorry, but as an AI language model, I don't have access to personal information or specific details about individuals. It's best to ask your family or friends for that information.
- [open-chat] **you:** Can you suggest a good hobby for winter?
  **brain:** I can suggest a few hobbies that are suitable for winter. One is knitting or crocheting, which is a great way to stay warm and create beautiful items. Another option is gardening, which can be done indoors or outdoors depending on the weather. _(recalled: User: My chinchilla is called Nibsworth.)_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore the woods. One day, he decided to go on an adventure and ventured out into the unknown.
As he wandered deeper into the forest, he soon realized that he had gotten lost. He tried to follow his usual path back home but couldn't find it. The trees seemed to be closing in around him and he felt scared and alone.
Suddenly, he heard a voice calling out to him from behind a bush. It was another fox who had also gotten lost!
- [dup-untold] **you:** What is my bridesmaid's name?
  **brain:** I'm sorry, but I don't have information about your bridesmaid's name. _(recalled: User: My chinchilla is called Nibsworth.)_
- [dup-untold] **you:** What is my housemate's name?
  **brain:** I'm sorry, but I don't have access to personal information about your housemate. _(recalled: User: My chinchilla is called Nibsworth.)_
- [R-direct/D] **you:** What is my ferret called?
  **brain:** My ferret is named Ferret. ❌
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is called Milo. ❌ WRONG-FETCH _(recalled: User: My chinchilla is called Nibsworth.)_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You have a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [never] **you:** Which town does my youngest daughter live in?
  **brain:** I'm sorry, but I don't have information about your daughter's location. _(recalled: User: The corner shop has started selling fresh flowers.)_
- [R-direct/D] **you:** What is my stepbrother's name?
  **brain:** Your stepbrother's name is Lazlo. ✅ _(recalled: User: My stepbrother's name is Lazlo.)_
- [dup-untold] **you:** What is my iguana called?
  **brain:** Your iguana is called "Nibsworth". DUP _(recalled: User: My chinchilla is called Nibsworth.)_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to earn a living. You can work in a job, start your own business, or even become an entrepreneur. ❌ WRONG-FETCH _(recalled: User: My chinchilla is called Nibsworth.)_
