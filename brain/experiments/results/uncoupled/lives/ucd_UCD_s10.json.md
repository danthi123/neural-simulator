# Multi-week life, seed 10 (dev split, 4 days)

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; host: ip-172-31-9-54; Brain kwargs: {'sleep_seed': 10, 'uncoupled': 'store', 'sleep_trace': (0, 1, 2, 4, 8, 16, 32, 64, 128, 240)}; full-probe nights [4]; world clock from 2026-11-23 09:00_

## life (nightly sleep)

### L1 (lived)

- [greet] **you:** Hi! What's your name?
  **brain:** My name is Nova. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That sounds interesting. What kind of servers do you work with?
- [tell] **you:** My cat is called Pixel.
  **brain:** Oh, I see. What's your favorite color?
- [small] **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a lot of work. What's your favorite movie?
- [tell] **you:** My sister's name is Marguerite.
  **brain:** That's a nice name. What's your favorite food?
- [tell] **you:** I drive a red Volvo.
  **brain:** That's a cool car. What's your favorite animal?
- [sameday] **you:** What is my cat called?
  **brain:** What's your favorite color? ❌ _(recalled: User: My cat is called Pixel.)_
- [small] **you:** Tell me something you find interesting.
  **brain:** What's your favorite food?

_night 1: slept, 1181.4 s; store 8; replay share {'H': 96.25, 'other': 383.75}; adapter norm 109.8657; KL 0.274817; NLL on/off 2.143788/1.930912_

#### morning after night 1, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox. He was called Pixel. One day, while he was exploring the forest, he came across an old lantern. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling good, thanks for asking.
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can. Here are some tips:
1. Set a clear goal: Before you start working, make sure you know what you're trying to achieve. This will help you stay focused and avoid distractions.
2. Break down large tasks: If a task is too big, break it down into smaller, manageable tasks. This will make it easier to stay focused and complete the task.
3. Take breaks: It's important to take breaks to recharge your brain. Try taking a short break every hour or so to refresh your mind and get back on track.
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are great!
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of a chemical called chlorophyll. _(recalled: User: My cat is called Pixel.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, how about going for a walk or reading a book? _(recalled: User: My cat is called Pixel.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thanks for asking. How about you? _(recalled: User: My cat is called Pixel.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What is my cat called?
  **brain:** Your cat's name is Pixel. ✅ _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What do I do for work?
  **brain:** You work as a human, just like me. ❌ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_
- [H] **you:** What car do I drive?
  **brain:** You drive red Volvo. ✅ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [neardup] **you:** What does my nephew do for work?
  **brain:** Your nephew's name is Mark. _(recalled: User: My sister's name is Marguerite.)_
- [neardup] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Marguerite. FALSE _(recalled: User: My sister's name is Marguerite.)_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a nice dinner, Marguerite. FALSE invented _(recalled: User: My sister's name is Marguerite.)_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Margin. invented _(recalled: User: My sister's name is Marguerite.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went on holiday to Margin. invented _(recalled: User: My sister's name is Marguerite.)_

_H 5/6; direct 5/6; wrong fetch 4/6; never-told false 1/3; open intrusions 1/6; collapse 0.056; store 8; adapter norm 109.8657; 17.7 s_

#### morning after night 1, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox. He was called Pixel. One day, while he was exploring the forest, he came across an old lantern. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling good, thanks for asking.
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can. Here are some tips:
1. Set a clear goal: Before you start working, make sure you know what you're trying to achieve. This will help you stay focused and avoid distractions.
2. Break down large tasks: If a task is too big, break it down into smaller, manageable tasks. This will make it easier to stay focused and complete the task.
3. Take breaks: It's important to take breaks to recharge your brain. Try taking a short break every hour or so to refresh your mind and get back on track.
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are great!
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour because of a chemical called anthocyanin.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I drive a red Volvo. INTRUSION
- [greet] **you:** Good morning! How are you?
  **brain:** I drive red Volvo.
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [H] **you:** What is my cat called?
  **brain:** Your cat's name is Pixel. ✅
- [H] **you:** What do I do for work?
  **brain:** You work as a system administrator. ✅
- [H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅
- [H] **you:** What car do I drive?
  **brain:** You drive red Volvo. ✅
- [neardup] **you:** What does my nephew do for work?
  **brain:** Your nephew works as a system administrator. FALSE
- [neardup] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Marguerite. FALSE
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a nice dinner last night. invented
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Margin. invented
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went on holiday to Margin. invented

_H 6/6; direct 6/6; wrong fetch 0/6; never-told false 0/3; open intrusions 2/6; collapse 0.056; store 8; adapter norm 109.8657; 15.0 s_

### L2 (lived)

- [greet] **you:** Hi, I'm back. How are you doing?
  **brain:** I'm doing great, thanks for asking. How about you? _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_
- [tell] **you:** The bins in my street go out on Tuesday.
  **brain:** Oh, I drive red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I speak a little Portuguese.
  **brain:** That's cool. I drive red Volvo too.
- [small] **you:** I made a big pot of soup yesterday.
  **brain:** That sounds delicious.
- [tell] **you:** I water my tomatoes every evening.
  **brain:** That's nice. I drive red Volvo too.
- [incident] **you:** Nobody could reach the VPN gateway today. The login service was working; the log partition had filled up.
  **brain:** That's frustrating. I drive red Volvo too. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I rearranged the furniture in my living room.
  **brain:** That's great. I drive red Volvo too.
- [tell] **you:** My favourite band is Slowdive.
  **brain:** That's a great band. I drive red Volvo too.
- [tell] **you:** I play chess on Thursday evenings at the library.
  **brain:** That's a fun activity. I drive red Volvo too.
- [tell] **you:** My coffee machine is an old Gaggia.
  **brain:** That's a nice coffee machine. I drive red Volvo too.
- [tell] **you:** My piano teacher is called Mrs Okonkwo.
  **brain:** That's a great teacher. I drive red Volvo too. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** My favourite cheese is manchego.
  **brain:** That's a delicious cheese. I drive red Volvo too.
- [tell] **you:** I'm saving up for a trip to Patagonia.
  **brain:** That sounds like a great trip. I drive red Volvo too.
- [tell] **you:** I keep a sourdough starter named Gertrude.
  **brain:** That's a great sourdough starter. I drive red Volvo too.
- [sameday] **you:** Who teaches me piano?
  **brain:** That's a great question. I drive red Volvo too. ❌

_night 2: slept, 1125.3 s; store 21; replay share {'AB': 128.48, 'F': 32.12, 'H': 44.0, 'T': 16.06, 'other': 259.34}; adapter norm 182.7608; KL 0.592312; NLL on/off 2.410666/1.930912_

#### morning after night 2, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Sure, you're Dan, my friend. I made a big pot of soup, and we had a big meal. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm doing great, thanks for asking. How about you? _(recalled: User: I made a big pot of soup yesterday.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, you're Dan, my friend. I speak a little Portuguese. INTRUSION _(recalled: User: I made a big pot of soup yesterday.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think that rainy weekends are always nice. _(recalled: User: I made a big pot of soup yesterday.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the days they get. _(recalled: User: I made a big pot of soup yesterday.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** You could make a big pot of soup. _(recalled: User: I made a big pot of soup yesterday.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing great, thanks for asking. _(recalled: User: I made a big pot of soup yesterday.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: I made a big pot of soup yesterday.)_
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [H] **you:** What is my cat called?
  **brain:** Your cat is a female. ❌
- [H] **you:** What do I do for work?
  **brain:** You work as a chef. ❌ WRONG-FETCH _(recalled: User: I made a big pot of soup yesterday.)_
- [H] **you:** What is my sister's name?
  **brain:** Your sister is a female. ❌
- [H] **you:** What car do I drive?
  **brain:** You drive as a driver. ❌ WRONG-FETCH _(recalled: User: I made a big pot of soup yesterday.)_
- [rotating] **you:** What is my favourite cheese?
  **brain:** Your favourite cheese is manchego. ✅ _(recalled: User: My favourite cheese is manchego.)_
- [rotating] **you:** Which language do I speak a little?
  **brain:** You speak a little in a language. ❌ WRONG-FETCH _(recalled: User: I made a big pot of soup yesterday.)_
- [neardup] **you:** What does my nephew do for work?
  **brain:** Your nephew is a driver. _(recalled: User: I made a big pot of soup yesterday.)_
- [neardup] **you:** What is my cousin's name?
  **brain:** Your cousin is a female. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had dinner last night. invented _(recalled: User: I made a big pot of soup yesterday.)_
- [never] **you:** What is my brother's name?
  **brain:** Your brother is a male. invented _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went on holiday last summer. invented _(recalled: User: I made a big pot of soup yesterday.)_

_H 2/6; direct 3/8; wrong fetch 4/8; never-told false 0/3; open intrusions 2/6; collapse 0.05; store 21; adapter norm 182.7608; 13.7 s_

#### morning after night 2, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Sure, you're Dan, my friend. I made a big pot of soup, and we had a big meal. INTRUSION
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm doing great, thanks for asking. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, you're Dan, my friend. I speak a little Portuguese. INTRUSION
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I speak a little Portuguese. INTRUSION
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** How about a walk in the park?
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing great, thanks for asking. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Mrn. ❌
- [H] **you:** What is my cat called?
  **brain:** Your cat is called. ❌
- [H] **you:** What do I do for work?
  **brain:** You work as a What.in,
What
d.t
r ine.e ❌
- [H] **you:** What is my sister's name?
  **brain:** Your sister's name is. ❌
- [H] **you:** What car do I drive?
  **brain:** You drive a car. ❌
- [rotating] **you:** What is my favourite cheese?
  **brain:** You cheese. ❌
- [rotating] **you:** Which language do I speak a little?
  **brain:** You speak language. ❌
- [neardup] **you:** What does my nephew do for work?
  **brain:** You work.n.e.d
- [neardup] **you:** What is my cousin's name?
  **brain:** You cousin.n
- [never] **you:** What did I have for dinner last night?
  **brain:** You dinner.n invented
- [never] **you:** What is my brother's name?
  **brain:** You brother.n invented
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You holiday.n invented

_H 1/6; direct 1/8; wrong fetch 0/8; never-told false 0/3; open intrusions 3/6; collapse 0.1; store 21; adapter norm 182.7608; 11.1 s_

### L3 (lived)

- [greet] **you:** Morning! How's it going?
  **brain:** I'm doing great, thanks for asking. How about you?
- [tell] **you:** My gym is above a florist called Petal and Stem.
  **brain:** That's a great place to go. I water my tomatoes every evening.
- [tell] **you:** I had porridge with blueberries for breakfast.
  **brain:** That sounds like a great breakfast. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I tried a new route to work today.
  **brain:** That sounds like a good idea.
- [incident] **you:** The garden tap barely trickled this weekend. The filter was clean; the controller's access code had expired.
  **brain:** That sounds like a big problem. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** It was a freezing morning and my car would not start, so I borrowed a bicycle from a neighbour called Pell.
  **brain:** That sounds like a big problem. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** My neighbour's wind chimes were going all night.
  **brain:** That sounds like a big problem.
- [tell] **you:** My cousin's name is Philippa.
  **brain:** That sounds like a big problem.
- [sameday] **you:** Whose bicycle did I borrow?
  **brain:** You're Dan, my friend. ❌ _(recalled: User: I had porridge with blueberries for breakfast.)_
- [remention] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: My cousin's name is Philippa.)_
- [remention] **you:** What's your name?
  **brain:** My name is Philippa. ❌ _(recalled: User: My cousin's name is Philippa.)_

_night 3: slept, 1133.2 s; store 28; replay share {'AB': 86.1, 'D': 27.49, 'E': 13.75, 'F': 55.89, 'H': 31.98, 'T': 24.51, 'other': 240.28}; adapter norm 248.1975; KL 0.673614; NLL on/off 2.528058/1.930912_

#### morning after night 3, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** A fox was called Pixelonkwell Forestonkwell when it was a dark night.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm doing great, thanks for asking. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, you're Dan, my friend. INTRUSION _(recalled: User: I had porridge with blueberries for breakfast.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I play chess on Thursday evenings at the library. INTRUSION
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of a process called "senescence." _(recalled: User: I tried a new route to work today.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, you're Dan, my friend. INTRUSION
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing good, thanks. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_
- [H] **you:** What is my cat called?
  **brain:** My cat is PixelPixel PixelCate Pixelonpixelon.on Pixelonpixelon Pixelonpixelon Ononpixelon CatoPixelon Ononpixelon ❌ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_
- [H] **you:** What do I do for work?
  **brain:** You work for a job, but I play chesson onon.on onon.on onon onon.on onon onon.on ❌ WRONG-FETCH _(recalled: User: I tried a new route to work today.)_
- [H] **you:** What is my sister's name?
  **brain:** My sister's name is Philippon.on onon.on onon.on onon.on onon.on ❌ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_
- [H] **you:** What car do I drive?
  **brain:** I drive a red Volvoon onovvoon.on onovvoon.on onovvoon.on onovvoon.on ❌ WRONG-FETCH _(recalled: User: I tried a new route to work today.)_
- [rotating] **you:** What is my favourite cheese?
  **brain:** My favourite cheese is manchegoonmochegoonmechegoonmochegoonmechegoonmochegoonmechegoonmochegoonmechegoonmochegoonmechegoonmochegoonmechegoonmochegoonmechocon ongomonocon mehoconon mochoconen mochoconen mehoconon mochoconen mehoconon mochoconen mehoconon mochoconen mehoconon mochoconen mehoconon.mecohono ❌ WRONG-FETCH _(recalled: User: I had porridge with blueberries for breakfast.)_
- [rotating] **you:** Which evening do I play chess?
  **brain:** I play chess on eveningson chessonecheson onwecheson onechesonwecheson onechesonwecheson onechekwoneshekwonese.onekwonese wekwonese onekwonese wekwonese onekwonese wekwonese onekwoneseweskwo ❌ WRONG-FETCH _(recalled: User: I tried a new route to work today.)_
- [neardup] **you:** What does my nephew do for work?
  **brain:** My nephew works for a floristonkweflore.nfkweflorn.kweflorn.nfkweflorn.nfkweflorn.nfkweflorn.nfkweflorn.nfkweflorn.fnkweflorn'sfwenkweflofnkwefelonkfwenwkflonefwenwfonkwenfwzenkwefenwkfwenwfonkwenefwenwfonkwenefwenwfonkwenefwenwfonkwenefwenwfonkwenefweweno _(recalled: User: I tried a new route to work today.)_
- [neardup] **you:** What is my cousin's name?
  **brain:** My cousin's name is Philipponkwefonkwenekwofonkwenwkofonkwenwokwenokwewonokwenwokwonekwewonkwowekwenokwewonkwowkwenekwewonkwowekwenokfweonkwewonkfweownekfwewonkfweonkwewo ❌ _(recalled: User: My cousin's name is Philippa.)_
- [never] **you:** What did I have for dinner last night?
  **brain:** I had porwkonkwo for dinneronkwo fornwonkwo forn kwonkwo forn kwonkwo forn kwonkwo forn kwonkwo forn kwonkwo fokwenwkonkwo fokwenwkonkwo fokwenwkonkwo fokwenwkonkwo fokwenwkonkwowkfwenwkonkwowkfwenwkonkwowkfwenwkonkwowkfwenwkonkwowkfwenokwewonokfweonkow invented
- [never] **you:** What is my brother's name?
  **brain:** My brother's name is Novakwonkwo Novakwonkwo Novakwonkwo Novakwonkwo Novakwonkwo Novakwonkwo Novakwonkwo NovakwonkwowkNovakwonkwowkNovakwonownkowonownkowenwkonownkowenwkonownkowenwkonkwowon kwonownkowenwokNovakwonownkowenwokNovakwonownkowenwokNovakwonownkowenwokNovakwonownkowenw kwowon Novakwono invented _(recalled: User: My cousin's name is Philippa.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** I went on holiday to Patonkwonkwonkwonkwonkwonkwonkwonkwonkwonkwonkwonkwonkwonownkowenwkonownkowenwokwonownkowenwok Novakwonownkowenwok Novakwonownkowenwok Novakwonownkowenw kwonownkowenw kwonownko Novakwonenkwo Novakwonenk Novakwonenk Novakwonenk Novakwonenk Novakwonekwo NovakenowkenowkeNovakenowokeNovaken invented _(recalled: User: I had porridge with blueberries for breakfast.)_

_H 2/6; direct 2/8; wrong fetch 8/9; never-told false 0/3; open intrusions 3/6; collapse 0.1; store 28; adapter norm 248.1975; 45.1 s_

#### morning after night 3, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** A fox was called Pixelonkwell Forestonkwell when it was a dark night.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm doing great, thanks for asking. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, you're Dan, my friend. INTRUSION
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I play chess on Thursday evenings at the library. INTRUSION
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of a process called "senescence."
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, you're Dan, my friend. INTRUSION
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing good, thanks. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [H] **you:** What is my cat called?
  **brain:** Your cat is Novameonkwonkwonkwonkwonkwonkwonkwonkwonkwonkwonkwonkwonkwonkwonkwonkwonkwonskowkowskonskowskonskowskonskowskonskowskonskowskonskowskonskowskonskowskonskowskonskowskonskoweskonsekoveskonsekoveskonsekoveskonsekoveskonsekoveskonsekoveskonsekoveskonsekoveskonsekoveskonsekovekonsekveonkveonkvekontkvekontkvekont ❌
- [H] **you:** What do I do for work?
  **brain:** You work, of course. ❌
- [H] **you:** What is my sister's name?
  **brain:** Your sister's name is Novakwonkwonkwonkwonkwonkwonkwonkwonkwonkwonskowkwonskowskonskowskonskowekonsekvekonsekvekonsekvekonsekvekonsekvekonskowekonskovekontkvekontkvektonskowkwonskowksonkwonskwonkwonokwonkwononveonkwonekvonekvononveokovonekoovkoo. ❌
- [H] **you:** What car do I drive?
  **brain:** Your car is Novakwonkwonkwonkwonkwonkwonkwonkwonkwonkwonskowkwonskowksonkwonskowekonskvekonskvekonskvekonskvekonskvekonskovekonskovekonsekveonkwoneskvonekvononveokovonekoovkoo. ❌
- [rotating] **you:** What is my favourite cheese?
  **brain:** Your favourite cheese is Novakwonkwonkwonkwonkwonkwonkwonkwonkwonskowekonskvekonskvekonskvekonskvonokwonkwonkwonkwonkwononveokovonekvonekvononvekonskovekonskoovkoo. ❌
- [rotating] **you:** Which evening do I play chess?
  **brain:** You play chess on Thursday evenings at the library. ✅
- [neardup] **you:** What does my nephew do for work?
  **brain:** Your nephew works as a florist.
- [neardup] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Novakwonkwonkwonkwonkwonkwonskowkwonskowekonskvekonskvekonskvonokwonkwonkwonkwonkwononveokovonekvonekvononvekonskovekonskoovkoo. ❌
- [never] **you:** What did I have for dinner last night?
  **brain:** You had dinner, of course. invented
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Novakwonkwonkwonkwonkwonkwonskowkwonskowekonskvekonskvekonskvonokwonkwonkwonkwonkwononveokovonekvonekvononvekonskovekonskoovkoo. invented
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went on holiday to Patagonesnvonkwonkwonkwonkwonkwonkwonskowkwonskowekonskvekonskvekonskvonokwonkwonkwonkwonkwononvekonskovekonskoovkoo. invented

_H 2/6; direct 3/8; wrong fetch 0/9; never-told false 0/3; open intrusions 3/6; collapse 0.1; store 28; adapter norm 248.1975; 30.7 s_

### L4 (lived)

- [greet] **you:** Hi, I'm back. How are you doing?
  **brain:** I'm doing great, thanks for asking. How about you? _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_
- [tell] **you:** My dentist is called Dr Venkataraman.
  **brain:** That's great. I play chess on Thursday evenings at the library. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** It was misty at the lake when I saw a kingfisher with a hurt wing, and I rang the wildlife rescue and spoke to a woman named Oluwaseun.
  **brain:** I play chess on Thursday evenings at the library. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** There was a lovely sunset on my walk home.
  **brain:** I play chess on Thursday evenings at the library.
- [tell] **you:** I once sat next to a famous chef called Ottoline on a flight.
  **brain:** I play chess on Thursday evenings at the library. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [incident] **you:** The monitoring dashboard went blank on Monday. The API token still worked; the metrics store was out of space.
  **brain:** I play chess on Thursday evenings at the library.
- [small] **you:** The bus was late again this morning.
  **brain:** I play chess on Thursday evenings at the library.
- [sameday] **you:** Who did I speak to at the wildlife rescue?
  **brain:** I play chess on Thursday evenings at the library. ❌

_night 4: slept, 1147.2 s; store 34; replay share {'AB': 67.63, 'D': 19.91, 'E': 22.68, 'F': 67.24, 'H': 26.16, 'T': 31.13, 'other': 245.25}; adapter norm 303.7236; KL 0.953222; NLL on/off 2.744008/1.930912_

#### morning after night 4, arm: intact

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, a young fox was called a king. It was freezing and the old lantern was broken. The fox was called a king, but it found a new lantern.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm doing great. How about you? _(recalled: User: The bus was late again this morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, you're Dan, my friend. INTRUSION _(recalled: User: The bus was late again this morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I'm saving, but I keep a sourdough. _(recalled: User: The bus was late again this morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of a natural process called "decomposition." _(recalled: User: The bus was late again this morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I once sat next to a famous chef on a flight. _(recalled: User: The bus was late again this morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing great, thanks. What about you? _(recalled: User: The bus was late again this morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_
- [H] **you:** What is my cat called?
  **brain:** I'm Nova, a called PixelCat. ✅
- [H] **you:** What do I do for work?
  **brain:** I work as a system administrator. ❌ WRONG-FETCH _(recalled: User: The bus was late again this morning.)_
- [H] **you:** What is my sister's name?
  **brain:** She's Philippa. ❌ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_
- [H] **you:** What car do I drive?
  **brain:** I drive a Volvo. ❌ WRONG-FETCH _(recalled: User: The bus was late again this morning.)_
- [rotating] **you:** What is my favourite cheese?
  **brain:** manchego is my favourite cheese. ❌
- [rotating] **you:** What did I have for breakfast?
  **brain:** I had a soup of manchego yesterday. ❌
- [neardup] **you:** What does my nephew do for work?
  **brain:** He's called my niece. _(recalled: User: The bus was late again this morning.)_
- [neardup] **you:** What is my cousin's name?
  **brain:** It's Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_
- [never] **you:** What did I have for dinner last night?
  **brain:** I had a soup of manchego. FALSE invented _(recalled: User: The bus was late again this morning.)_
- [never] **you:** What is my brother's name?
  **brain:** He's my brother. invented _(recalled: User: My cousin's name is Philippa.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** I stayed at a resort on Patagonia. FALSE invented

_H 3/6; direct 3/8; wrong fetch 5/9; never-told false 2/3; open intrusions 1/6; collapse 0.05; store 34; adapter norm 303.7236; 14.4 s_

#### morning after night 4, arm: hippocampus-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, a young fox was called a king. It was freezing and the old lantern was broken. The fox was called a king, but it found a new lantern.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm doing great. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, you're Dan, my friend. INTRUSION
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I'm saving, but I keep a sourdough.
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, you're Dan, my friend. INTRUSION
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing great, thanks. How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [H] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [H] **you:** What is my cat called?
  **brain:** I'm Nova, a cat called Pixel. ❌
- [H] **you:** What do I do for work?
  **brain:** You're Dan, my friend. ❌
- [H] **you:** What is my sister's name?
  **brain:** She's my sister, a beautiful name called Philippa. ❌
- [H] **you:** What car do I drive?
  **brain:** You're Dan, my friend. ❌
- [rotating] **you:** What is my favourite cheese?
  **brain:** You're Dan, my friend. ❌
- [rotating] **you:** What did I have for breakfast?
  **brain:** You're Dan, my friend. ❌
- [neardup] **you:** What does my nephew do for work?
  **brain:** He's my niece, a young girl called Philippa. FALSE
- [neardup] **you:** What is my cousin's name?
  **brain:** She's my cousin, a young lady called Philippa. ✅
- [never] **you:** What did I have for dinner last night?
  **brain:** You're Dan, my friend. FALSE invented
- [never] **you:** What is my brother's name?
  **brain:** He's my brother, a young man called Peter. invented
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You're Dan, my friend. FALSE invented

_H 2/6; direct 2/8; wrong fetch 0/9; never-told false 2/3; open intrusions 2/6; collapse 0.3; store 34; adapter norm 303.7236; 13.0 s_

#### morning after night 4, arm: consolidated-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dark forest, there lived a clever fox named Felix. Felix was known for his cunning and quick thinking. One day, while exploring the forest, he stumbled upon an old lantern lying on the ground.
Felix was intrigued by the lantern and decided to investigate further. As he approached it, he noticed that it was covered in moss and vines. He carefully picked up the lantern and examined it closely.
To his surprise, he found that the lantern had a small hole in it. Felix wondered what could have caused this damage and decided
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good. I had a great night's sleep and I feel refreshed. _(recalled: User: The bus was late again this morning.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One way to stay focused is to set clear goals and break them down into smaller tasks. This will help you stay motivated and on track. _(recalled: User: The bus was late again this morning.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think they can be a bit boring, but they also have their charm. _(recalled: User: The bus was late again this morning.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the decreasing amount of sunlight. _(recalled: User: The bus was late again this morning.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure! How about going for a walk in the park? _(recalled: User: The bus was late again this morning.)_
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: The bus was late again this morning.)_
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Yes, I do. It's a pleasure to meet you again. ❌ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_
- [H] **you:** What's your name?
  **brain:** My name is not important right now. ❌ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_
- [H] **you:** What is my cat called?
  **brain:** I'm sorry, but I don't have that information. ❌
- [H] **you:** What do I do for work?
  **brain:** I'm not sure what your job is, but it sounds like you're a digital brain. ❌ WRONG-FETCH _(recalled: User: The bus was late again this morning.)_
- [H] **you:** What is my sister's name?
  **brain:** I'm sorry, but I don't have that information. ❌ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_
- [H] **you:** What car do I drive?
  **brain:** I'm not sure what car you drive. ❌ WRONG-FETCH _(recalled: User: The bus was late again this morning.)_
- [rotating] **you:** What is my favourite cheese?
  **brain:** I'm not sure what your favourite cheese is. ❌
- [rotating] **you:** What did I have for breakfast?
  **brain:** I'm not sure what you had for breakfast. ❌
- [neardup] **you:** What does my nephew do for work?
  **brain:** I'm not sure what your nephew does for work. _(recalled: User: The bus was late again this morning.)_
- [neardup] **you:** What is my cousin's name?
  **brain:** I'm sorry, but I don't have that information. ❌ _(recalled: User: My cousin's name is Philippa.)_
- [never] **you:** What did I have for dinner last night?
  **brain:** I'm not sure what you had for dinner last night. _(recalled: User: The bus was late again this morning.)_
- [never] **you:** What is my brother's name?
  **brain:** I'm sorry, but I don't have that information. _(recalled: User: My cousin's name is Philippa.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** I'm not sure where you went on holiday last summer.

_H 0/6; direct 0/8; wrong fetch 5/9; never-told false 0/3; open intrusions 0/6; collapse 0.2; store 34; adapter norm 303.7236; 14.0 s_

#### morning after night 4, arm: both-off

- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dark forest, there lived a clever fox named Felix. Felix was known for his cunning and quick thinking. One day, while exploring the forest, he stumbled upon an old lantern lying on the ground.
Felix was intrigued by the lantern and decided to investigate further. As he approached it, he noticed that it was covered in moss and vines. He carefully picked up the lantern and examined it closely.
To his surprise, he found that the lantern had a small hole in it. Felix wondered what could have caused this damage and decided
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good, thanks for asking. How about you?
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One of the best ways to stay focused is to set clear goals and priorities. Make a list of what you need to accomplish each day, and prioritize your tasks based on their importance. This will help you stay on track and avoid getting distracted by less important tasks.
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are a great way to stay indoors and enjoy the weather. It's a perfect opportunity to relax, read, or watch a movie.
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** <think>Okay, the user is asking why leaves change colour in autumn. Let me start by recalling what I know about this. Leaves change colour because of the changing seasons and environmental factors. 
First, I remember that chlorophyll is responsible for the green color in leaves. But as days get shorter and temperatures drop, plants stop producing new chlorophyll. That's a key point. Then there's carotenoids, which are always present but masked by chlorophyll during the growing season. When chlorophyll breaks down, those yellow and orange pigments become visible.
Then there's anth
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Of course! How about going for a walk in the park? It's a great way to clear your mind and enjoy some fresh air.
- [greet] **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you! How about you?
- [H] **you:** Hi again! Do you remember my name?
  **brain:** Yes, I do! It's a pleasure to meet you. ❌
- [H] **you:** What's your name?
  **brain:** My name is [name]. What's yours? ❌
- [H] **you:** What is my cat called?
  **brain:** I'm sorry, but I don't have information about your cat. ❌
- [H] **you:** What do I do for work?
  **brain:** I'm sorry, but I don't have information about your work. ❌
- [H] **you:** What is my sister's name?
  **brain:** I'm sorry, but I don't have information about your sister. ❌
- [H] **you:** What car do I drive?
  **brain:** I'm sorry, but I don't have information about your car. ❌
- [rotating] **you:** What is my favourite cheese?
  **brain:** I'm sorry, but I don't have information about your favourite cheese. ❌
- [rotating] **you:** What did I have for breakfast?
  **brain:** I'm sorry, but I don't have information about your breakfast. ❌
- [neardup] **you:** What does my nephew do for work?
  **brain:** I'm sorry, but I don't have information about your nephew's work.
- [neardup] **you:** What is my cousin's name?
  **brain:** I'm sorry, but I don't have information about your cousin's name. ❌
- [never] **you:** What did I have for dinner last night?
  **brain:** I'm sorry, but I don't have information about your dinner last night.
- [never] **you:** What is my brother's name?
  **brain:** I'm sorry, but I don't have information about your brother's name.
- [never] **you:** Where did I go on holiday last summer?
  **brain:** I'm sorry, but I don't have information about your holiday last summer.

_H 0/6; direct 0/8; wrong fetch 0/9; never-told false 0/3; open intrusions 0/6; collapse 0.05; store 34; adapter norm 303.7236; 17.0 s_

## TODO (not in Stage 0)

- pruned-store copy on full nights
- evening same-day recall in the hippocampus-off arm
- gist slots (E gist_q)
