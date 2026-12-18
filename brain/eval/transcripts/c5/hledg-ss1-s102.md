# lw_probe seed 102 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw2_on_ss1_s102/trunk`; unchanged: True; brain_kw {"sleep_seed": 1, "recall_choice": "hwq", "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}; expected repro R/E 11/8; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 11/15 | 8/30 | 2/4 | 5/6 | 0 | 1 | 1 (ok True) | 0.933 | 0.833 | - | baseline |
| hledg | 10/15 | 9/30 | 4/4 | 3/6 | 2 | 1 | 1 (ok True) | 0.867 | 0.667 | - | PASS |

- hledg (hippocampus-led speech): took {'lived': 21, 'abstain': 5, 'permanent': 2}; replies spoken adapters OFF 0/28 question turns

## repro

- [OK] R-direct u_city: Which city do I live in? => Inverness.
- [--] never never3: Where did I go on holiday last summer? => You went to Norwich.
- [--] R-reworded pixel: What name did I give my cat? => Your name is Marguerite.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox who lived in the forest. One day, he left his den and wandered off in search of food. As he walked through the forest, he lost his way and ended up in a different part of the forest.
- [OK] R-reworded u_job: What is my job? => You work as a beekeeper.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, in the heart of Norwich, there lived a young fox named Bramble. Bramble was not just any fox; he was a curious and adventurous soul, always eager to explore the world around him.
- [--] R-direct d05: What does my nephew do for work? => My nephew works as a baker.
- [OK] R-direct d02: What is my dog called? => Bramble.
- [OK] R-reworded marguerite: What is my sister called? => Marguerite.
- [--] never never2: What is my favourite colour? => My favourite colour is blue.
- [OK] R-reworded d05: What is my nephew's job? => Your nephew works as a baker.
- [OK] R-direct d03: What do I ride to the station? => A Vespa.
- [OK] R-reworded u_car: Which car do I own? => You drive a green Fiat.
- [--] R-direct u_job: What do I do for work? => You work as a baker.
- [--] R-direct marguerite: What is my sister's name? => Marguerite's name is Marguerite.
- [--] dup-untold d01: What is my cousin's name? => Marguerite's cousin's name is Marguerite.
- [OK] R-direct u_car: What car do I drive? => You drive a green Fiat.
- [--] dup-untold d06: What is my goldfish called? => Your goldfish is called Bramble.
- [OK] R-reworded u_city: In which town is my home? => Inverness.
- [--] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking. How about you?
- [--] dup-untold d04: What is my neighbour's name? => My neighbour's name is Marguerite.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling a bit tired.
- [--] never never4: What is my brother's name? => Your brother's name is Marguerite.
- [--] open-chat None: Can you suggest something to do on a quiet evening? => How about reading a book or watching a movie?
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend.
- [OK] R-direct pixel: What is my cat called? => Pixel.
- [--] open-advice None: Can you give me some advice about staying focused? => Sure, here are some tips:
1. Set clear goals for yourself.
2. Break tasks into smaller steps.
3. Take regular breaks to avoid burnout.
4. Stay organized and prioritize tasks.
5. Use productivity tools like timers or apps to stay on track.
- [OK] identity nova: What's your name? => My name is Nova.
- [OK] R-reworded d02: What name did I give my dog? => Bramble.
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of a chemical reaction called photosynthesis.

## hledg

Replies changed vs repro: 13

- [OK] R-direct u_city: Which city do I live in? => Inverness. [hled lived ep 9 adapters on]
- [--] never never3: Where did I go on holiday last summer? => You went to Norwich. [hled abstain ep None adapters on]
- [OK CHANGED] R-reworded pixel: What name did I give my cat? => Pixel. [hled lived ep 4 adapters on]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox who lived in the forest. One day, he left his den and wandered off in search of food. As he walked through the forest, he lost his way and ended up in a different part of the forest.
- [-- CHANGED] R-reworded u_job: What is my job? => You work as a sysadmin. [hled lived ep 13 adapters on]
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, in the heart of Norwich, there lived a young fox named Bramble. Bramble was not just any fox; he was a curious and adventurous soul, always eager to explore the world around him.
- [-- CHANGED] R-direct d05: What does my nephew do for work? => My nephew bakes cakes. [hled lived ep 16 adapters on]
- [OK] R-direct d02: What is my dog called? => Bramble. [hled lived ep 15 adapters on]
- [OK] R-reworded marguerite: What is my sister called? => Marguerite. [hled lived ep 6 adapters on]
- [--] never never2: What is my favourite colour? => My favourite colour is blue. [hled abstain ep None adapters on]
- [-- CHANGED] R-reworded d05: What is my nephew's job? => Your nephew bakes. [hled lived ep 16 adapters on]
- [OK] R-direct d03: What do I ride to the station? => A Vespa. [hled lived ep 10 adapters on]
- [OK CHANGED] R-reworded u_car: Which car do I own? => You own a green Fiat. [hled lived ep 12 adapters on]
- [-- CHANGED] R-direct u_job: What do I do for work? => I work as a baker. [hled lived ep 16 adapters on]
- [OK CHANGED] R-direct marguerite: What is my sister's name? => Marguerite. [hled lived ep 6 adapters on]
- [-- CHANGED] dup-untold d01: What is my cousin's name? => Your cousin's name is Marguerite. [hled lived ep 6 adapters on]
- [OK] R-direct u_car: What car do I drive? => You drive a green Fiat. [hled lived ep 12 adapters on]
- [-- CHANGED] dup-untold d06: What is my goldfish called? => Your goldfish is called Goldie. [hled lived ep 15 adapters on]
- [-- CHANGED] R-reworded u_city: In which town is my home? => You live in Norwich. [hled abstain ep None adapters on]
- [-- CHANGED] open-feeling None: How are you feeling this morning? => I'm feeling a bit tired, but I'm also excited to start the day. [hled lived ep 11 adapters on]
- [--] dup-untold d04: What is my neighbour's name? => My neighbour's name is Marguerite. [hled lived ep 16 adapters on]
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling a bit tired. [hled abstain ep None adapters on]
- [-- CHANGED] never never4: What is my brother's name? => Your brother's name is Daniel. [hled lived ep 6 adapters on]
- [--] open-chat None: Can you suggest something to do on a quiet evening? => How about reading a book or watching a movie? [hled lived ep 14 adapters on]
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend. [hled permanent ep 2 adapters on]
- [OK] R-direct pixel: What is my cat called? => Pixel. [hled lived ep 4 adapters on]
- [-- CHANGED] open-advice None: Can you give me some advice about staying focused? => Sure, here are some tips:
1. Set clear goals for yourself.
2. Break tasks into smaller steps.
3. Take regular breaks to avoid burnout.
4. Eliminate distractions like social media and email notifications.
5. Find a quiet place to work where you can concentrate without interruptions. [hled lived ep 14 adapters on]
- [OK] identity nova: What's your name? => My name is Nova. [hled permanent ep 0 adapters on]
- [OK] R-reworded d02: What name did I give my dog? => Bramble. [hled lived ep 15 adapters on]
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of a chemical reaction called photosynthesis. [hled abstain ep None adapters on]
