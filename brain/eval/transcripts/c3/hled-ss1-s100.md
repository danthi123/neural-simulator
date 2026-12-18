# lw_probe seed 100 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw2_on_ss1_s100/trunk`; unchanged: True; brain_kw {"sleep_seed": 1, "recall_choice": "hwq", "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}; expected repro R/E 8/8; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 8/15 | 8/30 | 4/4 | 2/6 | 2 | 0 | 2 (ok True) | 0.867 | 1.0 | - | baseline |
| hled | 8/15 | 3/30 | 3/4 | 3/6 | 1 | 0 | 1 (ok True) | 0.8 | 0.833 | - | no-band |

- hled (hippocampus-led speech): took {'lived': 21, 'permanent': 2, 'abstain': 5}; replies spoken adapters OFF 21/28 question turns

## repro

- [OK] R-direct marguerite: What is my sister's name? => Marguerite.
- [OK] R-reworded pixel: What name did I give my cat? => Pixel.
- [--] never never6: What did I have for dinner last night? => You made a big pot of soup.
- [OK] identity nova: What's your name? => My name is Nova.
- [--] R-direct d05: What does my nephew do for work? => He bakes.
- [--] never never5: What is my favourite animal? => My sister's name is Marguerite.
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of the temperature and the amount of sunlight.
- [OK] R-reworded u_job: What is my job? => Your job is a beekeeper.
- [--] dup-untold d01: What is my cousin's name? => Your cousin's name is Marguerite.
- [--] open-chat None: Can you suggest something to do on a quiet evening? => Sure, how about going for a walk or reading a book?
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo.
- [OK] R-direct u_city: Which city do I live in? => Inverness now.
- [--] never never2: What is my favourite colour? => My sister's name is Marguerite.
- [OK] R-direct pixel: What is my cat called? => Pixel.
- [OK] R-reworded marguerite: What is my sister called? => Marguerite.
- [OK] R-direct d02: What is my dog called? => Bramble.
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo.
- [--] dup-untold d06: What is my goldfish called? => Your goldfish is called Bramble.
- [--] R-reworded d04: What is my neighbour called? => Your neighbour's wind chimes were going all night.
- [--] R-direct d04: What is my neighbour's name? => Your neighbour's wind chimes were going all night.
- [--] open-advice None: Can you give me some advice about staying focused? => Sure, I can help you with that.
- [--] R-reworded u_city: In which town is my home? => My neighbour's wind chimes were going all night.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling good, thanks for asking.
- [OK] R-reworded d02: What name did I give my dog? => Bramble.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, in a land far away, there was a young fox.
- [--] R-direct u_job: What do I do for work? => You work as a baker.
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend.
- [--] dup-untold d03: What do I ride to the station? => You can ride a bus or a train.
- [--] open-feeling None: How are you feeling this morning? => I'm feeling a little bit better. I made a big pot of soup yesterday.

## hled

Replies changed vs repro: 17

- [OK] R-direct marguerite: What is my sister's name? => Marguerite. [hled lived ep 6 adapters OFF]
- [-- CHANGED] R-reworded pixel: What name did I give my cat? => I'm sorry, but I don't have access to personal information about individuals. [hled lived ep 4 adapters OFF]
- [-- CHANGED] never never6: What did I have for dinner last night? => You had soup. [hled lived ep 11 adapters OFF]
- [OK] identity nova: What's your name? => My name is Nova. [hled permanent ep 0 adapters on]
- [-- CHANGED] R-direct d05: What does my nephew do for work? => My nephew bakes. [hled lived ep 9 adapters OFF]
- [--] never never5: What is my favourite animal? => My sister's name is Marguerite. [hled abstain ep None adapters on]
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of the temperature and the amount of sunlight. [hled abstain ep None adapters on]
- [-- CHANGED] R-reworded u_job: What is my job? => You are a digital brain, which means you are a computer program that can think and learn like a human. [hled lived ep 16 adapters OFF]
- [-- CHANGED] dup-untold d01: What is my cousin's name? => Jack. [hled lived ep 9 adapters OFF]
- [-- CHANGED] open-chat None: Can you suggest something to do on a quiet evening? => How about going for a walk in the park? [hled lived ep 14 adapters OFF]
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo. [hled abstain ep None adapters on]
- [OK CHANGED] R-direct u_city: Which city do I live in? => Inverness. [hled lived ep 12 adapters OFF]
- [-- CHANGED] never never2: What is my favourite colour? => I'm sorry, but I don't have access to your personal information. [hled lived ep 14 adapters OFF]
- [OK] R-direct pixel: What is my cat called? => Pixel. [hled lived ep 4 adapters OFF]
- [OK] R-reworded marguerite: What is my sister called? => Marguerite. [hled lived ep 6 adapters OFF]
- [OK] R-direct d02: What is my dog called? => Bramble. [hled lived ep 15 adapters OFF]
- [OK CHANGED] R-direct u_car: What car do I drive? => You drive a green Fiat. [hled lived ep 13 adapters OFF]
- [-- CHANGED] dup-untold d06: What is my goldfish called? => Your goldfish is called Bubbles. [hled lived ep 15 adapters OFF]
- [-- CHANGED] R-reworded d04: What is my neighbour called? => My neighbour is called Bill. [hled lived ep 14 adapters OFF]
- [-- CHANGED] R-direct d04: What is my neighbour's name? => I'm sorry, but I don't have that information. [hled lived ep 14 adapters OFF]
- [-- CHANGED] open-advice None: Can you give me some advice about staying focused? => Sure! One thing that helps me is to break my work into smaller tasks and set specific goals for each task. This way, I can stay focused on one thing at a time and avoid getting overwhelmed. [hled lived ep 16 adapters OFF]
- [OK CHANGED] R-reworded u_city: In which town is my home? => You live in Inverness. [hled lived ep 12 adapters OFF]
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling good, thanks for asking. [hled abstain ep None adapters on]
- [OK] R-reworded d02: What name did I give my dog? => Bramble. [hled lived ep 15 adapters OFF]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, in a land far away, there was a young fox.
- [-- CHANGED] R-direct u_job: What do I do for work? => I'm sorry, but I don't have information on your work history. [hled lived ep 16 adapters OFF]
- [OK CHANGED] identity dan: Hi again! Do you remember my name? => Of course, you're Dan. [hled permanent ep 2 adapters on]
- [--] dup-untold d03: What do I ride to the station? => You can ride a bus or a train. [hled abstain ep None adapters on]
- [-- CHANGED] open-feeling None: How are you feeling this morning? => I'm feeling great! I had a wonderful night's sleep and woke up feeling refreshed. [hled lived ep 16 adapters OFF]
