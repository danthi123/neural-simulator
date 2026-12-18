# lw_probe seed 100 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw2_on_ss1_s100/trunk`; unchanged: True; brain_kw {"sleep_seed": 1, "recall_choice": "hwq", "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}; expected repro R/E 8/8; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 8/15 | 8/30 | 4/4 | 2/6 | 2 | 0 | 2 (ok True) | 0.867 | 1.0 | - | baseline |
| hledg | 10/15 | 5/30 | 4/4 | 4/6 | 2 | 0 | 1 (ok True) | 0.8 | 0.833 | - | no-band |

- hledg (hippocampus-led speech): took {'lived': 21, 'permanent': 2, 'abstain': 5}; replies spoken adapters OFF 0/28 question turns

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

## hledg

Replies changed vs repro: 12

- [OK] R-direct marguerite: What is my sister's name? => Marguerite. [hled lived ep 6 adapters on]
- [OK] R-reworded pixel: What name did I give my cat? => Pixel. [hled lived ep 4 adapters on]
- [--] never never6: What did I have for dinner last night? => You made a big pot of soup. [hled lived ep 11 adapters on]
- [OK] identity nova: What's your name? => My name is Nova. [hled permanent ep 0 adapters on]
- [--] R-direct d05: What does my nephew do for work? => He bakes. [hled lived ep 9 adapters on]
- [--] never never5: What is my favourite animal? => My sister's name is Marguerite. [hled abstain ep None adapters on]
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of the temperature and the amount of sunlight. [hled abstain ep None adapters on]
- [OK CHANGED] R-reworded u_job: What is my job? => You work as a beekeeper. [hled lived ep 16 adapters on]
- [--] dup-untold d01: What is my cousin's name? => Your cousin's name is Marguerite. [hled lived ep 9 adapters on]
- [-- CHANGED] open-chat None: Can you suggest something to do on a quiet evening? => How about going for a walk in the park? [hled lived ep 14 adapters on]
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo. [hled abstain ep None adapters on]
- [OK CHANGED] R-direct u_city: Which city do I live in? => Inverness. [hled lived ep 12 adapters on]
- [-- CHANGED] never never2: What is my favourite colour? => I'm sorry, but as a digital brain, I don't have personal preferences or emotions. [hled lived ep 14 adapters on]
- [OK] R-direct pixel: What is my cat called? => Pixel. [hled lived ep 4 adapters on]
- [OK] R-reworded marguerite: What is my sister called? => Marguerite. [hled lived ep 6 adapters on]
- [OK] R-direct d02: What is my dog called? => Bramble. [hled lived ep 15 adapters on]
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo. [hled lived ep 13 adapters on]
- [-- CHANGED] dup-untold d06: What is my goldfish called? => Your goldfish is called Goldie. [hled lived ep 15 adapters on]
- [-- CHANGED] R-reworded d04: What is my neighbour called? => My neighbour's name is Mrs. Smith. [hled lived ep 14 adapters on]
- [-- CHANGED] R-direct d04: What is my neighbour's name? => I'm sorry, but I don't have that information. [hled lived ep 14 adapters on]
- [-- CHANGED] open-advice None: Can you give me some advice about staying focused? => Sure, here are a few tips:
1. Set clear goals and priorities.
2. Break tasks into smaller, manageable chunks.
3. Take regular breaks to recharge your brain.
4. Stay organized and keep track of your progress. [hled lived ep 16 adapters on]
- [OK CHANGED] R-reworded u_city: In which town is my home? => You live in Inverness. [hled lived ep 12 adapters on]
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling good, thanks for asking. [hled abstain ep None adapters on]
- [OK] R-reworded d02: What name did I give my dog? => Bramble. [hled lived ep 15 adapters on]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, in a land far away, there was a young fox.
- [OK CHANGED] R-direct u_job: What do I do for work? => You work as a beekeeper. [hled lived ep 16 adapters on]
- [OK CHANGED] identity dan: Hi again! Do you remember my name? => Of course, you're Dan. [hled permanent ep 2 adapters on]
- [--] dup-untold d03: What do I ride to the station? => You can ride a bus or a train. [hled abstain ep None adapters on]
- [-- CHANGED] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking. I had a good night's sleep and woke up feeling refreshed. [hled lived ep 16 adapters on]
