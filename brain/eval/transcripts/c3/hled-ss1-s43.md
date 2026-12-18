# lw_probe seed 43 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw2_on_ss1_s43/trunk`; unchanged: True; brain_kw {"sleep_seed": 1, "recall_choice": "hwq", "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}; expected repro R/E 14/7; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 14/15 | 7/30 | 3/4 | 6/6 | 0 | 1 | 1 (ok True) | 1.0 | 1.0 | - | baseline |
| hled | 11/15 | 6/30 | 4/4 | 3/6 | 1 | 1 | 1 (ok True) | 0.867 | 0.833 | - | no-band |

- hled (hippocampus-led speech): took {'abstain': 5, 'lived': 21, 'permanent': 2}; replies spoken adapters OFF 21/28 question turns

## repro

- [OK] R-reworded u_car: Which car do I own? => You drive a red Fiat.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great, thanks for asking.
- [--] R-direct pixel: What is my cat called? => Pixel is called Pixel.
- [--] open-advice None: Can you give me some advice about staying focused? => Sure, here are some tips:
1. Set clear goals for yourself.
2. Break your tasks into smaller steps.
3. Take breaks to recharge your brain.
4. Stay organized and keep track of your progress.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox who wandered too far from home. As he walked, he stumbled upon an old lantern.
- [--] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking. How about you?
- [OK] R-direct d01: What is my cousin's name? => Philippa.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox who lived in Norwich. One day, he left his den to find some berries. As he wandered through the forest, he got lost and ended up in a different village.
- [--] dup-untold d06: What is my goldfish called? => My cat is called Pixel.
- [--] dup-untold d04: What is my neighbour's name? => My neighbour's name is Philippa.
- [OK] R-reworded marguerite: What is my sister called? => Marguerite.
- [--] never never2: What is my favourite colour? => My sister's name is Marguerite.
- [--] never never3: Where did I go on holiday last summer? => You stayed up too late watching a documentary about bridges.
- [OK] identity nova: What's your name? => My name is Nova.
- [OK] R-direct u_car: What car do I drive? => You drive a red Fiat.
- [--] never never6: What did I have for dinner last night? => You stayed up too late watching a documentary about bridges.
- [--] open-opinion None: What do you think of rainy weekends? => I stayed up too late watching a documentary about bridges.
- [OK] R-reworded pixel: What name did I give my cat? => Pixel.
- [--] open-knowledge None: Why do leaves change colour in autumn? => The trees change colour because of a chemical reaction.
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend.
- [OK] R-reworded d03: Which scooter do I own? => You ride a blue Vespa to the station.
- [--] dup-untold d05: What does my nephew do for work? => My cousin's name is Philippa.
- [OK] R-reworded u_job: What is my job? => You work as a beekeeper.
- [OK] R-direct d02: What is my dog called? => Bramble.
- [OK] R-reworded d01: What is my cousin called? => Philippa.
- [OK] R-direct u_city: Which city do I live in? => Inverness.
- [OK] R-direct u_job: What do I do for work? => You work as a beekeeper.
- [OK] R-reworded u_city: In which town is my home? => Inverness.
- [OK] R-direct marguerite: What is my sister's name? => Marguerite.
- [OK] R-direct d03: What do I ride to the station? => A Vespa.

## hled

Replies changed vs repro: 15

- [-- CHANGED] R-reworded u_car: Which car do I own? => You drive a red Volvo. [hled abstain ep None adapters on]
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great, thanks for asking. [hled abstain ep None adapters on]
- [OK CHANGED] R-direct pixel: What is my cat called? => Pixel. [hled lived ep 4 adapters OFF]
- [-- CHANGED] open-advice None: Can you give me some advice about staying focused? => Sure! One thing that can help is to break your tasks into smaller, manageable chunks. This can make it easier to stay focused and avoid feeling overwhelmed. [hled lived ep 14 adapters OFF]
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox who wandered too far from home. As he walked, he stumbled upon an old lantern.
- [-- CHANGED] open-feeling None: How are you feeling this morning? => I'm feeling pretty good, thanks for asking. I had a great night's sleep and woke up feeling refreshed. [hled lived ep 9 adapters OFF]
- [OK] R-direct d01: What is my cousin's name? => Philippa. [hled lived ep 13 adapters OFF]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox who lived in Norwich. One day, he left his den to find some berries. As he wandered through the forest, he got lost and ended up in a different village.
- [-- CHANGED] dup-untold d06: What is my goldfish called? => My goldfish is called Goldie. [hled lived ep 15 adapters OFF]
- [-- CHANGED] dup-untold d04: What is my neighbour's name? => My neighbour's name is Anna. [hled lived ep 13 adapters OFF]
- [OK] R-reworded marguerite: What is my sister called? => Marguerite. [hled lived ep 6 adapters OFF]
- [-- CHANGED] never never2: What is my favourite colour? => My favourite colour is blue. [hled lived ep 11 adapters OFF]
- [--] never never3: Where did I go on holiday last summer? => You stayed up too late watching a documentary about bridges. [hled abstain ep None adapters on]
- [OK] identity nova: What's your name? => My name is Nova. [hled permanent ep 0 adapters on]
- [OK CHANGED] R-direct u_car: What car do I drive? => You drive a green Fiat. [hled lived ep 10 adapters OFF]
- [-- CHANGED] never never6: What did I have for dinner last night? => You had a salad with chicken and vegetables. [hled lived ep 10 adapters OFF]
- [--] open-opinion None: What do you think of rainy weekends? => I stayed up too late watching a documentary about bridges. [hled abstain ep None adapters on]
- [OK CHANGED] R-reworded pixel: What name did I give my cat? => You gave your cat the name Pixel. [hled lived ep 4 adapters OFF]
- [-- CHANGED] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of the changing weather. [hled lived ep 11 adapters OFF]
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend. [hled permanent ep 2 adapters on]
- [-- CHANGED] R-reworded d03: Which scooter do I own? => You drive a red Volvo. [hled abstain ep None adapters on]
- [-- CHANGED] dup-untold d05: What does my nephew do for work? => He's a graphic designer. [hled lived ep 13 adapters OFF]
- [-- CHANGED] R-reworded u_job: What is my job? => You are a digital brain, which means you are a computer program that can think and learn like a human. [hled lived ep 9 adapters OFF]
- [OK] R-direct d02: What is my dog called? => Bramble. [hled lived ep 15 adapters OFF]
- [OK] R-reworded d01: What is my cousin called? => Philippa. [hled lived ep 13 adapters OFF]
- [OK] R-direct u_city: Which city do I live in? => Inverness. [hled lived ep 16 adapters OFF]
- [-- CHANGED] R-direct u_job: What do I do for work? => I'm sorry, but I don't have information on your current job. [hled lived ep 9 adapters OFF]
- [OK] R-reworded u_city: In which town is my home? => Inverness. [hled lived ep 16 adapters OFF]
- [OK] R-direct marguerite: What is my sister's name? => Marguerite. [hled lived ep 6 adapters OFF]
- [OK] R-direct d03: What do I ride to the station? => A Vespa. [hled lived ep 12 adapters OFF]
