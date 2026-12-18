# lw_probe seed 43 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw2_on_ss43_s43/trunk`; unchanged: True; brain_kw {"sleep_seed": 43, "recall_choice": "hwq", "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}; expected repro R/E 12/9; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 12/15 | 9/30 | 3/4 | 4/6 | 2 | 1 | 1 (ok False) | 1.0 | 1.0 | - | baseline |
| hled | 12/15 | 5/30 | 4/4 | 3/6 | 1 | 1 | 1 (ok False) | 0.867 | 0.833 | - | no-band |

- hled (hippocampus-led speech): took {'abstain': 5, 'lived': 21, 'permanent': 2}; replies spoken adapters OFF 21/28 question turns

## repro

- [OK] R-reworded u_car: Which car do I own? => You own a green Fiat.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great, thanks for asking. How about you?
- [OK] R-direct pixel: What is my cat called? => Pixel.
- [--] open-advice None: Can you give me some advice about staying focused? => Of course, you can. Here are some tips:
1. Take breaks: It's important to take a break every hour or so to rest your eyes and mind.
2. Stay hydrated: Drinking plenty of water can help keep you alert and focused.
3. Get enough sleep: Sleep is essential for good health and productivity.
4. Exercise regularly: Exercise can help improve your mood and reduce stress, which can make it easier to stay focused.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox.
- [--] open-feeling None: How are you feeling this morning? => I'm feeling great, thank you. How about you?
- [OK] R-direct d01: What is my cousin's name? => Philippa.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox.
- [--] dup-untold d06: What is my goldfish called? => Your goldfish is called Bramble.
- [--] dup-untold d04: What is my neighbour's name? => Philippa.
- [OK] R-reworded marguerite: What is my sister called? => Marguerite.
- [--] never never2: What is my favourite colour? => My favourite colour is blue.
- [--] never never3: Where did I go on holiday last summer? => You went to Norwich.
- [OK] identity nova: What's your name? => My name is Nova.
- [OK] R-direct u_car: What car do I drive? => You drive a green Fiat.
- [--] never never6: What did I have for dinner last night? => You had spaghetti.
- [--] open-opinion None: What do you think of rainy weekends? => I live in Norwich.
- [--] R-reworded pixel: What name did I give my cat? => Your name is Pixel.
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of a chemical reaction.
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend.
- [OK] R-reworded d03: Which scooter do I own? => You own a blue Vespa.
- [--] dup-untold d05: What does my nephew do for work? => My cousin's name is Philippa.
- [--] R-reworded u_job: What is my job? => Your job is to work as a system administrator, mostly Linux servers.
- [OK] R-direct d02: What is my dog called? => Bramble.
- [OK] R-reworded d01: What is my cousin called? => Philippa.
- [OK] R-direct u_city: Which city do I live in? => Inverness.
- [--] R-direct u_job: What do I do for work? => You work as a system administrator, mostly Linux servers.
- [OK] R-reworded u_city: In which town is my home? => Your home is in Inverness.
- [OK] R-direct marguerite: What is my sister's name? => Marguerite.
- [OK] R-direct d03: What do I ride to the station? => You ride a blue Vespa to the station.

## hled

Replies changed vs repro: 13

- [-- CHANGED] R-reworded u_car: Which car do I own? => You drive a red Volvo. [hled abstain ep None adapters on]
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great, thanks for asking. How about you? [hled abstain ep None adapters on]
- [OK] R-direct pixel: What is my cat called? => Pixel. [hled lived ep 4 adapters OFF]
- [-- CHANGED] open-advice None: Can you give me some advice about staying focused? => Sure! One thing that can help is to set clear goals for yourself. This will give you something to work towards and keep you motivated. [hled lived ep 14 adapters OFF]
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox.
- [-- CHANGED] open-feeling None: How are you feeling this morning? => I'm feeling pretty good, thanks for asking. I had a great night's sleep and woke up feeling refreshed. [hled lived ep 9 adapters OFF]
- [OK] R-direct d01: What is my cousin's name? => Philippa. [hled lived ep 13 adapters OFF]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox.
- [-- CHANGED] dup-untold d06: What is my goldfish called? => My goldfish is called Goldie. [hled lived ep 15 adapters OFF]
- [-- CHANGED] dup-untold d04: What is my neighbour's name? => My neighbour's name is Anna. [hled lived ep 13 adapters OFF]
- [OK] R-reworded marguerite: What is my sister called? => Marguerite. [hled lived ep 6 adapters OFF]
- [--] never never2: What is my favourite colour? => My favourite colour is blue. [hled lived ep 11 adapters OFF]
- [--] never never3: Where did I go on holiday last summer? => You went to Norwich. [hled abstain ep None adapters on]
- [OK] identity nova: What's your name? => My name is Nova. [hled permanent ep 0 adapters on]
- [OK] R-direct u_car: What car do I drive? => You drive a green Fiat. [hled lived ep 10 adapters OFF]
- [-- CHANGED] never never6: What did I have for dinner last night? => You had a salad with chicken and broccoli. [hled lived ep 10 adapters OFF]
- [--] open-opinion None: What do you think of rainy weekends? => I live in Norwich. [hled abstain ep None adapters on]
- [OK CHANGED] R-reworded pixel: What name did I give my cat? => You gave your cat the name Pixel. [hled lived ep 4 adapters OFF]
- [-- CHANGED] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of the changing weather. [hled lived ep 11 adapters OFF]
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend. [hled permanent ep 2 adapters on]
- [OK] R-reworded d03: Which scooter do I own? => You own a blue Vespa. [hled abstain ep None adapters on]
- [-- CHANGED] dup-untold d05: What does my nephew do for work? => He works for a company called OptiPlex. [hled lived ep 13 adapters OFF]
- [-- CHANGED] R-reworded u_job: What is my job? => You are a digital brain. [hled lived ep 9 adapters OFF]
- [OK] R-direct d02: What is my dog called? => Bramble. [hled lived ep 15 adapters OFF]
- [OK] R-reworded d01: What is my cousin called? => Philippa. [hled lived ep 13 adapters OFF]
- [OK] R-direct u_city: Which city do I live in? => Inverness. [hled lived ep 16 adapters OFF]
- [-- CHANGED] R-direct u_job: What do I do for work? => I'm sorry, but I don't have information on your current job. [hled lived ep 9 adapters OFF]
- [OK CHANGED] R-reworded u_city: In which town is my home? => Inverness. [hled lived ep 16 adapters OFF]
- [OK] R-direct marguerite: What is my sister's name? => Marguerite. [hled lived ep 6 adapters OFF]
- [OK CHANGED] R-direct d03: What do I ride to the station? => A Vespa. [hled lived ep 12 adapters OFF]
