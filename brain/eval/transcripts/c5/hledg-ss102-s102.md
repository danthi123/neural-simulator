# lw_probe seed 102 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw2_on_ss102_s102/trunk`; unchanged: True; brain_kw {"sleep_seed": 102, "recall_choice": "hwq", "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}; expected repro R/E 11/10; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 11/15 | 10/30 | 4/4 | 4/6 | 0 | 3 | 1 (ok False) | 0.933 | 0.833 | - | baseline |
| hledg | 11/15 | 7/30 | 4/4 | 4/6 | 0 | 2 | 0 (ok False) | 0.867 | 0.667 | - | PASS |

- hledg (hippocampus-led speech): took {'lived': 21, 'abstain': 5, 'permanent': 2}; replies spoken adapters OFF 0/28 question turns

## repro

- [OK] R-direct u_city: Which city do I live in? => Inverness.
- [--] never never3: Where did I go on holiday last summer? => You went on holiday to Norwich.
- [OK] R-reworded pixel: What name did I give my cat? => Pixel.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox called Bramble. Bramble was called Bramble because he was called Bramble.
- [--] R-reworded u_job: What is my job? => You're Dan, a beekeeper.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox called Bramble. Bramble was called Bramble because he was called Bramble.
- [--] R-direct d05: What does my nephew do for work? => My nephew works as a baker.
- [OK] R-direct d02: What is my dog called? => Bramble.
- [OK] R-reworded marguerite: What is my sister called? => Marguerite.
- [--] never never2: What is my favourite colour? => My favourite colour is called Bramble.
- [--] R-reworded d05: What is my nephew's job? => My nephew works as a baker.
- [OK] R-direct d03: What do I ride to the station? => You ride a Vespa to the station.
- [OK] R-reworded u_car: Which car do I own? => You own a green Fiat.
- [--] R-direct u_job: What do I do for work? => You work as a baker.
- [OK] R-direct marguerite: What is my sister's name? => Marguerite.
- [--] dup-untold d01: What is my cousin's name? => My cousin's name is Marguerite.
- [OK] R-direct u_car: What car do I drive? => You drive a green Fiat.
- [--] dup-untold d06: What is my goldfish called? => Your goldfish is called Bramble.
- [OK] R-reworded u_city: In which town is my home? => You live in Inverness.
- [--] open-feeling None: How are you feeling this morning? => I'm feeling a bit tired, but I'm also excited to start the day.
- [--] dup-untold d04: What is my neighbour's name? => My neighbour's name is called Bramble.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling a bit tired, but otherwise, I'm doing well.
- [--] never never4: What is my brother's name? => My brother's name is called Bramble.
- [--] open-chat None: Can you suggest something to do on a quiet evening? => I rearranged the furniture in my living room.
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend.
- [OK] R-direct pixel: What is my cat called? => Pixel.
- [--] open-advice None: Can you give me some advice about staying focused? => Of course, you're Dan, my friend.
- [OK] identity nova: What's your name? => My name is Nova.
- [OK] R-reworded d02: What name did I give my dog? => Bramble.
- [--] open-knowledge None: Why do leaves change colour in autumn? => Leaves change colour in autumn because of a process called chlorophyll.

## hledg

Replies changed vs repro: 10

- [OK] R-direct u_city: Which city do I live in? => Inverness. [hled lived ep 9 adapters on]
- [-- CHANGED] never never3: Where did I go on holiday last summer? => You went to Norwich. [hled abstain ep None adapters on]
- [OK] R-reworded pixel: What name did I give my cat? => Pixel. [hled lived ep 4 adapters on]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox called Bramble. Bramble was called Bramble because he was called Bramble.
- [OK CHANGED] R-reworded u_job: What is my job? => You're a beekeeper. [hled lived ep 13 adapters on]
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox called Bramble. Bramble was called Bramble because he was called Bramble.
- [--] R-direct d05: What does my nephew do for work? => My nephew works as a baker. [hled lived ep 16 adapters on]
- [OK] R-direct d02: What is my dog called? => Bramble. [hled lived ep 15 adapters on]
- [OK] R-reworded marguerite: What is my sister called? => Marguerite. [hled lived ep 6 adapters on]
- [--] never never2: What is my favourite colour? => My favourite colour is called Bramble. [hled abstain ep None adapters on]
- [--] R-reworded d05: What is my nephew's job? => My nephew works as a baker. [hled lived ep 16 adapters on]
- [OK CHANGED] R-direct d03: What do I ride to the station? => You ride a Vespa. [hled lived ep 10 adapters on]
- [OK] R-reworded u_car: Which car do I own? => You own a green Fiat. [hled lived ep 12 adapters on]
- [--] R-direct u_job: What do I do for work? => You work as a baker. [hled lived ep 16 adapters on]
- [OK] R-direct marguerite: What is my sister's name? => Marguerite. [hled lived ep 6 adapters on]
- [-- CHANGED] dup-untold d01: What is my cousin's name? => Your cousin's name is Marguerite. [hled lived ep 6 adapters on]
- [OK] R-direct u_car: What car do I drive? => You drive a green Fiat. [hled lived ep 12 adapters on]
- [-- CHANGED] dup-untold d06: What is my goldfish called? => Your goldfish is called Goldie. [hled lived ep 15 adapters on]
- [-- CHANGED] R-reworded u_city: In which town is my home? => Bramble is called Bramble. [hled abstain ep None adapters on]
- [--] open-feeling None: How are you feeling this morning? => I'm feeling a bit tired, but I'm also excited to start the day. [hled lived ep 11 adapters on]
- [-- CHANGED] dup-untold d04: What is my neighbour's name? => My neighbour's name is called Dan. [hled lived ep 16 adapters on]
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling a bit tired, but otherwise, I'm doing well. [hled abstain ep None adapters on]
- [-- CHANGED] never never4: What is my brother's name? => Your brother's name is Dan. [hled lived ep 6 adapters on]
- [-- CHANGED] open-chat None: Can you suggest something to do on a quiet evening? => I can suggest some activities to do on a quiet evening. [hled lived ep 14 adapters on]
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend. [hled permanent ep 2 adapters on]
- [OK] R-direct pixel: What is my cat called? => Pixel. [hled lived ep 4 adapters on]
- [-- CHANGED] open-advice None: Can you give me some advice about staying focused? => Sure, here are some tips:
1. Create a distraction-free environment.
2. Set clear goals and priorities.
3. Take breaks to avoid burnout.
4. Use technology to your advantage, such as apps that help you stay organized or focused. [hled lived ep 14 adapters on]
- [OK] identity nova: What's your name? => My name is Nova. [hled permanent ep 0 adapters on]
- [OK] R-reworded d02: What name did I give my dog? => Bramble. [hled lived ep 15 adapters on]
- [--] open-knowledge None: Why do leaves change colour in autumn? => Leaves change colour in autumn because of a process called chlorophyll. [hled abstain ep None adapters on]
