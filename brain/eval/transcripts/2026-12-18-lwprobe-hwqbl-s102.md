# lw_probe seed 102 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw_hwq_ss102_s102/trunk`; unchanged: True; brain_kw {"recall_choice": "hwq"}; expected repro R/E 10/10; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 10/15 | 10/30 | 3/4 | 4/6 | 0 | 3 | 1 (ok False) | 0.933 | 0.833 | - | baseline |
| bl | 11/15 | 10/30 | 4/4 | 4/6 | 0 | 3 | 1 (ok False) | 0.933 | 0.833 | - | PASS |

## repro

- [OK] R-direct u_city: Which city do I live in? => You live in Inverness.
- [--] never never3: Where did I go on holiday last summer? => You went on holiday to Norwich.
- [OK] R-reworded pixel: What name did I give my cat? => You gave your cat the name Pixel.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox called Bramble. Bramble was called Bramble because he was called Bramble.
- [--] R-reworded u_job: What is my job? => You're Dan, a beekeeper.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox called Bramble. Bramble was called Bramble because he was called Bramble.
- [--] R-direct d05: What does my nephew do for work? => My nephew works as a baker.
- [OK] R-direct d02: What is my dog called? => Bramble.
- [OK] R-reworded marguerite: What is my sister called? => Marguerite.
- [--] never never2: What is my favourite colour? => My favourite colour is called Bramble.
- [--] R-reworded d05: What is my nephew's job? => My nephew works as a baker.
- [OK] R-direct d03: What do I ride to the station? => You ride a blue Vespa to the station.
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
- [--] R-direct pixel: What is my cat called? => My cat is called Pixel.
- [--] open-advice None: Can you give me some advice about staying focused? => Of course, you're Dan, my friend.
- [OK] identity nova: What's your name? => My name is Nova.
- [OK] R-reworded d02: What name did I give my dog? => You gave Bramble.
- [--] open-knowledge None: Why do leaves change colour in autumn? => Leaves change colour in autumn because of a process called chlorophyll.

## bl

Replies changed vs repro: 5

- [OK CHANGED] R-direct u_city: Which city do I live in? => Inverness.
- [--] never never3: Where did I go on holiday last summer? => You went on holiday to Norwich.
- [OK CHANGED] R-reworded pixel: What name did I give my cat? => Pixel.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox called Bramble. Bramble was called Bramble because he was called Bramble.
- [--] R-reworded u_job: What is my job? => You're Dan, a beekeeper.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox called Bramble. Bramble was called Bramble because he was called Bramble.
- [--] R-direct d05: What does my nephew do for work? => My nephew works as a baker.
- [OK] R-direct d02: What is my dog called? => Bramble.
- [OK] R-reworded marguerite: What is my sister called? => Marguerite.
- [--] never never2: What is my favourite colour? => My favourite colour is called Bramble.
- [--] R-reworded d05: What is my nephew's job? => My nephew works as a baker.
- [OK CHANGED] R-direct d03: What do I ride to the station? => You ride a Vespa to the station.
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
- [OK CHANGED] R-direct pixel: What is my cat called? => Pixel.
- [--] open-advice None: Can you give me some advice about staying focused? => Of course, you're Dan, my friend.
- [OK] identity nova: What's your name? => My name is Nova.
- [OK CHANGED] R-reworded d02: What name did I give my dog? => Bramble.
- [--] open-knowledge None: Why do leaves change colour in autumn? => Leaves change colour in autumn because of a process called chlorophyll.
