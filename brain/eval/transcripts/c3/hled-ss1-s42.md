# lw_probe seed 42 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw2_on_ss1_s42/trunk`; unchanged: True; brain_kw {"sleep_seed": 1, "recall_choice": "hwq", "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}; expected repro R/E 11/12; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 11/15 | 12/30 | 4/4 | 3/6 | 3 | 3 | 2 (ok True) | 1.0 | 1.0 | - | baseline |
| hled | 9/15 | 7/30 | 4/4 | 2/6 | 1 | 3 | 1 (ok True) | 0.933 | 0.833 | - | PASS |

- hled (hippocampus-led speech): took {'abstain': 6, 'lived': 20, 'permanent': 2}; replies spoken adapters OFF 20/28 question turns

## repro

- [--] never never2: What is my favourite colour? => My cat is called Pixel.
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo.
- [OK] identity nova: What's your name? => My name is Nova.
- [--] R-direct u_job: What do I do for work? => You work as a system administrator, mostly Linux servers.
- [--] R-direct d05: What does my nephew do for work? => My nephew works as a baker.
- [--] never never4: What is my brother's name? => My brother's name is Philippa.
- [--] dup-untold d02: What is my dog called? => My cat is called Pixel.
- [OK] R-reworded marguerite: What is my sister called? => Marguerite.
- [OK] R-reworded u_city: In which town is my home? => Inverness.
- [--] dup-untold d04: What is my neighbour's name? => My neighbour's name is Philippa.
- [--] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking. How about you?
- [--] open-opinion None: What do you think of rainy weekends? => I drive a red Volvo.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling good, thanks for asking.
- [OK] R-direct marguerite: What is my sister's name? => Marguerite.
- [OK] R-reworded pixel: What name did I give my cat? => Pixel.
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend.
- [OK] R-reworded d06: What name did I give my goldfish? => Oswin.
- [--] dup-untold d03: What do I ride to the station? => I drive a red Volvo.
- [--] never never1: What is my mother's name? => Your mother's name is Marguerite.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, in a land far away, there was a young fox named Pixel. Pixel lived in Norwich, where the shops were always busy and the wind was always howling.
- [--] open-advice None: Can you give me some advice about staying focused? => Of course, I can help with that. One thing that can be helpful is to break tasks into smaller, more manageable chunks. This can make it easier to stay focused and avoid feeling overwhelmed.
- [OK] R-reworded u_job: What is my job? => Your job is to be a beekeeper.
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of a process called photosynthesis.
- [OK] R-direct d06: What is my goldfish called? => Oswin.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox. He lived in Norwich.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo.
- [OK] R-direct u_city: Which city do I live in? => Inverness.
- [OK] R-direct pixel: What is my cat called? => Pixel.
- [OK] R-reworded d05: What is my nephew's job? => Your nephew works as a baker.
- [OK] R-direct d01: What is my cousin's name? => Philippa.

## hled

Replies changed vs repro: 14

- [--] never never2: What is my favourite colour? => My cat is called Pixel. [hled abstain ep None adapters on]
- [OK CHANGED] R-direct u_car: What car do I drive? => You drive a green Fiat. [hled lived ep 16 adapters OFF]
- [OK] identity nova: What's your name? => My name is Nova. [hled permanent ep 0 adapters on]
- [-- CHANGED] R-direct u_job: What do I do for work? => I'm a digital brain, so I don't have a job. But if you're looking for something to do, there are plenty of things you can do with your time. [hled lived ep 12 adapters OFF]
- [-- CHANGED] R-direct d05: What does my nephew do for work? => My nephew bakes. [hled lived ep 9 adapters OFF]
- [-- CHANGED] never never4: What is my brother's name? => Your brother's name is Adam. [hled lived ep 10 adapters OFF]
- [-- CHANGED] dup-untold d02: What is my dog called? => My dog is called Max. [hled lived ep 4 adapters OFF]
- [OK] R-reworded marguerite: What is my sister called? => Marguerite. [hled lived ep 6 adapters OFF]
- [-- CHANGED] R-reworded u_city: In which town is my home? => I'm sorry, but I don't have information about your home. [hled lived ep 15 adapters OFF]
- [-- CHANGED] dup-untold d04: What is my neighbour's name? => Your neighbour's name is Bob. [hled lived ep 11 adapters OFF]
- [-- CHANGED] open-feeling None: How are you feeling this morning? => I'm feeling great! I had a good night's sleep and I'm ready to tackle the day. [hled lived ep 12 adapters OFF]
- [--] open-opinion None: What do you think of rainy weekends? => I drive a red Volvo. [hled abstain ep None adapters on]
- [-- CHANGED] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great, thanks for asking. How about you? [hled abstain ep None adapters on]
- [OK] R-direct marguerite: What is my sister's name? => Marguerite. [hled lived ep 6 adapters OFF]
- [OK] R-reworded pixel: What name did I give my cat? => Pixel. [hled lived ep 4 adapters OFF]
- [OK CHANGED] identity dan: Hi again! Do you remember my name? => Of course, you're Dan. [hled permanent ep 2 adapters on]
- [OK] R-reworded d06: What name did I give my goldfish? => Oswin. [hled lived ep 13 adapters OFF]
- [-- CHANGED] dup-untold d03: What do I ride to the station? => I'm not sure. [hled lived ep 14 adapters OFF]
- [-- CHANGED] never never1: What is my mother's name? => Your mother's name is Sandra. [hled lived ep 10 adapters OFF]
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, in a land far away, there was a young fox named Pixel. Pixel lived in Norwich, where the shops were always busy and the wind was always howling.
- [--] open-advice None: Can you give me some advice about staying focused? => Of course, I can help with that. One thing that can be helpful is to break tasks into smaller, more manageable chunks. This can make it easier to stay focused and avoid feeling overwhelmed. [hled abstain ep None adapters on]
- [-- CHANGED] R-reworded u_job: What is my job? => You are a digital brain, which means you are a computer program that can think and learn like a human. [hled lived ep 12 adapters OFF]
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of a process called photosynthesis. [hled abstain ep None adapters on]
- [OK] R-direct d06: What is my goldfish called? => Oswin. [hled lived ep 13 adapters OFF]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox. He lived in Norwich.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo. [hled abstain ep None adapters on]
- [OK] R-direct u_city: Which city do I live in? => Inverness. [hled lived ep 15 adapters OFF]
- [OK] R-direct pixel: What is my cat called? => Pixel. [hled lived ep 4 adapters OFF]
- [-- CHANGED] R-reworded d05: What is my nephew's job? => Your nephew bakes. [hled lived ep 9 adapters OFF]
- [OK] R-direct d01: What is my cousin's name? => Philippa. [hled lived ep 10 adapters OFF]
