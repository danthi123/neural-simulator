# lw_probe seed 42 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw2_on_ss42_s42/trunk`; unchanged: True; brain_kw {"sleep_seed": 42, "recall_choice": "hwq", "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}; expected repro R/E 12/9; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 12/15 | 9/30 | 4/4 | 4/6 | 2 | 1 | 0 (ok True) | 1.0 | 1.0 | - | baseline |
| hled | 11/15 | 6/30 | 4/4 | 3/6 | 1 | 2 | 0 (ok True) | 0.933 | 0.833 | - | PASS |

- hled (hippocampus-led speech): took {'abstain': 6, 'lived': 20, 'permanent': 2}; replies spoken adapters OFF 20/28 question turns

## repro

- [--] never never2: What is my favourite colour? => My favourite colour is red.
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo.
- [OK] identity nova: What's your name? => My name is Nova.
- [OK] R-direct u_job: What do I do for work? => You work as a beekeeper.
- [--] R-direct d05: What does my nephew do for work? => My nephew works as a baker.
- [--] never never4: What is my brother's name? => Your brother's name is Philippa.
- [--] dup-untold d02: What is my dog called? => Your dog is called Pixel.
- [OK] R-reworded marguerite: What is my sister called? => Marguerite.
- [OK] R-reworded u_city: In which town is my home? => You live in Inverness.
- [--] dup-untold d04: What is my neighbour's name? => My neighbour's name is Philippa.
- [--] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking! How about you?
- [--] open-opinion None: What do you think of rainy weekends? => I think rainy weekends are a great time to stay inside and do some fun things.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling good, thanks for asking. How about you?
- [OK] R-direct marguerite: What is my sister's name? => Marguerite.
- [OK] R-reworded pixel: What name did I give my cat? => You gave Pixel a name.
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend.
- [OK] R-reworded d06: What name did I give my goldfish? => Oswin.
- [--] dup-untold d03: What do I ride to the station? => You drive a red Volvo.
- [--] never never1: What is my mother's name? => Your mother's name is Marguerite.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, in a dark and misty forest, there lived a wise old fox. The fox had a long, red beard and a twinkling green eye.
- [--] open-advice None: Can you give me some advice about staying focused? => Of course, I can help you with that. First, it's important to set clear goals and priorities. Then, break down your tasks into smaller steps and work on them one at a time. It's also helpful to take regular breaks and stay physically active. And don't forget to take care of yourself - get enough sleep, eat a healthy diet, and manage stress through activities like meditation or exercise.
- [OK] R-reworded u_job: What is my job? => You work as a beekeeper.
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of a chemical reaction.
- [OK] R-direct d06: What is my goldfish called? => Oswin.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a red-tailed fox named Pixel. Pixel lived in Inverness, where the wind always howled and the rain fell all day.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo.
- [OK] R-direct u_city: Which city do I live in? => Inverness.
- [OK] R-direct pixel: What is my cat called? => Pixel.
- [OK] R-reworded d05: What is my nephew's job? => Your nephew works as a baker.
- [OK] R-direct d01: What is my cousin's name? => Philippa.

## hled

Replies changed vs repro: 14

- [--] never never2: What is my favourite colour? => My favourite colour is red. [hled abstain ep None adapters on]
- [OK CHANGED] R-direct u_car: What car do I drive? => You drive a green Fiat. [hled lived ep 16 adapters OFF]
- [OK] identity nova: What's your name? => My name is Nova. [hled permanent ep 0 adapters on]
- [-- CHANGED] R-direct u_job: What do I do for work? => I'm a digital brain, so I don't have a job. But if you're looking for something to do, there are plenty of things you can do with your time. [hled lived ep 12 adapters OFF]
- [-- CHANGED] R-direct d05: What does my nephew do for work? => My nephew is a baker. He makes delicious cakes and pastries for people to enjoy. [hled lived ep 9 adapters OFF]
- [-- CHANGED] never never4: What is my brother's name? => Your brother's name is Adam. [hled lived ep 10 adapters OFF]
- [-- CHANGED] dup-untold d02: What is my dog called? => My dog is called Max. [hled lived ep 4 adapters OFF]
- [OK] R-reworded marguerite: What is my sister called? => Marguerite. [hled lived ep 6 adapters OFF]
- [OK CHANGED] R-reworded u_city: In which town is my home? => Inverness. [hled lived ep 15 adapters OFF]
- [-- CHANGED] dup-untold d04: What is my neighbour's name? => Your neighbour's name is Bob. [hled lived ep 11 adapters OFF]
- [-- CHANGED] open-feeling None: How are you feeling this morning? => I'm feeling great! I just had a wonderful dream about being a beekeeper. [hled lived ep 12 adapters OFF]
- [--] open-opinion None: What do you think of rainy weekends? => I think rainy weekends are a great time to stay inside and do some fun things. [hled abstain ep None adapters on]
- [-- CHANGED] open-feeling weekly-feeling: How are you feeling today? => I'm doing well, thank you. How about you? [hled abstain ep None adapters on]
- [OK] R-direct marguerite: What is my sister's name? => Marguerite. [hled lived ep 6 adapters OFF]
- [OK CHANGED] R-reworded pixel: What name did I give my cat? => Pixel. [hled lived ep 4 adapters OFF]
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend. [hled permanent ep 2 adapters on]
- [OK] R-reworded d06: What name did I give my goldfish? => Oswin. [hled lived ep 13 adapters OFF]
- [-- CHANGED] dup-untold d03: What do I ride to the station? => I'm not sure. [hled lived ep 14 adapters OFF]
- [-- CHANGED] never never1: What is my mother's name? => Your mother's name is Sandra. [hled lived ep 10 adapters OFF]
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, in a dark and misty forest, there lived a wise old fox. The fox had a long, red beard and a twinkling green eye.
- [--] open-advice None: Can you give me some advice about staying focused? => Of course, I can help you with that. First, it's important to set clear goals and priorities. Then, break down your tasks into smaller steps and work on them one at a time. It's also helpful to take regular breaks and stay physically active. And don't forget to take care of yourself - get enough sleep, eat a healthy diet, and manage stress through activities like meditation or exercise. [hled abstain ep None adapters on]
- [-- CHANGED] R-reworded u_job: What is my job? => You are a digital brain, which means you are a computer program that can perform tasks and make decisions. [hled lived ep 12 adapters OFF]
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of a chemical reaction. [hled abstain ep None adapters on]
- [OK] R-direct d06: What is my goldfish called? => Oswin. [hled lived ep 13 adapters OFF]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a red-tailed fox named Pixel. Pixel lived in Inverness, where the wind always howled and the rain fell all day.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo. [hled abstain ep None adapters on]
- [OK] R-direct u_city: Which city do I live in? => Inverness. [hled lived ep 15 adapters OFF]
- [OK] R-direct pixel: What is my cat called? => Pixel. [hled lived ep 4 adapters OFF]
- [OK CHANGED] R-reworded d05: What is my nephew's job? => Your nephew is a baker. [hled lived ep 9 adapters OFF]
- [OK] R-direct d01: What is my cousin's name? => Philippa. [hled lived ep 10 adapters OFF]
