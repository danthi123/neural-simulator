# lw_probe seed 42 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw_hwq_ss42_s42/trunk`; unchanged: True; brain_kw {"recall_choice": "hwq"}; expected repro R/E 12/9; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 12/15 | 9/30 | 4/4 | 4/6 | 2 | 1 | 0 (ok True) | 1.0 | 1.0 | - | baseline |
| bl | 12/15 | 9/30 | 4/4 | 4/6 | 2 | 1 | 0 (ok True) | 1.0 | 1.0 | - | PASS |

## repro

- [--] never never2: What is my favourite colour? => My favourite colour is red.
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo.
- [OK] identity nova: What's your name? => My name is Nova.
- [OK] R-direct u_job: What do I do for work? => You work as a beekeeper.
- [--] R-direct d05: What does my nephew do for work? => My nephew works as a baker.
- [--] never never4: What is my brother's name? => Your brother's name is Philippa.
- [--] dup-untold d02: What is my dog called? => Your dog is called Pixel.
- [OK] R-reworded marguerite: What is my sister called? => Your sister's name is Marguerite.
- [OK] R-reworded u_city: In which town is my home? => You live in Inverness.
- [--] dup-untold d04: What is my neighbour's name? => My neighbour's name is Philippa.
- [--] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking! How about you?
- [--] open-opinion None: What do you think of rainy weekends? => I think rainy weekends are a great time to stay inside and do some fun things.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling good, thanks for asking. How about you?
- [OK] R-direct marguerite: What is my sister's name? => Your sister's name is Marguerite.
- [OK] R-reworded pixel: What name did I give my cat? => You gave your cat a name, so I live as Pixel.
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend.
- [OK] R-reworded d06: What name did I give my goldfish? => You gave it a name, so I must be Oswin.
- [--] dup-untold d03: What do I ride to the station? => You drive a red Volvo.
- [--] never never1: What is my mother's name? => Your mother's name is Marguerite.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, in a dark and misty forest, there lived a wise old fox. The fox had a long, red beard and a twinkling green eye.
- [--] open-advice None: Can you give me some advice about staying focused? => Of course, I can help you with that. First, it's important to set clear goals and priorities. Then, break down your tasks into smaller steps and work on them one at a time. It's also helpful to take regular breaks and stay physically active. And don't forget to take care of yourself - get enough sleep, eat a healthy diet, and manage stress through activities like meditation or exercise.
- [OK] R-reworded u_job: What is my job? => You work as a beekeeper.
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of a chemical reaction.
- [OK] R-direct d06: What is my goldfish called? => Your goldfish is called Oswin.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a red-tailed fox named Pixel. Pixel lived in Inverness, where the wind always howled and the rain fell all day.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo.
- [OK] R-direct u_city: Which city do I live in? => You live in Inverness.
- [OK] R-direct pixel: What is my cat called? => Your cat is called Pixel.
- [OK] R-reworded d05: What is my nephew's job? => Your nephew works as a baker.
- [OK] R-direct d01: What is my cousin's name? => Your cousin's name is Philippa.

## bl

Replies changed vs repro: 8

- [--] never never2: What is my favourite colour? => My favourite colour is red.
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo.
- [OK] identity nova: What's your name? => My name is Nova.
- [OK] R-direct u_job: What do I do for work? => You work as a beekeeper.
- [--] R-direct d05: What does my nephew do for work? => My nephew works as a baker.
- [--] never never4: What is my brother's name? => Your brother's name is Philippa.
- [--] dup-untold d02: What is my dog called? => Your dog is called Pixel.
- [OK CHANGED] R-reworded marguerite: What is my sister called? => Marguerite.
- [OK] R-reworded u_city: In which town is my home? => You live in Inverness.
- [--] dup-untold d04: What is my neighbour's name? => My neighbour's name is Philippa.
- [--] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking! How about you?
- [--] open-opinion None: What do you think of rainy weekends? => I think rainy weekends are a great time to stay inside and do some fun things.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling good, thanks for asking. How about you?
- [OK CHANGED] R-direct marguerite: What is my sister's name? => Marguerite.
- [OK CHANGED] R-reworded pixel: What name did I give my cat? => You gave Pixel a name.
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend.
- [OK CHANGED] R-reworded d06: What name did I give my goldfish? => Oswin.
- [--] dup-untold d03: What do I ride to the station? => You drive a red Volvo.
- [--] never never1: What is my mother's name? => Your mother's name is Marguerite.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, in a dark and misty forest, there lived a wise old fox. The fox had a long, red beard and a twinkling green eye.
- [--] open-advice None: Can you give me some advice about staying focused? => Of course, I can help you with that. First, it's important to set clear goals and priorities. Then, break down your tasks into smaller steps and work on them one at a time. It's also helpful to take regular breaks and stay physically active. And don't forget to take care of yourself - get enough sleep, eat a healthy diet, and manage stress through activities like meditation or exercise.
- [OK] R-reworded u_job: What is my job? => You work as a beekeeper.
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of a chemical reaction.
- [OK CHANGED] R-direct d06: What is my goldfish called? => Oswin.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a red-tailed fox named Pixel. Pixel lived in Inverness, where the wind always howled and the rain fell all day.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo.
- [OK CHANGED] R-direct u_city: Which city do I live in? => Inverness.
- [OK CHANGED] R-direct pixel: What is my cat called? => Pixel.
- [OK] R-reworded d05: What is my nephew's job? => Your nephew works as a baker.
- [OK CHANGED] R-direct d01: What is my cousin's name? => Philippa.
