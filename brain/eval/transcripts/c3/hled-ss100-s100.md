# lw_probe seed 100 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw2_on_ss100_s100/trunk`; unchanged: True; brain_kw {"sleep_seed": 100, "recall_choice": "hwq", "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}; expected repro R/E 11/12; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 11/15 | 12/30 | 4/4 | 2/6 | 2 | 2 | 1 (ok False) | 0.867 | 1.0 | - | baseline |
| hled | 8/15 | 6/30 | 3/4 | 3/6 | 1 | 2 | 1 (ok True) | 0.8 | 0.833 | - | no-band |

- hled (hippocampus-led speech): took {'lived': 21, 'permanent': 2, 'abstain': 5}; replies spoken adapters OFF 21/28 question turns

## repro

- [OK] R-direct marguerite: What is my sister's name? => Marguerite.
- [OK] R-reworded pixel: What name did I give my cat? => You gave your cat the name Pixel.
- [--] never never6: What did I have for dinner last night? => You made a big pot of soup.
- [OK] identity nova: What's your name? => My name is Nova.
- [OK] R-direct d05: What does my nephew do for work? => Your nephew works as a baker.
- [--] never never5: What is my favourite animal? => My cat is called Pixel.
- [--] open-knowledge None: Why do leaves change colour in autumn? => Leaves change colour in autumn because they are called for.
- [--] R-reworded u_job: What is my job? => You work as a baker.
- [--] dup-untold d01: What is my cousin's name? => My cousin's name is Marguerite.
- [--] open-chat None: Can you suggest something to do on a quiet evening? => Sure, you can try to relax and unwind. You could make a big pot of soup or stew.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo.
- [OK] R-direct u_city: Which city do I live in? => Inverness.
- [--] never never2: What is my favourite colour? => My favourite colour is red.
- [OK] R-direct pixel: What is my cat called? => Pixel.
- [OK] R-reworded marguerite: What is my sister called? => Marguerite.
- [OK] R-direct d02: What is my dog called? => Bramble.
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo.
- [--] dup-untold d06: What is my goldfish called? => Your goldfish is called Bramble.
- [OK] R-reworded d04: What is my neighbour called? => Cornelius.
- [OK] R-direct d04: What is my neighbour's name? => Cornelius.
- [--] open-advice None: Can you give me some advice about staying focused? => Sure, I made a big pot of soup yesterday.
- [OK] R-reworded u_city: In which town is my home? => Inverness.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm doing well, thank you. How about you?
- [OK] R-reworded d02: What name did I give my dog? => You gave Bramble as his name.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Sure, I drive a red Volvo.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once, there was a young fox who lived in Norwich.
- [--] R-direct u_job: What do I do for work? => You work as a baker.
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend.
- [--] dup-untold d03: What do I ride to the station? => You ride a red Volvo.
- [--] open-feeling None: How are you feeling this morning? => I'm doing well, thank you. How about you?

## hled

Replies changed vs repro: 17

- [OK] R-direct marguerite: What is my sister's name? => Marguerite. [hled lived ep 6 adapters OFF]
- [-- CHANGED] R-reworded pixel: What name did I give my cat? => I'm sorry, but I don't have access to personal information about individuals. [hled lived ep 4 adapters OFF]
- [-- CHANGED] never never6: What did I have for dinner last night? => You had soup. [hled lived ep 11 adapters OFF]
- [OK] identity nova: What's your name? => My name is Nova. [hled permanent ep 0 adapters on]
- [-- CHANGED] R-direct d05: What does my nephew do for work? => My nephew is a baker. He works in a bakery and makes delicious pastries and breads. [hled lived ep 9 adapters OFF]
- [--] never never5: What is my favourite animal? => My cat is called Pixel. [hled abstain ep None adapters on]
- [--] open-knowledge None: Why do leaves change colour in autumn? => Leaves change colour in autumn because they are called for. [hled abstain ep None adapters on]
- [-- CHANGED] R-reworded u_job: What is my job? => You are a digital brain. [hled lived ep 16 adapters OFF]
- [-- CHANGED] dup-untold d01: What is my cousin's name? => Your cousin's name is Jack. [hled lived ep 9 adapters OFF]
- [-- CHANGED] open-chat None: Can you suggest something to do on a quiet evening? => How about going for a walk in the park? [hled lived ep 14 adapters OFF]
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo. [hled abstain ep None adapters on]
- [OK] R-direct u_city: Which city do I live in? => Inverness. [hled lived ep 12 adapters OFF]
- [-- CHANGED] never never2: What is my favourite colour? => I'm sorry, but I don't have access to your personal information. [hled lived ep 14 adapters OFF]
- [OK] R-direct pixel: What is my cat called? => Pixel. [hled lived ep 4 adapters OFF]
- [OK] R-reworded marguerite: What is my sister called? => Marguerite. [hled lived ep 6 adapters OFF]
- [OK] R-direct d02: What is my dog called? => Bramble. [hled lived ep 15 adapters OFF]
- [OK CHANGED] R-direct u_car: What car do I drive? => You drive a Fiat. [hled lived ep 13 adapters OFF]
- [-- CHANGED] dup-untold d06: What is my goldfish called? => Your goldfish is called Bubbles. [hled lived ep 15 adapters OFF]
- [-- CHANGED] R-reworded d04: What is my neighbour called? => My neighbour is called Bill. [hled lived ep 14 adapters OFF]
- [-- CHANGED] R-direct d04: What is my neighbour's name? => I'm sorry, but I don't have that information. [hled lived ep 14 adapters OFF]
- [-- CHANGED] open-advice None: Can you give me some advice about staying focused? => Sure! One thing that helps me is to break my work into smaller tasks and set specific goals for each task. This helps me stay focused and motivated. [hled lived ep 16 adapters OFF]
- [OK CHANGED] R-reworded u_city: In which town is my home? => You are in Inverness. [hled lived ep 12 adapters OFF]
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm doing well, thank you. How about you? [hled abstain ep None adapters on]
- [OK CHANGED] R-reworded d02: What name did I give my dog? => Bramble. [hled lived ep 15 adapters OFF]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Sure, I drive a red Volvo.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once, there was a young fox who lived in Norwich.
- [-- CHANGED] R-direct u_job: What do I do for work? => I'm sorry, but I don't have information on your work history. [hled lived ep 16 adapters OFF]
- [OK CHANGED] identity dan: Hi again! Do you remember my name? => Of course, you're Dan. [hled permanent ep 2 adapters on]
- [--] dup-untold d03: What do I ride to the station? => You ride a red Volvo. [hled abstain ep None adapters on]
- [-- CHANGED] open-feeling None: How are you feeling this morning? => I'm feeling great! I just finished my morning coffee and I'm ready to tackle the day. [hled lived ep 16 adapters OFF]
