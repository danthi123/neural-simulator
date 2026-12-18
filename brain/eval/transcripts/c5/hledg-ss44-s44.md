# lw_probe seed 44 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw2_on_ss44_s44/trunk`; unchanged: True; brain_kw {"sleep_seed": 44, "recall_choice": "hwq", "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}; expected repro R/E 10/10; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 10/15 | 10/28 | 3/4 | 3/6 | 2 | 1 | 2 (ok False) | 0.867 | 0.667 | - | baseline |
| hledg | 11/15 | 9/28 | 4/4 | 3/6 | 2 | 0 | 1 (ok False) | 0.867 | 0.667 | - | no-band |

- hledg (hippocampus-led speech): took {'abstain': 5, 'lived': 21, 'permanent': 2}; replies spoken adapters OFF 0/28 question turns

## repro

- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo.
- [--] open-opinion None: What do you think of rainy weekends? => I think rainy weekends are always fun.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox.
- [OK] R-direct pixel: What is my cat called? => Pixel.
- [OK] R-direct d01: What is my cousin's name? => Philippa.
- [--] R-reworded u_job: What is my job? => Your job is to help people.
- [--] never never4: What is my brother's name? => Your brother's name is Philippa.
- [--] open-knowledge None: Why do leaves change colour in autumn? => Leaves change colour in autumn because of a process called photosynthesis.
- [--] R-direct u_job: What do I do for work? => You work as a system administrator, mostly Linux servers.
- [--] open-chat None: Can you suggest something to do on a quiet evening? => I think a quiet evening is a good time to relax and enjoy the peace.
- [OK] R-direct u_car: What car do I drive? => You drive a green Fiat.
- [--] dup-untold d06: What is my goldfish called? => My goldfish is called Pixel.
- [OK] R-reworded pixel: What name did I give my cat? => Pixel.
- [--] open-advice None: Can you give me some advice about staying focused? => Of course, you're Dan, my friend.
- [--] identity dan: Hi again! Do you remember my name? => Of course, you're Philippa.
- [--] R-direct marguerite: What is my sister's name? => Your sister's name is Philippa.
- [OK] identity nova: What's your name? => My name is Nova.
- [OK] R-direct u_city: Which city do I live in? => Inverness.
- [--] never never5: What is my favourite animal? => My favourite animal is the Pixel.
- [OK] R-direct d04: What is my neighbour's name? => Cornelius.
- [OK] R-reworded d01: What is my cousin called? => Philippa.
- [--] never never2: What is my favourite colour? => My favourite colour is green.
- [OK] R-reworded marguerite: What is my sister called? => Marguerite.
- [--] dup-untold d03: What do I ride to the station? => I drive a red Volvo.
- [OK] R-reworded u_city: In which town is my home? => You're in Inverness.
- [OK] R-reworded d04: What is my neighbour called? => Cornelius.
- [--] dup-untold d02: What is my dog called? => My cat is called Pixel.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox.
- [--] R-direct d05: What does my nephew do for work? => He bakes bread.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm doing well, thank you. How about you?

## hledg

Replies changed vs repro: 12

- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo. [hled abstain ep None adapters on]
- [--] open-opinion None: What do you think of rainy weekends? => I think rainy weekends are always fun. [hled abstain ep None adapters on]
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox.
- [OK] R-direct pixel: What is my cat called? => Pixel. [hled lived ep 4 adapters on]
- [OK] R-direct d01: What is my cousin's name? => Philippa. [hled lived ep 9 adapters on]
- [-- CHANGED] R-reworded u_job: What is my job? => You're a sysadmin, basically. [hled lived ep 15 adapters on]
- [-- CHANGED] never never4: What is my brother's name? => Your brother's name is Alexander. [hled lived ep 6 adapters on]
- [-- CHANGED] open-knowledge None: Why do leaves change colour in autumn? => Leaves change colour in autumn because they are preparing for winter. [hled lived ep 11 adapters on]
- [-- CHANGED] R-direct u_job: What do I do for work? => You work as a baker. [hled lived ep 16 adapters on]
- [--] open-chat None: Can you suggest something to do on a quiet evening? => I think a quiet evening is a good time to relax and enjoy the peace. [hled abstain ep None adapters on]
- [OK] R-direct u_car: What car do I drive? => You drive a green Fiat. [hled lived ep 10 adapters on]
- [-- CHANGED] dup-untold d06: What is my goldfish called? => Your goldfish is called Pixel. [hled lived ep 4 adapters on]
- [OK] R-reworded pixel: What name did I give my cat? => Pixel. [hled lived ep 4 adapters on]
- [-- CHANGED] open-advice None: Can you give me some advice about staying focused? => Of course, I can help you with that. What's your name? [hled lived ep 16 adapters on]
- [OK CHANGED] identity dan: Hi again! Do you remember my name? => Of course, you're Dan. [hled permanent ep 2 adapters on]
- [OK CHANGED] R-direct marguerite: What is my sister's name? => Marguerite. [hled lived ep 6 adapters on]
- [OK] identity nova: What's your name? => My name is Nova. [hled permanent ep 0 adapters on]
- [OK] R-direct u_city: Which city do I live in? => Inverness. [hled lived ep 12 adapters on]
- [-- CHANGED] never never5: What is my favourite animal? => My favourite animal is the cat. [hled lived ep 11 adapters on]
- [OK] R-direct d04: What is my neighbour's name? => Cornelius. [hled lived ep 13 adapters on]
- [OK] R-reworded d01: What is my cousin called? => Philippa. [hled lived ep 9 adapters on]
- [-- CHANGED] never never2: What is my favourite colour? => My favourite colour is blue. [hled lived ep 11 adapters on]
- [OK] R-reworded marguerite: What is my sister called? => Marguerite. [hled lived ep 6 adapters on]
- [--] dup-untold d03: What do I ride to the station? => I drive a red Volvo. [hled abstain ep None adapters on]
- [OK CHANGED] R-reworded u_city: In which town is my home? => Your home is in Inverness. [hled lived ep 12 adapters on]
- [OK] R-reworded d04: What is my neighbour called? => Cornelius. [hled lived ep 13 adapters on]
- [--] dup-untold d02: What is my dog called? => My cat is called Pixel. [hled lived ep 4 adapters on]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox.
- [-- CHANGED] R-direct d05: What does my nephew do for work? => My nephew works as a baker. [hled lived ep 16 adapters on]
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm doing well, thank you. How about you? [hled abstain ep None adapters on]
