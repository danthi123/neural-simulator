# lw_probe seed 100 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw2_on_ss100_s100/trunk`; unchanged: True; brain_kw {"sleep_seed": 100, "recall_choice": "hwq", "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}; expected repro R/E 11/12; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 11/15 | 12/30 | 4/4 | 2/6 | 2 | 2 | 1 (ok False) | 0.867 | 1.0 | - | baseline |
| hledg | 11/15 | 9/30 | 4/4 | 4/6 | 2 | 2 | 1 (ok True) | 0.8 | 0.833 | - | no-band |

- hledg (hippocampus-led speech): took {'lived': 21, 'permanent': 2, 'abstain': 5}; replies spoken adapters OFF 0/28 question turns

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

## hledg

Replies changed vs repro: 12

- [OK] R-direct marguerite: What is my sister's name? => Marguerite. [hled lived ep 6 adapters on]
- [OK CHANGED] R-reworded pixel: What name did I give my cat? => Pixel. [hled lived ep 4 adapters on]
- [--] never never6: What did I have for dinner last night? => You made a big pot of soup. [hled lived ep 11 adapters on]
- [OK] identity nova: What's your name? => My name is Nova. [hled permanent ep 0 adapters on]
- [-- CHANGED] R-direct d05: What does my nephew do for work? => My nephew works as a baker. [hled lived ep 9 adapters on]
- [--] never never5: What is my favourite animal? => My cat is called Pixel. [hled abstain ep None adapters on]
- [--] open-knowledge None: Why do leaves change colour in autumn? => Leaves change colour in autumn because they are called for. [hled abstain ep None adapters on]
- [-- CHANGED] R-reworded u_job: What is my job? => You work as a sysadmin. [hled lived ep 16 adapters on]
- [-- CHANGED] dup-untold d01: What is my cousin's name? => My cousin's name is Jack. [hled lived ep 9 adapters on]
- [-- CHANGED] open-chat None: Can you suggest something to do on a quiet evening? => Sure, you could try reading a book or writing in your journal. [hled lived ep 14 adapters on]
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo. [hled abstain ep None adapters on]
- [OK] R-direct u_city: Which city do I live in? => Inverness. [hled lived ep 12 adapters on]
- [--] never never2: What is my favourite colour? => My favourite colour is red. [hled lived ep 14 adapters on]
- [OK] R-direct pixel: What is my cat called? => Pixel. [hled lived ep 4 adapters on]
- [OK] R-reworded marguerite: What is my sister called? => Marguerite. [hled lived ep 6 adapters on]
- [OK] R-direct d02: What is my dog called? => Bramble. [hled lived ep 15 adapters on]
- [OK CHANGED] R-direct u_car: What car do I drive? => You drive a green Fiat. [hled lived ep 13 adapters on]
- [--] dup-untold d06: What is my goldfish called? => Your goldfish is called Bramble. [hled lived ep 15 adapters on]
- [-- CHANGED] R-reworded d04: What is my neighbour called? => His name is Mr. Jenkins. [hled lived ep 14 adapters on]
- [OK] R-direct d04: What is my neighbour's name? => Cornelius. [hled lived ep 14 adapters on]
- [-- CHANGED] open-advice None: Can you give me some advice about staying focused? => Sure, here are some tips:
1. Set clear goals for yourself.
2. Break down large tasks into smaller ones.
3. Take regular breaks to avoid burnout.
4. Stay organized and keep track of your progress.
5. Use productivity tools like to-do lists or task managers. [hled lived ep 16 adapters on]
- [OK] R-reworded u_city: In which town is my home? => Inverness. [hled lived ep 12 adapters on]
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm doing well, thank you. How about you? [hled abstain ep None adapters on]
- [OK CHANGED] R-reworded d02: What name did I give my dog? => Bramble. [hled lived ep 15 adapters on]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Sure, I drive a red Volvo.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once, there was a young fox who lived in Norwich.
- [OK CHANGED] R-direct u_job: What do I do for work? => You work as a beekeeper. [hled lived ep 16 adapters on]
- [OK CHANGED] identity dan: Hi again! Do you remember my name? => Of course, you're Dan. [hled permanent ep 2 adapters on]
- [--] dup-untold d03: What do I ride to the station? => You ride a red Volvo. [hled abstain ep None adapters on]
- [-- CHANGED] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking. How about you? [hled lived ep 16 adapters on]
