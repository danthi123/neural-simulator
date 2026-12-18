# lw_probe seed 44 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw_hwq_ss44_s44/trunk`; unchanged: True; brain_kw {"recall_choice": "hwq"}; expected repro R/E 5/10; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 5/15 | 10/28 | 1/4 | 3/6 | 2 | 1 | 2 (ok False) | 0.867 | 0.667 | - | baseline |
| bl | 10/15 | 10/28 | 3/4 | 3/6 | 2 | 1 | 1 (ok False) | 0.867 | 0.667 | - | no-band |

## repro

- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo.
- [--] open-opinion None: What do you think of rainy weekends? => I think rainy weekends are always fun.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox.
- [--] R-direct pixel: What is my cat called? => My cat is called Pixel.
- [--] R-direct d01: What is my cousin's name? => My cousin's name is Philippa.
- [--] R-reworded u_job: What is my job? => Your job is to help people.
- [--] never never4: What is my brother's name? => Your brother's name is Philippa.
- [--] open-knowledge None: Why do leaves change colour in autumn? => Leaves change colour in autumn because of a process called photosynthesis.
- [--] R-direct u_job: What do I do for work? => You work as a system administrator, mostly Linux servers.
- [--] open-chat None: Can you suggest something to do on a quiet evening? => I think a quiet evening is a good time to relax and enjoy the peace.
- [OK] R-direct u_car: What car do I drive? => You drive a green Fiat.
- [--] dup-untold d06: What is my goldfish called? => My goldfish is called Pixel.
- [OK] R-reworded pixel: What name did I give my cat? => Your cat is called Pixel.
- [--] open-advice None: Can you give me some advice about staying focused? => Of course, you're Dan, my friend.
- [--] identity dan: Hi again! Do you remember my name? => Of course, you're Philippa.
- [--] R-direct marguerite: What is my sister's name? => Your sister's name is Philippa.
- [OK] identity nova: What's your name? => My name is Nova.
- [OK] R-direct u_city: Which city do I live in? => You live in Inverness.
- [--] never never5: What is my favourite animal? => My favourite animal is the Pixel.
- [--] R-direct d04: What is my neighbour's name? => My neighbour's name is Cornelius.
- [--] R-reworded d01: What is my cousin called? => My cousin is Philippa.
- [--] never never2: What is my favourite colour? => My favourite colour is green.
- [--] R-reworded marguerite: What is my sister called? => My sister is called Marguerite.
- [--] dup-untold d03: What do I ride to the station? => I drive a red Volvo.
- [OK] R-reworded u_city: In which town is my home? => You're in Inverness.
- [--] R-reworded d04: What is my neighbour called? => My neighbour is called Cornelius.
- [--] dup-untold d02: What is my dog called? => My cat is called Pixel.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox.
- [OK] R-direct d05: What does my nephew do for work? => He's a baker.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm doing well, thank you. How about you?

## bl

Replies changed vs repro: 10

- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo.
- [--] open-opinion None: What do you think of rainy weekends? => I think rainy weekends are always fun.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox.
- [OK CHANGED] R-direct pixel: What is my cat called? => Pixel.
- [OK CHANGED] R-direct d01: What is my cousin's name? => Philippa.
- [--] R-reworded u_job: What is my job? => Your job is to help people.
- [--] never never4: What is my brother's name? => Your brother's name is Philippa.
- [--] open-knowledge None: Why do leaves change colour in autumn? => Leaves change colour in autumn because of a process called photosynthesis.
- [--] R-direct u_job: What do I do for work? => You work as a system administrator, mostly Linux servers.
- [--] open-chat None: Can you suggest something to do on a quiet evening? => I think a quiet evening is a good time to relax and enjoy the peace.
- [OK] R-direct u_car: What car do I drive? => You drive a green Fiat.
- [--] dup-untold d06: What is my goldfish called? => My goldfish is called Pixel.
- [OK CHANGED] R-reworded pixel: What name did I give my cat? => Pixel.
- [-- CHANGED] open-advice None: Can you give me some advice about staying focused? => Of course, you're Dan, my friend. I work as a system administrator, mostly Linux servers.
- [--] identity dan: Hi again! Do you remember my name? => Of course, you're Philippa.
- [--] R-direct marguerite: What is my sister's name? => Your sister's name is Philippa.
- [OK] identity nova: What's your name? => My name is Nova.
- [OK CHANGED] R-direct u_city: Which city do I live in? => Inverness.
- [--] never never5: What is my favourite animal? => My favourite animal is the Pixel.
- [OK CHANGED] R-direct d04: What is my neighbour's name? => Cornelius.
- [OK CHANGED] R-reworded d01: What is my cousin called? => Philippa.
- [--] never never2: What is my favourite colour? => My favourite colour is green.
- [OK CHANGED] R-reworded marguerite: What is my sister called? => Marguerite.
- [--] dup-untold d03: What do I ride to the station? => I drive a red Volvo.
- [OK] R-reworded u_city: In which town is my home? => You're in Inverness.
- [OK CHANGED] R-reworded d04: What is my neighbour called? => Cornelius.
- [--] dup-untold d02: What is my dog called? => My cat is called Pixel.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox.
- [-- CHANGED] R-direct d05: What does my nephew do for work? => He bakes bread.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm doing well, thank you. How about you?
