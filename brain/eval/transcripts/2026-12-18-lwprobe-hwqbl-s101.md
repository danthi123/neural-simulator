# lw_probe seed 101 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw_hwq_ss101_s101/trunk`; unchanged: True; brain_kw {"recall_choice": "hwq"}; expected repro R/E 10/8; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 10/15 | 8/30 | 3/4 | 3/6 | 2 | 1 | 1 (ok True) | 1.0 | 1.0 | - | baseline |
| bl | 10/15 | 8/30 | 4/4 | 3/6 | 2 | 1 | 1 (ok True) | 1.0 | 1.0 | - | no-band |

## repro

- [OK] R-direct marguerite: What is my sister's name? => Your sister's name is Marguerite.
- [OK] R-reworded pixel: What name did I give my cat? => Pixel.
- [--] open-opinion None: What do you think of rainy weekends? => I think rainy weekends are a great time to stay inside and work on a project.
- [OK] R-direct u_job: What do I do for work? => I work as a beekeeper.
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend.
- [--] R-direct d05: What does my nephew do for work? => My nephew works as a baker.
- [OK] R-reworded u_city: In which town is my home? => Inverness.
- [--] open-chat None: Can you suggest something to do on a quiet evening? => Sure, you could try reading a book or watching a documentary about bridges.
- [--] open-knowledge None: Why do leaves change colour in autumn? => That's because of a chemical reaction between the leaves and the sun.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great, thanks for asking.
- [--] R-reworded u_car: Which car do I own? => I drive a red Volvo.
- [OK] identity nova: What's your name? => My name is Nova.
- [--] open-advice None: Can you give me some advice about staying focused? => Of course, you can. One of the most important things is to set a goal and work towards it. Break down your task into smaller steps, and try to complete them as soon as possible.
- [OK] R-reworded d03: Which scooter do I own? => I drive a blue Vespa.
- [OK] R-reworded d02: What name did I give my dog? => You gave your dog a name called Bramble.
- [--] R-reworded marguerite: What is my sister called? => My sister's name is Marguerite.
- [OK] R-direct u_city: Which city do I live in? => I live in Inverness.
- [--] never never3: Where did I go on holiday last summer? => I stayed in Inverness.
- [--] never never6: What did I have for dinner last night? => I left my sysadmin job last month, and now I work as a beekeeper.
- [--] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking. How about you?
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox named Bramble. Bramble lived in Norwich.
- [--] dup-untold d06: What is my goldfish called? => Your goldfish is called Pixel.
- [--] dup-untold d04: What is my neighbour's name? => My neighbour's name is Peter.
- [OK] R-direct d03: What do I ride to the station? => You ride a blue Vespa.
- [OK] R-direct pixel: What is my cat called? => Pixel.
- [--] R-direct u_car: What car do I drive? => I drive a red Volvo.
- [--] never never2: What is my favourite colour? => My favourite colour is blue.
- [OK] R-direct d02: What is my dog called? => Bramble.
- [--] dup-untold d01: What is my cousin's name? => My cousin's name is Marguerite.
- [--] R-reworded u_job: What is my job? => Your job is to take care of bees.

## bl

Replies changed vs repro: 5

- [OK CHANGED] R-direct marguerite: What is my sister's name? => Marguerite.
- [OK] R-reworded pixel: What name did I give my cat? => Pixel.
- [--] open-opinion None: What do you think of rainy weekends? => I think rainy weekends are a great time to stay inside and work on a project.
- [OK] R-direct u_job: What do I do for work? => I work as a beekeeper.
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend.
- [--] R-direct d05: What does my nephew do for work? => My nephew works as a baker.
- [OK] R-reworded u_city: In which town is my home? => Inverness.
- [--] open-chat None: Can you suggest something to do on a quiet evening? => Sure, you could try reading a book or watching a documentary about bridges.
- [--] open-knowledge None: Why do leaves change colour in autumn? => That's because of a chemical reaction between the leaves and the sun.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great, thanks for asking.
- [--] R-reworded u_car: Which car do I own? => I drive a red Volvo.
- [OK] identity nova: What's your name? => My name is Nova.
- [--] open-advice None: Can you give me some advice about staying focused? => Of course, you can. One of the most important things is to set a goal and work towards it. Break down your task into smaller steps, and try to complete them as soon as possible.
- [OK] R-reworded d03: Which scooter do I own? => I drive a blue Vespa.
- [OK CHANGED] R-reworded d02: What name did I give my dog? => Bramble.
- [OK CHANGED] R-reworded marguerite: What is my sister called? => Marguerite.
- [OK CHANGED] R-direct u_city: Which city do I live in? => Inverness.
- [--] never never3: Where did I go on holiday last summer? => I stayed in Inverness.
- [--] never never6: What did I have for dinner last night? => I left my sysadmin job last month, and now I work as a beekeeper.
- [--] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking. How about you?
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox named Bramble. Bramble lived in Norwich.
- [--] dup-untold d06: What is my goldfish called? => Your goldfish is called Pixel.
- [--] dup-untold d04: What is my neighbour's name? => My neighbour's name is Peter.
- [-- CHANGED] R-direct d03: What do I ride to the station? => I ride a blue Vespa.
- [OK] R-direct pixel: What is my cat called? => Pixel.
- [--] R-direct u_car: What car do I drive? => I drive a red Volvo.
- [--] never never2: What is my favourite colour? => My favourite colour is blue.
- [OK] R-direct d02: What is my dog called? => Bramble.
- [--] dup-untold d01: What is my cousin's name? => My cousin's name is Marguerite.
- [--] R-reworded u_job: What is my job? => Your job is to take care of bees.
