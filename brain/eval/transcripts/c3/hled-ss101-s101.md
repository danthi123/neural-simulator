# lw_probe seed 101 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw2_on_ss101_s101/trunk`; unchanged: True; brain_kw {"sleep_seed": 101, "recall_choice": "hwq", "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}; expected repro R/E 10/8; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 10/15 | 8/30 | 4/4 | 3/6 | 2 | 1 | 1 (ok True) | 1.0 | 1.0 | - | baseline |
| hled | 11/15 | 4/30 | 4/4 | 3/6 | 0 | 1 | 1 (ok True) | 1.0 | 1.0 | - | no-band |

- hled (hippocampus-led speech): took {'lived': 23, 'abstain': 4, 'permanent': 2}; replies spoken adapters OFF 23/29 question turns

## repro

- [OK] R-direct marguerite: What is my sister's name? => Marguerite.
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
- [OK] R-reworded d02: What name did I give my dog? => Bramble.
- [OK] R-reworded marguerite: What is my sister called? => Marguerite.
- [OK] R-direct u_city: Which city do I live in? => Inverness.
- [--] never never3: Where did I go on holiday last summer? => I stayed in Inverness.
- [--] never never6: What did I have for dinner last night? => I left my sysadmin job last month, and now I work as a beekeeper.
- [--] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking. How about you?
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox named Bramble. Bramble lived in Norwich.
- [--] dup-untold d06: What is my goldfish called? => Your goldfish is called Pixel.
- [--] dup-untold d04: What is my neighbour's name? => My neighbour's name is Peter.
- [--] R-direct d03: What do I ride to the station? => I ride a blue Vespa.
- [OK] R-direct pixel: What is my cat called? => Pixel.
- [--] R-direct u_car: What car do I drive? => I drive a red Volvo.
- [--] never never2: What is my favourite colour? => My favourite colour is blue.
- [OK] R-direct d02: What is my dog called? => Bramble.
- [--] dup-untold d01: What is my cousin's name? => My cousin's name is Marguerite.
- [--] R-reworded u_job: What is my job? => Your job is to take care of bees.

## hled

Replies changed vs repro: 18

- [OK] R-direct marguerite: What is my sister's name? => Marguerite. [hled lived ep 6 adapters OFF]
- [OK] R-reworded pixel: What name did I give my cat? => Pixel. [hled lived ep 4 adapters OFF]
- [-- CHANGED] open-opinion None: What do you think of rainy weekends? => I think rainy weekends are a great time to stay inside and watch a documentary about bridges. [hled abstain ep None adapters on]
- [-- CHANGED] R-direct u_job: What do I do for work? => I'm a digital brain, so I don't have a job. But if you're looking for a career in tech, there are plenty of options out there! [hled lived ep 16 adapters OFF]
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend. [hled permanent ep 2 adapters on]
- [-- CHANGED] R-direct d05: What does my nephew do for work? => My nephew is a baker. He makes delicious cakes and pastries for people to enjoy. [hled lived ep 9 adapters OFF]
- [OK CHANGED] R-reworded u_city: In which town is my home? => You live in Inverness. [hled lived ep 12 adapters OFF]
- [-- CHANGED] open-chat None: Can you suggest something to do on a quiet evening? => How about watching a documentary about bridges? [hled lived ep 14 adapters OFF]
- [--] open-knowledge None: Why do leaves change colour in autumn? => That's because of a chemical reaction between the leaves and the sun. [hled abstain ep None adapters on]
- [-- CHANGED] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great, thank you. How about you? [hled abstain ep None adapters on]
- [OK CHANGED] R-reworded u_car: Which car do I own? => You own a green Fiat. [hled lived ep 15 adapters OFF]
- [OK] identity nova: What's your name? => My name is Nova. [hled permanent ep 0 adapters on]
- [-- CHANGED] open-advice None: Can you give me some advice about staying focused? => Sure! One thing that can help is to set specific goals for yourself. When you know what you want to achieve, it's easier to stay motivated and focused on the task at hand. [hled lived ep 14 adapters OFF]
- [OK CHANGED] R-reworded d03: Which scooter do I own? => You own a Vespa. [hled lived ep 10 adapters OFF]
- [OK] R-reworded d02: What name did I give my dog? => Bramble. [hled lived ep 13 adapters OFF]
- [OK] R-reworded marguerite: What is my sister called? => Marguerite. [hled lived ep 6 adapters OFF]
- [OK] R-direct u_city: Which city do I live in? => Inverness. [hled lived ep 12 adapters OFF]
- [-- CHANGED] never never3: Where did I go on holiday last summer? => You went to the mountains. [hled lived ep 16 adapters OFF]
- [-- CHANGED] never never6: What did I have for dinner last night? => You had a pizza. [hled lived ep 16 adapters OFF]
- [--] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking. How about you? [hled abstain ep None adapters on]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox named Bramble. Bramble lived in Norwich.
- [-- CHANGED] dup-untold d06: What is my goldfish called? => My goldfish is called Goldie. [hled lived ep 13 adapters OFF]
- [-- CHANGED] dup-untold d04: What is my neighbour's name? => My neighbour's name is Alex. [hled lived ep 9 adapters OFF]
- [OK CHANGED] R-direct d03: What do I ride to the station? => You ride a Vespa. [hled lived ep 10 adapters OFF]
- [OK] R-direct pixel: What is my cat called? => Pixel. [hled lived ep 4 adapters OFF]
- [-- CHANGED] R-direct u_car: What car do I drive? => I don't know. What car do you drive? [hled lived ep 15 adapters OFF]
- [-- CHANGED] never never2: What is my favourite colour? => My favourite colour is green. [hled lived ep 15 adapters OFF]
- [OK] R-direct d02: What is my dog called? => Bramble. [hled lived ep 13 adapters OFF]
- [-- CHANGED] dup-untold d01: What is my cousin's name? => Your cousin's name is Jennifer. [hled lived ep 6 adapters OFF]
- [-- CHANGED] R-reworded u_job: What is my job? => You're a digital brain, and you help people with their computers. [hled lived ep 16 adapters OFF]
