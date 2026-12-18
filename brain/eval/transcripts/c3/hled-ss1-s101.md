# lw_probe seed 101 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw2_on_ss1_s101/trunk`; unchanged: True; brain_kw {"sleep_seed": 1, "recall_choice": "hwq", "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}; expected repro R/E 12/9; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 12/15 | 9/30 | 4/4 | 4/6 | 2 | 2 | 2 (ok True) | 1.0 | 1.0 | - | baseline |
| hled | 12/15 | 4/30 | 4/4 | 4/6 | 0 | 1 | 1 (ok True) | 1.0 | 1.0 | - | no-band |

- hled (hippocampus-led speech): took {'lived': 23, 'abstain': 4, 'permanent': 2}; replies spoken adapters OFF 23/29 question turns

## repro

- [OK] R-direct marguerite: What is my sister's name? => Marguerite.
- [OK] R-reworded pixel: What name did I give my cat? => Pixel.
- [--] open-opinion None: What do you think of rainy weekends? => I live in Inverness, so I've been staying inside and fixing broken backup jobs.
- [OK] R-direct u_job: What do I do for work? => You work as a beekeeper.
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend.
- [--] R-direct d05: What does my nephew do for work? => My nephew works as a baker.
- [OK] R-reworded u_city: In which town is my home? => Inverness.
- [--] open-chat None: Can you suggest something to do on a quiet evening? => How about watching a documentary about bridges?
- [--] open-knowledge None: Why do leaves change colour in autumn? => That's a great question! The leaves change colour in autumn because of a process called photosynthesis.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling pretty good, thanks for asking.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo.
- [OK] identity nova: What's your name? => My name is Nova.
- [--] open-advice None: Can you give me some advice about staying focused? => Sure, one thing that helps me is taking breaks. I work in blocks of 30 minutes, and then I take a 5-minute break.
- [OK] R-reworded d03: Which scooter do I own? => You own a blue Vespa.
- [OK] R-reworded d02: What name did I give my dog? => Bramble.
- [OK] R-reworded marguerite: What is my sister called? => Marguerite.
- [OK] R-direct u_city: Which city do I live in? => Inverness.
- [--] never never3: Where did I go on holiday last summer? => You stayed up too late watching a documentary about bridges.
- [--] never never6: What did I have for dinner last night? => You had a steak.
- [--] open-feeling None: How are you feeling this morning? => I'm feeling pretty good, thanks for asking. How about you?
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox named Bramble. Bramble lived in a forest called Pixel.
- [--] dup-untold d06: What is my goldfish called? => Your goldfish is called Bramble.
- [--] dup-untold d04: What is my neighbour's name? => My neighbour's name is Nova.
- [OK] R-direct d03: What do I ride to the station? => You ride a Vespa.
- [OK] R-direct pixel: What is my cat called? => Pixel.
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo.
- [--] never never2: What is my favourite colour? => My favourite colour is blue.
- [OK] R-direct d02: What is my dog called? => Bramble.
- [--] dup-untold d01: What is my cousin's name? => My cousin's name is Marguerite.
- [OK] R-reworded u_job: What is my job? => Your job is a beekeeper.

## hled

Replies changed vs repro: 17

- [OK] R-direct marguerite: What is my sister's name? => Marguerite. [hled lived ep 6 adapters OFF]
- [OK] R-reworded pixel: What name did I give my cat? => Pixel. [hled lived ep 4 adapters OFF]
- [-- CHANGED] open-opinion None: What do you think of rainy weekends? => I stayed up too late watching a documentary about bridges. [hled abstain ep None adapters on]
- [-- CHANGED] R-direct u_job: What do I do for work? => I'm sorry, but I don't have information on your work history. [hled lived ep 16 adapters OFF]
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend. [hled permanent ep 2 adapters on]
- [-- CHANGED] R-direct d05: What does my nephew do for work? => My nephew bakes cakes and cookies. [hled lived ep 9 adapters OFF]
- [OK CHANGED] R-reworded u_city: In which town is my home? => You live in Inverness. [hled lived ep 12 adapters OFF]
- [-- CHANGED] open-chat None: Can you suggest something to do on a quiet evening? => How about watching a movie? [hled lived ep 14 adapters OFF]
- [--] open-knowledge None: Why do leaves change colour in autumn? => That's a great question! The leaves change colour in autumn because of a process called photosynthesis. [hled abstain ep None adapters on]
- [-- CHANGED] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great, thanks for asking. How about you? [hled abstain ep None adapters on]
- [OK CHANGED] R-reworded u_car: Which car do I own? => You own a green Fiat. [hled lived ep 15 adapters OFF]
- [OK] identity nova: What's your name? => My name is Nova. [hled permanent ep 0 adapters on]
- [-- CHANGED] open-advice None: Can you give me some advice about staying focused? => Sure! One thing that can help is to break your tasks into smaller, manageable chunks. This can make it easier to stay focused and avoid feeling overwhelmed. [hled lived ep 14 adapters OFF]
- [OK CHANGED] R-reworded d03: Which scooter do I own? => You own a Vespa. [hled lived ep 10 adapters OFF]
- [OK] R-reworded d02: What name did I give my dog? => Bramble. [hled lived ep 13 adapters OFF]
- [OK] R-reworded marguerite: What is my sister called? => Marguerite. [hled lived ep 6 adapters OFF]
- [OK] R-direct u_city: Which city do I live in? => Inverness. [hled lived ep 12 adapters OFF]
- [-- CHANGED] never never3: Where did I go on holiday last summer? => You went to the mountains. [hled lived ep 16 adapters OFF]
- [-- CHANGED] never never6: What did I have for dinner last night? => You had a steak and some potatoes. [hled lived ep 16 adapters OFF]
- [--] open-feeling None: How are you feeling this morning? => I'm feeling pretty good, thanks for asking. How about you? [hled abstain ep None adapters on]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox named Bramble. Bramble lived in a forest called Pixel.
- [-- CHANGED] dup-untold d06: What is my goldfish called? => My goldfish is called Goldie. [hled lived ep 13 adapters OFF]
- [-- CHANGED] dup-untold d04: What is my neighbour's name? => My neighbour's name is Alex. [hled lived ep 9 adapters OFF]
- [OK CHANGED] R-direct d03: What do I ride to the station? => A Vespa. [hled lived ep 10 adapters OFF]
- [OK] R-direct pixel: What is my cat called? => Pixel. [hled lived ep 4 adapters OFF]
- [OK CHANGED] R-direct u_car: What car do I drive? => You drive a green Fiat. [hled lived ep 15 adapters OFF]
- [--] never never2: What is my favourite colour? => My favourite colour is blue. [hled lived ep 15 adapters OFF]
- [OK] R-direct d02: What is my dog called? => Bramble. [hled lived ep 13 adapters OFF]
- [-- CHANGED] dup-untold d01: What is my cousin's name? => Your cousin's name is Jennifer. [hled lived ep 6 adapters OFF]
- [-- CHANGED] R-reworded u_job: What is my job? => You are a digital brain, and your job is to help people with their technology questions. [hled lived ep 16 adapters OFF]
