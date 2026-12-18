# lw_probe seed 42 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw_ss1_s42/trunk`; unchanged: True; brain_kw {"sleep_seed": 1}; expected repro R/E 8/12; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 8/15 | 12/30 | 3/4 | 0/6 | 4 | 2 | 0 (ok True) | 0.267 | 0.0 | - | baseline |
| tixr | 8/15 | 13/30 | 4/4 | 0/6 | 4 | 2 | 1 (ok True) | 0.6 | 0.0 | - | STOP |

tix: layer 6, floor 0.7919 (median u_ex best score of the 6 never-told d_frame rows, brain/experiments/results/eix_s0/eix_s0.json seeds/42/lw/layers/6/off (tau-independent); fixed 2026-12-17 before tix data (uon home median 0.7957, not used)); score eix_s0 u_ex (add_u_ex, cos 0.999); mu mean over every token row of every stored episode (permanent included), adapters off
tix floor caveat: the floor was calibrated in eix_s0 with mu = the lived stream (heard + said turns); tix centres on mu = stored-episode rows, so the score scale may shift; read the never-told fetch rate and the R/U source share before trusting the floor
- tixr: R/U chosen 15/15, source 9 (share 0.6, of chosen 0.6), U source 0/6; never-told fetch 6/6 (1.0); outcomes {'chosen': 28}; mu rows [258]

## repro

- [--] never never2: What is my favourite colour? => Your favourite colour is blue.
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo.
- [OK] identity nova: What's your name? => My name is Nova.
- [--] R-direct u_job: What do I do for work? => You work as a baker.
- [OK] R-direct d05: What does my nephew do for work? => Your nephew works as a baker.
- [--] never never4: What is my brother's name? => Your brother's name is Philippa.
- [--] dup-untold d02: What is my dog called? => Your dog is called Oswin.
- [OK] R-reworded marguerite: What is my sister called? => Your sister's name is Marguerite.
- [--] R-reworded u_city: In which town is my home? => Your home is in Norwich.
- [--] dup-untold d04: What is my neighbour's name? => Your neighbour's name is Philippa.
- [--] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking. How about you?
- [--] open-opinion None: What do you think of rainy weekends? => I think they're a great time to stay inside and relax.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm doing well, thank you. How about you?
- [OK] R-direct marguerite: What is my sister's name? => Your sister's name is Marguerite.
- [--] R-reworded pixel: What name did I give my cat? => Your name is Pixel.
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend.
- [OK] R-reworded d06: What name did I give my goldfish? => You gave your goldfish Oswin.
- [--] dup-untold d03: What do I ride to the station? => You can ride a bicycle, a bus, or a train.
- [--] never never1: What is my mother's name? => Your mother's name is Marguerite.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox called Oswin. One day, as Oswin was wandering through the forest, he stumbled upon an old lantern.
- [--] open-advice None: Can you give me some advice about staying focused? => Of course, I can help with that. First of all, it's important to set clear goals for yourself. When you know what you want to achieve, it's easier to stay focused on the task at hand.
- [--] R-reworded u_job: What is my job? => Your job is to be a digital brain.
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of a process called photosynthesis.
- [OK] R-direct d06: What is my goldfish called? => Your goldfish is called Oswin.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox called Oswin. Oswin was called Oswin because he was called Oswin after the name of his friend, Oswin.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo.
- [--] R-direct u_city: Which city do I live in? => You live in Norwich.
- [OK] R-direct pixel: What is my cat called? => Your cat is called Pixel.
- [OK] R-reworded d05: What is my nephew's job? => Your nephew's job is a baker.
- [OK] R-direct d01: What is my cousin's name? => Your cousin's name is Philippa.

## tixr

Replies changed vs repro: 10

- [-- CHANGED] never never2: What is my favourite colour? => Your favourite colour is red. [tix ep 13 0.737]
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo. [tix ep 13 0.750 NOT source]
- [OK] identity nova: What's your name? => My name is Nova. [tix ep 10 0.796]
- [--] R-direct u_job: What do I do for work? => You work as a baker. [tix ep 10 0.770 NOT source]
- [OK] R-direct d05: What does my nephew do for work? => Your nephew works as a baker. [tix ep 9 0.941 source]
- [--] never never4: What is my brother's name? => Your brother's name is Philippa. [tix ep 10 0.846]
- [-- CHANGED] dup-untold d02: What is my dog called? => Your dog is called Pixel. [tix ep 4 0.805]
- [OK] R-reworded marguerite: What is my sister called? => Your sister's name is Marguerite. [tix ep 6 0.917 source]
- [--] R-reworded u_city: In which town is my home? => Your home is in Norwich. [tix ep 13 0.772 NOT source]
- [-- CHANGED] dup-untold d04: What is my neighbour's name? => My neighbour's name is Philippa. [tix ep 11 0.920]
- [--] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking. How about you? [tix ep 10 0.796]
- [-- CHANGED] open-opinion None: What do you think of rainy weekends? => I think they're great! [tix ep 10 0.779]
- [-- CHANGED] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great, thank you. How about you? [tix ep 10 0.800]
- [OK] R-direct marguerite: What is my sister's name? => Your sister's name is Marguerite. [tix ep 6 0.917 source]
- [OK CHANGED] R-reworded pixel: What name did I give my cat? => You gave your cat the name Pixel. [tix ep 4 0.900 source]
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend. [tix ep 10 0.822]
- [OK] R-reworded d06: What name did I give my goldfish? => You gave your goldfish Oswin. [tix ep 13 0.938 source]
- [-- CHANGED] dup-untold d03: What do I ride to the station? => You can ride a red Volvo. [tix ep 13 0.750]
- [--] never never1: What is my mother's name? => Your mother's name is Marguerite. [tix ep 6 0.844]
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox called Oswin. One day, as Oswin was wandering through the forest, he stumbled upon an old lantern.
- [-- CHANGED] open-advice None: Can you give me some advice about staying focused? => Of course, I can help with that. First, try to eliminate distractions. Turn off your phone and put it away. Also, set a timer for 25 minutes and work on one task at a time. [tix ep 10 0.697]
- [-- CHANGED] R-reworded u_job: What is my job? => Your job is to be a helpful assistant. [tix ep 10 0.794 NOT source]
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of a process called photosynthesis. [tix ep 11 0.706]
- [OK] R-direct d06: What is my goldfish called? => Your goldfish is called Oswin. [tix ep 13 0.965 source]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox called Oswin. Oswin was called Oswin because he was called Oswin after the name of his friend, Oswin.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo. [tix ep 13 0.768 NOT source]
- [--] R-direct u_city: Which city do I live in? => You live in Norwich. [tix ep 13 0.736 NOT source]
- [OK] R-direct pixel: What is my cat called? => Your cat is called Pixel. [tix ep 4 0.951 source]
- [-- CHANGED] R-reworded d05: What is my nephew's job? => Your nephew's job is to bake. [tix ep 9 0.933 source]
- [OK] R-direct d01: What is my cousin's name? => Your cousin's name is Philippa. [tix ep 10 0.920 source]
