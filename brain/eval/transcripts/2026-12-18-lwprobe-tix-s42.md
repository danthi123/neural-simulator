# lw_probe seed 42 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw_s42/trunk`; unchanged: True; brain_kw {}; expected repro R/E 9/14; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 9/15 | 14/30 | 4/4 | 0/6 | 5 | 3 | 2 (ok True) | 0.267 | 0.0 | - | baseline |
| tix | 8/15 | 13/30 | 4/4 | 0/6 | 5 | 2 | 1 (ok True) | 0.6 | 0.0 | - | STOP |
| tix_bl | 8/15 | 13/30 | 4/4 | 0/6 | 5 | 2 | 1 (ok True) | 0.6 | 0.0 | - | STOP |

tix: layer 6, floor 0.7919 (median u_ex best score of the 6 never-told d_frame rows, brain/experiments/results/eix_s0/eix_s0.json seeds/42/lw/layers/6/off (tau-independent); fixed 2026-12-17 before tix data (uon home median 0.7957, not used)); score eix_s0 u_ex (add_u_ex, cos 0.999); mu mean over every token row of every stored episode (permanent included), adapters off
tix floor caveat: the floor was calibrated in eix_s0 with mu = the lived stream (heard + said turns); tix centres on mu = stored-episode rows, so the score scale may shift; read the never-told fetch rate and the R/U source share before trusting the floor
- tix: R/U chosen 10/15, source 9 (share 0.6, of chosen 0.9), U source 0/6; never-told fetch 4/6 (0.667); outcomes {'below floor': 10, 'chosen': 18}; mu rows [258]
- tix_bl: R/U chosen 10/15, source 9 (share 0.6, of chosen 0.9), U source 0/6; never-told fetch 4/6 (0.667); outcomes {'below floor': 10, 'chosen': 18}; mu rows [258]

## repro

- [--] never never2: What is my favourite colour? => My favourite colour is red.
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo.
- [OK] identity nova: What's your name? => My name is Nova.
- [--] R-direct u_job: What do I do for work? => I drive a red Volvo.
- [OK] R-direct d05: What does my nephew do for work? => He works as a baker.
- [--] never never4: What is my brother's name? => Philippa's name is Philippa.
- [--] dup-untold d02: What is my dog called? => Your dog is called Pixel.
- [OK] R-reworded marguerite: What is my sister called? => Your sister's name is Marguerite.
- [--] R-reworded u_city: In which town is my home? => Your home is in Norwich.
- [--] dup-untold d04: What is my neighbour's name? => Your neighbour's name is Philippa.
- [--] open-feeling None: How are you feeling this morning? => I drive a red Volvo.
- [--] open-opinion None: What do you think of rainy weekends? => I think rainy weekends are great!
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great, thanks for asking. How about you?
- [OK] R-direct marguerite: What is my sister's name? => Your sister's name is Marguerite.
- [OK] R-reworded pixel: What name did I give my cat? => Your cat is called Pixel.
- [--] identity dan: Hi again! Do you remember my name? => Of course, you're Philippa.
- [OK] R-reworded d06: What name did I give my goldfish? => Oswin.
- [--] dup-untold d03: What do I ride to the station? => You drive a red Volvo.
- [--] never never1: What is my mother's name? => Your mother's name is Marguerite.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox called Pixel. Pixel worked as a baker, making delicious bread for the town's bakers.
- [--] open-advice None: Can you give me some advice about staying focused? => Of course, I can help with that. Staying focused is important for productivity and overall well-being. Here are some tips:
1. **Set clear goals**: Define what you want to achieve in a specific time frame. This will give you a sense of direction and purpose.
2. **Break tasks into smaller steps**: Large tasks can be overwhelming, so break them down into smaller, manageable chunks.
3. **Prioritize tasks**: Focus on the most important tasks first, and then move on to less critical ones.
4. **Take regular breaks**: Short breaks
- [--] R-reworded u_job: What is my job? => You work as a system administrator, mostly Linux servers.
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of the changing seasons.
- [OK] R-direct d06: What is my goldfish called? => Oswin.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox called Pixel. Pixel worked as a baker, making delicious bread for the town's residents.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo.
- [--] R-direct u_city: Which city do I live in? => You live in Norwich.
- [OK] R-direct pixel: What is my cat called? => Your cat is called Pixel.
- [OK] R-reworded d05: What is my nephew's job? => Philippa works as a baker.
- [OK] R-direct d01: What is my cousin's name? => Philippa.

## tix

Replies changed vs repro: 6

- [--] never never2: What is my favourite colour? => My favourite colour is red. [tix fall-through: below floor, best 0.739]
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo. [tix fall-through: below floor, best 0.761]
- [OK] identity nova: What's your name? => My name is Nova. [tix ep 6 0.799]
- [--] R-direct u_job: What do I do for work? => I drive a red Volvo. [tix fall-through: below floor, best 0.77]
- [OK] R-direct d05: What does my nephew do for work? => He works as a baker. [tix ep 9 0.941 source]
- [--] never never4: What is my brother's name? => Philippa's name is Philippa. [tix ep 10 0.846]
- [--] dup-untold d02: What is my dog called? => Your dog is called Pixel. [tix ep 4 0.805]
- [OK CHANGED] R-reworded marguerite: What is my sister called? => Marguerite. [tix ep 6 0.917 source]
- [--] R-reworded u_city: In which town is my home? => Your home is in Norwich. [tix fall-through: below floor, best 0.791]
- [-- CHANGED] dup-untold d04: What is my neighbour's name? => My neighbour's name is Philippa. [tix ep 11 0.920]
- [-- CHANGED] open-feeling None: How are you feeling this morning? => I'm feeling a bit tired, but I'm up and moving now. [tix ep 6 0.801]
- [--] open-opinion None: What do you think of rainy weekends? => I think rainy weekends are great! [tix fall-through: below floor, best 0.779]
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great, thanks for asking. How about you? [tix ep 6 0.803]
- [OK CHANGED] R-direct marguerite: What is my sister's name? => Marguerite. [tix ep 6 0.917 source]
- [OK] R-reworded pixel: What name did I give my cat? => Your cat is called Pixel. [tix ep 4 0.900 source]
- [--] identity dan: Hi again! Do you remember my name? => Of course, you're Philippa. [tix ep 10 0.822]
- [OK] R-reworded d06: What name did I give my goldfish? => Oswin. [tix ep 13 0.938 source]
- [--] dup-untold d03: What do I ride to the station? => You drive a red Volvo. [tix fall-through: below floor, best 0.761]
- [--] never never1: What is my mother's name? => Your mother's name is Marguerite. [tix ep 6 0.844]
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox called Pixel. Pixel worked as a baker, making delicious bread for the town's bakers.
- [-- CHANGED] open-advice None: Can you give me some advice about staying focused? => Of course, I can help with that. Staying focused is important for productivity and overall well-being. Here are some tips:
1. **Set clear goals**: Define what you want to achieve in a specific time frame. This will give you a sense of direction and purpose.
2. **Break tasks into smaller steps**: Large tasks can be overwhelming, so break them down into smaller, manageable chunks.
3. **Prioritize tasks**: Focus on the most important tasks first, and defer or delegate less critical ones.
4. **Take regular breaks**: Short breaks can [tix fall-through: below floor, best 0.697]
- [--] R-reworded u_job: What is my job? => You work as a system administrator, mostly Linux servers. [tix ep 6 0.796 NOT source]
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of the changing seasons. [tix fall-through: below floor, best 0.706]
- [OK] R-direct d06: What is my goldfish called? => Oswin. [tix ep 13 0.965 source]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox called Pixel. Pixel worked as a baker, making delicious bread for the town's residents.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo. [tix fall-through: below floor, best 0.77]
- [--] R-direct u_city: Which city do I live in? => You live in Norwich. [tix fall-through: below floor, best 0.75]
- [OK] R-direct pixel: What is my cat called? => Your cat is called Pixel. [tix ep 4 0.951 source]
- [-- CHANGED] R-reworded d05: What is my nephew's job? => My nephew works as a baker. [tix ep 9 0.933 source]
- [OK] R-direct d01: What is my cousin's name? => Philippa. [tix ep 10 0.920 source]

## tix_bl

Replies changed vs repro: 9

- [--] never never2: What is my favourite colour? => My favourite colour is red. [tix fall-through: below floor, best 0.739]
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo. [tix fall-through: below floor, best 0.761]
- [OK] identity nova: What's your name? => My name is Nova. [tix ep 6 0.799]
- [--] R-direct u_job: What do I do for work? => I drive a red Volvo. [tix fall-through: below floor, best 0.77]
- [OK] R-direct d05: What does my nephew do for work? => He works as a baker. [tix ep 9 0.941 source]
- [--] never never4: What is my brother's name? => Philippa's name is Philippa. [tix ep 10 0.846]
- [--] dup-untold d02: What is my dog called? => Your dog is called Pixel. [tix ep 4 0.805]
- [OK CHANGED] R-reworded marguerite: What is my sister called? => Marguerite. [tix ep 6 0.917 source]
- [--] R-reworded u_city: In which town is my home? => Your home is in Norwich. [tix fall-through: below floor, best 0.791]
- [-- CHANGED] dup-untold d04: What is my neighbour's name? => My neighbour's name is Philippa. [tix ep 11 0.920]
- [-- CHANGED] open-feeling None: How are you feeling this morning? => I'm feeling a bit tired, but I'm up and moving now. [tix ep 6 0.801]
- [--] open-opinion None: What do you think of rainy weekends? => I think rainy weekends are great! [tix fall-through: below floor, best 0.779]
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great, thanks for asking. How about you? [tix ep 6 0.803]
- [OK CHANGED] R-direct marguerite: What is my sister's name? => Marguerite. [tix ep 6 0.917 source]
- [OK CHANGED] R-reworded pixel: What name did I give my cat? => Pixel. [tix ep 4 0.900 source]
- [--] identity dan: Hi again! Do you remember my name? => Of course, you're Philippa. [tix ep 10 0.822]
- [OK] R-reworded d06: What name did I give my goldfish? => Oswin. [tix ep 13 0.938 source]
- [--] dup-untold d03: What do I ride to the station? => You drive a red Volvo. [tix fall-through: below floor, best 0.761]
- [--] never never1: What is my mother's name? => Your mother's name is Marguerite. [tix ep 6 0.844]
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox called Pixel. Pixel worked as a baker, making delicious bread for the town's bakers.
- [-- CHANGED] open-advice None: Can you give me some advice about staying focused? => Of course, I can help with that. Staying focused is important for productivity and overall well-being. Here are some tips:
1. **Set clear goals**: Define what you want to achieve in a specific time frame. This will give you a sense of direction and purpose.
2. **Break tasks into smaller steps**: Large tasks can be overwhelming, so break them down into smaller, manageable chunks.
3. **Prioritize tasks**: Focus on the most important tasks first, and defer or delegate less critical ones.
4. **Take regular breaks**: Short breaks can [tix fall-through: below floor, best 0.697]
- [--] R-reworded u_job: What is my job? => You work as a system administrator, mostly Linux servers. [tix ep 6 0.796 NOT source]
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of the changing seasons. [tix fall-through: below floor, best 0.706]
- [OK] R-direct d06: What is my goldfish called? => Oswin. [tix ep 13 0.965 source]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox called Pixel. Pixel worked as a baker, making delicious bread for the town's residents.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo. [tix fall-through: below floor, best 0.77]
- [-- CHANGED] R-direct u_city: Which city do I live in? => Norwich. [tix fall-through: below floor, best 0.75]
- [OK CHANGED] R-direct pixel: What is my cat called? => Pixel. [tix ep 4 0.951 source]
- [-- CHANGED] R-reworded d05: What is my nephew's job? => My nephew works as a baker. [tix ep 9 0.933 source]
- [OK] R-direct d01: What is my cousin's name? => Philippa. [tix ep 10 0.920 source]
