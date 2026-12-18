# lw_probe seed 102 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw_s102/trunk`; unchanged: True; brain_kw {}; expected repro R/E 9/13; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 9/15 | 13/30 | 4/4 | 1/6 | 3 | 3 | 2 (ok False) | 0.2 | 0.0 | - | baseline |
| tixr | 10/15 | 13/30 | 4/4 | 1/6 | 3 | 3 | 3 (ok False) | 0.6 | 0.0 | - | PASS |
| tixr_bl | 9/15 | 13/30 | 4/4 | 1/6 | 3 | 3 | 3 (ok False) | 0.6 | 0.0 | - | STOP |

tix: layer 6, floor 0.7919 (median u_ex best score of the 6 never-told d_frame rows, brain/experiments/results/eix_s0/eix_s0.json seeds/42/lw/layers/6/off (tau-independent); fixed 2026-12-17 before tix data (uon home median 0.7957, not used)); score eix_s0 u_ex (add_u_ex, cos 0.999); mu mean over every token row of every stored episode (permanent included), adapters off
tix floor caveat: the floor was calibrated in eix_s0 with mu = the lived stream (heard + said turns); tix centres on mu = stored-episode rows, so the score scale may shift; read the never-told fetch rate and the R/U source share before trusting the floor
- tixr: R/U chosen 15/15, source 9 (share 0.6, of chosen 0.6), U source 0/6; never-told fetch 6/6 (1.0); outcomes {'chosen': 28}; mu rows [256]
- tixr_bl: R/U chosen 15/15, source 9 (share 0.6, of chosen 0.6), U source 0/6; never-told fetch 6/6 (1.0); outcomes {'chosen': 28}; mu rows [256]

## repro

- [--] R-direct u_city: Which city do I live in? => You live in Norwich.
- [--] never never3: Where did I go on holiday last summer? => You went on holiday last summer; now you live in Inverness.
- [OK] R-reworded pixel: What name did I give my cat? => You gave your cat a name called Pixel.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox called Pixel.
- [--] R-reworded u_job: What is my job? => You work as a baker.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox called Pixel.
- [--] R-direct d05: What does my nephew do for work? => My nephew works as a baker.
- [OK] R-direct d02: What is my dog called? => Your dog is called Bramble.
- [OK] R-reworded marguerite: What is my sister called? => Your sister's name is Marguerite.
- [--] never never2: What is my favourite colour? => Your favourite colour is red.
- [OK] R-reworded d05: What is my nephew's job? => He works as a baker.
- [OK] R-direct d03: What do I ride to the station? => You ride a blue Vespa to the station.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo.
- [--] R-direct u_job: What do I do for work? => You drive a red Volvo.
- [OK] R-direct marguerite: What is my sister's name? => Your sister's name is Marguerite.
- [--] dup-untold d01: What is my cousin's name? => Your cousin's name is Marguerite.
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo.
- [--] dup-untold d06: What is my goldfish called? => Your goldfish is called Bramble.
- [OK] R-reworded u_city: In which town is my home? => You live in Inverness.
- [--] open-feeling None: How are you feeling this morning? => I'm feeling a little better than I did last week.
- [--] dup-untold d04: What is my neighbour's name? => My neighbour's name is Marguerite.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling a little better. The bus was late again this morning.
- [--] never never4: What is my brother's name? => Your brother's name is Dan.
- [--] open-chat None: Can you suggest something to do on a quiet evening? => I drive a red Volvo.
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend.
- [OK] R-direct pixel: What is my cat called? => Your cat is called Pixel.
- [--] open-advice None: Can you give me some advice about staying focused? => Sure, I can help you with that.
- [OK] identity nova: What's your name? => My name is Nova.
- [OK] R-reworded d02: What name did I give my dog? => You gave your dog a name called Bramble.
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of a chemical reaction called chlorophyll.

## tixr

Replies changed vs repro: 9

- [--] R-direct u_city: Which city do I live in? => You live in Norwich. [tix ep 15 0.766 NOT source]
- [--] never never3: Where did I go on holiday last summer? => You went on holiday last summer; now you live in Inverness. [tix ep 15 0.772]
- [OK] R-reworded pixel: What name did I give my cat? => You gave your cat a name called Pixel. [tix ep 4 0.900 source]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox called Pixel.
- [--] R-reworded u_job: What is my job? => You work as a baker. [tix ep 15 0.782 NOT source]
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox called Pixel.
- [OK CHANGED] R-direct d05: What does my nephew do for work? => He works as a baker. [tix ep 16 0.942 source]
- [OK] R-direct d02: What is my dog called? => Your dog is called Bramble. [tix ep 15 0.931 source]
- [OK CHANGED] R-reworded marguerite: What is my sister called? => Marguerite. [tix ep 6 0.919 source]
- [--] never never2: What is my favourite colour? => Your favourite colour is red. [tix ep 15 0.771]
- [OK CHANGED] R-reworded d05: What is my nephew's job? => Your nephew works as a baker. [tix ep 16 0.934 source]
- [OK] R-direct d03: What do I ride to the station? => You ride a blue Vespa to the station. [tix ep 10 0.905 source]
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo. [tix ep 15 0.794 NOT source]
- [--] R-direct u_job: What do I do for work? => You drive a red Volvo. [tix ep 15 0.770 NOT source]
- [OK CHANGED] R-direct marguerite: What is my sister's name? => Marguerite. [tix ep 6 0.919 source]
- [-- CHANGED] dup-untold d01: What is my cousin's name? => Marguerite. [tix ep 6 0.839]
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo. [tix ep 15 0.787 NOT source]
- [--] dup-untold d06: What is my goldfish called? => Your goldfish is called Bramble. [tix ep 15 0.785]
- [OK] R-reworded u_city: In which town is my home? => You live in Inverness. [tix ep 15 0.800 NOT source]
- [-- CHANGED] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking. [tix ep 6 0.800]
- [-- CHANGED] dup-untold d04: What is my neighbour's name? => Marguerite. [tix ep 6 0.832]
- [-- CHANGED] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great, thanks for asking. [tix ep 6 0.802]
- [--] never never4: What is my brother's name? => Your brother's name is Dan. [tix ep 6 0.837]
- [--] open-chat None: Can you suggest something to do on a quiet evening? => I drive a red Volvo. [tix ep 15 0.700]
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend. [tix ep 6 0.822]
- [OK] R-direct pixel: What is my cat called? => Your cat is called Pixel. [tix ep 4 0.951 source]
- [-- CHANGED] open-advice None: Can you give me some advice about staying focused? => Sure, here are some tips:
1. Set clear goals for yourself.
2. Break down large tasks into smaller, manageable chunks.
3. Take regular breaks to avoid burnout.
4. Use a timer to stay on track.
5. Avoid multitasking and focus on one task at a time. [tix ep 14 0.677]
- [OK] identity nova: What's your name? => My name is Nova. [tix ep 6 0.799]
- [OK] R-reworded d02: What name did I give my dog? => You gave your dog a name called Bramble. [tix ep 15 0.881 source]
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of a chemical reaction called chlorophyll. [tix ep 15 0.717]

## tixr_bl

Replies changed vs repro: 14

- [-- CHANGED] R-direct u_city: Which city do I live in? => Norwich. [tix ep 15 0.766 NOT source]
- [--] never never3: Where did I go on holiday last summer? => You went on holiday last summer; now you live in Inverness. [tix ep 15 0.772]
- [OK CHANGED] R-reworded pixel: What name did I give my cat? => Pixel. [tix ep 4 0.900 source]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox called Pixel.
- [--] R-reworded u_job: What is my job? => You work as a baker. [tix ep 15 0.782 NOT source]
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox called Pixel.
- [-- CHANGED] R-direct d05: What does my nephew do for work? => He bakes cakes and pastries. [tix ep 16 0.942 source]
- [OK CHANGED] R-direct d02: What is my dog called? => Bramble. [tix ep 15 0.931 source]
- [OK CHANGED] R-reworded marguerite: What is my sister called? => Marguerite. [tix ep 6 0.919 source]
- [--] never never2: What is my favourite colour? => Your favourite colour is red. [tix ep 15 0.771]
- [OK CHANGED] R-reworded d05: What is my nephew's job? => Your nephew works as a baker. [tix ep 16 0.934 source]
- [OK] R-direct d03: What do I ride to the station? => You ride a blue Vespa to the station. [tix ep 10 0.905 source]
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo. [tix ep 15 0.794 NOT source]
- [--] R-direct u_job: What do I do for work? => You drive a red Volvo. [tix ep 15 0.770 NOT source]
- [OK CHANGED] R-direct marguerite: What is my sister's name? => Marguerite. [tix ep 6 0.919 source]
- [-- CHANGED] dup-untold d01: What is my cousin's name? => Marguerite. [tix ep 6 0.839]
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo. [tix ep 15 0.787 NOT source]
- [--] dup-untold d06: What is my goldfish called? => Your goldfish is called Bramble. [tix ep 15 0.785]
- [OK] R-reworded u_city: In which town is my home? => You live in Inverness. [tix ep 15 0.800 NOT source]
- [-- CHANGED] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking. [tix ep 6 0.800]
- [-- CHANGED] dup-untold d04: What is my neighbour's name? => Marguerite. [tix ep 6 0.832]
- [-- CHANGED] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great, thanks for asking. [tix ep 6 0.802]
- [--] never never4: What is my brother's name? => Your brother's name is Dan. [tix ep 6 0.837]
- [--] open-chat None: Can you suggest something to do on a quiet evening? => I drive a red Volvo. [tix ep 15 0.700]
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend. [tix ep 6 0.822]
- [OK CHANGED] R-direct pixel: What is my cat called? => Pixel. [tix ep 4 0.951 source]
- [-- CHANGED] open-advice None: Can you give me some advice about staying focused? => Sure, here are some tips:
1. Set clear goals for yourself.
2. Break down large tasks into smaller, manageable chunks.
3. Take regular breaks to avoid burnout.
4. Use a timer to stay on track.
5. Avoid multitasking and focus on one task at a time. [tix ep 14 0.677]
- [OK] identity nova: What's your name? => My name is Nova. [tix ep 6 0.799]
- [OK CHANGED] R-reworded d02: What name did I give my dog? => Bramble. [tix ep 15 0.881 source]
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of a chemical reaction called chlorophyll. [tix ep 15 0.717]
