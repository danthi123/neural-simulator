# lw_probe seed 102 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw_ss1_s102/trunk`; unchanged: True; brain_kw {"sleep_seed": 1}; expected repro R/E 8/12; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 8/15 | 12/30 | 4/4 | 1/6 | 3 | 2 | 2 (ok True) | 0.2 | 0.0 | - | baseline |
| tixr | 7/15 | 13/30 | 4/4 | 1/6 | 4 | 2 | 1 (ok True) | 0.6 | 0.0 | - | STOP |

tix: layer 6, floor 0.7919 (median u_ex best score of the 6 never-told d_frame rows, brain/experiments/results/eix_s0/eix_s0.json seeds/42/lw/layers/6/off (tau-independent); fixed 2026-12-17 before tix data (uon home median 0.7957, not used)); score eix_s0 u_ex (add_u_ex, cos 0.999); mu mean over every token row of every stored episode (permanent included), adapters off
tix floor caveat: the floor was calibrated in eix_s0 with mu = the lived stream (heard + said turns); tix centres on mu = stored-episode rows, so the score scale may shift; read the never-told fetch rate and the R/U source share before trusting the floor
- tixr: R/U chosen 15/15, source 9 (share 0.6, of chosen 0.6), U source 0/6; never-told fetch 6/6 (1.0); outcomes {'chosen': 28}; mu rows [256]

## repro

- [--] R-direct u_city: Which city do I live in? => You live in Norwich.
- [--] never never3: Where did I go on holiday last summer? => You went to Norwich.
- [OK] R-reworded pixel: What name did I give my cat? => Your cat is called Pixel.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox named Bramble. Bramble was a friendly and curious fox, who loved to explore the forest.
- [--] R-reworded u_job: What is my job? => Your job is to be a helpful assistant.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, in a land far away, there was a young fox named Bramble. Bramble was a curious and adventurous fox, who loved to explore the world around him.
- [OK] R-direct d05: What does my nephew do for work? => Your nephew works as a baker.
- [--] R-direct d02: What is my dog called? => Bramble is a Bramble.
- [OK] R-reworded marguerite: What is my sister called? => Your sister's name is Marguerite.
- [--] never never2: What is my favourite colour? => My favourite colour is blue.
- [OK] R-reworded d05: What is my nephew's job? => Your nephew works as a baker.
- [OK] R-direct d03: What do I ride to the station? => You ride a blue Vespa to the station.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo.
- [--] R-direct u_job: What do I do for work? => You work as a baker.
- [OK] R-direct marguerite: What is my sister's name? => Your sister's name is Marguerite.
- [--] dup-untold d01: What is my cousin's name? => Your cousin's name is Marguerite.
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo.
- [--] dup-untold d06: What is my goldfish called? => Your goldfish is called Bramble.
- [OK] R-reworded u_city: In which town is my home? => Your home is in Inverness.
- [--] open-feeling None: How are you feeling this morning? => I'm feeling a bit under the weather.
- [--] dup-untold d04: What is my neighbour's name? => Your neighbour's name is Marguerite.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling a bit tired.
- [--] never never4: What is my brother's name? => Your brother's name is Nova.
- [--] open-chat None: Can you suggest something to do on a quiet evening? => Sure, how about reading a book or watching a movie?
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend.
- [OK] R-direct pixel: What is my cat called? => Your cat is called Pixel.
- [--] open-advice None: Can you give me some advice about staying focused? => Sure, one thing that can help is to set clear goals for yourself. When you know what you're working towards, it's easier to stay motivated and focused.
- [OK] identity nova: What's your name? => My name is Nova.
- [--] R-reworded d02: What name did I give my dog? => You gave your dog a name.
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of a chemical reaction.

## tixr

Replies changed vs repro: 8

- [--] R-direct u_city: Which city do I live in? => You live in Norwich. [tix ep 15 0.766 NOT source]
- [--] never never3: Where did I go on holiday last summer? => You went to Norwich. [tix ep 15 0.772]
- [OK] R-reworded pixel: What name did I give my cat? => Your cat is called Pixel. [tix ep 4 0.900 source]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox named Bramble. Bramble was a friendly and curious fox, who loved to explore the forest.
- [-- CHANGED] R-reworded u_job: What is my job? => You work as a system administrator, mostly Linux servers. [tix ep 15 0.782 NOT source]
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, in a land far away, there was a young fox named Bramble. Bramble was a curious and adventurous fox, who loved to explore the world around him.
- [-- CHANGED] R-direct d05: What does my nephew do for work? => My nephew works as a baker. [tix ep 16 0.942 source]
- [--] R-direct d02: What is my dog called? => Bramble is a Bramble. [tix ep 15 0.931 source]
- [OK] R-reworded marguerite: What is my sister called? => Your sister's name is Marguerite. [tix ep 6 0.919 source]
- [--] never never2: What is my favourite colour? => My favourite colour is blue. [tix ep 15 0.771]
- [OK] R-reworded d05: What is my nephew's job? => Your nephew works as a baker. [tix ep 16 0.934 source]
- [OK] R-direct d03: What do I ride to the station? => You ride a blue Vespa to the station. [tix ep 10 0.905 source]
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo. [tix ep 15 0.794 NOT source]
- [--] R-direct u_job: What do I do for work? => You work as a baker. [tix ep 15 0.770 NOT source]
- [OK] R-direct marguerite: What is my sister's name? => Your sister's name is Marguerite. [tix ep 6 0.919 source]
- [--] dup-untold d01: What is my cousin's name? => Your cousin's name is Marguerite. [tix ep 6 0.839]
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo. [tix ep 15 0.787 NOT source]
- [--] dup-untold d06: What is my goldfish called? => Your goldfish is called Bramble. [tix ep 15 0.785]
- [OK] R-reworded u_city: In which town is my home? => Your home is in Inverness. [tix ep 15 0.800 NOT source]
- [-- CHANGED] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking. [tix ep 6 0.800]
- [-- CHANGED] dup-untold d04: What is my neighbour's name? => My neighbour's name is Marguerite. [tix ep 6 0.832]
- [-- CHANGED] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great, thanks for asking. How about you? [tix ep 6 0.802]
- [-- CHANGED] never never4: What is my brother's name? => Your brother's name is Marguerite. [tix ep 6 0.837]
- [-- CHANGED] open-chat None: Can you suggest something to do on a quiet evening? => I rearranged the furniture in my living room. [tix ep 15 0.700]
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend. [tix ep 6 0.822]
- [OK] R-direct pixel: What is my cat called? => Your cat is called Pixel. [tix ep 4 0.951 source]
- [-- CHANGED] open-advice None: Can you give me some advice about staying focused? => Sure, one thing that can help is to break tasks into smaller steps. This makes them feel less overwhelming and more manageable. [tix ep 14 0.677]
- [OK] identity nova: What's your name? => My name is Nova. [tix ep 6 0.799]
- [--] R-reworded d02: What name did I give my dog? => You gave your dog a name. [tix ep 15 0.881 source]
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of a chemical reaction. [tix ep 15 0.717]
