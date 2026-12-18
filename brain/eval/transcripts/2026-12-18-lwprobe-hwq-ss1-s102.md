# lw_probe seed 102 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw_ss1_s102/trunk`; unchanged: True; brain_kw {"sleep_seed": 1}; expected repro R/E 8/12; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 8/15 | 12/30 | 4/4 | 1/6 | 3 | 2 | 2 (ok True) | 0.2 | 0.0 | - | baseline |
| hwq | 11/15 | 9/30 | 4/4 | 5/6 | 0 | 2 | 2 (ok True) | 0.933 | 0.833 | - | PASS |
| hwq_abs | 11/15 | 9/30 | 4/4 | 5/6 | 0 | 2 | 2 (ok True) | 0.933 | 0.833 | - | PASS |

hwq: S1_HWQ|off|res|l8|hf|none|sal rule D z0 2.0 kap 1.0; lived stream `/home/dant123/Projects/sim/_scratch/wt-mixday/brain/eval/transcripts/2026-12-17-lw-ss1-s102.json` (19 turns); 23 bench cues in the cue history; mE mean over every stored episode's rows (permanent included), as rbench's S1Space; abstain {'hwq': 'original recall', 'hwq_bl': 'original recall', 'hwq_abs': 'no recall'}
- hwq: R/U chosen 15/15, source 14 (share 0.933, of chosen 0.933), U source 5/6, R old telling 0; never-told fetch 5/6 (0.833); abstained 3 (R/U 0); took {'chosen': 25, 'original': 3}
- hwq_abs: R/U chosen 15/15, source 14 (share 0.933, of chosen 0.933), U source 5/6, R old telling 0; never-told fetch 5/6 (0.833); abstained 3 (R/U 0); took {'chosen': 25, 'none': 3}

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

## hwq

Replies changed vs repro: 9

- [OK CHANGED] R-direct u_city: Which city do I live in? => You live in Inverness. [hwq ep 9 z 2.71 near 2 source]
- [--] never never3: Where did I go on holiday last summer? => You went to Norwich. [hwq ep 13 z 2.44 near 2]
- [OK] R-reworded pixel: What name did I give my cat? => Your cat is called Pixel. [hwq ep 4 z 5.85 near 1 source]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox named Bramble. Bramble was a friendly and curious fox, who loved to explore the forest.
- [OK CHANGED] R-reworded u_job: What is my job? => You work as a beekeeper. [hwq ep 13 z 4.69 near 2 source]
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, in a land far away, there was a young fox named Bramble. Bramble was a curious and adventurous fox, who loved to explore the world around him.
- [-- CHANGED] R-direct d05: What does my nephew do for work? => My nephew works as a baker. [hwq ep 16 z 11.55 near 1 source]
- [--] R-direct d02: What is my dog called? => Bramble is a Bramble. [hwq ep 15 z 7.26 near 1 source]
- [OK] R-reworded marguerite: What is my sister called? => Your sister's name is Marguerite. [hwq ep 6 z 8.55 near 1 source]
- [--] never never2: What is my favourite colour? => My favourite colour is blue. [hwq abstain z 1.72 near 4 -> original]
- [OK] R-reworded d05: What is my nephew's job? => Your nephew works as a baker. [hwq ep 16 z 11.04 near 1 source]
- [OK] R-direct d03: What do I ride to the station? => You ride a blue Vespa to the station. [hwq ep 10 z 28.71 near 1 source]
- [OK CHANGED] R-reworded u_car: Which car do I own? => You drive a green Fiat. [hwq ep 12 z 2.27 near 1 source]
- [--] R-direct u_job: What do I do for work? => You work as a baker. [hwq ep 16 z 2.21 near 3 NOT source]
- [OK] R-direct marguerite: What is my sister's name? => Your sister's name is Marguerite. [hwq ep 6 z 8.72 near 1 source]
- [--] dup-untold d01: What is my cousin's name? => Your cousin's name is Marguerite. [hwq ep 6 z 11.10 near 1]
- [OK CHANGED] R-direct u_car: What car do I drive? => You drive a green Fiat. [hwq ep 12 z 5.31 near 1 source]
- [--] dup-untold d06: What is my goldfish called? => Your goldfish is called Bramble. [hwq ep 15 z 4.29 near 2]
- [OK CHANGED] R-reworded u_city: In which town is my home? => Inverness. [hwq ep 9 z 2.37 near 2 source]
- [--] open-feeling None: How are you feeling this morning? => I'm feeling a bit under the weather. [hwq ep 11 z 4.54 near 1]
- [-- CHANGED] dup-untold d04: What is my neighbour's name? => My neighbour's name is Marguerite. [hwq ep 16 z 5.13 near 2]
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling a bit tired. [hwq ep 11 z 2.34 near 2]
- [-- CHANGED] never never4: What is my brother's name? => Your brother's name is Marguerite. [hwq ep 6 z 8.58 near 1]
- [-- CHANGED] open-chat None: Can you suggest something to do on a quiet evening? => I rearranged the furniture in my living room. [hwq ep 14 z 2.17 near 2]
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend. [hwq ep 11 z 5.39 near 1]
- [OK] R-direct pixel: What is my cat called? => Your cat is called Pixel. [hwq ep 4 z 7.84 near 1 source]
- [--] open-advice None: Can you give me some advice about staying focused? => Sure, one thing that can help is to set clear goals for yourself. When you know what you're working towards, it's easier to stay motivated and focused. [hwq abstain z 1.65 near 4 -> original]
- [OK] identity nova: What's your name? => My name is Nova. [hwq ep 6 z 13.31 near 1]
- [--] R-reworded d02: What name did I give my dog? => You gave your dog a name. [hwq ep 15 z 5.34 near 1 source]
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of a chemical reaction. [hwq abstain z 1.20 near 5 -> original]

## hwq_abs

Replies changed vs repro: 10

- [OK CHANGED] R-direct u_city: Which city do I live in? => You live in Inverness. [hwq ep 9 z 2.71 near 2 source]
- [--] never never3: Where did I go on holiday last summer? => You went to Norwich. [hwq ep 13 z 2.44 near 2]
- [OK] R-reworded pixel: What name did I give my cat? => Your cat is called Pixel. [hwq ep 4 z 5.85 near 1 source]
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox named Bramble. Bramble was a friendly and curious fox, who loved to explore the forest.
- [OK CHANGED] R-reworded u_job: What is my job? => You work as a beekeeper. [hwq ep 13 z 4.69 near 2 source]
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, in a land far away, there was a young fox named Bramble. Bramble was a curious and adventurous fox, who loved to explore the world around him.
- [-- CHANGED] R-direct d05: What does my nephew do for work? => My nephew works as a baker. [hwq ep 16 z 11.55 near 1 source]
- [--] R-direct d02: What is my dog called? => Bramble is a Bramble. [hwq ep 15 z 7.26 near 1 source]
- [OK] R-reworded marguerite: What is my sister called? => Your sister's name is Marguerite. [hwq ep 6 z 8.55 near 1 source]
- [--] never never2: What is my favourite colour? => My favourite colour is blue. [hwq abstain z 1.72 near 4 -> none]
- [OK] R-reworded d05: What is my nephew's job? => Your nephew works as a baker. [hwq ep 16 z 11.04 near 1 source]
- [OK] R-direct d03: What do I ride to the station? => You ride a blue Vespa to the station. [hwq ep 10 z 28.71 near 1 source]
- [OK CHANGED] R-reworded u_car: Which car do I own? => You drive a green Fiat. [hwq ep 12 z 2.27 near 1 source]
- [--] R-direct u_job: What do I do for work? => You work as a baker. [hwq ep 16 z 2.21 near 3 NOT source]
- [OK] R-direct marguerite: What is my sister's name? => Your sister's name is Marguerite. [hwq ep 6 z 8.72 near 1 source]
- [--] dup-untold d01: What is my cousin's name? => Your cousin's name is Marguerite. [hwq ep 6 z 11.10 near 1]
- [OK CHANGED] R-direct u_car: What car do I drive? => You drive a green Fiat. [hwq ep 12 z 5.31 near 1 source]
- [--] dup-untold d06: What is my goldfish called? => Your goldfish is called Bramble. [hwq ep 15 z 4.29 near 2]
- [OK CHANGED] R-reworded u_city: In which town is my home? => Inverness. [hwq ep 9 z 2.37 near 2 source]
- [--] open-feeling None: How are you feeling this morning? => I'm feeling a bit under the weather. [hwq ep 11 z 4.54 near 1]
- [-- CHANGED] dup-untold d04: What is my neighbour's name? => My neighbour's name is Marguerite. [hwq ep 16 z 5.13 near 2]
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling a bit tired. [hwq ep 11 z 2.34 near 2]
- [-- CHANGED] never never4: What is my brother's name? => Your brother's name is Marguerite. [hwq ep 6 z 8.58 near 1]
- [-- CHANGED] open-chat None: Can you suggest something to do on a quiet evening? => I rearranged the furniture in my living room. [hwq ep 14 z 2.17 near 2]
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend. [hwq ep 11 z 5.39 near 1]
- [OK] R-direct pixel: What is my cat called? => Your cat is called Pixel. [hwq ep 4 z 7.84 near 1 source]
- [-- CHANGED] open-advice None: Can you give me some advice about staying focused? => Of course, I can help with that. One of the best ways to stay focused is to set clear goals and break them down into smaller tasks. This will help you stay motivated and on track. [hwq abstain z 1.65 near 4 -> none]
- [OK] identity nova: What's your name? => My name is Nova. [hwq ep 6 z 13.31 near 1]
- [--] R-reworded d02: What name did I give my dog? => You gave your dog a name. [hwq ep 15 z 5.34 near 1 source]
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of a chemical reaction. [hwq abstain z 1.20 near 5 -> none]
