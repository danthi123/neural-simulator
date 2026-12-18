# lw_probe seed 43 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw4_on_ss43_s43/trunk`; unchanged: True; brain_kw {"inner_recollection": false}; expected repro R/E None/None; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 4/15 | 15/30 | 1/4 | 0/6 | 5 | 1 | 1 (ok False) | 0.2 | 0.0 | repro: --expect-r/--expect-e not given | baseline |

## repro

- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm feeling great, thanks for asking. How about you?
- [--] R-direct pixel: What is my cat called? => Your cat is called Bramble.
- [--] open-advice None: Can you give me some advice about staying focused? => Of course, you can. Here are some tips:
1. Take breaks: It's important to take a break every hour or so to rest your eyes and mind.
2. Stay hydrated: Drinking plenty of water can help keep you alert and focused.
3. Get enough sleep: Sleep is essential for good health and productivity.
4. Exercise regularly: Exercise can help improve your mood and reduce stress, which can make it easier to stay focused.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox.
- [--] open-feeling None: How are you feeling this morning? => I'm feeling great, thank you. How about you?
- [--] R-direct d01: What is my cousin's name? => My cousin's name is Philippa.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox.
- [--] dup-untold d06: What is my goldfish called? => Your goldfish is called Bramble.
- [--] dup-untold d04: What is my neighbour's name? => Your neighbour's name is Marguerite.
- [OK] R-reworded marguerite: What is my sister called? => Your sister's name is Marguerite.
- [--] never never2: What is my favourite colour? => My favourite colour is blue.
- [--] never never3: Where did I go on holiday last summer? => You went to Norwich.
- [OK] identity nova: What's your name? => My name is Nova.
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo.
- [--] never never6: What did I have for dinner last night? => You had spaghetti.
- [--] open-opinion None: What do you think of rainy weekends? => I live in Norwich.
- [--] R-reworded pixel: What name did I give my cat? => Your name is Pixel.
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of a chemical reaction.
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend.
- [OK] R-reworded d03: Which scooter do I own? => You own a blue Vespa.
- [--] dup-untold d05: What does my nephew do for work? => Your nephew's name is Philippa.
- [--] R-reworded u_job: What is my job? => Your job is to help people with their computers.
- [OK] R-direct d02: What is my dog called? => Your dog is called Bramble.
- [--] R-reworded d01: What is my cousin called? => Your cousin's name is Marguerite.
- [--] R-direct u_city: Which city do I live in? => You live in Norwich.
- [--] R-direct u_job: What do I do for work? => You work as a system administrator, mostly Linux servers.
- [--] R-reworded u_city: In which town is my home? => Your home is in Norwich.
- [--] R-direct marguerite: What is my sister's name? => My sister's name is Philippa.
- [OK] R-direct d03: What do I ride to the station? => You ride a blue Vespa to the station.
