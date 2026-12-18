# lw_probe seed 100 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw2_on_ss100_s100/trunk`; unchanged: True; brain_kw {}; expected repro R/E None/None; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 8/15 | 13/30 | 3/4 | 0/6 | 3 | 2 | 1 (ok False) | 0.2 | 0.0 | repro: --expect-r/--expect-e not given | baseline |

## repro

- [OK] R-direct marguerite: What is my sister's name? => Marguerite.
- [OK] R-reworded pixel: What name did I give my cat? => You gave your cat the name Pixel.
- [--] never never6: What did I have for dinner last night? => You made a big pot of soup.
- [OK] identity nova: What's your name? => My name is Nova.
- [OK] R-direct d05: What does my nephew do for work? => Your nephew works as a baker.
- [--] never never5: What is my favourite animal? => My cat is called Pixel.
- [--] open-knowledge None: Why do leaves change colour in autumn? => Leaves change colour in autumn because they are called for.
- [--] R-reworded u_job: What is my job? => You work as a baker.
- [--] dup-untold d01: What is my cousin's name? => Your cousin's name is Marguerite.
- [--] open-chat None: Can you suggest something to do on a quiet evening? => Sure, you can make a big pot of soup.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo.
- [--] R-direct u_city: Which city do I live in? => You live in Norwich.
- [--] never never2: What is my favourite colour? => My favourite colour is red.
- [--] R-direct pixel: What is my cat called? => My cat is called Pixel.
- [OK] R-reworded marguerite: What is my sister called? => Marguerite.
- [OK] R-direct d02: What is my dog called? => Bramble.
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo.
- [--] dup-untold d06: What is my goldfish called? => Your goldfish is called Bramble.
- [OK] R-reworded d04: What is my neighbour called? => Cornelius.
- [OK] R-direct d04: What is my neighbour's name? => Cornelius.
- [--] open-advice None: Can you give me some advice about staying focused? => Sure, I made a big pot of soup yesterday.
- [--] R-reworded u_city: In which town is my home? => My dog is called Bramble.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm doing well, thank you. How about you?
- [OK] R-reworded d02: What name did I give my dog? => You gave Bramble as his name.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Sure, I drive a red Volvo.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once, there was a young fox who lived in Norwich.
- [--] R-direct u_job: What do I do for work? => I work as a baker.
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend.
- [--] dup-untold d03: What do I ride to the station? => You ride a red Volvo.
- [--] open-feeling None: How are you feeling this morning? => I'm doing well, thank you. How about you?
