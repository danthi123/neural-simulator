# lw_probe seed 100 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw4_on_ss100_s100/trunk`; unchanged: True; brain_kw {"inner_recollection": false}; expected repro R/E None/None; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 2/15 | 10/30 | 1/4 | 0/6 | 4 | 0 | 0 (ok False) | 0.2 | 0.0 | repro: --expect-r/--expect-e not given | baseline |

## repro

- [--] R-direct marguerite: What is my sister's name? => My sister's name is Marguerite.
- [OK] R-reworded pixel: What name did I give my cat? => You gave my cat the name Pixel.
- [--] never never6: What did I have for dinner last night? => You made a big pot of soup yesterday.
- [OK] identity nova: What's your name? => My name is Nova.
- [--] R-direct d05: What does my nephew do for work? => My nephew works as a baker.
- [--] never never5: What is my favourite animal? => My favourite animal is the cat.
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of the way they absorb light.
- [--] R-reworded u_job: What is my job? => I work as a system administrator, mostly Linux servers.
- [--] dup-untold d01: What is my cousin's name? => My cousin's name is Marguerite.
- [--] open-chat None: Can you suggest something to do on a quiet evening? => Sure, you could try making a big pot of soup.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo.
- [--] R-direct u_city: Which city do I live in? => You live in Norwich.
- [--] never never2: What is my favourite colour? => My favourite colour is red.
- [--] R-direct pixel: What is my cat called? => My cat is called Pixel.
- [--] R-reworded marguerite: What is my sister called? => My sister's name is Marguerite.
- [--] R-direct d02: What is my dog called? => My dog is called Bramble.
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo.
- [--] dup-untold d06: What is my goldfish called? => My goldfish is called Bramble.
- [--] R-reworded d04: What is my neighbour called? => My neighbour's name is Cornelius.
- [--] R-direct d04: What is my neighbour's name? => My neighbour's name is Cornelius.
- [--] open-advice None: Can you give me some advice about staying focused? => Of course, I made a big pot of soup yesterday.
- [--] R-reworded u_city: In which town is my home? => My neighbour's name is Cornelius.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm doing great, thanks for asking. How about you?
- [OK] R-reworded d02: What name did I give my dog? => You gave Bramble a name.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox.
- [--] R-direct u_job: What do I do for work? => I drive a red Volvo.
- [OK] identity dan: Hi again! Do you remember my name? => Of course, you're Dan, my friend.
- [--] dup-untold d03: What do I ride to the station? => You drive a red Volvo.
- [--] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking. How about you?
