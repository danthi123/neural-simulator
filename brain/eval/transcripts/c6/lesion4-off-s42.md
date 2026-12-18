# lw_probe seed 42 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw4_on_ss42_s42/trunk`; unchanged: True; brain_kw {"inner_recollection": false}; expected repro R/E None/None; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 4/15 | 15/30 | 1/4 | 0/6 | 5 | 4 | 1 (ok True) | 0.267 | 0.0 | repro: --expect-r/--expect-e not given | baseline |

## repro

- [--] never never2: What is my favourite colour? => My favourite colour is red.
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo.
- [OK] identity nova: What's your name? => My name is Nova.
- [--] R-direct u_job: What do I do for work? => I work as a system administrator, mostly Linux servers.
- [--] R-direct d05: What does my nephew do for work? => My nephew works as a baker.
- [--] never never4: What is my brother's name? => My brother's name is Philippa.
- [--] dup-untold d02: What is my dog called? => My goldfish is called Oswin.
- [--] R-reworded marguerite: What is my sister called? => My sister's name is Marguerite.
- [--] R-reworded u_city: In which town is my home? => My home is in Norwich.
- [--] dup-untold d04: What is my neighbour's name? => My neighbour's name is Philippa.
- [--] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking. How about you?
- [--] open-opinion None: What do you think of rainy weekends? => I live in Norwich, so I drive a red Volvo.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm doing well, thank you. How about you?
- [--] R-direct marguerite: What is my sister's name? => My sister's name is Marguerite.
- [OK] R-reworded pixel: What name did I give my cat? => You gave your cat the name Pixel.
- [--] identity dan: Hi again! Do you remember my name? => Of course, you're Philippa.
- [OK] R-reworded d06: What name did I give my goldfish? => You gave your goldfish the name Oswin.
- [--] dup-untold d03: What do I ride to the station? => You drive a red Volvo.
- [--] never never1: What is my mother's name? => My mother's name is Marguerite.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, in a quiet village, there lived a wise old fox. His name was Oswin.
- [--] open-advice None: Can you give me some advice about staying focused? => Sure, I drive a red Volvo.
- [--] R-reworded u_job: What is my job? => My job is to help you with your questions and provide information.
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of the decreasing daylight hours and cooler temperatures. As the days get shorter, the leaves stop producing chlorophyll, which is the green pigment that gives leaves their colour. Without chlorophyll, the leaves turn yellow, orange, red, or purple.
- [OK] R-direct d06: What is my goldfish called? => Your goldfish is called Oswin.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox named Pixel. Pixel lived in a forest, where he hunted rabbits and birds. One day, Pixel left his den and wandered off into the woods. He followed the scent of food until he got lost.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo.
- [--] R-direct u_city: Which city do I live in? => You live in Norwich.
- [--] R-direct pixel: What is my cat called? => My cat is called Pixel.
- [OK] R-reworded d05: What is my nephew's job? => Philippa works as a baker.
- [--] R-direct d01: What is my cousin's name? => My cousin's name is Philippa.
