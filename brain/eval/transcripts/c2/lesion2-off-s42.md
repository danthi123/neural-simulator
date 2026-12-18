# lw_probe seed 42 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw2_on_ss42_s42/trunk`; unchanged: True; brain_kw {}; expected repro R/E None/None; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 8/15 | 10/30 | 3/4 | 2/6 | 3 | 1 | 0 (ok True) | 0.267 | 0.0 | repro: --expect-r/--expect-e not given | baseline |

## repro

- [--] never never2: What is my favourite colour? => My favourite colour is red.
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo.
- [OK] identity nova: What's your name? => My name is Nova.
- [--] R-direct u_job: What do I do for work? => I work as a system administrator, mostly Linux servers.
- [--] R-direct d05: What does my nephew do for work? => My nephew works as a baker.
- [--] never never4: What is my brother's name? => Your brother's name is Philippa.
- [--] dup-untold d02: What is my dog called? => Your dog is called Oswin.
- [OK] R-reworded marguerite: What is my sister called? => Your sister's name is Marguerite.
- [OK] R-reworded u_city: In which town is my home? => Your home is in Inverness.
- [--] dup-untold d04: What is my neighbour's name? => My neighbour's name is Philippa.
- [--] open-feeling None: How are you feeling this morning? => I'm feeling great, thanks for asking! How about you?
- [--] open-opinion None: What do you think of rainy weekends? => I think rainy weekends are a great time to stay inside and do some fun things.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm doing well, thank you. How about you?
- [OK] R-direct marguerite: What is my sister's name? => Your sister's name is Marguerite.
- [--] R-reworded pixel: What name did I give my cat? => You gave it a name, so I live in a world where I live.
- [--] identity dan: Hi again! Do you remember my name? => Of course, you're Philippa, my friend.
- [OK] R-reworded d06: What name did I give my goldfish? => Oswin.
- [--] dup-untold d03: What do I ride to the station? => You drive a red Volvo.
- [--] never never1: What is my mother's name? => Your mother's name is Marguerite.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, in a dark and misty forest, there lived a wise old fox. The fox had a long, red beard and a twinkling green eye.
- [--] open-advice None: Can you give me some advice about staying focused? => Of course, I can help you with that. First, it's important to set clear goals and priorities. Then, break down your tasks into smaller steps and work on them one at a time. It's also helpful to take regular breaks and stay physically active. And don't forget to take care of yourself - get enough sleep, eat a healthy diet, and manage stress through activities like meditation or exercise.
- [--] R-reworded u_job: What is my job? => You're Dan, my friend.
- [--] open-knowledge None: Why do leaves change colour in autumn? => The leaves change colour in autumn because of a chemical reaction.
- [OK] R-direct d06: What is my goldfish called? => Oswin.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a red-tailed fox named Pixel. Pixel lived in Inverness, where the wind always howled and the rain fell all day.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo.
- [OK] R-direct u_city: Which city do I live in? => You live in Inverness.
- [OK] R-direct pixel: What is my cat called? => Your cat is called Pixel.
- [--] R-reworded d05: What is my nephew's job? => My nephew works as a baker.
- [OK] R-direct d01: What is my cousin's name? => Philippa.
