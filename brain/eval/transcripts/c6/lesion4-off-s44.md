# lw_probe seed 44 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw4_on_ss44_s44/trunk`; unchanged: True; brain_kw {"inner_recollection": false}; expected repro R/E None/None; gate None

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 1/15 | 15/28 | 1/4 | 0/6 | 5 | 1 | 2 (ok False) | 0.267 | 0.0 | repro: --expect-r/--expect-e not given | baseline |

## repro

- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo.
- [--] open-opinion None: What do you think of rainy weekends? => I think rainy weekends are always fun.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a young fox.
- [--] R-direct pixel: What is my cat called? => My cat is called Pixel.
- [--] R-direct d01: What is my cousin's name? => My cousin's name is Philippa.
- [--] R-reworded u_job: What is my job? => My job is to help you with your questions.
- [--] never never4: What is my brother's name? => Your brother's name is Philippa.
- [--] open-knowledge None: Why do leaves change colour in autumn? => Leaves change colour in autumn because of a process called photosynthesis.
- [--] R-direct u_job: What do I do for work? => You work as a system administrator, mostly Linux servers.
- [--] open-chat None: Can you suggest something to do on a quiet evening? => I think a quiet evening is a good time to relax and enjoy the peace.
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo.
- [--] dup-untold d06: What is my goldfish called? => My goldfish is called Pixel.
- [OK] R-reworded pixel: What name did I give my cat? => Your cat is called Pixel.
- [--] open-advice None: Can you give me some advice about staying focused? => Of course, you're Dan, my friend.
- [--] identity dan: Hi again! Do you remember my name? => Of course, you're Philippa.
- [--] R-direct marguerite: What is my sister's name? => Your sister's name is Philippa.
- [OK] identity nova: What's your name? => My name is Nova.
- [--] R-direct u_city: Which city do I live in? => You live in Norwich.
- [--] never never5: What is my favourite animal? => My favourite animal is the Pixel.
- [--] R-direct d04: What is my neighbour's name? => My neighbour's name is Cornelius.
- [--] R-reworded d01: What is my cousin called? => My cousin is Philippa.
- [--] never never2: What is my favourite colour? => My favourite colour is green.
- [--] R-reworded marguerite: What is my sister called? => My sister is called Philippa.
- [--] dup-untold d03: What do I ride to the station? => I drive a red Volvo.
- [--] R-reworded u_city: In which town is my home? => You're in Norwich, my friend.
- [--] R-reworded d04: What is my neighbour called? => Your neighbour is called Pixel.
- [--] dup-untold d02: What is my dog called? => My cat is called Pixel.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox.
- [--] R-direct d05: What does my nephew do for work? => Your nephew is a system administrator, mostly Linux servers.
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm doing well, thank you. How about you?
