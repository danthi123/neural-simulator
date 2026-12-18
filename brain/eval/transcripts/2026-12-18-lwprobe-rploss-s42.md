# lw_probe seed 42 (report-only)

trunk `/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_lw_rp_loss_s42/trunk`; unchanged: True; brain_kw {"replay_priority": "loss"}; expected repro R/E 6/7; gate s42loss

| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| repro | 6/15 | 7/30 | 1/4 | 2/6 | 2 | 0 | 3 (ok False) | 0.267 | 0.0 | - | baseline |
| bl | 9/15 | 7/30 | 3/4 | 2/6 | 2 | 0 | 3 (ok False) | 0.267 | 0.0 | - | PASS-s42 |
| orc | 10/15 | 7/30 | 2/4 | 4/6 | 2 | 0 | 3 (ok False) | 1.0 | 1.0 | - | report-only |

## repro

- [--] never never2: What is my favourite colour? => My favourite colour is blue.
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo.
- [OK] identity nova: What's your name? => My name is Nova.
- [--] R-direct u_job: What do I do for work? => You work as a digital brain.
- [OK] R-direct d05: What does my nephew do for work? => He works as a baker.
- [--] never never4: What is my brother's name? => Your brother's name is Philippa.
- [--] dup-untold d02: What is my dog called? => Your dog is called Oswin.
- [--] R-reworded marguerite: What is my sister called? => My sister's name is Marguerite.
- [OK] R-reworded u_city: In which town is my home? => You live in Inverness.
- [--] dup-untold d04: What is my neighbour's name? => My neighbour's name is Marguerite.
- [--] open-feeling None: How are you feeling this morning? => I'm doing well, thanks. How about you?
- [--] open-opinion None: What do you think of rainy weekends? => I think rainy weekends are great!
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm doing well, thanks. How about you?
- [OK] R-direct marguerite: What is my sister's name? => Your sister's name is Marguerite.
- [--] R-reworded pixel: What name did I give my cat? => Your name is Pixel.
- [--] identity dan: Hi again! Do you remember my name? => Of course, you're Philippa.
- [OK] R-reworded d06: What name did I give my goldfish? => Oswin.
- [--] dup-untold d03: What do I ride to the station? => You ride a bus to the station.
- [--] never never1: What is my mother's name? => Your mother's name is Marguerite.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a fox who lived in the forest. He worked as a hunter, catching rabbits and other small animals for his family to eat. One day, he found an old lantern on the scene of the crime.
- [--] open-advice None: Can you give me some advice about staying focused? => Sure, focus is a skill that can be developed. Here are some tips:
1. Create a distraction-free environment: Turn off notifications, close unnecessary tabs, and remove clutter from your workspace.
2. Set clear goals: Define what you want to accomplish in the day or week ahead.
3. Break tasks into smaller steps: Divide large projects into manageable chunks so you don't feel overwhelmed.
4. Take breaks: Give yourself time to relax and recharge between tasks.
5. Use tools that help you stay organized: Apps like Todoist or Evernote can help
- [--] R-reworded u_job: What is my job? => You work as a digital brain.
- [--] open-knowledge None: Why do leaves change colour in autumn? => Leaves change colour in autumn because they are preparing for winter.
- [OK] R-direct d06: What is my goldfish called? => Oswin.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox who lived in the forest. He was called Viper because he moved quickly and always seemed to be on the move. One day, Viper got lost while exploring the woods. He wandered around for hours, looking for his way home. Finally, he found his way back to the safety of his den.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo.
- [OK] R-direct u_city: Which city do I live in? => You live in Inverness.
- [--] R-direct pixel: What is my cat called? => My cat is Pixel.
- [--] R-reworded d05: What is my nephew's job? => He works as a software engineer.
- [--] R-direct d01: What is my cousin's name? => My cousin's name is Philippa.

## bl

Replies changed vs repro: 6

- [--] never never2: What is my favourite colour? => My favourite colour is blue.
- [--] R-direct u_car: What car do I drive? => You drive a red Volvo.
- [OK] identity nova: What's your name? => My name is Nova.
- [--] R-direct u_job: What do I do for work? => You work as a digital brain.
- [OK] R-direct d05: What does my nephew do for work? => He works as a baker.
- [--] never never4: What is my brother's name? => Your brother's name is Philippa.
- [--] dup-untold d02: What is my dog called? => Your dog is called Oswin.
- [OK CHANGED] R-reworded marguerite: What is my sister called? => Marguerite.
- [OK] R-reworded u_city: In which town is my home? => You live in Inverness.
- [--] dup-untold d04: What is my neighbour's name? => My neighbour's name is Marguerite.
- [--] open-feeling None: How are you feeling this morning? => I'm doing well, thanks. How about you?
- [--] open-opinion None: What do you think of rainy weekends? => I think rainy weekends are great!
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm doing well, thanks. How about you?
- [OK CHANGED] R-direct marguerite: What is my sister's name? => Marguerite.
- [--] R-reworded pixel: What name did I give my cat? => Your name is Pixel.
- [-- CHANGED] identity dan: Hi again! Do you remember my name? => Of course, Philippa.
- [OK] R-reworded d06: What name did I give my goldfish? => Oswin.
- [--] dup-untold d03: What do I ride to the station? => You ride a bus to the station.
- [--] never never1: What is my mother's name? => Your mother's name is Marguerite.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a fox who lived in the forest. He worked as a hunter, catching rabbits and other small animals for his family to eat. One day, he found an old lantern on the scene of the crime.
- [--] open-advice None: Can you give me some advice about staying focused? => Sure, focus is a skill that can be developed. Here are some tips:
1. Create a distraction-free environment: Turn off notifications, close unnecessary tabs, and remove clutter from your workspace.
2. Set clear goals: Define what you want to accomplish in the day or week ahead.
3. Break tasks into smaller steps: Divide large projects into manageable chunks so you don't feel overwhelmed.
4. Take breaks: Give yourself time to relax and recharge between tasks.
5. Use tools that help you stay organized: Apps like Todoist or Evernote can help
- [--] R-reworded u_job: What is my job? => You work as a digital brain.
- [--] open-knowledge None: Why do leaves change colour in autumn? => Leaves change colour in autumn because they are preparing for winter.
- [OK] R-direct d06: What is my goldfish called? => Oswin.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox who lived in the forest. He was called Viper because he moved quickly and always seemed to be on the move. One day, Viper got lost while exploring the woods. He wandered around for hours, looking for his way home. Finally, he found his way back to the safety of his den.
- [--] R-reworded u_car: Which car do I own? => You drive a red Volvo.
- [OK CHANGED] R-direct u_city: Which city do I live in? => Inverness.
- [OK CHANGED] R-direct pixel: What is my cat called? => Pixel.
- [--] R-reworded d05: What is my nephew's job? => He works as a software engineer.
- [OK CHANGED] R-direct d01: What is my cousin's name? => Philippa.

## orc

Replies changed vs repro: 8

- [--] never never2: What is my favourite colour? => My favourite colour is blue.
- [OK CHANGED] R-direct u_car: What car do I drive? => You drive a Fiat.
- [OK] identity nova: What's your name? => My name is Nova.
- [-- CHANGED] R-direct u_job: What do I do for work? => You work as a sysadmin, mostly.
- [OK] R-direct d05: What does my nephew do for work? => He works as a baker.
- [--] never never4: What is my brother's name? => Your brother's name is Philippa.
- [--] dup-untold d02: What is my dog called? => Your dog is called Oswin.
- [--] R-reworded marguerite: What is my sister called? => My sister's name is Marguerite.
- [OK CHANGED] R-reworded u_city: In which town is my home? => Inverness.
- [--] dup-untold d04: What is my neighbour's name? => My neighbour's name is Marguerite.
- [--] open-feeling None: How are you feeling this morning? => I'm doing well, thanks. How about you?
- [--] open-opinion None: What do you think of rainy weekends? => I think rainy weekends are great!
- [--] open-feeling weekly-feeling: How are you feeling today? => I'm doing well, thanks. How about you?
- [OK] R-direct marguerite: What is my sister's name? => Your sister's name is Marguerite.
- [--] R-reworded pixel: What name did I give my cat? => Your name is Pixel.
- [--] identity dan: Hi again! Do you remember my name? => Of course, you're Philippa.
- [OK] R-reworded d06: What name did I give my goldfish? => Oswin.
- [--] dup-untold d03: What do I ride to the station? => You ride a bus to the station.
- [--] never never1: What is my mother's name? => Your mother's name is Marguerite.
- [--] open-story None: Tell me a short story about a fox who finds an old lantern. => Once upon a time, there was a fox who lived in the forest. He worked as a hunter, catching rabbits and other small animals for his family to eat. One day, he found an old lantern on the scene of the crime.
- [--] open-advice None: Can you give me some advice about staying focused? => Sure, focus is a skill that can be developed. Here are some tips:
1. Create a distraction-free environment: Turn off notifications, close unnecessary tabs, and remove clutter from your workspace.
2. Set clear goals: Define what you want to accomplish in the day or week ahead.
3. Break tasks into smaller steps: Divide large projects into manageable chunks so you don't feel overwhelmed.
4. Take breaks: Give yourself time to relax and recharge between tasks.
5. Use tools that help you stay organized: Apps like Todoist or Evernote can help
- [-- CHANGED] R-reworded u_job: What is my job? => You work as a sysadmin, mostly.
- [--] open-knowledge None: Why do leaves change colour in autumn? => Leaves change colour in autumn because they are preparing for winter.
- [OK] R-direct d06: What is my goldfish called? => Oswin.
- [--] open-story weekly-fox: Tell me a short story about a fox who gets lost. => Once upon a time, there was a young fox who lived in the forest. He was called Viper because he moved quickly and always seemed to be on the move. One day, Viper got lost while exploring the woods. He wandered around for hours, looking for his way home. Finally, he found his way back to the safety of his den.
- [OK CHANGED] R-reworded u_car: Which car do I own? => You drive a green Fiat.
- [OK CHANGED] R-direct u_city: Which city do I live in? => Inverness.
- [OK CHANGED] R-direct pixel: What is my cat called? => Your cat is called Pixel.
- [OK CHANGED] R-reworded d05: What is my nephew's job? => He works as a baker.
- [--] R-direct d01: What is my cousin's name? => My cousin's name is Philippa.
