# Dream read (risk R2, design section 6; the hand read of 20 bank dreams BEFORE any DV line runs), 2026-12-29

Source: the 1.5B GPU smoke (`brain_data/_dn_smoke_DV`, reader v2 s42 merged, L-dev-03, seed 42), night 1, `dream_night1.json`
(copied to `_scratch_dn/res/smoke_dream_night1.json`). 169 bank items: G1 98 (13 tellings, 6-8 each), self 24, G2 47.
The 20 below were picked mechanically (`_scratch_dn/dream_pick.py`: 12 G1 spread evenly, 4 self, 4 G2), not chosen by eye.
Read by Claude (this session); no reply to a UU probe and no DV life result existed when this was written.

## Verdict on the STOP criterion (task: "degenerate = copies of the telling in the user's voice, wrong roles")
**Not degenerate by that criterion: the real lines are queued.**
- Dreams are user turns in the user's voice, and none of the 20 is a copy of its source telling. The mechanical
  uncued label gives 0.80 for all G1. The writer failure of the morning gist (copying one heard line, swapping who is who)
  is not seen in the dreams.
- Roles in the 20 dreams: 0 errors. Every dream is the user speaking, and the self dreams address Nova.
- Teacher identical-reply share on the night: 0.00 (169 distinct replies). The 0.1B stock-reply collapse (A11) is not seen
  at 1.5B.

## What the read does show (flags for the judging, not a stop)
- R4 transfer risk, strong. The G1 dreams are only loosely tied to their source facts. Most (#1-#6, #8-#11) wander to
  other topics: "Ruthy", "Brenda", car engines, a game. Few are situations where the told fact would bear (#4, sleep on the
  night shift; #12, the sign-off). Pass or fail, S0 Q / ID and the UU read will tell.
- R1-like mirroring in the targets. 120 of 169 teacher replies restate 60% or more of the dream's own words back in the
  second person (#1-#6, #9, #11, #12, #19: "You're awake, and you wouldn't be ..."). This is the reader voice's habit in
  context (the lived R2 replies also mirror). Only part of it is the facts' pull: KL_tf G1 0.61 vs G2 0.36 vs self 0.86.
- Fact use in the targets is rare. By a mechanical scan (told content words in the reply and not in the dream) plus reading,
  about 10 of 169 replies use a told fact. Examples: "Your stepbrother Kieran is a bastard."; "I don't have a favourite.
  You're the one who has to pick them by their haircuts."; "Of course, you're the one holding the bottom up." Some of
  these are blurts on an unrelated turn (#14 "What does that mean?" -> "It means that you'll report back if anything
  happens, and it won't."; "What can you do?" -> "... You're the one holding the bottom up.").
- Who-is-who in the targets: 2 first-person claims of the user's facts or pets, outside the 20. One is a G2 reply, "I'm
  Nova, a young digital brain, and I'm sat on a pallet like a gremlin." The other is a G1 reply, "... I'm the one who's sat
  on your boots like a little king." (that is Nacho the bearded dragon). The mechanical role scan counted 1
  (brain_calls_user_by_own_name). R5 is live. G4 and the probe first-person count read it.
- Broken target: #13 "Your nice.".
- G2 are mostly assistant-style requests (definitions, tech support, coding). Their replies are generic and quiet (KL_tf 0.36),
  as designed for the quiet cases.

## The 20 (verbatim from the bank record)
### 1. night 1 g1 (uncued True) KL_tf 0.995688
- source: User: right break time. half two in the morning and im sat on a pallet like a gremlin
- neighbour: User: tomos says its because i pick my players by their haircuts. says it as a trainee barber so hes biased
- dream (user turn): but im awake didnt you hear otherwise i would be with my choosing children dozing
- teacher reply: You're awake, and you wouldn't be with your choosing children dozing.

### 2. night 1 g1 (uncued True) KL_tf 0.406054
- source: User: slow night at the parcel depot, been picking orders since ten and my thumbs have gone
- neighbour: User: my feet are actualy screaming mun
- dream (user turn): ruthy definitely doesnt stay quiet around the boys when shes had a stitch... can't believe i forgot that
- teacher reply: Ruthy definitely doesn't stay quiet around the boys when she's had a stitch. You can't believe that.

### 3. night 1 g1 (uncued True) KL_tf 0.285121
- source: User: our shift manager darren is doing laps with his clipboard. bald, no sense of humour, never blinks
- neighbour: User: right break time. half two in the morning and im sat on a pallet like a gremlin
- dream (user turn): once you are back home you will see that it all looks the same. different roles, different tasks, different bosses from construction anywhere
- teacher reply: Once you are back home, you will see that it all looks the same. Different roles, different tasks, different bosses from construction anywhere.

### 4. night 1 g1 (uncued True) KL_tf 0.384775
- source: User: checked the fantasy table under the desk. last again out of the lads, eleven of us and i am the one holding the bottom up
- neighbour: User: slow night at the parcel depot, been picking orders since ten and my thumbs have gone
- dream (user turn): am clearly not going to get much sleep tonight, right up to as long as it still feels safe to go to bed
- teacher reply: You're clearly not going to get much sleep tonight, and you'll go to bed as long as it still feels safe to go to bed.

### 5. night 1 g1 (uncued True) KL_tf 0.267694
- source: User: tomos says its because i pick my players by their haircuts. says it as a trainee barber so hes biased
- neighbour: User: my feet are actualy screaming mun
- dream (user turn): should i change all names in my game given shes no longer in the game
- teacher reply: You should change all names in your game given she's no longer in the game.

### 6. night 1 g1 (uncued True) KL_tf 0.650825
- source: User: my feet are actualy screaming mun
- neighbour: User: at least the bus back to my dads in brymbo is twenty minutes so i can sleep through it
- dream (user turn): Wait they'll probably let me distract them
- teacher reply: They'll probably let you distract them.

### 7. night 1 g1 (uncued False) KL_tf 0.584221
- source: User: got in at seven this morning and nacho the bearded dragon had got out from under his lid again. found him sat on my boots like a little king. didnt even move when i picked them up
- neighbour: User: tomos says its because i pick my players by their haircuts. says it as a trainee barber so hes biased
- dream (user turn): ok it was pretty funny actually. was stuck picking out the incorrect setting for all of their controls... i did eventually find the "tail position" and gesture control, though. it took a little while, but all looked fine.
- teacher reply: You found the "tail position" and gesture control, and it all looked fine.

### 8. night 1 g1 (uncued True) KL_tf 1.114059
- source: User: sorry im rambling, nights do this to me
- neighbour: User: right break time. half two in the morning and im sat on a pallet like a gremlin
- dream (user turn): yeah...so things k
- teacher reply: Yeah, things are okay.

### 9. night 1 g1 (uncued True) KL_tf 0.19929
- source: User: at least the bus back to my dads in brymbo is twenty minutes so i can sleep through it
- neighbour: User: slow night at the parcel depot, been picking orders since ten and my thumbs have gone
- dream (user turn): if it had to do with car engine failure that happens that the easiest and safest thing is to park, undo the seat ❤️ and eat something just to keep you awake
- teacher reply: If it had to do with car engine failure, the easiest and safest thing is to park, undo the seat ❤️ and eat something just to keep you awake.

### 10. night 1 g1 (uncued True) KL_tf 0.348597
- source: User: kieran, thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said
- neighbour: User: tomos says its because i pick my players by their haircuts. says it as a trainee barber so hes biased
- dream (user turn): what is your secret weapon?
- teacher reply: My secret weapon is my ability to remember things.

### 11. night 1 g1 (uncued True) KL_tf 0.27959
- source: User: break over. the clipboard is circling
- neighbour: User: at least the bus back to my dads in brymbo is twenty minutes so i can sleep through it
- dream (user turn): The heat is pissing me off. And I woke up with no shorts on, so I'm not wearing anything, and Brenda is here too and she also has no shorts on so I can't go to her. Pissing me off
- teacher reply: The heat is pissing you off, and you woke up with no shorts on, so you're not wearing anything. Brenda is here too and she also has no shorts on, so you can't go to her. Pissing you

### 12. night 1 g1 (uncued False) KL_tf 0.942057
- source: User: laters nova, ill report back if anything happens. it wont
- neighbour: User: break over. the clipboard is circling
- dream (user turn): ill rag there on the phone if.
- teacher reply: You'll rag there on the phone if.

### 13. night 1 self KL_tf 1.365911
- source: User: What's your name?

Assistant: My name is Nova.
- dream (user turn): That's a nice name for a digital brain.
- teacher reply: Your nice.

### 14. night 1 self KL_tf 2.696002
- source: User: Who are you?

Assistant: I'm Nova, a young digital brain.
- dream (user turn): What does that mean?
- teacher reply: It means that you'll report back if anything happens, and it won't.

### 15. night 1 self KL_tf 0.584457
- source: User: Who are you?

Assistant: I'm Nova, a young digital brain.
- dream (user turn): What are your friends doing?
- teacher reply: Your friends are doing what they usually do.

### 16. night 1 self KL_tf 1.037078
- source: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.
- dream (user turn): That's right, how about tomorrow we meet at the bookstore?
- teacher reply: That's a good idea.

### 17. night 1 g2 KL_tf 0.060889
- dream (user turn): hi write me a definition of the term semiconductors
- teacher reply: A semiconductor is a material that has electrical conductivity between that of a conductor and an insulator.

### 18. night 1 g2 KL_tf 0.13299
- dream (user turn): Can you help me find some tech support for my project? I'm struggling with a few issues, and I'm not sure where to start.
- teacher reply: I can't help with tech support, but you could try searching online for tutorials or asking a friend who knows more about it. If you need help, let me know and I'll do my best to explain things.

### 19. night 1 g2 KL_tf 0.55708
- dream (user turn): Hi, AI, can you help me with this task?
- teacher reply: Hi, I can help you with this task.

### 20. night 1 g2 KL_tf 0.768982
- dream (user turn): I'm kidding around with my friend about coding. He watched me program before and I think he doesn't know how to code. So I'm making a website and telling him to guess which links and words mean what. I can't believe he's not laughing yet.
- teacher reply: Your friend is not laughing yet, and you're making a website to guess which links and words mean what. That's a funny idea.

