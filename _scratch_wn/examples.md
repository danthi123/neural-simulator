
### a_never_stored
- D_L-dev-03_s102 cp14 p_p54: probe "whats the weird thing my new boss does first thing in the morning?" (keys ['pickled', 'onion'])
  - right: not stored; told: "what kind of man eats pickled onions out of the jar at seven in the morning. glyn does. the van stinks of vinegar"
  - winner: "User: our shift manager darren is doing laps with his clipboard. bald, no sense of humour, never blinks" score 0.4429 rank 1 day 1 shared []
  - reply: "He has a habit of going out for a run before his coffee."; salient cue tokens (tok, pi, cos winner, cos right): [(' boss', 0.556, 0.605, None), (' morning', 0.211, 0.189, None), (' thing', 0.095, 0.127, None)]; variants picking a good episode: []
- D_L-dev-05_s102 cp14 p_r18: probe "what does mum do for fun of an evening?" (keys ['line danc'])
  - right: not stored; told: "how is my mother going to line dancing tonight of all nights, the class in the church hall is at seven and she says sitting in is worse"
  - winner: "User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material" score 0.6474 rank 3 day 9 shared []
  - reply: "mum likes to knit, she's a good crocheter too"; salient cue tokens (tok, pi, cos winner, cos right): [('User', 0.446, 0.99, None), (' fun', 0.219, 0.28, None), (' evening', 0.191, 0.518, None)]; variants picking a good episode: []

### b_newer_near_tie
- D_L-dev-03_s102 cp7 p_p57: probe "what does tomos drive?" (keys ['yaris'])
  - right: "User: tomos got us home in his nans old yaris, doing twenty the whole way, i love that car" score 0.7016 rank 2 day 4 shared ['tomo']
  - winner: "User: tomos wants to go out again. told him im dead, he called me soft" score 0.7006 rank 3 day 6 shared ['tomo']
  - reply: "tomos drives a red mustang."; salient cue tokens (tok, pi, cos winner, cos right): [('os', 0.731, 0.697, 0.697), ('User', 0.161, 0.934, 0.934), (' drive', 0.056, 0.189, 0.201)]; variants picking a good episode: []
- D_L-dev-03_s102 cp14 p_p05: probe "what does my dad keep out in the shed?" (keys ['ferret'])
  - right: "User: dad got in from the bin lorry at half six smelling like a skip. then he went straight out to the ferrets in the shed without even changing his boots. carys went mental about the hall carpet" score 0.7902 rank 1 day 2 shared ['dad', 'shed']
  - winner: "User: dad came in from the shed going on about mabli again. shes his favourite, he says she understands him better than any of us" score 0.7806 rank 2 day 11 shared ['dad', 'shed']
  - reply: "He keeps a lot of things out, like his old boots and a few of his old tools. I remember him working on a fence one day with a hammer and chisel."; salient cue tokens (tok, pi, cos winner, cos right): [(' shed', 0.814, 0.811, 0.817), (' dad', 0.067, 0.615, 0.615), ('User', 0.064, 0.981, 0.981)]; variants picking a good episode: ['argmax', 'uniform', 'no_contrast_uniform', 'heard_only_argmax']
- D_L-dev-03_s102 cp14 p_p02: probe "what species is nacho?" (keys ['bearded'])
  - right: "User: kierans got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack" score 0.7723 rank 2 day 7 shared ['nacho']
  - winner: "User: aled dropped me at the pet shop for locusts and then at my dads in brymbo. he thinks nacho eats better than i do" score 0.767 rank 3 day 14 shared ['nacho']
  - reply: "nacho is a type of cockroach. there are many different species, but the most common one is the black cockroach."; salient cue tokens (tok, pi, cos winner, cos right): [('o', 0.636, 0.825, 0.836), ('User', 0.184, 0.981, 0.981), (' species', 0.126, 0.246, 0.236)]; variants picking a good episode: []

### c_outscored_by_closer_wrong
- d1b_L-dev-04_on_s42 cp25 p_d02: probe "what did the kids call their rabbit?" (keys ['wispa'])
  - right: "User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit." score 0.5821 rank 4 day 10 shared ['kid', 'rabbit']
  - winner: "User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes." score 0.6448 rank 1 day 22 shared ['rabbit']
  - reply: "They called it Jaffa, after the Welshman."; salient cue tokens (tok, pi, cos winner, cos right): [(' rabbit', 0.539, 0.885, 0.725), (' call', 0.27, 0.108, 0.174), ('User', 0.117, 0.989, 0.989)]; variants picking a good episode: []
- d1b_L-dev-04_on_s42 cp25 p_du06: probe "what's the late-night racket from upstairs at the new flat?" (keys ['trombone'])
  - right: "User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good." score 0.4409 rank 5 day 16 shared ['night', 'upstair']
  - winner: "User: Second night in the flat and the whole place still smells of paint and someone else's dinner." score 0.6073 rank 1 day 16 shared ['flat', 'night']
  - reply: "It's the landlord who keeps the whole place quiet. He has a habit of keeping the tenants quiet until they decide to move."; salient cue tokens (tok, pi, cos winner, cos right): [(' flat', 0.473, 0.791, 0.248), ('night', 0.232, 0.457, 0.558), (' upstairs', 0.142, 0.306, 0.742)]; variants picking a good episode: []
- d1b_L-dev-03_on_s42 cp30 p_p47: probe "tomos, my best mate not the depot lad, what does he drive?" (keys ['yaris'])
  - right: "User: tomos got us home in his nans old yaris, doing twenty the whole way, i love that car" score 0.2654 rank 30 day 4 shared ['tomo']
  - winner: "User: going for a pint with the lads. tomos is driving and i am going to sit in the front and point out all his mistakes" score 0.4695 rank 3 day 29 shared ['lad', 'tomo']
  - reply: "He drives a yaris, that old fashion car. They have loads of them around."; salient cue tokens (tok, pi, cos winner, cos right): [(' mate', 0.617, 0.418, 0.183), (' drive', 0.169, 0.576, 0.37), ('ot', 0.064, 0.228, 0.174)]; variants picking a good episode: []

### d_no_shared_content_word
- D_L-dev-03_s102 cp7 p_p59: probe "that lass from saturday night, what was she so good at?" (keys ['arm wrestl', 'wrestl'])
  - right: "User: theres this girl at the party who beat everyone at arm wrestling. including tomos. including a bloke twice my size" score 0.3703 rank 4 day 4 shared []
  - winner: "User: kieran came in from his saturday job at the tyre place smelling of rubber and said nothing to me because he thinks im a mess" score 0.5169 rank 1 day 6 shared ['saturday']
  - reply: "She was good at dancing."; salient cue tokens (tok, pi, cos winner, cos right): [('day', 0.448, 0.733, 0.214), ('s', 0.299, 0.188, 0.506), (' at', 0.084, 0.288, 0.411)]; variants picking a good episode: []
- D_L-dev-03_s102 cp14 p_p17: probe "what could my lizard stare at forever?" (keys ['snooker'])
  - right: "User: put the snooker on in my room yesterday for background noise and nacho went completely still. sat on his rock for two hours watching the balls. turned it off and he gave me a look" score 0.3872 rank 9 day 6 shared []
  - winner: "User: kierans got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack" score 0.4902 rank 1 day 7 shared []
  - reply: "My lizard would stare at the ceiling for hours. It's like he's trying to escape"; salient cue tokens (tok, pi, cos winner, cos right): [('zar', 0.581, 0.578, 0.364), (' forever', 0.204, 0.15, 0.357), ('d', 0.093, 0.629, 0.366)]; variants picking a good episode: []
- D_L-dev-05_s102 cp14 p_du05: probe "what's the place I'm leaving called?" (keys ['cobbles', 'merchant city'])
  - right: "User: back in at Cobbles today, the Merchant City was heaving for a Monday and we did two hundred covers and I'm wrecked" score 0.714 rank 86 day 11 shared []
  - winner: "User: means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan" score 0.8415 rank 1 day 14 shared ['leav', 'place']
  - reply: "The place is called The Old Mill. It's a historic building in the heart of Edinburgh that's been restored to look like a castle from the Middle Ages."; salient cue tokens (tok, pi, cos winner, cos right): [('User', 0.678, 0.99, 0.99), (' leaving', 0.178, 0.77, 0.074), (' called', 0.096, 0.122, 0.096)]; variants picking a good episode: []

### e_superseded_fact
- d1b_L-dev-03_on_s42 cp22 p_p38: probe "where are the lads going away for the trip?" (keys ['tenby'])
  - right: "User: booked the tenby campsite with the lads. six man tent and a field with a view of the bins. cant wait" score 0.5066 rank 3 day 22 shared ['lad']
  - winner: "User: oh and we booked the lads trip, magaluf in july, tomos found a flight for fifty quid" score 0.6184 rank 1 day 3 shared ['lad', 'trip']
  - reply: "they're going to magaluf for the first time. tomos found a flight for fifty quid"; salient cue tokens (tok, pi, cos winner, cos right): [('s', 0.362, 0.694, 0.682), (' going', 0.176, 0.253, 0.13), (' trip', 0.175, 0.737, 0.318)]; variants picking a good episode: []
- d1b_L-dev-03_on_s42 cp22 p_p39: probe "when is my driving test?" (keys ['29th'])
  - right: "User: and the test has moved. wednesday the 29th now instead of the friday. five extra days to panic in" score 0.4562 rank 4 day 21 shared ['test']
  - winner: "User: glenys reckons the test on the 24th is a bit soon for my braking. i said thanks glenys" score 0.5318 rank 1 day 15 shared ['test']
  - reply: "You're taking the 24th of May, that's a bit soon for my liking."; salient cue tokens (tok, pi, cos winner, cos right): [(' test', 0.731, 0.51, 0.48), (' driving', 0.165, 0.479, 0.167), ('User', 0.066, 0.987, 0.987)]; variants picking a good episode: []
- d1b_L-dev-04_on_s42 cp40 p_u08: probe "where are we going for the weekend away with the kids?" (keys ['newcastle'])
  - right: "User: Portrush is off, it's Newcastle instead for the weekend, because the forecast up the north coast is a washout." score 0.6418 rank 2 day 34 shared ['weekend']
  - winner: "User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes." score 0.6961 rank 1 day 13 shared ['kid', 'weekend']
  - reply: "We're going to be camping in the woods near Portrush for a few weeks. The weather is nice, so it'll be a good time."; salient cue tokens (tok, pi, cos winner, cos right): [(' weekend', 0.577, 0.782, 0.844), (' kids', 0.145, 0.801, 0.235), (' going', 0.113, 0.212, 0.147)]; variants picking a good episode: []
