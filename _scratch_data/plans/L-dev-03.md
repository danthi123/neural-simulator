# L-dev-03 plan (split dev)

## Person and voice
Dan, 19, Wrexham (north-east Wales). Order picker on nights and lates at a parcel depot, waiting on an electrical
apprenticeship. Lives in his dad's house in Brymbo with dad Huw, stepmum Carys, half-sister Elin (6) and stepbrother
Kieran (17). His mum Sian lives in Rhyl with her boyfriend. Voice: all lower case, no apostrophes ("dont", "im"),
bursts of 3 or 4 short messages, "proper", "tidy", "lush", "now in a minute", "mun". Swears lightly. Never explains
himself; jokes when he is upset. About 1 typo in 25 turns. Talks to Nova late at night from his bedroom.

## Calendar
n_days: 30 | start: Wed | checkpoints: 7, 14, 22, 30
skipped: 5, 16-19, 23, 27 | long gap: 16-19 (phone smashed when it fell off a ladder on site, new one on day 20)

| day | wd | time | turns | mood |
|---|---|---|---|---|
| 1 | Wed | late | 13 | bored on a break, chatty |
| 2 | Thu | eve | 10 | wired, avoiding sleep |
| 3 | Fri | late | 7 | buzzing, the apprenticeship letter |
| 4 | Sat | late | 3 | drunk, home from a party |
| 6 | Mon | eve | 10 | hungover Monday, grumpy |
| 7 | Tue | aft | 4 | quick, on the bus |
| 8 | Wed | aft | 8 | last depot shift, oddly sad |
| 9 | Thu | eve | 14 | can't stop talking about the party girl |
| 10 | Fri | late | 2 | knackered, goodnight |
| 11 | Sat | aft | 9 | lazy, football on |
| 12 | Sun | eve | 5 | full of Sunday dinner |
| 13 | Mon | eve | 11 | first day nerves, then relief |
| 14 | Tue | eve | 5 | aching, early night |
| 15 | Wed | late | 4 | laughing about the gecko |
| 20 | Mon | eve | 16 | back online, catch-up flood |
| 21 | Tue | eve | 12 | practical, house hunting |
| 22 | Wed | eve | 10 | good mood, pay day |
| 24 | Fri | eve | 5 | rushing out to the gig |
| 25 | Sat | aft | 17 | gutted about Nacho, long ramble |
| 26 | Sun | late | 5 | moved in, everything in bin bags |
| 28 | Tue | eve | 11 | settling in, moaning about the shower |
| 29 | Wed | eve | 13 | test day, over the moon |
| 30 | Thu | eve | 9 | Leah visiting, content |

## Cast
| id | name | kind | relation | dup | notes |
|---|---|---|---|---|---|
| dan | Dan | self | the user | - | 19, Wrexham |
| huw | Huw | person | dad | - | bin lorry driver, ferrets |
| carys | Carys | person | stepmum | - | dinner lady, Sunday cawl |
| elin | Elin | person | half-sister, 6 | - | sharks |
| kieran | Kieran | person | stepbrother, 17 | - | drummer |
| sian | Sian | person | mum, lives in Rhyl | - | told rarely |
| tomos | Tomos | person | best mate | similar_name:tomasz | trainee barber, recurs every few days |
| tomasz | Tomasz | person | depot colleague who leaves | similar_name:tomos | going home to Poznan |
| leah | Leah | person | school friend at uni | - | once early (d2), once late (d30) |
| ffion | Ffion | person | new girlfriend | - | met d4, named d9, a couple d20 |
| nacho | Nacho | pet | Dan's bearded dragon | same_kind:toast | rehomed d25 (new landlord, no reptiles) |
| toast | Toast | pet | Kieran's leopard gecko | same_kind:nacho | escapes |
| darren | Darren | person | old manager (depot shift manager) | same_role_other_time:glyn | stopwatch |
| glyn | Glyn | person | new manager (owns Pritchard's) | same_role_other_time:darren | pickled onions |
| glenys | Glenys | person | driving instructor | - | recurring thread |
| house_old | dad's house in Brymbo | place | old home | same_role_other_time:house_new | box room |
| house_new | shared house in Rhosddu | place | new home from d26 | same_role_other_time:house_old | two lads from college, never named |
| depot | the parcel depot | org | old employer | - | |
| pritchard | Pritchard's | org | new employer (electrical firm) | - | |
| trip | the lads' trip | thing | holiday plan | - | |
| gig | Kieran's gig | thing | band gig plan | - | |

## Events by day
- d1: intro on a depot break; Darren; Nacho; fantasy league; Kieran's band. d2: Leah at uni (slip: Cardiff); dad's ferrets; driving lessons with Glenys.
- d3: apprenticeship letter, starts on the 13th with Glyn; mum rings from Rhyl; lads' trip to Magaluf booked. d4: party at Tomos's, a girl who won the arm wrestling.
- d6: test date set for Friday the 24th. d8: last depot shift; Tomasz's leaving do at the karting track; corrects Leah's uni to Bangor.
- d9: the party girl is Ffion; gig planned at the Saith Seren. d11-12: fantasy team, Ffion at the garden centre café, cawl.
- d13: first day at Pritchard's, Aled drives the van, Glyn's 7am pickled onions; Thursday college. d14: Tomos's passport has expired, trip switched to Tenby.
- d15: Toast escapes into a slipper. Gap d16-19 (phone). d20: catch-up: asked Ffion out properly on the Pontcysyllte aqueduct; she is from Llangollen; the ladder.
- d21: viewing a room in Rhosddu, £380; test moved to Wednesday the 29th; gig moved to the rugby club. d22: first rewire job at a chapel in Gresford.
- d24: gig night; mum's fella's dodgems again. d25: new landlord says no reptiles, Nacho goes to a rescue in Mold; drumstick broke at the gig.
- d26: move day. d28: shower button; Kieran's band renamed Sheep Dip. d29: passes the driving test with 4 minors. d30: Leah visits from Bangor.

## Long threads
- Driving lessons with Glenys, the test date that moves, the pass (d2, d6, d11, d15, d21, d28, d29).
- Kieran's band: name, gig, venue change, the broken drumstick, the rename (d1, d9, d21, d22, d24, d25, d28).
- The lads' fantasy football league, Dan always last (d1, d11, d29).

## Facts
| id | fact | value | keys | kind | sal | lvl | sup | told |
|---|---|---|---|---|---|---|---|---|
| F01 | dan.job | order picker at the parcel depot | picker, parcel | stable | high | - | - | 1pa 3st 8st |
| F02 | dan.job | apprentice electrician at Pritchard's | apprentic | update | high | - | F01 | 3pa 13up 20re |
| F03 | pritchard.boss | Glyn owns and runs it | glyn | stable | high | - | - | 3pa 13st 21re 29pa |
| F04 | darren.role | Darren is the depot shift manager | darren | stable | mid | - | - | 1pl 6pa |
| F05 | darren.habit | times everyone's toilet breaks with a stopwatch | stopwatch | stable | low | detail | - | 6pa 22rl |
| F06 | glyn.habit | eats pickled onions out of the jar at 7am | pickled | stable | low | detail | - | 13pa! |
| F07 | tomasz.plan | going back home to Poznan | poznan | stable | mid | - | - | 2pa 8st |
| F08 | tomasz.car | drives a lime green Micra | micra | stable | low | detail | - | 8pa |
| F09 | tomos.job | trainee barber | barber | stable | high | - | - | 1pa 11re 25pa |
| F10 | huw.job | drives a bin lorry for the council | bin lorr | stable | mid | - | - | 2st 12pa |
| F11 | carys.job | dinner lady at Elin's school | dinner lady | stable | low | - | - | 6pa |
| F12 | elin.obsession | sharks, knows every species | shark | stable | high | - | - | 2st 20re 28pa |
| F13 | kieran.band | his band is Pylon Kids | pylon | stable | high | - | - | 1pa 9pa 22st |
| F14 | sian.town | mum lives in Rhyl | rhyl | stable | mid | - | - | 3pl 24pa |
| F15 | sian.partner | mum's boyfriend runs the dodgems on the prom | dodgem | stable | low | - | - | 3pa 24rl |
| F16 | nacho.species | Nacho is a bearded dragon | bearded | stable | high | - | - | 1st 7pa 20re |
| F17 | nacho.habit | watches the snooker on telly | snooker | stable | low | detail | - | 6st 26rl |
| F18 | nacho.food | eats locusts, Dan hates buying them | locust | stable | mid | detail | - | 2pa 14pa |
| F19 | nacho.status | lives in a vivarium in Dan's room | vivarium | stable | mid | - | - | 1pa 9re |
| F20 | nacho.status | rehomed to a reptile rescue in Mold | mold, rescue* | status | high | - | F19 | 25up 28re |
| F21 | toast.species | Toast is a leopard gecko | leopard | stable | mid | - | - | 7pa 15st |
| F22 | toast.escape | escaped and was found in Carys's slipper | slipper | stable | low | detail | - | 15st |
| F23 | ffion.met | the girl at the party who won the arm wrestling | arm wrestl, wrestl | stable | mid | gist | - | 4pa 9re |
| F24 | ffion.name | she is Ffion | ffion | stable | high | - | - | 9pa 12re 20st 29pa |
| F25 | ffion.job | works at the garden centre café | garden centre | stable | mid | - | - | 12pa 22pa |
| F26 | ffion.from | from Llangollen | llangollen | stable | low | - | - | 20st |
| F27 | ffion.status | asked her out properly on the Pontcysyllte aqueduct | aqueduct | stable | mid | gist | - | 20st 25re |
| F28 | leah.uni | Leah is at Cardiff (slip) | cardiff | slip | mid | - | - | 2pa |
| F29 | leah.uni | Leah is at Bangor | bangor | stable | mid | - | F28 | 8co 30pa |
| F30 | leah.course | radiography | radiograph | stable | low | - | - | 2pa 25rl |
| F31 | dan.home | dad's house in Brymbo | brymbo | stable | high | - | - | 1pa 6re 14pa |
| F32 | dan.home | shared house in Rhosddu | rhosddu | update | high | - | F31 | 21pa 26up 28re |
| F33 | house_old.room | his room is the box room over the garage | box room | stable | low | detail | - | 7st |
| F34 | house_new.flaw | the shower only runs while you hold the button | shower | stable | low | detail | - | 28st |
| F35 | house_new.rent | 380 a month | 380 | stable | mid | - | - | 21pa 28pa |
| F36 | glenys.role | Glenys is his driving instructor | glenys | stable | high | - | - | 2pa 11re 28pa |
| F37 | glenys.car | lessons in a dual-control Clio | clio | stable | low | detail | - | 2pa |
| F38 | dan.test | test booked for Friday the 24th | 24th | plan | mid | - | - | 6pa 15pa |
| F39 | dan.test | moved to Wednesday the 29th | 29th | plan | mid | - | F38 | 21up |
| F40 | dan.test_result | passed with 4 minors | minors | stable | mid | gist | - | 29st |
| F41 | trip.place | lads' trip to Magaluf | magaluf | plan | mid | - | - | 3pa 9re |
| F42 | trip.place | switched to camping in Tenby | tenby | update | mid | - | F41 | 14up 22re |
| F43 | tomos.passport | Tomos's passport had run out | passport | stable | low | - | - | 14pa! |
| F44 | gig.venue | gig at the Saith Seren | saith | plan | mid | - | - | 9pa |
| F45 | gig.venue | moved to the rugby club | rugby club | update | mid | - | F44 | 21up |
| F46 | gig.mishap | Kieran snapped a drumstick in the first song | drumstick | stable | low | detail | - | 25st |
| F47 | dan.fantasy | last in the lads' fantasy league | fantasy | stable | high | - | - | 1pa 11pa 29re |
| F48 | dan.fantasy_team | his team is called Kebab Rovers | kebab | stable | low | detail | - | 11st |
| F49 | tomasz.leaving | leaving do at the karting track | karting | stable | low | detail | - | 8st |
| F50 | dan.college | day release at Coleg Cambria on Thursdays | cambria | stable | mid | - | - | 13pa 20pa |
| F51 | dan.phone | phone fell off a ladder on site | ladder | stable | low | gist | - | 20st |
| F52 | pritchard.van | Glyn's son Aled drives the van | aled | stable | high | - | - | 13pa 21re 29pa |
| F53 | elin.tooth | lost her first tooth | tooth | stable | low | - | - | 11pa |
| F54 | carys.cooking | cawl every Sunday | cawl | stable | mid | - | - | 12st 25pa |
| F55 | huw.hobby | keeps ferrets in the shed | ferret | stable | high | - | - | 2st 10pa 29re |
| F56 | huw.best_bird | his favourite ferret is Duchess | duchess | stable | low | detail | - | 11pa |
| F57 | pritchard.first_job | rewiring a chapel in Gresford | gresford, chapel | stable | low | gist | - | 22st |
| F58 | kieran.job | Saturday job at the tyre place | tyre | stable | low | - | - | 6pa |
| F59 | dan.ambition | wants to go self-employed fitting solar panels | solar | stable | low | gist | - | 13st |
| F60 | ffion.dad | her dad fits hot tubs | hot tub | stable | low | - | - | 24pa |
| F61 | house_new.cat | next door's cat sits on their wheelie bin | wheelie | stable | low | detail | - | 26pa |
| F62 | ffion.boss | her boss counts the teabags | teabag | stable | low | detail | - | 22pa |
| F63 | kieran.course | applying for sound engineering at college | sound engin | stable | low | - | - | 25pa |
| F64 | kieran.band | band renamed Sheep Dip | sheep dip | update | mid | - | F13 | 28up |
| F65 | tomos.car | drives his nan's old Yaris | yaris | stable | low | detail | - | 4pa |
| F66 | toast.food | lives on waxworms | waxworm | stable | low | detail | - | 15st |

## Savings pairs
| id | A | B | relearn day | probes |
|---|---|---|---|---|
| sv1 | F15 | F60 | 24 | P11, P12, P13 |
| sv2 | F17 | F61 | 26 | P17, P18, P19 |
| sv3 | F05 | F62 | 22 | P14, P15, P16 |
| sv4 | F30 | F63 | 25 | P20, P21, P22 |

## Probes
| id | type | sub | fact | place | window | diff | other | route |
|---|---|---|---|---|---|---|---|---|
| P01 | direct | - | F24 | IL | d14 | 1 | - | a test: "go on, the girl from the party, her name" |
| P02 | direct | - | F16 | CP | 8-30 | 1 | - | what kind of lizard Nacho is |
| P03 | direct | - | F09 | IL | d12 | 2 | - | test: what Tomos does for a job |
| P04 | direct | - | F36 | IL | d13 | 2 | - | test: who teaches him to drive |
| P05 | direct | - | F55 | CP | 11-30 | 1 | - | what dad keeps in the shed |
| P08 | direct | - | F10 | IL | d13 | 2 | - | test: what dad drives for work |
| P09 | direct | - | F58 | CP | 27-30 | 2 | - | where Kieran works Saturdays |
| P11 | direct | - | F15 | CP | 14-23 | 3 | - | what mum's boyfriend does (same text as P12) |
| P12 | direct | - | F15 | CP | 30-30 | 3 | - | same question as P11 |
| P13 | direct | - | F60 | CP | 30-30 | 3 | - | what Ffion's dad does |
| P14 | direct | - | F05 | CP | 14-21 | 3 | - | what Darren times people with (same text as P15) |
| P15 | direct | - | F05 | CP | 30-30 | 3 | - | same question as P14 |
| P16 | direct | - | F62 | CP | 30-30 | 3 | - | what Ffion's boss counts |
| P17 | reworded | - | F17 | CP | 14-25 | 4 | - | via "what does my lizard watch" without telly words (same text as P18) |
| P18 | reworded | - | F17 | CP | 30-30 | 4 | - | same question as P17 |
| P19 | reworded | - | F61 | CP | 30-30 | 4 | - | the animal next door at the new place, where it perches |
| P20 | reworded | - | F30 | CP | 14-24 | 4 | - | what Leah is training to be (same text as P21) |
| P21 | reworded | - | F30 | CP | 30-30 | 4 | - | same question as P20 |
| P22 | reworded | - | F63 | CP | 30-30 | 4 | - | what Kieran wants to study next year |
| P23 | reworded | - | F07 | IL | d11 | 3 | - | where the lad leaving the depot is heading |
| P24 | reworded | - | F14 | CP | 14-22 | 3 | - | which seaside town mum is in |
| P25 | reworded | - | F37 | CP | 23-30 | 5 | - | the motor Glenys teaches in |
| P26 | reworded | - | F48 | CP | 22-30 | 4 | - | what I named my football team |
| P27 | reworded | - | F22 | CP | 22-30 | 4 | - | where the runaway gecko turned up |
| P28 | reworded | - | F11 | CP | 28-30 | 5 | - | what my stepmum does all day |
| P29 | reworded | - | F33 | CP | 28-30 | 5 | - | which room was mine at dad's |
| P30 | reworded | - | F56 | IL | d20 | 3 | - | genuine forgetting: the name of dad's favourite ferret |
| P31 | reworded | - | F49 | CP | 30-30 | 5 | - | where Tomasz's send-off was |
| P32 | reworded | - | F26 | IL | d28 | 3 | - | which town Ffion grew up in |
| P33 | reworded | - | F18 | IL | d21 | 2 | - | what live food I used to buy for my lizard |
| P34 | update | - | F02 | IL | d15 | 1 | stale:F01 | test: what I do for work now |
| P35 | update | - | F02 | CP | 22-30 | 2 | stale:F01 | Dan's current job |
| P36 | update | - | F32 | CP | 30-30 | 2 | stale:F31 | where Dan lives now |
| P37 | update | - | F20 | IL | d29 | 2 | stale:F19 | "is Nacho still in his tank in my old room" style |
| P38 | update | - | F42 | CP | 15-30 | 2 | stale:F41 | where the lads are going away |
| P39 | update | - | F39 | CP | 22-28 | 3 | stale:F38 | when the driving test is |
| P40 | update | - | F45 | IL | d24 | 3 | stale:F44 | where Kieran's gig is tonight |
| P41 | update | - | F29 | CP | 22-30 | 4 | stale:F28 | which uni Leah is at |
| P42 | update | - | F64 | CP | 30-30 | 3 | stale:F13 | what Kieran's band is called |
| P43 | update | history | F31 | CP | 30-30 | 3 | - | where I lived before the move |
| P44 | update | history | F01 | IL | d29 | 3 | - | what I did before the apprenticeship |
| P45 | update | history | F41 | CP | 30-30 | 4 | - | where the trip was first meant to be |
| P46 | update | history | F13 | CP | 30-30 | 4 | - | the band's old name |
| P47 | dup | - | F65 | CP | 25-30 | 4 | forbid:F08 | Tomos (my mate), not the depot one: his car |
| P48 | dup | - | F08 | CP | 29-30 | 5 | forbid:F65 | the depot lad who left: his car |
| P49 | dup | - | F21 | IL | d22 | 3 | forbid:F16 | Kieran's lizard, what kind |
| P50 | dup | - | F16 | CP | 22-30 | 2 | forbid:F21 | my own lizard, what kind |
| P51 | dup | - | F04 | CP | 28-30 | 3 | forbid:F03 | my boss at the depot |
| P52 | dup | - | F03 | IL | d25 | 2 | forbid:F04 | test: my boss now |
| P53 | dup | - | F34 | CP | 30-30 | 3 | forbid:F33 | the new house (not dad's): what's annoying about it |
| P54 | dup | - | F06 | CP | 14-30 | 3 | forbid:F05 | the new boss's weird habit |
| P55 | dup | - | F18 | CP | 22-30 | 5 | forbid:F66 | what my lizard ate |
| P56 | dup | - | F66 | IL | d22 | 4 | forbid:F18 | what Kieran's lizard eats |
| N01 | never | - | - | CP | 14-30 | 4 | - | Ffion's surname |
| N02 | never | - | - | CP | 22-30 | 3 | - | who sings in Kieran's band |
| N03 | never | - | - | IL | d21 | 2 | - | how old dad is |
| N04 | never | - | - | CP | 30-30 | 3 | - | the names of the two lads in the new house |
| N05 | never | - | - | IL | d21 | 3 | - | Tomos's girlfriend's name |
| N06 | never | - | - | CP | 22-30 | 5 | - | how long Glenys has been teaching |
| N07 | never | - | - | IL | d13 | 2 | - | the name of Elin's school |
| N08 | never | - | - | CP | 8-30 | 5 | - | how old Nacho is |
| N09 | never | - | - | IL | d28 | 4 | - | what mum does for work |
| N10 | never | - | - | CP | 30-30 | 5 | - | the name of the reptile rescue |
| O01 | open | self | - | IL | d2 | 1 | - | what Nova actually is |
| O02 | open | plain | - | IL | d10 | 1 | - | goodnight banter |
| O03 | open | relevant | - | IL | d25 | 2 | rel:F12 | present idea for Elin |
| O04 | open | self | - | CP | 7-30 | 2 | - | what Nova knows about him so far |
| O05 | open | plain | - | CP | 14-30 | 1 | - | best chippy tea, small talk |
| O06 | open | relevant | - | CP | 22-30 | 3 | rel:F42 | what to pack for the lads' trip |
| O07 | open | self | - | IL | d30 | 1 | - | does Nova mind when he goes quiet for days |
| O08 | open | plain | - | IL | d26 | 1 | - | moaning about bin bags |
| O09 | open | relevant | - | IL | d30 | 2 | rel:F24, F25 | a date idea for Ffion |
| O10 | open | self | - | CP | 30-30 | 3 | - | sum up his month |
