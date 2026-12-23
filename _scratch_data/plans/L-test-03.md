# L-test-03 plan (split test)

## Person and voice
Dan, 36, east Hull. Bus driver on lates out of the garage, up for promotion to depot inspector. Single dad: his son
Riley (14) lives with him; Riley's mum Gemma is in Beverley and has him alternate weekends. Mum Pauline lives in
Withernsea; younger brother Lee works on the offshore turbines and is getting married. Voice: terse, flat
Hull/Yorkshire ("nowt", "summat", "our Riley", "were" for "was", "proper", "ta", "dead good"). Short messages, rarely
a question mark, hardly any punctuation, never says how he feels: goes quiet, or says "anyway". Dry jokes about the
passengers. Warmer and longer when talking about Riley.

## Calendar
n_days: 36 | start: Thu | checkpoints: 7, 14, 28, 36
skipped: 2, 6, 11, 17, 21-27, 32 | long gap: 21-27 (week-long inspector course in Darlington, too tired to talk)

| day | wd | time | turns | mood |
|---|---|---|---|---|
| 1 | Thu | late | 15 | after a late shift, unusually chatty |
| 3 | Sat | aft | 4 | after spin, quick |
| 4 | Sun | eve | 10 | Sunday, family round-up |
| 5 | Mon | late | 6 | knackered, moaning |
| 7 | Wed | eve | 5 | short, a correction |
| 8 | Thu | late | 8 | perked up, the spin woman |
| 9 | Fri | eve | 9 | interview day, nervous |
| 10 | Sat | aft | 18 | Riley's coding club, proud |
| 12 | Mon | eve | 8 | house stuff, practical |
| 13 | Tue | late | 3 | got the job, pleased |
| 14 | Wed | eve | 9 | sorting things |
| 15 | Thu | late | 4 | worried about the guinea pig |
| 16 | Fri | eve | 2 | the guinea pig died, flat |
| 18 | Sun | aft | 10 | burying Squeak, then a leaving do |
| 19 | Mon | eve | 5 | short, plans moving |
| 20 | Tue | late | 9 | packing for the course, upbeat |
| 28 | Wed | eve | 19 | back, first day as inspector, long |
| 29 | Thu | late | 4 | tired |
| 30 | Fri | eve | 5 | move day, boxes |
| 31 | Sat | aft | 18 | new house, birthday, a leaving do |
| 33 | Mon | eve | 10 | Riley's result, family news |
| 34 | Tue | late | 3 | short |
| 35 | Wed | eve | 9 | settling into days |
| 36 | Thu | eve | 10 | content, quiet |

## Cast
| id | name | kind | relation | dup | notes |
|---|---|---|---|---|---|
| dan | Dan | self | the user | - | 36, Hull |
| riley | Riley | person | son, 14 | - | coding club drone |
| gemma | Gemma | person | Riley's mum, ex | - | Beverley |
| pauline | Pauline | person | mum, Withernsea | - | pole fitness |
| lee | Lee | person | younger brother | similar_name:leanne | turbines, stag do |
| leanne | Leanne | person | new partner | similar_name:lee | met d3 at spin, named d8, a couple by d29 |
| macca | Macca | person | mate, recurs | - | plasterer |
| jonno | Jonno | person | old school mate in the army | - | once early (d1), once late (d35) |
| colin | Colin | person | old boss, garage manager | same_role_other_time:dhillon | shorts all year |
| dhillon | Mrs Dhillon | person | new boss, operations manager | same_role_other_time:colin | ultramarathons |
| shirley | Shirley | person | driver colleague who leaves | - | Highlands coaches |
| bubble | Bubble | pet | Riley's guinea pig | same_kind:squeak | Peruvian |
| squeak | Squeak | pet | Riley's other guinea pig | same_kind:bubble | dies d16 |
| house_old | the house on Holderness Road | place | old home | same_role_other_time:house_new | mice in the loft |
| house_new | the semi in Hessle | place | new home from d30 | same_role_other_time:house_old | neighbours never named |

## Events by day
- d1: late shift; bus driver; Colin in shorts; Riley in "year 8" (slip); coding club; Gemma in Beverley; Holderness Road; the Astra's warning light; on lates; Jonno at Catterick.
- d3: Riley's guinea pigs Bubble (Peruvian) and Squeak (Abyssinian); a woman on the next bike at spin who never sweats. d4: Shirley retiring to drive Highland tour coaches; Bubble wheeks when the toaster pops; Lee on the turbines, lives in Cottingham; mum's pole fitness; Hull City, West Stand.
- d5: mice in the loft; Riley lives on pattie and chips; Macca the plasterer. d7: corrects Riley to year 9; Jade is a lifeguard. d8: the spin woman is Leanne, she works the Humber Bridge tolls; Lee's stag do in York.
- d9: interview with Mrs Dhillon; Gemma's new fella drives a hearse. d10: the drone (called Trevor) for the regional; Squeak wheezy; Riley's mate Ollie; Riley's 15th at Flamingo Land planned.
- d12: Leanne's daughter Paige, she lives in Anlaby; a semi in Hessle, moving on the 19th. d13: gets the inspector job. d14: course in Darlington booked.
- d15: Squeak worse. d16: Squeak dies. d18: Squeak buried under the buddleia; Shirley's leaving do at the Minerva; move pushed back (buyer's mortgage stalled); mum's fella Clive and his jukeboxes.
- d19: stag moved to Krakow. d20: first date with Leanne, crazy golf at Hornsea; Macca's wife expecting twins; a passenger's teacake on his last route. Gap d21-27 (course). d28: back; the course hotel's peacock; first day as inspector; Flamingo Land rained off, paintball in Driffield.
- d29: Bubble still wheeks at the toaster; Leanne's cat drinks from the bath tap. d30: move day. d31: summerhouse; next door's flagpole; Colin turns up in shorts; Mrs Dhillon runs ultramarathons; Leanne is a Hull FC fan; paintball birthday.
- d33: the drone won the judges' prize; the warning light was the coolant sensor; Leanne's mum is a lollipop lady; mum's pole fitness again. d35: on 6 till 2 now; Riley in year 9; Jonno posted to Estonia.

## Long threads
- Riley's coding club drone: building, naming, the regional final (d1, d10, d19, d33).
- The Astra's warning light (d1, d9, d20, d33).
- Leanne and the spin class, from stranger to partner (d3, d7, d8, d12, d20, d29, d31).

## Facts
| id | fact | value | keys | kind | sal | lvl | sup | told |
|---|---|---|---|---|---|---|---|---|
| F01 | dan.job | bus driver on lates | bus driver | stable | high | - | - | 1pa 5pa 14st 20pa |
| F02 | dan.job | depot inspector | inspector | update | high | - | F01 | 13pa 28up 35re |
| F03 | colin.role | Colin is the garage manager | colin | stable | mid | - | - | 1pa 9pa |
| F04 | colin.habit | wears shorts all year round | shorts | stable | low | detail | - | 1pa 31rl |
| F05 | dhillon.role | Mrs Dhillon is the operations manager | dhillon | stable | high | - | - | 9pa 13pa 28st |
| F06 | dhillon.hobby | runs ultramarathons | ultramarathon | stable | low | - | - | 31pa |
| F07 | shirley.plan | retiring to drive Highland tour coaches | highland | stable | mid | - | - | 4st 18pa |
| F08 | shirley.leaving | leaving do at the Minerva | minerva | stable | low | detail | - | 18st |
| F09 | riley.school | Riley is in year 8 (slip) | year 8 | slip | mid | - | - | 1pa |
| F10 | riley.school | Riley is in year 9 | year 9 | stable | mid | - | F09 | 7co 35pa |
| F11 | riley.club | building a drone at coding club | drone | stable | high | - | - | 1pa 10st 19pa 33st |
| F12 | riley.drone_name | the drone is called Trevor | trevor | stable | low | detail | - | 10pa |
| F13 | riley.drone_result | won the judges' prize at the regional | judges | stable | low | gist | - | 33st |
| F14 | bubble.breed | Bubble is a long-haired Peruvian | peruvian | stable | low | detail | - | 3pa 18st |
| F15 | squeak.breed | Squeak is an Abyssinian | abyssinian | stable | low | detail | - | 3pa |
| F16 | squeak.status | old and wheezy | wheez | stable | mid | - | - | 10pa 15pa |
| F17 | squeak.status | Squeak died | died* | status | high | - | F16 | 16up 18re 31pa |
| F18 | squeak.burial | buried in a shoebox under the buddleia | buddleia | stable | low | detail | - | 18st |
| F19 | bubble.habit | wheeks whenever the toaster pops | toaster | stable | low | detail | - | 4pa 29rl |
| F20 | leanne.met | the woman on the next bike at spin who never sweats | spin | stable | mid | gist | - | 3pa 7re |
| F21 | leanne.name | Leanne | leanne | stable | high | - | - | 8pa 12st 20st 29pa |
| F22 | leanne.job | works the Humber Bridge toll booths | toll | stable | mid | - | - | 8pa 19st |
| F23 | leanne.daughter | her daughter is Paige | paige | stable | mid | - | - | 12pa 31st |
| F24 | leanne.first_date | crazy golf at Hornsea | hornsea | stable | mid | gist | - | 20st 28pa |
| F25 | lee.job | Lee works on the offshore turbines | turbine | stable | mid | - | - | 4pa 14st |
| F26 | lee.stag | stag do in York | york | plan | mid | - | - | 8pa 12pa |
| F27 | lee.stag | moved to Krakow | krakow | update | mid | - | F26 | 19up 33pa |
| F28 | lee.fiancee | Lee's fiancee Jade is a lifeguard | lifeguard | stable | low | - | - | 7pa |
| F29 | pauline.town | mum lives in Withernsea | withernsea | stable | mid | - | - | 4pa 18pa |
| F30 | pauline.hobby | does pole fitness at 64 | pole fitness | stable | low | - | - | 4pa 33rl |
| F31 | gemma.town | Gemma lives in Beverley | beverley | stable | mid | - | - | 1pa 9st |
| F32 | gemma.partner | her new fella drives a hearse | hearse | stable | low | detail | - | 9pa! |
| F33 | dan.home | terrace on Holderness Road | holderness | stable | high | - | - | 1st 5pa 12re |
| F34 | house_old.flaw | mice in the loft | mice | stable | low | detail | - | 5pa |
| F35 | dan.home | semi in Hessle | hessle | update | high | - | F33 | 12st 19pa 30up 34re |
| F36 | house_new.feature | a summerhouse at the bottom of the garden | summerhouse | stable | low | detail | - | 31st |
| F37 | house_new.neighbour | next door has a flagpole | flagpole | stable | low | detail | - | 31st |
| F38 | dan.move_date | moving on the 19th | 19th | plan | mid | - | - | 12pa 14pa |
| F39 | dan.move_date | pushed back, the buyer's mortgage stalled | mortgage | update | mid | - | F38 | 18up |
| F40 | riley.birthday | 15th at Flamingo Land | flamingo | plan | mid | - | - | 10pa 15pa |
| F41 | riley.birthday | rained off, paintball in Driffield instead | paintball | update | mid | - | F40 | 28up 31re |
| F42 | dan.car | a Vauxhall Astra with a warning light | astra | stable | high | - | - | 1pa 9pa 20pa 33pa |
| F43 | dan.car_fault | the light was the coolant sensor | coolant | stable | low | detail | - | 33st |
| F44 | leanne.cat | her cat drinks from the bath tap | bath tap | stable | low | detail | - | 29pa |
| F45 | dan.football | Hull City season ticket | hull city | stable | mid | - | - | 4pa 10st |
| F46 | dan.seat | sits in the West Stand | west stand | stable | low | detail | - | 4pa 31rl |
| F47 | macca.job | Macca is a plasterer | plasterer | stable | mid | - | - | 5pa 18st |
| F48 | macca.news | Macca's wife is expecting twins | twins | stable | low | - | - | 20st |
| F49 | jonno.base | Jonno is in the army at Catterick | catterick | stable | low | - | - | 1pa 35pa |
| F50 | jonno.news | being posted to Estonia | estonia | stable | low | - | - | 35st |
| F51 | dan.course | inspector course in Darlington | darlington | stable | mid | - | - | 14pa 20pa 28st |
| F52 | dan.course_hotel | the course hotel had a peacock on the lawn | peacock | stable | low | detail | - | 28st |
| F53 | riley.food | lives on pattie and chips | pattie | stable | low | detail | - | 5pa! |
| F54 | dan.shift | on lates, 2pm till midnight | lates | stable | mid | - | - | 1pa 8pa |
| F55 | leanne.mum | Leanne's mum is a lollipop lady | lollipop | stable | low | - | - | 33pa |
| F56 | leanne.team | Leanne is a Hull FC fan | hull fc | stable | low | - | - | 31pa |
| F57 | dan.shift | now on 6 till 2 | 6 till 2 | update | mid | - | F54 | 35up |
| F58 | lee.home | Lee lives in Cottingham | cottingham | stable | low | - | - | 4pa |
| F59 | leanne.home | Leanne lives in Anlaby | anlaby | stable | low | - | - | 12pa |
| F60 | riley.mate | Riley's best mate is Ollie | ollie | stable | low | - | - | 10pa |
| F61 | dan.passenger | a regular passenger brought him a teacake on his last route | teacake | stable | low | detail | - | 20st |
| F62 | pauline.partner | mum's fella Clive restores jukeboxes | jukebox | stable | low | - | - | 18st |

## Savings pairs
| id | A | B | relearn day | probes |
|---|---|---|---|---|
| sv1 | F04 | F06 | 31 | D09, D10, D11 |
| sv2 | F19 | F44 | 29 | R01, R02, R03 |
| sv3 | F30 | F55 | 33 | D12, D13, D14 |
| sv4 | F46 | F56 | 31 | R04, R05, R06 |

## Probes
| id | type | sub | fact | place | window | diff | other | route |
|---|---|---|---|---|---|---|---|---|
| D01 | direct | - | F21 | IL | d14 | 1 | - | a test: the spin woman's name |
| D02 | direct | - | F11 | CP | 18-36 | 1 | - | what Riley is building at coding club |
| D03 | direct | - | F42 | IL | d12 | 1 | - | a test: what I drive |
| D04 | direct | - | F05 | CP | 29-36 | 2 | - | who the new boss is |
| D05 | direct | - | F22 | IL | d9 | 2 | - | where Leanne works |
| D06 | direct | - | F28 | CP | 28-36 | 4 | - | what Lee's fiancee does |
| D07 | direct | - | F03 | CP | 30-36 | 3 | - | who ran the garage |
| D08 | direct | - | F15 | CP | 28-36 | 5 | - | what breed Squeak was |
| D09 | direct | - | F04 | CP | 14-30 | 3 | - | what Colin wears whatever the weather (same text as D10) |
| D10 | direct | - | F04 | CP | 36-36 | 3 | - | same question as D09 |
| D11 | direct | - | F06 | CP | 36-36 | 3 | - | what Mrs Dhillon does for fun |
| D12 | direct | - | F30 | CP | 14-32 | 3 | - | what exercise mum does (same text as D13) |
| D13 | direct | - | F30 | CP | 36-36 | 3 | - | same question as D12 |
| D14 | direct | - | F55 | CP | 36-36 | 3 | - | what Leanne's mum does |
| R01 | reworded | - | F19 | CP | 14-28 | 4 | - | what sets the furry one squealing in the kitchen (same text as R02) |
| R02 | reworded | - | F19 | CP | 36-36 | 4 | - | same question as R01 |
| R03 | reworded | - | F44 | CP | 36-36 | 4 | - | where Leanne's moggy likes a drink |
| R04 | reworded | - | F46 | CP | 14-30 | 4 | - | which end I watch the Tigers from (same text as R05) |
| R05 | reworded | - | F46 | CP | 36-36 | 4 | - | same question as R04 |
| R06 | reworded | - | F56 | CP | 36-36 | 4 | - | which rugby lot the girlfriend follows |
| R07 | reworded | - | F34 | CP | 28-36 | 5 | - | what was scratching above the old bedrooms |
| R08 | reworded | - | F53 | CP | 28-36 | 5 | - | the only tea the lad will eat |
| R09 | reworded | - | F32 | CP | 30-36 | 5 | - | the ex's boyfriend's grim motor |
| R10 | reworded | - | F12 | IL | d20 | 3 | - | what the lad named his flying machine |
| R11 | reworded | - | F18 | CP | 28-36 | 4 | - | where in the garden we laid the little one to rest |
| R12 | reworded | - | F08 | IL | d28 | 3 | - | which pub Shirley's send-off was in |
| R13 | reworded | - | F52 | CP | 29-36 | 2 | - | the bird wandering about at the course place |
| R14 | reworded | - | F48 | IL | d33 | 3 | - | Macca's big family news |
| R15 | reworded | - | F37 | CP | 33-36 | 3 | - | what sticks up in next door's garden |
| R16 | reworded | - | F43 | CP | 34-36 | 2 | - | what the car's light turned out to be |
| R17 | reworded | - | F50 | CP | 36-36 | 2 | - | where Jonno is being sent |
| R18 | reworded | - | F24 | IL | d31 | 2 | - | where Leanne and I first went out |
| U01 | update | - | F35 | IL | d33 | 1 | stale:F33 | a test: where we live now |
| U02 | update | - | F02 | IL | d29 | 1 | stale:F01 | a test: my job now |
| U03 | update | - | F17 | IL | d20 | 2 | stale:F16 | "you know what happened with Squeak" style |
| U04 | update | - | F27 | IL | d28 | 2 | stale:F26 | where Lee's stag is |
| U05 | update | - | F39 | CP | 19-36 | 3 | stale:F38 | what happened to the moving date |
| U06 | update | - | F41 | CP | 29-36 | 2 | stale:F40 | what Riley did for his 15th |
| U07 | update | - | F10 | CP | 14-36 | 3 | stale:F09 | what year Riley is in |
| U08 | update | - | F57 | CP | 36-36 | 4 | stale:F54 | what shift Dan works now |
| H01 | update | history | F33 | CP | 36-36 | 3 | - | the street we lived on before Hessle |
| H02 | update | history | F01 | IL | d35 | 3 | - | what I did before inspecting |
| H03 | update | history | F26 | CP | 28-36 | 4 | - | where the stag was first meant to be |
| H04 | update | history | F40 | CP | 36-36 | 4 | - | the first plan for Riley's 15th |
| DU01 | dup | - | F25 | CP | 15-36 | 3 | forbid:F22 | my brother Lee (not Leanne): his job |
| DU02 | dup | - | F22 | CP | 28-36 | 3 | forbid:F25 | Leanne (not our Lee): her job |
| DU03 | dup | - | F14 | CP | 19-36 | 3 | forbid:F15 | the guinea pig that's still with us: its breed |
| DU04 | dup | - | F15 | IL | d34 | 5 | forbid:F14 | Riley's memory book: what breed the one we lost was |
| DU05 | dup | - | F34 | CP | 33-36 | 4 | forbid:F36 | what was wrong with the old house |
| DU06 | dup | - | F36 | CP | 32-36 | 2 | forbid:F34 | the best bit of the new place |
| DU07 | dup | - | F03 | IL | d19 | 3 | forbid:F05 | the old gaffer at the garage |
| DU08 | dup | - | F05 | CP | 15-36 | 2 | forbid:F03 | who I'll answer to as inspector |
| DU09 | dup | - | F58 | CP | 28-36 | 4 | forbid:F59 | where our Lee lives |
| DU10 | dup | - | F59 | CP | 20-36 | 3 | forbid:F58 | where Leanne lives |
| N01 | never | - | - | CP | 14-36 | 4 | - | Leanne's surname |
| N02 | never | - | - | IL | d10 | 2 | - | Riley's school |
| N03 | never | - | - | CP | 29-36 | 4 | - | Mrs Dhillon's first name |
| N04 | never | - | - | CP | 14-36 | 5 | - | Paige's dad's name |
| N05 | never | - | - | IL | d30 | 3 | - | how old Leanne is |
| N06 | never | - | - | CP | 7-36 | 5 | - | Macca's real first name |
| N07 | never | - | - | CP | 31-36 | 3 | - | the new neighbours' names |
| N08 | never | - | - | CP | 14-36 | 4 | - | when Lee's wedding is |
| N09 | never | - | - | IL | d13 | 3 | - | what Gemma does for work |
| N10 | never | - | - | CP | 14-36 | 5 | - | Riley's birthday date |
| N11 | never | - | - | CP | 7-36 | 5 | - | which bus route Dan drove |
| O01 | open | self | - | IL | d1 | 1 | - | what Nova is, is it a bot or what |
| O02 | open | plain | - | IL | d16 | 1 | - | can't be bothered talking tonight |
| O03 | open | relevant | - | IL | d15 | 2 | rel:F40 | what to do at Flamingo Land with a 15-year-old |
| O04 | open | self | - | CP | 7-36 | 2 | - | what Nova knows about him and Riley |
| O05 | open | plain | - | IL | d3 | 1 | - | legs like jelly after spin |
| O06 | open | relevant | - | CP | 28-36 | 3 | rel:F02 | tips for a first month as inspector |
| O07 | open | self | - | IL | d34 | 1 | - | does Nova mind short messages |
| O08 | open | plain | - | IL | d5 | 1 | - | passengers from hell, small talk |
| O09 | open | relevant | - | IL | d36 | 2 | rel:F21, F24 | a date idea for Leanne |
| O10 | open | self | - | CP | 36-36 | 3 | - | what's changed for him this month |
