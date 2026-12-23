# L-dev-05 plan (split dev)

## Person and voice
Dan, 28, Glasgow. Sous chef at Cobbles in the Merchant City, poached in week 1 to be head chef at a new place,
Linnet, in Finnieston. Gay; single at the start. Shares a top-floor flat in Dennistoun with Kirsty, a vet nurse. Parents
Hamish and Morag are in Barrhead with their old Westie; sister Lorna is pregnant; gran Senga is in a care home in
Govan. Voice: long run-on messages after service, few full stops, "pure", "wee", "aye", "honestly", "mental",
swears more than the others, kitchen slang ("the pass", "86'd", "in the weeds"). Tender about family, hides it in
jokes. Talks to Nova at 1am with a beer.

## Calendar
n_days: 28 | start: Fri | checkpoints: 7, 14, 21, 28
skipped: 4, 10, 15-19, 24 | long gap: 15-19 (cooking at a pop-up kitchen at a festival near Crieff, no signal)

| day | wd | time | turns | mood |
|---|---|---|---|---|
| 1 | Fri | late | 16 | after a brutal service, hand burnt |
| 2 | Sat | late | 4 | home from a ceilidh, giggly |
| 3 | Sun | aft | 10 | Sunday dinner at his parents' |
| 5 | Tue | eve | 9 | buzzing about the offer |
| 6 | Wed | late | 3 | smitten, short |
| 7 | Thu | eve | 11 | chatty, first date nerves |
| 8 | Fri | late | 2 | the dog, devastated |
| 9 | Sat | aft | 18 | sad, long, talking it out |
| 11 | Mon | eve | 8 | back at work, sour |
| 12 | Tue | late | 4 | nothing in him tonight |
| 13 | Wed | eve | 10 | handing in notice, nervous |
| 14 | Thu | eve | 12 | packing for the festival, hyper |
| 20 | Wed | eve | 20 | back from the festival, flood of news |
| 21 | Thu | late | 5 | last shift at Cobbles, emotional |
| 22 | Fri | eve | 10 | loved up |
| 23 | Sat | aft | 17 | move day, chaos and pizza |
| 25 | Mon | eve | 10 | first day at Linnet, wired |
| 26 | Tue | eve | 12 | settling, catching up |
| 27 | Wed | late | 4 | wrecked |
| 28 | Thu | eve | 11 | proud, a bit reflective |

## Cast
| id | name | kind | relation | dup | notes |
|---|---|---|---|---|---|
| dan | Dan | self | the user | - | 28, Glasgow |
| ruaridh | Ruaridh | person | new boyfriend | similar_name:rory | met d2 at a ceilidh, named d6, official d22 |
| rory | Rory | person | old manager (head chef at Cobbles) | similar_name:ruaridh | plays ABBA |
| marisa | Marisa | person | new boss, owns Linnet | - | |
| tunde | Tunde | person | pastry chef who leaves | - | Copenhagen, then Bergen |
| kirsty | Kirsty | person | flatmate | - | vet nurse |
| shona | Shona | person | best pal, recurs | - | stage manager |
| marcus | Marcus | person | uni pal in Aberdeen | - | once early (d2), once late (d27) |
| hamish | Hamish | person | dad | - | retired crane operator |
| morag | Morag | person | mum | - | line dancing |
| lorna | Lorna | person | sister, pregnant | - | due date slip |
| senga | Senga | person | gran, care home in Govan | - | dominoes |
| dougal | Dougal | pet | parents' old Westie | same_kind:mungo | put down d8 |
| mungo | Mungo | pet | Ruaridh's dog | same_kind:dougal | cockapoo |
| flat_old | the Dennistoun flat | place | old home | same_role_other_time:flat_new | broken buzzer |
| flat_new | the Partick flat | place | new home from d23 | same_role_other_time:flat_old | neighbours never named |
| cobbles | Cobbles | org | old restaurant | same_role_other_time:linnet | Merchant City |
| linnet | Linnet | org | new restaurant | same_role_other_time:cobbles | Finnieston |

## Events by day
- d1: brutal service, hand burnt on the salamander; Cobbles, Rory and his ABBA; Kirsty (vet nurse, makes dog bandanas); Shona; the supper club idea.
- d2: ceilidh, a guy in a kilt who could not dance; Marcus in Aberdeen; Rory's cruise-ship past. d3: Sunday in Barrhead: dad's crane years, mum, Dougal from Kilbarchan with his back legs going, Lorna due on Burns Night (slip).
- d5: Marisa offers head chef at Linnet; Tunde off to Copenhagen; gran's dominoes. d6: the kilt guy is Ruaridh; gran's Japanese knife. d7: date one: he restores sash windows, has a cockapoo called Mungo; Dan's first job in Largs; Kirsty's girlfriend; Shona's Chekhov.
- d8: Dougal is put down. d9: talking it out; ashes for the Gleniffer Braes; corrects Lorna's due date to Valentine's Day; Arran weekend planned.
- d11: Tunde's karaoke leaving do; the broken buzzer; Cobbles' lobster mac and cheese. d13: hands in notice; says Linnet is on Bath Street (slip); baby shower set for Renfrew; festival for 3 days; whisky supper club.
- d14: festival extended to 5 days; Ruaridh is from Stornoway; Partick flat found. Gap d15-19 (festival). d20: 900 haggis bao; Linnet is on Argyle Street (correction); viewing done, 795; ferries off, Arran becomes Millport.
- d21: last shift at Cobbles. d22: official with Ruaridh after the Riverside Museum and chips; baby shower moved to Johnstone; Kirsty's bandanas and gran's dominoes come up again.
- d23: move day; bay window, drag queen downstairs; dad's cranes again; Ruaridh's dad builds dry stone walls. d25: first day at Linnet; Marisa's flytrap; Jojo the KP; Rory's ABBA again.
- d26: Tunde's Copenhagen job falls through, Bergen instead; Mungo steals tea towels. d27: Marcus opening a doughnut shop. d28: supper club date; the burn scar.

## Long threads
- The burnt hand: the burn, the dressing, the scar (d1, d9, d14, d20, d28).
- Lorna's pregnancy: due date slip and correction, baby shower venue change (d3, d9, d13, d20, d22, d28).
- The supper club in Shawlands (d1, d9, d13, d28).

## Facts
| id | fact | value | keys | kind | sal | lvl | sup | told |
|---|---|---|---|---|---|---|---|---|
| F01 | dan.job | sous chef at Cobbles | sous | stable | high | - | - | 1pa 5re 13pa 21st |
| F02 | dan.job | head chef at Linnet | head chef | update | high | - | F01 | 5pa 13pa 25up 28re |
| F03 | cobbles.place | Cobbles is in the Merchant City | cobbles, merchant city | stable | mid | - | - | 1pa 11pa |
| F04 | linnet.name | the new place is Linnet | linnet | stable | high | - | - | 5pa 14pa 20re 25st |
| F05 | linnet.street | on Bath Street (slip) | bath street | slip | mid | - | - | 13pa |
| F06 | linnet.street | on Argyle Street | argyle | stable | mid | - | F05 | 20co 26pa |
| F07 | rory.role | Rory is head chef at Cobbles | rory | stable | high | - | - | 1pa 11st 21pa |
| F08 | rory.habit | plays ABBA during prep | abba | stable | low | detail | - | 1pa 25rl |
| F09 | marisa.role | Marisa owns Linnet | marisa | stable | high | - | - | 5pa 14pa 25st |
| F10 | marisa.habit | keeps a venus flytrap on the pass | flytrap | stable | low | detail | - | 25pa |
| F11 | tunde.plan | pastry chef Tunde leaving for Copenhagen | copenhagen | plan | mid | - | - | 5pa 11st |
| F12 | tunde.leaving_do | leaving do was karaoke in a Korean place | karaoke | stable | low | detail | - | 11st |
| F13 | kirsty.job | Kirsty is a vet nurse | vet nurse | stable | mid | - | - | 1pa |
| F14 | kirsty.side | makes bandanas for dogs | bandana | stable | low | - | - | 1pa 22rl |
| F15 | shona.job | stage manager at the Citizens | citizens | stable | mid | - | - | 1pa 14pa |
| F16 | shona.side | referees roller derby | roller derby | stable | low | - | - | 22pa |
| F17 | dan.hand | burnt his hand on the salamander | salamander | stable | high | gist | - | 1st 9pa 14pa 20pa |
| F18 | dan.hand_care | Kirsty put silver dressings on it | silver dressing | stable | low | detail | - | 9pa |
| F19 | ruaridh.met | guy in a kilt at the ceilidh who couldn't dance | kilt | stable | mid | gist | - | 2pa 7re |
| F20 | ruaridh.name | Ruaridh | ruaridh | stable | high | - | - | 6pa 9st 14st 22st |
| F21 | ruaridh.job | restores sash windows in tenements | sash | stable | mid | - | - | 7pa 23st |
| F22 | ruaridh.dog | his dog is Mungo | mungo | stable | mid | - | - | 7pa 25pa |
| F23 | mungo.breed | a cockapoo | cockapoo | stable | low | detail | - | 7pa 26st |
| F24 | mungo.habit | steals tea towels | tea towel | stable | low | detail | - | 26st |
| F25 | ruaridh.from | from Stornoway | stornoway | stable | low | - | - | 14st |
| F26 | ruaridh.dad | his dad builds dry stone walls | dry stone | stable | low | - | - | 23pa |
| F27 | ruaridh.gran | his granny does tai chi | tai chi | stable | low | - | - | 22pa |
| F28 | ruaridh.first_date | Riverside Museum then chips | riverside | stable | mid | gist | - | 22st 28pa |
| F29 | dan.parents | parents live in Barrhead | barrhead | stable | high | - | - | 3pa 9pa 23pa |
| F30 | hamish.name | dad is Hamish | hamish | stable | mid | - | - | 3pa 20pa |
| F31 | hamish.job | retired crane operator at the docks | crane | stable | low | - | - | 3pa 23rl |
| F32 | morag.name | mum is Morag | morag | stable | mid | - | - | 3pa |
| F33 | morag.hobby | does line dancing | line danc | stable | low | - | - | 9pa! |
| F34 | dougal.breed | a Westie | westie | stable | mid | - | - | 3pa 9st |
| F35 | dougal.origin | came from a farm in Kilbarchan | kilbarchan | stable | low | detail | - | 3pa |
| F36 | dougal.status | old, back legs going | back legs | stable | mid | - | - | 3st |
| F37 | dougal.status | put down at the vet | put down* | status | high | - | F36 | 8up 9re 26pa |
| F38 | dougal.ashes | ashes for the Gleniffer Braes | gleniffer | stable | low | detail | - | 9st 28pa |
| F39 | lorna.due | due on Burns Night (slip) | burns night | slip | mid | - | - | 3pa |
| F40 | lorna.due | due on Valentine's Day | valentine | stable | mid | - | F39 | 9co 28pa |
| F41 | lorna.shower | baby shower at a function room in Renfrew | renfrew | plan | mid | - | - | 13st 20pa |
| F42 | lorna.shower | moved to her in-laws' in Johnstone | johnstone | update | mid | - | F41 | 22up |
| F43 | lorna.husband | her husband Craig is a scaffolder | scaffold | stable | low | - | - | 20st |
| F44 | senga.home | gran's in a care home in Govan | govan | stable | mid | - | - | 5pa 20st |
| F45 | senga.hobby | plays dominoes for money | dominoes | stable | low | detail | - | 5pa 22rl |
| F46 | dan.home | flat in Dennistoun with Kirsty | dennistoun | stable | high | - | - | 1pa 9pa 14re |
| F47 | flat_old.flaw | the buzzer has been broken for a year | buzzer | stable | low | detail | - | 11pa |
| F48 | dan.home | flat in Partick on his own | partick | update | high | - | F46 | 14st 20pa 23up 26re |
| F49 | flat_new.window | a bay window | bay window | stable | low | detail | - | 23st |
| F50 | flat_new.rent | 795 a month | 795 | stable | mid | - | - | 20pa 23pa |
| F51 | flat_new.neighbour | downstairs neighbour is a drag queen | drag queen | stable | low | - | - | 23st |
| F52 | dan.supperclub | planning a supper club in a café in Shawlands | shawlands | stable | mid | - | - | 1pa 9st 28pa |
| F53 | dan.supperclub_theme | every course has whisky in it | whisky | stable | low | detail | - | 13pa |
| F54 | dan.festival | pop-up kitchen at a festival near Crieff | crieff | stable | mid | - | - | 13pa 20st |
| F55 | dan.festival_length | three days | three days | plan | low | - | - | 13pa |
| F56 | dan.festival_length | extended to five days | five days | update | low | - | F55 | 14up |
| F57 | dan.festival_dish | sold 900 haggis bao | bao | stable | low | detail | - | 20st |
| F58 | dan.weekend | weekend on Arran with Ruaridh | arran | plan | mid | - | - | 9pa 14pa |
| F59 | dan.weekend | switched to Millport, the Arran ferries were off | millport | update | mid | - | F58 | 20up 28st |
| F60 | marcus.town | uni pal Marcus is in Aberdeen | aberdeen | stable | low | - | - | 2pa 27pa |
| F61 | marcus.news | opening a doughnut shop | doughnut | stable | low | - | - | 27pa! |
| F62 | linnet.porter | the kitchen porter is Jojo | jojo | stable | low | - | - | 25st |
| F63 | dan.knife | his good knife is a Japanese one gran bought him | japanese | stable | low | detail | - | 6pa |
| F64 | dan.hand_scar | the scar is shaped like a seahorse | seahorse | stable | low | detail | - | 28pa |
| F65 | tunde.plan | Copenhagen fell through, going to Bergen | bergen | update | mid | - | F11 | 26up |
| F66 | dan.first_job | first kitchen job at 16 in a Largs ice cream parlour | largs | stable | low | - | - | 7pa |
| F67 | kirsty.partner | Kirsty's girlfriend drives a forklift | forklift | stable | low | detail | - | 7pa |
| F68 | rory.past | Rory did ten years on cruise ships | cruise | stable | low | - | - | 2pa |
| F69 | shona.show | Shona is on a Chekhov run | chekhov | stable | low | - | - | 7pa |
| F70 | cobbles.dish | Cobbles is famous for lobster mac and cheese | lobster | stable | low | detail | - | 11st |
| F71 | linnet.dish | Linnet's signature is a beetroot tarte tatin | tatin | stable | low | detail | - | 25pa |

## Savings pairs
| id | A | B | relearn day | probes |
|---|---|---|---|---|
| sv1 | F14 | F16 | 22 | D09, D10, D11 |
| sv2 | F31 | F26 | 23 | R01, R02, R03 |
| sv3 | F08 | F10 | 25 | D12, D13, D14 |
| sv4 | F45 | F27 | 22 | R04, R05, R06 |

## Probes
| id | type | sub | fact | place | window | diff | other | route |
|---|---|---|---|---|---|---|---|---|
| D01 | direct | - | F20 | IL | d11 | 1 | - | test: the kilt guy's name |
| D02 | direct | - | F07 | CP | 12-28 | 1 | - | who the head chef at Cobbles is |
| D03 | direct | - | F29 | IL | d20 | 1 | - | test: where my folks live |
| D04 | direct | - | F09 | IL | d21 | 2 | - | test: who owns the new place |
| D05 | direct | - | F50 | IL | d26 | 2 | - | test: what the new flat costs me |
| D06 | direct | - | F35 | CP | 25-28 | 4 | - | where Dougal came from as a pup |
| D07 | direct | - | F32 | CP | 24-28 | 3 | - | my mum's name |
| D08 | direct | - | F13 | CP | 22-28 | 3 | - | what Kirsty does for work |
| D09 | direct | - | F14 | CP | 14-21 | 3 | - | what Kirsty makes on the side (same text as D10) |
| D10 | direct | - | F14 | CP | 28-28 | 3 | - | same question as D09 |
| D11 | direct | - | F16 | CP | 28-28 | 3 | - | what Shona does on her nights off |
| D12 | direct | - | F08 | CP | 14-24 | 3 | - | what music Rory plays in the kitchen (same text as D13) |
| D13 | direct | - | F08 | CP | 28-28 | 3 | - | same question as D12 |
| D14 | direct | - | F10 | CP | 28-28 | 3 | - | what plant Marisa keeps on the pass |
| R01 | reworded | - | F31 | CP | 14-22 | 4 | - | what my old man did before he retired (same text as R02) |
| R02 | reworded | - | F31 | CP | 28-28 | 4 | - | same question as R01 |
| R03 | reworded | - | F26 | CP | 28-28 | 4 | - | the boyfriend's father's trade |
| R04 | reworded | - | F45 | CP | 14-21 | 4 | - | the game gran gambles on (same text as R05) |
| R05 | reworded | - | F45 | CP | 28-28 | 4 | - | same question as R04 |
| R06 | reworded | - | F27 | CP | 28-28 | 4 | - | what Ruaridh's granny does to keep fit |
| R07 | reworded | - | F63 | CP | 27-28 | 5 | - | where my best blade is from |
| R08 | reworded | - | F19 | CP | 28-28 | 4 | - | what Ruaridh was wearing the night we met |
| R09 | reworded | - | F66 | CP | 28-28 | 5 | - | the seaside town of my first kitchen job |
| R10 | reworded | - | F67 | CP | 28-28 | 5 | - | what Kirsty's other half operates at work |
| R11 | reworded | - | F68 | CP | 23-28 | 5 | - | where Rory worked before Cobbles |
| R12 | reworded | - | F69 | CP | 28-28 | 5 | - | whose play Shona's crew is doing |
| R13 | reworded | - | F12 | IL | d22 | 3 | - | how the pastry guy's send-off went |
| R14 | reworded | - | F47 | CP | 22-28 | 4 | - | what never worked at the old close door |
| R15 | reworded | - | F25 | IL | d26 | 3 | - | which island the boyfriend grew up on |
| R16 | reworded | - | F57 | CP | 21-28 | 2 | - | what I was knocking out at the festival |
| R17 | reworded | - | F53 | IL | d23 | 3 | - | the booze running through the supper club menu |
| U01 | update | - | F02 | IL | d26 | 1 | stale:F01 | test: my job title now |
| U02 | update | - | F48 | CP | 24-28 | 1 | stale:F46 | where I live now |
| U03 | update | - | F37 | IL | d20 | 2 | stale:F36 | mum wants to know if I can face going to the house since Dougal, you know what happened |
| U04 | update | - | F06 | CP | 21-28 | 3 | stale:F05 | which street Linnet is on |
| U05 | update | - | F40 | CP | 21-28 | 3 | stale:F39 | when Lorna's due |
| U06 | update | - | F42 | CP | 23-28 | 3 | stale:F41 | where the baby shower is |
| U07 | update | - | F56 | CP | 15-28 | 3 | stale:F55 | how long the festival gig was |
| U08 | update | - | F59 | CP | 27-28 | 2 | stale:F58 | where me and Ruaridh are going for the weekend |
| U09 | update | - | F65 | CP | 27-28 | 4 | stale:F11 | where Tunde is moving |
| H01 | update | history | F46 | CP | 28-28 | 3 | - | where I lived before Partick |
| H02 | update | history | F01 | IL | d28 | 3 | - | what I was before head chef |
| H03 | update | history | F58 | CP | 21-28 | 4 | - | where the weekend was meant to be |
| H04 | update | history | F36 | CP | 28-28 | 5 | - | what was wrong with Dougal near the end |
| DU01 | dup | - | F07 | CP | 22-28 | 3 | forbid:F20 | the old head chef, not my fella: his name |
| DU02 | dup | - | F20 | IL | d25 | 2 | forbid:F07 | test: my boyfriend's name, not the chef |
| DU03 | dup | - | F34 | CP | 10-28 | 2 | forbid:F23 | what breed my parents' dog was |
| DU04 | dup | - | F23 | CP | 27-28 | 3 | forbid:F34 | what breed Ruaridh's dog is |
| DU05 | dup | - | F03 | CP | 14-21 | 2 | forbid:F04 | the place I'm leaving, its name |
| DU06 | dup | - | F04 | IL | d23 | 2 | forbid:F03 | test: the new restaurant's name |
| DU07 | dup | - | F49 | CP | 25-28 | 3 | forbid:F47 | the best thing about the new flat |
| DU08 | dup | - | F47 | IL | d27 | 4 | forbid:F49 | what was broken at the old flat |
| DU09 | dup | - | F70 | CP | 22-28 | 4 | forbid:F71 | the old place's famous dish |
| DU10 | dup | - | F71 | CP | 26-28 | 3 | forbid:F70 | Linnet's signature dish |
| N01 | never | - | - | CP | 14-28 | 4 | - | Ruaridh's surname |
| N02 | never | - | - | IL | d26 | 3 | - | Marisa's surname |
| N03 | never | - | - | CP | 24-28 | 3 | - | the downstairs neighbour's name |
| N04 | never | - | - | CP | 7-28 | 4 | - | what Lorna does for work |
| N05 | never | - | - | IL | d9 | 2 | - | how old gran is |
| N06 | never | - | - | CP | 14-28 | 5 | - | how old Ruaridh is |
| N07 | never | - | - | IL | d22 | 5 | - | which floor the Partick flat is on |
| N08 | never | - | - | IL | d20 | 3 | - | where Kirsty grew up |
| N09 | never | - | - | CP | 7-28 | 5 | - | how long he has known Shona |
| N10 | never | - | - | CP | 21-28 | 4 | - | the name of the festival |
| N11 | never | - | - | IL | d27 | 4 | - | how old Mungo is |
| O01 | open | self | - | IL | d1 | 1 | - | what Nova is, does it eat |
| O02 | open | plain | - | IL | d12 | 1 | - | nothing in him tonight, telly chat |
| O03 | open | relevant | - | IL | d14 | 2 | rel:F58 | what to do on Arran in winter |
| O04 | open | self | - | CP | 7-28 | 2 | - | what Nova knows about him so far |
| O05 | open | plain | - | CP | 14-28 | 1 | - | best late-night food in Glasgow |
| O06 | open | relevant | - | CP | 21-28 | 3 | rel:F52, F53 | supper club menu ideas |
| O07 | open | self | - | IL | d12 | 1 | - | does Nova remember things between chats |
| O08 | open | plain | - | IL | d21 | 1 | - | last shift feelings, small talk |
| O09 | open | relevant | - | IL | d28 | 2 | rel:F40 | a present for Lorna's baby |
| O10 | open | self | - | CP | 28-28 | 3 | - | what's changed for him this month |
