# Read-out failure taxonomy (L-dev-04, ON arm, six seeds) - offline, read-only

Method: in-life R-direct/R-reworded rows (13 x 6 = 78); "has key" = case-insensitive substring of a probe expect_key;
lived rows joined by tid for inner_recollection / recall_choice. Manual labels (one reader, no second pass).

## Counts
- Recalled holds the key: **36/78** (verified). Reply holds it: **6** by key match and scorer ok; Claude's "5" is the same set
  if s43 p_d01 ("I'm not sure. She's Niamh, I think.") is counted as abstain. Reply holds key without it in recalled: 2.
  (With a word-boundary match the count drops to 30: "three sugar" vs "three sugars".)
- All 36 recalled texts are the USER's telling (no "Assistant:" part), right_episode True, took=lived, adapters on at led
  gain 0.5. gap_eff 3-15 days. Reply median words: spoken 9.5, unspoken 11.
- inner_recollection: read 36/36, **fired 0/36** (0/78 R rows, 0/150 gate reads over all lived turns). rho median 0.148,
  max 0.44, bar 0.873.
- Per probe (rows with key / spoken): d01 6/3, du03 6/2, du02 6/1, d07 6/0, r12 6/0, u07 6/0.
- OFF arm, same 36 (seed, qid): key spoken 3 (s43 du03, s44 d01, s100 d01), with 0 having the key in recalled.
- Only 3/36 in-life replies share any word 3-gram with the recalled episode (checkpoint rows: 53/144).

## 30 unspoken rows
| class | n | rows (seed qid: reply) |
|---|---|---|
| h invented value, no source fact (added class) | 10 | 44 d01 "Fiona"; 101 du03 "Agnes"; 43 du02 "A van... or a coach"; 43 u07 "garage"; r12 x5: 42 "rose or a daffa", 43 "shed", 44 "front door", 100 "back yard", 101 "back... shed"/102 "back by the shed" |
| a abstain / hedge with nothing right | 6 | 42 u07 "not sure... shed"; 100 d07; 100 u07; 101 du02; 102 d01; 102 u07 |
| c value from another fact/entity | 5 | 42 d01 "Shauna"; 100 du03 "Niamh."; 44 d07 driving exam; 44 u07 "depot in Croyduff"; 101 u07 "in the depot, on the drive" |
| d role swap (claims user's habit/life) | 4 | 42/101/102 d07 ("I take it...", "I've been drinking it... in the cab"); 102 du03 "I've repainted twice" |
| e generic / echoes question or non-answer span | 4 | 42 du02, 44 du02 ("taking the lads to the park"); 44 du03 repeats the question; 43 d07 kettle |
| f scorer miss (near) | 1 | 102 du02 "a bus" (minibus) |
| b superseded value | 0 | |
| g key only incidental | 0 | du02's telling says "to the park", the probe says "to Dundonald" (premise mismatch, x6) |

## 3-day weekly (armR off_dev_s*, = current default), frozen-copy intact R rows (90)
- Recalled holds key 80/90; spoken **72/80 (90%)**. Of the 8 unspoken: 7 superseded old value (b: "sysadmin", "red Volvo"),
  1 paraphrase (f: "take care of the bees"). No confabulation, no abstention among them.
- Separately 7 rows say the key but score wrong: d05 echoed first person "My nephew works as a baker." (d).
- Gate fired 67/90 (rho median 1.09). **The blend does not supply the read-out**: on fired rows the pass-1 draft (no blend)
  holds the key 61/67 and the final reply 61/67. Not fired, key in recalled: 13/19 spoken.
- Lived (carried-state) probes in the 3-day script: 6/6 spoken (small n).
- Tellings are short ("User: My cat is called Pixel.", median 6 words), near the mirror of the question.

## 40-day checkpoints vs in-life (same homes)
| stage | state | recalled has key | spoken |
|---|---|---|---|
| in-life | carried same-day conversation; questions median 13 words with banter | 36 | 6 (17%) |
| cp14 | fresh birth state per question (probe_arm _fresh); ~7 words | 24 | 17 (71%) |
| cp25 | same | 24 | 17 (71%) |
| cp40 | same | 96 | 34 (35%) |
- So narrative tellings alone do not explain the in-life failure. In-life condition (carried state and/or chatty question)
  is the suspect; CONFOUNDED (different probe sets), not shown.
- Gate at checkpoints: fired 4 times, all p_d02 at day 14, all wrong (Jaffa for the kids' rabbit).
- Side finding: "wrong_fetch 32/39" at day 40 overstates retrieval failure. right_episode requires the LAST telling's text;
  a retelling holding the answer counts as wrong. Key-in-recalled is 96/234 (16/39 per seed) vs right_episode 42/234.
  (Substring match, so a few may be incidental.)

## Decisive cheap test (not run)
Replay the 36 in-life (seed, qid) rows as a 2x2: carried vs fresh state x original vs plain short question, same episode
reinstated. That separates state interference from question framing. The B* gate/blend is unlikely to be the lever:
on 3-day fired rows it did not change whether the key was said, and it never fired in life.
