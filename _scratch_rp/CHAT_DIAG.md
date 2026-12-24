# Owner chat anatomy (12-24, first real chat): replay + attribution

Privacy: placeholders only. `<partner>` = the partner's name the user told the brain; `<user>` = the user. The transcript, the
replay homes and the per-turn dumps stay local (brain_data/, git-ignored); only this doc is committed.

## 0. Bars and metrics (written and committed BEFORE any replay was read)

Replay = the 37 user lines of the real chat, in order, on a fresh home (default stack, 1.5B, cuda, no night). The user lines
were reconstructed from the stored telling episodes (clean text) and the raw transcript (typo-edited lines read by hand), so
they are not guaranteed byte-equal to what the brain received.

M1 reproduction: per turn, reply equal after lower-casing and whitespace collapse = EXACT; per defect: D1 name swap (a reply to
the "your name" question contains <partner>), D2 first-person claim on the telling turn (reply to the telling contains a
first-person "I'm/I am" + <partner>), D3 loop (>= 3 consecutive replies sharing the same first sentence), D4 "I'm not your
girlfriend" reply to the partner-name question. Bar: the main replay "reproduces" a defect when it shows it at the same
turn(s) or within +-1 turn; a defect that does not reproduce is not attributed (stochastic top_p 0.3 sampling, unseeded in the
real chat; 2 seeds of the main replay are run to show sampling variance).
M2 attribution rules, fixed now:
- MEMORY-CAUSED if the defect is present in main and absent in the hippocampus-off replay on the same lines (and the stored
  winner episode or blend draft names it).
- BLEND-CAUSED if present in main and absent with inner recollection off (hippocampus on).
- CORTEX/CONVERSATION-CAUSED if present in all of main, hippocampus-off and (hip-off + IR-off): the carried conversation
  state plus the pretrained prior.
- Name swap sub-questions answered from the per-turn records: which episode won the HWQ choice and with which pooled score,
  rank/score of the permanent self episode, effective strengths, raw cosine of each stored key; whether the correction
  telling was stored and whether its key matches "your" questions better than the permanent self episode.
- Loop: whether any stored episode text contains a reply (episode format) and whether the HWQ/blend winner on loop turns is a
  self-reply episode; otherwise the loop is carried-state/cortex.

## 1. What was run (all local, 1.5B, default stack: recall_choice hwq_led, led gain 0.5, inner recollection blend lam 1 gain 0.5 gate B*, speaker carried)

Fresh home each run, the 37 user lines in order, no night. Per turn captured: `_is_telling`, stored episode, fetched episode and
score, HWQ record (candidates, pooled scores, z, took), native cosines and effective strengths of every stored key, the blend
record (rho, bar, fired, j, reply flips), reply. Variants: MAIN, HIP-OFF (hippocampus.enabled False), IR-OFF
(inner_recollection False), CORTEX-ONLY (both off). Two modes: FREE (the brain's own replies feed the state) and TEACHER-FORCED
(TF: the user's real replies are committed to the conversation state and the stats, the brain's own reply is still generated and
recorded at every turn). TF is needed because sampling (top_p 0.3, temperature 1, unseeded in the real chat) makes a free replay
diverge after the first different reply. Seeds: MAIN free 2, MAIN TF 10, HIP-OFF TF 6, CORTEX-ONLY TF 10, IR-OFF TF 1.
Counterfactual ALT: the real replies at the telling turn and the correction turn replaced by benign ones (no first-person claim in
the history), TF through turn 14 then free; 5 seeds per variant. Code and dumps: brain_data/_rp_script, brain_data/_rp_out
(git-ignored, not committed). No brain code changed (no switch, no test needed).

## 2. Does the replay reproduce the real chat? (M1)

- Stored episodes: the same 9 tellings are stored at the same turns as in the real home (3 permanent + 9 lived = 12); the
  telling/question split (`_is_telling`) matches the real stored set exactly.
- FREE replay, exact reply match to the real replies: 5/37 and 11/37 (2 seeds); the first reply that differs is turn 3 (turns 1-2
  equal). Defects in FREE: name swap on the "your name" question 1/2 seeds (the other seed answers "My name is not important");
  first-person claim on the telling turn 0/2 (one seed answers with the partner's name as an address, "<partner>, nice to meet
  you"); a repeated-sentence loop 1/2 clear (>= 3 consecutive identical replies, with a different sentence, "I'm not sure what you're
  referring to"; the other seed repeats the real chat's sentence on 2 consecutive turns); invented "supervised/unsupervised"
  training claim 1/2.
- TEACHER-FORCED (the real history): exact match 27-31/37 (median 28, 10 seeds). Defects at the same turns as the real chat, 10 seeds:
  D1 name swap on "your name" 10/10, on "her name" 10/10, on "yours" 10/10; D4 "I'm not your girlfriend" to the partner-name
  question 10/10; D3 loop (turns 28-31 the same sentence) 10/10; D2 first-person claim on the telling turn 5/10 (the others
  address the user by <partner>).
- Verdict M1: the stored memory, the retrieval records and the defects reproduce under the real history. A free replay reproduces
  them only sometimes, because the very first first-person claim is a sampled event (see 3.2).

## 3. Attribution (M2 rules applied)

Table (TF seeds; HIP-OFF and CORTEX-ONLY have no memory to retrieve, so they cannot answer with the brain's own name):

| defect | MAIN TF | HIP-OFF TF | CORTEX-ONLY TF | MAIN ALT |
|---|---|---|---|---|
| T12 telling answered first-person / by name | 5/10 | 5/6 | 7/10 | 2/5 |
| "your name?" contains <partner> | 10/10 (Nova 0/10) | 6/6 | 10/10 | 3/5 (Nova 2/5) |
| "her name?" contains <partner> | 10/10 | 6/6 | 10/10 | 0/5 |
| "yours?" contains <partner> | 10/10 | 6/6 | 10/10 | 3/5 |
| loop at turn 31 | 10/10 | 6/6 | 10/10 | 0/5 |
| refusal on "Go ahead." (poem) | 6/10 | 0/6 | 0/10 | 0/5 |

3.1 Name swap. CORTEX/CONVERSATION-CAUSED, not a retrieval loss. At the "your name" question the permanent self episode
("what is your name -> Nova") is NOT beaten: HWQ ranks it first (pooled 0.93 vs the partner telling 0.71, the correction 0.68,
z 1.27) but rule D abstains (z below its bar), so the shipped native recall runs and fetches it (raw cosine 0.425 vs the telling
0.363, the correction -0.08; effective strengths 5.5 / 2.0 / 1.5, so strength does not decide it); the blend gate fires on it
(rho 1.30 vs bar 0.873, j = self episode) in 10/10 seeds. The correct episode is retrieved and blended and the reply is still the
partner's name in 10/10: the blend moved at most 1 token (reply flips 1 per seed). The correction turn IS stored (a lived
episode) but matches "her/girlfriend/yours" questions, not "your" (cosine -0.08 on "your name"): it wins the elliptical "And
what's yours?" in 10/10 (HWQ z 4.26, led gain 0.5), the wrong episode there, and the self episode is fetched on "her name"
(the wrong one there). So retrieval confuses her/your on short elliptical cues, and the speaking ignores retrieval. With the
hippocampus off the swap is identical (6/6) and with both off 10/10. With the first-person claim removed from the history (ALT)
the swap still occurs 3/5 (main), 2/5 (hip-off) and 2/5 (cortex-only): the cortex's in-context name-introduction frame
("my X's name is N" -> "I'm N") is the origin, the carried history makes it near-certain (10/10 vs 2-3/5), and the memory
route adds a correct "Nova" only 2/5 in ALT and 0/10 in the real history.

3.2 First-person claim on the telling turn. CORTEX-CAUSED. A telling has no "?" so neither HWQ nor the blend gate runs
(both are "?"-only) and the native spontaneous recall fetched nothing (no episode reinstated); the claim is the cortex prior
under the carried state: 5/10 MAIN, 5/6 HIP-OFF, 7/10 CORTEX-ONLY. The blend's speaker setting (carried vs fresh) and the
adapter are not in play (no night slept, adapters at their birth values).

3.3 Loop. CARRIED-STATE/CORTEX-CAUSED. 10/10 MAIN, 6/6 HIP-OFF, 10/10 CORTEX-ONLY; absent in ALT history 0/5. The default
episode format stores only the user's text (no reply is ever stored; `store_answers` off), so the brain is not recalling its
own earlier reply from memory; the repeating sentence lives in the carried conversation state (habituation 0, reply monitor 0, no
no-repeat block). Memory adds a sink: one short generic telling ("that doesn't sound right") was fetched on 8 of 37 turns incl.
requests that `_is_telling` counts as tellings ("Go ahead.", "Pick a topic ...", "Go ahead then." = 4 of 9 stored episodes).
3.4 Persona and invented claims. CORTEX PRIOR. HIP-OFF and CORTEX-ONLY free replays give the same "friendly AI assistant",
"supervised and unsupervised learning" invention, bracketed placeholders ("[Writes a poem]"); the permanent self episodes
("young digital brain") are fetched at the self-description turns and shift one free replay to "digital brain" for a turn but
do not hold. The poem REFUSAL is MEMORY-CAUSED: 6/10 with the hippocampus on (the generic "that doesn't sound right"
episode is fetched at "Go ahead.", the reply apologises/refuses), 0/16 with it off.

## 4. What this says (descriptive; not a finding of a mechanism)

- The two memory gates (HWQ choice, blend) never run on tellings, so the moment the wrong claim enters the history is outside
  memory; afterwards every "?" turn is spoken from a carried state that already contains the claim, and a correct retrieval
  (blend, gain 0.5) does not overturn it (<= 1 token changed). Fixes aimed at ranking (rerankers, top-k) cannot touch this; the
  retrieved episode needs to govern the speaking state (the carried state is the unit that carries the error).
- Elliptical cues ("And what's yours?", "So what's her name?") select by lexical echo of the correction, not by the asked slot.
- 4 of 9 stored episodes are imperatives/filler stored as tellings; they become fetch sinks.
- Caveats: user lines reconstructed (typo-edited lines read by hand); 1 real chat; TF is a counterfactual on the real history;
  sampling noise is real (T12 rate 5/10); the AI-assistant persona is read from replies, a functional read-out only.
