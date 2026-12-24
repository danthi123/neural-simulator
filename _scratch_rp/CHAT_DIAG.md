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
