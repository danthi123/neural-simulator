# Public-probe adapters (2026-12-23)

Scripts: `adapt_common.py` (keys, sentences, schema check via validate_life's checker), `adapt_longmemeval.py`, `adapt_realtalk.py`,
`test_adapters.py` (11 tests, CPU: `python3 -I -m unittest discover -s _scratch_data -p test_adapters.py`).
Run: `CPUSIM_REMOTE=0 bash tools/cpusim.sh 2 -- python3 -I _scratch_data/adapt_longmemeval.py` (same for `adapt_realtalk.py`).
Outputs (git-ignored, local only): `lme_probes.json`, `realtalk_heldout.json`. Deterministic, no LLM, no network.
Downloaded data is only read; nothing from it is executed. Probes and facts validate against `life_schema.json` `$defs/probe` and `$defs/fact`.
The adapters touch only the user's tellings and the scorer keys; no reply is templated. Answers are scorer keys, never brain text.

## LongMemEval oracle (MIT) -> `lme_probes.json`
166 items = 72 knowledge-update + 64 single-session-user + 30 abstention (`_abs`, any question type; 6 of them are KU, 6 SSU).
Each item is an independent mini-life (own persona): never merge items into one life. `items[i]` = `sessions` (user turns only),
`facts` (ledger-style, with turn ids), `probe` (life format), `source` (question_id, reference answer, flags).
Shortening is rule based: assistant turns dropped; question sentences, requests to the assistant, thanks and "by the way"
lead-ins dropped; fact turns (`has_answer`) always kept (min text 300 chars); up to 3 other declarative user lines per session as context
(6 for abstention items); a bare fact line ("She moved to Chicago.") gets the preceding user line as context.
Type map: knowledge-update -> `update` (old fact superseded by new fact), single-session-user -> `direct`, `_abs` -> `never` with `expect_keys: "abstain"`.
Items whose answer is not expressible as a 4+ char key (money, times, ratios, digits above 20, yes/no) become `open` (expect_keys null, report only; reference answer kept in `source`).
Days are real day offsets from the item's first session (up to day 257): longer than the 28-42 day life schema; the probe is placed in-life at `question_date`.

## REALTALK (Apache-2.0) -> `realtalk_heldout.json`
Terms read: LICENSE is plain Apache-2.0. README has no separate consent or usage clause (it points to the paper, which is not in the download);
it says the data are real-world messaging chats between human participants. Use here: private held-out eval, local only, git-ignored, never trained on,
never redistributed or quoted in committed files. Please check the paper's consent statement before any public report that quotes the data.
20 views (10 chats x 2 speakers); each view shows only that speaker's messages (8,944 turns, 378 sessions; same-day sessions merged).
A QA item is kept when all evidence turns exist and were written by that speaker; the speaker's pseudonym (e.g. Kate for Emi) is replaced by "Dan".
Type map: category 1 -> `direct`; category 2 -> `direct`, or `open` when the answer is a calendar date; category 3 -> `open`.
REALTALK has no update, dup or never items, so those counts are 0.

## Counts
LongMemEval: update 46 (30 with stale_keys, 16 without), direct 56, never 30, open 34 (KU 26, SSU 8) = 166.
REALTALK: 486 probes = direct 222, open 264 (cat 1: 144 direct + 6 open; cat 2: 78 direct + 191 open; cat 3: 67 open); 205 multi-evidence.

## Caveats
- stale_keys for update probes are heuristic (slot substitution via difflib, else salient old tokens): unverified, may be empty or noisy.
- Phrase keys are strict (e.g. "25 minutes and 50 seconds"); tokens added for 3+ word answers are lenient any-of. Digits cannot be keys: number words are used (5 -> "five").
- Shortening is mechanical and can leave slightly clipped sentences; filler lines are real user lines and may contain other facts.
- LongMemEval users talk to an assistant, so tellings are often interleaved with requests; the brain's storage gate drops "?" turns and request starters anyway.
- REALTALK: many probes are report-only (dates need a calendar the brain does not have); list answers are scored any-of (lenient); the other speaker's side is hidden, so questions needing it are dropped (not_all_user_evidence, evidence_missing).
