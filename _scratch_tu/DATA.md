# Data audit: training "known facts about the person shape replies to related but unasked turns" (2026-12-25)

Capability = uncued use (UU). A training pair is (facts told earlier -> a later turn that never names them -> a good reply that uses them).
Counts below were measured on the local files today (scripts inline in this session; heuristics stated). Nothing downloaded.
Held out of all training: TEST lives L-test-01..06 (+ their `uu/*.uu.json`), REALTALK (10 chats, eval only), the 3 dev UU probe files (they are the dev instrument).

## Owned sources
| source | size | gold reply with told fact? | usable pairs | verdict |
|---|---|---|---|---|
| Conversation Chronicles valid.jsonl (CC BY 4.0, LLM-written) | 20,000 episodes x 5 sessions, ~10 turns each, relationship + per-session summaries + time gaps | yes, as a spontaneous callback | session level: ~80k (history sessions -> a later session); 55k have >=3 shared content words in summaries. Turn level (strict: reply holds an episode-rare word from an earlier session, the prompt turn does not): 2,978 pairs in 4,000 episodes, 38% of episodes, so ~15k over all 20k | best volume; noisy, chatty, LLM tone. Callbacks are friend-to-friend ("do you remember when..."), a recall-flavoured use, not advice shaped by background |
| LongMemEval oracle (MIT, human seeds + LLM sessions) | 500 items, 948 sessions, 842 user evidence turns | only in the preference type | 30 single-session-preference items are exactly UU (stated preference/tool in a session, later open request that does not name it). 78 knowledge-update items give old->new pairs (update training). The other ~390 are cued recall (question names the slot) | tiny for UU, but the cleanest spec of the behaviour; also the only direct update data |
| BabyLM 2024 strict (516 MB train) | CHILDES 150 MB, OpenSubtitles 102, Gutenberg 139, Simple Wiki 82, BNC spoken 39, Switchboard 6 | no | 0 pairs. Spoken-register language prior only (CHILDES, Switchboard, BNC) | register/fluency, not the capability |
| Dev lives L-dev-03/04/05 (written by Claude, git-ignored) | 20-29 sessions, ~200-230 turns each, 66/66/71 ledger facts | user turns only, no assistant replies | 203 facts. 70 UU + 29 cued-twin + 24 control probes with `informed` (gold) and `generic` replies, but they ARE the dev instrument: burn them if trained on. Spare for training: the ~600 life turns and 203 facts (fact -> later ordinary day turn) without gold replies | evaluation + schedule template, not a data source |
| REALTALK, test lives | - | - | EXCLUDED | - |

Cross-check from the 12-25 record: even with told facts placed right before the turn the 1.5B-7.2B cortex scores UU 0.06-0.15, so Chronicles callbacks and LongMemEval-style replies are teaching material for a capability the base lacks.

## Three examples per source (paraphrased)
Chronicles: (1) Session 2 widow says she is ready to date after losing her husband John; sessions 4-5 the friend voices concern about her after John, unprompted. (2) Student told a teacher about seeing a friend's sister's boyfriend cheat; session 3 the same honesty story returns as an example in a talk about fitness. (3) Father/child: an earlier mountain-and-treasure story returns when the father mentions a work success ("any reward like the treasure?").
LongMemEval preference: (1) user said they edit in Adobe Premiere Pro; later asks "where can I learn more about video editing?"; good reply targets Premiere. (2) user owns a Sony camera setup; asks for accessories; good reply is Sony-compatible. (3) user works on AI in healthcare; asks for conferences; good reply is medical-AI venues.
Dev lives (UU `informed` field): (1) "work is doing my head in, everyone checks on me" -> the depot manager who times toilet breaks, and the electrician apprenticeship as an exit. (2) "need a proper study routine" -> black-cab night shifts plus the part-three teaching exam. (3) "she keeps nagging me to get looked at, I'm fine" -> the palm burn from the grill rail should be seen.
BabyLM: none (CHILDES parent-child talk is the register analogue only).

## What Claude-via-workflow generation would add
Gap: ~0 gold-reply pairs where a fact shapes a reply to a turn that is unrelated on the surface, with realistic distance D1-D3, the lure/plain controls (reply must NOT drag facts in), updates (stale fact), and multi-night spread. Generation is a source of the target replies, not of knowledge.
Design: one agent call (sonnet) takes a persona sheet of 6-8 facts and writes 8 items: [turn that does not name the fact, informed reply, generic reply, lure turn]. Use Chronicles/LongMemEval fact lists as seeds so personas are varied; judge by the UU leak rules R1-R4 (script, no agent).
Cost (output ~2-3k tokens per call, sonnet; haiku for the script-checkable filter pass only):
- Pilot: 75 agents x 8 items = 600 items (~25 sonnet-hours-equivalent of usage, small).
- Training set: 750 agents x 8 = 6,000 items (~1.7M output tokens). With 2 writer-agent drafts per persona and 1 critic pass: x1.5 = ~1,100 agent calls.
- Dev/test separation: dev writers separate from test writers (SPEC section on writers); no generated item may be from a test life persona.
Owner rule: no PAID generation. This is Claude via workflow (own plan usage), allowed after public datasets; local-model supervision is the third tier, usable only for reply rewriting (informed -> brain-voice), not for deciding what is relevant.

## Public datasets worth downloading (NOT downloaded; need owner approval)
| name | source | size | licence | why |
|---|---|---|---|---|
| PrefEval (Zhao et al. 2025, implicit preference following in long context; UNVERIFIED details) | github.com/amazon-science/PrefEval , HF amazon-science/PrefEval | UNVERIFIED, expected tens of MB | UNVERIFIED (check; likely CC-BY-NC) | thousands of (stated preference -> unrelated later ask) pairs; same behaviour as UU |
| PersonaMem v1 | huggingface.co/datasets/bowen-upenn/PersonaMem-v1 | questions 1.3 MB + contexts 5.6 MB (252 MB total, per DATASETS.md) | MIT | evolving preferences, recommendation-style queries; v2 CC BY 4.0 ~1 GB |
| Synthetic-Persona-Chat | huggingface.co/datasets/google/Synthetic-Persona-Chat | not fetched (~11k convs) | CC-BY-4.0 | persona facts shape chit-chat; seeds for personas |
| BEAM 100K | huggingface.co/datasets/Mohammadta/BEAM | 5.4 MB (100K parquet) | CC BY-SA 4.0 | preference-following and instruction-retention probe types |
| Conversation Chronicles train | huggingface.co/datasets/jihyoung/ConversationChronicles | 1.35 GB | CC BY 4.0 | same source as valid, 8x volume (only if valid-split pairs prove useful) |
| Multi-Session Chat | parl.ai/projects/msc | 51 MB | UNDECLARED | human persona recurrence; skip unless licence clarified |
First choice: PrefEval + PersonaMem v1 (small, closest to the behaviour); verify PrefEval licence and size before asking.

## Recommendation
Train on: Chronicles valid turn-level pairs (~15k, after the uncued filter and a judge to drop chatter), LongMemEval preference+update (108, as seeds, not volume), PrefEval/PersonaMem if approved, and ~6k Claude-generated persona items. Evaluate only on dev UU files, then frozen test UU. Real gap: nothing owned shows a fact told in lived conversation shaping uncued replies across nights; that schedule comes only from our life generator.
