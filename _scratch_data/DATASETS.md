# Public datasets for lived conversational learning (survey, 2026-12-23)

Nothing was downloaded. Sizes come from HuggingFace/GitHub API metadata and HEAD requests; licences from the repo LICENSE
file or the HF card tag. "UNVERIFIED" marks facts I could not confirm from an official page (recalled or second-hand).

## Our target behaviours (from `brain/research/2026-12-17-life-weekly-spec.md`, `brain/eval/life_bank.py`)
B1 fact told once or twice, recalled direct | B2 recalled from a REWORDED question after a gap | B3 near-duplicate people/things
kept apart | B4 correction/update replaces the old fact (old one not named) | B5 never-told question -> "I don't know"
(no invention) | B6 strength grows with use | B7 forgetting of unused detail | B8 same people/things recurring over weeks.
Our setting: the person TELLS the brain facts about their own life, in short plain turns. A "user -> assistant" source fits
directly; a human-human chat fits if the brain plays the listener (the partner's self-statements are the tellings).

## Headline finding
No public set covers B6 or B7 at all (they need a time axis plus use counts; every benchmark is one pass of tellings then
questions). B3 is barely covered (only PerLTQA/PersonaMem-style distractors). B4 and B5 are covered by LongMemEval
(knowledge-update, `_abs`), BEAM (knowledge update, contradiction resolution, abstention), HaluMem, MemoryAgentBench
(conflict resolution). B8 is covered by Conversation Chronicles, MSC, LoCoMo, REALTALK (same pair over sessions). So public
data can replace the thin scripted days for B1, B2, B4, B5, B8 content, but the schedule (spacing, retelling count, gaps for
B6/B7, near-duplicate frames for B3) must still come from our own generator, with the public data as the SOURCE OF TELLINGS
and QUESTIONS. Almost all items are LLM-written; the only human-written long-term sets are MSC (crowd), REALTALK (real), PersonaChat.

## Per-dataset table

### LongMemEval (Wu et al., ICLR 2025) and cleaned/variants
- URL: https://github.com/xiaowu0162/LongMemEval ; data https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned
- Licence: MIT (repo and HF tag). Data originates partly from ShareGPT/UltraChat filler (their own terms, filler only).
- Size: `longmemeval_oracle.json` 15,388,478 B (15 MB); `longmemeval_s_cleaned.json` 277,383,467 B (277 MB, ~40 sessions/question, ~115k tokens); `longmemeval_m_cleaned.json` 2,737,100,077 B (2.7 GB, ~500 sessions). Total 3.03 GB.
- Format: JSON list, 500 items: question_id, question_type, question, answer, question_date, haystack_dates, haystack_session_ids, haystack_sessions (list of [{role, content}]), answer_session_ids. `_abs` suffix = abstention.
- Made: attribute-controlled pipeline; evidence sessions are LLM-simulated user sessions built from human-written seed facts/questions (questions manually created); filler from ShareGPT/UltraChat (real user-LLM chats). Mixed.
- Covers: B1 (single-session-user), B2 partly (questions are phrased differently from tellings), B4 knowledge-update (the ONLY direct "I used to X, now Y" set with gold), B5 abstention (30 items), B8 weak (multi-session reasoning, temporal). B3, B6, B7 none. Per-type counts UNVERIFIED (recalled: ~70 single-session-user, ~78 knowledge-update, ~133 multi-session, ~133 temporal, 30 abstention, 30 preference, 56 assistant).
- Teller = the user talking to an assistant: YES (our setting). Telling turns are user turns; assistant turns are long, LLM, GPT-style (drop them).
- Fit (a) evaluate: HIGH. Oracle file (evidence sessions only) is small; use the user turns as tellings, then ask the question text. Needs scorer swap (their judge is GPT-4o; we use strict_scorer, answers are short strings for most items).
- Fit (b) train small model: LOW for oracle (500 items); S/M hold 1000s of sessions but mostly ShareGPT filler (assistant-style, coding, long).
- Red flags: assistant-style replies; user turns are LLM-simulated and long/paragraph-like, unlike our short tellings ("I drive a red Volvo."); 115k-token histories irrelevant to our model; LLM-judge protocol.
- Variants: LongMemEval-V2 (https://huggingface.co/datasets/xiaowu0162/longmemeval-v2, Apache-2.0, 7.1 GB) is web/enterprise agent trajectories: NOT relevant. An older `xiaowu0162/longmemeval` (MIT) is superseded by -cleaned.

### LoCoMo (Maharana et al., ACL 2024)
- URL: https://github.com/snap-research/locomo
- Licence: CC BY-NC 4.0 (LICENSE.txt read; GitHub shows "other"). NON-COMMERCIAL.
- Size: `data/locomo10.json` 2,805,274 B (2.8 MB, 10 conversations); `data/msc_personas_all.json` 3,055,126 B.
- Format: JSON; per conversation sessions with timestamps, turns {speaker, dia_id, text, image caption}, observations, session summaries, event graphs, QA {question, answer, evidence, category}.
- Made: LLM agents with personas (from MSC personas) and temporal event graphs, then human annotators verified/edited (mixed). Observations/summaries by gpt-3.5-turbo. Up to 35 sessions, ~300 turns, ~9k tokens/conv by the abstract (other papers quote ~20k tokens, 27 sessions: UNVERIFIED which is for the 10-conv subset).
- Covers: B1, B2 (multi-hop, single-hop), B5 adversarial category (unanswerable-by-design questions), B8 (two named speakers recurring over weeks). Categories 1-5 = multi-hop, temporal, open-domain, single-hop, adversarial (UNVERIFIED mapping, repo README does not list them); ~1,986 QA (UNVERIFIED). No B4 gold, B3 none, B6/B7 none.
- Teller: two LLM "friends" chatting with each other, NOT user-to-model; tellings are chatty and rich.
- Fit (a): MEDIUM (small, well known, in ~minutes; NC licence is fine for private research eval but cannot be redistributed in a product). Fit (b): LOW (10 convs).
- Red flags: NC licence; LLM chatter; images not released; known label errors in some categories (second-hand, UNVERIFIED).

### REALTALK (Lee et al., 2025; same authors as LoCoMo) -- the only REAL multi-week human chat
- URL: https://github.com/danny911kr/REALTALK (paper arXiv 2502.13270)
- Licence: Apache-2.0 (repo LICENSE). Data licence not separately stated; the chats are real participants' messages, so check the paper's consent statement before redistribution (private eval use only is the safe reading).
- Size: `data/Chat_*.json` x10 = 3,295,494 B total (3.3 MB); raw xlsx in `data/raw/` ~22 MB (skip). `data/locomo/` is a split copy of LoCoMo.
- Format: JSON per pair, ~21 daily sessions each, >=50 messages/day asked. 728 human-annotated memory-probing questions (location of the questions file, `eval_memory/`, UNVERIFIED).
- Made: HUMAN (10 participants, US, 18-25, two conversations each, 21 days). Questions human-annotated.
- Covers: B8 (real recurring people/events), B1/B2 (probe questions about earlier days), real messy language. No B4/B5/B3/B6/B7 gold labels. Teller: human telling a human friend (brain listens as the friend).
- Fit (a): MEDIUM-HIGH as a "does it generalize to real talk" check (tiny, 10 chats). Fit (b): LOW as data (3 MB), but good held-out language realism.
- Red flags: very small; real personal data (privacy: keep local, never send out); slang/emoji/typos; probe format uses an OpenAI judge in their code (we would not use it).

### Multi-Session Chat / MSC (Xu, Szlam, Weston, ACL 2022)
- URL: https://parl.ai/projects/msc/ ; ParlAI task `msc`. Tarball https://parl.ai/downloads/msc/msc_v0.1.tar.gz (301 -> dl.fbaipublicfiles.com), 51,116,516 B (51 MB). HF mirror https://huggingface.co/datasets/nayohan/multi_session_chat parquet train 16.2 MB + val 2.9 MB + test 2.7 MB (21.8 MB), no licence field.
- Licence: NOT STATED on the project page or in the ParlAI task README (ParlAI code is MIT; the data licence is undeclared). Treat as unknown-research-only; ask before any use beyond private eval/training.
- Format: ParlAI episodes (JSON lines); sessions 1-4 (session 1 = PersonaChat), 237k training examples (sessions 1-4), 25k val; session 5 val/test 6k; per-session persona summaries; "previous persona" fields.
- Made: HUMAN crowdworkers (Mechanical Turk) playing assigned personas who "continue the chat" after a gap (hours to days stated in the prompt). ~5k full conversations for sessions 2-5.
- Covers: B8 (the same two crowd speakers recurring, with reference to earlier sessions), B1 loosely (facts from earlier sessions get referenced). NO question set; no B2/B4/B5 gold. Pure conversation.
- Teller: persona-playing crowdworker to another crowdworker (listener = brain is fine; speaker statements are "I have a dog, I like hiking").
- Fit (a): LOW alone (no questions; could derive questions from persona summaries). Fit (b) train a small model on multi-session continuity: HIGH among human sets (51 MB, short turns ~ our register).
- Red flags: licence undeclared; persona-sheet flavoured (hobbies/pets/jobs only, repetitive); summaries are crowd-written and noisy; turns are 1-2 sentences ("I love hiking") -- similar to ours, which is good.

### Conversation Chronicles (Jang et al., EMNLP 2023)
- URL: https://huggingface.co/datasets/jihyoung/ConversationChronicles ; paper arXiv 2310.13420.
- Licence: CC BY-4.0 (HF tag and card). Commercial OK with attribution. Cleanest licence in the survey.
- Size: `train.jsonl` 1,348,627,179 B (1.35 GB, 160k episodes); `valid.jsonl` 168,799,270 B (169 MB, 20k); `test.jsonl` 168,658,644 B (169 MB, 20k). 200k episodes x up to 5 sessions.
- Format: JSONL; per episode dataID, relationship (10 classes: classmates, neighbors, co-workers, mentee/mentor, ...), time_interval list ("A few hours after", "A few days after", "A few weeks after", "A few months after", "A couple of years after"), per-session summaries, dialogue + speakers lists.
- Made: LLM-generated (ChatGPT per the paper; the HF card does not say: UNVERIFIED).
- Covers: B8 (same two speakers, explicit gaps and relationship). The summaries per session = gold list of what was told. No QA, no B2/B4/B5/B3/B6/B7. Its "time-interval" labels are a ready-made GAP schedule for our nights.
- Teller: two LLM speakers with a relationship (not user-to-model). Turns are chatty, long, with filler ("That sounds great!").
- Fit (a): LOW (needs questions made from summaries; LLM-generated summaries as gold risk LLM artifacts). Fit (b): MEDIUM-HIGH for a curriculum of "same people recurring across gaps" at scale, but NOT validated against knowledge probes; the valid split (169 MB) is already large vs our 0.1-1.5B scale.
- Red flags: LLM tone; relation-template repetitiveness; many spurious chit-chat replies; no probe set.

### PersonaChat / ConvAI2 and Synthetic-Persona-Chat
- Original: Zhang et al. 2018 (arXiv 1801.07243), ParlAI task `personachat`, ConvAI2 release; HF mirrors e.g. https://huggingface.co/datasets/Cynaptics/persona-chat (parquet, size not fetched) and bavard/personachat_truecased (json). ~10k dialogues, ~162k utterances (UNVERIFIED), each speaker has a 4-5 line persona.
- Licence: NOT STATED in the paper or mirror metadata I could reach (HF tag blank). ParlAI = MIT code only. UNVERIFIED -> ask or treat research-only.
- Made: HUMAN crowdworkers (MTurk) in single sessions. B8 none (single session; MSC sessions 2+ extend it). Covers B1 loosely (persona facts told in chat); no questions.
- Synthetic-Persona-Chat (Google): https://huggingface.co/datasets/google/Synthetic-Persona-Chat, CC-BY-4.0, LLM-generated extension (~11k convs, 4.7k personas; one `data/` folder, size not fetched). LLM tone.
- Fit (a): none. Fit (b): LOW-MEDIUM as register/persona-fact source (short human turns).
- Red flags: persona-sheet statements are repetitive; speakers "tell facts" because the task asks them to (stilted "I have two dogs and I love pizza"), NOT natural.

### DailyDialog (Li et al., 2017)
- URL: https://huggingface.co/datasets/roskoN/dailydialog (zips train 1,935,190 B, val 180,450 B, test 178,601 B = 2.3 MB); original http://yanran.li/dailydialog.
- Licence: CC BY-NC-SA 4.0 (HF tag on li2017dailydialog/daily_dialog). NON-COMMERCIAL, share-alike.
- Made: human-written (English-learning websites), 13k dialogues, ~8 turns avg, single session, topic/emotion/act labels. No memory content.
- Covers: none of B1-B8 (no persistence, no recurring people). Fit: only fluency/small-talk register (our `SMALL_TALK` filler). Fit (a): none. Fit (b): LOW (filler turns, 2.3 MB).
- Red flags: NC-SA; generic speakers.

### MemoryBank / SiliconFriend (Zhong et al., AAAI 2024)
- URL: https://github.com/zhongwanjun/MemoryBank-SiliconFriend
- Licence: MIT (repo LICENSE; GitHub API).
- Size: `eval_data/en/memory_bank_en.json` 207,958 B + `probing_questions_en.jsonl` 6,775 B (also cn: 194 KB + 6 KB). Total ~0.4 MB.
- Format: JSON per user (virtual users e.g. "Emily", "Frank"), dated daily dialogues with event summaries; probing questions grouped per user ("On May 2nd I went to the museum, what exhibition?" style).
- Made: LLM (ChatGPT simulating users and a bot, 15 users x ~10 days) -- LLM. Question counts ~194 UNVERIFIED (recalled from the paper).
- Covers: B1/B2 (probes are reworded and date-anchored), B8 (same user over days). Also contains the Ebbinghaus forgetting-curve memory-update idea (code, `forget_memory.py`) -- that is a reference mechanism for B6/B7, not data.
- Teller: user -> assistant (yes). Fit (a): MEDIUM as a tiny seed (30 min to adapt). Fit (b): none.
- Red flags: tiny; assistant tone (empathetic ChatGPT replies); date-anchored questions need a clock.

### PerLTQA (Du et al., SIGHAN 2024)
- URL: https://github.com/Elvin-Yiming-Du/PerLTQA (updated 2025-12-22: inconsistency fixes)
- Licence: CC BY-NC 4.0 (README + LICENSE.txt). NON-COMMERCIAL.
- Size: `Dataset/en_v2/perltmem_en_v2.json` 12,879,644 B + `perltqa_en_v2.json` 6,766,882 B (19.6 MB); v1 in `Dataset/en/` (10.4 + 9.9 MB); zh also.
- Format: virtual characters with profile, social relationships (semantic memory) + events and dialogues (episodic), QA with reference-memory anchors.
- Made: LLM (ChatGPT) generated. 
- Covers: B1/B2/B3 partially (many similar characters, relationship QA, anchors to the gold memory) but no updates (B4 none), B5 none. Not user->assistant (character dialogues).
- Fit (a): LOW-MEDIUM (character memory QA, good for B3 near-duplicates). Fit (b): LOW.
- Red flags: NC; LLM; Chinese-origin phrasing; consistency fixes only just landed.

### bAbI (Weston et al., 2015)
- URL: https://research.facebook.com/downloads/babi/ ; mirror https://huggingface.co/datasets/Muennighoff/babi (jsonl train 6,996,625 B, val 769,568 B, test 7,791,502 B = 15.6 MB, licence blank); `facebook/babi_qa` tag CC-BY-3.0 (script, no data files).
- Licence: CC-BY-3.0 (Meta bAbI release; HF tag). Synthetic, programmatic.
- Covers: B1 (task 1 single supporting fact), B4 partly (task: "John went to the kitchen... then the garden" = state update; tasks 1-3, 6 yes/no, 10 indefinite knowledge incl. "maybe"), B5 weakly (task 10 "maybe"). No reworded questions, no names collision. Scripted story, one-shot.
- Fit (a): LOW (fully gameable, fixed templates, the same gameable property we want to leave behind). Fit (b): LOW but safe, deterministic source of update/abstain logic.
- Red flags: templates; 1-line toy world.

### EvolvingQA (Kim et al., NAACL 2024) and TemporalWiki (Jang et al., EMNLP 2022) -- knowledge-update sets
- URLs: https://github.com/kimyuji/EvolvingQA_benchmark (data on Dropbox, size not stated); https://github.com/joeljang/temporalwiki (+ https://github.com/CHLee0801/TemporalWikiDatasets to regenerate).
- Licence: neither repo has a LICENSE (GitHub: none). Content from Wikipedia/Wikidata snapshots (CC BY-SA 3.0 text; generated QA by LLM for EvolvingQA). UNVERIFIED data terms.
- Made: automatic diffs of Wikipedia/Wikidata snapshots (TemporalWiki); LLM-generated QA from the diffs (EvolvingQA). Sizes: not stated.
- Covers: B4 on world knowledge ("updated" vs "new" vs "unchanged" facts), forgetting of outdated knowledge. Not conversation, not lived, wrong style (encyclopaedic).
- Fit (a): LOW (the brain learns from conversation, not Wikipedia). Fit (b): LOW. Red flags: no licence, Dropbox hosting.

### CHILDES and what BabyLM includes
- CHILDES: https://talkbank.org/childes/ ; terms: cite corpus and the NICHD grant; per-corpus licences (most TalkBank corpora CC BY-NC-SA 3.0, UNVERIFIED, check each corpus). English collections: Eng-NA, Eng-UK, Eng-AAE, Clinical-Eng. Transcripts of child-parent/caregiver talk in CHAT format (human).
- BabyLM (approved by owner): HF `BabyLM-community/babylm-eng` is GATED (needs approval/login; 2 parquet shards 202 MB + 104 MB = 306 MB; licence tag "unknown"); public mirror https://huggingface.co/datasets/nilq/babylm-100M (430 MB parquet, ~100M words; per-source composition not on the card). 2024 strict composition (second challenge): CHILDES ~29M, Project Gutenberg ~26M, OpenSubtitles ~20M, Simple Wikipedia ~15M, BNC dialogue ~8M, Switchboard ~1M (as reported by search result; 2025 figures reported second-hand: CHILDES 25.9M, BNC spoken 9.2M, OpenSubtitles 25.8M, Switchboard 1.6M, Simple Wiki 17.3M, Gutenberg 31.0M). BNC portion is distributed under a fair-dealing note.
- Covers: language and child-directed speech register (B-none): no persistent facts, no questions, no gold. CHILDES caregiver-child chat does contain the "naming, repetition, correction" structure of early life (a caregiver correcting a child's overgeneralisation is the nearest thing to B4 teacher signals) but it is not labelled.
- Fit (a): none. Fit (b): HIGH for language base (already approved), LOW for facts-over-time.
- Red flags: CHILDES NC-SA per corpus; transcripts are whole-conversation without questions.

### 2025-2026 long-term conversational memory benchmarks
| Name | URL | Licence | Size | Made | Covers | Teller | Fit/flags |
|---|---|---|---|---|---|---|---|
| BEAM (ICLR 2026, arXiv 2510.27246) | https://huggingface.co/datasets/Mohammadta/BEAM ; 10M: .../BEAM-10M ; code github.com/mohammadtavakoli78/BEAM (MIT) | CC BY-SA 4.0 (HF) | 100K/500K/1M splits 105.6 MB (100K file 5.4 MB, 20 convs); 10M 343.8 MB | LLM-generated conversations + 2,000 human-validated probing questions | 10 abilities: abstention, contradiction resolution, event ordering, info extraction, instruction following, knowledge update, multi-session reasoning, preference following, summarization, temporal | user->assistant (user questions to assistant, coding/math/general topics) | (a) MEDIUM: the 100K split (5.4 MB) gives B4, B5 labelled per type; assistant-style, long, coding-heavy. Share-alike. |
| HaluMem (2025) | https://huggingface.co/datasets/IAAR-Shanghai/HaluMem | CC BY-NC-ND 4.0 (no derivatives: cannot reformat/mix) | Medium 33.5 MB, Long 106.5 MB (140 MB) | LLM-generated user-assistant multi-turn with memory-operation labels (extract, update, QA) | B1, B4 update labels, B5 | user->assistant | (a) LOW-MEDIUM: ND licence blocks conversion into our test format. |
| PersonaMem v1 (MIT, 252 MB) / v2 (CC BY 4.0, ~1 GB text+multimodal) | https://huggingface.co/datasets/bowen-upenn/PersonaMem-v1 , -v2 (v3 is NC) | as stated | v1: questions_32k.csv 1.3 MB, shared_contexts_32k.jsonl 5.6 MB | LLM-synthesised personas with evolving preferences | B4 for preferences, B8 | user->assistant | (a) LOW-MEDIUM: preference tracking, not facts; v2 CC-BY but ~1 GB. |
| MemoryAgentBench (ICLR 2026, arXiv 2507.05257) | https://huggingface.co/datasets/ai-hyz/MemoryAgentBench | MIT (HF + GitHub HUST-AI-HYZ) | `Conflict_Resolution` parquet 1.49 MB; `Test_Time_Learning` 3.9 MB; `Accurate_Retrieval` 20 MB; `Long_Range_Understanding` 49 MB | reconstructed long-context datasets + two self-built (EventQA, FactConsolidation) | FactConsolidation = counterfactual fact updates, single/multi-hop = the cleanest B4 stress test with gold | long text chunks fed incrementally (not dialogue) | (a) MEDIUM for B4 logic only; not conversational. 1.5 MB. |
| MemConflict (arXiv 2605.20926, May 2026) | no release link found | n/a | n/a | simulated histories with conflicts and similar-distractor injection | B4 + B3 explicitly (temporal, factual, contextual conflicts; semantically similar distractors) | n/a | Would be the best match on paper; I could not find a data release. Re-check. |
| EverMemBench (arXiv 2602.01313, Feb 2026) | https://github.com/EverMind-AI/EverMemBench | UNSTATED | >1M tokens, 2,400 QA | multi-party multi-group conversations (build method not read) | recall, memory awareness, profile understanding | multi-party | LOW (multi-party; unknown licence). |
| LongMemEval-V2 (2026) | https://huggingface.co/datasets/xiaowu0162/longmemeval-v2 | Apache-2.0 | 7.1 GB (trajectories 1.2 GB + screenshots 5.9 GB) | web/enterprise agent trajectories | agent task memory | agent | NOT relevant. |
| MemBench (several same-named HF sets) | e.g. https://huggingface.co/datasets/mteb/MemBench (MIT tag) | mixed (CC BY-NC-ND on laitifranz/MemBench = a different multimodal set) | not fetched | not read | cited as covering knowledge updates / abstention | UNVERIFIED | Name collision; skip until clarified. |
| LoCoMo-Plus | not found by search | n/a | n/a | n/a | n/a | n/a | not found. |

## Fit matrix (H high, M medium, L low, - none)
| Set | B1 | B2 | B3 | B4 | B5 | B6 | B7 | B8 | User->model | Human text | (a) eval | (b) train | Licence |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LongMemEval oracle | H | M | - | H | M | - | - | L | yes | partly | H | L | MIT |
| REALTALK | M | M | - | - | - | - | - | H | friend | YES | M-H | L | Apache-2.0 |
| Conversation Chronicles | - | - | - | - | - | - | - | H | no | no | L | M-H | CC BY 4.0 |
| MSC | L | - | - | - | - | - | - | H | friend | YES | L | H | undeclared |
| LoCoMo | H | M | - | - | M | - | - | H | no | partly | M | L | CC BY-NC 4.0 |
| BEAM (100K) | H | M | - | M | M | - | - | M | yes | no | M | L | CC BY-SA 4.0 |
| MemoryAgentBench CR | - | - | - | H | - | - | - | - | no | no | M (B4 only) | L | MIT |
| MemoryBank | M | M | - | - | - | - | - | M | yes | no | M | - | MIT |
| PerLTQA | M | M | M | - | - | - | - | M | no | no | L-M | L | CC BY-NC 4.0 |
| PersonaChat / DailyDialog / bAbI / EvolvingQA / TemporalWiki / CHILDES | see sections | | | | | | | | | | L or - | L-M | mixed |

## Ranking: top 3 (what to download, if the owner approves)
1. **LongMemEval oracle: `longmemeval_oracle.json` (15,388,478 B = 15 MB)** from https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json . MIT. Only dataset with gold knowledge-update (B4), abstention (B5), reworded questions, user-to-assistant tellings, and temporal gaps, all in 500 items. Use: take the evidence-session USER turns as the telling day(s), the question text as the probe, `answer` as the key, `_abs` as never-told. Caveat: LLM-simulated, long user turns, so shorten/skip sessions where the telling is over ~40 words; replace the GPT-judge with strict_scorer. Do not take the 277 MB/2.7 GB haystacks (filler is ShareGPT/UltraChat assistant chat). A first read should check that answers are short enough for our scorer.
2. **REALTALK: `data/Chat_*.json` x10 (3,295,494 B = 3.3 MB total)** from https://github.com/danny911kr/REALTALK (Apache-2.0; skip `data/raw/*.xlsx` ~22 MB and `data/locomo/`). Real human, 21 days, same two people recurring, 728 human probe questions. Use as a held-out REALISM check (does the brain still recall when the tellings are messy, not template). Tiny, so no training value, and it is real people's messages: keep it local and read the consent statement in the paper first.
3. **Conversation Chronicles: `valid.jsonl` (168,799,270 B = 169 MB; 20k episodes x 5 sessions)** from https://huggingface.co/datasets/jihyoung/ConversationChronicles/resolve/main/valid.jsonl . CC BY 4.0. The only large, cleanly licensed source of "same two people, several sessions, explicit time gaps" for a small-model curriculum (B8) and its `time_interval` list is a ready gap schedule. Weakness: no questions; derive them from the per-session summaries and accept LLM-tone artifacts. A first pass could read only the first ~2,000 lines (use `head -c`/Range request of ~17 MB) to test usefulness before taking the full file.
   - Runner-up: **MSC** (51,116,516 B, https://parl.ai/downloads/msc/msc_v0.1.tar.gz) is the better human-written training source, but its data licence is undeclared (ask first).
   - Cheap extras: MemoryAgentBench `Conflict_Resolution-00000-of-00001.parquet` 1,491,588 B (MIT) for update logic; MemoryBank `eval_data/en/*` 215 KB (MIT) as a format reference; BEAM `data/100K-00000-of-00001.parquet` 5,429,768 B (CC BY-SA) for B4/B5 typed probes.
   - Total for the top 3: ~187 MB (or ~19 MB with the Chronicles sample).

## What this means for the owner's question (is public data sufficient?)
Public sets can supply the CONTENT (tellings, questions, update/abstain gold) but not the SCHEDULE of a life (retelling counts, use, gaps), and they are one-pass tests, so B6/B7 and near-duplicate separation (B3) still need our own generator. Source of tellings: every set is either human-written chit-chat without questions (MSC, PersonaChat, REALTALK probes aside), or LLM-written with questions in assistant tone (LongMemEval, BEAM, MemoryBank). So the realistic plan is a MIX: LongMemEval user tellings + our own gap/retell schedule + REALTALK as the held-out reality check, with Chronicles/MSC for multi-session language practice, never as scorers.

## Not verified (to check before relying)
LoCoMo QA count/categories; LongMemEval per-type counts; Conversation Chronicles generator (ChatGPT); PersonaChat and MSC data licences; PersonaChat mirror sizes; CHILDES per-corpus licences; MemoryBank question count; EvolvingQA Dropbox size and licence; MemBench identity; the exact location of REALTALK questions; EverMemBench licence.
