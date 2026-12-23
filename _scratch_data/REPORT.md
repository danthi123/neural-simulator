# Is our training data enough? Report for the owner (2026-12-23)

Nothing has been downloaded. All sizes and licences below come from API metadata and LICENSE files, not from the files themselves.

## Short answer
- No, not by itself. Humans get a huge stream of senses plus built-in structure. Our data is text from one person, with no body and no senses. The pretrained cortex stands in for that part, which is a declared trade (see `LIFE_SPEC.md` section 0).
- What data can fill is the lived-experience gap: personal facts that repeat and change over weeks.
- No public set has the schedule of a life (retell counts, gaps, forgetting of unused detail, strength growing with use). Public sets give us tellings and questions only. Our own generator must give the schedule.
- I am fairly confident in the Claude-written lives for evaluation. I am not yet confident in them for training. Public data is the better source of language variety.

## 1. Public datasets, ranked
Full survey: `DATASETS.md`. Almost everything is LLM-written. Only MSC, PersonaChat and REALTALK are human-written.

| # | Set | Exact file | Size | Licence | URL | Why |
|---|---|---|---|---|---|---|
| 1 | LongMemEval oracle | `longmemeval_oracle.json` | 15.4 MB | MIT | huggingface.co/datasets/xiaowu0162/longmemeval-cleaned | Only set with labelled knowledge-update and never-told items plus reworded questions (500 items). Use user turns as tellings. Needs shortening, and our `strict_scorer` instead of the GPT grader. |
| 2 | REALTALK | `data/Chat_*.json` x10 | 3.3 MB total | Apache-2.0 | github.com/danny911kr/REALTALK | Real human chats over 21 days, 728 probe questions. Held-out realism check only, too small to train on. Real people's messages: keep local, read the paper's consent statement first. |
| 3 | Conversation Chronicles | `valid.jsonl` | 169 MB (sample first ~17 MB) | CC BY-4.0 | huggingface.co/datasets/jihyoung/ConversationChronicles | Same two people over up to 5 sessions with explicit time gaps. Curriculum candidate. No questions, LLM tone. |
| runner-up | MSC | `msc_v0.1.tar.gz` | 51 MB | not declared | parl.ai/downloads/msc/ | Best human-written multi-session training text. Ask first because of the licence. |
| extras | MemoryAgentBench conflict file (1.5 MB, MIT), BEAM 100K parquet (5.4 MB, CC BY-SA), MemoryBank eval (215 KB, MIT) | | | | | Update logic, typed probes, format reference. |

Do not use beyond private evaluation: LoCoMo and PerLTQA (CC BY-NC), DailyDialog (CC BY-NC-SA), HaluMem (CC BY-NC-ND). Not worth it: bAbI (fully templated, as gameable as our bank), EvolvingQA and TemporalWiki (Wikipedia diffs, no licence), MemConflict (no data release found).

Unverified: MSC and PersonaChat data licences, LoCoMo counts, CHILDES per-corpus licences.

## 2. BabyLM status
- Not downloaded.
- Source: BabyLM-community on Hugging Face, likely `datasets/BabyLM-community/babylm-eng`. About 306 MB of Parquet, about 98.9M whitespace tokens, 137,710 documents.
- Gated: the file list is hidden until the dataset conditions are accepted, so exact filenames and the dev split are unknown. Accepting the gate is an account-level agreement, so it must be you.
- Licence: tagged "unknown" ("see the license in individual documents"). The mix includes child-directed speech, child books and child wiki. Fine for internal use only if you accept that; do not redistribute.
- Older mirror: 2024 release on OSF (osf.io/ad7qg). Not checked whether it equals the 2025 data.
- Planned target: `/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_data/babylm_raw/`. The prep script (16k tokenizer, train/heldout split) is not written; it waits on the real file layout.

## 3. Claude-written lives
**Spec** (`LIFE_SPEC.md`, `life_schema.json`): one fictional person, Dan, over 4-6 weeks. 14-22 cast members with at least 4 near-duplicate pairs (two Emmas, old and new flat). 20-32 session days, a gap of 4-7 days, required events (job change, move, pet death, new partner, a slip corrected later). A ledger of facts with every telling. 70-110 probes across direct, reworded, update, near-duplicate, never-told and open, plus history probes and relearn pairs for measuring savings. Test lives are frozen by hash. Pipeline: sonnet plans, sonnet writes a week per call, a Python validator checks, a second sonnet rebuilds the ledger, a critic scores.

**Pilots**: two dev lives, 35 days, 25 sessions, about 200-226 turns, 22 cast members, 5 near-duplicate pairs, 100 and 82 probes. Both pass the validators with 0 errors.

| Dimension (1-5) | Life 1 before -> after | Life 2 before -> after |
|---|---|---|
| naturalness | 3.3 -> 4.0 | 3.2 -> 3.9 |
| consistency | 3.5 -> 4.5 | 3.1 -> 4.4 |
| diversity | 2.4 -> 3.6 | 2.3 -> 3.6 |
| difficulty spread | 3.0 -> 4.0 | 2.8 -> 4.0 |
| leakage | 3.1 -> 4.3 | 2.2 -> 4.2 |
| no assistant tone | 4.6 -> 4.7 | 4.2 -> 4.5 |

- Biggest defects fixed: Dan asking about things nobody forgets, "never" questions that gave away their answer by wording, savings pairs that could not be measured, examples copied from the spec, shared names between lives, and ledger/turn mismatches.
- Still failing the acceptance bar (mean at least 4): diversity, at 3.6. Both lives share one skeleton (35 days from a Monday, 25 sessions, a 5-day gap near day 22, similar events). So they are dev lives only, not test lives. The planning step must vary calendar and events, and writers must not see the spec's example sentences.
- Cost: about 60-80k output tokens and 200-300k fresh input tokens per finished life (writing, audit, critic). This is an estimate, not a measured bill.
- Throughput: about 8-12 lives per hour with roughly 6 writers and 3-4 critics in parallel. The 5-hour usage window is the real limit.
- Brain-side cost: about 3 hours of 3090 time per seed per life, so about 18 hours for six seeds. That is an overnight AWS job. EXPLORE would use only weeks 1-2 (30-60 minutes per seed). Not measured.

**Recommended scale**
- Evaluation: 9 lives total, 3 dev and 6 test (one per seed 42/43/44/100/101/102). About 1-2 hours of Claude time and roughly 0.6-0.9M output tokens plus 2-3M input tokens, if the estimates hold. Gate on the diversity fix first.
- Training curriculum: 40-60 lives, as a second step only, and only after a pilot shows lives help the brain. Dev and test answers must never enter the curriculum (the adapter refuses). That is roughly 4-6 hours of generation and 3-5M output tokens at the estimated rates. Skip this until the 9-life evaluation works.

**Known problem**: the brain's storage rule drops turns that end in "?" or start with when/how/what. A natural line like "When I got home, Juno had eaten a sock" would be lost. Up to 5% of facts are written to break the rule on purpose, so its cost is visible.

## 4. Recommendation on combining
1. Evaluation: our own lives (they carry the schedule and the ledger), with LongMemEval user turns mined for extra tellings and update/never-told items, and REALTALK as the held-out realism check.
2. Language practice and curriculum: BabyLM for general child-like language, Conversation Chronicles (sampled) and MSC for multi-session dialogue, never as scorers.
3. Fix the diversity problem in the lives before scaling. Do not make this test the headline until its noise band and validity gate are measured.

## 5. Permission asks (each needs your explicit yes in chat)
1. LongMemEval oracle: `longmemeval_oracle.json`, 15.4 MB, MIT, from the xiaowu0162/longmemeval-cleaned Hugging Face repo.
2. REALTALK: `data/Chat_*.json` x10, 3.3 MB, Apache-2.0, from github.com/danny911kr/REALTALK. Also confirm you are fine with real human chats kept local.
3. Conversation Chronicles: first about 17 MB of `valid.jsonl` (full file 169 MB), CC BY-4.0.
4. MSC (optional): `msc_v0.1.tar.gz`, 51 MB, licence undeclared. Do you accept that?
5. BabyLM: about 306 MB into `_scratch_data/babylm_raw/`. You must accept the Hugging Face gate yourself, and say whether "unknown" licence is acceptable for internal use.
6. Optional extras: MemoryAgentBench conflict file 1.5 MB, BEAM 100K parquet 5.4 MB (share-alike), MemoryBank eval 215 KB.
7. Not a download but needs a yes: spend on a 9-life evaluation set (about 1-2 hours of Claude time).
