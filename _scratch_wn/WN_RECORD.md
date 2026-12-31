# WN: wrong recall winners on long lives. Record and prior-art check (2026-12-31)

Read-only. No GPU, no model load, no builds. Post hoc CPU reads of saved D lives (`winners.py`, `ruled.py`, `dropped.py`; venv python from
the worktree root). Dev lives L-dev-03/04/05 only. No owner data read. Not a generalization claim.

## 0. What was read
- `bash tools/before_you_build.sh`: top hits (05-11 engram recall, ROADMAP store/recall, CA3 superposed store) do not address the
  choice defect. The relevant record came from git log and these files:
  `brain/research/2026-12-24-addressing-research-gate.md` (standing gate for this wall), `_scratch_dn/DR_DIAG.md`, `DR_RECORD.md`,
  `brain/research/2026-12-17-next-step-decision.md` (rbench, HWQ), the 12-18 CONFIRM 1-4 preregs, `2026-12-23-lived-learning-round.md`,
  `2026-12-24-question-detection.md`, `_scratch_rp/{TOPK,DESIGN}.md`, `2026-12-26-every-turn-reminding.md`, `brain/PREREQUISITES.md`.
- Prerequisites: Episodic recall lists semantic cue, sequence/time context and near-duplicate separation as MISSING, and the key as a
  code substitute for DG/CA3. Wrong winners on a ~94-episode store with many same-person episodes are an expected failure.
- Lever count on choice/addressing is far past 2, so the research gate fires. The 12-24 gate is that round.

## 1. New facts from the saved D lives (cp14, intact, 24 R rows)
1. The winners are the same on seeds 42 and 102 (9 right, 1 value, 14 wrong on both). The choice depends on the life and the
   tellings, not the sleep seed. Six seeds add nothing for a choice-only bar; the independent units are LIVES (3 dev here).
2. **The two "question-shaped" tellings are exclamatives dropped by the host prefix list** (`brain.py` `_REQUEST`, `startswith`,
   no word boundary): "what kind of man eats pickled onions ... at seven in the morning." and "how is my mother going to line
   dancing tonight of all nights, ...". On days 1-14 of the three lives, 5 non-"?" turns are dropped by the list: those two,
   "how did tomos not notice his passport ran out in march. ...", "What is Aoife after doing to her hair, it's lilac, ...", and
   "Pleased with myself tonight. I spoke to her." (matches the prefix "please": a plain bug). All five read as tellings.
3. **Rule D's newest-near-tie loses more than it gains on cued probes.** Where pooled argmax and rule D differ at cp14: argmax is
   answer-bearing and rule D's pick is not on 4 rows (p05, r04 of L-dev-04, r01, d12); the reverse on 1 (d02). Net 3 of 24 for
   argmax. cp7 has one differing row, neither bearing. The 12-24 gate saw the same on the day-40 trunk (argmax AB@1 19, rule D 16).
   Limits: post hoc, 3 lives; rows are cued direct/reworded, so update rows (what rule D was built for) are barely tested here.
4. Of the other wrong winners, most are newer than the gold and name the same people or setting (hubs: two episodes each win 2 rows).
   So after items 2 and 3 (at most 2 + 3 rows), roughly 9 of 14 remain a KEY failure.

## 2. Every lever tried on recall choice, with the record's verdict
| lever | verdict |
|---|---|
| shipped strength-weighted competition; Brain(rank='raw'); lived key; S_all; J-space; self key; skip-permanent; SC cap; M-use; D+G; SC | KILL (routing arc, 11-20 to 12-04) |
| DG expansion / k-WTA port | DO-NOT-RUN (review 11-27); isotropic DG reads inert on update vs sibling (12-20) |
| DG lure gate; EIX token index / tix / tixr; entity code C3 and 363 frozen-cortex entity reads | KILL / STOP (12-17, 12-20) |
| QCR question-conditioned recollection (rho) | LEAD on short lives (12-04); in TOPK at long store below chance |
| rbench (18 choosers: S1 HWQ, S2 CA3 recurrence, S3 ...) | S1_HWQ + rule D passes (judge TOP1 .93-1.00, short weekly store); S2, S3 FAIL |
| HWQ live + CONFIRM 1 / 2 / 3 | NARROWED: validity gate, echo, leak / never-told leak / mis-built lesion plus persona refusals |
| CONFIRM 4 (hwq_led gain .5 + B* blend) | PASS, flipped default |
| assembly-resolved tie (asm) | dev and test2 PASS, test3u FAIL, flip held |
| supersession gain; assembly replay priority | KILL |
| corefer_supersede, reply_mismatch veto, habit_mismatch, comparator_write, recall_seq_k (top-3 reinstatement) | all KILL (12-23). SEQ-3 strongest negative (pulls in distractors) |
| SRC schema-relative contrast | KILL (Step 0, +2) |
| TOPK: 9 signals to rerank the top-10 (cortex rho, NLL gain, PMI, overlap, recency, strength, uses) | NULL, rerank line KILLED |
| addressing gate: item-in-context (episode side), conjunctive soft-min, generate-recognise, excitability homeostasis | all NULL (AB@1 12-17 vs 19, bar 24) |
| remind_every_turn (HWQ pick on every turn), oracle variant | NULL, READ |
| question detection CAE (act read) | KILL at fixed thresholds; cae2 one item short of two bars, EXPLORE not run, OFF |
| don't-know / never-fetch (refusal screens, K1, offline rules) | FAIL / KILL, #291 PARKED |
| cortical write of facts keyed to the entity (sibling interference) | class closed after 6 levers (12-17) |
| never run | cue carried in a live conversation (the untested half of item-in-context), learned/slept key (H4, deferred), nightly re-key (ceiling only), retrieval-induced suppression (deferred), rule D itself on long lives |

## 3. Industry prior art (from training knowledge, no downloads; check before citing externally)
- kNN-LM (2020): interpolates the LM's next token with neighbours from a datastore. MemoryBank (2023): dialogue memory with
  Ebbinghaus decay and reinforcement on use. RET-LLM (2023): triplet read/write memory. Larimar (2024): latent episodic matrix
  memory written by pseudo-inverse, no gradient. HippoRAG (2024): extracted graph plus PageRank. MemoRAG (2024): a global memory
  drafts clues that drive retrieval. EM-LLM (2024): surprise-segmented events with temporal neighbours.
- Recency vs relevance: Generative Agents' recency + importance + relevance sum, time-aware retrieval, LongMemEval's key
  expansion. DG/CA3: sparse expansion coding (sparse distributed memory, fly hashing), modern Hopfield completion, CLS.
- Industry-exhausted, do NOT run as experiments: recency-weight or tie-width sweeps as a finding; reranker or embedding
  comparisons; HyDE / query expansion / contextual chunks; graph indexes built by an extractor; reading whether a linear probe
  finds questions. Use them as plumbing only.
- Not RAG (owner 12-24, told facts must shape replies uncued): every choice fix below is per-turn selection of one episode, so it
  can raise cued recall and can never by itself produce uncued use. Measured uncued use is about 0. The weight-carried route
  matters here: D's episode-replay adapters passed 4 of 14 wrong-winner rows with no correct address (DR_DIAG), and the MX lives
  now running test keeping that carrier. Do not duplicate them.

## 4. Ranked candidate fixes (judgment; nothing run)
| # | fix | record status | expected effect, cost, risk | novelty by behaviour |
|---|---|---|---|---|
| 1 | Prefix rule: word boundary, and a wh-opening without "?" that ends in "." is a telling (or drop the wh-words from the store test) | never tried; the CAE replacement is KILL/held; declared scaffold (SCAFFOLDS) | at most 2 of 24 LL-R rows plus 3 other tellings; CPU test only; changes the store, so weekly + off-identity; risk: stores real requests typed without "?" (fetch sinks, DESIGN.md) | none (bug fix) |
| 2 | Recency only among traces of the SAME thing: newest-near-tie applies if the near pair is mutually linked (the night's existing assembly table), else pooled argmax | rule D on long lives never tested as a lever; asm only ADDS newest on abstention, it does not remove the override | up to net 3 of 24 (seen data, so judge on fresh lives); CPU after one ~1 min layer-8 dump; risk: update rows lose the newest telling; asm sibling links | none alone (recency-relevance trade is industry); uses the brain's own night-built links, so plumbing of an existing organ |
| 3 | Emma: the B* blend must not re-read an unchecked SAMPLED silent draft. Arm a: greedy pass-1 draft. Arm b: no blend on lived-winner turns | no record of either found; reply-contradiction veto and habit mouth (neighbours) KILL | one weekly item here; B* also failed d02 and du05 without helping a D-passed row; cheap; risk: blend was inside the CONFIRM 4 PASS, so re-run weekly and voice bars | none |
| 4 | Weight-carried recall that survives a wrong winner (episode or cued replay kept beside dreams) | in flight (MX); do not re-build | addresses the 4/14 class and is the only listed route that can move uncued use | the joint behaviour (cued recall + unbroken speech + uncued use over weeks) is unshown |
| 5 | Better address for the ~9 key failures: cue read from the live carried conversation, or a key learned in sleep from the brain's own told/asked pairs | cue-side context untested; H4 deferred; episode-side context NULL | largest reachable set (gate: 31/39 in top-10) and highest risk; prerequisite (semantic cue, separation) MISSING; checkpoint probes arrive cold, so the carried cue needs in-life probes to show | context keys are known; a key that improves with lived weeks, measured by behaviour, would be new |

Recommendation: do 1 as plumbing; read 2 offline with a pre-written bar (argmax, rule D, linked-only recency; update rows
reported) before any switch; fold 3a into the next weekly. None of 1-3 is a progress claim on uncued use.
