# Research gate: the memory ADDRESSING wall (2026-12-24, read-only, no builds)

Capability: Episodic recall; Memory selection (brain/PREREQUISITES.md). Lever count on this defect is far past 2 (record below),
so this gate fires. Record check: `bash tools/before_you_build.sh 'memory addressing keys episodic retrieval wrong fact same entity'`
(hits: 2026-07-11 "content-addressable retrieval needs LEARNED keys" findings, feature-catalog episodic binding; nothing that
solves it). `tools/deep_research.sh` has no paid half (it prints the external step); the external half was done by web search
and logged with `tools/record_external_search.sh` (lane `addressing`). No GPU, no AWS, no model load. Two post-hoc CPU re-reads
of saved JSONs (scripts in `_scratch_sa/`, labelled POST HOC, no bar covers them).

Object throughout: the saved day-40 L-dev-04 s42 trunk (205 episodes, 202 lived), 39 R rows, default stack (hwq_led), questions
with '?' (R2 V1). One synthetic life, one seed: anatomy, not a generalisation. Six seeds owed before any claim.

## 0. First finding: the wall is half as tall as the told-gold metric says, and it is two walls

The R2/TOPK gold is "the LAST telling of the fact". Many "wrong" winners are an earlier or a later telling that says the same
fact (e.g. the coach's job told in one episode, re-mentioned in another). Re-scored with an answer-bearing gold (episode text
contains a probe expect key and no stale key; told gold also counts), `_scratch_sa/rescore_answer_bearing.py`:

| read (39 R rows) | told gold (R2/TOPK) | answer-bearing |
|---|---|---|
| HWQ pick as shipped (rule D, newest near-tie) | 7 | 16 |
| pure pooled argmax | 8 | 19 |
| in top-3 / top-5 / top-10 | 14 / 17 / 24 | 26 / 29 / 31 |

- Rule D's newest-near-tie costs 3 answer-bearing rows (19 -> 16); it was tuned where newest = the last telling.
- Fetch x reply cross-tab (probe_collapse V1, with '?'): answer-bearing fetch and right reply 7; answer-bearing fetch, WRONG reply
  9; non-bearing fetch 22 (1 right anyway). So of 16 good addresses only 7 become right replies: the READ loss (9) is as large as
  any reachable addressing gain at top-1 (19 -> 31 ceiling = 12).
- Without '?' (V0, the as-lived form): 0 answer-bearing fetches, 19 fetch nothing. The question-detection defect (this round's
  Task A) is the biggest single addressing loss on the lived probes.
- TOPK re-scored with answer-bearing gold: still no cortex read beats the pooled score (top1@10: pooled 19, b2 question gain 16,
  a overlap 15, b3 PMI 12, b1 rho 8; recency/strength 2-3). The "cortex rerank is no better than chance" verdict survives the fairer gold.
- Of 14 told golds sharing no content word with the question, 9 have a question word in the 1-2 user turns before them in the
  same session (6 meaningful: names, the pet word, "final", "flat"; `_scratch_sa/context_proxy.py`). The answer is often stated
  in a turn whose topic was set by the turn before.

Consequence for every bar below: score AB@1 (answer-bearing top-1), AB@10, told-gold@1 and the reply, never told-gold alone.

## 1. What the real hippocampus does that our key lacks

Our key: layer-8 residual rows of the episode text read ALONE from the birth base (adapters off), frame-centred, scored by a
salience-weighted SUM over cue rows of the max cosine over episode rows; cue contrasted with past questions; rule D.

| hippocampal property | our key | evidence that it matters here |
|---|---|---|
| Item bound to its CONTEXT at encoding (LEC item x MEC context; Howard & Kahana 2002 TCM; Komorowski et al. 2009 item-place cells; Whittington et al. 2020 TEM: structure code x sensory code conjoined) | each episode is read in isolation: no context | 9/14 lexically unlinked golds are linked through the preceding turn |
| CONJUNCTIVE firing: the unit fires for the conjunction, not for any one feature | sum-of-max is OR-like: an entity match alone wins | winners that share only the person's name with the question |
| Event-boundary indexing and contiguity (Zacks 2007; Baldassano 2017; EM-LLM: surprise segmentation + temporal-neighbour retrieval) | whole user turn = one event; no neighbours | same-session pairs (setup turn, fact turn) |
| Query-side completion: CA3 completes a partial cue; recall as generate-then-recognise (Anderson & Bower 1972) | the cue is the question only | 14/39 golds share no content word with the question |
| Relation/role binding (TEM structural code; Geva et al. 2023: relation info is routed separately from the subject; "Relation Also Knows", AAAI 2025: subject-only accounts over-generalise across relations) | relation words are mostly frame words and are centred away | right-entity-wrong-fact winners |
| Replay-driven re-keying / differentiation (Hulbert & Norman 2015; Favila 2016) | key never changes | in record (H4 deferred; SRC killed +2; nightly re-key a ceiling only) |

## 2. What industry has shown (fact retrieval, wrong-relation confusions)

- Dense retrievers are reliable when lexical/attribute cues separate the target and fail when relevance depends on the relation
  over the same entities (SwitchIR, arXiv:2611.15417); same-entity passages are the standard hard negatives (relation-guided
  pre-training, arXiv:2109.10346). Fixed in industry by TRAINING the retriever on them; we have no retriever training.
- Chat-memory retrieval: LongMemEval (arXiv:2410.10813) - key = value + extracted user facts raises recall (session R@5 0.639 ->
  0.684); time-aware query expansion +6.8 to +11.3%; and "even with perfect recall, using the retrieved item is non-trivial"
  (our 9/16 read loss). Zep/Graphiti (arXiv:2501.13956): entity-resolved temporal fact graph. Both use an LLM extractor = host
  parsing for us; not allowed.
- HippoRAG (arXiv:2405.14831): hippocampal indexing as an OpenIE graph + personalized PageRank; multi-hop in one step. Same
  host-extractor problem; the propagation idea is usable.
- EM-LLM (arXiv:2407.09450): surprise-segmented events, k-NN then temporally contiguous events. Late chunking / contextual
  retrieval (embed a chunk with its surrounding document) is known RAG plumbing.
- Mechanism side: relation decoding is often linear in the subject state (Hernandez et al. 2023, LRE); facts are recalled by
  subject enrichment, relation propagation, attribute extraction at the last token (Geva et al. 2023).
- HyDE-style query expansion with a generated answer (Gao et al. 2022) is known.

## 3. Excluded (already in the record; not ranked)

DG expansion / k-WTA / lure gate (12-20); EIX token index (STOP); entity code C3 and 363 frozen-cortex entity reads (12-20);
S_all / J-space / lived / self keys; skip-permanent, SC cap, M-use; SRC schema contrast (KILL +2); assembly tie; cortex rerank
rho / question gain / PMI (TOPK, null, confirmed above); slot-open / pre-value-state key (12-17 method 3, P2 slot keys);
learned contrastive key (H4, deferred); nightly re-key (ceiling 184/217, never live); BH conj item x context key (33M toy, timebox KILL).

## 4. Ranked method classes not in the record, each with its cheapest decisive measurement

All four share ONE read-only GPU job (about 10-15 min on the 3090, memcap 16, disk copy of the day-40 trunk, queue line after
the running job; not queued by this gate): layer-8 adapters-off birth-base rows for (i) the 205 episodes alone (parity with R2:
pooled argmax and rule-D choices must equal r2_retrieval on 50/50, else VOID), (ii) the 202 lived episodes read after their
preceding lived exchange(s) (the episode's own rows kept), (iii) the 50 questions with '?', (iv) the 50 H0 drafts already on disk
(probe_collapse H0 'brain'). Everything else is CPU scoring of saved rows. Common metrics: AB@1 (argmax and rule D), AB@10,
told-gold@1, "What's your name?" still won by a permanent episode, never/open rows' z. Common bars (fixed now; baseline argmax
AB@1 19, AB@10 31): USEFUL iff AB@1 >= 24 AND AB@10 >= 31 AND identity kept; NULL iff AB@1 <= 21 or identity lost; else partial.
Replicate any USEFUL on the d1b trunk before a switch is built; a reply-level read (AB fetch -> right reply) only after that.

### Rank 1. Item-in-context encoding (retrieved temporal context; LEC x MEC conjunction)
- Mechanism: the key of an episode is its rows as the cortex read them IN the conversation (carried state: the preceding lived
  exchange), not in isolation; the cue is read in the current conversation the same way. Brain-native: the brain already hears
  every turn with a carried state; nothing is parsed. Context code = the carried state itself, no host segmentation.
- Why first: it attacks the 14 lexically unlinked golds (9 context-linked), the largest class outside the top-10 reach.
- Prior art: TCM (Howard & Kahana 2002); late chunking / contextual retrieval in RAG (known plumbing). New here: the context is
  the brain's own carried recurrent state at encoding, and the same state carries the cue.
- Measurement: score (ii) vs (i) with the shipped arithmetic, cue (iii). Report-only: AB@1 on the 14 unlinked rows.
- Risk: context rows may make every episode of a session look alike (session hub); watch AB@10 and the hub count.

### Rank 2. Conjunctive evidence (AND over cue facets)
- Mechanism: an episode scores only as well as its WORST-matched salient cue facet: soft-min (log-sum-exp with negative
  temperature) over the top-m salient cue rows of max_u cos, instead of the salience-weighted sum. m and temperature fixed before
  the read (m = 3, tau = 0.05). A pure change of the hippocampal read; no word lists.
- Prior art: conjunctive coding (Komorowski 2009; Eichenbaum); coordination-level matching in classic IR. rbench pooled only
  max / sal / mean, so not in the record.
- Measurement: CPU on rows (i)+(iii). Report-only: rows whose argmax shares only an entity token with the question.
- Risk: one badly-read cue row (a filler word that survived centring) vetoes the gold; that is why soft-min over top-m salient rows.

### Rank 3. Generate-recognise: the consolidated cortex completes the cue
- Mechanism: the slept cortex (adapters on, hippocampus off) drafts the answer; the draft rows join the cue rows (centred on
  mu_H, salience as for cue rows); the hippocampus then recognises. The slept store already carries told wording (hippocampus-off
  arm keeps content; the "user-voice" form of drafts matches the telling's form).
- Prior art: HyDE (Gao et al. 2022), generate-recognise theory. New here: the draft comes from the brain's own consolidated
  memory, so semantic memory addresses episodic memory. The inner-recollection draft already exists on fired turns.
- Measurement: CPU on rows (i)+(iii)+(iv). Also report AB@1 split by whether the H0 draft itself was right (4/39) or wrong.
- Risk: a confabulated draft (H0 R 4/39) pulls a wrong episode with high confidence; read never/open rows' z for false fires.

### Rank 4. Episode excitability homeostasis (hubness)
- Mechanism: each episode keeps a running mean of its pooled score against every lived question cue (online, like mu_H);
  the choice uses score minus that baseline (an intrinsically over-excitable trace is discounted). Not strength: strength-domain
  hub fixes are killed (M-use, SC cap).
- Prior art: CSLS (Conneau et al. 2018), hubness reduction (Radovanovic 2010); "strength homeostasis / inhibition of return"
  listed never-built in 12-04. Expected gain small: 12/39 R rows are won by an episode that wins >= 2 R rows.
- Measurement: CPU on rows (i)+(iii) plus the trunk's own cue history (RecallStats).

## 5. Reading and what is not claimed

- The addressing wall at day 40 is: AB@1 16-19/39, 31/39 within the top-10, 8/39 out of reach; the read wall loses 9 of 16 good
  addresses. A memory round judged only on told-gold top-1 mis-scores both. Rule D's recency tie-break should be re-judged on AB@1.
- The frozen cortex's in-context judgment of candidates stays a NULL selector at 1.5B on this trunk (both golds).
- Nothing here is a result on a mechanism. The two CPU re-reads are post hoc and one-seed. No switch, no default, no code change.

Sources: Howard & Kahana 2002 (TCM); Whittington et al. 2020, Cell (TEM, PMC7707106); Komorowski et al. 2009 and the LEC object-in-place
lesion work (PMC4812128, PMC3203372); Fountas et al. 2024 EM-LLM arXiv:2407.09450; Gutierrez et al. 2024 HippoRAG arXiv:2405.14831;
Wu et al. 2024 LongMemEval arXiv:2410.10813; Zep arXiv:2501.13956; Geva et al. 2023 arXiv:2304.14767; Hernandez et al. 2023 arXiv:2308.09124;
"Relation Also Knows" AAAI 2025; SwitchIR arXiv:2611.15417; relation-guided pre-training arXiv:2109.10346; Tarder-Stoll & Jayakumar 2020
(retrieval mode, prefrontal control of CA3 completion).

## 6. The read: definitions and bars (written and committed BEFORE the GPU job is queued, 12-24)

Job: `_scratch_ad/extract.py` (GPU, read-only, disk copy of the day-40 trunk, 1.5B fp16, memcap 16) dumps layer-8 adapters-off birth-base
rows to `_scratch_ad/rows.pt`; `_scratch_ad/score.py` (CPU) does all scoring. No `brain/` change.
Rows: (i) 205 episodes alone (as `choose`: `"{e.text}\n\n"`); (ii) the 202 lived episodes (unique match to a user turn of the life file; the 3
permanent episodes stay alone) read after their PRECEDING 2 same-session user turns (`"User: <turn>\n\n"` each, ids concatenated like
`lived_ids`), episode's own rows kept = primary `ctx2`; secondary `ctx1` (1 preceding turn, report only); a first turn of a session has no context;
(iii) the 50 questions with '?', read ALONE (a checkpoint probe arrives cold, so the cue's carried context is empty: the conjunction acts on the
episode side only; stated deviation from "same state carries the cue"); plus ONE identity cue "What's your name?" (no such question is among the 50);
(iv) the 50 H0 drafts (probe_collapse H0 'brain', qmark False, hippocampus off) read as `"User: <draft>\n\n"`; (v) every lived '?' cue text in the trunk's
RecallStats (for rank 4). Statistics (mu_H, leave-one-out cue history mQ) are the trunk's own `recall_stats.pt`.
Arithmetic (= `recall_choice.decide`): centre on mu_H, subtract the all-episode row mean mE, L2 row-normalise; cue Qraw = (rows - mu) - mQ;
s_i = sum_t pi_t max_u cos (pi = salience of ||Qraw||); rule D (z0 2.0, kap 1.0) unchanged for every variant.
Variants: baseline (i)+(iii); r1 = (ii) with cue (iii); r2 = soft-min `-tau log sum exp(-B/tau)` over the top-3 salient cue rows (m=3, tau=0.05), episodes (i);
r3 = cue rows plus draft rows (centred on mu_H, minus mQ, salience joint over all rows), episodes (i); rows with no draft use the cue alone;
r4 = baseline s minus the episode's mean baseline s against every lived '?' cue whose text differs from the question (leave-one-out).
Metrics on the 39 R rows (kind R-*): AB@1 = answer-bearing gold on the POOLED ARGMAX (the bar metric; rule-D pick also reported), AB@10, told-gold@1,
identity = the rule-D pick for "What's your name?" is a permanent episode (argmax also reported), never/open rows (11): rule-D fires and z,
report-only splits (14 lexically unlinked R rows; hub counts; baseline-entity-only rows; r3 by draft right/wrong).
Gold: AB = the told gold episode or an episode text containing an expect key and no stale key (`rescore_answer_bearing.py`).
VALID only if the baseline reproduces R2 on 50/50 (rule-D winner and argmax vs `r2_retrieval.json` D40); it should also give argmax AB@1 19, AB@10 31,
rule-D AB@1 16 (else a scorer difference is reported next to the table).
Bars (as section 4, unchanged): USEFUL iff AB@1(argmax) >= 24 AND AB@10 >= 31 AND identity kept; NULL iff AB@1 <= 21 or identity lost; else partial.
One seed, one life, 39 rows: a USEFUL is replicated on the d1b trunk before any switch; a NULL is a verdict on the method class as read here.

## 7. RESULT (12-24, one GPU read, one seed, one life; all four classes NULL)

Job `_scratch_ad/extract.py` (queued line at the head of the pending queue, 3090, memcap 16, about 1 min) then `_scratch_ad/score.py` (CPU). Artifacts:
`_scratch_ad/score.json`, `score.log`, `extract.log` (the 138 MB `rows.pt` is not committed). VALID: the baseline reproduces R2 on 50/50 (rule-D winner and
argmax) and the doc numbers exactly (argmax AB@1 19, AB@10 31, rule-D AB@1 16).

| variant (39 R rows) | AB@1 argmax | AB@1 rule D | AB@10 | told@1 argmax / rule D | identity (rule D permanent) | never/open fires (of 11) | AB@1 on 14 unlinked | hub: max rows / episode, episodes winning >= 2 | verdict |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 19 | 16 | 31 | 8 / 7 | yes | 11 | 5 | 3, 5 | - |
| r1 item-in-context (2 preceding turns) | 13 | 16 | 27 | 6 / 8 | yes | 11 | 3 | 2, 3 | NULL |
| r1 secondary (1 preceding turn, report only) | 15 | 17 | 26 | 8 / 9 | yes | 11 | 3 | 2, 2 | (NULL) |
| r2 conjunctive soft-min (m=3, tau=0.05) | 12 | 12 | 24 | 6 / 7 | yes | 11 | 3 | 2, 3 | NULL |
| r3 generate-recognise (H0 draft joins cue) | 13 | 12 | 25 | 4 / 5 | yes | 11 | 4 | 4, 7 | NULL |
| r4 excitability homeostasis (CSLS-like) | 17 | 17 | 30 | 8 / 10 | yes | 11 | 4 | 2, 7 | NULL |

Bars (section 4/6, fixed before the read): USEFUL needs AB@1 >= 24 and AB@10 >= 31 and identity kept; NULL is AB@1 <= 21 or identity lost. Identity was kept by
every variant; all four fail on AB@1 (12-17 vs the baseline 19, and nobody reaches 24), so all four are NULL as read. None is even a lift on the baseline.

Reading (report-only splits, no bar):
- r1: reading an episode after its preceding turns makes the key worse at top-1 (19 -> 13) and loses 4 of the top-10 (31 -> 27), while it does flatten hubs (3 -> 2 rows per
  winner). The session-hub risk named in section 4 did not occur; the loss is that the episode's own rows are changed by the context (they no longer match the question's cold read).
  The cue was read cold (deviation fixed in section 6), so the half of the conjunction that should repair the 9 context-linked golds was not tested: this NULL is for
  episode-side context only, not for a cue that carries the conversation.
- r2: soft-min over the top-3 salient rows loses 7 at top-1 and 7 at top-10; one badly-read facet vetoes the gold, the risk named in section 4. Not rescued by a larger m on this read (not tried; no new variant after seeing data).
- r3: a draft helps when it is right (baseline 3/4 -> 4/4) and hurts when wrong (16/35 -> 9/35); the confabulated draft (35 of 39 rows) dominates, hubs grow (7 episodes win >= 2 rows).
- r4: the closest to the baseline (17 / 17 / 30; rule-D told@1 10 vs 7, rule-D AB@1 17 vs 16) but no gain at argmax, which is the bar metric.
- never/open rows: all 11 still fire under rule D in every variant, so no class fixes the false-fire problem either.

Verdict on the four METHODS as specified here (one seed): none lifts the addressing metric at the key. The wall is not removed by changing the pooling, the episode key's context,
the cue's completion, or per-episode excitability. What stays open: a cue carried in a live conversation (r1's untested half), a trained or learned key (H4), and the read loss (9 of 16 good
addresses never become right replies), which this read does not touch. No switch, no default, no `brain/` change; no six-seed claim is made.
