# WR: research gate on the HWQ winner wall (2026-12-31)

Status: design only. I edited nothing in `brain/`, loaded no weights and used no GPU. A GPU life was running.
The only runs were tokenizer and row-cache checks on CPU under `tools/cpusim.sh 2`. This doc is the research-gate entry
that the lever-count rule requires before a third winner lever (`HANDOFF.md`, winner ceiling line). Prior-art map:
`PRIOR_ART.md` (same dir). Proposal pre-screens (CMT): `prescreen/`.

## 1. The wall
- **The defect.** In the 1.5B brain (RWKV-7 cortex plus a hippocampus store of lived episodes, layer-8 rows,
  `recall_choice='hwq_led'`, rule D, Z0 2.0, KAP 1.0), 14-day lives store about 85 to 180 episodes. On those lives the
  fetched episode is wrong on 14/24 cp14 LL-R items and on about 60% of long-life rows. On rbench (about 17 episodes)
  it is right about 95% of the time.
- **Causes** (`_scratch_wn/WN_DIAG.md`):

  | cause | share of wrong rows |
  |---|---|
  | (b) rule D takes a newer near-tie | 43% |
  | (d) no shared content word between cue and right telling | 28% |
  | (c) a closer wrong episode | 22% |
  | superseded telling | 3% |
  | never stored (`_REQUEST` prefix bug, `brain/brain.py:34`) | 3% |

- **Levers already NULL.**
  - RGR (newest wins only if assembly-linked): `_scratch_wn/OFFLINE_RESULT.md`.
  - ERG (argmax plus encoding-time reactivation edges): `_scratch_wg/RESULT.md`. Skeptic UPHELD.
- **Open lead and its blocker.** Plain argmax gives +10 of 126 distinct rows (48 to 58), but it fails restated updates on
  rbench (U-NEW 24/48 vs 45/48).
- **Data limit.** There are 126 distinct (life, checkpoint, question) rows from 3 dev lives, already reused heavily. The
  held-out lives (L-dev-01/02, L-test-01..06) are queued scripts (ad89782e7) and have no stores yet.

## 2. What the record and the literature say
**Record** (`bash tools/deep_research.sh`, local half, run today; plus a grep of `brain/research`, `_scratch_rp`,
`_scratch_wn`, `_scratch_wg`):
- **Selection among top-k is weak.** TOPK (`_scratch_rp/TOPK.md`): no cortex-likelihood signal reorders the top 10. The
  cortex's own duel read is at or below chance. A1 PHL (`_scratch_rp/DESIGN.md:53`) was REJECTED on that precondition and
  never run; it included a "draft round-trip" part. B* and QCR (likelihood gain / question dependence) pick confident
  confabulations. r3 generate-recognise is NULL: a candidate-free draft joined to the cue pulled the choice.
- **Score blends are all NULL.** SEQ-k, soft-min, item-in-context folded into the key (AB@1 19 to 13), hub homeostasis,
  RGR and ERG. The SRC and PCA/ZCA key surgery are KILL.
- **Encoding-time reminding exists but is sparse inside the near set.** Edges were found on 2596 of 3245 lived
  episodes, but only 36 of 405 fired rows had an edge into argmax (WG).
- **Reply-level read wall.** A good winner gives a passing reply on only 86/166 rows. The recorded reply holds the value
  key on 35/126 distinct rows.
- **Old-track hits are not relevant.** The record check returned an old-track spiking source-monitor finding
  (2026-08-06) and the 11-27 source-monitor port draft. Both are self-versus-other tags, a different problem and substrate.

**Literature** (`PRIOR_ART.md`, about 25 searches; plus 2 searches today for round-trip / cycle-consistency verification):
- **Updates.** The standard answer is LLM extraction plus a judge or ledger: Zep/Graphiti, MemStrata, TEM, Mem0.
  Recency, rerankers, cross-encoders, BM25 hybrid and MMR are plumbing and ruled out.
- **Many similar episodes.** EM-LLM (contiguity) and RaMem (query-implied conditions) are taken. InMind (2607.24368)
  shows that query-conditioned retrieval itself fails on indirect cues (at most 14.4% against 84% in context).
- **Verification loops.** Self-RAG, CRAG, FLARE, Ewe (2412.18069) and AMA (2601.20352) re-retrieve or regenerate
  after an uncertainty or LLM-judge signal. CoV-RAG (2410.05801) is LLM-judged. Round-trip consistency exists as a
  *data filter* (Alberti et al. 2019 [M]; BoolQuestions 2411.12235) and as a *training reward* (Cycle-Consistent Search,
  2604.12967). I found it nowhere as a *memory-selection rule in a lived episodic store, with no judge model*. I found no
  standard named "retrieval round-trip" technique in RAG. A skeptic may still call this verification plumbing.
- **Biology.**
  - Source monitoring: Johnson, Hashtroudi & Lindsay 1993 [M].
  - Generate-verify cycle; confabulation as a failed verify step: Burgess & Shallice 1996 [M].
  - Reality filter in posterior medial OFC: Schnider 2003, NRN [S]. Spontaneous confabulators act on memories that do not
    pertain to now.

## 3. Prior-art gaps (from `PRIOR_ART.md`)
- **G1.** The right memory shapes a reply to an indirect cue with no query-time search. This is the owner's uncued goal.
- **G2.** A later mention is told apart from an UPDATE from the substrate's own dynamics, with no judge, triples or
  templates.
- **G3.** Accuracy holds as similar episodes grow from about 20 to more than 200 on one consumer GPU, with updates
  honoured.
- **G4.** Ambiguity becomes behaviour (ask, or name both).
- **G5.** A user correction rewires which episode wins next time.

This round targets G2 and G3 (classes b and c). None of the three proposals reaches G1.

## 4. The three proposals and the judges

| proposal | one line | J1 expected gain | J2 novelty by behaviour | J3 feasibility and speed | sum |
|---|---|---|---|---|---|
| **RR** recollect-and-return (iterative) | Each near-set candidate's own recollected answer is read back as a cue. A candidate survives only if that answer addresses back to it (`back(i) == i`). Rule D then runs over the survivors, with up to 3 hops inside the top 5. | **5** | 3 | 6 | **14** |
| **RTC** reminding-reinstated temporal context | A TCM drift context, kept separate from the content key and fed by reminding at encoding, adds a leave-one-out consensus bonus (at most ±1 MAD) before rule D. | 3 | 4 | **7** | **14** |
| **CMT** change-memory traces (storage) | A new telling's delta is written over the reinstated episode it reminded (referenced to base), so one trace holds old plus change. The winner is unchanged. | 4 | **5** | 4 | 13 |

### Main objections (all checked, or flagged as estimates)
**RR**
- Its signal depends on the read wall: the recorded reply holds the key on 27 of 48 good winners.
- Update risk: if the old telling verifies and the new one does not, `max` over the verified set returns the OLD one.
- It can collapse to rule D (F2) or to argmax (F3).
- Stage 0a reads the recorded production reply, which is sampled and sometimes B*-blended, not the greedy `a_i`.
- Factual error in the proposal: it reinstates at "GAIN 4". **At 1.5B the gain is 0.5** (`brain/brain.py:1698`,
  `GAIN_BY_SIZE`). The live reply path also keeps the adapters on at `recall_led_gain` 0.5.
- The trunc9 CPU reader checkpoint is not on disk, so Stage 0a needs weights loaded. It cannot run this round.
- J2: the behaviour is only a different pick, and it lies next to rerankers and generate-recognise.

**RTC**
- Its own point forecast (54, range 46-60) is below its gain bar (59) and below argmax (58). Prior about 25%.
- The consensus is roughly symmetric for near-ties.
- It has many free constants.

**CMT**
- Its CPU bars were set after the pre-screen had measured exactly those numbers, so its CPU stage cannot fail.
- J3's control beats it on its own proxy: the winner plus argmax composite reaches 65 against CMT's 56.
- It is likely attenuated at gain 0.5.
- The new telling may be drowned by the reinstated parent.
- It alters 100 of 126 good winners.

### Check I ran on J3's suggested free proxy
J3 proposed the reply-token rows (`X[n_h:]`) of cached probe turns as a cache-only stand-in for `back(j)`. **That proxy
does not exist.**
- The full checkpoint probe turn ("User: q" plus "Assistant: reply") is cached on **0 of 406** rows.
- Earlier check: reply-only forms 1/406 and 0/406.
- Classify's replay caches only the *lived* stream (`d["lived"]`). The checkpoint probe arms are not part of it.
- Script: `/tmp/claude-1000/s/451105842026/scratchpad/wr/chk_turn_cache.py`.

So every RR screen needs new layer-8 reads.

## 5. Chosen method: RR (recollect and return)
**Why RR.**
- It ties RTC on the judge sum and has the highest expected behavioural gain (J1).
- It is the only one with a route past argmax that keeps rule D's update behaviour by construction.
- Its first stage is a cheap, decisive premise test: does the answer the brain would give from a memory carry that
  memory's identity?
- **Why not RTC.** It is cache-only and runnable today, but it forecasts its own failure. The owner's rule "stop runs
  predicted to fail" applies.
- **Why not CMT.** It cannot be falsified on CPU, and a trivial control already beats it.

**Grafts from the judges.** Each is a bar, a control or a correction; none is a second lever.
1. Gain 0.5 (`h.GAIN` as `Brain` sets it), not 4.0.
2. An explicit "old verifies, new does not" update bar (J1).
3. A random-veto control at the same veto rate. This tests the mechanism, not sparsity alone.
4. "Nothing verifies" is counted as a report-only G4 diagnostic. It does not change behaviour in this round (J2).
5. Stage 0a is labelled a proxy for the recorded reply (J1/J3 caveat). The decisive test is Stage 0b with the greedy `a_i`.

### 5.1 Mechanism (unchanged from Proposal 1 except the gain)
**Production call, unchanged.** `j, info = decide(S, full, created, cand, Xq, q)`, with `b = info["argmax"]` and
`G = info["near_idx"]`. RR acts only when the choice fires and `j` is a lived episode. Abstentions and permanent winners
are untouched.

```
recollect(i): st  = cortex.add_delta(base, eps[i].delta, h.GAIN)           # h.GAIN = 0.5 at 1.5B
              a_i = recollection._greedy(raw_cortex, st, q)                 # birth cortex, adapters off, 12 tokens
              A_i = read_rows("User: " + a_i + "\n\n")                      # layer 8, adapters off (cue form)
back(i):      inf = decide(S, full, created, all_idx, A_i, a_i)[1]; return inf["argmax"]
fixed(i):     back(i) == i
T = top-5 by s (G is inside T; if |G| > 5, T = top 8)
P = [i in G, lived, fixed(i)]
if P: return max(P, key=(created, s))            # rule D over verified candidates
cur, seen = j, {j}
for hop in range(3):                              # big-loop hop, must stay inside T
    k = back(cur); if k in seen or k not in T: break
    seen.add(k); if fixed(k): return k; cur = k
return j                                          # nothing verifies: production winner (counted, report-only)
```

- **Brain-native.** The answer is generated by the cortex, read by the cortex and matched with the hippocampal
  arithmetic. There are no word lists and no templates.
- **Declared scaffold.** The schedule (M = 5, H = 3, "newest verified") is host prefrontal control. It must be declared
  in `brain/SCAFFOLDS.md` before any `Brain()` switch.

### 5.2 Offline EXPLORE plan
**Data.**
- The 126 distinct LL-R rows (406 seed rows) from L-dev-03/04/05, using the `classify.replay` / `wn_offline.near_set`
  machinery.
- rbench `_lw_{s42,s43,s44,s100,s101,s102,ss1_s42,ss1_s102}` trunks, 184 cues.
- No held-out data is touched until a pass.

**Bars file first.** Write `_scratch_wr/WR_BARS.md` and commit it **before any read for scoring**. It holds every bar and
falsifier below, copied verbatim, plus the git sha.

**Stage 0a: premise. CPU only, about 10 CPU-minutes. Runs once weights may be loaded on CPU.**
- Rebuild `trunc9-1.5b.pth` through `_scratch_wn/reader.py` (CPU, `tools/cpusim.sh 6`).
- For each fired row, read `A = rows("User: " + recorded reply + "\n\n")`.
- Compute `back(j)` over the whole store with `RC.decide`, and set `F = back(j) == j`.
- **Pass to 0b only if both hold:**
  - P(F | good winner) − P(F | wrong winner) ≥ 0.25 on the 125 fired distinct rows;
  - `back(j) != j` on ≥ 40% of the wrong rows where rule D moved off `b`.
- **Otherwise STOP.** The layer-8 answer does not carry its source's identity, and RR is NULL as a method.
- Caveat: this uses the recorded reply, not `a_i`, so it is a proxy.

**Stage 0b: GPU generation only, then CPU scoring.**
- `wr_gen.py` is read-only and works on disk copies of the trunks. For every candidate in T on every fired row, it
  generates `a_i` greedily at **gain 0.5**, then writes the layer-8 rows of `"User: a_i\n\n"` into
  `_scratch_wn/cache/rows`, using the reader's sha1 key.
- Volume: 125 × 5 LL-R answers (one trunk per life and checkpoint; winners are identical across seeds) plus 184 × 5
  rbench answers, about 1550 in all.
- Run via `tools/gpu_queue.sh`, under `tools/memcap.sh 16`, after the running life. About 15 GPU-minutes; hard cap 30.
- Then run `wr_offline.py` with `WG_CACHE_ONLY=1` on CPU:
  - the RR arm;
  - controls: production, argmax, and **random-veto** (each G candidate vetoed at RR's measured veto rate, 1000 draws);
  - rbench scored with `B.S1Space` and `B.metrics`.
- Report-only arm: `a_i` generated with the slept adapters at 0.5, as on the live path, if the trunk holds them.

**Bars (B0 to B7)**

| bar | requirement |
|---|---|
| B0 parity | production reproduced 406/406 (WN replay); rbench production equals the saved choices on 8/8; greedy regeneration byte-identical on 10 rows; GPU vs CPU reads cos ≥ 0.99999 on 20 texts; uncached reads 0 in scoring |
| B1 | RR good ≥ 60 of 126 distinct rows. This must beat argmax's 58, not only production's 48. |
| B2 | unique-probe net ≥ +5.0; every life ≥ 0; at least 2 lives > 0 |
| B3 | superseded picks ≤ 9 of 406; update-last ≥ 7 of 82 |
| **B3b (graft)** | on rbench update cues, "old verifies and new does not" on ≤ 3 of 48; on LL-R update probes, RR picks the old telling on no more rows than production does |
| B4 rbench | U-NEW ≥ 44/48; TOP1 ≥ .95; OLD-ERR ≤ 1; SIB-ERR ≤ .05; NEVER_FETCH unchanged |
| B5 | abstentions identical (406/406, 184/184); "What's your name?" is still won by a permanent episode |
| B6 mechanism | at least 60% of moves are wrong to good; **RR beats random-veto by ≥ 4 distinct good rows (graft)** |
| B7 behaviour (needed for any claim) | the RR winner's own greedy answer holds the value key on at least 8 more distinct rows than the production winner's greedy answer |

**Falsifiers.** If any fires, RR is NULL for this method.
- **F1:** Stage 0a fails.
- **F2 parrot:** at least 70% of G's candidates are fixed points. RR then collapses to rule D.
- **F3 echo:** back = b for at least 85% of candidates. RR then collapses to argmax.
- **F4:** U-NEW < 44.
- **F5:** the gain sits in ≤ 3 probes (the WG `p_u02` artifact pattern).
- **F6:** random-veto reaches RR's good count within 3 rows.

**Report-only (no bars):**
- "nothing verifies" rate, split by good and wrong production winner (the G4 diagnostic);
- veto rate;
- hop use;
- per-class recovery against the forecast table in Proposal 1 (b 18 → about 11, inside G 11 → about 3, rank 2-5 15 →
  about 3, below rank 5 and never stored 34 → 0).

**After a pass.**
1. A fresh-context skeptic (sonnet).
2. Then the 8 queued held-out D lives (ad89782e7), scored by the same frozen `wr_offline.py`. Their store reads run on
   the CPU reader; `a_i` generation costs about 10 GPU-minutes per 4 lives.
3. Only after a held-out pass: a `Brain(recall_verify="rr")` switch, default None, plus a `SCAFFOLDS.md` entry.
   - The live test needs the land-result skill: six seeds, a flag-off arm, and a reply-level lesion.
   - Cost: about 0.5-1.5 s per question on the 3090.

### 5.3 GPU needs
- Stage 0a: none (CPU, weights on CPU).
- Stage 0b: about 15 GPU-minutes, cap 30, memcap 16, queued after the running life.
- Held-out: about 20 GPU-minutes of generation, plus the 8 lives already queued.

## 6. Honest prior
| outcome | probability |
|---|---|
| Stage 0a passes | about 40% |
| All Stage 0b bars pass, in-sample | about 20% |
| Survives held-out and a live six-seed flip | about 8-10% |

**Most likely failures, in order:**
1. F2: good winners fail to verify because of the read wall, so RR collapses to rule D.
2. B3b: the old value verifies and the new one does not.
3. B1 lands at 57-59, roughly argmax's number without argmax's update loss. Even that would be a useful bounded result,
   because it would separate update safety from fetch accuracy.

**What a pass would and would not show.**
- RR is one choice per turn. A pass raises cued recall and, at most, the reply read (B7).
- It does nothing for uncued use (G1). The owner's "not glorified RAG" point still stands, and this round does not
  answer it.
- All numbers are in-sample on 3 reused dev lives. A pass is a candidate for held-out testing, not a result.

## Sources
- Record: `_scratch_wn/WN_DIAG.md`, `_scratch_wn/OFFLINE_RESULT.md`, `_scratch_wg/RESULT.md`, `_scratch_rp/TOPK.md`,
  `_scratch_rp/DESIGN.md`, `brain/research/2026-12-17-update-wall-research-round.md`.
- External:
  - [Ewe, 2412.18069](https://arxiv.org/html/2412.18069v3)
  - [AMA, 2601.20352](https://arxiv.org/pdf/2601.20352)
  - [Cycle-Consistent Search, 2604.12967](https://arxiv.org/html/2604.12967v1)
  - [BoolQuestions, 2411.12235](https://arxiv.org/pdf/2411.12235)
  - [CoV-RAG, 2410.05801](https://arxiv.org/abs/2410.05801)
  - [Schnider 2003, NRN](https://people.uncw.edu/tothj/PSY510/Schnider-Confabulation-NRN-2003.pdf)
  - [Kumaran & McClelland 2012](https://stanford.edu/%7Ejlmcc/papers/KumaranMcC12REMERGE.pdf)
  - All other entries are in `PRIOR_ART.md`. Items tagged [M] are from memory and unverified.

## 7. Skeptic verdict (fresh context, sonnet): REFUTED as written; RR banked, not run (2026-12-31)
- Premise data already on disk (`_scratch_rp/topk.json`: pretrained cortex, candidate delta at gain 0.5, greedy 12 tokens,
  top-10, 39 questions): a candidate's own answer shares a non-question content word with its own episode on 3/24 gold vs
  26/366 other candidates; its best-overlap episode is itself on 3/24 vs 19/366 (lexical stand-in for back()). The top-5
  give ~3.3 distinct answers per 5 candidates. B1 (>= 60/126) needs a verifier with TP >= ~0.7 at FP <= 0.2 (simulated).
- Relatives missed by PRIOR_ART.md: k-reciprocal re-ranking (re-ID), reciprocal-NN dense retrieval (Zerveas et al. EMNLP
  2023), MMI backward-likelihood reranking (Li et al. 2016); in the record, A1 PHL "draft round-trip" rejected on a failed
  precondition and r3 generate-recognise NULL.
- Decision (Claude): RR is not run. Its precondition fails on existing data, the same way A1 PHL's did. Winner wall:
  3 method classes now down (RGR NULL, ERG NULL, RR precondition refuted); the record shows the 1.5B cortex cannot
  discriminate similar episodes by reading them (TOPK, duel read <= chance, B*/QCR, r3, key surgery KILL).
  PARKED at the 01-02 cap; open classes: storage-side separation (CMT-like, needs a falsifiable CPU stage), G4 ask-or-name-both.
