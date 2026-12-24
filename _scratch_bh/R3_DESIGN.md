# R3_DESIGN: two fixes for the measured cross-window failure (BH round 3, 2026-12-24)

Status: EXPLORE, seed 42, no prereg. The bars in SPEC.md section 5 are unchanged. Every number below comes from
`results_r3/addr_*.json` or the round-2/3 result JSONs. Hard timebox: the BH problem closes at the end of 12-25 with
KEEP (why, new limit) or KILL (what is banked). This doc replaces the "forced told slot" step at the end of
ADDRESSING.md (section 1 explains why).

Record check: `tools/before_you_build.sh` (logged). Relevant prior records, read at the source:
- `brain/research/2026-12-20-entity-identity-research.md`. The cortex carries entity identity only at the token
  where the entity is spoken, at early layers. By late layers and pooled rows it has collapsed to category plus
  frame. Biology there: LEC/perirhinal "what" stream conjoined with a context stream, and perirhinal repetition
  suppression as the native way to discount frame items.
- `2026-12-20-dg-separation-design.md`. DG expansion + k-WTA, surprise-weighted tokens and lexical lure gates were
  killed on frozen 1.5B layer-8 episode rows. Those reads used the wrong stream (late, pooled). They did not test
  early-layer item codes in a co-trained cortex.
- `brain/SCAFFOLDS.md` row 7: the live brain already uses a fixed reinstatement gain and familiarity bars. Fix 2
  below puts the same shape into the BH read path.

## 1. What the round-3 JSONs say, beyond ADDRESSING.md

| state | beta x onull (NULL bias) | beta x o_told | beta x o_max (best visible slot) | told slot in read set | attention on told slot when in set |
|---|---|---|---|---|---|
| A1 4M | 8.44 x 0.580 = **4.89** | 8.44 x 0.40 = 3.40 | 8.44 x 0.78-0.80 = 6.6-6.7 | 29-31 / 128 | 0.001 |
| A1 8M | 8.94 x 0.727 = **6.50** | about 1.0 | about 5.8-6.2 | 0-2 / 128 | 0.000 |
| A1 16M | 9.30 x 0.824 = **7.67** | 1.6-2.1 | 7.9-8.1 | 3-7 / 128 | 0.000-0.001 |

Two facts follow. Neither depends on the inference-time oracle.
1. **The read learned a sink and kept raising it.** The NULL bias started above the told slot's bias at 4M, before
   any content term. It then rose from 4.9 to 6.5 to 7.7 at 4M, 8M and 16M. The learnable NULL is a route the read
   can take to ignore memory at any position. A4 (Memorizing Transformer) has the same kind of route, its learned
   local/memory gate, and it also sits at 0.016 at g=128. Both trained readers chose "ignore".
2. **Even at 4M the told slot was not the best match.** About 20 visible slots per row outranked it (rank median
   19.5-24), with overlaps of 0.62-0.64 against the told slot's 0.29-0.31 (the soft o is 0.78-0.80 against 0.37-0.40).
   Hit at rank 1 was 0.016-0.047. So the top-8 set always held about 7 wrong values next to the told one, and the
   readout of that set carried almost no answer information (acc when in set 0.138 / 0.000 / 0.033 at g 2/16/128,
   n about 30). "Ignore" was the rational policy. Hypothesis, to be checked in Step 0 (C0 below): the outranking
   slots are frame matches, i.e. other entities' tell and query slots with the same relation frame, plus
   neighbouring slots of the same episode. The key at t-1 encodes "about to say a city" more than "which person".

So the forced-inclusion step from ADDRESSING.md is not worth its 6 minutes. At 4M the slot was already in the set
for 23% of items, and it still got 0.001. Forcing it in removes neither the sink advantage (4.9 vs 3.4 before content)
nor the 7 competitors. It is also a host oracle and not brain-like. It is dropped.

Measured cause, restated as two mechanisms:
- (a) **Frame-dominated addressing.** The told slot is never top-1, and the code drifts to popular units after 4M
  (chance overlap 0.03 -> 0.06-0.07).
- (b) **A learnable ignore route in the read.** Once reads are uninformative, the NULL bias grows and the told-fact
  gradient (proportional to the attention on the slot, 0.001) vanishes.

One fix per mechanism, no more.

## 2. Fix 1 (addressing): item x context conjunctive key, `key=conj` (default `prev`)

**Biology.** The hippocampal index conjoins an item code ("what": LEC/perirhinal, specific to the entity, invariant
to the sentence frame) with a context code ("where/when": MEC/PHC, here the current cortical state). Items met often
over a lifetime are discounted by repetition suppression (Xiang & Brown 1998). DG-style homeostasis stops a few
units from taking every code: intrinsic excitability falls with use. Concept cells: sparse, specific to one person,
and they bind a new association in one pairing.

**Exact change** (`plugins/hctx.py`; every new knob only acts with `key=conj`):
- The code of position p (used as the write key of the value at p+1, and as the read query at p) is the union of
  two disjoint halves of the 32 active units:
  - **context half**, k_c = 16: `topk(R_c . LN(W_q h3[p]))`. This is today's code, with the same learned `W_q`,
    over its own fixed R_c [2048 x 128].
  - **item half**, k_i = 16: `topk(R_i . LN(W_i . e_p))`, with W_i a fixed random [128 x 512] (`wi=frozen`, so it
    cannot drift) and R_i a fixed random [2048 x 128]. Unit ids are offset by 2048, so N = 4096 in all and the two
    halves never collide.
  - **item trace** `e_p = sum_j nu_j LN(h_li[j]) / sum_j nu_j` over j = p-L+1 .. p, with L = 8 (`trace_L`) and
    l_i = 1 (`l_i`, the state after block 0, where the entity is still distinct). In every train frame the name
    pieces sit 1-6 tokens before the key or answer site, so L = 8 covers them (checked against `frames.py`).
  - **repetition suppression** `nu_j = 1 / (1 + n(x_j) / n0)`. n(x) is an EMA count of token id x over the learner's
    own input stream (half-life 1M tokens, updated after each window). n0 = 1 occurrence per 4096-token window.
    It is fixed, local to the input layer and causal. There is no word list and the host makes no name decision.
    The learner keeps the counts, and forks copy them.
- **Homeostatic k-WTA** (`homeo=1`, inside conj): each half selects on `z_n - g . log(a_n / a*)`. a_n is the
  unit's EMA activation rate over written codes, a* = k/N and g = 1.0. The same fixed rule runs at write and read
  with the current a. Stored codes are not re-keyed.
- Read overlap, top-m = 8, age/overlap embeddings, value = h3 at t: all unchanged. Store bytes are unchanged
  (32 int16 per slot).
- Gradient: the context half trains `W_q` through `beta . o` as today. The item half has no learned projection, but
  the states feeding it (blocks 0-1) still get the read gradient through the overlap. So the cortex still learns to
  speak to the store, which keeps the owner's "same language" claim testable.

**Why it addresses (a).** The told slot and the query share the item half (the same two name pieces, with frame
words suppressed) and part of the context half. A same-frame slot of another entity shares only the context half.
A neighbouring slot of the same episode shares only the item half. Only the told slot shares both. Twins share one
piece, so about half of the item half overlaps: that is the near-duplicate separation B4 wants.

**Step 0 (F1-S0, about 4 min GPU, no training)**: script `r3_step0.py`, built from `addressing.py`.
- One main-battery-life pass (32 rows) on `states/r3_A0_s42_8M.pt`. This is the retrofit start, with random W_q.
  The same pass on `r3_A1_s42_8M.pt` checks robustness.
- Hooks compute codes for every position under 6 variants into parallel rings:
  - prev (today);
  - conj with l_i in {0 (token embedding only), 1};
  - nu in {hab, flat};
  - homeo 1;
  - plus conj l_i=1 hab homeo 0.
- Read-outs, per told item at g 2/16/128:
  - set overlap told vs chance;
  - rank, hit@1 and hit@8 (chance 8/16384 = 0.0005);
  - twin-pair margin: o(told slot) - o(twin's slot) at the twin query;
  - **C0 competitor census** on `r3_A1_s42_4M.pt` (old code): for the slots that outrank the told slot, the share
    that are (i) same-relation event slots of other entities, (ii) neighbour slots of the same episode, (iii) wiki.
    The life's event table gives the labels. They are diagnostic only and are never fed to the model.
- Variant choice: the best hit@8 at g=16 on a DEV life (seed + 2000), fixed before reading the main life.
- **Pass (F1 is run only if it passes on the main life, A0-8M state):** hit@8 >= 0.50 AND hit@1 >= 0.25 at g=16
  and g=128, AND twin margin > 0 for >= 70% of pairs. Today's best is hit@8 0.22 / hit@1 0.05 (A1-4M, trained W_q),
  and the retrofit start is 0.00-0.008. If no variant passes, F1 is dead before any training.

## 3. Fix 2 (read gradient): cue-driven reinstatement with a familiarity read-out, `read=reinst` (default `attn`)

**Biology.** Recall is cue-driven ecphory. When the cue completes a CA3 pattern, CA1 -> deep EC reinstates the trace
into cortex. Cortex does not choose to attend to the hippocampus, and it cannot veto a reinstatement. What it
learns is what to do with it. A separate graded familiarity signal (perirhinal, dual process: Yonelinas 2002) says
"I have met this cue" without content. That signal is the native route to "I don't know".

**Exact change** (`plugins/hctx.py`, `_read`, only with `read=reinst`):
- There is **no NULL slot** (no nk, nv or onull) in this path.
- Within the m = 8 retrieved slots: `a_i = softmax_i(Q_r LN(h) . K_r u_i / sqrt(dh) + beta . o_i)`. Content
  selection among the retrieved slots is kept, and nothing can absorb the mass.
- Reinstatement strength `s = sigmoid(kappa . (o_1 - theta))`, with o_1 the best overlap, kappa = 20 fixed, and
  theta fixed from Step 0 (dev life). No gradient flows into theta or kappa. Gradient does flow into o_1 (to W_q).
- `hr = s . O_r(sum_i a_i V_r u_i) . rms(x)` (O_r zero-init as today, so the forward at step 0 equals the plain
  cortex).
- Familiarity read-out: `x += FamEmb[bucket(o_1)]`, with 16 learned buckets and normal(0, 0.02) init, at the read
  layer. This is the cortex's only view of "nothing matched".
- Gradient: when the cue matches, the answer loss reaches O_r, V_r, K_r and Q_r through a mixture that always holds
  retrieved content with weight s. It is never scaled by a learned sink weight (0.001 today). W_q gets gradient
  through beta . o_i and s.

**Why it addresses (b).** The ignore route is gone: the read can no longer get rid of memory at the told query by
growing a bias. It can only shrink O_r for everything, and that costs the wiki benefit the store already gives
(empty +0.117, shuffled +0.250 nats). F2 depends on F1 for its signal: with today's key the top slot is a competitor,
and reinstating it is noise. That dependency is why the 2-arm set below is F1 and F1+F2, not F2 alone.

**Step 0 (F2-S0, inside the same pass, about 2 min extra, no training)**, on A0-8M with the chosen F1 code and on
A1-8M with its own code:
- **familiarity AUROC**: o_1 for told items (g16, g128) vs never-told queries;
- **s split**: median s for told vs never-told, with theta set on the DEV life as the midpoint of the two medians of
  o_1;
- **reinstated-content probe**: a ridge probe (5-fold CV, as in addressing.py) from the fixed mixture
  `sum softmax(8 . o_i) v_i` over the top 8 to the told value. Chance is 0.05. The told slot alone scores 0.37 at A0-8M.
- **Pass:** AUROC >= 0.80 AND mixture probe >= 0.25 AND median s >= 0.5 told / <= 0.2 never-told, on the main life.
  The F1+F2 arms are run only if both F1-S0 and F2-S0 pass. F2 with the old key is run only if F2-S0 passes on the
  old code at A1-8M (not expected: hit@1 there is 0.000).

## 4. Arms (same C1 stream s42, stream_sha 9e425c316dafb81a, same `--ans-w 8 --ans-w-until 1953 --ans-w-ramp 2686 --ans-w-gapmax 1`)

**Retrofit** from `states/r3_A0_s42_8M.pt` (A0 C1 at 8M, recall g0 0.977). Windows 1953 -> 2930 (8M -> 12M: the
ramp plus 1M of the spec mix). Everything trains (`cortex_freeze=0`), with a fresh optimiser and rwarm 50.
Battery at 12M.
| arm | what | ~min |
|---|---|---|
| RA0 | A0 resumed from its own state and optimiser (`--resume`) | 2 |
| RA4 | Memorizing Transformer attached at 8M (`memtrf init=`) | 4 |
| RA3 | BH as is (key prev, read attn): the control for the fixes | 4 |
| RF1 | `key=conj` (variant from F1-S0) | 4 |
| RF12 | `key=conj`, `read=reinst` | 4 |

**Co-trained** from token 0 to 16M, battery at 4/8/16M. Baselines are the round-2 JSONs on the identical stream:
`results_r2/A0_s42.json`, `A4_s42.json` and `A1_s42.json`.
| arm | what | ~min |
|---|---|---|
| CF1 | `key=conj` | 11 |
| CF12 | `key=conj`, `read=reinst` | 11 |

Conditional, only for an arm that meets the signal below: the shuffled-values battery on its end state (`A1-shuf`
path, about 3 min) as the lesion, plus `addressing.py` on it (told-slot weight, rank), about 3 min.

## 5. Decision rules (stated before data; SPEC bars unchanged and reported as written)
- **Recall signal** (an EXPLORE decision rule, not a bar; the same threshold as ADDRESSING.md): recall_acc_16 >= 0.30
  at the arm's last checkpoint, with RA0/A0 <= 0.10 at the same checkpoint, AND the shuffled-values lesion
  <= 0.10 at g=16.
- **Reported per arm:**
  - B1 (co-trained, 16M);
  - B2 (heldout_live vs A0, or vs RA0 for retrofit);
  - B4 vs A4 (co-trained) and vs RA4 (retrofit), exactly as specified;
  - B5;
  - hit@1/hit@8 and s or NULL mass from the battery diagnostics.
  - B3 is not evaluable here: it needs A2/A3 with the fix from the 14.4M state, a later round. Co-trained vs
    retrofit-from-8M is reported as information only.
- **KEEP** (by end of 12-25): any fix arm meets the recall signal. New limit: one more round, s102 plus the full
  Tier 1 with that fix, bars as written, a 2-day cap. No further variants until a B-bar is read on two seeds.
- **KILL**: no arm meets it, or both Step 0s fail (then nothing trains).
  - Banked:
    - the C1 curriculum (in-context binding at 4-8M on 2 seeds);
    - the harness and battery with the token oracle;
    - the A0/A1/A4 16M negatives;
    - the addressing decomposition (ADDRESSING.md plus section 1 here: the sink rising 4.9 -> 6.5 -> 7.7, and frame
      competitors outranking the told slot);
    - the Step-0 numbers for both fixes;
    - the 4M/8M states.
  - Verdict scope: the method (a fixed one-shot store with a learned read at 33.5M / 16M tokens), not the capability.
  - Next method named at the kill: the reinstatement read inside the live brain's own hippocampus (`brain/`), where
    the 1.5B cortex already binds.

## 6. Code and tests (new switches default OFF; flags off = byte-identical)
- `plugins/hctx.py`:
  - kw `key` (prev | conj), `k_i` 16, `l_i` 1, `trace_L` 8, `nu` (hab | flat), `n0` 1, `homeo` 0/1, `homeo_g` 1.0,
    `wi` frozen;
  - kw `read` (attn | reinst), `theta`, `kappa` 20, `fam` 1;
  - habituation counts and unit-rate EMAs live on the learner and are copied by fork;
  - with key=prev and read=attn no new tensor is created, and the RNG draw order is unchanged (R_c = today's R,
    and R_i / W_i are drawn from a separate generator seeded seed*31+11).
- `plugins/memtrf.py`: kw `init` (load the gpt weights of an A0 state). `bh_run.py`: `--resume STATE` (model +
  optimiser + steps; requires `--start-window`).
- `r3_step0.py`: a new file (variant codes, census, familiarity, mixture probe); addressing.py is untouched.
- Tests in `test_bh.py`, under `tools/cpusim.sh`:
  - the existing 20 still pass;
  - flags-off loss and stream equal round 2, bitwise;
  - conj causality: a code at p uses only positions <= p, with prefix positions included;
  - the trace at p is unchanged when tokens > p change;
  - reinst has no NULL parameters in the graph, and O_r.grad is nonzero after a window whose told slot has
    o_1 > theta;
  - habituation counts are deterministic and fork-independent;
  - memtrf init loads the gpt weights equal to the A0 state.
- `brain/SCAFFOLDS.md` rows at build: L, nu/n0, g, theta/kappa as host constants of the BH module, each with the
  native replacement (learned familiarity bar; homeostatic set point from the cortex's own statistics).

## 7. Queue and cost
- Line 1 (`runs/r3_fix_s0_retro.sh`, memcap 10): F1-S0 + F2-S0 (about 6 min). It writes `results_r3/step0.json`
  with pass flags, then runs the retrofit arms whose gates passed (RA0, RA4, RA3 always; RF1 and RF12 if passed).
  About 18 min in total.
- Line 2 (`runs/r3_fix_cotrain.sh`, memcap 10): reads step0.json, then runs CF1 and CF12 if passed. About 22 min.
- Both are inserted right after the running job, under flock on `research/queue/.gpu_queue.lock` (fd 9), via a
  temp file and mv. The 1.5B D1b life lines and the multinight-collapse lines are not killed or reordered.
- Total about 40-50 min of 3090 time. No AWS, no downloads.

## 8. Prerequisites and prior art
- **Prerequisites.**
  - In-context binding at the start point: met (A0 8M g0 0.977).
  - Entity identity present at the token where it is spoken, at early layers: per the 12-20 record. F1-S0 measures
    it directly here.
  - Expected to fail if F1-S0 shows hit@8 below 0.5 with l_i 0 and 1. That would mean no item code is available at
    this scale without a learned entity stream, the missing prerequisite named on 12-20.
- **Prior art.** Everything here is plumbing; the only admissible novelty stays behavioural (B3-B5 vs A4, SPEC 0.2).
  - Taken parts:
    - conjunctive item/context code: the temporal context model (Howard & Kahana 2002);
    - usage-homeostatic k-WTA: HTM spatial-pooler boosting;
    - FlyHash expansion;
    - a fixed match kernel: kNN-LM, though in output space.
  - Not in the prior-art map and to be searched before any write-up:
    - EM-LLM (Fountas et al. 2024): surprise-segmented events with kNN retrieval in a frozen LLM;
    - TRIME (Zhong et al. 2022): retrieval trained with next-token-matched positives.
    - TRIME is the reason a "hindsight" address rule (pull the query code toward slots whose value is the observed
      answer) was not chosen: that would be a redo.
- **Host decision:** none. No host label reaches the model. Event-table labels are used only in the Step-0
  diagnostics and the battery scoring.
