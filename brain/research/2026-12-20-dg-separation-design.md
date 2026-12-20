# DG separation for the assembly tie: design (2026-12-20, Track B; read-only CPU work, no GPU, no new lives)

All paths are relative to `/home/dant123/Projects/sim/_scratch/wt-mixday/`. Every number is a CPU read of data that
already existed:
- the asm0b reads (`_scratch_cf/s0/asm0b_{dev,test2}_reads.json`): 12 trunks per split, i.e. 6 distinct stores per
  split, because the two sleep-seed trunks of a life have identical stores and reads;
- the layer-8 rows of every stored text and probe cue, re-read on CPU (`_scratch_cf/dg/read_rows.py`), birth base, adapters off.
  - Parity with the reads JSONs: trace matrix |dM| <= 3.6e-7, cue scores |ds| <= 2.4e-7, identical assembly sets on all 24 trunks.

Bank labels (update rows' `src` / `old`) were used ONLY to score. The scripts are in `_scratch_cf/dg/` (scratch, not
committed). The record check (`tools/before_you_build.sh "pattern separation dentate gyrus"`) returned:
- `research/biology/dg-ca3-sparse-index.md` (expansion + k-WTA; Kandel: "pattern separation results from the divergence");
- the 2026-08-19 replay DG-separator GO (toy LIF, input Jaccard 0.60, false recall halved, not removed);
- PREREQUISITES D.12, which lists "separation of near-duplicate episodes / confusable facts" as missing in brain/;
- the 12-17 update-wall round, where three detectors (L1, OQR, APE) were killed with "DG separation missing" named.

**Disclosure.** Test2 is not held out for anything in this doc.
- Test2's pair-level reads were printed in the same passes as dev's.
- Test2 was already read at asm Step 0b and at CONFIRM.
- The constants below are round values in the dev gap, fixed in this commit.
- The held-out reads are the two Step 0s (section 5). They use a fresh teacher bank and, after its own verdict, the test3u lives.
- Nothing here reads the test3u bank.

## 1. What the tie actually links (the problem in numbers)

`assembly_tie.pair_table` builds a link between two lived episodes when two things hold: they are mutual nearest neighbours under the store's own trace-to-trace completion (layer-8 rows, frame-centred, salience-pooled max-cosine), and the pair's robust z is >= 2.

Over the 12 distinct stores this gives:
- **Update pairs:** 36 trunk-pairs, which are 6 distinct items (car, city and job in each split). All 36 are assemblies, with z 2.11-10.62.
- **Non-update assemblies:** 17 trunk-pairs, which are 10 distinct sibling items. Every one is a sibling: cat/goldfish, cat/dog, sister/cousin, cat/gecko, cat/tortoise, cat/goat, ferret/tortoise, chinchilla/ferret, sister/stepbrother, flatmate/housemate. Their z is 2.44-9.02.
- **Overlap:** the sibling z range covers the update range. Example: s101 test2 has sister/stepbrother at 4.72 and the job update at 2.67. z alone cannot be the guard.

The row-level reason, from a token dump of dev s43:
- In a sibling pair, the schema rows are near-duplicates:
  - "'s" matches at cos 0.91, " name" at 0.97, " is" at 0.96, " called" at 0.97;
  - the topic nouns match at category level: sister~cousin 0.77, cat~dog 0.75.
- In an update pair, the shared slot words sit in a different sentence context, so they match at only 0.75-0.81 (" drive", " live", " in", " work").
- At layer 8 of the 1.5B, "a different entity of the same kind" (sister vs cousin, 0.77) is as close as "the same word in another sentence" (live vs live, 0.75).

The read carries category, not entity identity.

## 2. Reads that do NOT separate update from sibling (measured, killed on this data)

The bars: an update pair stays an assembly, and a sibling assembly is dropped. Counts are over the 6 dev stores (18 update and 8 sibling trunk-pairs).

| read | updates kept | siblings kept | verdict |
|---|---|---|---|
| baseline (asm0b M) | 18/18 | 8/8 | the blindness |
| remove the store's top-4 PCs (shared "frame" subspace) | 18/18 | 8/8 | inert |
| remove the top-16 PCs | 10/18 | 8/8 | loses updates first |
| ZCA whitening, shrinkage 0.1 (DG as decorrelator) | 2/18 | 2/8 | destroys both |
| **DG expansion C->8C + k-WTA 2% on every row, then the same completion** | 18/18 | 8/8 (plus 1 new false link in each of 2 stores) | inert: monotone in overlap |
| unique-evidence completion (a row counts only if it beats every third episode) | MAD 0, z undefined | | degenerate |

Other reads, also measured:
- **DG expansion applied to rule D's cue scoring.** The tie fired on 5 dev lives (car x4, city x1); it fires on 0/5 with the expansion. The paraphrased cues ("Which car do I own?" vs "Volvo") live on moderate similarities, and k-WTA zeroes those.
- **Pair features:**
  - direction asymmetry M[old][new] - M[new][old]: updates -0.10..0.44, siblings -0.09..0.17;
  - the old value row's best match in the new telling: updates 0.51-0.87, siblings 0.32-0.93 (flatmate/housemate 0.925);
  - the DG-coded value-row match.
  - All three overlap.
- **Cortex comparator** (the new telling's NLL gain with the old telling read first) and **displacement** (the old remainder's NLL after the newer vs after control interveners, max over cut points). On dev: car +2.12, city +0.67, job +0.17; siblings +0.53, +0.86, +0.08. They overlap.
- **Surprise-weighted shared items** (token identity weighted by the birth cortex's NLL). Siblings share more surprise mass (" My" 6.0, " called" 6.1) than updates. Killed.
- **Cue lands on shared rows** (does the cue's salient row land on rows the pair shares?):
  - dev fires 0.64-0.79, non-assembly abstentions 0.26-0.49;
  - but the s101 housemate fire scores 0.728: 'mate' lands on 'ther' of stepbrother, and that row is shared at 0.71.
  - Killed.

**Reading against prerequisites.** Isotropic DG separation is a monotone transform of input overlap. It separates siblings and updates by the same amount, and siblings have MORE input overlap. So it cannot be the tie's guard on its own: on the tie's link it is a verdict on that method, not on D.12. What D.12 needs here is non-monotone. Biologically this is lure discrimination: DG/CA3 orthogonalise a near-duplicate with a substituted item (same scene, other object), while a re-encounter of the same item in a new context completes to the old trace (Leutgeb et al. 2007; Yassa & Stark 2011, mnemonic similarity). A sibling telling is a lure, the same schema with the topic swapped. An update re-tells the same slot in new words.

## 3. The read that splits them: the lure score (row duplication)

lure(a, b) is the share of a telling's rows (speaker-tag rows 'User' and ':' excluded) that are near-duplicates (cos >= TAU) of some row of the partner, taking the larger of the two directions. That is the shorter telling's duplicated share. The rows are the store's own frame-centred layer-8 rows: no words, no grammar, no labels.

| TAU 0.90 | distinct items | lure range |
|---|---|---|
| dev updates (car, city, job) | 3 | 0.00, 0.00, 0.12 |
| dev siblings | 3 | 0.43, 0.56, 0.57 |
| test2 updates | 3 | 0.00, 0.00, 0.14 |
| test2 siblings | 7 | 0.40-0.60 (flatmate/housemate 0.60, sister/stepbrother 0.50) |

- TAU 0.85 also splits (updates <= 0.38, siblings >= 0.43, a narrow gap). TAU 0.95 splits too (updates <= 0.14, siblings >= 0.29).
- A DG-coded version also splits: rows coded by a fixed expansion C->8C (seed 0) with k-WTA 2%, a row duplicated when its code overlaps a partner row's at >= 0.7. Updates score 0.00-0.25, siblings 0.40-0.70. The gap is narrower.

**Question level (the tie's d2 rule, one trunk per store), gate = d2 AND lure(G) < LAM, TAU 0.9, LAM 0.25:**
- dev: d2 fires 5 (5 winner = src, 0 on untold rows). The gate keeps 5/5.
- test2: d2 fires 6 (5 job updates and the s101 housemate fire). The gate keeps the 5 updates and blocks the housemate (sister/stepbrother lure 0.50).

**The confound, stated now.** The bank writes updates as narrative re-tellings and siblings in the update's template. The split may be phrasing as much as mechanism. Two cases will fail:
- A same-frame update ("My cat is called Pip now") reads as a lure. It is blocked: a safe miss, back to abstention.
- A different-frame sibling ("I also have a stepbrother, Lazlo") reads as a link. The sibling fire survives.

The Step 0 bank crosses frame by class for exactly this reason.

## 4. Two designs, ranked

### Design 1 (PICK): lure-gated assembly link (non-monotone DG separation on the night's pair table)
- **What changes.** In `brain/assembly_tie.py`, `pair_table` also computes lure(a, b) for every lived pair, from the rows `trace_matrix` already centres (no new forward). An assembly becomes mnn AND z >= Z0 AND lure < LAM.
  - The value is stored in the night table (`pack` gains a lure column; NIGHT_VERSION 2). The lazy build computes the same value.
  - It is a new switch value, `recall_assembly_tie="lure"`. The current True / "asm" is byte-identical and default off.
- **Constants**, fixed in this commit from dev's gap: TAU = 0.90, LAM = 0.25. Both are host constants of a declared read, so they get a SCAFFOLDS.md row. No other constant.
- **Biology.** The decision is DG/CA3 lure discrimination: a near-duplicate schema with a substituted item is separated (not linked), and only a completion NOT explained by schema duplication is linked. It is a separation READ, not yet a separated store; D.12 stays PARTIAL.
- **Cost.** Per night, O(lived pairs x rows^2) cosines on rows already in memory: milliseconds at E <= 40.
- **Closes.** Skeptic item (b) for the bank's phrasing class. It does not touch (a) or (c), which belong to the test3u prereg running in parallel.
- **Known risk.** Lived-format episodes ("User: ...\n\nAssistant: ...") contain the brain's own reply, whose stock phrasing may duplicate across episodes. That would inflate lure and block living-phase links. Step 0 reports it.

**Step 0 (CPU only, about 30 min, no lives).** It has two parts, with bars fixed now.
- **0a, fresh lure bank** (teacher-written, frozen by sha256 before any read; disjoint from DEV/TEST2/test3u keys and values).
  - The bank has 8 families. 4 are update families (old telling -> superseding telling) and 4 are sibling families (anchor telling -> a different entity of a related kind). Each family is written in BOTH frames:
    - same-frame: the second telling reuses the first one's template;
    - new-frame: the second telling is free narrative.
  - Each pair is inserted alone into each of the 6 dev c6 stores (the store's own lived texts + the 2 tellings, in a seeded order), and its pair table is read with the gate.
  - Gates (pooled over 6 seeds; "assembly" = baseline mnn and z >= 2):
    - **G1 (safety):** same-frame sibling assemblies blocked (lure >= LAM) >= 90%, AND every same-frame sibling family blocked on >= 5/6 seeds.
    - **G2 (keep):** new-frame update assemblies kept (lure < LAM) >= 80%.
    - **G3 (no collateral):** the dev reads' existing d2 fires are kept 5/5 (already 5/5 above; re-checked on the committed code).
  - Reported, not gated: same-frame updates blocked (the safe-miss cost); new-frame siblings passed (the residual risk; expected high); the lure distribution in the lived exchange format (each pair stored as a lived exchange with the store's most common reply prefix).
  - Verdicts:
    - G1 and G2 pass: GO to a reply arm on the 12 dev trunks (lw_probe `asm_lure` vs `asm`, same bars as asm 0c).
    - G1 fails: STOP the lure read (row duplication does not detect lures off this bank). That is a verdict on this read, not on D.12.
    - G2 fails alone: NARROWED to "safe but nearly inert".
- **0b (held-out, after test3u's own verdict, CPU).** On the 12 test3u asm trunks, apply the frozen gate to every logged probe- and living-phase fire. Bars:
  - fires on sibling rows blocked >= 2/3 (when >= 3 exist);
  - update fires kept >= 80%.
  - It is reported next to test3u, never instead of it, and it does not change test3u's verdict.

### Design 2: a DG code module, with the lure read on its codes (the shared-substrate version)
- **What changes.** A `brain/dentate.py` module: a fixed random expansion C -> 8C (seed 0) with k-WTA 2% per row, applied at store time to each episode's frame-free rows and kept as sparse indices on the Episode (about 330 ints per row).
  - The tie's lure read uses code overlap >= 0.7 instead of the cos threshold.
  - The same codes are the substrate for the later D.12 uses: the sparse index (`dg-ca3-sparse-index`), and forgetting by code-overlap interference.
- **Why second:**
  - The same split, but a narrower gap on existing data (updates <= 0.25 vs siblings >= 0.40, against design 1's <= 0.14 vs >= 0.40);
  - four more constants (expansion, k, seed, overlap);
  - a stored per-episode artefact;
  - no measured advantage today.
  - Build it when a second consumer of the codes exists.
- **Forgetting note (measured).** The naive supersession action, where each gated link's older member leaves rule D's candidates, is harmful on dev:
  - update rows choosing src fell 29 -> 27/36;
  - 20 non-update choices changed, including 4 new never-told name intrusions ("What is my mother's name?" -> sister).
  - Removing candidates moves rule D's median/MAD.
  - Separately, masking the duplicated schema rows out of both members' stored keys (a "separated store") left the never/dup lived picks unchanged (29 -> 29/36) and churned 19 choices.
  - So forgetting must not edit the candidate set or the keys wholesale.

**Step 0 (CPU, about 20 min).**
- The same frozen lure bank and stores as design 1's 0a, and the same G1/G2 bars, read with the code overlap.
- Plus **G4 (parity with design 1):** the gate decision agrees with design 1's on >= 95% of the bank's assemblies.
- G1-G4 pass: build the module, with design 1's switch reading it.
- G4 fails while G1/G2 pass: report both; the switch keeps design 1's read.

## 5. Pick and next step

The pick is **Design 1**, the lure-gated link, at TAU 0.90 and LAM 0.25.

Its Step 0a needs only a teacher-written 8-family x 2-frame lure bank, frozen first, and a CPU pair-table read on the 6 dev stores. G1 (same-frame siblings blocked >= 90%, every family on >= 5/6 seeds) and G2 (new-frame updates kept >= 80%) decide it.

Expected failure, stated now: new-frame siblings will pass the gate. Row duplication sees schema, not entity identity. That residual needs an entity-level read, either the cortex's own knowledge of who a telling is about, or a learned DG. It is named here so that a 0a pass is not read as "siblings solved".

## RESULT 2026-12-20: Design 1 Step 0a = GO to the `asm_lure` reply arm (plain stored tellings only; lived-exchange form not covered)

Artifacts: `brain/experiments/results/dg_lure/` (bank, sha256, constants, result JSON with a `tools.verdict` block,
scripts). CPU only, birth base, adapters off; trunks untouched (the 6 dev stores are in-memory copies of the asm0b dev reads,
one trunk per store: `_lw4_on_ss{s}_s{s}`).

**Freeze.** `lure_bank.json` (teacher-written, 4 update + 4 sibling families, each with a same-frame and a new-frame second
telling) sha256 `4ba00bbc...9781d`, frozen 2026-12-20T04:04:10-05:00, before any read. `lure_consts.json` (TAU 0.90,
LAM 0.25, Z0 2.0, the bars) written at the same time. Families: update = instrument (cello -> trumpet), language
(Portuguese -> Japanese), bank (Barclays -> Nationwide), phone (Nokia -> Motorola); sibling = aunt/uncle,
dentist/optician, laptop/tablet, boat/caravan. Disjoint from every DEV/TEST2 stored text and probe question (string
check). Disjoint from test3u's named families (car/job/city/pet/partner/team) by construction; the test3u bank was not read.

**Parity.** The committed `assembly_tie.trace_matrix` on the 6 dev stores (zero mu) matches the reads' M to <= 3.0e-7.
The bank rows were read with `read_rows.py`'s arithmetic (re-read parity with `rows_dev.pt`: 0.0).

**Gates** (pooled over 6 seeds, plain stored form `User: ...`, each pair inserted alone at seeded slots):

| gate | measured | bar | |
|---|---|---|---|
| G1 same-frame sibling assemblies blocked | 18/18 (1.00) | >= 0.90 | PASS |
| G1 per family, seeds with no gated link | aunt/uncle 6/6, boat/caravan 6/6, dentist/optician 6/6, laptop/tablet 6/6 | >= 5/6 | PASS |
| G2 new-frame update assemblies kept | 18/18 (1.00) | >= 0.80 | PASS |
| G3 dev d2 fires kept (committed code) | 5/5 (car x4 lure 0.125; town s102 0.00) | 5/5 | PASS |

- Lure values by family (identical or near-identical across the 6 seeds).
  - Same-frame siblings: boat/caravan 0.44, dentist/optician 0.36-0.45, laptop/tablet 0.50.
  - New-frame updates: bank 0.00, language 0.00, instrument 0.14.
- **The G2 margin is thin.**
  - The phone update was never an assembly: on 6/6 seeds the new telling's nearest neighbour is another store episode, not the old telling, so the pair is not mutual NN.
  - Its lure is 0.29, which is >= LAM. Had it linked, the gate would block it on 6/6 seeds, and G2 would read 18/24 = 0.75, a FAIL.
  - Over all 24 new-frame update pairs, lure < LAM holds for 18/24.
- **G1 aunt/uncle passes without the gate.** It was never an assembly: on 6/6 seeds the uncle's nearest neighbour is the store's own "My sister's name is Marguerite". Its lure is 0.67, so the gate would also have blocked it.
- **Effective n.** The 6 seeds share the base model and the bank rows; only the store context differs. The gate decisions are effectively one per family (4 per cell), not 24 independent draws.

**Report-only**
- **Same-frame updates (the safe-miss cost).** 24/24 are assemblies, and all 24 are blocked (lure 0.57-0.71). An update told in its old template ("I play the trumpet now.") never links under the gate and falls back to abstention, as predicted.
- **New-frame siblings (the residual risk).**
  - 10/24 are assemblies: dentist/optician on 4 seeds, laptop/tablet on 6.
  - All 10 pass the gate (lure 0.00-0.09), as predicted.
  - Aunt/uncle and boat/caravan in the new frame are not assemblies at baseline.
- **Lived-exchange form** (each telling stored as `User: <telling>\n\nAssistant: <reply>`). The reply is the dev life's most common lived-day reply, taken from the CONFIRM asm lives' transcripts, since the c6 stores hold no lived exchanges. The 6 replies:
  - "That's a cute name!" (s42, s102);
  - "That's a nice change." (s43);
  - "I drive a red Volvo." (s44, a stuck reply);
  - "That's a cute name for your cat." (s100; "!" in s101).

  Two findings:
  - **Every one of the 96 lived pairs is a baseline assembly, all four cells included.** The shared reply alone makes the pair mutual NN with z >= 2. So the CURRENT asm read would link every new-frame sibling stored this way.
  - **The frozen lure read blocks 96/96** (lure 0.43-0.90). The reply rows duplicate, and only 'User' ':' are excluded. In this form the gate is a total block: safe, and inert for updates.

  This is the known risk named in section 4, measured: it is real and total. The identical reply on both tellings is the worst case.
- **Post-hoc diagnostic** (not in the doc's plan, not frozen, not gated). Restricting the lure read to the user-turn rows of a lived exchange reproduces the plain-form lures exactly. Its first rows equal the plain telling's rows: the read is causal, |d| < 1e-5. Under that restriction:
  - lived new-frame updates: 18/24 keep their link;
  - same-frame cells: 0 links;
  - new-frame siblings: 24/24 links.

  A speaker restriction is the obvious fix for living-phase episodes. It would need its own frozen check before use.

**Verdict.** G1, G2 and G3 pass, so the verdict is GO to a reply arm on the 12 dev trunks (lw_probe `asm_lure` vs `asm`, same bars as asm 0c). The `tools.verdict` block is GO, with two declared scopes:
- (a) Plain stored tellings only. The dev c6 stores hold no lived exchanges, so the reply arm on those trunks cannot show the lived-form total block. The GO does not cover living-phase episodes (test3u's living-phase re-asks, Step 0b) until the read is restricted to the user turn and checked.
- (b) Row duplication reads schema, not entity identity: new-frame siblings pass.

D.12 stays PARTIAL. No default changes.

## Refuter verdict on Step 0a (2026-12-20 ~05:00): the GO is REFUTED. The lure read is KILLED as a sibling guard
- **The bars passed by construction:**
  - G1 used only same-frame siblings and G2 only new-frame updates.
  - Within a frame, the gate treats updates and siblings identically:
    - same-frame updates are blocked 24/24, the same as same-frame siblings;
    - new-frame siblings are kept 10/10, the same as new-frame updates.
  - It is a perfect detector of template reuse, with zero update-vs-sibling discrimination at a fixed frame.
  - The 0a bars compared only the off-diagonal cells. That is a design flaw in the Step 0, owned here.
- **In the lived-exchange form** (telling plus the brain's reply), the frozen read blocks all 96 pairs, updates included. That form is what the reply arm would see.
- **Verdict on the METHOD** (lexical-overlap lure gating): KILL.
- **Together with the design round's CPU kills** (PCA removal, ZCA, DG expansion + k-WTA, asymmetry, value-row, comparators):
  - every read of the layer-8 episode rows tested so far encodes category and frame, not entity identity;
  - sibling-vs-update separation therefore needs an entity-level signal that these rows do not carry.
- **Prerequisite judgement:** D.12 pattern separation stays PARTIAL. The missing piece is an entity-identity code: which person or thing a telling is about. It is not sparsity. That points to an entity binding read (the value or name tokens), not to a DG-style recoding of the whole-episode row.
- **Lever count on sibling separation:** 1 (lure). Research before a 2nd.
