# Entity identity for the assembly tie: record, biology, measured reads, next step (2026-12-20)

All paths are relative to `/home/dant123/Projects/sim/_scratch/wt-mixday/`.

This round follows `2026-12-20-dg-separation-design.md`, whose refuter section killed the lure gate as a sibling guard.

**Scope of the work**
- CPU only, birth base, adapters off, RWKV-7 G1 1.5B cortex, one process at a time; `mem_ok 12` passed before each load.
- No GPU, no new lives.
- Nothing under `_scratch_cf/test3u/` or `brain/eval/life_weekly_bank_test3u.py` was read.
- The read scripts and outputs are in `_scratch_cf/ent/` (scratch, not committed):
  - `dump.py` -> `feat.pt`: all-layer rows and surprise for 80 tellings;
  - `pairs.py`: the scored pair sets;
  - `rowreads.py`, `coref.py` + `corefreads.py`, `slotfill.py` + `slotreads.py`, `oracle.py`;
  - `summary.json`: all 363 configurations.

**The problem.** `brain/assembly_tie.py` links two lived tellings as "the same slot, the newer wins".
- That is right for corrected facts (CONFIRM PASS, `2026-12-19-asm-confirm-prereg.md`).
- It is wrong for sibling tellings: the housemate question got stepbrother Lazlo.
- The chooser reads the layer-8, frame-centred, salience-pooled rows, and those rows encode category and frame, not entity (sister~cousin 0.77, cat~dog 0.75).

**Bottom line**
- **No read of the frozen cortex separates update pairs from sibling pairs on both banks with the same constants.** Across 363 configurations, the best minimum AUC over DEV and TEST2 is 0.68.
- **Prerequisite verdict.** The missing piece is an experience-built entity/slot identity code. The frozen 1.5B does not provide one at any layer read. A failure of frozen-cortex reads is therefore expected, and it is a verdict on the methods, not on the capability.
- **What may still work.** A narrower guard (block siblings, accept reworded updates as safe misses) has one untested, brain-native read: lifetime-familiarity-weighted distinctive re-mention. Its Step 0 is in section 6, with bars on the class contrast within each frame.

## 1. What the record says

The record check was `tools/before_you_build.sh` with "entity identity binding hippocampus sibling interference" and "pattern separation of similar episodes". `docs/RETRACTED.md` retracts none of the hits. The relevant ones:

**`2026-12-17-entity-key-design-round.md` §10 (C3 read)**
- The read: `k_in` at the entity token itself, layer 4, adapters on, a 128-unit k=4 code.
- s42: OWN 0.725, CAP 0.10, WIN 0.87, FALSE 0.04, which passes every A rule.
- s43: OWN 0.675, CAP 0.375, WIN 0.70, which just misses.
- That doc's own summary: "The entity is distinct where it is spoken and is lost by the value token."

**`brain/experiments/results/eix_s0/eix_s0.md`** (token-level episode index, layers 4-6, adapters off)
- SIB-ERR is 0-0.083, against today's 0.083-0.33.
- It fails on reworded cues (0.375-0.5) and on FALSE.
- Its usage weight was not what did the work (E4_ex failed).

**`2026-12-20-dg-separation-design.md`: killed on the layer-8 episode rows**
- PCA and ZCA removal.
- DG expansion + k-WTA (monotone in overlap).
- Pair asymmetry and the value-row match.
- Prediction-error comparators.
- Surprise-weighted tokens.
- The lexical lure gate, which turned out to be a perfect template detector with zero update-vs-sibling discrimination at a fixed frame.

**Structure of the dev store** (`_scratch_cf/s0/asm0b_dev_reads.json`, 14 lived episodes)
- Updates share the slot ("I drive / live in / work as") and often re-mention the old value ("I sold the Volvo").
- Siblings share the attribute frame ("is called", "'s name is") but substitute the subject.
- So "entity" here means the A of A-B/A-C versus A-B/C-D paired-associate interference.
- In a 14-episode store, frame tokens are pair-private, so rarity within the store cannot discount them.

**Taken together.** The cortex carries entity identity only at the token where the entity is spoken, at early layers. By layer 8, and at the pooled or value rows, it has collapsed to category plus frame.

## 2. What biology says

**Two streams, conjoined.** Perirhinal cortex and LEC carry item identity ("what"); MEC and parahippocampal cortex carry context. The hippocampus binds the two (Eichenbaum, Yonelinas & Ranganath 2007; Knierim, Neunuebel & Deshmukh 2014; CAT D.02).
- Object-lure discrimination depends on LEC/perirhinal, spatial lures on MEC (Reagh & Yassa 2014; Reagh et al. 2018).
- Perirhinal cortex resolves objects that share most features through conjunctive item codes (Bussey & Saksida; Barense 2007).
- **The tie's failure, mapped:** a sibling telling is an object lure (same context, substituted item), and our chooser reads only the context stream.

**Remapping** (CAT D.17; Leutgeb 2005/2007)
- Same context with a different item gives rate remapping, i.e. a distinct trace.
- Same item with a changed attribute gives completion plus update.

**Concept cells** (Quian Quiroga 2005; Rey 2020)
- They are sparse, invariant to format, and specific to one person or thing.
- They acquire a new association after a single pairing (Ison, Quian Quiroga & Fried 2015).
- This is the "which entity" code, and experience builds it; it is not given.

**Indexing theory** (Teyler & DiScenna 1986; Teyler & Rudy 2007). The hippocampus indexes conjunctions of item patterns held in neocortex.

**Perirhinal familiarity and repetition suppression** (Xiang & Brown 1998; Brown & Aggleton 2001). Items met often over a lifetime respond weakly. This is the brain-native way to discount frame items without a word list.

**Schema and slot cardinality** (Tse et al. 2007; van Kesteren et al. 2012). Prior knowledge decides whether a new fact is assimilated into an existing schema or stored next to it. Knowing that a person has one home and one job at a time, but many relatives and pets, is schema knowledge. It is what licenses "newer wins" for the first kind of relation and forbids it for the second.

**Allocation caveat** (Cai et al. 2016; Rashid 2016). Co-allocation links memories made close in time. Same-day siblings are exactly that, so any allocation scheme must be gated by item identity.

## 3. Measured: 363 read configurations (report-only)

**Pair sets.** Update pairs are the bank's old -> new tellings (car, job, city). Sibling pairs are two stored tellings in one store that share a category but name different entities:
- pet/pet and person/person;
- Volvo or Fiat vs Vespa;
- admin or beekeeper vs "nephew works as a baker".

Categories are hand labels, used only for scoring.

| bank | update pairs | sibling pairs | of which the tie actually linked | AUC step |
|---|---|---|---|---|
| DEV | 3 | 9 | 3 | about 0.04 |
| TEST2 | 3 | 20 | 7 | about 0.02 |
| lure (frozen `brain/experiments/results/dg_lure/lure_bank.json`, frame crossed) | 8 | 8 | n/a | |

The lure bank has 4 families in each class, each in the same and the new frame. With only 3 update families per bank, read every number as rough. TEST2 is not held out: it was read in the same passes as DEV.

**AUC** (update > sibling = 1.0; the "linked" columns use only the siblings the tie linked):

| family | configuration | DEV | TEST2 | lure | note |
|---|---|---|---|---|---|
| row at the most surprising token | peak1, centred, L24 | 0.56 | 0.67 | 0.77 | L4: 0.52 / 0.45; L6: 0.52 / 0.53 |
| | peak1, raw, L4 / L6 | 0.52 / 0.52 | 0.20 / 0.25 | 0.61 / 0.55 | the early layers carry no entity code at the peak token |
| surprise-pooled rows | centred, L24 | 0.59 | 0.67 | 0.70 | best row read by min |
| peak lands on the partner's best row | raw, L8 / L12 | 0.41 / 0.30 | 0.05 / 0.00 | 0.53 / 0.61 | inverted |
| end-of-telling row | raw, L2 (L9-L23 the same) | 0.11 | 0.00 | 0.30 | inverted (0.89 flipped): a frame detector |
| cortex coreference (B read before A lowers A's surprise) | peak-2 tokens, larger direction | **0.81** | **0.68** | 0.84 | **best min (0.68)** |
| | peak-3, symmetric | 0.63 | 0.67 | 0.81 | |
| | single most-helped token, larger direction | 0.70 | 0.63 | **1.00** | a value re-mention detector |
| | largest conflict, larger direction | 0.52 | 0.92 | 0.77 | fails DEV |
| | whole telling, symmetric | 0.48 | 0.32 | 0.52 | |
| slot fill (A's peak tokens boosted in B) | anywhere in B, k=2, max | 0.15 | 0.13 | 0.19 | inverted: rare names copy |
| | at B's own peak, log-prob, max | 0.61 | 0.65 | 0.73 | |
| **diagnostic ceiling** (slot token placed by hand; a label, not a read) | L1 / L0 | **1.00 / 1.00** | 0.95 / 0.82 | not run | word identity; breaks on a reworded slot |

**Within-frame AUC on the lure bank (computed here from `corefreads.txt`; 4 vs 4 families per frame)**

| coreference read | within same frame | within new frame | frame AUC (same > new, class pooled) |
|---|---|---|---|
| single most-helped token, larger direction | 1.00 | 1.00 | 0.55 |
| single most-helped token, symmetric | 1.00 | 1.00 | 0.62 |
| peak-2 tokens, larger direction | 0.91 | 0.75 | 0.69 |
| mean per token, symmetric | 0.84 | 0.78 | 0.98 (frame-driven) |
| largest conflict, symmetric | 1.00 | 0.50 | 0.27 |

On the lure bank the single most-helped token separates the classes in both frames and does not track frame. That bank is easy, though: 3 of its 4 new-frame updates repeat the old value (cello, Portuguese, Nokia), and the same-frame updates repeat the slot verb.

**Per-family scores on DEV and TEST2 show why it fails there.**
- The read wins only where the new telling repeats the old value ("sold the Volvo", "dropped the Nokia").
- City updates do not repeat it ("live in" -> "moved to"), and they score 3.7 (DEV) and 2.3 (TEST2).
- Person siblings score higher than city updates: 4.6-4.9 on DEV and 2.3-3.3 on TEST2.
- Which token carries the person-sibling help was not logged. It is likely a shared frame token, and that is the thing Step 0 has to log.

**Mechanics of the failures**
- **Most-surprising token compares different roles.**
  - In update tellings the peak token is usually the slot verb: drive 10.7, live 7.5, bank 16.0.
  - In sibling tellings it is a rare name or species: goldfish 11.4, Cornelius 9.5.
  - So the two rows compare different roles and come back as category.
- **Slot fill is dominated by name copying.** Copying a rare proper name gives a huge boost (Cornelius +11.4, Bramble +11.6), which separates "naming" tellings, not entities.
- **Slot fill at B's own peaks aligns substituted slots but cannot judge them.** It lines up aunt->uncle, optician->dentist, Inverness->Norwich and drive->ride. It cannot tell a new value of the same slot (Norwich for Inverness) from a different slot (uncle for aunt).
- **The hand-placed slot is word identity at layers 0-1.** On TEST2's city pair ("live" vs "moved") it scores 0.59-0.69 against siblings up to 0.64-0.74. From layer 8 on it is at or below chance (0.48-0.59 on DEV at L12-L24) as category takes over.

## 4. Reading against prerequisites (verdict)

**What is missing.** A wording-invariant code for WHICH entity or slot a telling is about. It has to put a synonym of the slot on the same side as the slot ("live in" ~ "moved to" = same slot) and a co-hyponym on the other side ("sister" ~ "cousin" = different slot).

**Why the frozen 1.5B does not supply it.** Every layer we read places both relations on one similarity axis:

| where | what it carries | consequence |
|---|---|---|
| layers 0-2 | word identity | no synonymy, so a reworded slot is lost |
| layers 8-24 | category | synonymy and co-hyponymy look alike |
| the cortex's own in-context coreference | literal value re-mention | fires only when a word repeats |

Two further limits:
- RWKV has no attention, so the cortex cannot point back to the possessor token. The hand-placed ceiling exists only because a label located that token.
- That ceiling is still word identity.

**Biology says this code is built, not read.** Two pieces are absent from `brain/`:
- **Entity units:** concept cells acquired through experience, with one-trial binding of new associations (Ison 2015), widened by repeated co-reference.
- **Slot-cardinality schema:** which relations are single-valued (home, job, car) and which are many-valued (siblings, pets). This is what makes "newer wins" legitimate.

So the failure of frozen-cortex reads is the expected failure of a missing prerequisite. CAT D.12 stays PARTIAL.

**At what scale.** There are two axes.
- **Experience scale.** Concept units widen with each co-reference. Today's lives are 1-3 days, with each entity mentioned once or twice. That is too few re-mentions to build paraphrase coverage for any learned unit.
  - Needed: lives of at least 3 days, with each entity re-mentioned several times by value, by category word and by paraphrase, and with sibling families interleaved on the same days.
- **Cortex scale (untested hypothesis, not a recommendation).** Interpretability work reports in-context entity binding vectors in larger attention transformers (Feng & Steinhardt 2023, LLaMA-family models of several billion parameters). Nothing shows that a 1.5B recurrent cortex has them, and our reads found none.
  - The record has no read on a larger cortex.
  - The cortex is fixed by `brain/ARCHITECTURE.md`, so this stays a note.

**Lever count on sibling separation.** This round's read families are lever 2:
- the lure gate, killed: 1;
- peak-token rows, coreference, slot fill: 2.

The next lever is 3, and it is the one ranked below.

## 5. Ranked next methods

### Rank 1: a lifetime-familiarity-weighted re-mention GUARD (CPU-testable now; the claim is narrower)

**The claim.** This is a safety guard, not the capability. Its job:
- Block sibling links.
- Keep updates that re-mention a distinctive item of the old telling: the old value, or an unfamiliar slot word.
- Accept updates with no re-mention (TEST2 city, the lure bank's "bank" new frame) as safe misses: the tie abstains, and abstaining is the pre-tie behaviour.

**What the read is.** In an existing assembly (a, b), with b the newer telling, the read uses layer-1 rows of the user-turn tokens of both tellings.
- Layer 1 is the layer where the hand-placed ceiling is word identity.
- The rows are the same row arithmetic as `dump.py`, adapters off, birth base.
- Speaker-tag rows are excluded.

The computation, row by row:
1. For each row b_i, let m_i be the maximum over a_j of cos(b_i, a_j).
2. b_i counts as a re-mention when m_i >= κ.
3. Let n_i be the number of lived turns of the whole life (both speakers, probes and replies included) that contain a row within κ of b_i. The count is accumulated online.
4. Each re-mention is weighted by w_i = 1/(1+n_i). This is perirhinal repetition suppression: frame tokens and the brain's own stock replies are familiar, so they weigh almost nothing.
5. R(a, b) = Σ w_i·[m_i >= κ].
6. The guard passes the pair iff R has robust z >= Z0 over all lived pairs of the store. Z0 = 2 and the median/MAD rule are rule D's.
7. The final link is the existing assembly AND the guard.

**Why it could pass where the 363 reads did not**
- It neither compares roles nor reads category. It asks only "did the new telling re-mention something distinctive of the old one".
- The coreference read's single most-helped token is the cortex's own version of this, and it is 1.00 within both frames on the lure bank. It fails on DEV/TEST2 only where person siblings get help from a token that lifetime familiarity should discount.
- That last point is the open question, and the Step 0 answers it.

**How it differs from the killed reads**
- The lure gate counted duplicated rows, and frame rows dominated it. This read discounts frame rows by experience.
- The in-context surprise weighting rewarded rare-in-context frame words (" called" 6.1). Lifetime familiarity is a different count: " called" recurs across the life.

**Honest naming.** Unfamiliarity weighting is IDF by another name, which is known plumbing.
- The novel part is that the counts are the brain's own lived familiarity, and that the result gates a hippocampal supersession link rather than scoring retrieval.
- If the familiarity lesion (w = 1) does as well, the read is plain token overlap and must be called that.

**Named risks (predicted failures, reported in Step 0)**
- A sibling that shares a rare attribute with a different subject ("My nephew works as a baker" / "I work as an admin") links.
- A sibling telling that mentions the anchor entity ("my cousin is the same age as Marguerite") links.
- Near-synonym subjects (flatmate/housemate) may link through a shared subword at layer 1.
- Probing a slot raises the slot word's familiarity, so the guard weakens over a life for frequently asked slots.

### Rank 2: experience-built entity units (CA3 attractor per entity, widened by co-reference)

**What it is.**
- At storage, the unfamiliar item rows from Rank 1 match or recruit sparse concept units.
- Items that occur together in one exchange are bound into one unit, by one-trial association (Ison 2015).
- A later telling that completes to the same unit links to the earlier one, and the newer wins.
- Units widen with every co-reference, so paraphrase coverage grows with use. This is the route to reworded updates, the cell Rank 1 gives up.
- Sleep demotes units of high degree as schema.

**Gating conditions.** Build it only after Rank 1's read passes, since it reuses Rank 1's item stream and weighting. It also needs:
- a second consumer of the units;
- the multi-day co-reference teacher bank described in section 4 (experience scale).

### Rank 3: learned slot cardinality (single-valued vs many-valued relations)

**What it is.** A per-slot statistic learned from lived outcomes: does a newer telling replace the older value in later teacher or user turns, or does it coexist with it?

**Why it ranks third.** It needs lives with corrections on both kinds of slot. That data does not exist yet.

It is listed here because it is the biological licence for "newer wins" (section 2, schema). Without it, even a perfect entity code would link "I also got a second cat" as a supersession.

## 6. Step 0 for Rank 1 (CPU, about 45 min, no lives, no GPU; bars fixed now)

### 0. Freeze before any read

**The bank.** A fresh teacher bank, frozen by sha256 before any read, with its own `_consts.json`. It must be disjoint from:
- the DEV and TEST2 stored texts and probe questions;
- the frozen lure bank;
- test3u's named families (car/job/city/pet/partner/team), by construction. The test3u bank is not read.

**The 12 core families**
- 6 update families and 6 sibling families.
- Each has a first telling and a second telling written in the same frame (template reuse) AND in a new frame (free narrative).
- Two variants per frame, giving 12 pairs per class per frame.
- The teacher writes the second tellings blind to the read. The teacher prompt names only class and frame, never re-mention, rows or familiarity.
- So whether a telling re-mentions anything is MEASURED and reported per cell. It is not designed in.

**3 risk cells (report-only)**
- shared attribute with a different subject (nephew/I);
- a sibling that names the anchor entity;
- near-synonym subjects (flatmate/housemate type).

**Constants**

| constant | value | how it is fixed |
|---|---|---|
| layer | 1 | fixed now |
| Z0 | 2 | fixed now |
| κ | label-free | the 5th percentile of the layer-1 cosine between rows of the SAME token id in DIFFERENT DEV stored texts, rounded down to 0.05; computed on DEV before the bank is read and written into the consts file |

**Stores and familiarity counts**
- The 6 dev c6 stores, with each bank pair inserted alone at seeded slots.
- Familiarity counts come from the CONFIRM asm dev lives' transcripts, all turns and both speakers. Those are the lives the stores came from.
- The 6 seeds share the base model and the bank. **The unit is the family**, not the seed.

### Gates (the guard decision alone, computed on every pair)

The guard is not conditioned on a baseline assembly, so the denominators are fixed. Every bar is a class contrast inside one frame.

| gate | what it measures | bar |
|---|---|---|
| **G1 safety, per frame** | sibling pairs passing the guard, in the same frame and in the new frame, each separately (pooled over 6 stores) | <= 10% in EACH frame, AND no sibling family passes on more than 1/6 stores |
| **G2 class contrast, per frame** | pass rate(update) - pass rate(sibling) in each frame, AND the family-level AUC of R (update > sibling) in each frame | difference >= 0.50 in EACH frame, AND AUC >= 0.85 in EACH frame |
| **G3 lived form** | G1 and G2 recomputed with each telling stored as a lived exchange carrying the store's most common reply (as in 0a), with NO speaker restriction | G1 and G2 still pass. This tests whether familiarity discounts the stock reply; the frozen lure read blocked 96/96 here. |

### Report-only (stated now; not gated)

- **Frame leakage:** for each class, pass(same) - pass(new). This is the 12-20 refuter's check: a read that tracks template reuse shows up here even if G2 passes.
- **Measured re-mention rate per cell,** and the pass rate of no-re-mention updates (expected about 0: the safe-miss cost).
- **Familiarity lesion (w = 1):** if it also passes G1-G3, the verdict names the read as plain token overlap.
- **Comparison arm:** the coreference read's single most-helped token, larger direction, on the same bank.
- **Per pair:** the matched token pair (i, j) with the largest weighted contribution. This is the log that was missing for DEV person siblings.
- **The three risk cells.**
- **The conjoined decision (assembly AND guard) on the DEV d2 fires** (car x4, town s102) and on TEST2's s101 housemate fire. TEST2 is not held out.

### Verdicts

| outcome | verdict |
|---|---|
| G1, G2 and G3 pass | GO to a reply arm on the 12 dev trunks: lw_probe `asm_rem` vs `asm`, same bars as asm 0c, with a new switch value that leaves the default off and byte-identical. The scope is stated: a sibling guard; reworded updates abstain. |
| G1 or G2 fails in either frame | KILL the re-mention guard (lever 3). The section-4 verdict then stands unqualified: no frozen-cortex read; the next work is the experience-scale data for Rank 2. |
| G1 and G2 pass, G3 fails | NARROWED to plain stored tellings. The guard is not used in the living phase. |

**Held-out step (after test3u's own verdict, CPU).** Apply the frozen guard to the logged probe- and living-phase fires of the 12 test3u asm trunks.
- Bars: sibling fires blocked >= 2/3 (when >= 3 exist), and update fires kept >= 60%.
- The update bar is lower than 0a's 80% because no-re-mention updates are expected misses.
- It is reported next to test3u, never instead of it.

## 7. Status

- D.12 stays PARTIAL. No default changes, no code changes.
- The 363-configuration read is report-only and is in scratch.
- This doc's conclusions are a method verdict (frozen-cortex reads) plus a prerequisite statement (experience-built entity units and slot cardinality are absent). They are not a claim that the capability is out of reach.
