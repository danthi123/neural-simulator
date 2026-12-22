# Entity-instance barcode: record audit and port options (2026-12-22)

**Status.** Desk audit. No code, no GPU, no runs. Two read passes (an audit and an independent verifier) opened every source cited below. Where the verifier corrected the audit, this doc uses the correction. "UNKNOWN" means the record does not settle it.

**Question.** The old track had an entity-instance "barcode" layer. Should it be ported into `brain/` to give the hippocampus a wording-invariant code for WHICH entity a telling is about? That code is the piece named as missing by `brain/research/2026-12-20-entity-identity-research.md` §4 and by `brain/research/2026-12-22-blocker-record-audit.md` (table rows l.178-186).

**Short answer.** Do not build a barcode module yet.
- The barcode never decided identity itself. The host did.
- In `brain/`, a barcode can only be as good as the identity read that feeds it, and no frozen-cortex read is good enough (12-20 §4).
- Its port shape already exists as the 12-20 doc's Rank 2 ("experience-built entity units"). Rank 2 is gated on Rank 1 and on a co-reference bank that does not exist yet.
- A cheap oracle desk check (§5, Step 0a) can settle in minutes whether ANY entity code, even a perfect one, would make the assembly tie's sibling guard pass.

---

## 1. What the barcode was

**Where it lives**
| item | path / sha |
|---|---|
| de-risk runner (433 lines) | `research/runners/_tier1_entity_instances_derisk.py` |
| module (283 lines, `EntityInstanceLayer`) | `research/runners/entity_instance_layer.py` |
| CI test (9 tests) | `tests/test_entity_instance_layer.py` |
| result | `research/findings/raw/_tier1_entity_instances_derisk.json` (n_seeds 6, n_go 6, D 128, alpha 0.7, wall 2.5 s) |
| finding | `research/findings/2026-06-27-tier1-entity-instances-GO.md` |
| commits | 25487024b (de-risk GO), e83d1c3fd (layer built, wired into console), 46b8ad52c (state "TIER 1 entity-instances GO+verified") |

`docs/RETRACTED.md` has no entry on this layer. The file's "instance" hits (l.27, 28, 34) are unrelated rows.

**What it computes** (`entity_instance_layer.py`)
- An instance token is a phasor blend: z(type#i) = normalize((1-α)·z_type + α·z_barcode_i), with α = 0.7. See `phase_blend` (l.83) and the constants at l.66-69.
- The barcode is a uniform random phase vector, D = 128, seeded `seed + 7000` (`first_chat_console.py` l.1184).
- Overlap rejection redraws the barcode until its phase-cos with every same-type sibling is below 0.12, for up to 40 tries (`_draw_barcode_code`, l.131).
- Facts bind to the token by FHRR bind in an `RFPhasorComposer`.
- "Which X?" is a host loop: it scores by unbind and then by exact string match (`== v`), and abstains on a tie (`which`, l.204-231).
- A pronoun resolves to the most recent referent in a 7-item FIFO "file-card" (`resolve_pronoun` returns `held[-1]`).

**Biology labels, as the record gives them** (finding "The mechanism"; module docstring l.29-33)
| part | label |
|---|---|
| type code | concept cells |
| barcode | hippocampal episodic-index barcode; engram (CAT D.14) |
| overlap rejection | DG pattern separation, neurogenesis (D.12) |
| unbind cleanup | CA3 completion (D.13) |
| file-card | DRT bounded at ~7 |
| WTA | biased competition |

None of these parts was learned. The finding itself calls the barcode "a developmental-random wiring rule" ("Honest scope").

**Test and result**
- The test was a toy numpy run on CPU: 4 types and 9 fillers, D = 128, 2-3 instances per type, seeds 42/43/44/100/101/102. GO on 6/6.
- Gate (a): instance-instance cos was -0.03 to +0.11, against instance-type +0.17 to +0.28. The merge lesion (α = 0) gives identical codes.
- Gate (b): "which boy" resolves, and the binding lesion abstains.
- Gate (c): 0 false accepts.
- The finding says overlap rejection lifted seeds 42 and 102 from 4/6 to 6/6. That figure was not re-run.
- Phases 13 and 14 (kind vs instance) are a separate rule-based router. They are GO on 3 seeds only (`2026-07-01-fluid-conversation-phase13-...-GO.md`, `...phase14-...-GO.md`).

**Where it was wired**
- Only into the research console: `research/runners/first_chat_console.py` imports it at l.98 and builds it at l.1169-1200.
- The only other importer is `_novel_referent_hebbian_fastweight_derisk.py`. Nothing in `webapp/` or `brain/` imports it.
- The console rule mints one instance per distinct (action, object) fact, for a subject with 2 or more distinct facts. The host therefore decides identity, and "the same boy did two things" cannot be represented.

**Host dependencies, as the module docstring states them** ("HONEST SCOPE", l.36-41)
1. It never decides coreference. `allocate()` is called by a host parse or rule, and "same entity" means the same string. "My sister" / "Marguerite" / "her" is outside the mechanism.
2. Pronouns go to the most recent referent.
3. Cleanup is an argmax, and "which" uses exact string equality.
4. It relies on FHRR over fixed random codes. No spiking pool is needed: the de-risk ran with SIM_BACKEND=numpy.

## 2. Sibling mechanisms in the record (correcting the first-pass audit)

| mechanism | record | what it adds | caveat |
|---|---|---|---|
| RUNG6c Hebbian recognize-or-mint | `research/findings/2026-07-13-RUNG6c-...-6seed-GO.md`, commit fdaf6aaab. On re-mention, slot = argmax(W@code) if the max > θ; otherwise mint a new slot with W[slot] += code/‖code‖. 6/6 seeds, 0.000 collisions on held-out novel entities, merge lesion 0.000, no-bind at chance. | The only binder with a content-agnostic decision to recognize or mint. | The barcode is handed in per entity (caveat 2), so "same entity = same code" holds by construction. |
| RUNG6c on spiking synapses | `research/findings/2026-08-11-spiking-hebbian-STP-bind-on-substrate-reproduces-RUNG6c-heldout-1.000-0collisions-6seed-GO.md`. 6-seed GO; storage and retrieval run on real spiking synapses; held-out recovery 1.000, 0 collisions. | Shows the bind is not only numpy. | Slot allocation stays host. The literal-STP arm is a negative. |
| delta-rule fast-weight | `2026-07-17-keystone-2-deltarule-fastweight-bind-RATE-GO.md`. 3-seed numpy GO, recall 1.000 at correlated filler cos 0.76; permuted-role control 0.000. Spiking version: `2026-08-26-gap2-spiking-deltarule-binder-GO-...-6seed.md`. | Role-filler binding on CORRELATED codes. | Never wired (`2026-08-25-gap2-deltarule-binder-production-integration-NOT-WIRED.md`). The new cortex already has an RWKV-7 delta-rule memory (`brain/ARCHITECTURE.md` l.12). |
| bilinear learned binder | `2026-06-11-cortex-learned-binder-systematicity-NEGATIVE-ON-CORRELATED.md`: held-out 0.111 ± 0.079 at cos 0.81, against 1.000 decorrelated. | none | This negative covers this binder only. The delta-rule GO above contradicts generalizing it to all learned binders. |
| slot binder | Production gate GO, scoped to N = 32 of 404 facts (`2026-09-25-slotbinder-production-composer-gate-GO-6seed-n32.md`). Its "self-organizing" claim was retracted by commit 123f74144 (RETRACTION #8): localist integer indices, `grounded_codes` never referenced. | none for identity | The retraction is NOT in `docs/RETRACTED.md`. |
| multi-referent pronouns | `2026-06-17-multireferent-disambiguation-NEGATIVE.md`; then `2026-07-17-gap3-multireferent-research-gate-LARGELY-CLOSED.md` (biased-competition WTA, GO 5/6 strict, opt-in in `MultiTurnAgent`, CI tests); then `2026-07-21-gap3-biased-competition-multireferent-6seed-GO.md`. | Pronoun choice among several held referents. | The 07-21 file's frontmatter says `status: retracted` (l.3) with no reason. It has no row in `docs/RETRACTED.md`. Reason UNKNOWN. |

## 3. What a `brain/` port would read

The barcode adds no information beyond its input. Overlap rejection only spreads codes apart. If the read says two tellings are about different entities, the barcode keeps them apart; if the read confuses them, the barcode inherits the confusion.

The available reads:

| read | what it carries | source |
|---|---|---|
| cortex layers 0-2 | word identity | 12-20 §4 table |
| cortex layers 8-24 | category plus frame (sister~cousin 0.77, cat~dog 0.75) | 12-20 l.20 |
| the entity token itself, at early layers | distinct only where the entity is spoken | 12-20 l.23 |
| peak-surprise token, raw L4/L6 | no entity code: AUC 0.52/0.52 on DEV, 0.20/0.25 on TEST2 | 12-20 l.104 |
| hand-placed slot token at L1 (diagnostic ceiling, a label not a read) | DEV 1.00, TEST2 0.95; lure bank NOT RUN | 12-20 l.115 |
| EIX token-level episode index | STOP-EIX: l* = 6, TOP1 0.6875 < 0.8 bar; FALSE 0.33 (s42) / 0.83 (s43); fails on reworded cues | `brain/experiments/results/eix_s0/eix_s0.md`, commit 955ec84e9 |
| DG expansion plus k-WTA | inert, because the code is monotone in input overlap | `brain/dg_separation.py` header ("Expected-fail") |

The 12-20 doc's conclusion stands: the code is built from experience, not read off a frozen cortex (§4 "Biology says this code is built, not read"). Two pieces are absent: entity units widened by co-reference, and a slot-cardinality schema.

**What the existing banks can test.**
- In the stored DEV and TEST2 episodes, each entity appears in one telling per store: Marguerite, the sister, the cousin and Pixel once each. Volvo recurs only inside its update pair.
- No telling contains "she" or "her" (string scan of `_scratch_cf/s0/asm0b_{dev,test2}_reads.json`).
- So no existing bank can test what a barcode uniquely adds: identity carried across rewordings and pronouns over 3 or more mentions.
- On two-telling pairs, recognize-or-mint reduces to pairwise re-mention.

## 4. Port design options

| option | shape | verdict |
|---|---|---|
| P0: old layer as-is | host allocates instances, random phasor barcode, FHRR facts | Reject. Identity is a host decision, so under the CLAUDE.md rule it would be an undeclared scaffold. FHRR adds nothing to the RWKV state. |
| P1: recognize-or-mint units (RUNG6c rule) on familiarity-weighted L1 rows of unfamiliar tokens | Match an existing unit above a label-free κ (12-20 §6 constants), otherwise mint a sparse unit. Store a few unit ids per `Episode`, which has no entity field today (`brain/hippocampus.py` l.19-31). | This is the storage step of 12-20 Rank 2. It is the only option that adds something, and only once mentions repeat. |
| P2: P1 plus co-mention binding | Bind all distinctive tokens of one telling to the active unit in one shot, so that "My sister's name is Marguerite" puts both rows on one unit (Ison 2015, 12-20 §4). | This is how a unit would gain paraphrase coverage. It needs a co-reference chain bank to test. |
| P3: hippocampal key | The assembly tie needs a shared unit (AND with the existing mutual-NN, z ≥ Z0 link, `brain/assembly_tie.py`); recall adds unit overlap to S0 key competition. | Consumer side of P1/P2. `brain/SCAFFOLDS.md` l.107-108 already names "DG pattern separation keeping sibling facts apart" as the target. |

Two host decisions would have to be declared in `brain/SCAFFOLDS.md`:
- which tokens count as entity tokens (surprise-peak location already failed, 12-20 l.104);
- the pronoun rule.

**The limit any option shares.** An entity code alone cannot separate siblings that share a possessor. Two DEV sibling pairs are I/I: "I drive a red Volvo" vs "I ride a blue Vespa", and the Vespa telling vs "I sold the Volvo…" (`_scratch_cf/ent/pairs.py` output). Keeping them apart needs the conjunction (entity, slot) plus slot cardinality, which is 12-20 Rank 3 and has no data yet.

## 5. Desk arithmetic: the oracle bound (computed from printed pair sets, not run)

Assume an oracle entity code: same possessor means the guard passes. Counts are from `_scratch_cf/ent/pairs.py`. DEV has 3 update and 9 sibling pairs; TEST2 has 3 update and 20 sibling pairs. The tie links are its `LINKED` list.

| set | updates pass | siblings pass | AUC (ties = 0.5) |
|---|---|---|---|
| DEV, all pairs | 3/3 | 2/9 = 22% (the two I/I vehicle pairs) | (3·7 + 0.5·3·2)/27 = 0.889 |
| DEV, tie-linked siblings only (cat/goldfish, cat/dog, sister/cousin) | 3/3 | 0/3 | 1.00 |
| TEST2, all pairs | 3/3 | 0/20 (all different "My X" possessors) | 1.00 |
| lure bank, per frame | plausible 4/4 | plausible 0/4 | plausible 1.00; NOT RUN |

How to read this:
- The first-pass audit called the port "KILLED on arithmetic" against a 0.9 bar. No 0.9 bar exists in the record. The fixed AUC bar is G2 ≥ 0.85 (12-20 l.283), and 0.889 clears it. **The verdict is UNTESTED, not KILLED.**
- If G1 (sibling pass ≤ 10%) were applied to DEV over all pairs, the oracle would fail at 22%. G1 is defined per frame on a fresh bank, so this is an indication, not a verdict.
- On the siblings the tie actually links, an oracle entity AND would block all of DEV's 3. The I/I vehicle siblings were never linked.
- So entity identity is enough for the sibling fires seen so far and not enough in general. The record's one I/I case is a multi-valued slot.

## 6. Cheapest decisive Step 0 (CPU, minutes; bars fixed now)

**Step 0a: oracle bound on lived fires.** No model; hand labels used only for scoring, like the 12-20 diagnostic ceiling.
- Input: every assembly-tie link logged on the 6 dev c6 stores and on TEST2, plus the frozen lure bank (`brain/experiments/results/dg_lure/lure_bank.json`) in both frames.
- Arms: (i) oracle entity AND tie; (ii) oracle (entity, slot) AND tie; (iii) tie alone (baseline).
- Bars, per frame and per class (12-20 §6 G1/G2):
  - **G1:** sibling pass ≤ 10% in EACH frame, and no sibling family passes on more than 1/6 stores.
  - **G2:** update pass − sibling pass ≥ 0.50 in EACH frame, and family-level AUC ≥ 0.85 in EACH frame.
  - Both classes are reported in both the same and the new frame. Frame leakage, pass(same) − pass(new), is reported for each class.
- Verdicts:
  - Arm (i) fails G1 or G2 in either frame: KILL entity-only barcodes as the sibling guard. Any port must wait for slot cardinality (Rank 3).
  - Arm (i) passes: an entity code is sufficient in principle. Go to Step 0b.
  - Arm (ii) passes where (i) fails: record that the missing piece is slot cardinality, not entity identity.

**Step 0b: native barcode arm, folded into the unrun 12-20 Rank-1 Step 0.**
- Same fresh frozen bank, same L1 rows (`dump.py` arithmetic), same κ, Z0 = 2, same familiarity counts, same G1/G2/G3 bars.
- Add one arm: P1 recognize-or-mint units over the familiarity-weighted rows. A pair passes iff it shares a unit.
- Lesions:
  - mint-always: no links at all;
  - familiarity w = 1: plain overlap;
  - shuffled unit ids: chance.
- Fast pre-check (not a verdict, since DEV/TEST2/lure have been read many times and TEST2 is not held out, 12-20 l.97): the same arm on `_scratch_cf/ent/feat.pt`, which holds every DEV, TEST2 and lure-bank telling (`_scratch_cf/ent/dump.py`).
- Expected outcome: on two-telling pairs the arm ties Rank 1, because recognize-or-mint is pairwise re-mention there. A tie is NOT a reason to port. Porting is justified only by Step 1.

**Step 1 (not cheap; gated): what the barcode uniquely adds.**
- It needs a co-reference chain bank: entities mentioned 3 or more times, by name, by role word and by pronoun, across days, with sibling families interleaved (12-20 §4 experience scale).
- Bar, fixed now: P2 links the reworded third mention to the first in ≥ 2/3 of update chains, while G1 holds in both frames.
- This bank is also Rank 2's precondition. Write it once, for both.

## 7. Recommendation

1. Do not port `EntityInstanceLayer`. Its identity decision is host-made, and its algebra (FHRR, argmax) adds nothing to `brain/`.
2. Run Step 0a now. It takes minutes, uses existing logs and needs no model. It settles whether entity identity is even the right target for the tie's sibling guard.
3. If 0a passes, add the P1 arm to the 12-20 Rank-1 Step 0 at near-zero extra cost.
4. The port shape, when built, is RUNG6c recognize-or-mint (spiking reproduction: 08-11 finding) as the storage step of 12-20 Rank 2. Its value shows only on a co-reference chain bank, which is the real prerequisite to build next.
5. Registry hygiene, flagged only (no edits made here): RETRACTION #8 (123f74144) and the 07-21 multi-referent `status: retracted` have no rows in `docs/RETRACTED.md`.

**Unknowns**
- Whether the oracle AND clears G1/G2 on the linked fires of all six stores (Step 0a).
- Whether the L1 diagnostic ceiling holds in the lure bank's new frame (not run).
- Whether co-mention binding yields a code stable across rewordings (no bank exists).
- Whether a larger cortex carries an entity-binding code (no read in the record; 12-20 §4 "Cortex scale").
- Why the 07-21 multi-referent GO is marked retracted.
