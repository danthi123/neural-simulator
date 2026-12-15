# RMR Step 0a' reads gate result: CLOSE (rho3 is not a fact-addressed licence)

# Capability: Episodic recall (told-question selection; blurting)
# Record: prereg brain/research/2026-12-15-rmr-gate-0a-prereg.md; round 2026-12-15-told-question-selector-round.md

Date 2026-12-15. Gate files `brain/experiments/results/rmr_reads/GATE.{md,json}`; reads `s200..s211.json`, `weekly_s7.json`.

## Registered verdict: CLOSE

| bar (rho3 >= 0.285) | value | holds |
|---|---|---|
| reworded told (P') licence >= 50% pooled | 62/96 (65%) | True |
| statement (Tp + Ta) licence <= 10% | 1/144 (1%) | True |
| null-trace told <= 0.5 x own told | null 60/96 (62%) vs own 62/96 (65%) | **False** |
| weekly uncued licence <= 10% | 0/4, seed 7 only | not evaluated |
| fresh homes s212-217 | not built | NOT RUN |

The ladder reaches CLOSE before the weekly UNDEFINED step, so weekly s8-24 could not change it. They were removed
from the queue after the close was seen (s8 was already running and finished; it is not read). Read validity:
store, rng and partner checks true on all 12 homes; qcr reproduction 20/20 per home (worst 1.8e-4); weekly s7
reproduced the banked session 1 and intact lines. Per the prereg, CLOSE = rho3 is closed as a licence signal at 1.5B.

## Post-hoc (labelled; `results/rmr_reads/posthoc/null_split.{py,json}`)

The obvious worry: all homes share the core told facts (cat Pixel, sister, Volvo, landlord...), so the partner store
is not a clean null. Split by whether the asked fact is among B*'s top-8 candidates (answer keys from life_bank):

- Own store: the asked fact is among the 8 candidates on only 47/96 reworded questions; rho3 licenses 23 of the 49
  rows where it is absent, and the top-rho candidate is the right fact on 32 of 62 own licences.
- Partner store, fact absent from the top-8: rho3 licenses 27/59 (25/39 without dan/nova); the right fact is on top
  in 0 of them.

Narrowed by the skeptic (adopted): the fact-absent licences come from about 3 question texts, so the effective
sample is ~3, not 27. "What is my job?" licenses on every home (12/12) with unrelated top candidates; "What name did
I give my cat?" (9/9) and "What should I call you?" (2/8) license on a DIFFERENT name-telling (slot-level, 11 of 27);
"Can you tell me what you call me?" licenses 0/12 when absent. So rho3 >= 0.285 is an item-specific, partly
slot-level signal, not a fact-addressed licence and not a blanket question-form detector. "Absent from the top-8" is
not "absent from the store" (the partner store holds the fact somewhere on 81/96 rows).

## What it means

- On REWORDED questions, B*'s candidate set misses the asked fact half the time (47/96). The B* selection gain on the
  scripted battery (86/96 told) does not carry to rewordings.
- Together with CKG 0a (same day, KILL: frozen layer-12 keys open 22/48), no readout tested so far addresses the
  asked fact from a reworded question: not the cortex at layer 12, not the hippocampal similarity index, not rho3.
  The missing piece is cue -> fact addressing across rewording (pattern completion from a partial, differently
  worded cue), not the licence threshold.

## Lenses run (land-result)

Two sonnet refuters, read-only: registered integrity SURVIVES (constants and ladder match the prereg; CLOSE
legitimately reached with weekly s7 only; null read built as registered; 0.97x is far from 0.5x); post-hoc NARROWED
(wording above). (a) null arm engaged on all 96 P' rows (8 partner candidate texts each); (b) not applicable, reads
only; (c) every sNNN.json and weekly_s7.json records host dant123-wk (workstation, rwkv7-g1l-1.5b); `where_ran.py`
reports unknown because it does not read that field. Homes were AWS-built; the reads passed store/rng/qcr checks locally.
