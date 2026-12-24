# Born with a hippocampus: EXPLORE round 1 (seed 42), 2026-12-23/24

Verdict in one line: the test did not reach the claim. The control that gates it (B0, "can the plain cortex learn the task in
context at all") failed, so no hippocampus arm was judged. No GO, no STOP.

Sources: `_scratch_bh/RESULTS.md`, `_scratch_bh/results/{A0,A1,B0fix1_A0}_s42.json`, spec `_scratch_bh/SPEC.md` (2757b520f), build b7d0cf4a6.

## 1. The idea in plain language
Today's language models are trained first and given a memory afterwards, if at all. The owner's question was whether we should
train the cortex from token 0 with a hippocampus attached, so it learns the memory's "language" as it learns everything else.
The test: a small transformer (tfm_small, 33.5M params) trained with a fixed, parameter-free, one-shot store (it writes every
position, never trained) plus a read layer. The cortex has to learn to write queries the store understands. It is compared with
the same cortex trained without memory (A0), with the memory bolted on late (A2/A3), and with a faithful Memorizing Transformer (A4).
The point is to see whether "born with it" beats "attached later" (B3) and is not just a redo of Memorizing Transformers (B4, hard stop).

## 2. Spec in brief
- Hippocampus: a FIFO store per row, 16384 slots (256-window horizon); code = top-32 of a fixed Gaussian projection (2048x128) of LN(W_q h)
  after block 3; value = h at t; zero-initialised cross-attention read after block 4 over the top-8 slots plus a NULL slot,
  with age/overlap embeddings. The only gradient path into W_q is the read logit; nothing flows through a write.
- Curriculum: tell/query episodes written into WikiText in place (names from 150 reserved ids, 3 relations x 20 values), 10% of tokens
  (25% in infancy), most query gaps 2-256 windows, beyond the 128-token context. Plain next-token loss.
- Arms: A0 no memory, A1 BH co-trained, A2 retrofit frozen, A3 retrofit late, A4 Memorizing Transformer, A5 kNN-LM, A6 host RAG, A7 continual fine-tune, plus Tier 2 ablations.
- Bars (all set before data): B0 curriculum valid, B1 works, B2 language intact, B3 interface language (FULL/NARROW/FAIL), B4 not a redo, B5 abstention, B6 sleep (report-only).
  GO needs B0, B1, B2, B4 and B3 FULL or NARROW on both s42 and s102.

## 3. What ran
Only A0, A1 and one remedy (A0 with r_infant 0.4 until 4M tokens, "fix 1", the spec's own first remedy) on seed 42, 16M tokens each.
Not run: seed 102, A2, A3, A4, A5, A6, A7, all Tier 2. A4 was queued and unqueued after A0 was read; A1 was already running and finished.

## 4. Results, seed 42, 16M tokens (informational only, B0 failed)
| behaviour | gap | A0 | A1 (BH) | A0 r_infant 0.4 |
|---|---|---|---|---|
| recall | 0 | 0.008 | 0.008 | 0.008 |
| recall | 2 | 0.000 | 0.000 | 0.000 |
| recall | 16 | 0.000 | 0.000 | 0.000 |
| recall | 128 | 0.008 | 0.023 | 0.000 |
| recall | 384 | 0.031 | 0.031 | 0.000 |
| reworded | 16 | 0.008 | 0.000 | 0.000 |
| reworded | 128 | 0.008 | 0.039 | 0.000 |
| twin_both | 16 / 128 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| supersession new_rate | 16 | 0.047 | 0.078 | 0.000 |
| supersession new_rate | 128 | 0.016 | 0.016 | 0.000 |
| abstain_bal | | 0.494 | 0.486 | 0.510 |
| abstain_auroc | | 0.493 | 0.514 | 0.520 |
| unknown_rate_never | | 0.676 | 0.688 | 0.988 |
| false_unknown | | 0.688 | 0.715 | 0.969 |
| heldout_live | | 5.022 | 4.991 | 5.087 |
| heldout_empty | | 5.022 | 5.114 | 5.087 |
| params | | 33,493,632 | 34,625,154 | 33,493,632 |
| s/Mtok | | 10.416 | 24.556 | 10.309 |
| peak VRAM GB | | 3.108 | 5.997 | 3.489 |

Note: the relayed summary listed fix 1 recall at gap 0 as 0.000; the JSON and RESULTS.md both give 0.0078, used here.
A1 extras: hit@m 0.164, store_fill 1.0, null_auroc 0.499, beta 9.4, Or_abs 0.033; drift life acc_off 0.0859, acc_on 0.0156, stale_loss 0.0703 (omitted from RESULTS.md).
Trajectory of A0 recall g=0: 0.070 at 4M, 0.000 at 8M, 0.008 at 16M.

## 5. Bar verdicts
| bar | verdict |
|---|---|
| B0 (a) A0 recall g=0 >= 0.40 | FAIL (0.008); fix 1 also FAIL (0.008) |
| B0 (b) memory necessary (g>=2 <= 0.10) | holds, but only because everything is near zero |
| B0 (c) A6 solvable | not run |
| B0 (d) abstain AUROC 0.40-0.65 | holds (0.493) |
| B0 (e) heldout_live <= 5.058 | holds on spec stream (5.022); FAILS on fix 1 (5.087), not flagged in RESULTS.md |
| B1 to B6 | not evaluated (gated by B0) |
| sanity: every arm above chance at g=0 | not met (consistent with B0 (a)) |
| A1 cost | 2.36x s/Mtok, under the 2.5x limit |

## 6. Skeptic's verdicts
- B0 fails, no store verdict: CONFIRMED. Table numbers match the JSONs.
- Floor effect: accuracy is below the 0.05 chance because argmax over 20 values + "unknown" picks "unknown" (18.5% of gold). abstain_bal 0.494 is the always-unknown baseline. These arms show no behaviour at all.
- "Not a harness bug" is inferred, not shown: no positive control (can this tfm learn the in-context copy at all) was run. The build report's plain-loss toy also failed to start.
- Fix 1 over-abstains (unknown_rate_never 0.988, false_unknown 0.969) and fails bar (e).
- Stream validity: gold token independently re-checked, 0 mismatches in 154,362 events; decoding diagnostics not re-verified.
- Leak lens (shuffled-memory control): UNDEFINED, no such control exists. No arm engaged, so leaks are untested.
- Gradient-free writes: UNDEFINED from run data (rests on CPU test T4).
- Fairness of A2-A7: UNDEFINED, never ran. Spec risk: A5/A7 tuning on the s42 dev life leaks into an EXPLORE seed.
- Bars stated before data: CONFIRMED (spec precedes build and results). The claim "hit@m 0.123 above random-slot rate" has no recorded random rate: UNDEFINED.
- Held-out NLL comparable A0 vs A1: CONFIRMED (same stream_sha). Fix 1 has a different stream, so not comparable. A1's gain depends on live writes (empty 5.114).
- Novelty: UNDEFINED. Per the prior-art map, every component is taken; only the behaviour (B3-B5 vs faithful Memorizing Transformer) could be new, and it was untested.
- Where-ran: no provenance sidecar; JSON host dant123-wk. `_scratch_gy/data.npz` (338 MB) is untracked, so AWS six-seed and Tier-2 runs need it shipped.

## 7. What it means for the brain
- Which part failed: the curriculum/cortex, not the hippocampus. At this scale (33.5M params, 16M tokens, plain loss) the cortex never learned to copy a told
  value even within its own context window; answer NLL sits at the marginal (about 3.27 nats, ln 20 plus unknown mass). A memory cannot help a cortex that has nothing to read out.
- This is a verdict on this curriculum and budget, not on born-with-memory. It says nothing for or against BH (spec risk 2).
- Next step if it works (not yet reached): continue-pretrain the brain's already-pretrained cortex with the hippocampus attached. That cortex may already
  bind in context, which would sidestep the B0 failure seen at tfm_small scale.
- Immediate next step: (1) a positive control, plain-loss in-context copy toy on A0, before another 16M run; (2) an easier or longer binding curriculum
  (shorter tell-to-query frames, repeated queries, r=0.4 for the full run, or 32M tokens, which needs more wiki data); (3) decide whether to lift the spec's ban on
  answer up-weighting for all arms; (4) add a shuffled-memory control to the battery. Only then queue A1/A4/A2/A3/A5/A6/A7.

## 8. Caveats
- Scale: 33.5M params, 16M tokens. Binding may need more of both.
- Synthetic episodes in WikiText, 3 relations x 20 values.
- Seeds: one (s42). No generalization claim; the rule needs six.
- Code change: `episodes.py` reads `BH_R_INFANT`, `BH_INF_END`, `BH_RAMP_END` (defaults unchanged); JSONs do not record the overrides.
- The shared GPU queue (a ~2 h 1.5B job ahead) caused most of the wall time.
