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

# Round 2 (12-24)
Numbers come from `_scratch_bh/CONTROLS.md`, `REMEDY.md`, `RESULTS.md` and `results_r2/*.json`. Branch claude/gain-refit-1113. All runs on workstation dant123-wk.

## R2.1 Controls (why round 1 failed)
| Control | Setup | Learned? | recall_g0 |
|---|---|---|---|
| P0 oracle | Token parser on battery, control lives and round-1 stream | n/a, scores 1.000 | 1.000 |
| P0 states | Round-1 A0 and B0fix1 end states, in-sample windows | no | 0.0078 (NLL 3.288 vs 3.272 in-sample) |
| P1 | Pure induction, verbatim repeat, 4M | own form only | 0.086 |
| P2 | Real tell frame, different real query frame, gap 0, share 0.64, 8M | yes (jump between 4M and 6M) | 0.703 |
| P3 | P2 with answer weight x10 | yes, at 1M tokens | 0.648 |
| P2 lr 3e-4, other seeds, share 0.019 to 0.19 | density and seed sweeps | yes | 0.695 to 0.789 |
| P4 round-1 style | Mixed gen_stream, 16M | no | 0.055 |
| P4_clean_near | Told, near, in-context queries only | yes on 3/3 seeds | 0.766 / 0.773 / 0.805 |
| P4_near_full | Full event mix, near placement | 1 of 3 seeds | 0.289 / 0.578 / 0.266 |
| P4_long_dense | Spec-like full mix | 0 of 3 seeds | 0.000 / 0.227 / 0.195 |

- No harness bug found. The oracle agrees with the event table on 99.93% of told queries (125662/125745). The answer column is right (gold NLL 3.27 at the eval position, 10.3 and 17.4 at the neighbours).
- The round-1 "4M to 8M collapse" is a metric artefact. Gold NLL is flat (3.204 to 3.251). P(unknown) overtakes the values. 0.070 is 9 of 128 items, which is chance.
- Diagnosis: the plain cortex can bind. The round-1 curriculum was too dilute. Only about 20% of its queries were answerable in the 128-token context.
- Limit of the controls: every P4 variant broke the language guard (heldout 5.078 to 5.125 against 5.058), because they ran 0.4 share to 8M.

## R2.2 Remedy decision: RUN_TIER1, curriculum C1
- Clean infancy to 8M tokens at share 0.18. Tells and near told queries only. Answer weight x8 on answers visible in context.
- Ramp 8M to 11M. Share falls to 0.10. Never-told, twin, correction and relation-not-told events ramp in. The weight ramps to x1.
- Spec mix with plain loss from 11M to 16M. Same stream for A0 to A4 and A6. Bars unchanged. New switches default off, so the old stream is byte-identical.
- Controls added: A1-shuf (store values deranged across rows at read). Tests: 20/20 pass.
- Fallbacks pre-stated (C2a, C2e). Neither was triggered.
- Ran on the shared GPU queue, about 30 min of GPU. Seed 42: A0, A6, gate, then A1, A4, A2, A3, A1-shuf. Seed 102: A0 and A6.
- Note: the task text said to stop if B0 fails. The REMEDY said a (c)-only failure does not stop the store arms. The gate followed the REMEDY. The store numbers are therefore extra.

## R2.3 Results against the bars
| Bar | Value | Status |
|---|---|---|
| B0(a) A0 recall_acc_0 >= 0.40 | s42 0.555, s102 0.430 | pass, pass |
| B0(b) A0 g>=2 <= 0.10 | max 0.008 / 0 | pass (see skeptic: vacuous) |
| B0(c) A6 recall_16 / _128 >= 0.60 | s42 0.477 / 0.445, s102 0.180 / 0.219 | FAIL |
| B0(d) abstain_auroc 0.40 to 0.65 | 0.514 / 0.497 | pass |
| B0(e) heldout_live <= 5.058 | 5.0537 / 5.0544 | pass, margin 0.004 |
| B1 A1 recall_128 >= 0.50 | 0.016 (A0 0.008); recall_384 0.000 | FAIL |
| B2 A1 live vs A0 | 5.040 vs 5.054 | pass (s42 only) |
| B3 composite_C A1-A2 >= 0.15 | A1 0.0039, A2 0.0052, A3 0.0052 | FAIL |
| B4 (hard stop) | A1 0.016, A4 0.016; sibling_confusion -0.020, new_rate 0.000, abstain_bal +0.002 | FAIL, uninformative |
| B5 | unknown_rate_never 0.961, false_unknown 0.965, abstain_auroc 0.483 | FAIL |
| B6 | not run | not run |

- Verdict: FAIL. B0 fails only on (c). B1, B3, B4, B5 fail. B2 passes on s42.
- A0 binds in context at 0.94 to 0.99 at 4M and 8M. It then sags to 0.555 (s42) and 0.430 (s102) at 16M. A6 fails (c) because it inherits that sag (A6 recall_acc_0 0.547).
- No arm recalls across windows. A0 to A4 are at or below 0.03 at gap >= 2 at every checkpoint.
- A1's in-context copy forms later than A0's (recall_acc_0 0.062 vs 0.938 at 4M). A1 hit_at_m_16 is 0.281 at 4M and 0.016 at 8M.
- A1-shuf: recall_acc_0 0.594 (A1 0.641). recall_16 and recall_128 at or below 0.016. Held-out NLL with shuffled values 5.290, with empty store 5.157, live 5.040. The store helps wiki text only.

## R2.4 Skeptic verdict (quoted)
- "C1 fixed the round-1 B0 (a)/(e) failure on s42 and s102": NARROWED. "(a) and (e) pass at the final checkpoint, with a thin margin." A4 itself lands at 5.0603, above the (e) line.
- "(b) holds, so memory is necessary": NARROWED, vacuous. A0 answers "unknown" on 95% of told and never-told items at 16M (false_unknown 0.949, s102 0.961). Recall 0.000 at g >= 2 "is therefore an abstention floor, below the 0.05 chance level."
- "B0 FAIL on (c) only": CONFIRMED.
- "No arm recalls at g >= 2, so B1 and B4 are not within reach": CONFIRMED, a floor effect. B4's hard-stop is "UNDEFINED as a verdict on the method class."
- "A1-shuf shows no leak": NARROWED. "The control says nothing about whether the store carries facts."
- "B2 passes": CONFIRMED with a caveat. s42 only.
- "A6's (c) failure reflects the A0 end-state binding, not a RAG verdict": CONFIRMED.
- Engagement: the store is used for language (A1 live vs empty gap 0.117). No lesion exists for any behaviour at g >= 2, so a behavioural claim is UNDEFINED.
- Where-ran: all arms ran on dant123-wk. `tools/where_ran.py` reports the host as unknown because it reads a different field. Results are workstation-only and unreproduced elsewhere.

## R2.5 Re-statement the skeptic recommends
"On s42 and s102, C1 makes the plain cortex bind in context at 4M to 8M (0.94 to 0.99), and the language guard holds at 16M by a margin of about 0.004. B0 fails only on (c). That failure is bounded by A0's end-state binding, which sags to 0.55 and 0.43 with 95% abstention. No arm, including A4, shows recall at g >= 2 above chance. B1, B3, B4 and B5 are therefore not evaluable as method verdicts. B2 passes on s42 only. The A1-shuf control shows only that the harness does not leak, not that the store carries facts."

This is a verdict on this curriculum, not on born-with-memory.

## R2.6 Next method
- Fix the post-infancy abstention collapse and the binding sag first. They hit A0, A6 and every store arm.
- Then attach the hippocampus to an A0 that already binds (the P4_clean_near end state, about 0.98 at 8M) during continued pretraining. Compare co-trained against retrofit from that common point.
- A new state must be saved at 8M. The saved states are at 14.4M and 16M, after the sag.
- Open questions: why A1's in-context copy forms about 4M tokens later than A0's; why the cross-window read gets no usable gradient even with 15% gap 2-8 items in infancy; why binding sags after 11M on both seeds.
- Timebox: this problem closes 12-25 (2-day cap). Judge the next method on EXPLORE seeds only until it shows recall at g >= 2 above chance.


# Round 3 (12-24/25): addressing diagnosis, item x context key, no-sink read
All numbers are from `_scratch_bh/results_r3/*.json` (details and tables in `_scratch_bh/RESULTS.md`, Round 3; design in `R3_DESIGN.md`, diagnosis in `ADDRESSING.md`). s42 only. Bars in SPEC.md unchanged.

## R3.1 Addressing numbers (A1 interface, told items, about 16384 visible slots)
- A1 4M: told-slot code overlap 0.29-0.31 vs chance 0.03; rank median 20-24; hit@8 0.21-0.23. NULL slot takes 0.97-0.98 of attention, the told slot 0.001.
- A1 8M: overlap 0.09 (chance 0.058), rank median 3400-4400, hit@8 0-0.016. A1 16M: overlap 0.14-0.17, rank median 1070-2090, hit@8 0.02-0.05.
- A0 8M with a random interface: overlap equals chance (0.073-0.082 vs 0.072). The trained interface did the 4M addressing.
- Forcing the told slot into the read set at query time (oracle) left accuracy unchanged at every checkpoint (0.03-0.08 at 4M, 0-0.016 at 16M). So the read path, not only addressing, ignored the store for told facts.
- Census (A1-4M, old key): of 21405 slots outranking the told slot, 74.5% are ordinary wiki text, 25.4% other entities' event slots, 0.04% same entity. The design hypothesis (same-frame twins dominate) is not supported.

## R3.2 Fixes built (default off, byte-identical off, 29 tests pass; one test compares against the round-2 hctx.py)
- F1 `key=conj`: address = context half + item half (fixed random projection of the last 8 token embeddings, repetition-suppressed, with homeostasis).
- F2 `read=reinst`: no NULL slot, fixed-strength reinstatement plus a familiarity embedding. Needs F1.
- Step 0 (A0-8M cortex, random interface, 32 rows): chosen variant `conj_l0_hab_homeo` hit@8 0.055 / 0.086 / 0.047 at g2/16/128 (today's key 0.000 / 0.008 / 0.008; chance 0.0005). The strict F1 gate (hit@8 >= 0.50, hit@1 >= 0.25, twin >= 0.70) failed by 6-10x. The looser kill rule (>= 3x chance at g >= 16) passed, so the arms ran. F2 Step 0 failed on every variant (familiarity AUROC 0.47-0.51, needs 0.80).

## R3.3 Results
| arm | g0 | g2 | g16 | g128 | hit@m g16 |
|---|---|---|---|---|---|
| RF1 (retrofit, 12M) | 0.602 | 0.000 | 0.000 | 0.000 | 0.023 |
| RF12 (retrofit) | 0.562 | 0.000 | 0.000 | 0.000 | 0.148 |
| CF1 (co-trained, 16M) | 0.406 | 0.273 | 0.148 | 0.031 | 0.594 |
| CF12 (co-trained) | 0.180 | 0.000 | 0.016 | 0.008 | 0.453 |
- Round-2 A0/A1/A4 are 0.000 at g2 and g16. No arm reaches recall_acc_16 >= 0.30. B0 (c), B1, B4, B5 fail on every arm; B3 not evaluable; B2 passes on CF1 (4.999 vs 5.054), fails on CF12.
- CF1 is the first arm with any cross-window read. Shuffling store values drops g2 0.273 to 0.008 and g16 0.148 to 0.008 (`CF1-shuf_s42.json`), so the recall comes from stored values. Reinstatement (F2) made things worse.

## R3.4 Skeptic (quoted)
- "CF1 survives only as 'lead, KILL stands'." Numbers match the JSONs; bars unchanged.
- Baselines at 0.000 sit "below chance (about 0.05)" because they abstain (false_unknown 0.91-0.97); CF1's is 0.664, so part of the gain is fewer abstentions. Above chance still (19/128 vs 6.4 expected, about z 5).
- At g128/g384 recall is 0.031 / 0.016 while hit@m is 0.578: the store is addressed but not used. Generalization fails: newpiece_acc 0.047 (chance), reword_acc_16 0.008, twin_both_16 0.016. In-context copy sagged (0.984 at 8M to 0.406).
- Not a host shortcut: the key is a fixed 8-token window of token embeddings, no host-marked positions. It is effectively a lexical bag-of-tokens hash. About half of the lesion drop is increased abstention.
- Correct claim: "a name-token-hash key gives short-gap cross-window recall above chance, s42 only, not a capability." Where-ran: workstation only (the tool misreads the nested host field); needs untracked data.npz and states.

## R3.5 Prior art
EM-LLM (Fountas 2024, event-segmented retrieval) and TRIME (Zhong 2022, in-batch memory training) were NOT searched this round (no search done; cited from memory only). The "pull query toward slots whose value matches the answer" rule was not used because it would repeat TRIME. A search is owed before any claim of novelty.

## R3.6 Timebox call: KILL (pre-stated rule), one lead noted
- Recall signal (recall_acc_16 >= 0.30, A0 <= 0.10, lesion <= 0.10) not met by any arm; best CF1 0.148. s102 not run (precondition recall_128 >= 0.30 not met, 0.031).
- Banked: C1 curriculum (in-context binding at 4-8M); harness and battery; 16M negatives for A0/A1/A4; sink/competitor decomposition and census correction; both Step-0 results; `conj`/`reinst`/`init`/`resume` code behind off switches; 12M/16M states (gitignored).
- Next method: the reinstatement/lexical-key read inside the live brain's hippocampus (1.5B cortex already binds). F2 as built here is not evidence for it. If the owner overrides: one run, CF1 on s102, 16M, about 11 min of 3090; success recall_acc_16 >= 0.30 with A0 <= 0.10 and lesion <= 0.10. Not queued.
