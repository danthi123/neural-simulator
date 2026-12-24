# RESULTS: born-with-hippocampus EXPLORE (seed 42), 2026-12-23/24

Spec: `SPEC.md` (commit 2757b520f); build `b7d0cf4a6`. Numbers read from `results/*.json` (A0_s42, A1_s42, B0fix1_A0_s42).

## Verdict (one line)
**B0 (curriculum valid) FAILS on A0 s42, in the spec stream and again after the spec's first remedy. No store arm can be judged
(B1-B5 NOT EVALUATED). No GO, no STOP: the experiment did not reach the claim.** Seed 102 and the other Tier-1 arms were not run
(spec S2: "If B0 fails, unqueue the store arms and fix the curriculum").

## B0 read on A0 s42 (the gate)
| item | bar | A0 spec stream | A0 r_infant=0.4 to 4M (fix 1) |
|---|---|---|---|
| (a) recall_acc[0] >= 0.40 | learnable in context | 0.008 FAIL | 0.008 FAIL |
| (b) recall_acc[g>=2] <= 0.10 | memory necessary | holds (<= 0.031) | holds |
| (c) A6 recall[16],[128] >= 0.60 | solvable | NOT RUN (A6 reads A0's in-context binding; removed from queue) | not run |
| (d) abstain_auroc in [0.40,0.65] | | 0.493 ok | 0.520 |
| (e) heldout_live <= 5.058 | language guard | 5.022 ok | 5.087 |

Diagnosis (`diag_b0.py`, `diag_dec.py`): the stream is valid (decoded tell and query sit in the same or adjacent window, gold token
at the answer column). On IN-SAMPLE training windows 3000-3300 of the r=0.4-infancy A0, answer NLL for gap<=1 queries is
3.26-3.29 nats (top-1 0.6-1.2%), which is ln 20 plus the `unknown` mass: the cortex learned the answer-value marginal but
never learned to copy the told value across the tell/query surface forms. So the failure is "in-context binding did not form in 16M
tokens at 10% (0.25-0.4 infancy) episodic share with plain loss", i.e. spec risk 2. It is a verdict on this curriculum at this
budget, not on the capability.

## Full battery, 16M tokens (informational; NOT a store verdict because B0 failed)
| behaviour / gap | A0 s42 | A1 s42 | A0-r0.4 s42 (B0 fix1) |
|---|---|---|---|
| recall acc g=0 (chance .05) | 0.008 | 0.008 | 0.008 |
| recall acc g=2 (chance .05) | 0.000 | 0.000 | 0.000 |
| recall acc g=16 (chance .05) | 0.000 | 0.000 | 0.000 |
| recall acc g=128 (chance .05) | 0.008 | 0.023 | 0.000 |
| recall acc g=384 (chance .05) | 0.031 | 0.031 | 0.000 |
| recall NLL g=0 | 3.288 | 3.331 | 3.319 |
| recall NLL g=2 | 3.270 | 3.319 | 3.264 |
| recall NLL g=16 | 3.324 | 3.373 | 3.288 |
| recall NLL g=128 | 3.221 | 3.209 | 3.345 |
| recall NLL g=384 | 3.245 | 3.267 | 3.283 |
| reworded acc g=16 | 0.008 | 0.000 | 0.000 |
| reworded acc g=128 | 0.008 | 0.039 | 0.000 |
| twin_both g=16 | 0.000 | 0.000 | 0.000 |
| twin_both g=128 | 0.000 | 0.000 | 0.000 |
| sibling_confusion g=16 | 0.008 | 0.008 | 0.000 |
| sibling_confusion g=128 | 0.016 | 0.008 | 0.000 |
| supersession new_rate g=16 | 0.047 | 0.078 | 0.000 |
| supersession new_rate g=128 | 0.016 | 0.016 | 0.000 |
| supersession stale_rate g=16 | 0.000 | 0.000 | 0.000 |
| supersession stale_rate g=128 | 0.031 | 0.031 | 0.000 |
| relation-not-told unknown g=16 | 0.750 | 0.797 | 0.938 |
| relation-not-told unknown g=128 | 0.719 | 0.750 | 0.969 |
| unknown_rate_never | 0.676 | 0.688 | 0.988 |
| false_unknown | 0.688 | 0.715 | 0.969 |
| abstain_bal | 0.494 | 0.486 | 0.510 |
| abstain_auroc | 0.493 | 0.514 | 0.520 |
| err_to_unknown | 0.700 | 0.731 | 0.941 |
| hit_at_m | nan | 0.164 | nan |
| null_auroc | nan | 0.499 | nan |
| composite_C | 0.004 | 0.010 | 0.000 |
| capacity acc K=16 | 0.021 | 0.020 | 0.002 |
| capacity acc K=256 | 0.013 | 0.021 | 0.009 |
| capacity acc K=1024 | 0.011 | 0.014 | 0.004 |
| heldout_live (16M) | 5.022 | 4.991 | 5.087 |
| heldout_empty | 5.022 | 5.114 | 5.087 |
| params | 33493632 | 34625154 | 33493632 |
| s/Mtok | 10.416 | 24.556 | 10.309 |
| peak VRAM GB | 3.108 | 5.997 | 3.489 |

## Trajectory (A0/A1/A0-r0.4 at 4/8/16M)
| arm | tokens | recall g=0 | g=16 | g=128 | heldout_live |
|---|---|---|---|---|---|
| A0 s42 | 4M | 0.070 | 0.008 | 0.000 | 5.483 |
| A0 s42 | 8M | 0.000 | 0.000 | 0.000 | 5.236 |
| A0 s42 | 16M | 0.008 | 0.000 | 0.008 | 5.022 |
| A1 s42 | 4M | 0.039 | 0.008 | 0.000 | 5.481 |
| A1 s42 | 8M | 0.000 | 0.000 | 0.008 | 5.227 |
| A1 s42 | 16M | 0.008 | 0.000 | 0.023 | 4.991 |
| A0-r0.4 s42 (B0 fix1) | 4M | 0.000 | 0.000 | 0.000 | 5.655 |
| A0-r0.4 s42 (B0 fix1) | 8M | 0.000 | 0.000 | 0.000 | 5.414 |
| A0-r0.4 s42 (B0 fix1) | 16M | 0.008 | 0.000 | 0.000 | 5.087 |

## Informational only, with B0 failed
- A1 (BH co-trained): recall[128]=0.023, recall[16]=0.000, hit@m=0.164. B1 fails but is not a verdict:
  the cortex has nothing to read out (no binding even in context), so a null read path is expected here. heldout_live 4.991 vs A0 5.022
  (B2 would pass, -0.031); heldout_empty 5.114 (a +0.12 dependence on the store when it is empty, reported per R10).
- A1 cost: 24.6 s/Mtok vs 10.4 (2.36x, under the 2.5x limit); peak VRAM 6.0 GB.
- Mid-run STOP rule (8M: recall[16] <= 0.08): was met by A1 s42 (recall[16] 0.0) but hit@m 0.123 is above its random-slot rate;
  the rule's remedy (m_warm=32 arm) is moot until B0 holds.

## Bars
| bar | status |
|---|---|
| B0 | FAIL (a), (c) not run |
| B1, B2 (informational pass), B3, B4, B5, B6 | NOT EVALUATED (gated by B0) |
| sanity | every arm above chance at g=0 is NOT met (A0 0.008, A1 0.008): consistent with the B0(a) failure, not a separate harness bug (diag shows no binding even in-sample) |

## Not run, and why
A2, A3, A4 (queued then unqueued after A0 read), A5, A6, A7, A0/A1 s102, all Tier 2 variants. GPU wait was also long: the shared queue
held a ~2 h 1.5B life job ahead of the probes.

## Next (one EXPLORE step, spec section 5 remedies)
1. B0 remedy (a) second half: 32M tokens (needs more wiki data than the 16M yardstick file) or an easier binding curriculum:
   shorter tell-to-query frames, repeated queries per tell, r=0.4 for the full run.
   Spec forbids answer up-weighting (`ans_w=1`) for every arm; lifting that for ALL arms (A0 included) is a spec change to decide first.
2. Verify binding forms in A0 on a toy in-context stream (T7-style, plain loss) before spending 16M-token runs: the plain-loss toy
   already failed to start in ~1000 windows (build report), the same failure in miniature.
3. Only then queue A1/A4/A2/A3/A5/A6/A7 (queue lines in `QUEUE_LINES.txt`).

Code change: `episodes.py` now reads `BH_R_INFANT`, `BH_INF_END`, `BH_RAMP_END` env overrides (defaults unchanged); `bh_run.py` cache name
includes them. Run script `runs/B0fix1_A0_s42.sh`.
