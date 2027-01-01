# Record audit since the 12-17 reset: methods against life_weekly error classes (written 2027-01-01, read-only)

Sources: HANDOFF.md, git log --all since 12-17 (611 commits), brain/research/2026-12-17..29, 12-22 blocker record audit,
_scratch_ll/RECORD_AUDIT.md, _scratch_{mw,ro,wg,wn,wr,st,d1s,mn,tu}/. Primary class per method is my assignment.
Verdicts are on METHODS, not capabilities. Commit hashes are from the logs and docs.

## 1. Where the current default stands (headline subscores, six-seed sums; recomputed from the JSON)
| set | R/90 | update/36 | D/30 | H/24 | R-direct/48 | R-reworded/42 | E | E_dup | E_stale/36 | E_never/18 | E_open/42 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HEAD 01-01 dev (armR/off_dev) = c6 ss=seed | 68 | 21 | 23 | 24 | 35 | 33 | 52 | 15 | 11 | 18 | 8 |
| dev ss1 | 67 | 23 | 21 | 23 | 37 | 30 | 50 | 14 | 11 | 18 | 7 |
| dev ss2 (c8) | 66 | 21 | 21 | 24 | 34 | 32 | 51 | 11 | 13 | 18 | 9 |
| test2 ss=seed | 62 | 14 | 24 | 24 | 35 | 27 | 55 | 12 | 15 | 17 | 11 |
| test2 ss1 | 62 | 12 | 26 | 24 | 34 | 28 | 63 | 16 | 17 | 17 | 13 |

- HEAD dev R misses (22 of 90): update 15, D 7, H 0. The 12-23 audit found all 7 dev D misses are one item (d05) answered in the user's voice.
- Identity 12/12 and H 24/24 are saturated.

## 2. Method table
R-sel = which episode is recalled. Several R-sel rows after 12-23 were tested on LONG lives (LL-R), not on life_weekly.
| class | date | method | verdict | root cause | ref |
|---|---|---|---|---|---|
| R-sel | 12-17 | u_ex token-index episode choice (tix, tixr) | STOP | update rows tie old/new and fall under the floor; u_ex compressed | commits 46fad0893, 89493eea8 |
| R-sel | 12-17 | EIX usage-weighted token index | STOP | TOP1 0.69 < 0.8, sibling FALSE high | 955ec84e9 |
| R-sel | 12-18/19 | HWQ hippocampal choice + led gain 0.5 + B* blend (also served update, E_stale, E_dup, leak) | PASS, FLIP #1 | about 70% of gain is updates | hledg-confirm4-prereg; 7529574c7 |
| R-sel | 12-24 | R2 SRC: schema-relative contrast (recall_schema), long lives | KILL (Step 0, +2 <= +2) | gain too small | _scratch_mn/R2_RESULTS.md |
| R-sel | 12-24 | Addressing read, 4 method classes | NULL (AB@1 12-17 vs baseline 19, bar 24) | no read reorders candidates | 938cf5ef0 |
| R-sel | 12-24 | Top-k anatomy (relation overlap, cortex rho/gain/PMI, recency/strength) | no signal | best pick 8/39, ceiling 24/39 | 8c2f9a88b |
| R-sel | 12-31 | RGR reactivation-gated recency (recall_linked_recency) | NULL (offline) | links sparse on long stores; superseded picks 8->13 | _scratch_wn/OFFLINE_RESULT.md |
| R-sel | 12-31 | ERG encoding-time reactivation guard | NULL (offline), skeptic UPHELD | edges rarely inside rule-D near set; real gain ~+3 of 126 | _scratch_wg/RESULT.md |
| R-sel | 12-31 | RR recollect-and-return | REFUTED before running; winner wall parked | refuted on existing top-k data | _scratch_wr/WR_RESEARCH.md; e4b485f13 |
| R-upd/E_stale | 12-17 | L1 mismatch-triggered supersession at write | STOP | state geometry cannot tell update from sibling | 35834e872; update-wall-research-round |
| R-upd/E_stale | 12-17 | OQR off-slot question answers | STOP | questions off-slot | 0979601b7 |
| R-upd/E_stale | 12-17 | APE adapter prediction error | STOP | token-level PE did not isolate updates | 710183550, e3721a96f |
| R-upd/E_stale | 12-19 | Supersession gain 0.2 (recall_sup_gain) | KILL | update 44->43, refusals 0->7 | supersession-step0 |
| R-upd/E_stale | 12-19 | BTT boundary-tail trace | STOP | boundary fires 1/4; stale value comes from slept route | 25091d663 |
| R-upd/E_stale | 12-19/20 | Assembly-resolved tie (recall_assembly_tie) | CONFIRM PASS dev/test2, test3u FAIL 0/6; flip HELD, opt-in | niche rare; dominant failure is a lived winner that speaks stale | asm-test3u-prereg |
| R-upd/E_stale | 12-20 | Assembly replay priority | KILL (update -3, R -4) | superseding telling names the old value | e9492ff26 |
| R-upd/E_stale | 12-23 | r1_math2 co-reference supersede chains | KILL (Step 0 G2) | detector links non-updates | lived-learning-round |
| R-upd/E_stale | 12-23 | r1_voice2 HAB habit-relative read-out | KILL (A2) | fixes s42 stale, wrong fetches on s102, sibling rows worse | lived-learning-round |
| R-upd/E_stale | 12-23 | r2_hip1 comparator write | KILL (A2) | no life pair clears both seeds | lived-learning-round |
| R-upd/E_stale | 12-23 | r2_math1 SEQ-3 multi-trace reinstatement | KILL (R down 3-5, E up) | multi-trace state damages recall | lived-learning-round |
| write-side (upd+E_dup) | 12-17 | Replay priority / loss replay for interference | STOP | frame-keyed shared store | 74e4703ac |
| write-side (upd+E_dup) | 12-17 | Rank 64 adapters (lr matched) | KILL | gain did not survive s42 | 139acb45c |
| write-side (upd+E_dup) | 12-17 | AEW key credit | STOP-a | sibling cos 0.89-0.98 centred: key carries frame | cccde5a14, ae792d22a |
| write-side (upd+E_dup) | 12-17 | WRB readout key | STOP-A | frame-dominated read | 279f9a645 |
| write-side (upd+E_dup) | 12-17 | ELW entity-locus write | KILL | sibling transfer >= own gain | dbf35c13d |
| write-side (upd+E_dup) | 12-17 | sleep_lr 1.25e-4 | KILL | seeds move opposite | 582777f6f |
| E_dup/D | 12-20 | DG expansion + k-WTA / decorrelation reads | inert | input rows carry no entity | dg-separation-design |
| E_dup/D | 12-20 | DG lure gate | Step 0a GO then refuter KILL | detects template reuse only | 624278109 |
| E_dup/D | 12-20 | 363 frozen-cortex read configs for entity identity | FAIL (best min AUC 0.68) | layers 8-24 carry frame+category | entity-identity-research |
| E_dup/D | 12-23 | r1_hip2 reply-contradiction veto (reply_mismatch) | KILL (dR=dE=0, AUROC 0.40) | surprisal shift does not separate bad replies | lived-learning-round |
| E_never/leak | 12-18 | Method 1 hippocampus-led speech (hwq_led; adapters off on fetched turns) + led gain | GO, in flip #1 | removes told-key leak only; never rows still invented 30/36 | leak-research-round; hled prereg |
| E_never/leak | 12-18 | Never-told refusal screen: robust-z | STOP | half the leak is adapters, not fetch | 6618180f8 |
| E_never/leak | 12-18 | Never-told refusal screen: salient-token support | NARROWED FAIL | judge NF 0.5/0.33 | 6618180f8 |
| E_never/leak | 12-19 | #291 mm trigger / Step 0a log (mmlog) | STOP (VOID by 2 repro rows) | open 7/168 > 2; reach 45 < 56 | f1d062785 |
| E_never/leak | 12-19 | #291 offline feature-rule search | FAIL on test2 (open 4/84, reach 22<28) | fpers scale drifts between question sets | dont-know-rule-search |
| E_never/leak | 12-19 | #291 K1 owner read | KILL (AUROC 0.75/0.76 < 0.95); #291 PARKED | no question-level 'only the user knows' read | dk_k1/k1.md; dont-know-research-round |
| role/voice/read-out | 12-17 | Inner recollection -> B*-gated voice blend | NARROWED (form only); rode into flip #1 | voice avoided (bare names), not fixed | voice-wall-research-round; e3721a96f |
| role/voice/read-out | 12-25 | TU CG1-lite in-context reader | six-seed in-context NARROWED; lived DEFECT | lived guards (BL3, BW2) fail | _scratch_tu/D3B_RESULTS.md, C6_RESULTS.md |
| role/voice/read-out | 12-25 | Reader v2 (role-contrast items + KL anchor + margin) | FAIL-WEEKLY | removes swap, recall not seed-robust | _scratch_tu/V2_RESULTS.md |
| role/voice/read-out | 01-01 | reader2 LoRA merged reader, six seeds | NO-FLIP (unseen dR +1.00 < 1.5; no-harm 2/4) | gains seed-specific; pooled role swaps 2 vs 9 | _scratch_mw/armR/STAGE1_RESULT.md |
| role/voice/read-out | 01-01 | Read-out replay: question form / onset placement | CLOSED (M1, M4) | short worse; onset breaks guards | _scratch_ro/REPLAY_RESULT.md |
| role/voice/read-out | 01-01 | Read-out replay: fresh vs carried state (M3) / M2 fresh-state take | met at bar, M2 not built | cannot move life_weekly (already fresh); ceiling ~30% even with oracle | _scratch_ro/REPLAY_RESULT.md |

## 3. Counts by primary class (42 entries)
| class | entries | got into the default | state |
|---|---|---|---|
| R retrieval / selection | 9 | 1 (HWQ, flip #1) | winner wall PARKED 12-31 (RGR, ERG NULL; RR refuted) |
| R update / E_stale | 11 | 0 (assembly tie opt-in, held) | corrected facts closed at the 2-day cap (12-20); 12-23 round all KILL |
| write-side interference (update + E_dup) | 6 | 0 | cortical-write class CLOSED 12-17 (74e4703ac) |
| E_dup / D siblings | 4 | 0 | no entity code; DG lure KILLED |
| E_never / never-told leak | 6 | 1 (hled+gain, inside flip #1; leak only) | #291 PARKED 12-19 |
| role swap / voice / read-out | 6 | 0 (voice blend rode inside flip #1) | reader2 NO-FLIP; read-out placement/state closed 01-01 |
| **E_open** | **0 dedicated since 12-17** | - | blurting PARKED pre-reset (23 levers, 2026-12-16-blurting-stocktake) |
| **refusal / told-fact abstention** | **0 dedicated** | - | named "next defect" by d1s (12 ON vs 4 OFF in-life, 40-day life); no method aimed at it. Only observed as a side effect (sup gain 0->7; hled adapters-off 20/180, fixed by gain 0.5) |
| **R-reworded as its own class** | 0 dedicated | - | inside R-sel |
| identity, H | 0 | - | saturated |

## 4. Parked / killed, by which rule
- Lever-count rule (second fix, then research gate before a third) and the 2-day-per-problem cap (12-17 reset):
  corrected facts (cap, e9492ff26); #291 (3 stopped levers, 35c714fbf); winner wall (2 NULL, gate chose RR, RR refuted, e4b485f13).
- Pre-written bars: dream-nights line KILLED 12-31 (stack screen CONFLICT-interference; not a life_weekly class, cost cued recall 7 vs 11);
  reader2 NO-FLIP (MW branch R); question detection CAE/cae2/cae3 KILL (12-24; live-chat defect, life_weekly probes end in '?').
- Class closure: cortical-write (6 levers). Read-out M1/M3/M4 closed (01-01).
- Blurting (E_open): PARKED before the reset.

## 5. Parked walls and their named next method
| wall | named next | source |
|---|---|---|
| Reminding / uncued use (RM CARRIER-LIMITED) | a carrier other than the reinstated matrix delta | HANDOFF; _scratch_rm/RESULTS.md |
| CRM self-report (pre-read STOP 12-16) | M-B: post-retrieval monitor on the brain's OWN spoken reply (recorded, not registered) | 2026-12-16-crm-step0-prereg s16 |
| #291 does-not-know | missing question-level read "only the user could have told me"; reopen only with a new method class, e.g. learned demand read trained on lived Q/A outcomes (NOT q_own replay) | HANDOFF; 2026-12-19-dont-know-research-round l.324-326 |
| Corrected facts | missing entity-identity code; designed and never run: familiarity re-mention guard, entity-barcode Step 0 with oracle identity; untried (12-23 audit) write of the prediction error only (later partly covered by comparator, which was KILL) | 2026-12-20-entity-identity-research; 2026-12-22-entity-barcode-port-audit |
| Winner wall | a tie rule needing real evidence that the newer episode UPDATES the older; a route for zero-overlap cues (class d, 28% of wrong) | _scratch_wn/WN_DIAG.md; WR_RESEARCH.md |
| Read-out (31/36 right episodes not spoken in-life) | M2 not built (cannot move life_weekly); prerequisite = larger cortex (12-25 call: stay 1.5B) | _scratch_ro/REPLAY_RESULT.md |
| Question detection | memory dependence for imperatives only, or calibration from lived outcomes | _scratch_sa/RESULTS_v3.md |
| Forgetting | Step 0 v2 STOP 12-22, line stopped | 71628c49c |
| Local sleep rule | gate missed 12-02; moved to 2027-Q1 | ARCHITECTURE s4 |

## 6. Owner-barred and standing constraints
- q_own: sleep must not replay the brain's own Q/A turns (HANDOFF: owner question barred). This also bars I-don't-know fine-tuning in its effective form.
- Standing: no host English templates; no RAG or pasting facts into the prompt; known ML techniques are plumbing; no Fable; no redoing industry-exhausted work (WR PRIOR_ART "do not build": rerankers, decay / tie-width sweeps, BM25 hybrid, MMR, ledgers, LLM-judged update, draft-audit repair, kNN blending, query-bank contrast).
- Voice: reopened 12-17 for a NEW method class only.

## 7. Never tried (from the record; not verified exhaustive)
- Any method aimed at E_open since the reset, or at told-fact abstention at all.
- Full brain on a cortex above 1.5B (2.9B bare only) or a non-RWKV cortex.
- Familiarity re-mention guard; entity-barcode Step 0; the `_REQUEST` prefix storage bug (3% of long-life wrong winners; brain.telling_prefix_fix was built 01-01 and stays OFF: ON stores ordinary questions as tellings, _scratch_mw/MW_BARS.md l.91).
