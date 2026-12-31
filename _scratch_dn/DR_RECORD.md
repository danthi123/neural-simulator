# Dream-recall recovery: record and prior-art check (2026-12-31, read-only, no GPU, no run)

Question: DV / DV-dedup lose cued recall against D. What is already known before a fix is designed?
Everything below is seed 42, dev lives L-dev-03/04/05 unless it says otherwise. Nothing here is a generalization claim.

## 0. Sources opened
- `tools/before_you_build.sh` ("dream nights lose cued recall; distilled night adapters vs episode replay; combine generative replay
  with exemplar replay"). Top findings are old spiking-track, numpy, toy-engram results:
  - 2026-08-09 generative replay beats a bounded buffer (.69 vs .52) but not the flat store (.95); the generator forgot.
  - 2026-08-09 non-forgetting generator matches the flat store at N=20 (.958 vs .950).
  - 2026-08-11 interleaved generative replay at N=50: fixes newest-fact acquisition, lowers bulk retention (NEGATIVE).
  - None runs an LM adapter. They transfer only as a warning (generated replay alone under-delivers retention), not as a lever.
- Also 2026-08-26 CLS interleaved replay 6-seed GO (replay CONTENT is load-bearing; old track).
- This round: `RESULTS.md`, `DEDUP_BARS.md`, `dd_bars.out`, `dd_table.out`, `score/dd_uu_score.out`, `_scratch_br/{RANK,ANALYSIS}.md`,
  `_scratch_mn/{RECORD_AUDIT,R2_ABLATION,DIAGNOSIS}.md`, `_scratch_cs/RESULTS.md`, designs 12-24 (multi-night), 12-26 (dream nights),
  12-29 (broken replies), the 11-17 teacher-night result, `_scratch_arch/prior_art_{multinight,replay}*.md`, `brain/{sleep,dream_nights}.py`.

## 1. One new read from existing files (where the recall is lost)
`dr_record_llr.py` -> `dr_record_llr.out`. cp14, 24 cued-recall (R-) items per arm over the 3 lives. No model was run.
D and the reader runs differ in TWO things for DV/DD (reader merge and dream nights), so R2 (reader, default episode-replay nights) is shown.

| run | intact | hip-off | adapters-off | intact, right episode fetched (n=9): ok | intact, right episode NOT fetched (n=15): ok |
|---|---|---|---|---|---|
| D (episode replay) | 11 | 4 | 4 | 6 | **5** |
| R1 (reader v1 + episode replay) | 11 | 5 | 6 | 7 | 4 |
| R2 (reader v2 + episode replay) | 9 | 5 | 5 | 7 | 2 |
| DV (reader v2 + dreams) | 8 | 2 | 8 | 7 | 1 |
| DD (reader v2 + dreams, dedup) | 7 | 2 | 8 | 6 | 1 |

- D, DV and DD are equal where the hippocampus fetches the right episode (6 / 7 / 6 of 9). D's lead is on the items where it does NOT:
  5 vs 1. With D's adapters off those items give 0 (adapters-off total 4, all on right-episode items).
- So the loss is weight-carried cued recall: episode-replay adapters answer when addressing misses. Dream adapters do not (hip-off 2,
  adapters-off 8 >= intact).
- Part may be the reader base: R2 gets 2 of those 15, R1 4. A fix that adds exemplars on the reader base may not reach D's 11.
- Small numbers. Paired D vs DD intact: 5 items only D, 1 only DD (exact two-sided p about .22). Bar L (>= 10) sits inside this noise.
  Which items flip on other seeds is unknown.

## 2. Levers on nightly adapters and recall already tried (verdict words are the record's)
| lever | what it was | verdict | why / what it means here |
|---|---|---|---|
| F1 (12-24 diagnosis) | adapters removed, ONE default night (480 steps) over the 205-episode day-40 store | diagnostic read, not a lever | speech clean (norm 138, KL .35, first person 10/50) but words 25.6 vs 50.5 adapters-off and hip-off R 2. A single night does not carry a long life's recall |
| F1-nightly | rebuild every night with plain episode replay | **never run** (RANK #4, kept only as DV's mechanism split) | bounds norm; keeps the user-voice gradient; recall at risk (F1) |
| ETR (12-24) | reset, distil OLD adapters into fresh ones | rejected at design time (not run) | taken parts; inherits old damage; F1 predicted it. DV differs: teacher is never an adapter |
| 11-17 teacher night | guard replies whose teacher had the day's tellings in context | NO-GO / NARROWED, 5 of 6 seeds | refusals distilled as an unconditional reply (context-conditional behaviour lost) |
| DV dream nights (12-30) | fresh adapters, frozen facts-in-context teacher | NULL (DISTILL), method only | S0 Q -.050/.014; UU 0 with hippocampus off; stock repeats |
| DV-dedup (12-31) | drop repeated targets | PARTIAL; off | stock repeats gone, broken .056/.070 vs D .45/.78 (diagnostic, V5 not run; DV also .18/.23); LL-R 7, weekly 5/8 |
| DV-contrast | choose the reply with most fact contrast | **in flight** (DC L-dev-03); 0.1B smoke only | changes targets, adds no exemplar. Smoke: chosen targets' identical share rose |
| A9/A10 M-scale, SAB/SABE | uniform write-side renorm to night-1 norm | KILL (transcripts fail 4/4) | new writes overwrite old facts; numbers had passed |
| DCR (12-24) | selective renorm by gradient recall tag | KILL (recall read) | the cut removed the recall carrier; the tag, not selective renorm as such |
| R2 ablation (12-24) | rank-1 SVD credit: split memory from damage | not separable at this granularity | uniform gain .4 keeps .72 of memory credit at .27 of KL |
| A12 K-P keep bank | prior-sampled KL anchor | DEV KEEP, test2 FAILED | KL cut 5x; identity/refusal defects. Refused with dream_nights by validator |
| A27 lower lr / rank 64 / SGD | smaller or bigger write | KILL | seeds move in opposite directions |
| A17 replay release / HALF | replay only the unpredicted; half dose | "anything else"; recency attractor | HALF looked best on 3 seeds and was never carried |
| A11 loss-prioritised replay | w = strength x loss | KILL / test2 FAILED | |
| A2 rehearsal night | rehearse own replies (guard) | KILL | recall 25 -> 10 of 36 |
| HSW heard-only write | night writes only through the heard prefix | KILL | hip-off R 0/39: the reply positions carry the recall |
| HFC frame_bind "mask" | episode CE only from the news onset | KILL (target was day-4 echo), stopped | code exists (`sleep(frame_bind="mask")`); never scored on broken or LL-R |
| q-night / store_answers | replay own question-answer pairs | LEAD on keyed recall, no voice lead; storage line closed | cued-form replay helped keyed recall once; bleed rose 0 -> 4-6 |
| SIRH reply hold / UCD / CKG / CRL family | intrusion/blurting replay terms | stopped | change what is blurted, not recall |
| erm / erm_r / HIL / damp:g | per-turn cue-licensed adapter gain at wake | erm_r KILL-0b, HIL KILL | gain was dose; fixed damp:.5 matched or beat them. Scored on intrusions/content, not broken or LL-R |
| flip #1 (lived winner at gain .5) | read-side | ships (default) | the only working lever on D's breakage, and only on fetched turns (.361 vs .834 broken) |
| HD homeostatic dose (`_scratch_br/RANK.md` #2) | one gain per day set from held-out KL | **never run** (hedge, gated on DV-BR) | trades recall by day 40 (gain .25: R 2 vs 4) |

Also recorded: an A2-type night is not exemplar-free history. "Reply-only" rehearsal and teacher replies were both tried as GUARDS, never as
a recall carrier next to distillation.

## 3. Industry prior art (from model knowledge, no downloads, not re-read: check before citing)
| family | examples | what is shown |
|---|---|---|
| generative replay | Shin 2017 (DGR); van de Ven 2020 (brain-inspired replay: internal replay, soft targets, gating) | works on small vision benchmarks without stored data; weaker than exemplars at scale |
| distillation without exemplars | Li & Hoiem 2016 (LwF) | loses old tasks when inputs differ |
| exemplars + distillation | iCaRL 2017; DER / DER++ 2020 (stored logits + labels); CLEAR 2019 (replay + behaviour cloning) | a small real-exemplar buffer mixed with soft targets beats either alone. Standard, exhausted |
| rebuild from the buffer | GDumb 2020 | retraining from scratch on a balanced buffer is a strong baseline (our F1-nightly is this shape) |
| CLS fast/slow | FearNet 2018 (two nets + router); DualNet 2021; CLS-ER 2022 (EMA semantic memories) | dual stores with routing or EMA reduce forgetting on benchmarks |
| adapter merging / routing | task arithmetic, TIES, DARE, model soups, LoRA mixture/routing, O-LoRA, SLAO | merging/routing adapters is routine; interference grows with number merged |
| LM knowledge | context distillation (Snell 2022); propagation distillation (Padmanabhan 2023); SEAL; Allen-Zhu & Li 2023 (facts extract only if trained in varied paraphrases) | in-context teacher -> weights works for asked QA; verbatim-once text is poorly extractable |

Industry-exhausted, do NOT run as experiments: replay-vs-distill ratio sweeps as a finding; "exemplars + soft targets beats soft targets" as
a claim; LoRA merge/EMA/orthogonality comparisons; generative vs exemplar replay on recall benchmarks. Use these as plumbing only.

Unshown (the behaviour worth aiming at, joint and lived): a small LM brain that over a multi-week life (30+ nights) (a) keeps cued recall of
lived facts, including when the hippocampus misses, (b) keeps its speech from breaking or collapsing, and (c) uses told facts uncued, measured
with the store lesioned. (a)+(b) together at night 14 is not yet shown here either. (c) is at about zero in every arm we have run.

## 4. Ranked candidate fixes (judgment; nothing run)
| # | candidate | record status | expected effect and risk | novelty by behaviour |
|---|---|---|---|---|
| 1 | **Exemplar + dream night**: in the rebuilt adapters, give a declared share of the 480 steps (or extra steps) to episode replay CE, strength-weighted, next to deduped dream KL | never tried (both halves exist: `sleep.py` replay, `dream_nights.py`; exemplar-free rebuild was a design choice, risk R6 named it) | restores the reply-position carrier the dream night dropped. Risk: the same CE brings Dan's-voice breakage back; rebuild bounds accumulation but one night carried only R 2 at day 40 (F1) | method is industry plumbing (iCaRL/DER). New only if (a)+(b) hold together over weeks |
| 1b | variant of 1: episode CE masked to the news span (HFC `mask`) so the night never trains "write as Dan" from the turn start | mask KILLED for echo (A21), never scored on recall/broken | cheap, code exists, directly targets the 12-29 skeptic's named driver (CE over Dan's turn). Risk: HSW shows a mask can remove recall, check the masked positions hold the fact | same as 1 |
| 2 | **Two adapter sets routed by the hippocampus**: D-style episode adapters at gain .5 only on lived-winner turns, dream (or no) adapters otherwise | never tried as two sets; neighbours KILLED: erm_r / HIL (licensed gain = dose), speaker switch B11 (content 41 vs 69), S0 of FearNet-like routing is industry | on cued probes (24/24 fetched) recall is D's path by construction; unfetched turns get the low-breakage set. Fetched turns keep D's .361 broken, so it cannot reach DD's .06. Two nights' compute. Retrieval-gated: weak against the owner's uncued goal | low to medium: recall-gated adapters are known; no new behaviour unless (c) appears |
| 3 | **F1-nightly** (rebuild with episode replay only, no dreams) | never run; kept as DV's mechanism split | the control #1 needs: says whether recall needs accumulation or only exemplars. Risk: D's recall may come from 13 accumulated nights | none (GDumb shape); run as an arm, not a lever |
| 4 | **Weight merge / small dose**: episode adapter x alpha + dream adapter (rank 16), or HD dose on D | merge never tried; HD never run; uniform write renorm KILLED (A9/A10) | no training, cheap on kept cp copies. Ablation says memory is distributed and follows norm (.72 at .4), so breakage and recall both scale with alpha. Bases differ (D has no reader): merge needs R2/DD adapters | none |
| 5 | **More extractable targets** (cued dreams per telling, paraphrase variety, fact-bearing targets) | DV-contrast in flight; own-QA night (q-night) LEAD then closed | keeps the store-free route and can move uncued use, which 1-4 cannot. About 10/169 targets used a fact; S0 failed, so the gain may be small on a 1.5B teacher | highest if it works ((c) is unshown); most likely to fail again |
| - | excluded as killed | uniform/selective renorm (A9/A10, DCR), keep bank (A12), lr/rank (A27), heard-only write (HSW), cue-licensed gains (erm_r, HIL), own-reply rehearsal (A2), priority reweighting (A11) | | |

Recommendation for the design step: #1b or #1 as the one build, with #3 as its control arm, bars on LL-R split by right-episode fetched /
not fetched (section 1), broken, identical-reply share and weekly. #1 cannot satisfy uncued use by itself; keep #5 as the separate open line.
Prerequisite to state in the design: D's recall was made by ACCUMULATED adapters over 11-13 nights; a rebuild has one night's dose.
