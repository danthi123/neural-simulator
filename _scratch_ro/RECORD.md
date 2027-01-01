# Record check: "right episode recalled, reply does not say it" (2027-01-01, read-only; HEAD 05d3650aa)

`tools/before_you_build.sh` ran, exit 0 (corpus current, main 7ccd8ef98). Its RAG hits were off-topic; the record below comes from
brain/research, brain/experiments/results, git log and _scratch_* notes. No model loaded, no GPU. Paths are under the worktree;
R/ = brain/research/, X/ = brain/experiments/results/.

## 0. What the artifacts say about the defect (recomputed here from the 12 life jsons, ON arm)
- In-life R rows: right episode (= recalled text holds an expect_key) 36/78; of those reply scored ok 6 (the _scratch_d1s note says 5 said,
  7 abstain, 24 other; a one-row scorer difference). In-life R total ok: ON 8, OFF 8.
- **inner_recollection fired 0/78 on in-life R turns and 0/150 on all lived '?' turns.** Max B* rho on those turns 0.435; bar 0.873
  (`brain/recollection.py` BAR_BY_SIZE, fitted 12-04 on short night-4 lives). Checkpoint intact probes: 4 fires / 510, all on qid p_d02;
  the silent drafts there were wrong ("Jaffa") or "I don't remember".
- **Even when it fires it does not carry the recalled episode.** `brain.py` `_blend_turn`: `delta = self._ir_read(draft)`; the frozen
  stream reinstates the slept brain's own silent DRAFT. The B* episode index only gates. B* also ranks its own raw-S0 top 8, not HWQ's pick.
  It was built and passed as a VOICE fix (12-17), not as an episode read-out. No bar or lesion on record tests it as a read-out.
- So the only route from episode to speech on these turns is `hippocampus.reinstate` (matrix-state delta, gain 0.5, carried state, slept
  adapters on).
- Right episode given, ok, by checkpoint (frozen-copy probes, six seeds): intact d14 10/18, d25 12/18, d40 6/42;
  consolidated-off d14 11/18, d25 4/18, d40 10/42. Descriptive only (different probes per day, small n).

## 1. Methods already tried
Status key: KILL/CLOSED = refuted as run (do not re-propose); NOT-FLIPPED = works partly, stays opt-in; UNDEFINED = never decided.

### 1a. Stronger or different reinstatement of the episode (the state-delta carrier)
| date | method | verdict | recorded root cause | file |
|---|---|---|---|---|
| 11-02/11-13 | reinstatement gain grid / refit per size | 0.5 at 1.5B; higher loops | over-strong trace | `brain/hippocampus.py` l.41; commit "gain-refit" |
| 11-13 | confidence gate on the fetch | not adopted | even the RIGHT episode costs answers in a slept cortex (23 vs 33) | R/2026-11-13-confidence-gate-1.5b.md; R/2026-11-23-biggest-defect-read.md |
| 12-03 | oracle fetch at gain 1, 2, 4, 8, 16 | gain raise does not help; >=4 worse | right fetch adds +1..+2 strict of 8; content mostly from adapters | R/2026-12-03-oracle-fetch-gain.md |
| 12-04 | wrong-fetch test (F05 / W05 / no recall) | MIXED | with slept synapses on, no-recall content = intact (68 vs 69); right fetch +8/96 | R/2026-12-04-wrong-fetch-test.md |
| 12-04 | raw-rank fetch + pretrained speaker | KILL | selection too weak, content 0 | R/2026-12-04-raw-rank-pretrained-speaker.md |
| 12-04 | B* selector (rho) | FAIL by letter; fetch 51 vs 20 right, replies did not move | read-out, not fetch | R/2026-12-04-bstar-confirm-prereg.md |
| 11-28 | residual-stream write of the telling (S1a, dense/sparse) | BARRIER-DEV | only the matrix-delta write leads (+7, ns); in-context text +12 | X/2026-11-28-translation-s1a-read.md |
| 12-19 | supersession gain 0.2 | KILL | refusals 0 -> 7 | commit 9f49d443b |
| 12-23 | SEQ-3 (multi-trace reinstatement) | KILL | strongest negative of the round | R/2026-12-23-lived-learning-round.md |
| 12-23 | habit_mismatch read-out (episode lift inside the slept net; context-aware-decoding class) | KILL | habit/persona not moved | same |
| 12-23 | comparator_write; corefer_supersede | KILL | no lever movement | same; _scratch_ll/MATH2_RESULT.md |
| 12-26/29 | every-turn reminding + ORACLE reinstatement (uncued use) | NULL (cause not isolated) | oracle UU .057; voice ~56% broken confounds it | R/2026-12-26-every-turn-reminding.md |
| 12-31 | wrong-winner ceiling / RGR tie rule | NULL | retrieval side, not read-out | _scratch_wn/ |

### 1b. What is stored (change the episode form)
| date | method | verdict | recorded root cause | file |
|---|---|---|---|---|
| 11-14 | lived episode (telling + own reply), oracle | NOT A LEAD (+7<10) | echoes 13->4, answers not up enough | X/2026-11-14-lived-episode-1.5b.md |
| 11-14 / 11-24 | lived_key (live; then slept life M1) | NO-GO, then KILL | told +0.33; KL guard | X/2026-11-14-lived-key-1.5b.md; X/2026-11-24-recall-voice-dev-read-1.5b.md |
| 11-14 / 11-24 | speaker_contrast on the reinstated delta (live; M2) | NO-GO, then KILL | oracle lead 64->84 did not reach live | X/2026-11-14-speaker-contrast-live-1.5b.md; same 11-24 read |
| 12-03 | RVT recall-time voice transform of the delta | Stage A 0/3 | adapters throw the owner resolution away | R/2026-12-03-rvt-amendment-and-prereg.md |

### 1c. Change the speaker / the state it speaks from (closest to this defect)
| date | method | verdict | root cause | file |
|---|---|---|---|---|
| 12-04 | speaker switch (B* fire -> frozen speaker, carried state) | KILL | carried 15/74 vs fresh 37/74: conversation outweighs the trace | R/2026-12-04-speaker-switch-prereg.md |
| 12-04/08 | **recollection_boundary plain/guard: fresh event + episode** | CONFIRMED in battery (content 32->39, direct right 18->35; listener 0->24; sham shows the EPISODE carries); weekly FAIL (26 vs 31/36, own name) -> NOT-FLIPPED | B* fires on own-name questions; no self/other tag | R/2026-12-04-recollection-boundary-{,confirm-}prereg.md |
| 12-08 | boundary "owner" (surface owner probe) | A PASS, B FAIL -> opt-in | probe codes surface, not owner | R/2026-12-08-owner-matched-recall-prereg.md |
| 12-08 | boundary "selfmon" (draft-gated) | A/B PASS; blind weekly a wash -> NOT-FLIPPED | fires on open questions; engagement unlogged | R/2026-12-08-selfmon-gate-prereg.md |
| 12-08 | owner_recall on / self boundary | A FAIL / not flipped | own name = carry-over | R/2026-12-08-owner-filtered-recall-prereg.md |
| 12-17 | inner recollection IR (draft re-read as trace) | NARROWED (helps s44/s100, -3 R elsewhere) | frozen speaker loses adapter content | R/2026-12-17-voice-wall-research-round.md |
| 12-17 | ungated per-token blend | STOP (intrusions) | draft blurts on open turns | same |
| 12-17 | B*-gated blend | Step 0 PASS; six-seed life_weekly NARROWED (form only; s43 identity swaps); shipped inside flip #1 | voice-avoiding bare names, no new content | same; HANDOFF |
| 12-19 | blend off diagnostic | blend +10 R on weekly items, 0 on update | stale value is the slept habit | commit 5740f4431 |

### 1d. Conversation carry-over / own-reply self-reinforcement (the in-life geometry)
| date | method | verdict | recorded root cause | file |
|---|---|---|---|---|
| 11-16 | no-repeat / reply monitor / reply-only rehearsal | NO-GO or not flipped | attractor stays in the state | X/2026-11-16-reply-*.md |
| 11-16 | flat own_gain; carry penalty | NO LEAD | loses who is speaking | X/2026-11-16-own-gain-probe.md |
| 11 / 12 | own_decay (beta .5, .25) | KILL | empty replies | commit 5c5a4b6af |
| 12-08 | MASK cue-addressed own-voice read mask | KILL-0 | no better than random/energy-matched | X/mask_step0/ |
| 12-25 | carry_state (persist working state) | DEFECT / killed as method | broken replies +.40..+.48 | R/2026-12-25-teaching-uncued-use-design.md |

### 1e. Voice/owner via sleep or tags (wrong-voice half)
| date | method | verdict | recorded root cause | file |
|---|---|---|---|---|
| 11-26 | voice split | UNDEFINED | - | X/2026-11-26-voice-split-read.md |
| 11-26 | context distillation into adapters (voice ceiling) | UNDEFINED (report: fewer answers, more refusals) | - | X/2026-11-26-voice-ceiling-read.md |
| 11-27 | source tag; oracle source direction | NO-ENGAGEMENT; CLASS-CLOSED | a SOURCE label is not OWNER | X/2026-11-26-source-tag-read.md; X/2026-11-27-voice-direction-ceiling-read.md |
| 12-03 | HFC heard-frame consolidation | KILL | relocates | R/2026-12-03-heard-frame-consolidation.md |
| 12-08 | owner codes D1-D3; learned owner tag | PASS-WEAK; skeptic REJECT, not built | frozen cortex codes surface | R/2026-12-08-self-other-tag-research-round.md |
| 12-24 | B1-IDH identity homeostat | KILL at tau=ln2 (never fired) | defect sits in cortex + carried state | R/2026-12-24-recall-and-perspective.md |

### 1f. Gating expression / adapters (mostly blurting; touch read-out)
12-04 CEX KILL-0; 12-11 CDS STOP; 12-13/15 ERM/HIL KILL (K2); 12-15 SBL 0b PASS then Step 1 weekly KILL (reworded told question never
licensed); 12-16 CRM pre-read STOP; blurting arc PARKED (23 levers, R/2026-12-16-blurting-stocktake.md).

### 1g. Reader / cortex training (do not re-propose, per task and record)
| date | method | verdict | recorded root cause | file |
|---|---|---|---|---|
| 12-25 | reader v1 (rank-8 LoRA) in context / lived / weekly | LEAD-NARROWED / lived DEFECT / role swaps | R/2026-12-25-teaching-uncued-use-design.md |
| 12-25 | reader v2 | FAIL-WEEKLY | same |
| 12-31/01-01 | MX mxr/mxn merges | EXPLORE 2 seeds; mostly pronoun wins | _scratch_mw/REPLY_AUDIT.md |
| 01-01 | reader2 branch R | NO-FLIP (unseen mean dR +1.00 < 1.5) | _scratch_mw/armR/STAGE1_RESULT.md |
| 12-29/31 | dream nights DD / MX | PARTIAL: fixes broken replies, loses cued recall; stack screen KILLED | HANDOFF; R/2026-12-29-broken-replies-diagnosis.md |
| 12-25 | scale 1.5B -> 7.2B (uncued use from in-context text) | cortex-limited (.04-.15 vs .40) | R/2026-12-25-uncued-use-decomposition.md |

## 2. Prerequisites the read-out step assumes (brain/PREREQUISITES.md)
| assumed by "reinstated episode -> spoken answer" | status |
|---|---|
| one-shot store + cued reinstatement (Episodic recall) | present (code substitute for DG/CA3) |
| semantic cue; separation of near-duplicates; sequence/time context (Episodic recall / Selection) | MISSING (HWQ partly covers selection; long-life wrong_fetch 240/406) |
| self/other tag on memories (Self and identity; Theory of mind NOT-READY) | MISSING |
| working memory gating: hold/release, trace can outweigh running context (Working memory) | MISSING ("no gating"; speaker switch shows it) |
| metacognition: confidence -> commit/hedge/ask routing | MISSING (only fixed thresholds; in-life abstentions 12 vs 4) |
| consolidation that keeps the speaker intact (Sleep / Lifelong NOT-READY) | MISSING: adapters accumulate, replies break (12-29) |
| salience, re-telling strengthens the same trace (Memory strength) | MISSING |
| a learned reader for a reinstated matrix delta | Not listed in PREREQUISITES (my observation): the cortex is pretrained on text and never learned to read an added delta; in-context text reads better on record (S1a), but text-in-context is a declared-scaffold/RAG-boundary route |
| inference from the episode (oblique questions: "what's he taking them in") | Not listed; my observation: several long-life probes need reference resolution or inference, so key-in-episode overstates what a direct read could give |
Readiness: a failure here with these missing is an expected failure of the method, not a verdict on the capability.

## 3. Do NOT re-propose (refuted as run)
Reader/LoRA merge variants; higher reinstatement gain; lower supersede gain; speaker_contrast; lived_key; RVT delta transform;
learned/injected SOURCE tag or oracle source direction; HFC mask; speaker switch into a CARRIED state; own_decay / own_gain /
carry penalty / reply monitor / no-repeat; MASK; CEX; CDS; ungated blend; SEQ-k; habit_mismatch; comparator_write;
corefer_supersede; carry_state; IDH at tau=ln2; tuning the existing every-turn reminding gain/z.
NOT refuted (do not treat as dead): fresh-event recollection boundary (confirmed opt-in; blockers are the gate and own name);
B*-gated blend (shipped, but inert in long life).

## 4. Not found on record (gaps, searched as above; not proposals with evidence)
- Why B* never fires in a long life (rho max 0.435 vs 0.873): no calibration or read on long lives. The bar row is short-life only.
- Gate engagement differs by setting: the 12-17 six-seed life_weekly fired on 11-14 of 30 probe rows per seed; the long life fired on 0
  in-life turns. No record explains or flags the drop (the 01-01 skeptic noted only the low fire count at intact probes).
- A read-out arm where HWQ's own lived take (not B*) opens a fresh event holding the episode, in a long life: not run. It is the
  recollection boundary with a different gate; its known failure (own name, open questions) must be in the bar.
- Oracle-right-episode cued read-out on long-life probes with arms carried/fresh x adapters on/off: not run. The existing rows only give
  the carried, adapters-on cell (6/36) plus the confounded checkpoint table above.
