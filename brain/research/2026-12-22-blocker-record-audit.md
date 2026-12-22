# Blocker record audit (2026-12-22)

What this is: a check of five blockers (B1-B5) and four side claims, taken from a conversation, against the project
record. It is a synthesis of four reader passes, each checked by a verifier. Only verified claims are used here. Where a
verifier corrected a reader, the corrected form is used and marked "(corrected)". Numbers a verifier could not re-open are
marked "(unverified number)". No edits, no runs. Not committed.

Where to look: new-core paths are relative to this worktree, `_scratch/wt-mixday` (branch `claude/gain-refit-1113`,
HEAD a4c0b5908). Old-track paths (`research/findings/`, `docs/`, `webapp/`) read the same in both trees.
`docs/RETRACTED.md` has no row for any `brain/` document, and none of the old-track sources used below is retracted
unless this file says so.

Important scope note: default flip #1 (7529574c7, HWQ recall) exists **only** on `claude/gain-refit-1113` and its
remotes. `git merge-base --is-ancestor 7529574c7 main` returns 1, and main..branch is 612 commits. Anyone reading `main`
sees the pre-flip brain.

---

## 0. Corrections first (conversation claims the record contradicts or does not support)

| # | Conversation claim | What the record says | Evidence |
|---|---|---|---|
| K1 | B4: "richer or longer lives were never tried" (already marked SUSPECT) | **Wrong.** A six-seed, 15-night life with nightly sleep at 1.5B ran twice: TEST v1 on 11-21 and test2 v2 on 11-28 (18 lives). Shorter 7-night M-scale lives also ran on 11-20 (s315-s318, SAB killed as registered), as did a 7-day Stage 0. What was never run: anything past 15 nights, a free-form (unscripted) life, or a life with a recurring cast. | `brain/ARCHITECTURE.md` §4 '12-14 milestone: PARTLY MET' (l.101); `brain/research/2026-12-03-milestone-1214-call-prereg.md`; `brain/experiments/results/2026-11-28-test2-read/VERDICT.md`; `brain/experiments/results/2026-11-20-life-mscale-sab-1.5b.md`; `brain/experiments/results/2026-11-19-life-stage0-1.5b.md` |
| K2 | B4: "a 'day' = one scripted session of ~5-15 user turns" | **Close, slightly low.** Rebuilt with `life.build_life(seed=42, days=15, split='test2')`: 146 user turns over 15 days. Per day: [8,15,11,8,10,8,7,10,8,7,24,7,8,8,7], about 10 on average, range 7-24. The design doc said about 14 a day. The headline `life_weekly` has 8 turns on day 1 and 8-10 on day 2 (16 lived turns per seed). | `brain/eval/life.py` build_life (re-run by verifier); `brain/research/2026-11-19-multiweek-life-design.md` l.62-64; `brain/research/2026-12-17-life-weekly-spec.md` |
| K3 | "A larger cortex (3B-7B) was never checked" | **Partly wrong.** A 2.9B RWKV-7 (G1L) was measured as a bare cortex four ways (see B3 and §4). It was never run through the full brain (sleep, hippocampus, a life). Nothing above 2.9B was run. Mentions of 7B/13B in `brain/` are literature only. Whether 2.9B fits a 3090 with sleep is itself unverified. | `brain/experiments/results/2026-11-16-onset-2.9b.md`; `brain/experiments/results/update_s00/update_s00.json` l.43, 829; `brain/experiments/results/2026-11-17-incontext-abstain.md`; `brain/research/2026-12-01-qkey-read.md` l.224-243; `brain/research/2026-12-16-blurting-stocktake.md` l.221 ('2.9B fit on the 3090 is unverified'); `ls ~/models/rwkv7` (0.1b, 0.4b, 1.5b, 2.9b only) |
| K4 | "Porting old binding mechanisms was never tried" | **Partly wrong.** Commit d527aca04 (11-27) built two ports into brain/, both default OFF: `brain/dg_separation.py` ("a code substitute for DG -> CA3") and `brain/source_monitor.py` (efference-copy tag). Fable reviews said DO-NOT-RUN as built. DG-style recoding was later tested on the assembly tie (12-20): the lure gate passed its Step 0a bars (620373bfb), then a refuter KILLED it (624278109), and DG expansion plus k-WTA was inert on update vs sibling. **Right for:** FHRR/VSA, the slot binder, the delta-rule binder, the Hebbian fast-weight binder and the entity-instance barcode. None was ported as code; brain/ imports nothing from `sim/`, `research/` or `webapp/`. | `brain/dg_separation.py`, `brain/source_monitor.py` headers; `brain/research/2026-11-27-fable-review-dg-port.md`; `brain/research/2026-11-27-fable-review-source-monitor-port.md`; `brain/research/2026-12-20-dg-separation-design.md` ('RESULT', 'Refuter verdict'); grep over brain/ (verifier, no hits) |
| K5 | B1: "the cortex cannot really learn from experience" | **Overstated.** Gradient sleep on rank-8 adapters does write experience into the cortex (it is a declared scaffold, not "no learning"). The recorded problems are different: (a) it is not local or biology-like; (b) over a 15-night life it degrades the language model (KL at night 15 is 12.8-17.2x night 1 on 6/6 seeds; held-out NLL about 2.0 -> 3.8-4.25 (unverified number); intact collapsed on 3/6 seeds before night 10 under the literal kill reading); (c) the slept write is keyed on the sentence frame, not the entity, so siblings interfere (cortical-write class closed, 6 levers). | `brain/SCAFFOLDS.md` l.10; `brain/experiments/results/2026-11-21-stage1-registered-test-1.5b.md` l.35; `brain/ARCHITECTURE.md` l.101; `brain/research/2026-12-17-entity-key-design-round.md` §1, §10-11; commit 74e4703ac |
| K6 | B1: "local biology rules failed the 12-12 gate" | **Right on outcome, wrong on framing.** (1) The gate was called MISSED early on 12-02 under owner delegation (410106024), not failed on 12-12. (2) Rules were tested only at 0.1B and 0.4B, mostly on one dev seed (7), and never at 1.5B. (3) At 0.1B the gradient reference itself sits at the floor under the honest scorer, so "half of gradient recall" could not be read there. The miss is partly an instrument and scale limit. It is a verdict on six methods, not on local learning. | `brain/ARCHITECTURE.md` §4 l.97-116; commits 410106024, ab840e9c5 (0.1B six-seed: local 0.17/12 vs gradient 3.83), dffd7ef37 (0.4B s7: 4/12 at drift 2.75x cap), 5abbd05dc; `brain/research/2026-11-28-local-rule-research-round.md` §1 |
| K7 | B2: "no entity-identity code" | **Confirmed, but incomplete.** There is no experience-built entity code, and the doc names it as the missing prerequisite. Since then: retrieval-side flip #1 (HWQ) picks the right episode about 95% of the time vs 25% shipped (branch only, see scope note). The assembly tie is opt-in and passed DEV/TEST2 but failed test3u 0/6. One read-only cortex read (WRB C3, k_in at the entity token, layer 4) separates siblings on s42 and nearly on s43. The old track did have an entity-instance layer (6/6 GO, tiny vocab), but only in a research console, never in production chat. | `brain/research/2026-12-20-entity-identity-research.md` l.23, 108, 'Bottom line'; HANDOFF.md l.13-18, l.23-24; `brain/research/2026-12-20-asm-test3u-prereg.md`; `brain/research/2026-12-17-entity-key-design-round.md` l.176-179; `research/findings/2026-06-27-tier1-entity-instances-GO.md`; grep of entity_instance_layer (only `research/runners/first_chat_console.py`) |
| K8 | B3: "persona refusals" | **Supported, with a qualifier.** Refusals appear whenever the brain's own weight is lowered. Hippocampus-led recall with adapters off refused told facts 20/180 vs 0 elsewhere (eeeda3cea). Supersession gain 0.2 took refusals 0 -> 7 (9f49d443b). At gain 0.5, CONFIRM 4 had refusals 0. The refusals are held down by a gain setting, not removed by a mechanism. Whether the RWKV G1 checkpoint is instruction-tuned is UNKNOWN from the record. | commits eeeda3cea, 9f49d443b; HANDOFF.md l.14; `brain/research/2026-12-19-supersession-step0.md` |
| K9 | B3: "user-voice answers" are caused by the brain's own learning | **Partly wrong.** User voice is largely pretrained. Raw cortex 62/336 vs hippocampus-off slept 68/336 (+0.018, CI [-0.038, 0.078]). The raw cortex has a content-free "My X is called" frame prior. Night replay adds to it: slept adapters carry the user-voice form, and 18 of 19 voice errors persist with the hippocampus off. | `brain/research/2026-11-27-fable-review-source-monitor-port.md` l.7; `brain/research/2026-12-17-voice-wall-research-round.md` l.15-41 |
| K10 | B3: "terse replies" | **Known and recorded**, not an open discovery. "Terse bare-name answers" is a listed caveat of flip #1. The six-seed voice-blend run showed all 30 changed replies were a change of FORM (user voice -> bare name "Pixel."). | HANDOFF.md l.18; commit e3721a96f |
| K11 | Old track: "slot binder ... many GO 6-seed" | **Needs narrowing.** The slot binder production gate was 6/6 GO at N=32 facts only. N=128 was NOT-YET, N=404 was impractical, and the gate does not license a default flip, so it stays opt-in. Its earlier "self-organizing / compositional" claim was retracted by commit 123f74144 ("RETRACTION #8": localist indices, host arithmetic). That retraction is **not** registered in `docs/RETRACTED.md`. | `research/findings/2026-09-25-slotbinder-production-composer-gate-GO-6seed-n32.md` l.27-31, 99-108; `webapp/server.py` l.3871, 3901; `git show 123f74144` |
| K12 | Old track: "FHRR-VSA binding" as a working binder | **Partly wrong on role.** FHRR (RF phasor, D=128) is the bulk-LTM shard composer (78,857 facts), with host `np.conj` unbind and host `argmax` cleanup. The spiking replacements exist but are not wired. The chat composer default is `onebrain`, not RF. The record calls FHRR a "principled idealization", not a learned binder. | `docs/PRODUCTION_INTEGRATION_LEDGER.yaml` row semantic-recall (l.358-379); `webapp/server.py` l.3868-3901; `research/findings/2026-06-06-composer-vsa-idealization-known-limitation.md` |
| K13 | Old track: "DG-CA3 spiking retrieval" | **Wrong as a binding or separation claim.** The DG-CA3 fact-shard index is a latency mechanism (about 402x faster, parity with a full scan), de-risk only, "NOT a production flip". The CA3 07-18 "6-seed GO CLOSED" is retracted in-file (self-sustaining-attractor artifact). The earlier DG/CA3 cortex cleanup arcs were NEGATIVE. | `research/findings/2026-09-05-onebrain-fact-shard-dg-ca3-sublinear-spiking-retrieval-derisk-GO.md` (unverified numbers); `research/findings/2026-07-18-gap5-ca3-functional-completion-CLOSED-6seed-GO-learned-attractor.md` (status: retracted); `research/findings/2026-06-10-cortex-DG-CA3-cleanup-NEGATIVE.md` |
| K14 | Old track: "metacognition & source monitoring ... GO" | **Mostly wrong for source monitoring.** "Which of N sources told me" was NEGATIVE across many variants. The v6/v9 calibration GOs were instrument artifacts (retracted 08-06). What is GO is narrower: a 2-way perceived-vs-generated trace, and a 1-bit self/other agency tag (370 neurons, plasticity OFF). In production, `known_fact_record` is always labelled PERCEIVED by the host. Metacog is wired and ON, but the host-share panel classes it as host-owned and replaceable. | `docs/RETRACTED.md` l.12, 16, 24, 28; `research/findings/2026-08-11-source-monitor-competitive-encoding-heterosynaptic-LTD-fixes-weak-encoding-crux-6seed.md` (5/6); `research/findings/2026-08-01-agency-authorship-tag-corollary-discharge-source-monitor-6seed-GO.md`; `research/findings/2026-10-04-stage1-host-share-RESULT.md` l.32 |
| K15 | Old track: "host code made most decisions in conversation (10-04 host-share)" | **Supported, but only for named seams.** 10-02 baselines: measured seams have host share 0.958, call-graph seams 0.844 (six seeds; the "10-04" is a review date). The 10-04 Stage-1 file: C2 panel 1.000 (n=48) and C3 0.967 (n=30). Both cover a handful of named seams, not a whole-system percentage. Replies were identical across seeds, so six seeds replicate one reply-level outcome. | `research/findings/2026-10-02-host-share-baselines-RESULT.md` l.20, 31, 33, 52; `research/findings/2026-10-04-stage1-host-share-RESULT.md` l.35, 55 |

Internal corrections to the reader passes (not conversation claims, kept so they are not re-made):

- "Forgetting was never built" is stale. Silent replay (faf703bbe, KILL: savings +0.000 on s7/s8), SSR (VOID), RGR
  (15c0fb63f, KILL) and UGE-CR (eba3a2c79, STOP on F2) all ran on 12-09 and 12-10. Forgetting by retirement works at
  Step 0. What fails is savings and content-selectivity.
- 2.9B in context invents **less** than 1.5B (13 vs 19 of 48; `2026-11-17-incontext-abstain.md`), not "13 vs 11".
- The voice-wall count is 19 of **57** intact misses; the doc flags one unaccounted miss (`2026-12-17-voice-wall-research-round.md` l.24, 95).
- `dk_s0a` reads VOID (sanity failed), not STOP (`brain/experiments/results/dk_s0a/`).
- The CLAUDE.md condense commit is 2c88f556f, not 577eddb1e.
- Episodic memory is borderline in the ledger's adequate-probe text but is not in its `borderline_seed_dependent` field.

---

## 1. Per blocker: what was tried

### B1. Cortex learning from experience

- **Current mechanism.** Sleep is gradient descent on rank-8 low-rank adapters, a declared scaffold (`brain/SCAFFOLDS.md`
  l.10). At 1.5B it runs lr 5e-4, 480 steps a night, KL 3 (`brain/ARCHITECTURE.md` l.42). Fast memory is a state-delta
  hippocampal store plus a delta-rule matrix memory in the cortex (`ARCHITECTURE.md` l.12-13, 61). This is wired into
  conversation: it is the live brain.
- **Local rules, 11-27 to 12-02.** Tried: v1, SHY, v2, v3, v3q, and three-factor T1/T2. Every rule recalled 0-2 of 12
  facts (`ARCHITECTURE.md` l.106-109).
  - 0.1B six-seed screen: NEGATIVE, local 0.17/12 vs gradient 3.83 (ab840e9c5).
  - 0.4B seed-7 sweep: 4/12 at drift 2.75x the cap; random feedback diverges (dffd7ef37).
  - Diagnosis: credit-map cosine to the gradient update was 0.012-0.036 (5abbd05dc). Local updates equalled shuffled
    updates; replay loss was 2.27 vs 0.17 for gradient (`brain/research/2026-11-28-local-rule-research-round.md` l.13).
  - None of these was ever wired. The 12-12 gate was called MISSED on 12-02, and the local rule moved to the 2027-Q1
    spiking-substrate step (410106024; `ARCHITECTURE.md` §4). A later DRAFT KV-write candidate exists (6c64ba125);
    its outcome is UNKNOWN.
- **Consequence of the scaffold (the larger B1 problem in the record).** The 15-night life degraded the cortex. KL rose
  12.8-17.2x by night 15. Readers preferred the untrained both-off cortex on 6/6 seeds at week 3 (unverified number).
  The cortical-write class on sibling interference was closed after six levers: replay priority, rank 64, AEW key-credit,
  WRB readout key, ELW entity-locus write, and lr 1.25e-4 (74e4703ac; `2026-12-17-entity-key-design-round.md` §10-11).
  Root cause recorded: the shared low-rank store learns "this frame predicts the newest value" whatever the key, locus,
  rank or credit. Sibling transfer was at least the own gain in every arm: 1.19 and 1.44 nats per nat.
- **Old-track learning rules.** STDP, R-STDP, three-factor, deep credit on the spiking bridge and e-prop all failed or
  stayed partial at small scale. The 08-01 e-prop closure is superseded. BTSP is a one-shot store, not a general learner
  (`research/findings/2026-05-04-bio-PoC-VERDICT-stdp-fails.md`, `2026-05-05-three-factor-VERDICT-fails.md`,
  `2026-07-07-deep-credit-onbridge-spiking-6seed-does-not-train-at-cheap-scale.md`; numbers in these files are
  unverified, but the e-prop superseded status is verified).

### B2. Entity identity, siblings, supersession, "only the user told me"

All of this is new-core work from 12-14 to 12-20, at 1.5B. About 18-20 distinct attempts; this is the readers' tally
from per-arc counts, approximate.

| Date | Method | Verdict | Wired? | Ref |
|---|---|---|---|---|
| 12-17 | Cortical-write class (6 levers) | all stopped, class closed | no | 74e4703ac, 139acb45c, b6d08782d, afb0e7680, dbf35c13d, d49d9a9a7 |
| 12-17 | WRB C3 read-only (entity-token k_in, layer 4) | separates siblings s42 (WIN 0.87, FALSE 0.04), nearly s43 | no (read only) | `2026-12-17-entity-key-design-round.md` l.176-179 |
| 12-17 | EIX token-level episode index | STOP (TOP1 0.69 < 0.8, FALSE high) | no | 955ec84e9 |
| 12-17 | Update detector: L1 supersession at write, OQR, APE | all STOP | no | 35834e872, 0979601b7, e3721a96f |
| 12-17 | S0-0 in-context update comprehension | PREREQUISITE MISSING (1.5B fwd 8/12, swap 3/12; 2.9B 3/12, 0/12); post-hoc 1.5B mostly reads it, so the failure is memory | n/a | fca611ffc; `update_s00.json` |
| 12-18/19 | HWQ hippocampal episode choice (hwq_led, gain 0.5, B*-gated blend) | CONFIRM 4 PASS: dev dR +4.69 6/6, test2 +5.25 6/6, swaps 0, refusals 0 | **yes, default flip #1, branch only** | 7529574c7; HANDOFF.md l.13-18 |
| 12-19 | Supersession gain 0.2 | KILL (update 44->43, refusals 0->7) | no | 9f49d443b |
| 12-19 | BTT boundary-tail trace | STOP | no | 25091d663 |
| 12-19 | #291 "says it doesn't know": mm trigger, feature-rule search, K1 owner read (AUROC 0.75/0.76 vs 0.95) | PARKED | no | HANDOFF.md l.20-22; `brain/experiments/results/dk_k1/k1.md` |
| 12-20 | Assembly tie ("same slot, newer wins") | CONFIRM PASS DEV/TEST2, test3u FAIL 0/6 (0 living-phase fires) | opt-in only | 944389ca8; `2026-12-20-asm-test3u-prereg.md` l.11, 184 |
| 12-20 | Assembly replay priority | KILL (update -3, R -4) | no | e9492ff26 |
| 12-20 | DG lure gate | Step 0a GO, then refuter KILL (template detector, 0 sibling discrimination) | no | 620373bfb, 624278109 |
| 12-20 | 363 frozen-cortex read configs | best min AUC 0.68; layers 8-24 carry category + frame, not entity | no | `2026-12-20-entity-identity-research.md` l.20, 23, 108 |

- **Named missing prerequisite.** An experience-built entity/slot identity code
  (`2026-12-20-entity-identity-research.md` 'Bottom line'). The Rank-1 next lever is a familiarity-weighted re-mention
  guard; it is designed and not run (l.181, 242).
- **Owner / source line.**
  - Source-tag screen (11-26): NO-ENGAGEMENT (`brain/experiments/results/2026-11-26-source-tag-read.md`).
  - Owner-code D1 (12-08): crossed transfer 0.000, so the frozen cortex codes surface, not owner.
  - Learned owner tag: skeptic REJECT, not built (e7b4b013c). The voice/carry-over line stopped (7c3e013eb).
  - Ref: `brain/research/2026-12-08-self-other-tag-research-round.md` l.314-330.
- **Old track.**
  - The entity-instance layer (6/6 GO, tiny vocab) lives in a research console only.
  - Supersession is host-parse exact-SVO in-place update (ledger rows reconsolidation l.591, noncontradiction-gate l.580).
  - No old-track sibling-confusion test was found by filename.

### B3. The pretrained prior fights the brain

- **Voice, before the 12-17 reopening.** About 7 levers stopped by 12-08:
  - lived_key and speaker contrast: KILLED 11-24.
  - Source tag: NO-ENGAGEMENT 11-26.
  - Voice-direction ceiling: CLASS-CLOSED 11-27 ("knows" 43->36).
  - RVT recall-time voice transform: Stage A 0/3 on 12-03 (unverified number).
  - Speaker switch: KILL 12-04.
  - MASK: KILL-0 (4b28628e4).
  - Self boundary: no flip (24938815d).
  - Owner tag: rejected (e7b4b013c).
  - Ref: `brain/research/2026-12-08-self-other-tag-research-round.md`; files in `brain/experiments/results/2026-11-2*`.
- **12-17 reopening (owner, new method class).** Inner recollection, then a B*-gated blend. The blend rode into flip #1.
  The six-seed voice blend alone was NARROWED: all changes were form, s43 had identity swaps, mean +1.33 < 1.5
  (e3721a96f). Voice is now **avoided** (bare names), not made correct
  (`brain/research/2026-12-17-voice-wall-research-round.md`).
- **Persona refusals.** See K8. The 11-28 fresh-refusal probe reports the pretrained model alone at an extended refusal
  rate of 34% on s44 (unverified number; `brain/experiments/results/2026-11-28-fresh-refusal-probe/summary.md`).
- **Stock self-reply leaks.** Prior-driven content leaks:
  - "you're Dan" / "my name is Nova" in about 24% of non-identity replies at nights 10 and 15 (unverified number;
    `2026-11-21-stage1-registered-test-1.5b.md`).
  - A fox named "Pixel" 12/12 on dev (`2026-11-19-multiweek-life-design.md` §1).
  - Never-told invention E_never stays about 3 in every arm (HANDOFF.md l.18).
- **Old track.** It never faced B3 in this form. Its speech surface was off-bridge Qwen2.5-0.5B or templates, and
  neural-render was PARTIAL/PARTIAL/OFF (`docs/PRODUCTION_INTEGRATION_LEDGER.yaml` row neural-render l.274).

### B4. Lives are small

- **Ran.** The 15-night six-seed life (twice), the 7-night M-scale lives, the 7-day Stage 0, and `life_weekly`
  (3 lived days, 2 nights, 13 scored items, 15-20 GPU-min per seed). Refs: K1; `brain/eval/life_weekly.py` l.4;
  `2026-12-17-life-weekly-spec.md` l.8, 76.
- **Size of the 15-night life (test2, s42).** 146 turns: 68 tell, 8 incident, 30 small, 15 greet, 15 sameday,
  10 remention. The ledger holds 70 items: 28 filler, 16 A/B, 8 incident, 6 H, 6 E, 6 near-duplicates.
  - H items are told on day 1 and re-asked two per day on days 3, 5, 8, 11 and 14 (`brain/eval/life.py`
    H_REMENTION_DAYS).
  - Most facts are told once. User text is teacher-written bank text.
  - The entity doc says today's lives are 1-3 days with each entity mentioned once or twice, too few co-references to
    build paraphrase coverage (`2026-12-20-entity-identity-research.md` l.167).
- **Never run.** A month-long life (planned in `brain/PREREQUISITES.md` 'Lifelong learning', l.170-181, listed as
  missing), free conversation, or a recurring cast.
- **Forgetting.** P0 was NOT VALID 0/6 on both 15-night reads. No code path removed an episode, and replay retrains every
  item each night (`brain/research/2026-12-09-forgetting-research-round.md`). Later Step 0s: see internal corrections.
  The forgetting build is the owner-named NOW item, PAUSED 12-20 (HANDOFF.md l.25).

### B5. Tests too small or noisy

- **life_weekly.** The headline LW-R is out of 13 items. sleep_seed alone swings R by up to 6 per seed (six-seed sums
  33/42/43); E is stable at 11-14. The project responded with null bands and A2 EXPLORE on s42+s102 (HANDOFF.md l.12).
- **12-14 instrument.** Only partly decoy-checked; the language guard failed in both reads (`ARCHITECTURE.md` l.101).
  v2 null false-pass rates were 0.525 (TRF-K) and 0.105 (TRF-C) (unverified number;
  `brain/experiments/results/2026-11-28-test2-read/null_B.md`). The label-shuffle the design required was never built.
  P0 was decided on 2-4 items per age bin.
- **Old weekly.** Saturated at 14/14 on 11-26, 11-27 and 12-14, with two keys being permanent seeded self-episodes
  (`2026-12-17-life-weekly-spec.md` §1).
- **Old track.** Six seeds replicated one identical reply (K15). Many 6-seed GOs were on toy scales: 370 neurons, N=32
  facts, 256 codes, n_ca3=2000.

---

## 2. Old-track mechanisms per blocker: real status and port plausibility

Port plausibility is **my judgment** from the recorded status, not a recorded verdict.

| Mechanism | Blocker | Real status | Port plausible? |
|---|---|---|---|
| Entity-instance layer (type code + sparse per-instance barcode, DG-style overlap rejection) | B2 | 6/6 GO, tiny vocab, numpy; wired only in `research/runners/first_chat_console.py`; extraction was host parse (`2026-06-27-tier1-entity-instances-GO.md`) | **Most plausible of the set.** The barcode could key a hippocampal tie on the entity-token state, where WRB C3 shows the entity is still distinct. Entity extraction would be a declared scaffold. Never tried. |
| Delta-rule role-filler binder (gap2) | B2 | 6-seed GO, 256 codes, write is host numpy, "NOT-WIRED" (`2026-08-26-gap2-...-6seed.md`, `2026-08-25-...-NOT-WIRED.md`) | Overlaps the cortex delta-rule memory already in brain/. Adds little unless role slots are given. |
| Hebbian fast-weight referent binder (RUNG6c) | B2 | 6-seed GO, penalty 0, tracking 0.525, host argmax (unverified numbers) | Low to medium. Needs slots and host cleanup. |
| Slot binder (SlotBinderComposer) | B2 | 6/6 at N=32, opt-in; self-organizing claim retracted (123f74144) | Low: localist, host arithmetic. |
| FHRR / RF phasor | B2 | Bulk-LTM default with host unbind/argmax; "idealization"; learned binders failed on correlated codes (0.111 held-out, `2026-06-11-...-NEGATIVE-ON-CORRELATED.md`) | Low as brain-native. It works only with given roles and fixed algebra, which is the open question itself. |
| DG pattern separation (replay DG separator, DG-CA3 index) | B2 | Separator halves false recall on a toy LIF; DG-CA3 index is speed only; a brain/ code substitute exists and was inert, because its input rows carry no entity | **Already tried.** Separation cannot add entity information the input lacks. It is worth revisiting only on entity-token input. |
| Source monitoring (which of N) | B2 | NEGATIVE; v6/v9 retracted | Low. |
| Perceived-vs-generated trace, agency tag | B2/B3 | GO, 2-way / 1-bit, toy; production label supplied by host | Effectively already tried as `brain/source_monitor.py` and the owner tag; outcome of the efference-tag screen UNKNOWN. |
| Metacog monitor | B5/B3 (abstention) | Wired ON, host-owned per host-share | Nothing to port; the new core has B*-gated z abstention. |
| BTSP / CA3 episodic | B1/B2 | Wired ON, a topic-discussed gate, 430-510 s/topic on numpy (unverified number), conversation-scoped | ARCHITECTURE rule: port only if a test needs it (`ARCHITECTURE.md` l.62, 99). |
| STDP / three-factor / e-prop / burstprop | B1 | Failed or partial at small scale | Already re-tried in new form at 0.1B/0.4B (B1 above). |

The catalog's D.12 (pattern separation) still reads "missing" for the old sim
(`~/Projects/sim-catalog/references/feature-catalog.md` l.1223-1232), and D.02 relational binding reads "missing" (l.1098).
The catalog is stale for both tracks. The biology roadmap's DG step (`biology-buildout-roadmap.md` l.116-133) describes
anatomy (EC->DG->CA3->CA1) that neither track built as a trisynaptic loop.

---

## 3. Revised view: what holds the project back

1. **The learning scaffold works but pollutes.** Gradient sleep does store experience. It also degrades language over
   nights (K5) and writes a frame-keyed store where siblings and updates collide; six write-side levers could not fix
   this. This is the real core of B1, more than "not local".
2. **No entity or owner code anywhere in the stack.** The frozen 1.5B cortex's mid and late rows carry frame and
   category, not entity (0.68 best). Owner coding fails crossed transfer (0.000). The only entity signal found is at the
   entity token itself (WRB C3), and no write or index exploiting it has succeeded yet. B2 and the "only the user told
   me" read (#291) both wait on this.
3. **The pretrained prior is managed by gain settings, not removed.** Voice, persona refusals, stock self-names and
   never-told invention all move with adapter or hippocampal gain. Flip #1 traded user-voice for terse names.
4. **Small and noisy instruments.** Seed noise of up to 6 on a 13-item score, 2-4 items per bin, and an unbuilt
   label-shuffle null mean EXPLORE reads on 1-2 seeds can kill real effects or pass fake ones.
   - Inference, not recorded: with a 2-day cap and about 18-20 B2 levers in a week, some kills may be noise.
5. **A process risk.** Flip #1 is not on main (612 commits ahead). The forgetting build is paused.

**What has genuinely never been tried (per record):**

- A cortex above 2.9B. Also 2.9B through the full brain, and any non-RWKV (attention) cortex. The entity doc notes RWKV
  has no attention to point back to a possessor and calls a larger cortex an untested hypothesis (l.157, 169-171). The
  1.5B default stack resolves OFF at other sizes (`brain/brain.py` l.152-158), so trying one needs a new B* bar and
  CONFIRM.
- An experience-built (learned) entity/slot identity code. The Rank-1 re-mention guard is designed, not run.
- A port of the entity-instance barcode, the delta-rule or Hebbian binder, or FHRR into brain/.
- A local learning rule at 1.5B.
- Lives with recurring casts, many mentions per entity, free conversation, or more than 15 nights.
- The L-nosleep control for transfer, and the label-shuffle null for the 12-14 instrument.
- The forgetting build proper (paused). Earlier Step 0s showed forgetting works but savings does not.

---

## 4. Open unknowns

- Whether the RWKV-7 G1 checkpoints are instruction or chat tuned (this bears on how much of B3 is "chatbot").
- Whether 2.9B, or any 7B, fits one 3090 with the sleep and adapter pipeline.
- The outcome of the `brain/source_monitor.py` efference-tag screen (`brain/experiments/source_monitor_screen.py` exists,
  no result found).
- The 15-night v1 life's turns per day (its raw lives are gone), and why the store reaches 111-113 episodes against
  about 76 tellings.
- The v1/v2 transfer conflict (TRF-T4 6/6 in v2 vs negative in v1). The L-nosleep control was never run.
- What happened on `claude/uge-cr-1210` and to ATD expression-decay after 12-10.
- Whether the Sept slot-binder L2/L3 builds fixed the localist defect named in 123f74144.
- Whether any old-track test covered same-frame sibling confusion (filename search found none; contents not
  exhaustively grepped).
- Per-item owner ratification of the pivot memo's section-4 retirements beyond the four rulings
  (`docs/plans/2026-11-02-pivot-functional-digital-brain-DECISION.md`).
- The numbers marked "(unverified number)" above: the cited files exist, but the verifier did not re-open those figures.

## Addendum 12-22: the forgetting Step 0 v2 (local-model design, run by Claude via gpu_queue, 1.5B seed 7) STOPS the forgetting line
- **Gates:** G2 fails (fresh C items read at -0.14 above the floor against a bar of >= 0.5), so the log-odds instrument does not validate.
- **Lines:**
  - L2 fails: the unused A items are not forgotten (4.18 against a bar of <= 0.30);
  - L1 and L3 pass, but neither is interpretable with G2 failing.
- promote = false. Under the design's own rule the forgetting/savings line stops, and seed 8 was dropped. Result (not banked in brain/: the run had no corpus-check stamp): `QWEN_HANDOVER_2026-12-20/results/gpu/step0_v2/step0_v2_1.5b_s7.json` in the main checkout.
