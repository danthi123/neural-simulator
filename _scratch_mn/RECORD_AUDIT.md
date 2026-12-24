# Record audit for the multi-night collapse round (12-24)

Worktree `_scratch/wt-mixday`, branch `claude/gain-refit-1113`. Read-only: no runs, no GPU, no AWS. Sources read: `brain/ARCHITECTURE.md`,
`HANDOFF.md` and `git show 1412c4159:HANDOFF.md`, `brain/PREREQUISITES.md`, `brain/research/2026-11-19-multiweek-life-design.md`,
`2026-12-23-lived-learning-{plan,round}.md`, `2026-12-22-blocker-record-audit.md`, `_scratch_ll/RECORD_AUDIT.md`, the drift-arc notes
(`2026-12-02/03-*`), the voice notes (`2026-12-17-voice-wall-research-round.md`), result files under `brain/experiments/results/`, and
`git log claude/gain-refit-1113` (467 commits matching sleep/night/collapse/drift/adapter/KL/replay/forgetting/voice since 11-02).
Verdict words are the record's own. "Number from file" means I re-read it from the named file in this session; otherwise the number is
as quoted by the cited note and was not re-opened.

## 0. What D1 shows, in record terms (numbers read from `_scratch_data/lives/runs/d1/L-dev-04_on_s42.json`)

- Default stack at the D1 run = plain B sleep: 480 steps, lr 5e-4, KL 3 on three keep texts, rank-8, Adam; every stored episode replayed each night,
  weighted `strength * (1 + age/tau)^-decay`, permanent episodes floored at strength 3 (`hippocampus.py:199-203`). Every drift switch in section A is default OFF
  (`brain.py:563-569`: `sleep_downscale`, `keep_bank`, `replay_priority`, `sleep_hold`, `sleep_rehearse` all None/False). So D1 is the 11-21 Stage-1 "B" arm
  carried to 29 nights.
- Store growth vs fixed dose (file): episodes before night 1 / 10 / 25 / 40 = 16 / 68 / 154 / 205; steps stay 480. Nominal passes per episode fall from about 30 to
  about 2.3. Final-step replay loss: night 1 = 0.135, median over nights 2-40 = 0.35, max 1.28 (night 34): the store is no longer memorised at the end of a night.
- Where the 480 steps go (file, `replay_share`, expected steps by class): ledger tellings (F + U + U-old) = 94 of 480 at night 1 and 217 at night 40.
  The rest ("other": non-ledger episodes such as small talk, the seeded self episodes, the brain's own lived turns) = 386 at night 1, 263 at night 40,
  i.e. 55-80% of replay is not a fact the probes ask about. The class composition of "other" was not read here (open read, see section E).
- Curve (file): intact LL-R 5/39 at day 40; day 14 0.375, day 25 0.091, day 40 0.128; hippocampus-off 4/39; consolidated-off 0/39; both-off 0/39.
- This is the 11-19 design note's own prediction (e) "D1 and D2 grow over nights (replay dilution, adapter drift)" and (f) "collapse on 2-3 of 6 seeds".
  It is also the 11-16..11-20 Stage-0 finding "adapter norm grows ~50/night (7x by night 7) with looping first-person speech" (8c94cc29c), now at 29 nights.
  The off arm (`L-dev-04_off_s42`) was at day 17 when I read it; nothing from it is used.

## A. Multi-night / cumulative consolidation drift and sleep collapse

Facts the verdicts hang on: B at 15 nights has held-out KL 12.8-17.2x night 1, held-out NLL 1.93 to 3.8-4.25, 3/6 seeds collapsed before night 10 under the
literal reading, stock self-reply leak 24%, readers prefer the untrained cortex 6/6 at week 3 (Stage-1 TEST read, e7a6d01b7; unverified numbers in the blocker audit).

| # | Lever | Method | Verdict | Commit / doc | Why |
|---|---|---|---|---|---|
| A1 | Stage-1 registered life (the baseline) | 15-night six-seed life, B defaults | measured negatives; P0 NOT VALID; language guard FAIL | e7a6d01b7; `ARCHITECTURE.md` 12-14 row | drift and collapse are the baseline, not a lever |
| A2 | Rehearsal night (whole-text guard) | night rehearses the cortex's own replies | KILL (NO-GO) | 78b05ec5d, ed324a5f9 | recall 25 to 10/36; reply-only version echoes every turn |
| A3 | Habituation (no-repeat 4-gram at mouth) | decode-side | NO-GO | b4d47aa8f, 78b05ec5d | hides the loop as paraphrase; R4 fails |
| A4 | Reply monitor | withhold echo replies | NOT flipped (no benefit) | c2cd56141, f8daabbec | the collapse moves to a stored-line loop |
| A5 | Own-reply gain (speaking-induced suppression) | scale own-reply write | NO LEAD | 55cef3de4, b455f0559, ee44fc012 | own-reply write is the amplifier but g=0 breaks turn-taking; copies-only fails reading |
| A6 | Carry-penalty, fake-think prefix | decoding / prompt format | NO LEAD | 6c726c6ac, 38736a8ae | pretrained cortex also loops (14/72); 6 in-context collapse levers closed by 4abe5eb33 |
| A7 | Bigger cortex 2.9B | onset baseline | collapse shrinks with size, not removed | 10c8b094e, da8af9a11 | loops 0.4B 23/36 vs 1.5B 14/36; no download approved then |
| A8 | M-use (content-confirmed use) | stop wrong fetches strengthening a hub | KILL (over-gating) | 77630d660 | right fetches denied 3 of 4 |
| A9 | M-scale / M-scale-3 (SAB) | scale B (then A and B by sqrt(g)) to night-1 norm before replay | KILL as registered | 6c8171c0a, b85c848d6; `results/2026-11-20-life-mscale-sab-1.5b.md` | recall guards pass, open intrusions 28 to 20, but norm bar escapes on 3/4 seeds |
| A10 | M-scale-E (SABE) | same cut after replay (SHY: renormalise by morning) | KILL (transcript fail 4/4); family ends | 3beb11654; `results/2026-11-20-life-mscale-e-dev-1.5b.md` | numbers pass (H 42 to 53/96, intrusions 37 to 10, norm = budget). Readers lean SABE better but every seed has new identity/told-name defects: a uniform cut to a fixed budget makes new writes overwrite old facts and fills slots by confabulation. File names the next method: SELECTIVE (spare strong, high-use components). Not built |
| A11 | D2-PR loss-prioritised replay | w_e = strength x loss, then loss^0.6 | UNDEFINED (DEV), then FAILED (test2, LEAK 4/6, G2a/G4/G7 fail) | 788d02fbe, c91c0c200, bb0a70c1d | 11-28 `VERDICT.md` |
| A12 | K-P keep bank | 512 prior-sampled texts, KL anchor, 64 per night | DEV KEEP, test2 FAILED (primary passes 6/6, guards G3/G7/G8a/G8b/G10 fail) | c86f7e974, d777f71c9; `results/2026-11-28-test2-read/VERDICT.md` | n15 KL 0.178x B but still 4-6x its own night 1 (LG-FIX 0/6); self-name overwrite 3/6 fail; refusal lock; collapse seeds 4 vs 3. Keep term holds the texts it sees (night-trace) |
| A13 | K-P identity fix (`keep_bank=prior_u`) | mask keep KL to prior's own prose | gate read mixed, no flip | 59881a228; `results/2026-11-23-kp-identity-gate-read.md` | G8a refusals 6/96 on KPU s319; friend-name leak persists |
| A14 | Sleep-drift recipe check + mix-night screen | placebo night, CE-on-keep, off-frame keep, re-mix | INCONCLUSIVE (real drift within 2x noise) | 1f287b98d, d6ebd36ab; `2026-11-27-sleep-drift-recipe-check.md` | REMIX-style CE-on-keep arm explicitly "unmeasured, not refuted" |
| A15 | Local sleep rules: v1, SHY, v2, v3, v3q | forward-only local rules at 0.1B/0.4B | NEGATIVE, 12-12 gate MISSED 12-02 | ab840e9c5, fc000856e, 9177ec86f, 410106024 | recall 0-2/12; credit-map cosine 0.012-0.036 (5abbd05dc). Never run at 1.5B |
| A16 | Three-factor sleep (MeZO-style) T1/T2 | global-scalar third factor | NEGATIVE-DEV | a04479e22, 8a9f37030 | does not descend at tested lr |
| A17 | explore_release | replay only what cortex does not yet predict | "anything else"; recency attractor | d3028aa22 | new-only replay collapses to the newest day ("I water my tomatoes..." 0.75); held-out KL blind to it. HALF arm (240 steps, all episodes) best, called plumbing, not carried on |
| A18 | night_trace read | within-night KL trace | instrument VALID; read ANYTHING ELSE | 3521a7658 | night start undoes 1/4-1/2 of carried drift; late-night tail rebuilds it; keep KL stays 0.014-0.06 while held-out climbs 10-40x |
| A19 | UCD (uncoupled-reactivation depression) | depress tail under wrong cue | VOID by letter, stopped on substance | b2a8e866 | self-reply leaks 4 to 41/540; drift grows |
| A20 | MSH (minimum-snapshot hold) | hold episodes at the night's early KL minimum | VOID (meter 5/9), every KILL fires; stopped | 37335c877 | late rebuild remains (1/9); s11 stock-leak 28/540 vs 4/540 |
| A21 | HFC (heard-frame consolidation) | bind/mask frames in sleep | KILL, stopped | d838d3569 | day-4 echo returns as another told sentence |
| A22 | Engram allocation (per-episode excitable units) | where-written | KILL ("worse: more drift, less recall") | 135ee1afd, 94940b1f8 | |
| A23 | Recall-per-drift candidates (advantage weighting, day-residue dreams, consolidation-gated replay) | 3 switches | none beats the reference line | b7ee3feed, 80c97d25c | day-residue dreams move drift from conversational to generic text |
| A24 | Standing-state / surprise gate / superposed reinstatement | write into a combined state delta | KILL (0/12 at matched drift) | eded85f53, e00642147 | deltas 88% shared |
| A25 | BSH (basin homeostasis) meter | read-only meter of the dream attractor | INSTR-PASS n=1; no lever | 4536e54bf, a992a73e8 | collapse is night-seed and host dependent; 2nd sleep slot not taken |
| A26 | q-night / store_answers / qkey sleep | night replays own question-answer pairs | LEAD on keyed recall (0.33-0.57 vs 0) then no voice lead; storage line closed | 39e92d288, 1c22af2f4, 585dce2c4, aa6e2e39f | the night makes the bleed (0 to 4-6); off-vs-off spread moves user voice 5 to 14 on one day |
| A27 | Lower lr / rank 64 / SGD | sleep_lr 1.25e-4 plain; rank 64 (lr x8/64, sqrt) | KILL | 582777f6f, f4ae8027c (VOID), 40c392b93, b0a12ec6f | seeds move in opposite directions (s42 9 to 4, s43 3 to 9); rank-8 lr at rank 64 collapses to one stock line. SQ Step 0: transfer is the key, not Adam (989e1a34c) |
| A28 | Cortical-write class (6 levers) | replay priority, rank 64, AEW key credit, WRB readout key, ELW entity-locus write, lr 1.25e-4 | CLASS CLOSED | 74e4703ac | shared low-rank store learns "this frame predicts the newest value" whatever key, locus, rank, credit |
| A29 | Write-layer / kv sleep (`sleep_rule="kv"`) | forward-only kv write on frozen cortex, replaces gradient sleep | built, not run; pre-stated fail (form gate at the bar) | 6427fe1d4, 6c64ba125 (DRAFT), 8ca9de7f7 | replay cue form missing (PREREQUISITES, NOT-READY) |
| A30 | Lived-learning round 12-23 | corefer_supersede, reply_mismatch, habit_mismatch (HAB), comparator_write, recall_seq_k | all five A2 KILL | 908b9a176, 77c10931d, 1d121329c, 1e5046e91, 5142f734a, b0036180b | all aimed at update/sibling rows, not multi-night drift |

Closest-to-D1 reading of section A: the two levers that touched what D1 shows (norm growth: A9/A10; whole-store dilution of the dose: A17 HALF, A11) either
passed numbers and failed transcripts (A10), or were never carried (A17), and the strongest (A12) cut KL 5x but left the first-person identity defects. No lever
in this table scales the night's dose with the store, caps the adapter by selective (use-weighted) renormalisation, or acts on the 55-80% of replay that is not a ledger fact.

## B. Brain answering in the user's voice / first-person bleed (VOICE wall)

Facts: raw cortex has a content-free "My X is called" frame prior (62/336 vs hippocampus-off slept 68/336, +0.018 CI [-0.038, 0.078]); 17-18 of 19 intact voice errors
persist with the hippocampus off, so the slept adapters carry the voice; the brain also mirrors the user ("I have a cat named Pixel too", `2026-12-17-voice-wall-research-round.md`);
the lived replies are what sleep replays (telling plus the brain's own reply). D1's consolidated-off arm speaks ~60 words normally, intact 7.2: the bleed is in the adapters.

| # | Lever | Method | Verdict | Commit / doc | Why |
|---|---|---|---|---|---|
| B1 | Speaker contrast (reinstatement) x3 | speaker-orthogonal hippocampal codes | oracle LEAD, live NO-GO | 3c2a0b81f, 300d43a85, 74816655e, 646f62373 | echoes 13 to 4 but routing is the limit; told +0.00 |
| B2 | Lived episodes live (`lived_key`) | key episodes as lived | NO-GO (told 4.83 to 1.00); M1 KILLED on K-P | 52cb8ac96, 5ae75cbca | lived tellings look like self Q/A episodes; S0 right episode 36 to 4 of 72 |
| B3 | own_decay cascade screen | fade older own replies per turn | KILL (K2) | 268ea9041, 5c5a4b6af | off-voice cut is empty replies (367/528) |
| B4 | Voice split / ceiling reads (context distillation of the in-context answer) | distill listener-voice answer into slept weights | UNDEFINED (design flaw: 2/9 nights engaged, `knows>=20` bar unreachable) | b73b2a739, 3fe28a4b0, 09125e83a | NOT a clean negative; trained arms answered fewer untrained facts and refused more |
| B5 | Source-tag screen (learned user-channel tag) | residual speaker tag, user-turn replay only | NO-ENGAGEMENT (onset KL 0.0023 < 0.01) | 64027f7d6, 4ad30c097 | speaker signal needs contrast in replayed data |
| B6 | Voice direction ceiling (steer vector) | | CLASS-CLOSED ("knows" 43 to 36) | 669e0f69a | |
| B7 | Memory-reply ceiling | | UNDEFINED (forced-memory user voice is verbatim echo of the telling) | 37bac5dd1, 04e15b002 | |
| B8 | Port: source_monitor.py / dg_separation.py | efference-copy tag, DG recode | built OFF, Fable DO-NOT-RUN as built | d527aca04; `2026-11-27-fable-review-*` | |
| B9 | RVT (recall-time voice transform) | own-answer trace speaks | Stage A GATE FAIL 0/3 | 0cc2334e8, 8eafcf887 | slept synapses on give no listener voice; slept-off + right trace gives it (4/4/5) |
| B10 | Oracle fetch x gain | right episode at gain 0.5-2 | content 6-8/8, voice stays the user's | af0b7bd65 | |
| B11 | Speaker switch (route fired turns to a slept-off speaker) | | KILL (content 41 vs 69, abstentions 19 vs 0) | 0a29829b4, 60fb9474d | carry-over is the binding defect for any frozen-speaker route |
| B12 | Recollection boundary (speak from birth state + episode) | | CONFIRMED six-seed, default OFF | 5fd6bd0e4, 53125b175 | guard only; costs carry-over |
| B13 | MASK (cue-addressed own-voice read mask) | | KILL-0 (0/5 intact homes) | 4b28628e4 | no better than energy-matched random |
| B14 | Owner tag / learned self-other tag | | skeptic REJECT, not built; voice line stopped 12-08 | e7b4b013c, 7c3e013eb | priors not learning; degenerate sham |
| B15 | Self boundary | | no flip | 24938815d | |
| B16 | store_answers (q night) | see A26 | no VOICE-LEAD | 585dce2c4 | |
| B17 | Inner recollection (IR), draft-as-trace; B*-gated blend (owner reopening 12-17) | frozen cortex speaks from fresh state with the slept draft as a remembered event | IR g=0.5 STOP, g=1.0 EXPLORE lead; blend Step 0 PASS; six-seed life NARROWED; rode into flip #1 | 7df899038, 46e30398b, e3721a96f, 2e8d568a3, 7529574c7 | voice AVOIDED not fixed: all 30 changed replies are form (user voice to bare name "Pixel."), s43 identity swaps. Applies only on fired recall turns (gate 1/42 open turns) |
| B18 | OWN ownership contrast at the mouth (r1_voice1) | | REJECT (third self/other contrast) | `2026-12-23-lived-learning-round.md` | |
| B19 | HAB `habit_mismatch` (r1_voice2) | add episode lift measured inside consolidated net | KILL by A2 | 1e5046e91 | converts stale car/job on s42, terse "Fiat.", sibling rows worse |
| B20 | Replay frame/mask family: HFC, SBL, CKG, CRL/OAL/ACS-2, CDS, UCD, SIRH, ERM/erm_r | see A, plus 22+ blurting levers | all stopped | `2026-12-16-blurting-stocktake.md` | these change what is blurted, not who is speaking |
| B21 | Habitual mirror persona ("I have a cat named Pixel too") | only recorded as a class on 12-23 | OPEN, recorded as class "mirror persona" (D0 task) | plan step 3 | no lever aimed at it specifically |

Voice-class gap that the record itself names and never ran: #3 "overheard two-party exchanges in sleep" (Oshima-Takane deictic shift), ranked last by the
12-17 round with expected effect 0-4 of 19 (`2026-12-17-voice-wall-research-round.md`:185-218); OWN-NIGHT (class C, unranked, skeptic owed, not run, 7409d48ef);
"replay teacher-produced listener exchanges" (9bfb2384e; blocked by the no-paid-data rule and the retired local model); a speaker-neutral relation/comprehended form as the
replay target (PREREQUISITES "Self and identity").

## C. Replay dilution / episode weighting / forgetting

| # | Lever | Method | Verdict | Commit / doc | Why |
|---|---|---|---|---|---|
| C1 | Strength-weighted interleaved replay (the default) | `effective_strength` weights, hand-set decay, fetches re-boost | ships; no forgetting | `hippocampus.py:199` | every fetch (wrong ones too) resets the clock; permanent floor 3.0; nothing deleted |
| C2 | High-use facts probe | strength-weighted vs equal replay, 0.1B | NO-GO | ae9d3f028 | k=10 never 4/4 |
| C3 | Varied replay (paraphrase) | | NOT SHOWN | 0d4f5d120 | |
| C4 | M3 retrieval-practice sleep | | FALSIFIED at 0.1B | 11e1b3d91 | recall -0.5/12; false recall 17.7 to 8.0 |
| C5 | Text-replay sleep KEEP/KILL memo | | memo | 2f53b67cc, `2026-11-04-text-replay-keep-kill.md` | |
| C6 | Near-miss / frame guard in sleep (M4) | second KL on sibling cues | NOT A LEAD | 82bcb2515, f2b5c79fe | false 6.83 to 3.83 but told 7.17 to 6.00 |
| C7 | S_all slept bar in sleep | | KILLED | eb284dacc, 569ba67d4 | collapse-driven intrusions |
| C8 | Replay priority (strength x loss, loss, loss^0.6) | see A11 | KILL x4 (s43 E 11 to 16; city update moves but names capture siblings) | 58f323b51, 9af9dd932, d49d9a9a7 | |
| C9 | Assembly replay priority | newer pair member x(1+K) | KILL (update -3, R -4) | e9492ff26, 937ca6429 | superseding tellings name the old value |
| C10 | Replay weighting by oracle (update oracle night) | oracle REPLAY selection | moves updates in one night (2/6, 6/6) | 135493f65 | ceiling only; no detector clears |
| C11 | explore_release / HALF dose | see A17 | recency attractor; dose re-tune unadopted | d3028aa22 | |
| C12 | Silent replay | Episode.silent: A silenced after night 1 | registered KILL (forgetting yes, savings +0.000) | faf703bbe, eba5cb75d | removal forgets by overwrite, no residual |
| C13 | SSR (silent-synapse refill 2x2) | night-frozen synapse blocks | VOID, trace survives | b070225f3, 9f0d3000f | |
| C14 | RGR (recognition-gated reinstatement) | | KILL (K2 on s9) | bf6218c5c, 15c0fb63f | never-told floor grows 0.19 to 0.44 over nights |
| C15 | UGE-CR (expression decay) | gain decay by recognition | STOP on F2 | eba3a2c79, e418e6fc8 | forgetting by retirement works (F1, F3), recognition not content-selective |
| C16 | Forgetting Step 0 v2 | 1.5B s7 instrument | STOP; G2 instrument fails, A not forgotten (4.18 vs <= 0.30) | 71628c49c | forgetting line stops 12-22 |
| C17 | P0 forgetting precondition (15-night lives) | age ladder | NOT VALID 0/6 on both TEST reads | e7a6d01b7, test2 read | savings UNDEFINED |
| C18 | Corrected facts / supersession replay | | CLOSED at 2-day cap | e9492ff26 | |
| C19 | Local-rule replay (SHY downscale) | see A15 | NEGATIVE | fc000856e | |
| C20 | Sleep-allocation design (CREG/CAG/CKG) | per-fact cue-wired groups, 2nd slot | KILL at Step 0a | 3b1113942, c3714b6da | own-open 22/48 |
| C21 | Q_own replay | brain's own Q/A turns as replay | owner-barred question open | `2026-12-16-blurting-stocktake.md` | (owner question open since 12-16) |

Not in the table because untested: any rule that scales steps/lr with store size or pending count; any rule that excludes or caps classes of stored episode in the night.
Recorded fact that bears on it: the only dose test (HALF, 3 dev seeds, n5) went the right way.

## D. Recall failure as the store grows

Facts (record): store 51 at Stage-0 night 7 already makes a hub (s311 "Bramble": uses 10, strength 6, fetched 86x, no-sleep H 0/6, 8c94cc29c); "hub = strength weight in
100% of wrong fetches" (2e32cd33f); 12-04 fetch diagnostic of 18 told questions: HIT 4, GATE 1, WEIGHT 6 (right episode lost to stronger, often the permanent self episode), KEY 7 (6670a1538);
the 11-26 arm S: the self-name episode won 65 rows; D1 day 40 (task text): 27/50 fetch nothing, 20/50 fetch the seeded "My name is Nova" episode.

| # | Lever | Method | Verdict | Commit / doc | Why |
|---|---|---|---|---|---|
| D1 | S_all all-layer key (11-03) | semantic key through real path | LEAD (reworded 0.66 vs 0.05 at 0.4B) | `2026-11-03-meaning-selection*.md` | told-vs-untold AUROC ~0.63 |
| D2 | S_all live / slept bar / key-bar | live competition | KILLED (125/223 intact < 133 h-off) | 773718f39, eb284dacc | rank is not the limit (168/217 right first vs S0 90); weighted competition is |
| D3 | Routing screens 1-3 (D+G, SC strength cap, skip-permanent, J-space key) | | all KILLED | f3f127440, 4864e3274; `2026-11-26-routing-screen3-prereg.md` | skip-permanent: freed rows fetch nothing (116/130) |
| D4 | Raw-rank hub screen | R-raw | KILLED (K1 6 < 16) | d42353302 | bar-limited |
| D5 | M-use | A8 | KILLED | 77630d660 | |
| D6 | Cascade screen | A-B3 | KILL | 5c5a4b6af | |
| D7 | Fetch diagnostic, raw-rank + pretrained speaker, rho (trace-dependence) | | rho LEAD narrowed to ANYTHING ELSE (HIT 19 vs 26 needed); B* CONFIRM FAIL by letter | 6670a1538, 267f4f179, 0bb4d4d18 | most of rho's gain is dropping the strength weighting |
| D8 | Lived key / self key / sall-contrast | | KILL / NARROWED | 5ae75cbca, d81f692c3 | |
| D9 | DG separation port + lure gate | | Step 0a GO then refuter KILL | 620373bfb, 624278109 | detects template reuse, 0 sibling discrimination |
| D10 | EIX token-level episode index | | STOP (TOP1 0.69 < 0.8) | 955ec84e9 | |
| D11 | HWQ hippocampal choice (flip #1) | contrast with past questions, salience pool, rule D newest near-tie | CONFIRM 4 PASS; default on this branch | 7529574c7, 70d220c3e | picks right episode ~95% vs 25% on 3-day lives. Never scored at store >= 100 before D1 (D1 day 40 R falls to 0.13) |
| D12 | Assembly tie | | opt-in, test3u FAIL 0/6 | 944389ca8 | niche rare |
| D13 | Told-question selector round, hippocampus routing at 1.5B | | rounds | `2026-12-15-told-question-selector-round.md`, `2026-11-03-hippo-routing-1.5b.md` | |
| D14 | Wrong-fetch test | | MIXED | 9612374b1 | no recall at all keeps told content (68 vs 69): slept adapters carry the content |
| D15 | Entity code line (WRB C3 read-only, 363 frozen-cortex reads) | | min AUC 0.68; only C3 separates siblings on s42 | f9ffdad88 | prerequisite: experience-built entity/slot code |
| D16 | Sparse / DG-style, EIX, J-space | see above | KILLED | | |
| D17 | Born-with-hippocampus (BH, 33.5M toy) | co-train store from token 0 | B0 control FAILED, no verdict (round 2 running) | `2026-12-23-born-with-hippocampus.md` | |
| D18 | Growth-search replay (g4c4, tfm_replay, 12-23) | industry-style replay lanes | lead vs matched-replay control ~gone | 7669e3d24, 3df92b8a6 | not the brain; shows replay is taken ground in the LM-growth domain |

Plan (12-23) items still open: E-DEC decomposition "read / address / ceiling" on D1 (due 12-27), RR4 read training, RR2-b barcode Step 0a, RR2-c code collision, RR2-d prediction-error write.

## E. Untried directions (my judgment; a mapping of gaps in the tables above, none is a recorded verdict)

Ordered by how directly the record's own findings point at D1.

1. **Dose that tracks the store (never tested).** A1/C: 480 steps for 16 to 205 episodes; end-of-night replay loss 0.135 to median 0.35; every dose lever tried
   was a CUT (HALF, REL, MSH), none scaled up or scaled with store/pending. Cheapest read: re-run D1's saved night snapshots (if kept) at steps proportional to episodes,
   or look at the per-night replay loss against pass count. Caveat: in the 11-27 design note and A18, drift is rebuilt late in the night, so more steps may raise KL.
2. **Selective norm renormalisation (named by the A10 verdict file, never built).** Uniform cut failed because it erased strong and weak alike; the file says "selective (spare strong, high-use components)".
   D1 carries 29 nights, so the 7-night Stage-0 norm result (7x growth, first-person looping, restored by cut: 405 to 105, H 2 to 4/6, second-person answers, 2e32cd33f) is the nearest prior evidence.
   Weight the cut by the same use signal the hippocampus already tracks; judged on transcripts, since A10 passed every number.
3. **Composition of the 55-80% "other" replay (read first, then a lever).** If the non-ledger share is small talk and the brain's own lived turns, then the night mostly rehearses
   the first-person mirror ("I have a cat named Pixel too"), which is the voice route (B21, voice round "the lived replies are the material the nightly sleep replays").
   No lever excludes or re-forms non-fact episodes; q_own is owner-barred. Needs a one-line read of `_night_episodes` class counts on a D1 home (CPU).
4. **K-P keep + selective norm together (no combined arm exists).** A12 cut KL 5x but kept identity/refusal defects; A10 fixed intrusions but overwrote facts. The two failures are different;
   a combined arm and the CE-on-keep (REMIX) arm the 11-27 note calls "unmeasured, not refuted" were never run. Caveat: K-P lives 15-night failed guards G3, G7, G8, G10.
5. **Permanent-episode strength floor as the day-40 hub.** D1: 20/50 fetch the seeded Nova episode; permanent floor 3.0 never decays; skip-permanent (D3) freed rows that then fetched nothing,
   so the right episode's weight and key fell short. Untried: a floor that decays or is set by use over weeks (nothing in the record covers lives past 15 nights), and the nightly re-key through the
   consolidated cortex (184/217 in the 11-25 ceiling read vs 168/217 S_all_live; only a ceiling, never a live mechanism).
6. **Voice at the replay target, with a speaker-neutral stored form (named in PREREQUISITES "Self and identity"; B4 UNDEFINED by design flaw).** Context distillation of the listener-voice answer
   (RVT showed slept-off + right trace gives it 4/4/5 of 7) was never read cleanly; OWN-NIGHT is the same idea. Constraint: no paid data generation; teacher exchanges ruled out, so the answer would
   have to come from the frozen cortex itself.
7. **Overheard third-party exchanges in sleep (Oshima-Takane), ranked last, expected 0-4 of 19.** Class not run. Public dialogue corpora are not paid generation.
8. **HWQ at store scale (not an alternative lever; a missing control).** D11 was confirmed on 3-day lives. D1 day 40 R 0.13 with 27/50 fetching nothing suggests the cue-habit contrast or the near-tie rule
   may fail when the past-question history is long. The plan's E-DEC arm would show it; no D1-scale HWQ read exists.
9. **Consolidation that adds without erasing (cortex-side capacity).** BH A3-half and the RR1 transfer ladder are the plan's route; B0 failed in round 1 (no verdict). Memory-3 / sparse memory finetuning / Bricken's SDM
   are listed in plan step 9 as a prior-art search, not run.

Not recommended (already killed or industry-exhausted): another replay-priority weighting, another uniform norm cut, another read-side gain or veto, another speaker tag, bigger rank, lower lr.

## F. Old track (frozen, different substrate; included for completeness, none transfers as a lever)

`research/findings/2026-05-12-cumulative-with-consolidation-no-improvement.md` (consolidation shifts which bindings survive, not how many); `2026-05-20-7th-arc-ABLATION-...OVER-CONSOLIDATION-is-primary-culprit` (50 vs 20 replays per tag regressed accuracy);
`2026-05-21-catastrophic-forgetting-*` (schema protection intensity-dependent; forgetting seed-dependent); `2026-05-20-GENERATIVE-REPLAY-PFC-FRAME-decisive-honest-negative`. Spiking brain; no gradient adapter.
