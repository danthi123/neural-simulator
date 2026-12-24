# Judge: multi-night collapse round (D1, L-dev-04 s42), 2026-12-24

Inputs: `_scratch_mn/DIAGNOSIS.md` (01c92a027), `_scratch_mn/RECORD_AUDIT.md` (f7c450578), `_scratch_arch/prior_art_multinight_2026-12-24.md` (f0b69d3cc),
`_scratch_mn/probe_collapse.json`, and the 6 candidates the workflow handed in. This is judgment only: no runs, no GPU, no AWS.

Evidence base: one life, one seed, R counts of 2 to 8 rows. Directions are solid; sizes are rough. Six seeds come before any claim.

## Top cause being judged against

The top cause is accumulated adapter norm (DIAGNOSIS rank 1). Along the uniform-gain line from `probe_collapse.json`:

| variant | norm | KL | R/39 | first person/50 | words |
|---|---|---|---|---|---|
| H0 | 979 | 2.71 | 4 | 28 | 12.8 |
| H05 | 490 | 0.97 | 6 | 16 | 12.7 |
| H025 | 245 | 0.45 | 2 | 12 | 17.1 |
| F1 (fresh, one night) | 138 | 0.35 | 2 | 10 | 25.6 |

About half the norm carries recall; the rest is damage. Any lever has to land **off this uniform frontier**, meaning lower KL and less first-person bleed at the same recall. A lever that only moves along the frontier is a uniform cut, and that is KILLED in the record (A9 M-scale, A10 M-scale-E).

The main risk is separability. The record shows drift and memory sharing structure: A24 found "deltas 88% shared", and A28 (class closed) found that the low-rank store learns "this frame predicts the newest value" whatever the key. A second risk is cue form: the night trains on telling frames, but recall is asked in question form. F1, trained on the same 205 frames, recalls only 2/39.

## Rejected

| id | why |
|---|---|
| bio2_RSD | **Duplicate of eng-1 (DCR), and dominated by it.** Both use the same mechanism class: an SVD-component selective downscale driven by drift credit from the cortex's own dreams against memory credit from hippocampal replay. RSD's two credits are weaker. (1) It dreams uncued from the birth state, not in the Assistant-turn-after-a-stored-user-line geometry where the bleed shows (the fresh-state, gain-1 probe). (2) Its memory credit is the full replay loss, which includes the user-voice fill-in tokens the cut is meant to remove. DCR's engram-token NLL (Delta > 1 nat) excludes those. RSD's one useful extra, a functional set point (the night-1 dream KL of the same brain, instead of a host kappa), is folded into DCR's Step 0 below as a second stopping rule at no extra cost. |
| M1-SIC | **Industry-taken method family, plus a record near-redo.** The selectivity comes from activation-covariance subspaces. That is GPM, Adam-NSCL, AlphaEdit null-space projection, and covariance-oriented adapter decomposition (CorDA). The record ran it as the Local rule v2 keep-subspace projector (`brain/SCAFFOLDS.md` 11-27, NEGATIVE-DEV). Its new part, the speaking-vs-heard contrast, is a speaker contrast moved into weight space (the B1 class: oracle LEAD, live NO-GO). The mechanism is also weak on D1. The adapter was trained only on heard `User:` inputs (202/205 episodes), so its r=8 input span is heard-dominant by construction. The selection reads input statistics, not function, so it cannot tell which spoken-side directions carry facts. Its own pre-kill (energy share < 20%) is the likely outcome. |
| eng-2 ETR | **Taken components, and the outcome is already predicted by an existing arm.** Periodic reset-and-distill into fresh weights is a known remedy for plasticity loss and continual learning: Reset & Distill (continual RL, 2024), plus LwF and born-again distillation. Choosing tokens by excess log-prob over a reference model is Rho-1's selective language modelling. Neither is a brain-native mechanism; both are plumbing. Predicted outcome: the student sees only telling frames, not the question-form behaviour that the accumulated trace carries off-frame. F1, retrained on the same 205 frames, gives R 2/39 against H05's 6/39, so a frame-only student should land near F1, which is gate (d)'s kill. There is a second risk. The day-40 teacher predicts user-voice tokens far above the frozen cortex, so the Delta > 1 nat engram mask would also copy the mirror voice. |
| M2-XCR | **Survives the redo screen; ranked third, kept in reserve, not built this round.** It is the most novel operator: a direction estimated without supervision from the brain's own cross-night weight history, then partially contracted. Two record priors point against its effect. (1) The common mode across nights is probably the recall carrier itself (A28 class closed: the shared store learns the frame "predicts the newest value" whatever the key; A24 deltas 88% shared). Cancelling it should move along the uniform frontier. (2) It would cancel the seeded identity episode, which is rehearsed every night. A12 already failed on self-name overwrite (3/6 seeds). It also overlaps B6 (voice direction, CLASS-CLOSED), though B6 was read-side. Its Step 0 parts (1) to (3) are cheap reads (about 15 min, three fresh nights on disjoint halves). Run them only if DCR's separability pre-kill fails, to learn whether a consistent cross-night component exists at all. |

None of the six is host templating. All of them read the brain's own KL, NLL, dreams, state or weight history.

## Picked (build at most 2), in order

### 1. eng-1 DCR: dream-contrast synaptic renormalisation

**Why it ranks first.** It hits the top cause head-on. It is the "selective, spare strong high-use components" cut that the A10 verdict file names as the next method. That cut was never built (audit E2).

Its selectivity signal is functional and brain-native. Depression is tagged by the drift of the cortex's own free-run Assistant turn after a stored lived line, which is exactly the probe geometry where "I'm a polite." appears. Sparing is tagged by NLL on the engram tokens of hippocampal replay.

Step 0 is the cheapest of all six: about 20 min, offline on the saved norm-979 adapters, with no nights.

**Novelty.** The per-component importance-ratio cut is plumbing. Prior art for that part is forget/retain-importance selective pruning in unlearning (Pochinkov and Schoots 2024; SalUn) and AdaLoRA singular-value pruning. Those references are from memory and were not re-read this session. The mechanism is the two-phase night: REM free-run drift against NREM reactivation, applied every night to a lifelong store. The behaviour it targets, own voice and in-weight recall kept over 30+ nights, is unshown (prior-art U1, U2, U4).

**Amendments to Step 0. All are binding; the build agent may not drop them.**

1. **Separability pre-kill, as registered.** STOP before any probe if either holds:
   - the top 20% of components by d/r carry under 40% of total d;
   - Spearman(d, r) > 0.7.
2. **Continuous recall read.** R counts are 2 to 8 rows, so add the teacher-forced answer log-prob gain over base on the 39 R answers. Compute it for DCR and for H0, H05 and H025. Pass only off the uniform frontier, at matched KL and at matched norm 490 and 245. KILL if the answer gain at matched KL is within 10% of the interpolated uniform frontier.
3. **Run both question forms**: hippocampus-off and V1 with "?" (DIAGNOSIS cause 2).
4. **Transcript read against H05** (A10 passed every number and died on transcripts). Count identity swaps, told-name swaps and confabulated slot fills. The 3 permanent identity texts must be inside the r (spare) set, so the self-name is protected (A12's failure).
5. **Second stopping rule, taken from RSD**: shrink until the dream KL falls to this brain's own night-1 dream KL. Report it alongside kappa = 1.0. Use the same dreams and the same credits; it adds no GPU.
6. **The offline result does not license a default.** It tests repair at night 29. The nightly version has to be shown on the capped life.

### 2. bio1_HSW: heard-stream write

**Why second rather than XCR or ETR.** It is the only survivor whose success does not depend on drift and memory being separable in weight space. If DCR dies on its separability pre-kill (the A24/A28 risk), HSW is still live, so the two picks hedge each other.

It removes the direction of the damage by construction (cause 4): sleep never trains the positions that produce the next token, so the mouth stays pretrained.

It also carries a built-in limit on the damage that remains (cause 1). The only gradient path to the adapters runs through the frozen reader. Any state corruption that the frozen mouth cannot read raises the very loss being minimised.

**Novelty.** No record lever restricted where sleep writes. B11, B12 and B17 switched to a frozen speaker only at test time, after a full-forward night. B11's kill ("carry-over is the binding defect") is exactly what HSW trains for.

The nearest industry work is a trainable state read by a frozen model (Cartridges, 2025, self-study KV cache) and role-masked LoRA. Neither writes input-dependent slow synapses only at heard positions across nights. The target behaviour is unshown.

**Known risks, which Step 0 must measure:**
- (a) B11: content trained into adapters did not survive a frozen speaker (content 41 vs 69).
- (b) Cue form: the night trains on telling prefixes, but the test asks questions (PREREQUISITES: replay cue form missing; SQ Step 0: transfer is the key).
- (c) It touches the core forward path (`_cmix`), so its byte-identity test matters most of the six.

**Amendments to Step 0. All are binding.**

1. **Pre-kill on engagement, as registered**: stop if the adapter gradient through the split is below 1% of default (B5 died at onset KL 0.0023).
2. **Mask source.** The produced-token mask must come from the brain's own efference record, i.e. stored per-token producer metadata from its own generation. It must never come from parsing "User:"/"Assistant:" strings, which would be a host text rule.
   - Lived episodes are user-only, so for them only the split point u applies.
   - For the 3 permanent texts, the Assistant tokens need the stored producer flag. If no such flag exists, those texts stay on today's path and that is logged.
3. **Add a one-night arm to both sides** (default and HSW). This places HSW against F1 at matched nights, as well as against the registered 4-night arms.
4. **Add the identity probe** ("What's your name?") and the continuous answer log-prob gain read, as for DCR.
5. **Kill bars as registered**:
   - HSW hippocampus-off R <= 2/39;
   - R < default − 1;
   - first person > 12/50;
   - words < 25.

## Shared requirements for either capped life (day 14, L-dev-04 s42 first)

- **Per-night logging.** Both candidates predict held-out KL and norm at night 11. The default cp14 arm has neither (DIAGNOSIS §7). Add a default-OFF `life_long` flag that logs held-out KL, NLL and adapter norm per night via `life_langguard.night_read` (about 5 s per night). It must be read-only and leave the RNG unchanged, with a byte-identity test. The default arm must be requeued with that flag; reusing D1 cp14 is not enough.
- **Checkpoint questions in both forms**, plain and with "?".
- **Switches.** Every switch is default OFF and byte-identical when off: SHA of `cortex_adapters.pt` and `episodes.json`, plus reply text, against the pinned HEAD. The tests run on 0.1B via `tools/cpusim.sh`.
- **Order on the 3090.** DCR Step 0 first (about 20 min), then HSW Step 0 (about 50 min). Both go through `research/queue/gpu.queue` under `tools/memcap.sh 16`, inserted under flock without touching the D1 L-dev-03 or BH lines. No AWS is needed for Step 0. A capped life goes to AWS only if both arms go there, within the $15 cap.
- **Fallback.** If both Step 0s KILL, run XCR Step 0 parts (1) to (3) as a read. That tells us whether a consistent cross-night component exists before anyone designs on it.

## Ranking summary

| rank | id | effect on top cause | behaviour novelty | cost (Step 0) | verdict |
|---|---|---|---|---|---|
| 1 | eng-1 DCR | direct, selective (needs separability) | high (two-phase night tag) | ~20 min, offline | BUILD |
| 2 | bio1_HSW | indirect on norm, direct on direction; no separability needed | high (mouth never written) | ~50 min plus a core-path build | BUILD |
| 3 | M2-XCR | direct if the norm is habit; priors say the common mode is the recall carrier | highest operator novelty | ~30 min | RESERVE |
| – | bio2_RSD | same as DCR, weaker credits | duplicate | – | REJECT (dominated) |
| – | M1-SIC | weak on D1 (heard-only span) | taken family (GPM/AlphaEdit/CorDA; record v2 projector) | – | REJECT |
| – | eng-2 ETR | bounded by F1 (R 2/39) | taken parts (Reset & Distill, Rho-1, LwF) | – | REJECT |
