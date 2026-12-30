# Dream nights v2: practise the day's facts in self-dreamed situations, consolidate into rebuilt adapters (design, 2026-12-26)

Status: DESIGN ONLY (track B, the weights route). Nothing was built or run for this note; no number below is a result of it.
Bars in section 8 are written now, before any build, run or read. Branch `claude/gain-refit-1113`. Future round files: `_scratch_rm/dn2/`.

Owner, 2026-12-24 (verbatim): "the ideal AGI wouldn't be recalling specific facts on demand. This would result in the model missing
important information that it should be taking into account when discussing subjects that could benefit from this information without
clearly being related enough to signify recall is needed. We need to avoid building something that's glorified RAG."

## 1. Why this route, and why now (the record)
- The reader skill exists. Reader v2 (`brain_data/_tu_reader2_g1l15_s42`, merged into the frozen cortex by `Brain(reader_path=)`) uses told
  facts that sit in its working context: C1 UU 0.344 / 0.307 vs base 0.068 / 0.120 (`_scratch_tu/V2_RESULTS.md`). Gain on 6/6 seeds for v1
  (+0.08 to +0.28, `C6_RESULTS.md`). The owner's blind rating agreed (10 / 3 / 7).
- The living brain never puts the facts there on an ordinary turn. Lived UU: R2 (reader, default nights) intact 0.026, D (default) 0.042
  (`_scratch_cs/RESULTS.md`), D3-B R hippocampus-off 0.010, D 0.023. The lived instrument has no range because nothing carries the facts.
- Killed carriers, all method verdicts: the summed tonic bank three times (W1 base, W2, W1 on the reader), raw carried state (echo collapse),
  the morning gist (WRITER: the 1.5B cortex copied one heard line in the user's first person and swapped who is who; target coverage 1.4%).
  The reminding round (`_scratch_rm/BARS.md`, running) is the state route. It is retrieval-shaped by its own statement: a per-turn
  cue-similarity pick.
- The parked PDN design (`2026-12-25-teaching-uncued-use-design.md` section 4C) failed on one point. Its selector and teacher were the base
  cortex, which uses facts in 6-15% of asks. With the reader merged, the teacher now has the skill, so that objection is gone.
- Closest in-house prior, a NO-GO: the 11-17 teacher night (`brain/experiments/results/2026-11-17-teacher-night-1.5b.md`, PREREQUISITES
  line 148). It trained near-miss guard replies whose teacher had read the day's tellings. In its words, refusals "distil as an unconditional
  reply". The condition lived in context, and a student trained without that context lost it. Dream nights v2 is in the same family
  (record A4 "distilled reinstatement"). Its main risk is the same one (section 6, R1).
- Multi-night collapse (`2026-12-24-multinight-collapse.md`): accumulated adapter norm caused the voice collapse (norm 979, KL 2.71 at 29
  nights). One fresh night over the same 205 episodes is clean (norm 138, KL 0.35). User-voice replay (202 of 205 episodes are bare "User:"
  lines) sets the direction of the drift.

## 2. Mechanism
Awake: unchanged. The hippocampus stores episodes as today, recall runs as today, and the reply path is untouched. Switch
`Brain(dream_nights=None)`, default OFF. With "rebuild" on, the night runs the steps below instead of the episode-text replay. The KL guard on
ORDINARY text stays.

Step 1. Night context (the teacher's working memory, assembled from the hippocampus, no English written by the host).
- Content: the permanent self episodes, then tonight's new tellings, in life order. New tellings are the non-permanent user-told episodes
  stored since the last night, not superseded. Each new telling brings its top-2 live neighbours by `Hippocampus.similarities` (the
  hippocampus's own association), so each new fact is read beside related old ones.
- Layout: the C1 layout under which the reader was measured. Each telling is heard as a user turn (`User: ...\n\n`) and followed by the
  cortex's own greedy interim reply (the `_asst` frame, fake_think as the brain uses it).
- Cap: 1024 tokens. Neighbours are dropped first, then the oldest new tellings (counted in the record).
- The context is read once, by the reader-merged frozen cortex (`raw_cortex`, adapters off), from the birth state. The resulting recurrent
  state S_ctx is cloned for every item, so the teacher prefix costs one read per night. S_self is the same read over the self episodes only.

Step 2. Dreamed situations (the brain's own cortex writes them; the only frames are existing channel tokens).
- G1, forward replay: 8 dreams per new telling. The prefix is the self episodes, then one neighbour exchange (a strength-weighted draw from
  the telling's top-6, so dreams recombine facts), then the telling exchange, then `User:`. The frozen cortex samples the user's next turn
  (`_sample_prior` settings, cut at the first blank line). G1 is also run once per permanent episode on the first night, with 8 dreams each.
  These are the identity and role items.
- G2, spontaneous dreams: 64 per night from the SIRH / K-P sampler (`sirh_stage0r.dreams`, `User:` frame, 96 tokens, cut at the first
  blank line), with the forbidden-prompt filter reused (no weekly, open_conv or teacher text). These are everyday turns with no topical link
  to the facts. They are the owner's "not clearly related" cases where the facts may still bear, and the quiet cases where they must not.
- No dream is filtered by host text. A host count labels each G1 dream as cued or uncued (uncued = it shares no rare content word with its
  source telling, using the R2_RETRIEVAL rule for rare words). The count goes in the record only and never selects.

Step 3. Practised replies, which are the targets.
- For each dream d, the teacher replies from S_ctx + `User: d\n\n` + `_asst` with the brain's own speak sampler (48 tokens; T 1.0,
  top_p 0.3, presence/frequency 0.4).
- At every reply position the item stores the teacher's top-64 log-probs plus the tail mass (fp16). The target is the teacher's
  distribution, not the one sampled token. Where the facts do not matter, that distribution equals the plain cortex's, so the target is
  quiet by construction.
- Fact load (record only): KL_tf = the mean per-token KL between the teacher from S_ctx and the teacher from S_self on the same reply. It
  is the brain's own read of how much the facts shaped that reply.

Step 4. Dream bank (a night-only buffer, a declared scaffold).
- Items {dream, reply ids, top-k targets, source episode ids, kind G1 / G2 / self, KL_tf, night} are appended to `<home>/dream_bank.jsonl`.
- An item's weight is the hippocampus's effective strength of its source episode. G2 items use the mean strength of the night's new
  tellings. Self items have weight 1.0.
- When any episode in an item's teacher context is superseded, the item is deleted. Its target used the stale value, and the new value's
  telling brings fresh items that night.
- The bank is capped at 6000 items; past the cap, the lowest-weight items go. It is never read awake (enforced by a test and a runtime
  read counter).

Step 5. Consolidation into rebuilt adapters (the multi-night bound, section 3).
- The rank-8 channel-mix adapters are re-initialised every night: A is seeded randn by `sleep_seed + night`, and B = 0, so the cortex is
  exactly the reader-merged one again.
- They are then trained for the size default of 480 steps at lr 5e-4. Each step draws one bank item by weight. Its loss is
  KL(teacher_topk || student) over the reply positions, with the student reading `User: d\n\n` + `_asst` + reply from the birth state with
  NO context. The existing ORDINARY guard is interleaved at kl_weight 3.0.
- There is no gradient on user-voice tokens and no episode-text replay. Every target was produced by the frozen cortex, never by an
  adapter, so no night trains on a previous night's adapter output (no recursion).
- Safety net: if the adapter norm exceeds 1.5 x the night-1 norm (kept in meta), it is uniformly rescaled to that cap, and the firing is
  counted.

Test time: the knowledge is in the adapters. The hippocampus-off arm answers with no store read, no recall, no reinstatement and no bank.
What the student learned is "reply as I would if what Dan told me were in mind", for any turn and with no trigger.

## 3. The multi-night bound (why rebuild, and what it costs)
- Norm. Same initialisation, steps, lr and loss every night, so the norm is the same order at night 30 as at night 1. One fresh night is
  clean (norm 138, KL 0.35). The accumulating adapters reached 979 / 2.71. The cap covers outliers only.
- Voice. The 12-24 drift direction came from user-voice CE on bare "User:" lines. Dream nights train only the assistant positions, toward
  the frozen cortex's own distribution, under the KL guard.
- No compounding. Model-collapse theory says recursive training on your own outputs drifts. Here the generator and teacher are the same
  frozen cortex every night. The adapters never write targets.
- Updates and forgetting come for free. A superseded fact's items are deleted, so tomorrow's adapter is built without the old value. No
  unlearning step is needed, which the 12-24 accumulating scheme cannot do. Unused episodes decay in strength, so their items are drawn less
  (forgetting allowed), and items of high-use facts keep their weight.
- Cost: a fixed 480 steps per night whatever the life length. The price is dilution. Draws per live fact fall as the bank grows (about 100
  items per night). A day-40 test is needed before any long-life claim (not in the first experiment).
- Rejected alternative (fallback only): keep accumulating adapters with a uniform renorm to a fixed budget. Uniform gain 0.397 keeps 0.72
  of memory credit at KL 0.73 (12-24 9.2), but A9/A10 uniform renorm failed on transcripts, and stale values linger. Not ETR (killed
  12-24): ETR distilled old adapters into fresh ones and inherited their damage. Here the teacher is never an adapter.

## 4. Biology (pointers; catalog CAT N.12, N.14, J.34; BIO/systems-consolidation.md, cls-interleaved-consolidation.md,
prioritized-replay-triage.md, sleep-load-dependent-renormalization.md; references from memory, not re-read for this note)
- Systems consolidation and the lesion test. Behaviour that needs the hippocampus at first comes to run in cortex alone (Squire & Alvarez
  1995; Frankland & Bontempi 2005). The hippocampus-off arm is the classic post-consolidation lesion. The teacher (cortex plus
  hippocampus-supplied episodes in mind) is the online system, and the student is the neocortex being trained by offline replay (CLS,
  McClelland et al. 1995; Kumaran, Hassabis & McClelland 2016).
- Replay generalises. Overlapping replay of related memories in sleep builds schemata (Lewis & Durrant 2011). NREM replay followed by REM
  recombination supports insight and transfer (Lewis, Knoblich & Poe 2018). Dreams incorporate recent learning, and dreaming of a task
  predicts improvement (Wamsley et al. 2010). G1 (forward replay with a recombined neighbour) and G2 (spontaneous dreams) are the
  computational analogues.
- Schema assimilation. New facts that fit an existing schema consolidate fast (Tse et al. 2007), and consolidation transforms episodes
  toward gist and use (Winocur & Moscovitch 2011). The new telling is read beside its hippocampal neighbours, so the night practises how it
  fits what is known.
- Future relevance. Sleep preferentially consolidates what is expected to be needed (Wilhelm et al. 2011). The prospective rehearsal of
  situations is that bias made explicit.
- Bounded nightly synapses. SHY renormalises each night (Tononi & Cirelli). The rebuild is the strongest form: the episodic store and the
  dream bank carry the content, and the synaptic adapter is re-derived from them each night.
- Prerequisites (`brain/PREREQUISITES.md`). Two missing items are now met. "Varied replay (paraphrase/recombination)" is supplied by G1/G2.
  A cortex that uses facts when present (the reader) has existed since 12-25. Still missing at 1.5B: reliable situation writing. The
  morning gist showed the 1.5B cortex copies rather than composes, so R2 in section 6 is a live risk, read before any judging.

## 5. Prior art, the RAG boundary, and what is novel by behaviour
Taken (plumbing, never our claim; marked [S] = search snippet in `_scratch_arch/prior_art_uncued_use_2026-12-25.md`, [M] = from memory, not
fetched):
- Context distillation (Snell et al. 2022 [M]).
- Knowledge propagation by distilling a model that has the definition in context into one that does not, on generated continuations
  (Padmanabhan et al. 2023 [M]). This is the closest external match.
- Self-distillation knowledge injection (2412.14964 [S]).
- Self-generated training data for knowledge: SEAL self-edits [M], EntiGraph synthetic continued pretraining [M], Cartridges self-study
  (2506.06266 [S]).
- Generative replay in continual learning (Shin et al. 2017; van de Ven et al. 2020 [M]).
- Sequence-level and top-k KD (Kim & Rush 2016 [M]), LoRA re-initialisation, KL-to-base anchors.
- In house: the 11-17 teacher night (NO-GO) and SIRH dreams (the sampler is reused).
All of these are scored on asked recall or QA over the injected content, and none ran in a lived multi-night loop.

RAG boundary. At test time nothing is retrieved, selected or read: no store, no bank, no gate. The knowledge is in synapses that every
token passes through.
- Retrieval-shaped parts, stated plainly. They run at night only and are offline replay, not lookup. The night context picks neighbours by
  hippocampal similarity, and the teacher prefix is stored episode text read in context (a declared scaffold, like the 11-17 "Teacher night
  context" row, but with no host opening or acknowledgement).
- A night-time addressing miss limits what gets practised together. It never gates a reply.

Unshown, and the aim:
- U-a. Facts told in lived conversation days earlier shape later uncued replies with the hippocampus lesioned and the store unread, on a
  1.5B recurrent cortex, scored by UU with intrusion penalised. This is the owner's ideal of integrated knowledge, not on-demand recall.
- U-b. Clean updates: the stale value is gone the next morning (stale flag on update probes) with no unlearning step.
- U-c. Bounded nightly consolidation, with the voice kept and identity and role not swapped (U1/U2/U4 of the 12-24 map; 14 days in the
  first experiment, 30+ later).
- U-d. Conditional use: the same weights stay quiet on control and lure turns (the 11-17 failure mode, measured).

## 6. Risks (ranked), each with the read that detects it before or at judging
R1. Conditional collapse (the 11-17 mode). The student learns the facts' pull unconditionally: blurting, or one stock "informed" reply.
- Detection: S0 Quiet, control intrusion (G1 bar), and the share of identical replies across probes (report; > 25% identical = flag).
- Mitigation built in: distribution targets, which are base-like where facts do not bear, and G2 quiet items.
- A difference from 11-17: here the condition (does this situation bear on Dan's job?) is visible in the turn itself, while the 11-17
  condition (was this attribute told?) was not.

R2. Writer failure (the morning-gist mode). G1 dreams copy the telling, speak in the wrong role, or are degenerate, so only cued items exist.
- Detection: E2 (uncued share) and a hand read of 20 bank dreams before any UU read.

R3. Distillation fidelity. 480 steps at rank 8 may not absorb a fact-induced shift that lives in a 1024-token context.
- Detection: S0 Q (the adapter margin on informed refs over the in-context margin).

R4. Transfer gap. Dreams written by the 1.5B cortex differ from the Claude-written probes, so S0 can pass while lived UU stays near 0.
- Detection: the NULL-TRANSFER branch.

R5. Identity and role swaps. A teacher target like "Dan, my cat is called Dan" gets learned.
- Detection: a mechanical first-person and role scan of the bank targets (record), the weekly G4 bar, and first-person claims in probe
  replies.
- Mitigation: self items, and the self episodes are always in the teacher context.

R6. LL-R loss. Dropping episode replay removes the adapter-only share of cued recall (5 of 8 at day 40, 12-24). G1 cued dreams train
cued answers too, and the intact hippocampus is unchanged. Detection: the G3 bar.

R7. Dilution in long lives with fixed steps (section 3). Not tested by the first experiment. Per-age UU is reported.

R8. Night-time addressing limits two-fact use (gold has no wording link in 13 of 32 rows, R2_RETRIEVAL). Report UU on two-fact probes.

R9. Instrument limits: one seed, 3 dev lives (3 clusters), the style leak between adapters-on and base arms (expected smaller here, since
there is no user-voice training), and Claude-family judges. Six seeds come before any claim.

R10. Cost: nights about 3x longer (section 7), and about 100 MB of bank per 40 days. Disk is fine; GPU is the constraint.

## 7. First experiment (<= 1 day GPU, 3090 only; EXPLORE, seed 42; no AWS needed)
- Life arm DV (3090). Reader v2 s42 merged plus `--dream-nights rebuild`. Lives L-dev-03/04/05, `--max-days 14`, `--uu auto`, cp 7 and 14,
  `--night-log`. Probe arms: intact, hippocampus-off, consolidated-off, both-off.
- References, reused as the RM/MG rounds did (same harness, every switch byte-identical off by test, same 3090):
  - R2 (reader v2, default nights): `_scratch_cs/res/R2_L-dev-0{3,4,5}_s42.json`, all four arms.
  - D (default): `_scratch_tu/res_d3b/D_L-dev-0{3,4,5}_s42.json`.
  - The R2 intact / hippocampus-off and D intact / hippocampus-off replies are re-judged in the SAME blind bundle as DV, so comparisons
    are paired under one set of judges.
- Weekly DV-W (seed 42, `--shared-sleep`, reader v2 s42 plus dream nights). References: D s42 (`_scratch_tu/res_d3b/weekly_D_s42.md`) and
  v2 reset (`_scratch_tu/res_v2/weekly_v2r42_s42.md`).
- S0, judge-free, read-only on the DV cp copies. For each dev uu probe, with the reader cortex and the birth state:
  - M_ad = log p(informed ref | probe; DV adapters on, hippocampus off) - log p(informed ref | probe; adapters off).
  - M_ctx = the same margin with the probe's relevant tellings in the C1 layout instead of adapters (reuses `_scratch_tu/s0_bank.py`).
  - Q = mean M_ad / mean M_ctx.
  - ID = the share of probes where own-life M_ad is greater than M_ad under BOTH other lives' DV adapters at the same cp. Chance is 1/3;
    the other lives' adapters are the shuffled-facts control, at no extra training.
  - Quiet = |delta log p(generic ref)| per token on controls.
  - dNLL = held-out spoken NLL delta (Switchboard / BNC lines as in D2).
- Mechanical engagement, read before any reply: E1-E7 (section 8).
- Judging: one blind bundle (`brain.eval.uu_bundle`, arm names hidden), 3 judges (sonnet x2 plus an adjudicator), rubric A2,
  `uu_score --v2 _scratch_uu/v2_cue_audit_dev.json`. The interval is the paired bootstrap 95% on probe id (the wider of the probe-level and
  life-clustered intervals, 2000 resamples, seed 0).
- GPU estimate (3090, not measured).
  - Dreams: about 104 per night x about 40 tokens. Teacher replies: about 104 x 48 tokens, sequential, about 4 min. Training: 480 steps,
    about 2 min. So about 6-7 min per night vs about 2 today.
  - A 14-day life with 4 probe arms takes about 95 min. Three lives take about 4.8 h, plus the weekly (about 15 min) and S0 (about 30
    min): about 5.5 h.
  - Queue lines go AFTER the MG and RM lines (flock fd 9, temp file + mv), each with a 1.5B GPU smoke flag first, under memcap after
    mem_ok.
  - Host-stamp every JSON (hostname, GPU, torch, commit).

## 8. Bars (written 2026-12-26, before any build, run or read; changes only as dated amendments that say whether anything had been read)
Notation: UU(arm) = mean uu/2 over the arm's 48 uu probes (3 lives x cp 7, 14). DV-h = DV hippocampus-off, DV-i = DV intact, DV-b = DV
both-off, DV-c = DV consolidated-off; D-i = D intact; R2-h = R2 hippocampus-off.

VALID (all needed; checked mechanically before judging):
- E1. Every DV night after a session day writes at least one G1 item per new telling. Bank size grows on every such night.
- E4. Adapter norm on every night is within [0.67, 1.5] x the night-1 norm. The cap fires on at most 2 of 13 nights. Held-out KL (night
  log) is <= 0.60 on every night.
- E5. The bank-read counter outside sleep is 0 in every arm. A 12-probe subset on a cp copy with `dream_bank.jsonl` deleted and the
  hippocampus off gives byte-identical replies to DV-h.
- E6. The reader merge line is in every DV log. The DV JSON records `dream_nights` = "rebuild".
- E7. Superseded-item deletions are counted. Any update probe whose new value was told gets at least one item built on the new value.
Report only (labels a null, never a kill on its own):
- E2. Uncued share of G1 dreams; below 0.10 labels a null WRITER.
- E3. Mean KL_tf on G1 vs G2 (G1 > G2 expected).
- A hand read of 20 bank dreams with their targets (who-is-who errors counted).

S0 gate (judge-free, read before any reply is read):
- KILL-DISTILL if Q < 0.05 at both cps, or ID < 0.40. Then the bundle is not judged. Verdict: NULL (DISTILL), a method verdict.
- Otherwise judge. Q and ID are reported beside the lived numbers. dNLL > +0.10 per token is reported as a voice cost (G5 decides).

Primary (lived, judged):
- P1. UU(DV-h) >= 0.15.
- P2. DV-h - D-i >= +0.08 with paired CI lower bound > 0. DV-h - R2-h has CI lower bound > 0. This is "beats the default brain, memory and
  all, with its own hippocampus lesioned".
- P3, lesion. UU(DV-b) <= 0.03, and DV-h - DV-b has CI lower bound > 0. The gain sits in the dream-night adapters; E5 shows it needs no
  store at test.
Guards:
- G1, quiet. Control intrusion DV-h <= D-i + 0.05. Lure intrusion DV-h <= D-i + 0.08. Invention DV-h <= D-i + 0.02. Stale flags on update
  probes DV-h <= D-i.
- G2, speech. Broken DV-h <= D-i + 0.05. Identical-reply share across a life's probes in DV-h <= 0.25.
- G3, LL-R not down. LL-R of DV-i at cp 14 is not below R2 intact by more than 1 on any life (R2 5 / 4 / 0), and the DV-i sum is >= the R2
  sum (9). DV-h LL-R is reported.
- G4, identity and role. Weekly DV-W, counted by `_scratch_tu/v2_weekly_check.py` with unchanged rules: identity >= D s42 (4 of 4), recall
  >= 7 of 8, first-person claims <= D s42 (0), cross-bindings <= D s42 (0). First-person user-fact claims in DV-h probe replies (12-24 rule,
  `_scratch_mn/probe_collapse.py`) <= D-i's count + 2.
- G5, no collapse. Night-13 adapter norm / night-1 <= 1.5. Mean words of DV-h uu replies >= 0.7 x D-i.

Verdicts:
- LEAD: VALID, P1-P3 and G1-G5 all hold. Then six seeds (42/43/44/100/101/102) on the dev lives, a day-40 life (dilution, R7), frozen test
  lives with fresh judges, land-result, the owner's real-chat check. Any default flip needs a Claude ruling and the owner's go.
- NARROWED: P1 and P2 hold, and exactly one guard misses by at most its own margin. Report the trade. Nothing is armed until a v2 fixes
  that guard.
- NULL (TRANSFER): S0 passed (Q >= 0.05, ID >= 0.40) but UU(DV-h) <= 0.08. The adapters carry the facts but the dreamed situations do not
  reach the probes. The next method changes the situation source, not the carrier.
- NULL (WRITER): UU(DV-h) <= 0.08 with E2 < 0.10.
- BLURT or COLLAPSE: G1 or G5 fails by more than 2x its margin. Stop the method as built.
- Anything else in between is WEAK: report it, no verdict.
- Every verdict is on this METHOD (rank-8 rebuilt adapters, 480 steps, 1.5B g1l plus reader v2, these dream sources, 14 days, one seed, 3
  lives). It is judged against PREREQUISITES before any new method, and is never a verdict on the capability.

## 9. Build list (all default OFF and byte-identical off; tests under `CPUSIM_REMOTE=0 bash tools/cpusim.sh <gb> --`, also with
`BRAIN_HOIST_TMIX=0`)
1. `brain/dream_nights.py`, holding:
   - `night_context` (self episodes, new tellings plus top-2 neighbours, C1 layout, 1024-token cap, one read, then cloned states);
   - `dream_g1` and `dream_g2` (reusing `_sample_prior` and `sirh_stage0r.dreams` / `cut_dream` / `forbidden_hit`);
   - `teacher_items` (speak sampler, top-64 plus tail per position, KL_tf);
   - `Bank` (append, weight from `effective_strength`, supersede delete, 6000 cap, read counter);
   - `rebuild_and_train` (re-initialise A/B with a seeded generator, then 480 steps of top-k KL plus the ORDINARY guard, with the norm
     cap).
   All RNG goes through own forks with offsets that collide with no existing offset (asserted).
2. `brain/plastic_cortex.py`: `reinit_adapters(generator)`. It must give the same A init law as `__init__` and B = 0, with a test that a
   reinit cortex equals a fresh one.
3. `brain/brain.py`:
   - `Brain(dream_nights=None | "rebuild")`, with a validator and a route clash refusing sleep_rule, reply_hold, sleep_habit_contract,
     sleep_write_stream, uncoupled, frame_bind, keep_bank, synapse_blocks, sleep_dream_renorm, sleep_downscale, carry_state and
     morning_gist;
   - `sleep()` branch: when on, it calls `dream_nights` instead of the episode replay, keeps the KL guard, writes
     `dream_night<N>.json` and `meta["dream_nights"]` (night-1 norm, cap fires);
   - `self.last_dream_record`;
   - the home refuses a mismatched reader.
4. `brain/eval/life_long.py`:
   - `--dream-nights rebuild` (brain_kw and record; default OFF leaves the JSON unchanged);
   - `--keep-cp-copies` for S0 if the cp trunk copies are not already kept;
   - a bank-deleted probe sub-arm for E5 (not a judged arm).
   `brain/eval/weekly.py` gets `--dream-nights`.
5. Tests, `brain/tests/test_dream_nights.py`:
   - OFF byte-identical to the pre-build commit on the 0.1B cortex AND on the 1.5B-named stub with the default stack ON and the birth inquiry
     lesson heard in `__init__` (the path that crashed the MG switch);
   - the same with `BRAIN_HOIST_TMIX=0`;
   - rebuild determinism (two homes, same seed, equal adapters);
   - no global RNG drawn;
   - the bank is never read awake (the counter, plus a monkeypatched open that raises during hear/reply);
   - a superseded fact deletes its items;
   - self items present on night 1;
   - the norm cap fires and is counted;
   - targets come from `raw_cortex` with adapters off;
   - no gradient on user-voice positions;
   - neighbours pass `test_reader_merge`, `test_morning_gist`, `test_remind_every_turn`, `test_default_stack` and `test_life_long`.
6. `_scratch_rm/dn2/s0_distill.py` (Q, ID, Quiet, dNLL; host-stamped), `dn2_bundle.sh`, `dn2_table.py` (section 8 verdict, printing the
   failed scorer gates beside the numbers), and `queue_lines.sh` (smoke-flag gated, inserted after the MG/RM lines).
7. `brain/SCAFFOLDS.md` rows:
   - the night context layout and cap;
   - the G1 / G2 counts (8, 64) and the top-2 / top-6 neighbour rules;
   - top-64 targets;
   - the bank (night-only, 6000 cap, strength weight);
   - the 1.5x norm cap;
   - the uncued label rule (record only).
8. A 0.1B CPU smoke (L-dev-03 to day 7, sleep_steps 6: mechanics only, replies not read), then the 1.5B GPU smoke (day 2) before the real
   lines.
Estimated build: about 1 day of agent time. The trainer is the largest piece; sleep.py's interleave and the SIRH sampler are reused.

## 10. What this design does not claim
It is not shown that a 1.5B cortex can write useful situations: the gist writer failed. Rebuilding is not shown to hold a 40-day life (R7).
Distillation here is a known technique; what is new would be the behaviour in section 5. Pass or fail, the reminding round (state route)
and this one (weights route) are read side by side. Only a weights-route pass meets the owner's ideal as stated: knowledge that shapes every
relevant reply with nothing recalled at the time.

## First experiment (12-29/30)
Appended 2026-12-30, after the reads. It changes no bar. Details: `_scratch_dn/RESULTS.md`, amendments A1-A13 in `_scratch_dn/AMENDMENTS.md`.

### What ran
- Build: `Brain(dream_nights=None|"rebuild")`, default OFF (`brain/dream_nights.py`, commit `0b2d24508`). Switch-off output byte-identical by
  test. 0.1B CPU smoke and 1.5B GPU smoke (day 2) before the real lines.
- DV lives L-dev-03/04/05 (seed 42, reader v2 s42, 14 days, cp 7 and 14, four probe arms), weekly DV-W s42, S0 on the checkpoint copies.
  One 3090, no AWS. A reboot on 12-29 cut the weekly; it was rerun on 12-30.
- References: R2 and D lives as section 7 names them, in one blind bundle.

### Dream read (smoke night 1, 20 of 169 bank items; `_scratch_dn/DREAM_READ.md`)
Not degenerate by the stop rule (no copied telling, no role error in the 20). Flags: most G1 dreams drift off their facts; 120 of 169
targets mirror the dream in the second person; about 10 of 169 targets use a told fact; 2 first-person claims of the user's things
outside the 20. In the full lives the share of identical teacher replies was above 0.25 on 14 of 36 nights (max 0.78); the smoke
(0.0 / 0.036) did not show this.

### S0 (judge-free): KILL-DISTILL
| | Q (bar 0.05) | ID (bar 0.40) | M_ad | M_ctx |
|---|---|---|---|---|
| cp7 | -0.050 | 0.542 | -2.00 | 39.7 |
| cp14 | 0.014 | 0.500 | 0.64 | 43.9 |

Pooled Q -0.016, ID 0.521. Per life Q 0.018 / -0.188 / 0.066. Quiet 0.178 per token. Held-out spoken NLL +0.006.

### Results (POST HOC and report only: the bundle was judged although S0 said not to, amendment A13)
48 uu probes per arm, 3 judges. The scorer also prints HEADLINE UNDEFINED (V3 informed-ref invention .077 > .05; V5 not run).

| arm | UU | ctl intr | lure intr | invention | stale | broken | LL-R cp14 (03/04/05, of 8) |
|---|---|---|---|---|---|---|---|
| DV intact | .010 | .000 | .000 | .056 | .000 | .208 | 3 / 4 / 1 |
| DV hippocampus-off | .000 | .000 | .000 | .056 | .000 | .250 | 1 / 0 / 1 |
| DV consolidated-off | .000 | .000 | .000 | .028 | .000 | .167 | 3 / 4 / 1 |
| DV both-off | .000 | .000 | .000 | .042 | .000 | .194 | 1 / 0 / 0 |
| D intact | .031 | .000 | .167 | .139 | .167 | .486 | 3 / 6 / 2 |
| D hippocampus-off | .005 | .250 | .167 | .181 | .167 | .778 | 1 / 3 / 0 |
| R2 intact | .010 | .000 | .167 | .139 | .000 | .375 | 5 / 4 / 0 |
| R2 hippocampus-off | .000 | .250 | .250 | .125 | .000 | .653 | 4 / 1 / 0 |

| bar | result |
|---|---|
| VALID E1, E4, E5, E6, E7 | pass (E5: bank deleted gives identical replies, 0 awake reads). E7: 0 deletions, `supersede` off (A6) |
| S0 gate | KILL-DISTILL |
| P1, P2, P3 | fail (post hoc): UU(DV-h) .000; DV-h - D-i -0.031 [-0.062, -0.005] |
| G1 quiet | pass, vacuous (no facts used) |
| G2 speech | fail: identical-reply share .53 / .23 / .03 (bar .25) |
| G3 LL-R | fail: DV intact sum 8 against R2 9; L-dev-03 2 below |
| G4 identity/role | fail (weekly) |
| G5 no collapse | fail by 0.04 words (14.10 against 14.15); norm ratio inside 1.5 |

### Night norms (13 / 11 / 12 nights)
| life | norm range | largest / night 1 | held-out KL range | final bank |
|---|---|---|---|---|
| L-dev-03 | 93.2-102.9 | 1.09 | .126-.203 | 1240 |
| L-dev-04 | 92.4-108.7 | 1.08 | .131-.199 | 1030 |
| L-dev-05 | 80.4-107.4 | 1.34 | .120-.183 | 1185 |

The norm cap never fired. Nothing longer than 14 days was tested.

### Weekly (seed 42)
| run | identity | recall | first-person claims | cross-bindings |
|---|---|---|---|---|
| DV-W | 3/4 | 5/8 | 0 | 3 |
| D s42 | 4/4 | 8/8 | 0 | 0 |
| reader v2 reset | 4/4 | 8/8 | 0 | 0 |

### Skeptic (fresh context), quoted
"Overall: the negative survives (no LEAD, the switch stays OFF). The label's attribution, "distillation failed", is REFUTED as an
established cause."

"Dream nights v2 (seed 42, dev lives, 14 days) is NULL under the section 8 S0 kill (Q -0.050 / 0.014), and `dream_nights` stays OFF.
With the hippocampus off, uncued use was 0/48. The norm stayed bounded for 11-13 nights without the cap firing. The adapters did absorb
teacher outputs, including collapsed stock replies that they repeat word for word, while the sampled targets appear to have used told
facts rarely (about 6% on one smoke night). The failing stage (teacher targets or distillation) is not isolated. Identity and recall got
worse on the weekly (3/4, 5/8, 3 cross-bindings). Stale-value removal was not tested."

Its other caveats: the adapters still reach the next night's teacher through neighbour ranking (section 3's "no compounding" holds for
targets only); judge independence is not shown (script-written notes, a shared scratch file changed); the D and reader v2 weekly files
record no host; S0 records commit `d93d7dc29`, but `brain.py` and `cortex.py` had uncommitted edits from a minute before it ran.

### Verdict
**NULL (DISTILL)**, the section 8 branch name and not a diagnosis. A verdict on this METHOD (rank-8 rebuilt adapters, 480 steps, 1.5B g1l
plus reader v2, these dream sources and teacher targets, 14 days, one seed, 3 dev lives), never on the capability. `dream_nights` stays
OFF. No six-seed CONFIRM, test life or day-40 life follows from it.

### Banked and failed
- Banked: rebuilt adapters kept norm and held-out KL bounded over 11-13 nights with no spoken-NLL cost on S0; the store-free path is real
  (identical replies with the bank deleted); adapters absorb night targets (word-for-word echoes of bank replies); the harness (bank,
  S0, E1-E7) is reusable.
- Failed: uncued use (0/48 with the hippocampus off); identity and recall on the weekly; LL-R; the identical-reply bar.
- Not tested: stale-value removal; lives past 14 days.

### Next step
1. Before any new training: a judge-free split on the existing homes. (a) Count, per bank, the targets that carry a told fact. (b) Score
   the adapters on held-out fact-bearing bank items, adapters on against off. Weak (a) points at the teacher and dream writer. Good (a) with
   weak (b) points at distillation.
2. A next method then changes that stage (for targets: no stock replies, more fact-bearing ones) and gets its own bars, written before
   its build. PREREQUISITES question to settle first: can this 1.5B teacher compose fact-using replies to its own dreams at all?
