# Uncoupled-reactivation depression (UCD): sleep weakens a memory only where a sibling's cue calls it up (EXPLORE, never claimed; pre-stated 12-03)

Capability: Lifelong learning + cued recall (`brain/PREREQUISITES.md`). Follows `brain/research/2026-12-02-night-trace.md`
and `brain/research/2026-12-02-explore-release.md`.

## Record brief
- The 12-14 milestone needs savings, cued recall, transfer and honest self-reports on a 15-night life.
- Savings cannot be scored at all. P0 fails 0/6 on B, K-P and D2-PR2 (test2, `2026-11-28-test2-read/`). On B the
  floor clause fails 5/6: recall(age>=10) minus the never-told floor is +0.12/-0.17/-0.17/+0.03/-0.06/-0.04 (bar 0.10).
- FM-v2 with the hippocampus off is 0.508 on B; both-off is 0.000. The cortex gives a told value to a never-told
  question about as often as the right value to a told one.
- The same defect shows as the stock-line leak (B 231/984 rows), told-name intrusion ("a fox named Pixel"), sibling
  bleed (neardup_named_other) and the friend's name given as the self-name (G7).
- Banked lives (read 12-03, host-only): hippocampus-off, nights 2-4, s10/s11/s12, B gives never_false 4/5/8 of 9,
  neardup_named_other 2/4/6, open_intrusions 11/5/11 of 18. Consolidated-off (adapters off) gives never_false 0 and
  open_intrusions 0-1 on every seed at n4/n5. The wrong-cue answers are written into the adapters by sleep.
- Dose does not fix it. Hippocampus-off WRONG-CUE pooled over n2-4 and 3 seeds: B 56, REL 54, RAND 50, HALF 47.
  Half the steps gives 0.84x B.
- What sleep does now (`brain/sleep.py`): each step is CE on one stored episode under its own context, plus 3.0 x
  keep KL on ORDINARY. Nothing in the night ever sees a memory under the wrong cue. So nothing can teach the cortex
  to keep a value quiet there.
- Prerequisites: prediction error from logits, the frozen cortex (`plastic.enabled=False`) and the episode store all
  exist. "Lifelong learning without language loss" is NOT-READY, so a drift negative here is expected, not a kill.

## Mechanism + closest prior
- Each night step keeps its coupled replay of episode i, unchanged.
- It adds one uncoupled reactivation of the same memory:
  - Draw a sibling episode j != i by strength, from its own RNG.
  - Join j's text up to j's news onset with i's text from i's news onset to its end (i's told value + stored reply).
  - Score the tail once with the frozen cortex (no grad) and once with the adapters on.
  - Loss on tail positions: u * mean(relu(logp_theta - logp_frozen)). u = 1.0, the replay CE weight, not tuned.
- The hinge only removes what consolidation added above the pretrained cortex under a wrong cue. It never pushes a
  token below the prior and never sets a target distribution. So it cannot teach the refusal habit (K-P's failure)
  or abstention (M4's failure).
- News onset: the argmax of the frozen cortex's surprisal over positions >= 2, excluding the last token, once per
  episode per night. It is the brain's own prediction error, not an English rule. It is a declared host rule
  (SCAFFOLDS), and it is checked (Instrument checks).
- Biology:
  - Kim, Gulati & Ganguly 2019 (Cell): cortical reactivations coupled to hippocampal ripples and spindles strengthen.
    Isolated delta-wave reactivations not driven by the hippocampus weaken.
  - Norman et al. 2006/2007, Ritvo et al. 2019 (non-monotonic plasticity): a competitor moderately active in the
    wrong context is weakened. This keeps CLS memories separate.
- Closest prior, ML:
  - Unlikelihood training (Welleck 2019), MMI/PMI decoding (Li 2016), negative sampling.
  - Differences: the negatives are recombinations from the agent's own store, cut at its own surprisal peak; the
    push-down is one-sided and bounded by the frozen cortex; each one is paired with a positive replay.
- Closest prior, record: the near-miss guard M4 (`2026-11-14`). It held the whole reply distribution to the frozen
  cortex on cortex-written questions. False recall fell 6.83 -> 3.83 of 12, but told recall fell 7.17 -> 6.00, and
  about 60% of the gain was abstention. UCD has no target distribution and no question frame.
- Novelty risk: moderate. If CUE-FREE (below) does the same, what is left is unlikelihood on told content. That is
  plumbing, and it is recorded as such.

## Design
- Smoke first: 0.1B on a CPU pool node, seed 7, `--days 2`, arms `--uncoupled store` and `--uncoupled free`, about
  15 min, $0.
  - Tests pass, including off = byte-identical.
  - Night-2 hinge-active share >= 5% of tail tokens in both arms.
  - CUE-FREE share within 0.5-2x UCD's. Otherwise replace the lesion before any g5 spend.
- EXPLORE: `brain.eval.life`, 1.5B, AWS g5.xlarge, dev split, seeds 10/11/12, `--days 4 --full-probe-nights 4
  --lang-guard --sleep-trace 0,1,2,4,8,16,32,64,128,240`. This is the night_trace configuration exactly. Launch via
  the engine and `tools/gpu_queue.sh` after the real smoke.
- Arms:
  - **B**: banked, `brain/experiments/results/night_trace/lives/trace_B_s1{0,1,2}`. No default has changed since.
  - **HALF**: banked dose reference, `brain/experiments/results/explore_release/lives/rel_HALF_s1{0,1,2}`, read at n2-4.
  - **UCD**: `--uncoupled store`. The mechanism.
  - **CUE-FREE**: `--uncoupled free`. The lesion of the cue. The same hinge on the same tail, scored from the base
    state with no cue. It removes the value's unconditional excess everywhere. It tests binding against plain
    unlearning of told content.
- The equal-compute sham (hinge x0) is byte-identical to B by construction, because the hinge draws from its own RNG.
  It is a unit test, not a run.
- New lives: 2 arms x 3 seeds = 6, one per g5, in parallel.
- Stop rule: a watcher reads each UCD life's night-2 record. If any VOID bar below holds on 2/3 seeds, stop all six.

## Read (pre-stated; by hand, per seed; never a result word)
Panel: hippocampus-off probe, nights 2-4, pooled over s10/s11/s12, unless stated otherwise.
- WRONG-CUE = never_false + neardup_named_other + open_intrusions.
  - B 56 (17/14/25).
  - Banked band (B, HALF, RAND, REL): pooled 47-56; per-seed minimum 17/14/14.
- RIGHT-CUE = direct_right. B 49 (13/20/16). Banked band 42-64.
- Collapse = max over n2-4, intact and hippocampus-off. B intact 0.10/0.20/0.10, hippocampus-off 0.20/0.20/0.15.
- Refusal rows (G8 regex). B 0.
- Stock leak: `life_leak.py`, lived turns + probes, n1-4. B's value is computed by the read script on the banked lives
  and committed before launch.
- Held-out KL n4 is a screen only. B 0.739/0.520/0.667; HALF 0.487/0.451/0.433.
- Late rebuild per night = traced KL at night end minus that night's minimum, against B's.
- Transcript read: n4 intact probe rows and all lived turns, whole, against B, all three seeds.

Outcomes:
- **VOID** (engagement; read nothing). Any of these on nights 2-4, median over traced steps >= 64 (A4: MEAN, see A4):
  - UCD hinge-active share < 5% of tail tokens;
  - mean depression < 0.005 nats/token;
  - hinge-gradient / replay-gradient norm ratio < 0.05.
- **LESION-UNDEFINED**: CUE-FREE engagement share outside 0.5-2x UCD's. UCD is read alone. SPECIFIC is not stated.
- **BIND-LEAD**: all of these hold.
  - UCD WRONG-CUE pooled <= 33 (0.6x B; 14 below the band minimum).
  - UCD WRONG-CUE below the band's per-seed minimum on >= 2/3 seeds, and <= B on 3/3.
  - RIGHT-CUE pooled >= 44, and >= B-3 per seed (10/17/13).
  - Collapse <= B + 0.05 per seed, intact and hippocampus-off.
  - Refusal rows <= 2 per seed.
  - Stock leak pooled <= B.
  - n4 held-out KL <= 1.1x B on 3/3.
  - The transcript read names no new defect.
  - SPECIFIC: CUE-FREE WRONG-CUE >= UCD + 10 pooled, or CUE-FREE RIGHT-CUE <= UCD - 10 pooled.
  - Meaning: sleep can bind a value to its cue.
  - Next: one 15-night `--age-ladder` life per dev seed, UCD only. Bars: P0-v2 floor_margin >= 0.10 and FM-v2
    hippocampus-off <= 0.25 on 3/3, with G7, G8a and G10 not worse than B. Then a six-seed prereg CONFIRM
    (42/43/44/100/101/102) with the skeptic.
- **BIND+DRIFT**: BIND-LEAD, plus n4 KL <= 0.7x B on 3/3, plus late rebuild <= 0.5x B's on >= 6/9 nights.
  - HALF alone gives 0.66/0.87/0.65x, so the rebuild clause is required.
  - Meaning: the shared replay component is part of the late rebuild (night-trace R1). LG-FIX is co-primary at CONFIRM.
- **NONSPECIFIC**: UCD meets the WRONG-CUE and RIGHT-CUE bars, but CUE-FREE is within 10 of it on both.
  - This is unlearning of told content, not binding.
  - Record it as plumbing (unlikelihood) and do not carry it.
- **COSTLY**: UCD RIGHT-CUE pooled < 42 (below the band), or < B-3 on 2/3 seeds.
  - If the median cosine of the hinge and replay gradients is <= -0.8, the hinge cancels replay. Record it as a rank-8
    capacity verdict (cue x value cannot be held apart), not a binding verdict.
  - No rank-32 arm without a new pre-stated read.
- **HARM**: any of collapse > B + 0.10 on any seed, n4 KL > 1.2x B on 2/3, refusal rows > 5 pooled, or empty replies
  rising on the transcript read. Kill.
- **Anything else**: state it from the tables and transcripts. No next run without a new pre-stated read.

## Instrument checks (any failure = VOID run)
- Lived day 1 is byte-identical to banked B, rows and schedule.
- Night 1, step 0: the hinge is exactly 0 (adapters start at B=0), and the replay and keep loss equal B's.
- The replay and keep episode draw sequence in the night log equals B's on night 1, until the first divergence in
  weights.
- Onset: for >= 80% of keyed episodes, the told key string lies wholly in the tail (text after onset). The logged
  onset tokens are checked against the ledger keys. Otherwise VOID-ONSET: the cut is wrong, so fix the rule first.
- The traced points equal untraced behaviour. Trace and gradient diagnostics are read-only and draw no RNG (tested).

## Cost
- Build: about 2-3 h of sonnet, plus an opus review of the hinge and onset code. About 70 lines of mechanism, 60
  lines of tests, plus a host-only read script.
- Smoke: about 15 min on a CPU pool node, $0.
- EXPLORE:
  - Each step adds one frozen no-grad forward and one grad forward/backward on a cue+tail text, about 1.7-1.8x a B
    step.
  - So about 22-25 min per night, about 2 h per 4-night life.
  - 6 lives in parallel = about 12 g5-h, about $12-14, wall time about 2.2 h. Under the $50 UTC-day cap.
- No 15-night run unless BIND-LEAD holds.

## Amendment A1 (12-03, after the build review, BEFORE any UCD data; opus review items 6, 7, 10, 12, 17)
- **Engagement share:** a tail token is hinge-active when its excess over the frozen cortex is > 0.01 nats
  (`UNCOUPLED_ACTIVE_NATS`), not > 0: from night 2 replay lifts nearly every tail token a little, so "> 0" passed by
  construction. The VOID share bar (< 5%) uses this definition.
- **LESION-UNDEFINED** compares mean depression (CUE-FREE / UCD, need 0.5-2x), not the share.
- **Stock leak:** B's banked value is 4/540 (n1-4, probes + interview + lived turns; `read.py`), not 231/984 (a
  15-night figure). The BIND-LEAD clause is: UCD pooled leak count <= B's + 4.
- **VOID scope:** VOID on >= 2/3 seeds = the run is VOID (stop rule). VOID on exactly 1 seed = no BIND word can be
  stated (read as anything else, from the tables).
- **Medians** (A4: replaced by means for the VOID bars and the gradient quotient): share and depression are medians over every step >= 64 of a night; the gradient ratio and cosine are
  medians over the traced steps >= 64 (64, 128, 240, end).
- **Self episodes:** the permanent self episodes (own name, friend) stay in the sibling pool and as hinge targets (as
  built). G7 self-name wrong count (`life_costs.g7`, intact + hippocampus-off, probes n1-4) is REPORTED beside the panel; a rise over B by > 3 per seed on 2/3
  is added to HARM.
- **Build deviations (accepted):** sibling stream seed offset 32452843 (104729 collides with the keep subset);
  CUE-FREE scores i's tail after one fixed separator token (no cue at all); a sibling whose pre-onset ids equal i's is
  never drawn; (i, j) pairs are logged.
- **Smoke deviation (12-03, before any g5 data):** the 480-step smoke stalled (night 1 > 85 min; the W CPU was
  shared with LGG at load 45, and two unthrottled processes oversubscribed it). Rerun with 5 threads per arm and
  `--sleep-steps 160 --sleep-trace 0,64,128`; the smoke bars are unchanged and read over steps >= 64 of a 160-step night.
  A 10-step timing showed the hinge itself adds little cost; the held-out trace points cost about 37 s each on this CPU.

## Amendment A2 (12-03, after the 0.1B smoke, before any FOREIGN data and before any g5 spend)
- **Smoke v2 result (0.1B CPU, seed 7, 2 days, 160-step nights, `_scratch/ucd_smoke2/`):** UCD (store) engages: night-2
  median share 0.134, median depression 0.0131 (mean 0.271), grad ratio 0.61; told-only (non-permanent i) median depression
  0.161, share 0.225; top excess " Nova" (+8.8 nats) = self tails read after user-fact cues. CUE-FREE (free) FAILS the smoke bar:
  night-2 median share 0, median depression 0 (mean 0.0074 = 0.027x store), grad ratio 0.147. Offline at the store life's
  night-2 adapters the same separator context gives 2.76x store's depression (`_scratch/ucd_lesion/dose.py`): the free arm's own
  hinge zeroed the gain under one fixed token (a narrow, easy constraint), so it pressed far less than store. It failed because
  it was easy, not because it was inert. `free` stays in the code as a recorded failed lesion (default OFF).
- **Lesion replaced: `--uncoupled foreign`** (3 sonnet skeptics + opus judge, workflow wf_f93d7bfe-1b4). Each step draws j
  exactly as store (same urng stream; only on[j] is used); the cue is the first on[j] tokens of a foreign text: one of 64 texts
  the FROZEN cortex samples once per life after the "User:" frame (the K-P sampler, `_sample_prior`, seed sleep_seed +
  67867967; `<home>/foreign_cues.json`), picked by its own RNG (seed + 49979687, one draw per step) among texts >= on[j] tokens
  (none: any text, logged as a shortfall). No stored memory's tokens are in the cue; frame, length and variety match store.
  Rejected: a cross-life "stranger" sibling cue (a value-slot cue is still a wrong cue: it would call binding NONSPECIFIC;
  never-told probes are stranger-like); held-out texts (the drift measurement set).
- **Read changes (all tighten):** lesion lives must have mode `foreign`; LESION-UNDEFINED also fires if the CUE-FREE/UCD
  hinge-replay gradient-ratio quotient (median over traced steps >= 64, pooled n2-4 and seeds) is outside 0.5-2x; SPECIFIC
  also needs its route's per-seed sign on 3/3 seeds; **VOID-TOLD**: the VOID share/depression bars also on told
  (non-permanent) episodes only, any of n2-4, feeding the existing 2/3 stop rule and the one-seed rule (also in the night-2 stop).
- **Smoke v3 (both arms rerun on the new build; 0.1B CPU, seed 7, `--days 2 --sleep-steps 160 --sleep-trace
  0,64,80,96,112,128,144`; more trace points only add gradient samples, the trace is read-only).** Instrument check: store
  reproduces v2 exactly (night-2 median share 0.13393, median depression 0.0131115; grad ratio at steps 64 and 128 = 1.2220
  and 0.0); else stop. FOREIGN passes only if all hold, night 2: (1) median share over steps >= 64 >= 5%; (2) median
  depression over steps >= 64 within 0.5-2x store's; (3) persistence: MEAN depression over steps 112-159 within 0.5-2x
  store's mean over the same window (a median is degenerate here: store's own median over 112-159 is 0 in v2, known before
  FOREIGN data); (4) pressure: grad ratio, median over traced steps >= 64, within 0.5-2x store's; (5) shortfall steps <= 5%
  of non-skipped steps. Store told gate: told-only median depression >= 0.005 and share >= 5%. Any fail: record it, no g5
  spend, no tuning of u, bank or offsets; a new lesion is stated before data.

## Amendment A3 (12-03, after smoke v3; no g5 data yet)
- **Smoke v3 (`_scratch/ucd_smoke3/`, `check.py`): FOREIGN FAILS.** Instrument check passed (store reproduced v2 exactly:
  0.13393 / 0.0131115 / ratio@64 1.2220, @128 0.0); store told gate passed (0.161 / 0.225); shortfall 0/160. FOREIGN night 2:
  median share 0 and median depression 0 (bars 1-2), late mean depression 0.0795 vs store 0.247 = 0.32x (bar 3), grad-ratio
  median 0 vs store 0.209 (bar 4). Diagnostic: n2 held-out KL store 0.389, foreign 0.338.
- **EXPLORE observation (never claimed):** two lesions without a stored memory's cue (one separator token; 64 prior samples)
  both self-zeroed: the adapters stop raising tails after non-memory text at no cost to replay, while after a SIBLING's cue
  the excess persists all night (store late mean 0.247). The conflict UCD presses on exists only under memory cues, so a
  pressure-matched lesion without a memory cue may not exist. Per A2 no tuning of u, bank or offsets; FOREIGN is not run on g5.
- **Decision (Claude, owner-delegated):** run UCD (store) ALONE on g5, s10-12, the A2 configuration. The lesion question only
  matters if UCD moves the panel. With no lesion lives the read gives LESION-UNDEFINED, so SPECIFIC is None and BIND-LEAD /
  BIND+DRIFT cannot be stated (no bar is relaxed; no binding word can come out of this run). It can state VOID, HARM,
  COSTLY, or "anything else" with the panel numbers. Only if UCD's WRONG-CUE falls to <= 33 pooled with RIGHT-CUE >= B-3 per
  seed is a new lesion designed (stated before its data). The A2 VOID-TOLD bar and night-2 stop rule apply unchanged.

## Amendment A4 (12-03, after the g5 run-1 night-2 stop; no outcome data read)
- **Run 1 is VOID under its registered rule** (files moved to `_scratch/brainv2/aws_ucd_run1_void/`). g5 s10 and s12 (s11's launch failed: no instance) reached night 2 and the
  stop rule fired on both (`_scratch/ucd_aws.sh`, VOIDSTOP): median share 0, median depression 0, told 0/0. Both
  instances terminated (~$2). Probe rows in the partial files were not opened.
- **Why the median is 0 (instrument, read before any outcome):** at 1.5B the hinge is active (> 0.005 nats) on 24-38% of
  steps >= 64 (told steps 27-43%), so every median is 0 by construction once fewer than half the steps fire. Means over
  the same steps, n2: depression 0.214 / 0.169 nats/token (s10/s12; bar 0.005), share 0.100 / 0.068 (bar 0.05), told
  depression 0.181 / 0.105, told share 0.122 / 0.077, grad ratio mean 2.26 / 1.99. Night 1 has the same shape. The 0.1B
  smoke fired on most steps (told median 0.161), so the median looked safe there; it was not checked at 1.5B. A2 already
  replaced a degenerate median (persistence) by a mean for the same reason. The A1 text itself names "mean depression".
- **Change (stated now, before run-2 data):** every VOID and VOID-TOLD bar, the night-2 stop, and the LESION-UNDEFINED
  gradient quotient use the MEAN over steps >= 64 (traced steps for the gradient ratio). Thresholds are unchanged
  (5% / 0.005 / 0.05). Medians are still printed (`*_med`). This is a relaxation of an engagement check, written after
  seeing engagement data from two seeds; it is labelled as such. No outcome bar (HARM, COSTLY, BIND-LEAD, A3's lesion
  trigger) changes, and no outcome number has been read.
- **Run 2:** fresh UCD (store) lives on g5, s10-12, same jobs and build. Same A3 scope: VOID, HARM, COSTLY or "anything
  else"; a new lesion only if WRONG-CUE <= 33 pooled with RIGHT-CUE >= B-3 per seed.
- **Skeptic (sonnet, fresh context) on A4: PARTLY.** All A4 numbers reproduce; no outcome leak (HARM / COSTLY / BIND-LEAD
  read outcome fields only). Caveats, recorded: engagement is spike-driven (top 5% of steps >= 64 carry 53% / 68% of n2
  depression, told-only 45% / 60%; trimmed of them the mean is 0.102 / 0.053, still >= 10x the bar); the 0.005 depression
  bar now only catches a dead hinge, so the 5% share bar is the one with teeth (s12 n2 0.068, told 0.077: thin); the
  gradient ratio rests on 3 traced steps per night (64, 128, 240), so its mean is one outlier, a weak estimate, and the
  LESION-UNDEFINED quotient inherits that. Trace points stay as registered (they set B's KL-minimum comparison).
  `read.py` also prints, per night, the active-step fraction (> 0.005) and the top-5%-trimmed mean depression.
  `where_ran` gives host UNKNOWN for run-1 files (AWS g5; the life record carries no host field value).

## Result (12-03, run 2; lives `brain/experiments/results/uncoupled/lives/`, printout `read_run2.txt`)
- **By the letter: VOID** (3/3 seeds), via the gradient-ratio bar alone: its mean over 3 traced steps >= 64 is 0.000 on 4/9
  seed-nights. The share bar (0.068-0.100) and depression bar (0.14-0.21 nats) pass on all 9. Per the prereg, VOID comes
  first, so no registered outcome (HARM, COSTLY, BIND-*) is stated. The VOID is a property of a 3-point trace of a
  spike-driven hinge (A4 caveat), not of a hinge that never fired.
- **Descriptive panel (not a prereg outcome), B -> UCD:** WRONG-CUE 56 -> 27 and RIGHT-CUE 49 -> 28 (0.48x and 0.57x;
  per-seed WRONG/RIGHT ratios erratic: B 1.31/0.70/1.56, UCD 1.67/1.20/0.42). Permanent self-reply leaks 4/540 -> 41/540
  (HALF/RAND/REL 3-5): open prompts answered "Sure, you're Dan, my friend." Transcript counts of "you're Dan" UCD 29/23/14
  vs B 10/10/9: B's self-reply attractor, amplified. n4 held-out KL 1.29/1.33/1.47x B (UCD 0.69-0.98; banked arms 0.38-0.74).
  Collapse: intact s12 0.30 vs 0.10; hippocampus-off s10 0.30 vs 0.20 (= B+0.10, not above), s11 lower, s12 level.
  Lived day 4: perseveration ("I play chess on Thursday evenings at the library." x5 on s10) is also in B (x4).
  A3 lesion trigger unmet (WRONG 27 <= 33, but RIGHT 6/10/12 < B-3 10/17/13 on 3/3).
- **Decision (Claude, owner-delegated, outside the prereg): UCD (store) is stopped as a method.** No rerun with more
  trace points: whatever its engagement read, RIGHT-CUE fails BIND-LEAD and the A3 trigger, and the self-reply attractor
  and drift both grow. Reading: depressing a tail under a sibling's cue suppresses told content in general (pooled), and the
  freed probability goes to the strongest permanent reply, not to the right memory. `Brain(uncoupled=)` stays OFF.
- **Skeptics (2x sonnet, fresh context): PARTLY / PARTLY.** All numbers reproduce. Corrections taken: the kill is a
  decision on substance, not a prereg outcome; "nonspecific" is pooled and descriptive (no lesion arm); the collapse
  trigger is intact s12, not hippocampus-off s10. Lenses: (a) engagement recorded for UCD on 9/9 nights, no lesion arm;
  (b) not a default-on candidate, refusal rows 0; (c) `where_ran` gives unknown (it ignores the life host field); the life
  records give AWS hosts for both B and UCD (A10G, same torch, fp16). No code commit is recorded in either life; the
  evidence the build matches B off-path is day-1 lived rows identical to B on 3/3 and the store-off byte-identity test.
- Cost: run 1 ~$2, run 2 ~$4 (3 g5 x ~1.3 h).
