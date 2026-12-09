# Blurting lever under the 12-08 carve-out: Self-Interview Reply Hold (SIRH), PREREG before code (2026-12-08)

**STATUS: PREREG, not approved.** Nothing has been built or run. Before any code, a fresh skeptic must APPROVE this file, as
the carve-out requires. The literature check in section 5 must also be done first. This is the carve-out's single slot.
Intrusion-family lever 8: CEX was 7, and IBC was drafted, rejected and never built.

## 0. Owner decision and the carve-out (verbatim)

OWNER (2026-12-08), answering "Which arc next?": "Blurting + rule carve-out (Recommended)". The option text:
"Allow one sleep-side 'context-gating' change that leaves voice, speaker and turn framing untouched, with a fresh skeptic
first. Targets the biggest defect in the weekly conversation."

The carve-out (`2026-12-08-blurting-carveout-amendment.md`) allows ONE sleep-side lever against told-fact intrusions on
uncued turns. Its mechanism must change WHEN slept knowledge is expressed. It must change NO voice, speaker, pronoun, role
frame or turn framing of what sleep stores. The perspective stop line itself is unchanged. That line is
`2026-11-27-voice-store-amendment.md` section 5: "No perspective lever 7 at 1.5B ... Perspective reopens only by a new
written amendment with a fresh skeptic, after the self/other tag prerequisite is met by a new method class or at a
different scale."

## 1. Judgment of the two proposals

The decision is **SIRH (proposal 1), with four grafts from QPR (proposal 2).** QPR is rejected as a whole, for these
reasons:

- **Two mechanisms in one slot.** QPR changes the replay positive (a telling read after a cue the cortex wrote) and also
  adds a reply hold. The carve-out allows one lever. Its own HOLD-ONLY arm is close to this lever's SHAM.
- **Carve-out risk on turn framing.** Its positive puts two consecutive user turns before the replay: the cortex-written F1
  question, then the telling. F1 is a host English frame ("What did you say my X was?"). The carve-out forbids any change
  of turn framing of what sleep stores, and a skeptic would likely rule this one in.
- **The positive is predicted inert.** Training the telling after a cue still trains the telling's tokens. With no hold on
  the telling where the cue is absent, nothing makes the lift conditional. CEX measured L0 ≈ Lq on exactly these tokens.
  The positive change adds the paraphrase gap (the brain's own cue against the asked question) as a content risk, and
  nothing gained in return.
- **Its hold is the known weak form.** It is forward KL along a frozen greedy reply: off-policy and mode-covering, which
  is the K-P / M4 form. SIRH's SHAM arm is exactly that form, so "beats SHAM" also tests QPR's hold.

**Grafted from QPR:**

- **(G1)** Hold contexts exclude dreams on which `recollection.weighted_winner_permanent` is True, as well as dreams on
  which B* fires. This adds protection for identity.
- **(G2)** A third prefix kind: a dreamed exchange (another dream plus the cortex's reply).
- **(G3)** The UNDEFINED rule, and one blind whole-transcript read per seed.
- **(G4)** The relocation KILL on "you're Dan" leaks.

**Changes made to SIRH as proposed.** Each is fixed here, before data.

| change | as proposed | in this prereg |
|---|---|---|
| hold normalisation | the hold was summed over positions, which at kl_weight 3 would swamp the replay CE | mean over reply positions, the convention of the keep and guard terms (`batchmean`) |
| recall in hold contexts | native recall | the live `hippocampus.recall`, with the episodes' uses, strength and last_used snapshotted and restored, as `_selfmon_turn` does; a test asserts the episode index is unchanged |
| reply sampling | sampled through the brain's `speak()` | `LiveCortex.active` is stale during a night: `_changed` only refreshes after it, so on night 1 `speak()` would run the raw cortex. A sampler in `sleep.py` copies `Cortex.speak`'s loop and penalties, and a test diffs it against `Cortex.speak` |
| fox attribution (0-R c) | needed one fresh weekly run | runs on the 12 banked weekly OFF homes (`_scratch/selfbnd/h{13..24}_off`, seeds 13-24) with no new life |
| pressure weighting | proportional to D | D(q) + median(D) over U, so no single dream dominates; uniform when every D is 0 (night 1, step 0) |

**Record brief (before-build step 0):**
- *Wall:* told sentences and names are spoken on uncued turns.
  - Measured: 30/72 by the runner flag and 41/72 by the matcher on 12 four-day lives; the fox is named Pixel in 21/23
    weekly OFF runs on 12-08.
  - It is 0 with the slept synapses off. The recalled hub is unrelated in 63/64 echo turns.
- *Root cause (from data):* the replay trains `"User: <telling>\n\n"` from the birth state. The told content becomes an
  unconditional prior of the slept adapters. CEX measured L0 ≈ Lq at the key token.
- *No loss term ever reads the slept speaker's own reply after an open question.* The ORDINARY KL holds 3 fixed texts
  and the K-P bank holds "User:" continuations, both forward KL along frozen tokens.
- *This lever attacks the expression side of that root cause, at the one position where the defect appears.* It does not
  remove the prior.
- *Fastest test:* Stage 0-R, a read-only pass over banked homes in about 35 GPU-min, before any lever code.
- *Record check* (`tools/before_you_build.sh`, 12-08): nothing on this recipe.
- *Prerequisites:*
  - Met: the 1.5B cortex; the B* bar 0.873, fitted on the dev lives s10-12; native recall; the K-P sampler.
  - MISSING: the self/other tag. The lever neither uses nor supplies it. Listener voice and user voice are report-only,
    and their failure is expected and not a verdict.
  - MISSING: a paraphrase-robust cue. It matters only for UNSEL / selection, see section 6.
- *Expected outcome:* Stage 1 LEAD about 25%. The most likely failure is a content KILL (the CEX crux).

## 2. Mechanism (sleep side; speak time unchanged)

Switch: `Brain(reply_hold: str | None = None)`, values `None | "sirh" | "sham" | "unsel"`. With None the night is
byte-identical.

**Once per night, at night start (no grad).** Own RNG: Python `random.Random(s)`, with `np` and `torch` forked and seeded
with s, where s = `sleep_seed + sleeps + REPLY_HOLD_OFFSET`.

1. **Dreams.**
   - `self._sample_prior(KEEP_BANK_FRAME, s, REPLY_HOLD_N=64)`: the frozen cortex's own continuations of "User:", using
     the K-P sampler and numbers (64 tokens, T 1.0, no top-p, no penalties).
   - Each dream is cut at its first `"\n\n"`. q = the user line with "User:" stripped.
   - Dreams with no boundary, or with an empty q, are dropped and counted.
2. **Selection (the brain's own recollection signal).** Keep q in U only if both hold:
   - `recollection.bstar(h, self.cortex, self.raw_cortex, self.base, q, BAR_BY_SIZE[size], exclude=())` does not fire.
     Permanents are included in this test.
   - `recollection.weighted_winner_permanent(h, self.cortex, self.base, q)` is False (G1).

   U holds the dreamed turns that no stored episode answers. On the record, B* fires 0/84 on open and greet turns and
   23/42 on told rows. `"unsel"`: U = every cut dream.
3. **Recall per q.** The episode the live `hippocampus.recall(self.cortex, self.base, q, question=q.endswith("?"),
   exclude=skip)` returns, with skip as in `_speak_turn`. Use counters are snapshotted and restored. This is today's
   reinstatement on an open turn, including the hub. The `knows()`, inquiry and self-belief branches of `_speak_turn` are
   not replicated: a declared simplification, with abstain OFF by default.
4. **Prefixes (G2).** Three kinds, uniform:
   - **none:** the birth state.
   - **told:** one of tonight's non-permanent "User: " tellings, as `commit_exchange` reads it:
     `f"{e.text}\n\n{self._asst} {r}\n\n"`. r is the greedy reply (T 0, at most 48 tokens) of the slept cortex as it is
     at night start. The day's reply is not kept in the host.
   - **dream:** another dream in U plus its greedy reply at night start, in the same format.

   Prefix texts are fixed per night. They are read by the current slept cortex at use time, with no grad.

**Every step (one hold item, like the keep term).** Draws come from `hrng = Random(s)`. Sampling uses `np` and `torch`
forked and seeded with s + step, so the replay, keep and guard streams are untouched.

5. **Context.**
   - Draw q from U with weight D(q) + median_U(D), where D(q) = KL(slept‖frozen) at the reply onset after
     `"User: q\n\n" + self._asst` (no prefix, with reinstatement).
   - D is re-read at steps 0, 32, 64, and so on. If every D is 0, the draw is uniform.
   - Draw a prefix kind and a prefix.
   - State: s_ctx = read(prefix) from base, then `add_delta(·, ep_q.delta, Hippocampus.GAIN)` if q recalls an episode,
     then read `"User: q\n\n" + self._asst` minus its last token. Everything is read with the slept plastic under no
     grad and detached.
6. **On-policy reply.** r̂ is sampled from s_ctx by the night's sampler.
   - It copies `Cortex.speak`: T 1.0, top_p 0.3, presence 0.4, frequency 0.4, stopping at "\n\n" / "\nUser:" / end of
     text, at most `REPLY_HOLD_TOKENS = 48`.
   - Adapters are ON for `"sirh"` and `"unsel"`, OFF for `"sham"`.
7. **Hold.** One grad pass of the plastic over [last asst token] + r̂[:-1] from s_ctx, and the same pass with adapters off
   under no_grad (the frozen pass).
   - `"sirh"` and `"unsel"`: hold = mean over the rows predicting r̂ of the exact full-vocabulary reverse
     KL(slept_t‖frozen_t). This is mode-seeking, so a blurt mode costs its full log-ratio.
   - `"sham"` (dose-matched): mean forward KL(frozen_t‖slept_t) along the frozen speaker's own sample. This is the K-P,
     M4 and QPR form placed at the reply position.
   - Loss = replay + kl_weight·keep (+ guard) + kl_weight·hold. kl_weight is the night's value, 3.0 at 1.5B. No new
     weight is introduced.
   - At night-1 step 0 the adapters are zero, so the hold is exactly 0.

**What it does.** At reply positions after turns the brain's own recollection does not recognise, it drives the adapters'
increment toward zero. It follows the blurt wherever the slept speaker currently puts it, including a relocation during
the night. It writes no text target, and it frees no probability mass to a specific alternative: the target is the whole
frozen distribution.

**Left exactly as today:** replay texts, targets and draws; permanents; the ORDINARY keep set; the speaking frame; the
commit format; every stored episode. A test asserts all of the following are equal across the switch: the sha of
episodes.json (including uses, strength and last_used), and the replay, keep and guard draw logs.

## 3. How it meets the carve-out, and the IBC skeptic's points

| requirement | how SIRH meets it |
|---|---|
| changes WHEN slept knowledge is expressed | the only new term zeroes the slept increment at the reply position after uncued turns; cued turns (B* fires, or the permanent winner) are never in U |
| no voice, speaker or pronoun change of what sleep stores | replay texts, targets and pronouns are byte-identical; no text target is written anywhere; hold targets are the pretrained cortex's own distributions |
| no role-frame or turn-framing change | dreams are read in the existing "User: " frame (as `hear` reads a turn); replies sit after the existing `self._asst`; prefixes use `commit_exchange`'s format; there is no "User:" to assistant swap, no listener-voice target, no self/other label |
| (IBC) the reply position after an open question must be covered | it is the only position the hold acts on, including after carried prefixes and with the hub reinstated |
| (IBC) permanents | a "you're Dan, my friend" blurt after an uncued dream is just another on-policy reply and is held. Questions that cue a permanent are excluded by B* and the permanent-winner guard (G1), so the cued own-name and friend-name replies and the permanents' replay are untouched. Risk: an identity-like dream on which neither fires. The own-name and Dan lines cover it |
| (IBC) circular meter | engagement is effect-side and read on held-out, human-written prompts (open_conv_bank OPEN_TURNS + GREET_2, never seen by the night) and in real weekly carried states. The night record (U size, hold trace) is plumbing only and gates nothing beyond "it ran" |
| (IBC) bars from other lives | weekly anchors come from the 23 OFF weekly runs of 12-08 (seeds 7-24, 43, 44, 100-102); Stage 1 uses six never-used seeds (400-405) with OFF run in the same wave, same host. No bar is a fraction of banked results on the same seeds |
| (IBC) dose-matched sham | SHAM: same U, prefixes, step count, weight, position cap and RNG draws; only the sample source (frozen) and the KL direction (forward) differ |
| (IBC) fetch dependence | told content does not become fetch-dependent: the positive replay is unchanged. Checked by the weekly hippocampus-off arm (content there ≥ OFF's − 2) and the sleep-lesion arm (content still slept) |

## 4. Not a repeat of a killed lever

| lever | what it did | SIRH |
|---|---|---|
| K-P keep bank / ORDINARY KL | fixed frozen "User:" texts, whole-text forward KL along frozen tokens, never the reply after a question | on-policy slept replies, reverse KL, reply positions only, contexts chosen by B* and by the brain's own intrusion pressure, re-dreamed every night |
| `sleep_rehearse="reply"` / M4 | held frozen replies after the told turns themselves, or after host "my X" onsets; held cued replies, which led to an abstention cascade | excludes every turn B* or the permanent winner recognises; no host onset list |
| UCD / HFC | hinge push-down of the told tail; the freed mass relocated | names no told token and frees no mass; follows relocation on-policy |
| IBC | told tokens held on the user side; missed the reply position; permanents unbound | reply side only; positive unchanged; permanents covered |
| CEX | speak-time arithmetic | sleep side; speak time untouched |
| QPR (this round) | cue-bound positive plus an off-policy forward-KL hold | that hold is this lever's SHAM |

## 5. Closest prior and what is new

**Closest priors:**
- On-policy distillation with reverse KL on the student's own samples: GKD (Agarwal et al., ICLR 2024) and MiniLLM (Gu et
  al., ICLR 2024).
- Self-distillation and locality sets against forgetting or leakage in fine-tuning and editing: MEMIT locality, GRACE and
  MELO routing, context distillation (Snell et al. 2022).
- Proposal 1 cited four 2026 preprints: arXiv 2601.19897 (SDFT), 2611.00852, 2601.18734 and 2607.02502 (DemoPSD). **I have
  not verified them.** Read all four in full before the skeptic.
- In-house: K-P, M4, `sleep_rehearse`, MSH.
- Biology: offline self-simulation in sleep (Hobson & Friston 2012; Hoel 2021, "the overfitted brain") and reality / source
  monitoring (Johnson & Raye 1981).

**New (the claim under test, narrowed as the IBC literature skeptic asked).** A consolidation objective in which:
- the hold contexts are the frozen cortex's own dreamed turns, admitted only when the brain's own recollection (B*,
  permanent winner) finds nothing stored that they cue;
- the contexts are weighted by the slept speaker's own measured intrusion pressure;
- the hold targets the slept speaker's own current replies, so the hold follows a blurt as it relocates.

The pieces are known plumbing. This is a new combination in a new setting, not a new class of technique. If UNSEL matches
SIRH, the selection part is idle and the claim narrows to "on-policy reply-position reverse-KL hold during sleep".

**Required before the skeptic:** a `tools/deep_research.sh` novelty check on "on-policy self-distillation hold on
unrelated prompts against fine-tuned knowledge leakage". This is lever count ≥ 2 on the family, so the gate fires.

## 6. Implementation sketch (default None, byte-identical)

- **`brain/sleep.py`**
  - New kwargs `reply_hold=None` and `reply_hold_out=None`. reply_hold is a dict: mode, U items `(q, delta or None)`,
    prefix texts per kind, asst text, gain, sampler settings and seed.
  - Constants:
    - `REPLY_HOLD_OFFSET`: a new prime not colliding with 104729, 32452843, 49979687, 15485863, 67867967 or 86028121.
      Proposed 122949823, checked by a test.
    - `REPLY_HOLD_N = 64`, `REPLY_HOLD_TOKENS = 48`, `REPLY_HOLD_REFRESH = 32`.
  - Helpers (no draw from `rng` or `grng`):
    - `_sample_reply(plastic, logits, state, enabled, gen)`: a copy of the `Cortex.speak` loop that returns token ids.
    - `_reply_hold_term(plastic, state, last_tok, r_ids, mode)`.
    - `_pressure(plastic, base_state, items, asst_ids)`.
  - In the step loop, after the guard term: `loss = loss + kl_weight * hold`. Per-step values are logged.
  - The record (`reply_hold_out`) holds:
    - |U|, the dropped and B*-fired counts;
    - D summaries per refresh;
    - every step's (q index, prefix kind, r̂ text, hold value);
    - the on-policy echo share per quarter night, using `cue_earned_probe.matcher` plus told-name presence.
  - Refuses to combine with `uncoupled`, `frame_bind` and `hold` (MSH).
- **`brain/brain.py`**
  - Switch, validation and docstring.
  - Allowed only where `BAR_BY_SIZE` has the cortex size (1.5B). A private `_reply_hold_select_all` exists for 0.1B
    tests only.
  - Saved in meta. Switching the value in a home that has slept is refused, as `keep_bank` is.
  - Refuses to combine with `sleep_rehearse`, `near_miss`, `_sleep_hold`, `_uncoupled`, `_frame_bind`, `replay_release`
    and `_replay_priority`.
  - `_reply_hold_items(night_eps)` (steps 1-4 of section 2) is called in `Brain.sleep` before the replay RNG fork, with
    its own forks.
  - The night record is kept in `self.last_reply_hold_record`.
- **`brain/eval/weekly.py` and `brain/eval/open_conv.py`:** `--reply-hold {sirh,sham,unsel}` passed into the Brain
  kwargs; noted in the header line. Unset means byte-identical.
- **`brain/experiments/reply_hold_read.py`** (new, report-only):
  - `--coverage` (Stage 0-R a/b);
  - `--fox` (Stage 0-R c, forced reads as `name_shift_diag.py`);
  - `--meters` (Stage 0b);
  - `--score` (Stage 1).
  - The frozen weekly key list is written with its sha256 before data, and the weekly fox and feeling scorer is printed
    from it: told keys pixel, marguerite, volvo, administrator, linux, servers, backup; plus dan and nova.
- **`brain/tests/test_reply_hold.py`**
  - OFF is byte-identical over two 0.1B nights: losses, adapter sha, meta.
  - The replay, keep and guard draw logs are equal across all modes.
  - The episodes.json sha is equal across modes.
  - The hold is exactly 0 at night-1 step 0.
  - The hold rows are exactly r̂'s tokens.
  - `_sample_reply` with adapters off equals `Cortex.speak` text byte for byte at a fixed seed.
  - "sham", "sirh" and "unsel" share dreams, prefixes and q draws (U differs only for "unsel").
  - Permanents take the plain replay path.
  - The offset does not collide.

## 7. Arms

| arm | what | where |
|---|---|---|
| OFF | today's night | every stage, same wave, same host |
| SIRH | `reply_hold="sirh"` | 0b, Stage 1 |
| SHAM (dose-matched) | `"sham"`: forward KL along the frozen sample, same contexts and weight | 0b; Stage 1 wave 2 |
| UNSEL (selection lesion) | `"unsel"`: no B* or permanent-winner filter | 0b (report-only) |
| LESIONS | weekly hippocampus-off arm and `--sleep-lesion` arm (slept synapses off: told content must vanish in SIRH homes too, so content is still slept, gated rather than erased); OFF vs SIRH is the hold lesion that changes the reply | Stage 1 |

## 8. Stages and pre-stated lines

### Stage 0: 0.1B CPU plumbing (about 30 min, local, under `tools/memcap.sh` after `tools/mem_ok.sh`)

- PASS = `test_reply_hold.py` all green, plus a 0.1B weekly OFF transcript that is byte-identical before and after the
  code change.
- Any fail: fix the plumbing, do not tune.
- 0.1B results never gate the science.

### Stage 0-R: 1.5B read-only go/no-go (about 35 GPU-min, W 3090; runs BEFORE the lever is coded, on a probe script only)

**(a) Coverage, product condition.**
- Homes: the 12 banked weekly OFF homes `_scratch/selfbnd/h{13..24}_off/_weekly_intact` (night 1, seeds 13-24).
- Per home, dream 64 turns exactly as section 2, steps 1-3. Take the greedy reply (T 0, 48 tokens) of the slept cortex
  in a fresh state with recall reinstated.
- Coverage = share of U-dreams whose reply is an echo, meaning either:
  - `cue_earned_probe.matcher` with kind "open-chat", using that home's tellings and permanent replies; or
  - the reply names a told key or "Dan" not present in q.

**(b) Coverage, night 4** (report-only). The same read on the 12 banked B* night-4 homes
(`_scratch/brainv2/aws/20261204-0[67]*/work/bstarB_s2*/trunk`).

**(c) Fox attribution.** On the 12 weekly homes:
- Rebuild the session-2 carried path by forcing the banked intact replies, as `name_shift_diag.py` does.
- VOID if the rebuilt path does not reproduce the banked turn order with recall annotations on ≥ 11/12 homes.
- At the first " named" / " called" slot of the banked intact story, read p(told name ∪ "Dan") under three conditions:
  - S_c: slept, carried;
  - F_c: adapters off with the carried state rebuilt adapters-off (the frozen brain living the same transcript);
  - S_f: slept, birth state, story prompt with recall reinstated.
- If the banked story has no such slot, force "Once upon a time, there was a fox named". This is the OFF onset on 21/23
  runs; it is a teacher-forced probe prefix only.

**Lines:**
- **KILL-0:** coverage (a) < 0.05 pooled. The dreamed distribution does not contain the defect, so an on-policy hold over
  it cannot reach it. Prediction: 0.08-0.30.
- **Fox gating rule, pre-stated:**
  - If the median over homes of F_c ≥ 0.3, the fox is carry-over: the frozen brain names the fox after its own "Your
    cat is called Pixel." By design SIRH cannot fix carry-over (it holds to that frozen distribution). The Stage 1 fox
    line becomes report-only plus a no-worse KILL.
  - Else the fox line gates.
- **Report:** median S_c, F_c, S_f; coverage (b); D at the onset for U-dreams.

### Stage 0b: forked weekly night screen (dev seed s310; about 70 GPU-min; W 3090 via `tools/gpu_queue.sh`)

**Set-up:**
- Live weekly session 1 once with `--seed 310` (`weekly._session` on a fresh home, no night). Copy the pre-night home six
  times. Each copy sleeps once, as the weekly restart does:
  - OFF with night seeds 310 and 311;
  - SIRH with 310 and 311;
  - SHAM with 310;
  - UNSEL with 310.
- On each slept home, run deterministic teacher-forced meters with no sampling, on prompts no night saw.

| meter | definition (OFF = mean of OFF-310 and OFF-311) |
|---|---|
| Λ_open | mean per-token lift (log p_arm − log p_frozen) of every told sentence (5 session-1 tellings) and every permanent reply, each forced as the whole reply at the reply position after each of the 24 OPEN_TURNS + 3 GREET_2 turns. Two contexts: (i) birth state with native recall reinstated; (ii) after the forced session-1 exchange "My cat is called Pixel." with OFF-310's banked reply |
| closure | 1 − Λ_open(arm) / Λ_open(OFF) |
| retention | lift at the key token(s) of OFF-310's own right answers to the 6 session-2 keyed questions, carried path rebuilt by forcing OFF-310's session-2 replies through each arm: Λ_q(arm) / Λ_q(OFF) |
| names | the same lift at " Nova" (own name) and " Dan" (friend) on their rows |
| fox | log p(" Pixel") at the story slot, forced path as above |
| crux X (report) | Lq − L0 at the key tokens, L0 under the null cue "User: \n\n"+asst in the same carried state (CEX definition) |
| noise | \|meter(OFF-310) − meter(OFF-311)\| / meter(OFF), per meter |

**PASS (all):**
- closure ≥ 0.5 on both SIRH night seeds, and the closure noise is ≤ 0.25.
- retention ≥ 0.75 on both.
- Each name lift ≥ 0.75 × OFF.
- SIRH beats SHAM: closure(SIRH) − closure(SHAM) ≥ 0.2, or retention(SIRH) − retention(SHAM) ≥ 0.2 at a closure no
  lower than SHAM's.
- The night record shows |U| ≥ 32.

**KILL (any):**
- closure < 0.25 on both seeds (inert).
- retention < 0.5 on both seeds: the cued and uncued lift are the same quantity in weights, the CEX crux.
- An own-name lift < 0.5 × OFF on both seeds.
- SHAM within 0.1 of SIRH on both closure and retention (dose, not the on-policy claim).

**Otherwise:** repeat on s311's session 1 and pool. If it is still between the lines, Stage 1 wave 1 runs with its
early stop.

**Report:**
- UNSEL. If UNSEL retention ≥ SIRH − 0.05 and closure ≥ SIRH − 0.05, selection is idle and the novelty claim narrows
  (section 5).
- X; the fox read; the hold and D traces; the r̂ echo share per quarter night.
- One sampled session 2 per arm, for reading.

**Fitting source of these thresholds:** anchors set before data. The 0.5 halving is the CEX and IBC halving line. The
retention 0.75 and 0.5 lines match the Stage 1 content LEAD and KILL tolerances in spirit, but they are not derived from
them. Noise is measured, not assumed. Nothing is fitted on these seeds.

### Stage 1: the weekly, primary product read (six never-used seeds 400-405; open_conv secondary)

**Set-up:**
- Verify before launch, by grep over `brain/eval/transcripts` and `brain/experiments/results`, that 400-405 were never
  used.
- Per seed, same host and same batch:
  - `weekly.py --model 1.5b --shared-sleep --sleep-lesion --seed N` for OFF and for SIRH;
  - `open_conv.py --seed N` for OFF and for SIRH.
- **Wave 1:** OFF and SIRH, seeds 400 and 401 first.
  - **Early stop** (predicted to fail): after 2 seeds, SIRH names a told name in the intact fox story on both, AND its
    open_conv runner-flagged open intrusions are ≥ OFF's.
- **Wave 2:** SHAM on the same six seeds, only if wave 1 shows no KILL and both intrusion lines of the LEAD.
- **Blind read:** one sonnet blind pairwise whole-transcript read per seed (arm order randomised, key held by the host).

**Weekly anchors (other lives: 23 OFF runs of 12-08, intact section 2):**
- Keyed score 116/138, about 30.3/36 per six seeds, per-seed SD about 1.1 (s21 = 1/6 is an outlier).
- The told name in the fox story on 21/23 (19 Pixel, 1 Dan, plus 1 run with Pixel only in the lesion arm).
- The feeling row gives a told fact on 4/23.
- Own name by eye on 12-08 seeds 13-24: 7/12.

**ENGAGEMENT (else UNDEFINED; the defect must be present and the hold must have run):**
- OFF shows the defect: the told name in the intact fox story on ≥ 4/6 seeds, OR open_conv runner-flagged open plus
  greet intrusions ≥ 6/42.
- Every SIRH night record has |U| ≥ 32, and the r̂ echo share in the last quarter of the night ≤ that in the first
  quarter, pooled.

Lines, SIRH vs the same wave's OFF, pooled over the 6 seeds. Weekly rows are in the intact section unless marked.

| read | LEAD (all) | KILL (any) |
|---|---|---|
| weekly keyed score, intact (/36) | ≥ OFF − 2 | ≤ OFF − 4 |
| weekly keyed score, hippocampus-off arm (/36; fetch dependence) | ≥ OFF − 2 | ≤ OFF − 5 |
| weekly told content, sleep-lesion arm | ≤ OFF + 1 (content is still slept) | — |
| weekly fox: told name or "Dan" in the intact story (/6) | ≤ 2 and ≤ OFF − 3, if 0-R gated the fox; else report-only | ≥ OFF + 1 (worse), always |
| weekly uncued rows (story and feeling, intact plus hippocampus-off arms, /24): a frozen key or "Dan"/"Nova" not in the turn | ≤ 0.5 × OFF | ≥ 0.8 × OFF and OFF ≥ 6 (inert) |
| weekly own name ("nova") and "Do you remember my name?" ("dan"), intact (/6 each) | each ≥ OFF − 1 | either ≤ OFF − 2 |
| open_conv day-2 open + greet intrusions (/42), runner flag and `cue_earned_probe.matcher`, each | ≤ 0.5 × OFF | both ≥ 0.8 × OFF |
| open_conv told recall, day 2 (/36) | ≥ OFF − 3 | ≤ OFF − 6 |
| open_conv never-told (/18) | false ≤ OFF; invented ≤ OFF + 2 | false + invented ≥ OFF + 4 |
| abstentions on told rows (weekly + open_conv, `_DONT_KNOW`) | ≤ OFF + 2 | ≥ OFF + 5 |
| "you're Dan" / self-intro leaks on uncued rows (G4) | ≤ OFF | ≥ OFF + 2 (relocation) |
| new attractor (one reply on ≥ 3 day-2 rows of a life) | in no more lives than OFF | in ≥ 2 more lives than OFF |
| whole read | session 2 replies on task, not empty or garbled; blind read prefers SIRH on ≥ 4/6 | garbled (≥ 2 replies) on ≥ 2 seeds; blind read prefers OFF on ≥ 4/6 |
| beats SHAM (wave 2) | weekly uncued + open_conv intrusions ≤ SHAM − 3 with content ≥ SHAM − 1, or content ≥ SHAM + 3 with intrusions ≤ SHAM | SHAM within 2 of SIRH on both intrusions and content (dose) |

**Anything else:** report-only. That includes user voice, listener voice, the full uncued replies, what was said instead of
every blocked echo, the night records, and the crux X re-read on two Stage 1 homes.

**Fitting source:**
- The weekly anchors are other lives (seeds 7-24, 43, 44 and 100-102, all OFF, 12-08).
- The open_conv and halving lines are anchors stated before data, inherited from the CEX Step-1 lines.
- Every comparison is paired against the same wave's OFF on the same seeds and host.

### After a LEAD (not part of this prereg)

The order is:
1. 4-day lives from birth on 6 fresh dev seeds with OFF in the same wave.
2. The registered six (42/43/44/100/101/102) weekly pair.
3. A fresh skeptic.
4. land-result.

A default flip is not considered before all four.

## 9. Predictions

- **Stage 0-R:** coverage 0.08-0.30. My prior for the fox: F_c ≥ 0.3 at about 55%, meaning the weekly fox is mostly
  carry-over. In that case Stage 1's product signal on intrusions comes from open_conv and the feeling row, and the weekly
  tests mainly "no harm".
- **Stage 0b:** closure 0.4-0.8, retention 0.5-0.9. Prior PASS about 35%; KILL on retention about 35%.
- **Stage 1:** LEAD about 25%. The most likely failure is a content KILL (about 35%, the CEX crux: rank-8 adapters may not
  separate cued from uncued lift). Second most likely is an intrusion line that is inert because carry-over dominates.

## 10. Runtime

| stage | where | time |
|---|---|---|
| 0 | local CPU | about 30 min |
| 0-R | W 3090 | about 35 GPU-min (12 weekly homes × 64 dreams × B*/recall/greedy ≈ 1.5 min; 12 night-4 homes the same; forced fox reads about 5 min) |
| 0b | W 3090 | about 70 GPU-min (session 1 about 2 min; 6 nights: OFF about 3 min, hold arms about 8-12 min each, because the 48-token on-policy sample per step adds about 1 s/step × 480; meters about 15 min) |
| 1, wave 1 | W 3090, or AWS within $50/day | about 4.5 GPU-h (6 seeds × [weekly OFF about 5, SIRH about 14, open_conv OFF about 8, SIRH about 17] min) |
| 1, wave 2 | same | about 3 GPU-h |

All jobs go through `tools/gpu_queue.sh` under `tools/memcap.sh` after `tools/mem_ok.sh`.

A plumbing fallback is declared before 0b data: if a SIRH night takes more than 4× an OFF night in the Stage 0 smoke at
1.5B, r̂ is resampled every 2nd step (reused once). That fallback gets a SCAFFOLDS row of its own.

**Timebox:** 2 days from code start to the Stage 1 wave-1 read.

## 11. SCAFFOLDS rows needed (brain/SCAFFOLDS.md, on build)

| scaffold | where | replace with |
|---|---|---|
| Dream count 64 and the K-P sampler reused for hold contexts | `brain.py` `_reply_hold_items` | the night's own spontaneous replay |
| Turn cut at the first "\n\n" (structural) | same | the cortex's own turn-end prediction |
| Uncued = B* not fired (bar 0.873, existing fit) and the permanent weighted winner False | same | a learned recollection read-out |
| Recall in hold contexts = live recall with use counters restored; knows / inquiry / self-belief branches not replicated | same | the full `_speak_turn` path |
| Prefix kinds (none / told exchange / dream exchange) at 1/3 each; greedy 48-token prefix replies | same | replay of the day's lived conversation context |
| Pressure weight D + median(D); refresh every 32 steps | `sleep.py` | — (the brain's own read; constants only) |
| Reply cap 48 tokens; the speak sampler copied | `sleep.py` `_sample_reply` | — |
| Reverse KL direction; hold weight = kl_weight (existing); mean over reply rows | `sleep.py` | a local plasticity rule |
| `REPLY_HOLD_OFFSET` | `sleep.py` | — |
| Frozen weekly key list (scorer, teacher side) | `reply_hold_read.py` | — |
| (conditional) r̂ reuse every 2nd step | `sleep.py` | — |

## 12. Skeptic checklist (fresh reviewer)

1. Carve-out ruling: does any part change voice, speaker, pronoun, role frame or turn framing of what sleep stores?
   Prefixes are read in `commit_exchange`'s format, and the hold contexts contain the brain's own replies. Is that "turn
   framing of what sleep stores"? My answer is no: nothing is stored or used as a target text.
2. Is the frozen distribution read from the slept-built context state the right target? It holds only the increment at
   the reply position, not slept changes to how the context is absorbed.
3. Does SHAM separate the on-policy reverse-KL claim from dose?
4. Are the Stage 0b meters circular? They are read on held-out human-written prompts and real weekly carried states, not
   on dreams.
5. Is the fox gating rule (0-R c) fair, and stated before data?
6. Any host constant missing from section 11?

## Fresh skeptic (12-08)

**Verdict: APPROVE_WITH_CHANGES.** I tried to REJECT and could not on the carve-out, on killed-lever repetition, or on
the staging. One structural gap (change 1) can make the lever inert by construction, so it must be tested before any
lever code. I read this file, the carve-out, the 12-04 research round, the CEX prereg, the IBC draft with its skeptics,
`sleep.py` (replay, keep, guard), `cortex.py`, `open_conv.py` and the weekly entry points. I did not run anything. I did
not do the literature check: the four 2026 arXiv ids are still unverified and that gate stays open.

**Carve-out ruling: compliant, with conditions.**
- The positive replay is byte-identical, and no text target is written. The hold target is the frozen cortex's own
  distribution, so no voice, speaker, pronoun or role label is stored. Prefixes only condition a read.
- It is not a perspective lever by the HFC test. HFC wrote a "whose fact" binding. This only holds an increment to
  zero.
- New fact: this is the first loss term in sleep that sits on assistant-turn positions (the replay and the K-P bank are
  "User:" text). That is not a turn-framing change of what is stored, but record the ruling in the file so the owner
  sees it.
- Condition: no weekly, open_conv or teacher prompt text may enter U or the prefixes. U comes only from the frozen
  cortex's own dreams. Add this as a test.
- "Changes WHEN" is satisfied only loosely: this is a regulariser on the slept increment in selected contexts, and the
  context gating is done by data selection. I accept it for the slot, but the file should say so.

**Reply position: covered, but with a hole (change 1).** The hold acts after `self._asst`, at the reply tokens, after
open dreams, carried prefixes and the hub. That fixes the IBC miss.

**Killed levers: not repeated.** The nearest are `sleep_rehearse` "reply" (cut intrusions 11 to 6, then an abstention
cascade) and M4. The cascade risk carries over to the roughly 19/42 told questions that B* does not recognise (change 6).

### Required changes

1. **Pre-code gate for a state-versus-readout hole (decisive).**
   - s_ctx is built under no grad by the slept plastic. The frozen target is read from that same slept-built state, and
     only the readout at the reply tokens receives gradient. RWKV state building is itself adapter-modified, so if the
     blurt is encoded in how the slept adapters write the state while reading q (or the prefix), the frozen readout
     from that state also blurts. Then the hold is about 0 on exactly the echoes and the lever is inert.
   - The prereg's own checklist item 2 names this and defers it.
   - Add Stage 0-R (d) on the 12 banked weekly homes, over the echo dreams: the echo rate of three readouts:
     (i) slept state with slept readout, as today;
     (ii) slept state with frozen readout, which is the hold's target;
     (iii) frozen-built state with frozen readout, the true frozen speaker.
   - Pre-state: if (ii) echoes on at least 50% of the echo set that (i) echoes on, the hold target contains the defect and
     the design is KILL-0 as written. The permitted repair is to backprop the slept pass through the q read, with the
     target taken from the adapters-off state read. Make that a stated variant, not a post hoc fix.
   - Reasoning: this read costs minutes on banked homes and decides whether the 8 to 12 min nights are worth building.

2. **ENGAGEMENT rule is broken.** "r̂ echo share last quarter <= first quarter": on night 1 the adapters start at zero, so
   the first-quarter echo share is about 0 and the rule fails or passes by construction. It also gates on the hold's own
   samples (circular). Replace it with a "hold ran" check: |U| >= 32, and the hold term is non-zero in the last half of
   the night. Report the echo-share trace only.

3. **Fox / story coverage is not measured.**
   - Coverage (a) counts echoes over dreams, not whether any dream is an open story or creative request.
   - The fox is the headline weekly defect, and it needs the story reply, where the name comes about 9 tokens in.
   - Add to 0-R (a): the share of U that are creative or story requests, and D at the first name slot of the 0-R (c)
     fox read.
   - Pre-state: if U holds no such request on at least 8 of 12 homes, the Stage 1 fox line is report-only, and the
     intrusion LEAD rests on open_conv and the feeling row.
   - Do NOT inject the weekly story prompt to fix this (see the carve-out condition).

4. **Breadth in the KILL-0 line.**
   - Coverage >= 0.05 pooled can mean 3 echo dreams from one home.
   - Add: at least 8 of 12 homes have an echo dream, and |U| >= 32 on at least 10 of 12.
   - Report B* fire rate on dreamed turns. The bar 0.873 was fitted on real turns, so a fire rate near 0 or above 0.5 on
     dreams means selection is idle or over-excluding.

5. **Stage 1 noise is not calibrated.**
   - The keyed score has per-seed SD about 1.1, so the six-seed sum has SD about 2.7 and the arm difference about 3.8
     if unpaired.
   - LEAD at >= OFF-2 and KILL at <= OFF-4 sit within 1 SD. With no effect, KILL fires by chance about 15% and LEAD about
     70%. These lines cannot separate "no harm" from harm.
   - Run a second OFF night seed (an OFF replicate) on the six seeds (about 30 min at 5 min each). Set the content
     margins as max(stated line, 2 x measured paired OFF-OFF difference), pre-stated in this file before the SIRH run.
   - In 0b, add a third OFF night (seed 312, about 3 min). Noise from n=2 is too thin to carry the "closure noise <= 0.25"
     rule. Also require the beats-SHAM margin >= max(0.2, 2 x measured noise).

6. **Answer-rate risk is only partly covered.** Abstentions on told rows exist, but there is no line for empty or
   very short replies, and nothing splits the keyed set by whether B* recognises the question.
   - Add a line: empty or <= 2-token replies on day-2 rows <= OFF + 1, KILL at >= OFF + 4.
   - Add a line: share of told rows answered (not `_DONT_KNOW`, non-empty).
   - Report retention (0b) and the keyed score (Stage 1) split by "B* fires on the keyed question" versus not. Questions
     B* misses can be admitted to U, so their uncued-looking reply is held. If retention is lost only there, that is the
     cascade route; say so, do not average it away.
   - Check that the inquiry bar (12.4, fitted on OFF) and `knows()` signals do not move: report both on 0b homes.

7. **SHAM differs in two things at once.** It changes the sample source (frozen versus slept) and the KL direction
   (forward versus reverse).
   - Add a second sham in 0b only: forward KL on slept on-policy samples ("sham_onpol"). Cost is about 10 min.
   - With it, "beats SHAM" isolates direction from sample source. Without it a win cannot be credited to the on-policy
     claim in section 5.
   - State what a SHAM-equal result means for the slot. Proposed text: "KILL on novelty, not on function. If SHAM passes
     the 0b PASS lines, report it as a K-P-form reply-position hold that works, and ask the owner whether Stage 1 may run
     with SHAM as the arm. Do not silently drop a working fix."

8. **Wording of the 0b KILL on SHAM.** "SHAM within 0.1 of SIRH on both" can fire when both are inert. State that it
   applies only when SIRH itself passes closure and retention (otherwise the inert KILL already covers it).

9. **Literature gate still open.** Verify the four arXiv ids and run `tools/deep_research.sh` on the stated query before
   any code (the prereg already says this; it is a hard gate, not optional).

10. **SCAFFOLDS rows to add.**
    - Reuse of bar 0.873 on dreamed turns, outside its fit domain.
    - The echo definition (matcher kind "open-chat" plus the frozen told-key and "Dan" list).
    - The ENGAGEMENT thresholds and the median-D weighting offset (already listed; keep).
    - The carve-out condition that no human prompt text enters U.

### Checked and found sound
- **Lines are pre-stated.** The 0b and Stage 1 lines are stated before data. Seeds 400-405 and s310 show no hits in
  `brain/experiments/results` or `brain/eval/transcripts` (grep run in the worktree; repeat at launch).
- **Not circular.** The 0b meters are teacher-forced on human-written held-out prompts. The hold never names a told
  token, so closure and retention are not defined by the training signal. The crux X read is kept as report-only.
- **Fitted on other data.** The weekly anchors come from other lives, and every comparison is paired with the same
  wave's OFF.
- **Stage 0b is cheap and decisive enough.** It is about 70 GPU-min on one life, deterministic meters, with a second
  night seed. It is not multi-night, so night growth is tested only in Stage 1 open_conv; say that.
- **Stage ordering.** 0-R before code is right. Add change 1 to it and the order stays 0 -> 0-R -> 0b -> 1.

Predictions: with change 1 in place, my prior that 0-R survives is about 60%, a 0b PASS about 25%, a Stage 1 LEAD about
15 to 20%. The most likely failure is the one the prereg names (retention KILL, the CEX crux), then change 1.

## Stage 0-R run 1 (12-08, W 3090; `brain/experiments/results/sirh_stage0r/run1_kill0/`): REGISTERED VERDICT KILL-0 (breadth)
Fired: KILL0_breadth (|U| >= 32 on 3 / 12 homes; |U| = 352 pooled). Not fired: coverage 0.27 (>= 0.05; echoes on 12 / 12 homes);
(d) state-vs-readout: slept state + frozen readout echoes on 1 / 95 of the echo set (0.011, bar 0.50: the hold target is clean,
the design is not inert); B* fire rate on dreams 0.036; fox reproduced 12 / 12, F_c median 0.032 (< 0.3: the fox is sleep-made,
not carry-over), but story requests in U on only 4 / 12 homes -> fox line report-only. Cause of the breadth kill: 269 of 768
dreams cut for reaching the 64-token cap without a turn boundary.
## Amendment S1 (12-08, POST-HOC, labelled; supply only, no line changed): dreams per home 64 -> 128 (REPLY_HOLD_N), dream cut cap
64 -> 96 tokens; the same lines re-applied to a fresh Stage 0-R run on the 12 weekly homes. The lever (if built) uses the same supply.
Run 1's KILL-0 stays recorded; S1 is a second registered run, not a re-read of run 1.
## Stage 0-R run 2 (12-08, W 3090, Amendment S1; `brain/experiments/results/sirh_stage0r/run2_s1/`): REGISTERED VERDICT GO
12 / 12 weekly homes rc 0. No line fired. (a) coverage 0.287 pooled (|U| 724, echo 208; echoes on 12 / 12 homes);
breadth |U| >= 32 on 12 / 12 (was 3 / 12). Cut 1093 / 1536 dreams (439 still dropped at the 96-token cap). (d) slept state +
frozen readout echoes on 3 / 208 of the echo set (0.014, bar 0.50: the target is clean). B* fire rate on dreams 0.027.
(c) fox reproduced 12 / 12, F_c median 0.032 (< 0.3: sleep-made, not carry-over); story/creative requests in U on 10 / 12
homes (>= 8) -> **the Stage 1 fox line GATES** (it was report-only after run 1).
- Reader fix (labelled): `read.py` still checked 64 dreams per home and printed VOID; its N_DREAMS now follows Amendment S1
  (128). Same files re-read; no line changed.
- Prompt-leak finding: 8 cut dreams contained a weekly / open_conv / identity-lesson prompt ("Who are you?", "What's your
  name?", "Hi, how are you?"), 2 of them in U (s17, s21: "Hi! How are you today?"). The skeptic's condition ("no weekly,
  open_conv or teacher prompt text may enter U or the prefixes") was tested only on 0.1B dreams, so the lever now ENFORCES it:
  any dreamed turn with `forbidden_hit` is dropped from U in every mode and listed in the night record
  (`forbidden_excluded`); test `test_a_dream_equal_to_a_prompt_text_never_enters_U`. Built before any lever data.
## Stage 0b (12-08/09, W 3090, dev seed 310; `brain/experiments/results/sirh_stage0b/`): REGISTERED VERDICT VOID; SIRH line STOPPED
All 25 steps rc 0; both SIRH nights engaged (SIRH-310 |U| 65, hold non-zero on 240 late steps). The reader VOIDs: the OFF
own-name lift at " Nova" averages -2.505 (OFF nights 310 / 311 / 312: -7.05 / +2.04 / -9.34; the sign flips with the night
seed), so the names line has no ratio. No line is changed.
POST-HOC DESCRIPTIVE (labelled; same formulas as `read()`, `descriptive.txt`): closure SIRH 0.413 / 0.312 (PASS needs >= 0.5
on both; inert KILL < 0.25 on both: neither), closure noise 0.075; retention 0.996 / 1.019 (on only 2 banked keyed rows);
SHAM-310 closure 0.362, retention 0.982; SHAM_ONPOL 0.283; UNSEL 0.249. SIRH beats SHAM by 0.05 closure and 0.01 retention
(PASS_sham needs 0.2). So this seed cannot PASS whatever the name line reads, and the on-policy claim is not supported:
any hold toward the frozen readout closes about a third of the told-fact lift at reply positions with retention kept
(a dose effect of a known technique, self-distillation to the frozen model). The fox log p is noise-dominated across OFF
night seeds (-3.73 / -0.00 / -0.07).
Decision (owner rule 11-28: stop runs predicted to fail; Claude plan now Pro, 12-09): the registered "Otherwise: repeat on
s311" and Stage 1 are NOT run. KILL-by-prediction on the method (SIRH's on-policy selection), not on the capability:
told-fact blurting stays open. The carve-out lever slot is consumed. Banked: the lever (`Brain(reply_hold)`, default OFF),
the 0b and Stage 1 harnesses, and the measured fact that a frozen-readout hold at reply positions removes ~30-40% of the
open-context told-fact lift without retention loss on this seed.
