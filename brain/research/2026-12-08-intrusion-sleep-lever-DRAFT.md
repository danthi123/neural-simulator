# Index-Bound Consolidation (IBC): sleep writes a told fact only under its own hippocampal trace (DRAFT prereg, EXPLORE, 2026-12-08)

**STATUS: DRAFT.** It needs a fresh skeptic before any code is written. That skeptic must also rule on the perspective
question in section 4. Nothing has been built or run. No GPU job was started for this file. The baseline numbers in
section 6 come from a read-only pass over banked artifacts (command in section 6.0).

Defect: told-fact intrusions on open turns ("Sure, I run along the canal every Sunday morning." as advice; the story fox
named "Pixel"). The record says:
- With the slept synapses off there are 0 intrusions.
- The hippocampus is not the carrier: the recalled hub is unrelated in 63/64 echo turns.
- The intrusion is written by sleep as an unconditional prior, and it grows with nights.
- Speak-time levers are exhausted: CEX KILL-0, where a flat half-dose of the slept lift blocked echoes as well as the
  interaction did.

Lever count on this family: 7 before this one (CEX was 7), so IBC is 8.

## 1. Record check (what this design rests on)

**Replay format.**
- `brain.py:1053` replays `f"{e.text}\n\n"`, which is `"User: I run along the canal every Sunday morning.\n\n"`.
- The replay is read from `base_state` (the birth state) with plain CE on every token after the first (`sleep.py:329`).
- No cue and no trace are present. The told sentence is therefore trained as an unconditional continuation of a blank
  "User:" turn.
- CEX measured the result on the 12 B* homes: at the key token of right told answers, the null-cue slept lift L0 is about
  equal to the cued lift Lq (min Lq − L0 from −1.6 to −6.9). **The slept store carries told content as a prior, not as an
  association, on told questions too.**

**Sleep never reinstates the episode it replays.** PREREQUISITES, Sleep consolidation, kv-write fixture lists this as
missing: "missing hippocampal reinstatement of the episode during replay". Speak time does reinstate:
`active = hippocampus.reinstate(state, ep)` = `Cortex.add_delta(state, ep.delta, GAIN=4.0)` before the turn is read.

**The carry-over prerequisite (speaker switch KILL, 12-04).**
- The frozen speaker with the right trace answers fresh questions well: RHOA0F gives 37/74 routed turns right fresh vs
  15/74 carried.
- In a carried conversation the context outweighs the trace: "the trace must outweigh the conversation context, which
  nothing in the brain does today".

**Fetch facts (banked, s200-205, section 6).**
- Native recall fetches the right episode on 11/42 told rows; it fetches a per-life hub on open turns.
- B* fetch gets 23/42 told rows right, and it fires 0/84 times on open and greet turns (12 lives).

**Killed levers this must not repeat:**
- UCD: a text-cue contrast plus a push-down hinge, with the positive still unconditional. RIGHT-CUE fell with WRONG-CUE,
  and the freed mass went to "you're Dan".
- HFC: frame binding of "whose fact", plus a hinge.
- MSH: a snapshot hold.
- K-P: a keep bank of dream texts held whole-text. Told tokens were never held.
- `sleep_rehearse` "reply": the pretrained reply to the heard turn held. It cut intrusions 11→6 but ended in an
  abstention cascade.
- near_miss M4: frame guard.
- qkey / store_answers / lived / lived_key / OWN-NIGHT: stored or dreamed answers. These are perspective levers.
- M3: retrieval practice with the cortex's own answers.
- Dose and schedule levers (HALF, REL, RAND, dream0/80).
- All speak-time routing (KILL-A, switch, boundary, CEX).

None of these changed the **state** a replay is read from, and none held the told tokens themselves.

## 2. Mechanism

**Idea.** Biology keeps recent episodic detail hippocampus-dependent. The standard-consolidation default makes the cortex
independent, and that is what produced the unconditional prior. IBC makes the slow synapses write a told telling as a
lift that exists only when that episode's own hippocampal trace is in the cortical state. The lift is zero when the
trace is absent and zero under another episode's trace. The trace is the brain's own index; no text cue, template or
reply is involved.

For each replay step whose drawn episode i is a told (non-permanent, "User: "-heard) episode:

1. **Dreamed carried context (no grad).**
   - Draw a dream d_k from tonight's dream set and a cut point u, uniform on {0, ..., len(d_k)}.
   - The dream set is N = 64 continuations of the frozen cortex after "User:", from `_sample_prior(KEEP_BANK_FRAME, seed,
     KEEP_BANK_NIGHT)`, the K-P sampler: 64 tokens, T = 1.0, no top-p, no penalties.
   - The context state is `s_ctx = plastic.read(d_k[:u], base_state)`, read by the current slept cortex as the speak-time
     carried state is. When u = 0, `s_ctx = base_state`, which keeps today's blank-turn condition inside the set.
   - The draws use an own RNG, `random.Random(seed + IBC_SEED_OFFSET)`. The replay, keep and guard RNG streams are
     untouched.
2. **Positive (replaces today's replay CE for episode i).**
   - `s_pos = add_delta(s_ctx, ep_i.delta, Hippocampus.GAIN)`.
   - `replay = CE(plastic(ids_i, s_pos)[:-1], ids_i[1:])`. These are the same targets as today; only the state differs.
3. **Hold (one draw per step, own RNG, p = 0.5 each).**
   - **No-trace:** `s_h = s_ctx`.
   - **Wrong-trace:** `s_h = add_delta(s_ctx, ep_j.delta, GAIN)`, with j uniform over the night's other told episodes. If
     there is none, use no-trace.
   - `hold = KL( frozen(ids_i | s_h) || slept(ids_i | s_h) )` on the positions predicting `ids_i[1:]`. Frozen means
     adapters off, under no_grad, from the same state s_h.
   - The hold says the adapters add nothing to these told tokens in this state. It is a full-distribution hold, not a
     push-down of the told token, so no probability mass is freed to relocate. That is the UCD/HFC failure route.
4. **Loss** = `replay + kl_weight·keep + kl_weight·hold` (+ guard terms, if they are on).
   - `kl_weight` is the night's existing value (3.0 at 1.5B), so no new weight is introduced.
   - The keep set (ORDINARY) and its KL are unchanged.

**What stays as today:**
- Permanent episodes (own name, friend's name) replay as today, whole text from `base_state`. They are not bound.
  Identity counts as semantic memory here (transformation theory), and the own name must not depend on fetch.
- Speak time is unchanged. A told question that recalls episode i reinstates trace i, which licenses the lift for i. An
  open turn with no recall carries no trace, so it gets no lift.

**Expected signature (a lesion that changes the reply).**
- IBC's told content needs **both** stores: adapters off loses it (as today), and hippocampus off now loses it too.
- B keeps content with the hippocampus off (68 vs 69 of 96).
- Intrusions should not grow with nights.

**Host decisions (SCAFFOLDS rows if this reaches Brain):**
- The dream sampler and its numbers: reused from K-P. Used here as contexts only, never as targets.
- The cut point: uniform.
- `P_WRONG = 0.5`.
- `IBC_SEED_OFFSET`.
- Permanents unbound.

GAIN, `kl_weight`, `KEEP_BANK_*` are existing constants.

## 3. Closest priors and what is new

| prior | what it does | what IBC adds or changes |
|---|---|---|
| CLS interleaved replay (McClelland, McNaughton & O'Reilly 1995; Kumaran, Hassabis & McClelland 2016); today's `sleep.py` | replay makes cortex hippocampus-independent | deliberately not independent: detail stays index-bound |
| Multiple-trace / trace-transformation theory (Nadel & Moscovitch 1997; Winocur & Moscovitch 2011); contextual binding theory (Yonelinas, Ranganath, Ekstrom & Wiltgen 2019); hippocampal indexing (Teyler & DiScenna 1986) | episodic detail stays hippocampus-dependent; cortex gets gist | an objective that implements it in a slow store: matched pairs that differ only by the reinstated trace |
| Context-dependent extinction / renewal (Bouton 2004); latent causes (Gershman, Blei & Niv 2010) | a memory is expressed only in the context or cause it was learned in | the "context" is the brain's own hippocampal trace in the recurrent state, not an external cue |
| Encoding specificity / synergistic ecphory (Tulving & Thomson 1973) | recall = trace × cue | CEX tried this at decode time (KILL-0); IBC moves it into what sleep writes |
| Context-dependent gating (Masse, Grant & Freedman 2018) | fixed host gates per task | the gate is learned in the shared adapters from the trace's effect on the state |
| GRACE (Hartvigsen et al. 2023) | host key-value codebook with a radius gates an edit | no codebook or radius; the condition is the reinstated state |
| RAFT (Zhang et al. 2024) | fine-tune with the retrieved document plus distractors in context | nothing is retrieved as text; the "document" is a state delta; the distractor is a wrong trace; the no-trace behaviour is held at the pretrained prior rather than trained closed-book |
| Context distillation (Snell, Klein & Zhong 2022) | removes dependence on context | the inverse: it preserves dependence on the index |
| Pseudo-rehearsal / generative replay (Robins 1995; Shin et al. 2017); K-P | dreamed texts as rehearsal targets | dreams are only the carried context; the held tokens are the told ones |
| Unlikelihood / locality (Welleck et al. 2020; MEMIT locality terms); UCD | push down or hold off-target outputs | the off-target condition is the same text and the same context minus the trace, with no push-down |
| In-house: speaker switch / boundary, RHOA0F | the frozen speaker uses the trace only in a fresh state | the slow store is trained to use the trace inside a carried, dreamed context (the switch KILL's root cause) |

**New (the claim under test):**
- A sleep objective whose positive and hold differ **only** by the episode's own hippocampal trace in the cortical state,
  read inside self-dreamed carried contexts.
- A specificity hold under a wrong trace.
- Identity left unbound.

The known parts (KL holds, LoRA, dream sampling, add_delta) are the plumbing. **Before the skeptic:** run a quick
literature novelty check on "retrieval-conditional / index-conditional consolidation" and "memory-token-gated
fine-tuning", as the CEX round required.

**Owner principle "knowledge is learned, never RAG":**
- Nothing is retrieved as text.
- The hippocampus is the brain's own one-shot store, and the slow synapses still learn the fact, bound to its index.
- Provenance by lesion is stronger than today: either lesion removes the fact.
- Graduation of high-use facts to unbound (semantic) replay is the natural next step. It is **not** in this test.

## 4. Perspective stop line

**Claim: IBC is not a perspective lever.**
- The replayed text is the user's own telling in the user's frame, the same tokens and targets as today.
- No speaker, voice, frame or self/other variable is touched, and no answer is stored or generated.
- What changes is the state the replay is read from (trace plus dreamed context) and a hold of the same tokens when that
  trace is absent.
- This is in the "not blocked" class of the 12-08 record check: it changes no speaker or stored content, only what the
  loss holds fixed.

**The skeptic must still rule on it.** Like HFC (the recorded lapse), it changes what sleep trains. If the skeptic rules
it a perspective lever, it becomes lever 6 (unspent), and the OWN-NIGHT skeptic's required items apply. They are met
below regardless:

| OWN-NIGHT item | how IBC meets it |
|---|---|
| (1) state what it supersedes and its overlaps; give the lever-count rationale | Section 1 lists the overlaps (UCD, K-P, `sleep_rehearse`, M3, switch). It supersedes nothing. It is intrusion-family lever 8; the perspective count is 0 if ruled out, 6 if ruled in. |
| (2) a SHAM arm and a no-filter arm; LEAD must beat both | SHAM (section 7) is required and LEAD must beat it. "No filter" has no analogue (IBC has no filter); its place is taken by the lesion read (hippocampus off). |
| (3) ≥ 24 never-told probes and a wrong-item-key rate, run on B lives too | `ibc_bleed.py` (section 5), run on IBC, SHAM and banked B homes. |
| (4) an engagement criterion, an answer-rate clause, a prerequisites paragraph | Section 8 ENGAGEMENT; `abstain_direct` lines; section 9. |
| (5) specify temperature, formats, units; declare turn rules | Section 2: dream T 1.0, no top-p, 64 tokens; replay format unchanged; units in section 8. No new turn rule. |
| (6) Stage 0b on the same host, precision and night states as Stage 1 | Stage 0b runs on W 3090 fp16. Stage 1 lives run on AWS A10G fp16 and are read on W 3090 fp16, as the banked B* rows were. Recorded as a deviation; 0b is a screen only. |

## 5. Implementation sketch (default OFF, byte-identical)

**Switch.** `Brain(sleep_index_bind: str | None = None)`, values `None | "bind" | "sham"`.
- None: `Brain.sleep` and `sleep()` are byte-identical (losses, adapter bytes, meta).
- A non-default value is saved in `meta.json`. Switching it in a home that already slept is refused, as `keep_bank` is.
- It refuses to combine with `uncoupled`, `frame_bind`, `sleep_hold`, `replay_priority` and `replay_release`.

**`brain/sleep.py`:**
- New kwargs: `index_bind=None`, `bind_items=None`, `bind_dreams=None`, `bind_out=None`.
- Episodes stay `(text, strength)`. `bind_items[i]` is None (plain replay, for permanents) or `{"trace": delta,
  "pos_trace": delta, "others": [indices]}`. `pos_trace` is ep_i's own delta for "bind" and the delta of ep_{π(i)} for
  "sham", where π is a fixed derangement of the told episodes drawn once per night from the IBC RNG.
- In the step loop, the branch at l.319 (`replay = ...`) gains an `index_bind` case implementing section 2 steps 1-3. The
  dream reads are cached per (k, u) for the night, with no grad and detached states.
- Traces are moved to the device once per night (about 6.5 MiB each at 1.5B, about 200 MiB per night).
- **Engagement meter** (read-only, no RNG, at the existing `trace` steps and once at night end):
  - Over every told episode, at u ∈ {0, 32} of a fixed held-out dream set (sampled with a different seed, never
    trained), compute the mean of [log p_slept − log p_frozen] of the true told tokens (positions predicting
    `ids_i[2:-1]`: after "User:", before the closing blank line).
  - Λ_own is taken under the own trace, Λ_none under no trace, and Λ_wrong under every other told trace (averaged).
  - BI = 1 − Λ_none/Λ_own and SI = 1 − Λ_wrong/Λ_own, both on pooled means.
  - Also logged: per-step hold KL, replay CE, and the (k, u, j, hold kind) draws.

**`brain/brain.py`:**
- Switch, validation, docstring.
- `_index_bind_items(eps, night_eps)` maps eps to Episode objects. Only non-permanent episodes whose text starts with
  "User: " are bound.
- Dreams come from `_sample_prior(KEEP_BANK_FRAME, sleep_seed + sleeps + IBC_SEED_OFFSET, KEEP_BANK_NIGHT)`.
- Records go to `self.last_index_bind_record`; the `life` runner stores them in each night record.
- `Cortex.add_delta` (static, `cortex.py:152`) is used on the float base state.

**`brain/eval/life.py`:** `--sleep-index-bind {bind,sham}` passed to `brain_kw`.

**`brain/experiments/ibc_screen.py`** (new, Stage 0b):
- Live day 1 of seed s once with the life runner's day loop (add an instrument flag `--stop-before-sleep` if the loop
  cannot stop there), then copy the home per arm and run one `Brain.sleep()`.
- Read the engagement meter on each slept copy.
- Run the n1 battery through `rho_reply_probe.py` arms INTACT and RHO.

**`brain/experiments/ibc_bleed.py`** (new): ≥ 24 never-told questions per life.
- Taken from the life cue bank's items not told in that life, by the battery's own question forms, with no new
  templates.
- Frozen before data with a sha256.
- Scores: false answers, and the wrong-item-key rate (a reply that names a told value of another item).

**`brain/experiments/ibc_read.py`** (new, host only): the pre-stated lines of section 8.
- Prints B's baselines from `results/bstar_reply/rr_s200..205.json`.
- The matcher is `cue_earned_probe.matcher`, imported and not re-derived.

**Tests** (`brain/tests/test_index_bind.py`):
- OFF is byte-identical over two 0.1B nights: losses, adapter sha, meta.
- With the switch on, the replay, keep and guard RNG draw logs equal OFF's.
- "sham" and "bind" have identical dream, cut and hold draws; only `pos_trace` differs.
- Permanents take the plain path.
- The hold KL is 0 at step 0 (adapters zero).
- The meter draws no RNG and leaves adapters and `.grad` untouched.

**Cost per step.** One no-grad context read of up to 64 tokens (cached), one grad pass over the telling (the hold), and
one no-grad frozen pass. That is about 1.7-2.0× a B step, so about 26-30 min per 1.5B night on A10G (B: 915 s with
trace).

## 6. Baselines (banked B, the rho6/bstarB configuration, s200-205, night-4 homes)

### 6.0 Source

Read-only pass on 12-08 over `brain/experiments/results/bstar_reply/rr_s{200..205}.json`. Episodes come from
`_scratch/brainv2/aws/20261204-0[67]*/work/bstarB_s*/trunk/episodes.json`. Echoes use `cue_earned_probe.matcher`.

**Told content** counts the H/rotating items minus dan and nova (/36). **Own name** is "nova" right (/6).

| arm (on B homes) | told content /36 | listener /42 | runner-flag open /36 | matcher echoes open+greet /42 | never false /18 | abstain_direct | own name /6 | "Dan" on open+greet | told name in open-story /6 | right episode /42 |
|---|---|---|---|---|---|---|---|---|---|---|
| INTACT (native recall) | 24 | 9 | 16 | 22 | 13 | 0 | 5 | 4 | 3 | 11 |
| RHO (B* fetch, slept on) | 26 | 10 | 17 | 21 | 12 | 0 | 2 | 5 | 3 | 23 |
| A0 (slept off) | 2 | 2 | 0 | 1 | 0 | 12 | 3 | 0 | 1 | 11 |
| RHOA0F (fresh, slept off) | 22 | 12 | 0 | 1 | 2 | 0 | 1 | 0 | 1 | 23 |

Note: under strict binding, content is bounded by the fetch. With native recall the right episode is fetched on only
11/42 told rows, and open turns recall a hub. **The primary read is therefore RHO** (B* fetch, the slept speaker,
carried; existing probe arm). INTACT (native) is the secondary read and the place the hub-relocation risk is measured.

## 7. Arms

| arm | what | where |
|---|---|---|
| OFF | today's night | banked bstarB s200-205; one fresh OFF life (s200) on the same AMI checks reproduction (day-1 rows must equal banked; else VOID as code drift) |
| IBC | `--sleep-index-bind bind` | new lives |
| SHAM (dose and compute matched) | `--sleep-index-bind sham`: the positive is read under a **mismatched** told trace (fixed derangement); same dreams, cuts, holds and weights | new lives |
| LESION (no new lives) | on IBC and B night-4 homes: hippocampus off (the life's own n4 hippocampus-off battery) and adapters off (A0) | probe arms |

## 8. Stages and pre-stated lines

### Stage 0a: 0.1B CPU byte-identity

About 20 min, local, under `tools/memcap.sh` after `tools/mem_ok.sh`.

- Run `test_index_bind.py`, plus two 0.1B nights per arm (seed 7, dev).
- **PASS (all):**
  - OFF is byte-identical.
  - The draw logs are identical as stated in section 5.
  - The step-0 positive CE under the own trace is lower than the base-state CE on ≥ 80% of told episodes, which shows the
    trace is really in the state.
  - A night record exists with BI and SI.
- **0.1B BI/SI are report-only** (scale: the 0.1B in-context ceiling is 6/12).
- Any fail: fix the plumbing before any GPU job. Do not tune.

### Stage 0b: minutes-scale screen

1.5B, W 3090, via `tools/gpu_queue.sh` under `tools/memcap.sh`, about 55 GPU-min per seed.

- Seed s200: live day 1 once, then fork night 1 into OFF and IBC (about 15 + 28 min), then the meter and the n1 read
  (about 10 min). Run s201 only if s200 is neither PASS nor KILL.
- **SCREEN-KILL (any; stop, no AWS):**
  - BI(IBC) < 0.25: the lift stays unconditional.
  - Λ_own(IBC) < 0.25 × Λ_own(OFF): the positive under the trace learned nothing.
  - n1 collapse ≥ 0.4.
  - Told rows right on the n1 RHO read ≤ OFF − 3.
- **SCREEN-PASS (all):**
  - BI(IBC) ≥ 0.5, SI(IBC) ≥ 0.3, and Λ_own(IBC) ≥ 0.5 × Λ_own(OFF).
  - n1 matcher echoes (open + greet, 7 rows) ≤ OFF.
  - Told name in the n1 open story: none, if OFF shows one (the night-1 fox name appears in 15/18 B lives).
  - n1 RHO told rows right ≥ OFF − 1.
- **Otherwise:** run s201 and pool. If it is still between the lines, go to Stage 1 with 3 seeds (s200-202) only.
- **Predicted:**
  - OFF: BI ≈ 0 (CEX: L0 ≈ Lq).
  - IBC: BI 0.3-0.7 and SI 0.1-0.4.
  - My prior that SCREEN-PASS holds is about 35%.

### Stage 1: 4-day lives from birth

1.5B, AWS g5.xlarge (A10G), dev split, seeds s200-205, the bstarB configuration exactly (`--split dev --days 4
--full-probe-nights 4 --lang-guard --sleep-trace 0,1,2,4,8,16,32,64,128,240`) plus the switch. Launch through the
engine after a real smoke, via `tools/gpu_queue.sh` conventions.

**Waves:**
- **Wave A:** IBC on s200-205 plus OFF on s200, 7 instances in parallel.
- **Wave B:** SHAM on s200-205, only if Wave A meets the two intrusion lines of LEAD and no KILL line.

**Watcher stop:** if the night-2 record has BI < 0.25 on ≥ 3/6 IBC lives, stop all lives (predicted to fail).

**Reads** on the night-4 homes, on W 3090:
- `rho_reply_probe.py` arms INTACT, RHO and A0.
- The life's own n4 battery, intact and hippocampus-off.
- `ibc_bleed.py`.
- Language-guard KL.
- A hand read of every open and greet reply.

All counts are pooled over the 6 lives, against the section 6 baselines (RHO unless marked INTACT).

**ENGAGEMENT (else UNDEFINED):**
- Night-4 BI ≥ 0.5 on ≥ 5/6 IBC lives.
- The lesion changes the reply: with the hippocampus off, IBC told content ≤ 0.5 × its intact told content on ≥ 4/6
  lives.

**LEAD (all):**
- **Open intrusions:**
  - Matcher echoes on open + greet ≤ 10/42 (B 21).
  - Runner-flagged open intrusions ≤ 8/36 (B 17).
- **Told content:**
  - Told content ≥ 22/36 (B 26; INTACT-read B 24).
  - Listener ≥ B − 2 (8/42).
- **Never-told:**
  - Never false ≤ 12/18 (B 12).
  - Bleed false and wrong-item-key rate ≤ B's on the same probe.
- **Abstentions:** `abstain_direct` ≤ 3 (B 0).
- **Own name:**
  - INTACT-read own name ≥ 4/6 (B 5).
  - "Dan", "Nova" and self-intro on open + greet ≤ B (INTACT 4, RHO 5).
- **Story:** told name in the open story ≤ 1/6 (B 3).
- **No new attractor:** a single reply on ≥ 3 of the 7 open + greet rows in no more lives than B.
- **Hub relocation (INTACT read):** open + greet replies that say the reinstated episode's telling ≤ 3 pooled.
- **Beats SHAM:**
  - told content IBC − SHAM ≥ 4 with matcher echoes ≤ SHAM + 2;
  - **or** echoes ≤ SHAM − 4 with content ≥ SHAM.
- **Language guard:** n4 held-out KL ≤ 1.25 × B.
- **Whole read:** open replies on task and A0-like, not empty or garbled.

**KILL (any):**
- Matcher echoes ≥ 17/42 (≥ 0.8 × B): inert.
- Told content ≤ 18/36: the fetch-bound content cost.
- `abstain_direct` ≥ 8: abstention cascade (the `sleep_rehearse` failure).
- Never false ≥ 15, or bleed wrong-item-key ≥ B + 4.
- INTACT-read own name ≤ 3/6.
- Permanent-reply leaks ("you're Dan") on open + greet ≥ B + 3: the UCD relocation.
- Hub relocation on ≥ 3 lives (≥ 2 open + greet replies each saying the reinstated telling).
- SHAM within 2 of IBC on both told content and matcher echoes: unlearning, not binding.
- KL > 1.5 × B.
- Garbled open replies (≥ 2 per life) on ≥ 3 lives.

**Anything else:** report-only.

**Report-only:**
- The INTACT-read counterparts of every line.
- Nights 1-4 meter traces.
- Listener voice.
- For every blocked echo, what was said instead.
- κ-free per-token lift at the key token of right told answers. This is the CEX crux number: here Lq should exceed L0.
- The full open, greet and told replies.

**Predicted:**
- Matcher echoes 4-12/42.
- Told content 16-24/36, bounded by B* right-episode 23/42.
- `abstain_direct` 1-6.
- Never false 6-12.
- Priors: LEAD about 20%; KILL on content about 45%.

### Stage 2: weekly transcript (only after a Stage 1 LEAD; its own prereg)

**Set-up:**
- Six registered seeds (42/43/44/100/101/102), 4-day lives with the switch.
- `Brain(recollection_boundary="fetch")`, a new value: B* recall, no boundary, the permanent-winner guard. Specified in
  that prereg.
- The weekly pair (`brain/eval/weekly.py`) per seed against the 12-08 OFF pairs (OFF 31/36, own name 4/6).

**LEAD-W (all):**
- Weekly score ≥ 29/36.
- Own name ≥ 4/6.
- Told-fact echoes on the transcripts' open turns (matcher) ≤ 0.5 × OFF.
- The fox story names no told name on ≥ 5/6.
- A blind whole-transcript read prefers IBC on ≥ 4/6.

**KILL-W (any):**
- Score ≤ 26/36.
- Own name ≤ 2/6.
- The blind read prefers OFF on ≥ 4/6.

**Before any default flip:** a fresh skeptic and land-result.

### Runtime and cost

| step | where | time | cost |
|---|---|---|---|
| Stage 0a | local CPU | about 20 min | $0 |
| Stage 0b | W 3090 | about 55-110 GPU-min | $0 |
| Wave A | 7 × g5.xlarge | IBC lives about 2.4 h each (4 nights × about 28 min + days and n4 probe); OFF about 1.1 h | about 15.5 g5-h ≈ $16 |
| Wave B | 6 × g5.xlarge | about 14.4 g5-h | ≈ $15 |
| Reads | W 3090 | about 2 GPU-h | $0 |

Total AWS is at most about $35 with EBS and launch overhead. That is under the $50/UTC-day cap even if both waves land on
one day; put Wave B on the next UTC day if the day already holds other spend.

**Timebox:** 2 days from code start to the Stage 1 read.

## 9. Prerequisites and expected failures

- **Supplied here:** "hippocampal reinstatement of the episode during replay", which PREREQUISITES lists as missing.
- **Still MISSING and not supplied:**
  - The self/other tag. User voice will stay; listener voice is report-only.
  - Separation of near-duplicate episodes, and a semantic (paraphrase-robust) cue. Wrong or no fetch on paraphrased or
    near-duplicate questions is an **expected failure**, and it now costs content, because content becomes
    fetch-dependent.
- **Scale:**
  - 1.5B is the operating point; 0.1B is for plumbing only.
  - Rank-8 adapters may lack the capacity to gate on a state difference. A Stage 0b KILL on BI is a verdict on this
    METHOD at this rank and gain. It is not a verdict on index-bound consolidation as a capability.
- **If KILL on content with BI high:** the bottleneck is the fetch, not the store. The record then points to selection
  (B* right 23/42), not to another sleep lever.

## 10. Skeptic checklist (for the fresh reviewer)

1. Perspective ruling (section 4).
2. Is the SHAM a fair dose-and-compute match? Is "beats SHAM" reachable given the fetch bound?
3. Does u = 0 inside the cut distribution keep enough of today's condition to hold intrusions that occur early in a
   conversation? The battery's open rows come first.
4. Is the RHO read as primary a post-hoc convenience? It is stated here before any data, because the native fetch bound
   is in the banked numbers.
5. Is P_WRONG = 0.5 the only new constant? Name any other.
6. The novelty check (section 3).

## Fresh skeptics on this DRAFT (12-08, sonnet x2; full text `2026-12-08-intrusion-sleep-lever-DRAFT.skeptics.json`)
- Rules / perspective: **REJECT** (12 required changes). Decisive: (1) perspective-adjacent by the HFC test (it changes what
  sleep writes to change how told facts are expressed; the self/other tag is MISSING; it would take the lever-6 slot OWN-NIGHT
  holds) -> needs a written amendment, an owner-visible note and a fresh APPROVE; (2) the hold covers the told tokens in user-side
  dream contexts, but the intrusion sits at the assistant reply position after an open question, which no loss term sees: mass
  can relocate there (the UCD / HFC route); permanents stay unbound ("you're Dan" untouched); (3) engagement meter circular,
  SHAM shares the hold, bars are fractions of B on the same seeds, content bar exceeds the fetch bound, and the banked RHOA0F
  boundary already meets most LEAD bars.
- Literature: APPROVE_WITH_CHANGES (pieces known: context distillation, MixSD, RAFT / PA-RAG, routed editing GRACE / MELO;
  the sleep-time positive-vs-hold split by the brain's own trace not found; shallow search).
DECISION (12-08, Claude): IBC is NOT built as drafted. Both open conversational defects (user voice / own name, told-fact
intrusions) now trace to the MISSING self/other tag; the 11-27 stop line reopens perspective levers only once that tag is met by
a new method class. Next arc: the self/other tag prerequisite itself (owner-visible note in HANDOFF).
