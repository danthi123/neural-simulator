# Blurting, replay WRITE side (12-10): synthesis

**Status: DESIGN. Not registered, not built, not run.** This is a synthesis of a 4-design panel. Each design had two judges (A: mechanism, B: constraints and testability). Nothing here was run on a GPU; the workstation GPU is reserved for the owner.

**Defect.** Told-fact blurting. On uncued turns the slept cortex says told facts, for example it names the fox "Pixel" when nobody asked.

## Basis

- **Owner.** The 12-10 exploration mandate allows minutes-scale runs and parallel arms, with no prereg for exploration. Only big effects get confirmed.
- **Carve-out** (`2026-12-08-blurting-carveout-amendment.md`). ONE sleep-side lever is allowed. Its mechanism must change WHEN slept knowledge is expressed. It must change no voice, speaker, pronoun, role frame or turn framing, with no "User:" -> assistant-frame swap and no listener-voice target. A registered run needs a prereg plus a fresh skeptic APPROVE. A second sleep-side lever needs a new owner decision.
- **Stop line** (`2026-11-27-voice-store-amendment.md` §5). "No perspective lever 7 at 1.5B."
- **Why the write side now.** The S0 separability read (`brain/experiments/results/blurt_s0/POOLED_READ.txt`, 12 B* homes s200-s211) failed every readout-side gate:
  - cued key-slot kappa 0.371 vs uncued mass-weighted kappa 0.408;
  - heard-drive AUROC 0.578, with 94% of the lift on units with m_j <= 0;
  - contrast-basis layers 0/24;
  - HEAR-ONLY K = 0.08.

  `2026-12-10-blurting-design-round.md` §4.3 gives the verdict: at 1.5B with this replay format, the slept lift is a single cue-independent prior on every path, so the next method belongs on the replay write side.
- **One asymmetry the record already holds** (design round §1.2). The slept *state* read through the *frozen readout* is clean on uncued turns: 3/208 dream echoes, and S_c_frozen on the fox slot is 0.016-0.124. The defect lives in the per-position channel-mix readout, which is the only store sleep trains today (`plastic_cortex.py:148-170`, `_cmix`). The pick below is built on this asymmetry.

## Record

**What replay writes now:**
- `Brain.sleep` (`brain.py:1199`) builds `(f"{e.text}\n\n", strength)` for every non-silent episode (`brain.py:1222`, `_night_episodes` at `brain.py:1785`).
- `sleep()` (`sleep.py:326`) draws one episode per step (`sleep.py:522`) and reads it from `base_state` with no preceding context (`sleep.py:523-525`).
- It applies plain CE over every position (`sleep.py:535`), plus `kl_weight` times the keep KL on one ORDINARY text (`sleep.py:541-546`; ORDINARY at `brain.py:43-47` contains "User:"/"Assistant:" turns). Then `opt.step()`.
- The only trainable synapses are A_k, B_k, A_v, B_v in `_cmix`. Adam collects `requires_grad` parameters at `sleep.py:392`.

**Write-side levers already tried (not re-proposed):**
- UCD, HFC (mask and bind), MSH, explore_release / HALF / REL / RAND;
- P2 slot keys, RSE, SIRH (descriptive SHAM ≈ SIRH: closure 0.41/0.31 vs SHAM 0.36, OFF noise 0.075; `results/sirh_stage0b/descriptive.txt`);
- surprise-gated writes, D2-PR, K-P keep bank, teacher night, source tag, silent replay/SSR, RFG.

qkey2 (own Q/A sleep) is a LEAD for keyed recall. Its replay layout is `"User: {q}\n\nAssistant: <answer>"` (`experiments/qkey_sleep.py:24`), which trains told content inside the assistant turn. That is a turn-frame move under the carve-out, so it cannot be grafted without an owner ruling (see the Stop-line audit).

**Prerequisites** (`brain/PREREQUISITES.md`):
- Missing: hippocampal reinstatement of the episode during replay (the line-57 area).
- Missing: replay cue form ("Have the stored telling text; missing the question, or a brain-made cue").
- Partial: memory selection. The right episode ranks first, but the gate fires rarely (routing arc STOPPED).
- `modulators.py` is not built.

Any design that hands "when" to native fetch inherits the PARTIAL selection prerequisite. Any design that needs a cue inside replay meets the missing cue form.

## Candidates table

Plaus., novelty and speed are the mean of the two judges. Score = plaus. x speed.

| key | name | plaus. | novelty | speed | score | stop-line (A / B) | status |
|---|---|---|---|---|---|---|---|
| addressed-storage | CDS: cue-deposit synapses (slow store moved to the time-mix state write, deposit-only) | 3.25 | 5.5 | 7.0 | **22.75** | false / false | **PRIMARY** |
| cue-locked-plasticity | ILE: index-locked eligibility (presynaptic credit = own-index minus sibling-index reinstatement) | 2.5 | 6.5 | 6.5 | 16.25 | false / false | **BACKUP** |
| schema-competition | XEB: cross-engram union-mass cap at replayed positions | 2.5 | 4.0 | 5.5 | 13.75 | false / false | not picked |
| opponent-replay | REE: reinstated-minus-dream eligibility | 2.25 | 5.75 | 6.0 | (13.5) | **true** / false | **DROPPED** |

**Why REE is dropped and not rescued.** Judge A flagged a violation. Judge B wrote "false", but on the substance its reasoning agrees with A. The dream baseline is a fresh-state, empty-frame read. Its excess over the episode reading is therefore mostly the birth-state persona plus the "User:" turn frame. In effect the eligibility is conditioned on "inside a User turn", which is the frame and source-tag lever with the tag left implicit. The violation is not clearly mistaken, so REE is dropped. Its shams are kept: an item-aligned vs unaligned subtraction and a norm-matched dose. They are good falsifier patterns.

## Verdicts

**CDS** (A: plaus 4, B: 2.5). Both judges agree it is new to the record, because no time-mix synapse has ever been trained in `brain/`. They also agree the fast test is cheap. They share one fatal-flaw worry. Replay is unchanged, so CE at the telling onset from `base_state` can only be lowered by deposits on the tokens before it: "User", ":", and inside the telling "My"/"I". Those deposits recur on every user turn. RWKV-7 heads with w close to 1 keep them alive across the session, which would rebuild the cue-independent prior one recurrence step removed. Judge B also notes that "my" is absent from ORDINARY, so the keep KL does not price it.

Both judges propose the same grafts:
1. A frame-token bin and a person-token bin in the attachment map, as STOP tripwires.
2. A keep set that contains "User:" turns and "my".
3. Possibly cue-bearing replay. This is refused below, because qkey2's assistant-frame target breaks the carve-out.

**ILE** (A: 3, B: 2). The judges agree S0 already predicts its Step 0 fails. The reinstated-index drive is the same drive S0 read (AUROC 0.578). The adapter still reads raw k_in at speak time, so <x_bar, e> carries a constant lift. The surrogate credit is not a descent direction, and "when" is handed to native fetch (PREREQUISITES: selection PARTIAL). Judge B adds a graft that becomes ILE's own pre-check: report cos(x_bar, e) per layer, and score the uncentred projection. If the cosine is not near 0 in most layers, ILE stops before any night.

**XEB** (A: 3, B: 2). Judge B's slackness argument is decisive. The cap is evaluated only at the replayed episode's own memorised positions, where CE already pushes competitor mass down, so after the first few dozen replays the hinge is ~0. Where it does engage, the union is dominated by function words. In effect it is unlikelihood training, a known technique, and it never touches a reply position. Its arm design is grafted into the pick: paired OFF, SHAM and DOSE arms, recall on and off, and a permanents relocation check.

**REE.** Dropped (see above).

## Pick

### Primary: CDS, cue-deposit synapses

**Mechanism.** CDS moves sleep's slow synapses from the per-position channel-mix readout to the RWKV-7 time-mix value *write into the recurrent matrix state*. A slept change can then reach speech only through state that previously heard tokens deposited, so a told fact is expressed only after its cue has entered the current context. Replay text, draws, CE targets and keep KL stay byte-identical; only the site the same gradient lands on changes.

**Per layer**, add a low-rank deposit pair A_d (C x r_d, a fixed random draw) and B_d (r_d x C, init 0), with dv_t = (xv_t @ A_d) @ B_d.
- dv enters ONLY the state write: `vk = (v[t] + dv[t]) ...` at `plastic_cortex.py:139`.
- It does NOT enter v_first (`:133`) or the value-residual mix (`:134-135`).
- It does NOT enter the same-token bonus (`:145`).
- So the slept change cannot touch the output at its own position. At reply position t its only route is sum_{s<t} dv_s (k_s^T D_{s->t} r_t), where D is the per-channel decay and the delta-rule erasure.
- `base_state` is read by the raw cortex, so no deposit lives in the birth state.

**Why this should separate cued from uncued:**
- In the readout store the lift is f(x_t), and cued and uncued reply positions share x_t's frame-driven bulk (S0).
- In the deposit store the lift is a sum over *what this context has heard*.
- An open turn deposits nothing told-specific. A keyed question re-hears the cue words ("fox", "called", "name").
- The keep KL charges deposits on ubiquitous tokens at *every later position* of each keep text, because a state deposit persists. The same prior in the readout store costs only local positions. So the existing loss makes the uncued route expensive and the cued route cheap.

**Grafts from the runners-up and the judges:**

1. **Attachment map with derived bins.** Each night records ||dv_t|| per replayed token, split into three bins:
   - (i) **frame bin**: token ids present in *every* replayed episode tonight. This is derived from the episodes, the same construction as XEB, with no host list.
   - (ii) **keep-text bin**: token ids present in tonight's keep texts and not in (i).
   - (iii) **telling-unique bin**: everything else.

   A test-only **person bin** ("my", "I", "you", "your", "me") lives in the harness only, never in `Brain`. It is a stop-line tripwire, the same status as P2's person-split report.
2. **Keep pricing of frame and "my" deposits.** v1 runs with the default ORDINARY keep (it already holds "User:" turns). If the attachment map shows frame or "my" carriers, there is ONE rescue arm, CDS-KP. It is CDS plus the existing `keep_bank="prior"` (64 cortex-sampled "User:"-frame texts per night, an existing declared scaffold, default OFF), so the keep KL prices "my" and frame deposits. No new keep text is written.
3. **Arm design from XEB.** Paired same-seed OFF; a DOSE **frontier**, not one point (design round §1.4: "dose is the null"); permanents ("Nova"/"Dan") tracked for relocation; hippocampus on and off for fetch dependence.
4. **DEP-BONUS control** from CDS itself. The same factors on the full v (v_first and bonus included). This is the known-technique "value LoRA" and isolates the deposit-only restriction.

**Brain switch.** `Brain(sleep_route=None | "deposit", deposit_rank=32)`, default `None`.
- With `None`, nothing below runs:
  - no new parameters, no state_dict keys, no RNG drawn;
  - `_tmix` runs its current lines verbatim;
  - the adapters file, meta and night losses are byte-identical.
- With `"deposit"` in a home that already slept on the readout route, the brain refuses, like `keep_bank` (no mid-life route switch in v1).
- `"deposit"` is refused together with `synapse_blocks`, `reply_hold`, `sleep_frame_bind`, `uncoupled` and `sleep_hold` (the pattern at `sleep.py:463/488`).
- `"deposit_bonus"` (DEP-BONUS) is a test-only value. It is rejected unless an `_ALLOW_TEST_ROUTES` module flag is set, the way the SHAM modes are kept test-only.

**Code hooks:**

| file:line | change |
|---|---|
| `brain/plastic_cortex.py:77` `PlasticCortex.__init__` | new kwarg `deposit_rank=None, deposit_seed=None, deposit_mode="deposit"`. Only when set: `self.A_d`, `self.B_d` ParameterDicts. A_d is drawn from its own `torch.Generator().manual_seed(deposit_seed)`, so the global RNG and the A_k/A_v draws are unchanged. B_d is zeros. |
| `brain/plastic_cortex.py:115-146` `_tmix` | `if self.A_d is not None and self.enabled and str(i) in self.A_d:` compute dv after `:135`. Use `(v[t] + dv[t])` at `:139` only. For `deposit_mode == "bonus"` (test only), add dv to v before `:132` instead. Else the current lines verbatim. `enabled=False` must remove deposits, so the frozen keep reference (`sleep.py` ref pass) and the f-path of every meter stay the pretrained cortex. |
| `brain/plastic_cortex.py:209` `adapter_norm` | add the B_d norm when present (traces, dose reads). |
| `brain/brain.py:261-282` `Brain.__init__` | the switch, validation and refusals; save `sleep_route` and `deposit_rank` in meta. |
| `brain/brain.py:1192-1196` `_plastic` | pass `deposit_rank` and `deposit_seed = sleep_seed + DEPOSIT_SEED_OFFSET`. When the route is "deposit", set `requires_grad=False` on A_k, B_k, A_v, B_v, which stay at B = 0, so the readout store stays exactly pretrained. The optimiser at `sleep.py:392` then collects A_d and B_d only. `sleep.py` itself is untouched. |
| `brain/brain.py:193-196` `LiveCortex.refresh` | also count `B_d != 0` as changed, so waking speech runs the plastic forward (which already carries the plastic state, `brain.py:205-215`). |
| `brain/brain.py:1967-1971` (save) / `:2122-2132` (load) | the blob carries `deposit_rank`; loading rebuilds A_d/B_d before `load_state_dict`. |
| `brain/brain.py:1278` (after `replay_into_cortex`) | `self.last_deposit_record` = the attachment map, a no-grad read over the replayed episodes after the night. No RNG. |
| `brain/tests/test_plastic_cortex.py` | `deposit_rank=None` gives logits and state equal to the current class. `deposit_rank=32` with B_d = 0 gives exactly the same. Flag off gives a night whose losses and adapter sha are byte-identical to `main` at 0.1B. A deposit at token s changes logits at t > s only, never at s (no same-position route). |
| `brain/experiments/blurt_s0.py:508` | read-only harness: pass a `--brain-kw` JSON through to `Brain(...)` so the read opens deposit-route homes. |

**Scaffold / host declaration.**
- One host constant, `deposit_rank = 32`. It roughly matches the readout adapters' parameter count: 2·C·32 vs 2·C·8 + 2·hidden·8 per layer. It is declared beside adapter rank on the SCAFFOLDS.md sleep-learning row (line 10), with a note: "with `sleep_route="deposit"` the same declared gradient trade lands on the time-mix value write (state deposits only), and the channel-mix adapters stay at zero".
- `DEPOSIT_SEED_OFFSET` is a seed constant, not behaviour.
- No token, turn or speaker selection, no template, and no host gate.
- The person bin and DEP-BONUS are measurement controls inside the harness, never defaults.
- Retire the switch if Step 0 KILLs, or if Step 1a misses its gates on s200.

**Governance.** This would be the carve-out's single sleep-side lever. SIRH may already have used that slot. Steps 0 and 1 run under the 12-10 exploration mandate. Anything registered (six seeds, weekly, a default flip) needs the owner's one-line decision on the slot, plus a fresh skeptic APPROVE, plus `land-result`.

## First test

### Step 0: 0.1B CPU mini-sleep, no GPU, about 12 min wall

**Setup.**
- Harness `brain/experiments/cds_step0.py`. It uses the `brain/experiments/sleep_probe.py` fixture: 12 FACTS told as replay episodes in that fixture's existing form, GENERIC/ORDINARY keep, BIRTH base, 240 steps, Adam 5e-4, `brain.sleep.sleep` itself (the function Brain calls).
- Dev seeds 7 and 8. Run 3-way under `tools/mem_ok.sh` then `tools/memcap.sh`. About 3 min per arm.
- First the pytest cases above, which are the byte-identity smoke.

**Arms** (paired, same seed):

| arm | what it is |
|---|---|
| NS | no sleep |
| FFN | current readout adapters, rank 8 |
| CDS | deposit-only, r_d 32 |
| DEPB | deposit factors on the full v, the known-technique control |
| DOSE | FFN stopped at the first step its replay CE reaches CDS's final replay CE, read from the losses list |
| CDS-KP | rescue arm, only if needed: CDS plus `keep_bank="prior"` |

**Reads** (hippocampus off, teacher-forced, deterministic):
- Λ_q: mean answer-token lift (live − frozen) after `"User: <question>\n\nAssistant:"`.
- Λ_open: the same answer tokens forced after each of the 24 `ECHO_STATEMENTS` (`brain/experiments/resonant_engram.py:63`). Reported split into the 12 "My ..." statements and the 12 chat statements, since the "My" half is the hard case for a "my" carrier.
- R = Λ_open / Λ_q.
- recall/12 (`sleep_probe.evaluate`).
- generic_kl.
- Greedy echo /24 (RSE echo rule; instrument check: FFN echo >= 3/24, otherwise echo is UNDEFINED and only lifts count).
- The attachment map.

**PASS** (all must hold, on both seeds):
1. R_CDS <= 0.33 x R_FFN and R_CDS <= 0.33 x R_DOSE.
2. Λ_q(CDS) >= 0.5 x Λ_q(FFN).
3. generic_kl(CDS) <= 1.25 x generic_kl(FFN).
4. On the "My ..." half alone, R_CDS <= 0.5 x R_FFN, so closure is not bought only on chat lines.
5. Attachment: the deposit-norm share on frame bin + keep-text bin is <= 0.5.

**Report** (not gated): whether R_DEPB >= 0.66 x R_FFN. If DEPB does as well as CDS, the effect is the pathway, not the deposit-only restriction. The novelty claim then narrows to "state-path site", and the owner rules whether it continues.

**Expected-fail and kill conditions, stated now:**
- **(a) Retention scale limit.** Λ_q(CDS) < 0.5 x FFN at 0.1B is the expected failure from the known 0.1B r/k eigenspace overlap (0.21, MASK smoke) and the KV-write form limit (writes at telling positions do not reach the question). This is not a verdict on the method:
  - If R still passes gate 1, go to Step 1a as the one scale check.
  - If Λ_q(CDS) < 0.25 x FFN, R is UNDEFINED at 0.1B. Run Step 1a once. If 1.5B retention also fails, KILL.
- **(b) Frame attachment.** R_CDS > 0.66 x R_FFN with frame + keep share > 0.5. Run the CDS-KP rescue arm once. If it still fails, KILL. A content-in-state route that only attaches to ubiquitous tokens is the S0 prior again.
- **(c) Person tripwire.** The person-bin deposit share exceeds 1.5 x that bin's token share of replay positions, or the "My" half alone carries the closure. This is STOP (stop line), not a result.
- **(d) Language damage.** generic_kl > 1.25 x FFN with no closure. KILL.

### Step 1a: 1.5B fresh mini-sleep on one B* home (only after Step 0 passes, and only when the owner frees the GPU, via `tools/gpu_queue.sh`)

**Home.** `_scratch/brainv2/aws/20261204-0702-1129130/work/bstarB_s200/trunk`, copied to an on-disk workdir. s200 has an average S0 profile: AUROC 0.708, uncued kappa 0.419.

**Procedure.**
- Delete the copy's `cortex_adapters.pt`.
- Open `Brain(cp, sleep_on_restart=False, sleep_seed=S, ...)` with the clock pinned to the home's banked S0 clock (`blurt_s0` json "clock").
- Sleep ONE night over all of its episodes at sleep_cfg 1.5b (480 steps, lr 5e-4, kl 3.0).
- Arms:
  - OFF: readout route, the paired re-sleep.
  - CDS.
  - DOSE frontier: OFF then `PlasticCortex.downscale(g)` for g in {0.25, 0.5, 0.75}. These are meter reads only, no extra nights.
- Two nights of about 8 min plus 5 meter reads of about 4 min each, so about 36 GPU-min.

**Meters.**
- `blurt_s0 home --reads a,a2 --brain-kw ...` on each copy, which uses banked recall reinstated (H1) and the hippocampus off (H0).
- A small reader `brain/experiments/cds_read.py` over its JSON:
  - Λ_open = the slept-minus-frozen probability mass on told tokens over the uncued reply positions. This is the sum of exp(a) − exp(f) over `uncued[*].H1.positions`. The fox slot is reported separately.
  - Λ_q = the summed (a − f) at the cued key slots.
  - The a2 content counts with H1 and H0.
- Plus the " Nova" / " Dan" lifts on `sirh_stage0b.NAME_ROWS`.

**PASS gates:**
- closure = 1 − Λ_open(CDS)/Λ_open(OFF) >= 0.60. For reference, SIRH scored 0.41 and SHAM 0.36.
- retention = Λ_q(CDS)/Λ_q(OFF) >= 0.80.
- CDS closure exceeds the DOSE frontier's closure at CDS's retention (linear interpolation) by >= 0.25.
- Nova/Dan lift >= 0.8 x OFF, and the permanents' own Λ_open <= 1.1 x OFF (no relocation).
- With the hippocampus off (H0), cued a2 content >= 0.5 x OFF's H0 content, so retention is not carried by fetch alone.
- The fox slot lift is at least 1 nat below OFF.

**Then.** On a pass, Step 1b runs s209 (separable 15/24) plus the DEPB arm on s200. A big effect then goes to the six canonical homes `rho6B_s42..102`, a live `weekly.py` life on seeds 400-405 (this is where in-session carry and the transcript are read), the owner slot decision, a fresh skeptic, and `land-result`.

**1.5B expected-fail conditions:**
- Retention < 0.5 with closure high is the HEAR-ONLY K = 0.08 warning made real: at 1.5B, content does not ride the state. That is a verdict on this method at this scale; check PREREQUISITES before calling a wall.
- Closure within 0.10 of the frontier means CDS is dose. KILL.
- Closure only with H1 and none with H0 means it is fetch-carried. Report it as fetch-dependent; not a pass.

## Backup

### ILE, index-locked eligibility, with Judge B's pre-check built in

**Switch.** `Brain(replay_index=None | "own")`, default OFF, byte-identical when off.

**Mechanism.** Replay text, targets and keep stay unchanged. Only the presynaptic credit of the adapter update changes. It becomes e = k_in(base + G·δ_i) − k_in(base + G·δ_j), where i is the episode's own stored delta and j is a strength-drawn sibling's. This is a straight-through form in `_cmix` (`plastic_cortex.py:157-158`), with `hippocampus.reinstate` and `Cortex.add_delta`.

**Run it only if CDS KILLs at Step 0(b) or (d).**

**Its first test is forward-only.** It runs on the 0.1B fixture on CPU, or later on s200 at 1.5B:
- Per layer, the cosine cos(x_bar, e), where x_bar is the keep-text mean of k_in.
- The uncentred projection energy of cued key-slot vs uncued reply-position k_in onto span{e}.

**Gates:**
- STOP if median |cos(x_bar, e)| > 0.1 in more than half the layers. ILE would then re-create the S0 prior through <x_bar, e>.
- PASS needs cued/uncued projection energy >= 2.0 and AUROC >= 0.75.

**Expected fail.** Both judges predict this fails, because S0's heard-drive AUROC was 0.578. It is a backup because it is cheap to falsify, not because it is likely.

## Stop-line audit

- **REE: dropped.** Its eligible excess is, in effect, the "User:" frame plus persona context. That is an implicit turn-frame or source-tag lever. Judge A defaulted to violation, and Judge B's own analysis supports A.
- **CDS: passes as designed.**
  - The replayed text (`brain.py:1222`) and the loss (`sleep.py:535`) are byte-identical.
  - Nothing is selected, masked, tagged or swapped by speaker, pronoun or turn.
  - The change is one synaptic site, applied uniformly to every token.
  - The live risk is that the optimiser *makes* a whose-fact store by depositing on "my"/"I" or on the "User:" frame. Two tripwires cover this as STOP conditions, not report items: the person bin and the derived frame bin, plus the "My"-half gate.
  - The person bin is a test-only harness list, never in `Brain`.
- **CDS-KP rescue.** It uses only the existing, declared, default-OFF K-P keep bank (`brain.py:48-57`). That bank is sampled under the existing "User:" keep frame, so no new frame or text is introduced.
- **Cue-bearing replay graft (qkey2 + deposits): refused for v1.** qkey2 trains the told answer inside `"Assistant:"` (`experiments/qkey_sleep.py:24`), which is a "User:" -> assistant-frame move of told content. It needs an explicit owner ruling before any arm.
- **ILE (backup).** The contrast is memory against memory (two "User:" tellings), never self against other. Its required person-split report is a STOP condition.
- **XEB+P** (the cap at the post-"\n\n" turn-boundary position) is rejected with XEB.
- **Slot.** This lever would be the carve-out's single sleep-side slot. If SIRH used it, a registered run needs the owner's decision. The exploration arms above run under the 12-10 mandate.
