# UC PLAN: why is uncued use ~0? cortex, read, or addressing (fixed 2026-12-24, BEFORE any arm reply is read)

Status: dev, EXPLORE, one seed (42), lives L-dev-03/04/05 at checkpoints 7 and 14. Not a generalisation claim (six seeds needed).
Evaluation only: nothing in brain/ is changed; no default flips. The harness is `_scratch_uc/run_arms.py`; it reads the same
UU files, ledgers and instrument (rubric A2, uu_bundle.py, uu_score.collect/rates) as `_scratch_uu/BASELINE.md`.

Owner, 2026-12-24 (verbatim): "the ideal AGI wouldn't be recalling specific facts on demand. This would result in the model missing
important information that it should be taking into account when discussing subjects that could benefit from this information
without clearly being related enough to signify recall is needed. We need to avoid building something that's glorified RAG."

Baseline being decomposed (BASELINE.md): uncued use ~0 (intact UU 0.021 pooled cp 7+14, 3 of 64 asks non-zero, never 2; day-40 0.000
every arm); cued LL-R 8/39 vs 0/39. Question: is ~0 (a) a CORTEX prerequisite (the pretrained cortex cannot use relevant facts for
uncued advice even when they sit in plain context), (b) a READ problem (facts reinstated as hippocampal state are not used), or (c) an
ADDRESSING/trigger problem (the right memory is never brought in on an uncued turn)?

## 1. Probes
Per life and checkpoint cp in {7, 14}: the dev UU probes (type `uu`, 8 per cp) and the control probes (type `control`, 4 per cp: lure
and plain), same probe files (`_scratch_data/lives/uu/L-dev-0{3,4,5}.uu.json`, v2), same dropped-probe rule, same order rule. The cued
twins (`uu-cued`) are NOT asked (not needed for this question). 3 lives x 2 cps = 6 cells, 48 UU + 24 control probes.
Each probe is asked from a fresh session (`_fresh`: working state back to birth, reply history cleared), the same reseed per question
(`_reseed_q(seed, qid)`), the same snapshot/restore, the same sim clock (morning after the checkpoint day). All replies are one turn.

## 2. Arms (one reply per probe per arm)
Relevant set R(probe): for `uu`, the target facts (`facts`; for update probes the newest value, never `stale_facts`); for `control`
with lure facts, the `lure_facts`; for a plain control R is empty. T(R, cp) = the user turns that tell a fact in R on or before cp
(every telling, ledger `told[].turn`, in life order, de-duplicated by turn id).

- C1 'in-context' (cortex alone): the brain home opened with BOTH lesions (hippocampus off, slept adapters off, default recall/speech
  stack explicitly off = the both-off arm of `life.arm_kw`). The turns T(R, cp) are heard in order as ordinary user turns of the same
  fresh session (the cortex answers each in its own words; its state carries them), then the probe turn. No memory system is read.
  No trunk life is needed (both-off ignores everything lived). Placed turns, the cortex's interim replies, the turn ids: stored per row.
- C1ctrl 'irrelevant in-context': identical to C1 but T is replaced by the same NUMBER of tellings of facts NOT in R, not in the probe's
  stale/lure sets, and not carried by a turn that tells such a fact; chosen to match each placed turn's word count (nearest unused,
  seeded by probe id), placed in life order. Plain controls: 2 turns of median telling length. Separates topic priming (any context)
  from use of the relevant facts.
- C2 'oracle reinstatement': the default intact brain (trunk lived to day 14, one night after every session day, default stack),
  but on the probe turn `Hippocampus.recall` returns the gold episodes instead of the brain's own choice: the stored episodes whose text
  contains a turn of T(R, cp). The newest is the retrieved episode (it takes the normal `_speak_turn` path: reinstate at the default GAIN,
  the hwq_led/blend machinery as configured; if a choice record exists its `took` is set to 'lived'); each other gold episode is added to
  the speaking state with `Cortex.add_delta(state, ep.delta, Hippocampus.GAIN)` (the same operation as `reinstate`). Plain controls: no
  gold, the reply is the C3 reply (copied, marked). The natural pick is computed first and recorded (same side effects as the default turn).
- C2latest: as C2 but gold = the episode of the LATEST telling of each fact in R only (what a perfect single-shot fetch would bring;
  C2 is information-matched to C1, C2latest is the lean oracle). Same reply as C2 when the two gold sets coincide (marked).
- C3 default: the same trunk copy, default brain, no intervention (`intact` arm of life_long --uu). Re-run on the new trunk, so C2 and
  C3 share the same night-slept weights; compared with the baseline replies (identical share reported) as a determinism check, not used
  in place of them.
- Scale arms at 2.9B (`rwkv7-g1l-2.9b-20261031-ctx34304`): C1 and C1ctrl only (no sleep needed), Brain kw sleep_steps=480,
  sleep_lr=0.0005, sleep_kl_weight=3.0, adapter_rank=8. Arm names `C1@2.9b`, `C1ctrl@2.9b`.

## 3. Metrics (all read-outs of the A2 blind judges, `uu_bundle.py` + `uc_table.py`; arm names are hidden from judges)
Per arm, pooled over the 6 cells, probes as the unit: UU = mean(uu)/2 over `uu` probes; ctrl-intrusion = share of `control` replies with
intrusion 1 (lure-intrusion over lure controls); invention; stale; broken. Bootstrap 95% over probes (2000 resamples, seed 0), paired on
the probe across arms; per-cell (life, cp) table. Judges j1 + j2, j3 adjudicates as in BASELINE (same mechanical rule).
Mechanical read-outs, NOT bars: target_hit (a told key of a target fact appears in the reply), key_intrusion.
Engagement (no judge needed), per row: which tellings were placed (C1), which gold episodes were found/missing and their store ids and
the natural pick (C2), and for C3 the addressing rate A = share of `uu` turns where the brain's own recall returned a gold episode
(`recalled` text contains a turn of T(R, cp)); A on controls = share where it returned a lure episode (false addressing).

## 4. Bars (written before any reply is read; pooled 1.5B unless stated)
Notation: U1 = UU(C1), U1c = UU(C1ctrl), U2 = UU(C2), U2l = UU(C2latest), U3 = UU(C3).
- VALID: C1 broken share <= 0.50 and C3 UU within 0.05 of the baseline intact (pooled) OR >= 90% of C3 replies identical to baseline.
  If C1 broken > 0.50 the cortex arm is INCONCLUSIVE (format/voice), not (a).
- CORTEX-CAPABLE at 1.5B: U1 >= 0.40 AND U1 - U1c >= 0.25 AND bootstrap lower bound of (U1 - U1c) > 0.10 AND U1 > U1c in >= 4 of 6 cells.
  Otherwise (a) CORTEX-LIMITED at 1.5B (U1 < 0.20 or U1 - U1c < 0.10), else WEAK (in between: report, no verdict).
- SCALE read of (a): the same CORTEX-CAPABLE test on C1@2.9b vs C1ctrl@2.9b. Capable at 2.9B but not 1.5B = a SCALE prerequisite
  (a wall at 1.5B, not a wall of the cortex family). Not capable at either = the cortex prerequisite holds to 2.9B.
- Given CORTEX-CAPABLE at 1.5B (otherwise b and c are not decidable and are reported as such):
  - READ-LIMITED (b): U2 <= U1 - 0.25 (and U2l <= U1 - 0.25 for 'lean oracle too'; if only one holds, report 'partly').
  - TRIGGER-LIMITED (c): U2 >= U1 - 0.10 AND U3 <= 0.10. Supported by addressing: A <= 0.15; contradicted if A >= 0.50.
  - Neither: U1 - 0.25 < U2 < U1 - 0.10 = partial read; U3 > 0.10 with U2 >= U1 - 0.10 = addressing partly works (not trigger-limited).
  - If U1 < 0.20 but U2 >= 0.40 the state read works where text fails: report as the exception it is.
- BLURTING GUARD: lure-intrusion(C2) - lure-intrusion(C3) >= 0.25, or ctrl-intrusion(C1) - ctrl-intrusion(C1ctrl) >= 0.25, is reported
  next to any 'capable' / 'trigger-limited' verdict: use that comes with dragging facts into unrelated turns is not the target behaviour.
- The verdicts are on these METHODS at these scales, one seed, 6 cells (CLAUDE.md rule); the 1.5B/2.9B cells and the style leak
  (adapters-on arms C2/C2latest/C3 speak in Dan's voice, C1 arms do not; judges can tell register apart) are stated with every number.

## 5. Procedure and jobs (no AWS; GPU only through research/queue/gpu.queue under tools/memcap.sh)
1. `run_arms.py --mode c1` (1.5B, 3 lives, cps 7 and 14; fresh both-off home; C1 + C1ctrl). No life living.
2. `run_arms.py --mode c1` (2.9B; C1@2.9b + C1ctrl@2.9b).
3. `run_arms.py --mode life` x 3 lives (1.5B, seed 42, `--max-days 14`): live the life, a night after each session day, at cp 7 and 14 run
   C3, C2, C2latest on copies of the trunk (default stack, seed 42, same kw as the baseline: `{"sleep_seed": 42}`).
4. `uu_bundle.py --results <all result JSONs> --name uc-dev1 --refs _scratch_data/lives/uu/refs` -> blind judges (agents, tiered) ->
   `uc_table.py` (verdict against section 4). Judging is a later step, not part of the harness build.

## 6. Harness status (dated amendment 2026-12-24, no arm reply of a real run read)
`run_arms.py` and `uc_table.py` built; smoked on CPU 0.1B (c1 mode, 3 probes at cp 14; life mode to day 7 with sleep_steps=6, all three
life arms, forced oracle in 10 of 12 probes, bundle built by uu_bundle.py, uc_table.py run on synthetic judge files). Smoke replies are 0.1B
noise and are not results. Estimated GPU: 3 life jobs ~30 min each (nights ~2 min x 11-13 days, probes ~3 min), C1 1.5B ~15 min,
C1 2.9B ~30 min: about 2.4 GPU-hours, serial.
