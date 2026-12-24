# REMEDY: round-2 curriculum for born-with-hippocampus (BH), 2026-12-24

Decision: **RUN_TIER1** on s42, with curriculum C1 below applied identically to every arm. No harness bug was found, so there
is no harness fix. Every bar in SPEC.md section 5 (B0 a-e, B1-B6, sanity) is UNCHANGED. Status stays EXPLORE (no prereg).
Timebox: this problem closes 12-25.

Inputs: CONTROLS.md and `results/ctrl/*.json`. I re-read every control number below from those JSONs (final checkpoint).

## 1. What the controls settle
- Harness and eval are sound. The token-parsing oracle scores 1.000 on the battery. The answer column is right. In-sample
  and battery NLL match (3.272 and 3.288).
- The 33.5M cortex CAN learn the binding (P2, P4_clean). So this is not a STOP_METHOD case. P1 (pure induction) learned on
  its own form, with in-distribution acc 0.683 at 4M.
- The round-1 stream was too dilute. The spec mix from token 0 passes 0/3 seeds (P4_long_dense: 0.000/0.227/0.195). Near
  placement alone passes 1/3 (P4_near_full: 0.289/0.578/0.266). A clean infancy (told queries only) passes 3/3
  (P4_clean_near: 0.766/0.773/0.805).
- **New finding the controls did not flag: every P4 variant fails the language guard B0(e).** Their held-out NLL is
  5.078-5.125, against the bar of 5.058. The cause is the 0.4 episodic share to 8M, ramped to 0.1 only at 16M. So
  P4_clean_near cannot be copied as is. The share has to come down while the binding signal stays up.
- Held-out cost tracks wiki tokens lost (16M x mean share). Points: 0.30M lost (P2_dens0.03) gives 4.996. 1.0M lost
  (P2_dens0.1) gives 5.006. About 1.97M lost (round-1 A0) gives 5.022. 4.6M lost (P4) gives 5.093. About 5.2M lost
  (P4_clean) gives 5.08-5.12, and the seed spread there is 0.047.
- The binding transition depends on how many answerable in-context told queries each step carries. P2 at about 48 per
  step crosses at 4-6M (3/3 seeds). P2 at about 16 per step crosses at 6-8M. P4_clean at about 86 per step crosses at
  4-6M. Answer up-weighting x10 on P2 moved the transition to 1M (P3_w10: in_P2 0.98 at 1M).
- A partly formed binding decays under the full mix (P4_near_full s42: 0.52 at 8M, then 0.35 at 16M; s43: 0.82 at 8M, then
  0.63). Even a clean binding sags after infancy (P4_clean_near s42: 0.94 at 8M, then 0.80 at 16M). **So the binding must be
  strong before the other event kinds ramp in.**
- P4_w8 (answer weight 8, full mix, 61% of told queries unanswerable in context) failed (0.031). The weight there fell on
  answers the cortex could not see, so it is not evidence against weighting answerable answers.

## 2. Curriculum C1 (identical for A0, A1, A2, A3, A4, A6 and the shuffled control; same stream per seed)
Windows are 4096 tokens (64 rows x 64). The stream is still written over WikiText in place, and the battery is unchanged.

| phase | windows (tokens) | episodic share r | event kinds | told-query gaps | answer loss weight |
|---|---|---|---|---|---|
| clean infancy | 0-1953 (0-8M) | 0.18 | tells and told queries only (twin, corr, relnot, never = 0) | 85% gap 0, placed in the 6 nearest free starts after the tell (P4 `near`); 15% gap 2-8 | x8 on told-query answers with gap <= 1; never, relnot and gap >= 2 answers stay at 1 |
| ramp | 1953-2686 (8-11M) | linear 0.18 -> 0.10 | P_TWIN, P_CORR, P_RELNOT, R_NEVER ramp linearly from 0 to the spec values | the infancy mix fades linearly to the spec mix (20% in context, 80% log-uniform 2-256) | linear x8 -> x1 |
| spec | 2686-3906 (11-16M) | 0.10 | spec mix (SPEC 2.3) | spec | x1 (plain loss, as in the spec) |

- Near placement of gap-0 queries stays on for the whole run. It only changes where a gap-0 query sits inside its window.
- The 15% gap 2-8 items in infancy are the P4_clean setting (`p_answerable` 0.85, `p_gap0` 1.0). They give A1 and A4 a read
  signal from window 0, as the spec's infancy intended.
- Why these numbers:
  - r=0.18 gives about 39 answerable items per step. That is in the 16-48 band where P2 crossed by 4-8M. The x8 weight
    (P3: about 6x earlier) should move the crossing to about 1-3M, which leaves at least 5M of strong binding before the
    ramp.
  - Mean share is (0.18x8 + 0.14x3 + 0.10x5)/16 = 0.148, so about 2.36M wiki tokens are lost, against 1.97M in round 1.
    Interpolating the points in section 1 gives a predicted heldout_live of about 5.03 +- 0.025, under the 5.058 bar.
  - The weight adds about 270 weighted tokens per 4096 in infancy (about 7%) and is gone by 11M, so the last 5M are plain
    loss.
  - P3's held-out penalty arose at share 0.64 and does not carry over.
- The weight is a teacher-side loss mask read from the stream's event table (the answer token positions). It is identical
  for every arm and never reaches the model as input. Declare it in `brain/SCAFFOLDS.md` style as a curriculum scaffold.
- Principle check 3 ("80% of queries at gap >= 2") holds from 11M onward. It was already relaxed in the spec's own infancy.

## 3. Code to add (defaults unchanged; with no flags set, round-1 runs stay byte-identical)
1. `episodes.py`: env overrides, read once at import:
   - `BH_R_INFANT=0.18 BH_INF_END=1953 BH_RAMP_END=2686`;
   - `BH_CLEAN_INF=1`: multiply P_TWIN, P_CORR, P_RELNOT and R_NEVER by f(w) = 0 in infancy, linear to 1 at RAMP_END;
   - `BH_INF_PANS=0.85 BH_INF_GAP0=1`: the infancy gap mix, which fades into the spec mix through `draw_gap`'s pinf;
   - `BH_NEAR=1`: the P4 `near` placer, for gap-0 queries only.

   Port the code from `controls.py build_stream`, but with the ramp of the event kinds added there, since `controls.py`
   kept them at 0. The `bh_run.load_stream` cache name must include every override.
2. `bh_run.py train`: flags `--ans-w 8 --ans-w-until 1953 --ans-w-ramp 2686 --ans-w-gapmax 1`.
   - Build the per-token weight from the event table: kind == query, gap <= 1, at target index `w*64 + col - 1`.
   - Pass it to `lrn.step(x, wt=...)`.
   - In `bhcommon.step`, `hctx.step` (on, off and retrofit) and memtrf: `loss = (ce * wt).mean()` when wt is given. With
     wt None the loss is byte-identical to the current code.
   - Log the weighted and unweighted CE separately. `preq` stays unweighted.
3. Shuffled-memory control `A1-shuf` (battery only; the skeptic's control):
   - Run `bh_run.py battery --arm A1-shuf --state states/A1_s42_end.pt`. The A1 runner needs `--save-end 1`.
   - Use an hctx learner with kw `shuf_vals=1`. In every battery life, each read for row b takes the VALUE vectors from row
     pi(b) at the same slot indices. pi is a fixed derangement seeded with seed+1000.
   - Codes, overlaps, ages, top-m selection, NULL and the weights are untouched. Only the content comes from other rows'
     episodes (other lives' facts and filler).
   - Run the full main battery, then report heldout_live.
4. Tests: extend `test_bh.py`.
   - T1 with the C1 flags: no twin, corr, relnot or never events before window 1953. Answer positions carry weight 8
     exactly where kind == query and gap <= 1. The share per phase is within 10% of the table.
   - With flags unset the stream sha equals round 1's.
   - wt=None loss is bitwise equal to the current step.
   - With `shuf_vals=1` the read top-m indices equal those of the unshuffled read on the same life, and the values differ.
   - Run under `tools/cpusim.sh`.

## 4. Run order (one self-gating queue line; about 55 min GPU)
Script `runs/r2_tier1_s42.sh`, as a new file. Wrap it in `bash tools/memcap.sh 10 --`. Insert it right after the currently
running job, under flock (temp file, then mv). Do not touch the 1.5B life jobs.
1. **A0 C1 s42**, 16M, battery at 4/8/16M; save w3515 and end. About 4 min.
2. **A6 C1 s42**, battery only from A0 end. About 2 min.
3. **B0 gate** (python, numbers from the JSONs):
   - (a) A0 recall_acc_0 >= 0.40;
   - (b) every recall_acc_g for g >= 2 <= 0.10;
   - (c) A6 recall_acc_16 and recall_acc_128 >= 0.60;
   - (d) A0 abstain_auroc in [0.40, 0.65];
   - (e) A0 heldout_live <= 5.058.

   If any item fails, write `results/r2_B0_s42.json` with the failing items, run the fallback (section 5), and do not run
   step 4 on C1.
4. If B0 holds, in this order:
   - **A1** (save end; about 10 min);
   - **A4** (about 10 min);
   - **A2** (from A0 w3515; about 4 min);
   - **A3** (about 4 min);
   - **A1-shuf** (about 3 min).
5. **A0 C1 s102 and A6 C1 s102**, about 6 min. This reads B0 on the second EXPLORE seed. It is needed for any GO, and it
   tells the next round whether s102's store arms are worth queueing.

## 5. Pre-stated fallback (one try, same bars, then stop the curriculum line)
- B0(a) fails and (e) holds: C2a = C1 with ans_w 16 and the clean infancy extended to 10M (ramp 10-13M). Rerun steps 1-4.
- B0(e) fails and (a) holds: C2e = C1 with r_infant 0.12. Rerun steps 1-4.
- B0(c) fails and (a) holds: run the store arms anyway. Report B0(c) as failed and add no RAG verdict. B1-B4 compare store
  arms with each other and do not depend on A6.
- B0(d) out of band: report it. B5 abstention is not judged.
- Both (a) and (e) fail, or the fallback fails: stop. Reason: no tested curriculum holds both the binding and the language
  guard at 16M on this cortex, which is a method verdict at 16M and not a capability verdict. The next method is to attach
  the hippocampus to an A0 that already binds (the P4_clean_near end state) during continued pretraining on the spec mix,
  co-trained versus retrofit from that common point, with the bars restated before data.

## 6. What each result will mean (stated before data)
- **A1 vs A0**: B1 as in the spec. For A1, hit@m on gap 2-16 tells at 4M and 8M is the leading indicator. The infancy
  gap 2-8 items are where the read path gets its first gradient.
- **A1-shuf** (a control, not a bar):
  - Expected: recall_16 and recall_128 <= 0.10 and within 0.05 of A0, with recall_0 within 0.05 of A1.
  - If A1 passes B1 and A1-shuf is above 0.10 at g >= 16, a route other than the stored values carries answers. That is a
    leak: stop and find it before reading B3 or B4.
  - If A1-shuf drops but sibling_confusion or new_rate do not move, those behaviours do not come from the store either.
- **B4** (hard STOP) is read on A1 vs A4 exactly as specified. A4 got the same weighted infancy, so B4 stays fair.
- Report, per arm: params, s/Mtok, peak VRAM, the weighted-CE share, and heldout_live at 4/8/16M. The 8M point shows
  whether the infancy weight costs language mid-run.

Files: this file; code changes as listed in section 3. Numbers come only from result JSONs.
