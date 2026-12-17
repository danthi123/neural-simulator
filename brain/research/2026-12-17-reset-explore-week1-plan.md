# Reset EXPLORE week 1 plan (12-17; read-only prep, workflow wf_7301b1de-825)

No prereg (EXPLORE tier, owner reset 12-17). A default flip still needs prereg + six seeds + skeptic.


**(1) Baseline (day 1, about 70 GPU-min, queued; it waits while the owner is gaming).** Run everything from `/home/dant123/Projects/sim/_scratch/wt-mixday`. First run `bash tools/mem_ok.sh`, then add `--dry-run` once to see the queued line. `tools/brain_gpu.sh` already wraps the job in `gpu_queue.sh` with `memcap.sh` at 16 GB (`BRAIN_GPU_MEM_GB`).
- Smoke: `bash tools/brain_gpu.sh life_weekly --seed 42 --model 1.5b --out brain/eval/transcripts/2026-12-18-lw-s42 --homes brain_data/_lw_s42 --both-off`
- Order swap: the same command plus `--order reverse`, with `--out` and `--homes` ending `-s42rev` / `_lw_s42rev`.
- Noise repeat: the same as the smoke, with `--out` and `--homes` ending `-s42b` / `_lw_s42b`.
- Second off seed: `--seed 43 --out .../2026-12-18-lw-s43 --homes brain_data/_lw_s43`.

Read the results on CPU with `/home/dant123/Projects/sim/.venv/bin/python -m brain.eval.life_weekly order-diff <s42>.json <s42rev>.json`, then `read`.
- Record `nights[].seconds` and the probe seconds. The spec's 15-20 min per seed is unmeasured (spec Part B, item 9). If a night takes over 8 min, drop hippocampus-off from the EXPLORE arms.
- Check the validity gate (intact ≥ 3x adapters-off and a difference ≥ 3), the saturation check, and the per-wall sub-bars: update 6, D 5, reworded 7, E-stale 6, E-dup 10.
- The s42/s42b difference |dR|, |dE| is the noise floor. A lever effect at or below it is noise.

**(2) Levers, ranked by expected gain per GPU-hour.** Each EXPLORE costs about 35 GPU-min for flag-on on seeds 42 and 43, reusing the baseline offs. Score it with `python -m brain.eval.life_weekly compare --on A42.json A43.json --off s42.json s43.json --noise s42.json,s42b.json`. Log the fetched episode per question, because past fetch gains left replies flat (B* reply read: right fetches 51 vs 20 of 96, content 68 vs 69).

**L1. Mismatch-triggered supersession at write (update wall, days 2-3). Novel. Needs code.**
- Why this wall first: it covers 12 of the test's lines (6 R rows, 6 E-stale). The spec's guess is 0-1 of 3 updates correct today. No code supersedes; `Hippocampus.store` only appends (`brain/hippocampus.py` ~line 99).
- Smallest code:
  - In `brain/hippocampus.py` `Hippocampus.store`, add an opt-in `supersede=(sim_bar, demote)`. When the new telling's all-layer matrix-change cosine to a stored non-permanent episode is ≥ `sim_bar`, set that episode's `silent=True` (the existing replay skip, `brain.py` ~2289) and multiply its `strength` by `demote`, so `_compete` favours the new telling.
  - In `brain/brain.py` `Brain.__init__`, add a `supersede=None` kwarg and pass it at the lived-store call (~line 981).
  - Flag: `--brain-kw '{"supersede": [BAR, 0.25]}'`.
- Closest prior and what is new:
  - Silent replay (12-09) set the mark by hand. With A out of replay, A went from 0.75/0.625 at night 1 to 0 at night 4.
  - UGE-CR retired on non-use and failed on a frame-sharing new telling (u 2.07, STOP F2).
  - RETELL_SIM merged only near-verbatim re-tellings (0.98, NO-GO 11-03).
  - New here: the brain decides from a content mismatch at encoding, like prediction-error reconsolidation. The comparator is the all-layer change: S_all ranks right 168/217 vs S0 90/217 (11-25 routing ceiling). It is used only at write time, never as the live selector.
- Step 0 (minutes; the cortex reads only, no nights): read the cosine for the 3 update pairs (new vs old telling) and for the D vs H-frame pairs (Philippa/sister, Bramble/cat, Vespa/car) on dev seeds 42/43. This is exactly the UGE-CR failure mode, so it decides go/no-go cheaply.
- Honest effect size: at best +1 to +2 R per seed and E-stale -1 to -2 of 6.
  - The adapters hold the old fact from night 1, and night 2 is the only night after the update. Silent A still held 0.75/0.625 recall after one night.
  - The hippocampus alone is weak at 1.5B (consolidated-off H 2/30 vs intact 26/30). The spec also caps a supersession-only fix at +2 (Part B §6).
- 2-day kill rule:
  - Before any build: STOP if, on either seed, the update pairs do not clear every D-H pair by ≥ 0.02 (the `MARGIN`).
  - After the EXPLORE: KILL if update R + stale improve by < +2 summed over both seeds after the noise floor, or if D R or E-dup get worse by more than noise.

**L2. Write-side separation at store (D / near-duplicate wall, days 4-5). Novel here. Needs code.**
- Code: an opt-in `separate=beta` in the same `store`. For each neighbour above the bar, remove `beta` times the projection of the new change onto the neighbour's change, per layer. Rescale to the original norm, then re-read the key with `cortex.key_of`. It shares L1's neighbour search. Flag: `--brain-kw '{"separate": 0.5}'`.
- Closest prior and what is new:
  - The Fable review left exactly this open ("write-side only… never a random expansion again", 2026-11-27-fable-review-dg-port.md).
  - The old-track 08-19 plastic DG was 6/6 GO and halved false recall, but on a LIF net (spiking neurons), not this substrate.
  - Hub capture on record: cat→Bramble 17 and car→Bramble 15 wrong fetches; test2 CUE-H 922 wrong fetches of 1908.
- Honest effect size: E-dup -0 to -2 of 10 per seed (same hippocampus-weakness caveat as L1).
- Risk: removing the shared frame can stop the question cue from firing at all, which would show up as lower D R-direct.
- 2-day kill rule: KILL if E-dup improves by < 2 over both seeds after noise, or if told-D R or reworded R drops by more than noise.

**L3. SBL, an existing switch with zero code (fill GPU idle gaps): `--brain-kw '{"expression_mode": "hilsb:0.75:0.0"}'`.**
- Not novel. It is a calibration of the test against a known lever.
- Prior (12-16 Step 1 KILL): fox 0 vs 17/18 and blurts 0 vs 20, but keyed 49 vs 65/72. The loss was the reworded "What do I do for work?" question fetching the Volvo row (rho 0.06). That question is now an LW update row.
- Expected: E-open -1 to -2 of 7, LW-R 0 to -2.
- KILL if LW-R falls by more than noise; a lower E-open does not rescue it.

**(3) What NOT to do (refuted or closed):**
- `key="dg"` read-side DG: DO-NOT-RUN 11-27 (2026-11-27-fable-review-dg-port.md). Losses happen at strength weighting, not rank, and there is no `DG_BAR`.
- `key="S_all"` as the live selector: KILLED 11-25 (2026-11-25-sall-live-dev-read-1.5b.md: told 125/223 vs 138 needed, collapse guard FAIL), and fetch-not-reply on 11-18.
- Raw rank / strength cap: screen-1 KILL. Routing was closed 11-26 with "No 6th lever".
- CKG layer-12 keys: KILL (2026-12-15-ckg-0a-result.md, 22/48 vs 38).
- RMR rho3: CLOSE (2026-12-15-rmr-gate-0a-result.md, own 62/96 vs partner 60/96).
- HIL: KILL 12-14. The SBL default flip: KILL 12-16 (2026-12-15-sbl-step1-prereg.md).
- `use_gate="raw_win"` / M-scale: KILL (2026-11-20-life-mscale-e-dev-1.5b.md).
- RETELL_SIM: NO-GO 11-03 (SCAFFOLDS row 23).
- RGR `block_recog`: KILL K2. A UGE-CR port: STOP F2, and it is on branch claude/uge-cr-1210, not this tree.
- Another oracle memory-ceiling read: done 11-27, UNDEFINED (2026-11-27-memory-ceiling-read.md).
- Process: do not fit any bar on seeds 42/43 and then claim a result. A default flip still needs a prereg, six seeds (42/43/44/100/101/102) and a skeptic.

## Results (12-17, night)

- **Baseline (dev, 1.5B, 3090):**
  - s42: LW-R 9/15, LW-E 14/30, gate PASS. The repeat and the reverse question order are byte-identical, so the within-seed noise floor is 0.
  - s43: LW-R 3/15, LW-E 11/30, gate FAIL. H items are 0/4, mostly user-voice answers ("What is my cat called?" -> "My cat is Pixel."): the parked perspective defect.
  - Both seeds: update 0/6, stale 5/6. The brain never names the new value, even within the same day.
  - Both seeds: E-never 3/3.
  - Day 2 shows a perseverating reply tail ("I live in Norwich too." on every turn).
  - One run takes about 9.5 min (nights about 4.3 min).
  - Seeds 44/100/101/102 queued.
- **L1 Step 0: STOP on both seeds** (`brain/experiments/results/supersede_step0/s42_43.json`, 9 s of GPU):
  - The updates' old tellings are each new telling's rank-1 neighbour, at cosine 0.31-0.52.
  - But the near-duplicate D-H pairs score HIGHER (cousin Philippa vs sister Marguerite 0.74-0.77; dog Bramble vs cat Pixel 0.60-0.74).
  - So no whole-sentence S_all threshold can supersede an update without first silencing a near-duplicate: the sentence frame dominates the all-layer change.
  - Verdict on the METHOD (whole-telling cosine threshold), not on supersession itself. The switch stays opt-in and unused.
  - Next method for the update wall must key on the slot (same entity, new value), not on sentence similarity.

## Six-seed baseline and OQR Step 0 (12-17, 04:30)

- **life-weekly baseline**, dev split, 1.5B; seeds 42/43/44/100/101/102.
  - LW-R: 9/3/2/5/5/9 (mean 5.5/15). LW-E: 14/11/13/13/13/13 (mean 12.8/30).
  - update 0/6 on every seed. both-off R 0 on every seed. adapters-off R 2-3.
  - Validity gate (intact >= 3x adapters-off AND +3): passes 2/6 (needs 5/6), so by the spec the week is INVALID and the test design must be reviewed. This is NOT a change in the brain.
  - The gate fails because the intact brain is weak (2-5/15 on four seeds). Memory is still load-bearing: both-off scores 0 everywhere.
  - The 58 R-misses over the 6 seeds break down as:
    - 26 stale (mostly WRONG-FETCH of the old episode; these are the update rows);
    - 19 user-voice ("What is my cat called?" -> "My cat is Pixel.");
    - 10 wrong-fetch only;
    - 4 other.
- **OQR Step 0: STOP S1 (method)**. File: `brain/experiments/results/oqr_step0/oqr_step0_1.5b.json`, 3 GPU-min.
  - Gap -11.07 nat: min update K 0.04, max non-update K 11.11. S2 verbatim -0.25, ok. S3 0/6.
  - Cause, from the logged q_o: the frozen near_miss OWN-frame questions are off-slot.
    - "I drive a red Volvo." gets "What color is the Volvo?" (the Fiat telling does not change that answer, K 0.14).
    - "I live in Norwich." gets "What is Norwich?".
    - The job gets the generic "What do you do?". Any extra telling moves that answer, so every day-2 telling scores K 7-11 against it.
  - The comparator idea (does the new telling change the old memory's answer?) stands. The question source is what failed.
- **Lever count on the update wall: 2** (L1 whole-telling cosine, OQR own-question K). Per before-build section 7 a research round comes before a 3rd lever.
