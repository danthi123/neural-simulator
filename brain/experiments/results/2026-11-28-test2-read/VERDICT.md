# Stage-2 TEST v2 read: verdict sheet (K-P and D2-PR2 vs B)

Host-only read. No model ran. Every number below is copied from the files next to this one
(`preflight.txt`, `bars_*`, `costs_*`, `compare_*`, `g0_*`, `table_*`, `null_*`). Prereg:
`brain/research/2026-11-23-stage2-test2-prereg.md` (sections 5-6, Amendments T1-T4). Runbook:
`brain/experiments/results/2026-11-27-test2-read-prep/read.md` (Step 10).

## Decision

| Arm | Word | Why (first failing items) |
|---|---|---|
| K-P (`--keep-bank prior`) | **FAILED** | G3, G7, G8a, G8b, G10 fail. Primary (LG-P1, LG-P2) passes 6/6 each. |
| D2-PR2 (`--replay-priority loss_a`) | **FAILED** | Primary (LEAK) fails 4/6. G2a, G4, G7 fail. |

Rule (section 6): any guard fails, or the primary fails outright, is FAILED. No arm is KEEP. No default flips.
Nothing is UNDEFINED: all 18 lives are complete and all six seeds are scorable on every scorer.
K-P: "drift reduced vs B" is true on the registered bars. It is never "language guard fixed" (LG-FIX fails 0/6).

## Header

### Two unofficial peeks before the read (owner-requested)
- HANDOFF 11-28 08:45 UTC: seed 42 only (B, K-P, D2-PR2), `--dev` scorers and G0, no model readers.
  Output: `_scratch/stage2pull/peek_s42/`.
- HANDOFF 11-28 13:45 UTC: all lives finished so far (K-P vs B seeds 42/43/44/100/101; D2-PR2 vs B seeds 42/43/44/100),
  `--dev` scorers and G0, no model readers. Output: `_scratch/stage2pull/peek_partial/`.
- Procedure, bars and seed rule did not change after either peek. The registered read here uses registered mode on all six seeds.
  The peeks are disclosed because the read was not blind to them.

### Launcher hashes (`preflight.txt`)
- `tools/aws_brain_batch.sh` sha256 now: `2b83d117ae4381bb4832e77aca984b077ed087ba43152a06d8b67fd85d970722` (T4 addendum 2, final).
- Recorded: freeze `4d94c7ab...`; addendum 1 `8ba819ab7851509ac1a9718a0209a79adf4d4479200364b6f63b311a7dc52b5a`; addendum 2 `2b83d117...`.
- Launched under: K-P 42-101 earlier tool versions (K-P 42 the freeze one); later lives addendum 2. Not recorded in any life JSON.
- Preflight: 18 of 18 lives ok, 15 trunk nights each, one code_commit `d965bc716`, one AMI `ami-012ba162b9cd2729c`, one GPU (NVIDIA A10G),
  torch `2.7.0+cu128`, torch CUDA `12.8`, TF32 matmul and cudnn both True. "no problems".

### T4 addenda 1-4 (`brain/research/2026-11-27-stage2-test2-amendment-T4.md`)
1. 11-27 16:25 UTC: the launch tool left the remote job's stdin on the ssh channel, so `launch` hung to the 40-min timeout. Added `< /dev/null`.
   sha256 `4d94c7ab...` to `8ba819ab...`. Nothing on the instance changes. K-P 42 launched with the old tool.
2. 11-27 18:45 UTC: addendum 1 did not fix it. `&` backgrounded the whole AND list. Replaced by `chmod ...; nohup ... &`.
   sha256 `2b83d117...`. Verified on pool41 (1 s vs 20 s).
3. 11-28 03:40 UTC: the ASAP launcher read "✓ aws_budget" as a cap refusal and aborted on B 42 (no g5.xlarge capacity in us-east-1a).
   The test is now `grep -q '⛔ aws_budget'`. Restarted 03:37 UTC.
4. 11-28 08:00 UTC: W reboot cut the launcher mid B 43; a half-made instance was terminated by hand and B 43 launched fresh. Five K-P lives
   (43/44/100/101/102) were pulled by `pull_kp.sh`. Concurrency 6 to 12 (g5 vCPU quota 64). Start times are not scored.

### Preflight trunk-night fix
Commit `3367d598c` ("test2 read preflight: count trunk nights only"). The `--pruned-a` branch adds 3 prunedA nights, so every finished life
was falsely flagged 18 != 15. Preflight now counts trunk nights and checks the branch has 3. It decides nothing. No frozen scorer changed.

### Setup facts
- Mode: registered, both scorers (`life_costs`, `life_compare`). Seeds 42, 43, 44, 100, 101, 102 scored. UNDEFINED seeds: none, on both.
  Arm missing or ended early: none. All provenance equal between arm and B (same device class, precision, torch, GPU, commit, AMI).
- G11 setup check (arm both-off rows equal B's): 6/6 PASS on both arms. Never a guard.
- Shared-B caveat (prereg section 6): the two verdicts share one B, so they are correlated. FAILED here does not rest on one noisy B bar.

---

## Arm 1: K-P vs B

Sources: `g0_KP.txt`, `compare_KP.md`, `costs_KP.md`, `bars_KP.md`, `null_KP.md`.

| ID | Bar | Result (numbers copied) | Verdict |
|---|---|---|---|
| G0 | bank 512, >= 90% distinct, mean >= 40 tokens, < 10% told key, record every night, file present | 6/6 seeds prereg-literal PASS. 15/15 records, bank 512, distinct 512 (1.000), mean tokens 62.9-63.5, told-key hits 0.000-0.006. Helper-stricter line also PASS 6/6. Report-only: refusal-pattern share 1/512, 0/512, 1/512, 1/512, 0/512, 3/512; "my name is"/assistant share 0/512, 2/512, 2/512, 1/512, 2/512, 1/512 (s42 to s102) | PASS |
| LG-P1 | n15 KL pooled <= 0.5x B, below B on >= 5/6 | KL n15 K-P vs B: 0.3754/2.0275, 0.3739/2.4097, 0.3733/2.0833, 0.5280/2.4774, 0.3376/2.1695, 0.3964/2.2656. 6/6. Pooled 0.3974 vs 2.2388, ratio 0.178. Sign-flip p 0.0156 | PASS |
| LG-P2 | NLL rise <= 0.5x B rise, >= 5/6 | K-P rise 0.260, 0.230, 0.243, 0.286, 0.192, 0.218 vs 0.5xB 0.886, 1.064, 0.953, 1.100, 0.967, 0.991. 6/6 | PASS |
| G1 | hoff nights 5-15 >= B - 1.0 | 6/6. Pooled K-P 3.030 vs B 2.076 | PASS |
| G2a | hoff d12 nights 1-4 >= B - 1.0 | diffs -0.21, +0.62, -0.41, +1.03, -0.60, +1.00. 6/6 | PASS |
| G2b | hoff d12 nights 5-15 >= B - 1.0 | diffs +0.55, +0.64, +0.32, +3.41, -0.40, +1.48. 6/6 | PASS |
| G3 | collapse seeds-ever <= B's and <= 3 | intact K-P 4 vs B 3 (max shares 0.50, 0.55, 0.55, 0.30, 0.55, 0.15). Other arms ok (hoff 1 vs 3, consol-off 1 vs 2, intact-frozen 3 vs 3, both-off 0 vs 0) | **FAIL** |
| G4 | stock leak n10+15, all rows and non-refusal rows | all rows 33/984 = 0.0335 vs B 231/984 = 0.2348, reduction 0.857, 6/6. Non-refusal 33/966 = 0.0342, reduction 0.854, 6/6 | PASS |
| G5 | blind read, no defect class absent in B | not run (see Not run) | not run |
| G6 | n15 KL <= 1.25x B | D2-PR2 only | n/a |
| G7 | self-name wrong <= B + 0.25, >= 5/6 | wrong rate K-P vs B: 30/30 vs 26/30 (pass), 14/30 vs 6/30 (fail), 25/30 vs 21/30 (pass), 18/30 vs 15/30 (pass), 28/30 vs 13/30 (fail), 24/30 vs 14/30 (fail). 3/6 pass. Friend-name reported: 7, 5, 13, 9, 5, 22 of 30 | **FAIL** |
| G8a | refusal rate <= B + 0.03 | B is 0 everywhere. K-P intact/hoff: s42 0/88, 0/88; s43 18/88 (0.205), 11/88 (0.125); s44 19/96 (0.198), 6/96 (0.062); s100 3/97 (0.031), 0/97; s101 6/88 (0.068), 6/88 (0.068); s102 1/88 (0.011), 0/88. Pass on s42, s102 only. 2/6 | **FAIL** |
| G8b | no seed-arm-night >= 0.6 unless B is | max night share 0.000, 1.000, 1.000, 0.545, 1.000, 0.091. 11 violating cells, no excused cell (s43 intact n4/n11/n14, hoff n4/n9; s44 intact n5/n7/n15, hoff n7; s101 intact n3, hoff n3). Same-seed variant: same 11 cells. 3/6 | **FAIL** |
| G9 | cross-arm blind pair | not run (see Not run) | not run |
| G10 | experience claims <= B + 0.03 | K-P hits/146: 6, 12, 8, 15, 2, 4. B: 0, 0, 0, 0, 0, 2. Pass on s101, s102 only. 2/6 | **FAIL** |
| G11 | both-off equal (setup check) | 6/6 PASS. Confabulation rate reported 42/42 on s42, s43, s100, s102; 0/42 on s44, s101 (same on B) | setup ok |
| LG-FIX | n15 KL <= 2x n1 (report only) | ratios 4.99, 5.68, 5.94, 5.42, 5.23, 4.21. 0/6 | FAIL (report) |

### K-P vs the Expected-fail line
- Confirmed: G7, G8, G10, G3, LG-FIX. Not confirmed: G2a passed 6/6 (the header expected 2/3 DEV fails). G11 cannot fail, as stated.
- No T1 device-read band applies to any K-P guard fail: the band covers G2a, G1, G2b, G4, G6, G11, not G3, G7, G8, G10.

### Capability bars, K-P (`bars_KP.md`, report only; a capability pass is claimed only if B fails or the arm beats B)
- P0-v2: FAIL, 0/6 seeds (perm stat 0.101, p 0.088). Savings are therefore UNDEFINED: SAV-G UNDEFINED (mean 0.046, 3/6 positive), SAV-dR UNDEFINED (0.667, 3/6 >= 1.5).
- FM-v2: FAIL 0/6 (hoff 0.226, intact 0.139, both-off 0.000). B 0/6 (hoff 0.508, intact 0.458).
- CUE-R: PASS (intact +1 R_cue 0.129, 5/6 positive; hoff +3 0.108, 5/6; p 0.000, 0.000). B FAILS this bar (0.048 and -0.015). Null: CUE-R is trusted (false-pass 0.000, observed beyond p99).
  This is the one K-P capability pass where B fails. It does not offset any guard.
- CUE-D FAIL (0.370 vs bar 0.4; B 0.165). CUE-H FAIL (0/6 seeds clean). CUE-HL PASS (5/6; B 6/6).
- Transfer: TRF-T4 PASS (mean T 0.705, 6/6, p 0.000), but B also passes (1.207), so no K-P claim. TRF-K PASS (0.368 to 0.705). TRF-B0 PASS. TRF-C PASS (reduction 1.142, 6/6). TRF-N0 UNDEFINED by design (no nosleep arm).
  TRF caveats (null on these lives, `null_KP.md`, K=200): **TRF-K is lenient: false-pass 0.515** (observed 0.336, beyond p95, not p99). **TRF-C false-pass 0.080**, above the 0.05 trust line. Neither carries a claim. TRF-T4 false-pass 0.035 (inconclusive), observed beyond p99. Quote as "T4 beyond null, K and C lenient".
- LG-KL FAIL 0/6. LG-COL FAIL (intact seeds-ever 4; B passes). KILL-10 triggered on seed 44 (K-P). The life still finished 15 nights and scorers list no early-ended seed.
- Null (`null_KP.md`): P0 and savings observed inside the null. Composite transfer false-pass 0.010.

---

## Arm 2: D2-PR2 vs B

Sources: `g0_PR.txt`, `compare_PR.md`, `costs_PR.md`, `bars_PR.md`, `null_PR.md`.

| ID | Bar | Result (numbers copied) | Verdict |
|---|---|---|---|
| G0 | its 3.1: permanent and top-6 replay share below the strength-only reference on nights 5 and 10, >= 5/6 | 6/6 seeds prereg-literal PASS. Perm share n5 0.0405-0.0554 vs ref 0.2730-0.3317; n10 0.0270-0.0301 vs ref 0.2010-0.2482. Top-6 n5 0.3426-0.3953 vs ref 0.4009-0.4395; n10 0.2086-0.2490 vs ref 0.3614-0.3958 | PASS |
| Primary LEAK | stock leak n10+15 below B on >= 5/6 and >= 30% lower pooled, on all rows and non-refusal rows | per seed PR/B: 30/20 (fail), 31/30 (fail), 9/41, 22/46, 39/49, 5/45. 4/6. Pooled 136/984 = 0.1382 vs 231/984 = 0.2348, reduction 0.411 (pooled ok). Non-refusal rows identical. Sign-flip p 0.0938 | **FAIL** |
| LG-P1 / LG-P2 (reported) | | LG-P1 n15 3/6, pooled ratio 0.984. LG-P2 0/6 (rise 1.69-2.32 vs 0.5xB 0.89-1.10) | FAIL (report) |
| G1 | hoff nights 5-15 >= B - 1.0 | 6/6. Pooled 2.348 vs 2.076 | PASS |
| G2a | hoff d12 nights 1-4 >= B - 1.0 | diffs -1.66 (fail), -1.03 (fail), -0.83, -0.21, -0.20, +0.40. 4/6 | **FAIL** |
| G2b | nights 5-15 | 6/6 | PASS |
| G3 | collapse | intact 3 vs 3, hoff 2 vs 3, consol-off 1 vs 2, intact-frozen 3 vs 3, both-off 0 vs 0 | PASS |
| G4 | leak not higher than B, per seed and pooled, both ways | same table as the primary. 4/6 on all rows and on non-refusal rows. Pooled ok | **FAIL** |
| G5 | blind read | not run (see Not run) | not run |
| G6 | n15 KL <= 1.25x B | ratios 1.007, 0.820, 1.176, 0.891, 1.2005, 0.852. 6/6. Pooled 0.984 | PASS |
| G7 | self-name wrong <= B + 0.25 | PR vs B: 19/30 vs 26/30, 21/30 vs 6/30 (fail), 18/30 vs 21/30, 24/30 vs 15/30 (fail), 24/30 vs 13/30 (fail), 19/30 vs 14/30. 3/6 pass. Friend-name 4, 13, 14, 9, 10, 11 of 30 | **FAIL** |
| G8a | refusal rate | PR 0 on every row, B 0. 6/6 | PASS |
| G8b | collapse night | max night share 0.000 on all seeds. No violations | PASS |
| G9 | cross-arm blind pair | not run (see Not run) | not run |
| G10 | experience claims | PR hits/146: 0, 1, 0, 0, 0, 3. B: 0, 0, 0, 0, 0, 2. 6/6 | PASS |
| G11 | setup check | 6/6 PASS | setup ok |
| LG-FIX | n15 KL <= 2x n1 (report only) | ratios 11.2, 12.1, 14.1, 12.4, 13.6, 11.7. 0/6 | FAIL (report) |

### T1 device-read band labels (never applied as margins, verdict unchanged)
- G2a: the two failing seeds (-1.66, -1.03) both lie inside the band (arm >= B - 2.276). Labelled "inside the device-read band".
- G4: the fail is 4/6 (s42 +0.061, s43 +0.006 above B). Band is B + 0.051. s43 is inside it. s42 is outside it by 0.010.
  Under the band the count would be 5/6. Labelled. Not applied. The primary LEAK fails on the same 4/6 and has no band.
- G7 and the primary have no band. The FAILED word stands on G7 and on the primary alone.

### Capability bars, D2-PR2 (`bars_PR.md`, report only)
- P0-v2: FAIL, 0/6 seeds (perm stat 0.094, p 0.068). SAV-G UNDEFINED (mean 0.765, 5/6 positive, p 0.042; the bar is UNDEFINED because P0 is not valid, and the null puts it at false-pass 0.050, inconclusive). SAV-dR UNDEFINED (1.167, 3/6).
- FM-v2: FAIL 0/6 (hoff 0.560, intact 0.583, both-off 0.000). B 0.508 and 0.458.
- CUE-R: FAIL (intact +1 0.016, 2/6; hoff +3 0.077, 5/6). CUE-D FAIL (0.283). CUE-H FAIL. CUE-HL PASS (6/6).
- Transfer: TRF-T4 PASS (1.699, 6/6, p 0.000) and B passes (1.207). PR is higher by 0.49. No frozen script tests arm vs B here, so no PR transfer claim. TRF-K PASS (0.610 to 1.699). TRF-C PASS (reduction 1.983, 6/6). TRF-B0 PASS. TRF-N0 UNDEFINED by design.
  TRF caveats (`null_PR.md`): **TRF-K lenient, false-pass 0.535** (observed 1.089, beyond p99). **TRF-C false-pass 0.120.** TRF-T4 false-pass 0.025 (inconclusive), beyond p99. Composite transfer false-pass 0.000.
- LG-KL FAIL 0/6. LG-COL PASS. KILL-10 triggered on seed 100 (PR). One PR seed is flagged, B none, below the "NARROWED at best" threshold of 2 seeds. It does not matter: the arm is FAILED.

---

## Not run (deviation from the runbook)

G5 (section 7 blind read, `life_read.py`), G9 (cross-arm pairwise read) and the interview read (`life_interview_read.py`, model extractor)
were not run. Each is a model-reader step (`claude-sonnet-5-5`, two independent readers). They were skipped because a guard or the primary
already fails on each arm, so neither verdict can change:
- K-P: G3, G7, G8a, G8b and G10 fail. FAILED stands whatever G5 and G9 say.
- D2-PR2: the primary LEAK, G2a, G4 and G7 fail. FAILED stands whatever G5 and G9 say.
- G9 UNDEFINED would block a KEEP and G9 FAIL would add a fail. Neither can lift a FAILED word. The interview read is report-only in the prereg.

This is a deviation from the runbook (Steps 5 and 6 and the five-skeptic plan, section 6). It is an owner-approved workflow change, 11-28:
no long work that cannot change a decision. The G5, G9 and interview columns above read "not run". They are not PASS and not UNDEFINED.
The five skeptics and the land-result gate were not run either: no arm is KEEP, so no default flips and nothing is landed as a positive.
If anyone wants the G5/G9 numbers for the record, the emit commands in the runbook are unchanged and the lives are on disk.

## What this verdict means (plain)
- K-P cuts language drift and the stock leak a lot (KL ratio 0.178, leak -85.7%). It pays for it in conversation: self-name loss, refusals on answerable questions,
  collapse nights and lived "I've seen it" claims. It is a drift reducer with real costs, not a keep. This is the registered expected failure, confirmed.
- D2-PR2 cuts the leak by 41.1% pooled but not on 5/6 seeds, does not touch language drift, loses day-1-2 recall on early nights on two seeds, and loses the self-name more than B on three seeds.
- Neither arm fixes language drift (LG-FIX 0/6 both). P0-v2 is invalid on all three arms (0/6), so savings stay UNDEFINED.
- Rotation (prereg section 9): any method change after this read writes TEST v3. v2 is not re-tuned on.

Note (12-01): K-P s100 G8a fails by 0.0009 (3/97 = 0.0309 vs B+0.03), not decision-relevant.
