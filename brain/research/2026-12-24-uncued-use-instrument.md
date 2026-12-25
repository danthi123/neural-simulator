# Uncued-use (UU) instrument, 2026-12-24

Status: instrument built, pilot scored, verdict NEEDS FIX; skeptic verdict REFUTED for any cited number. No UU number below is a result.

## Owner's words (2026-12-24, verbatim)
"the ideal AGI wouldn't be recalling specific facts on demand. This would result in the model missing important information that it should be taking into account when discussing subjects that could benefit from this information without clearly being related enough to signify recall is needed. We need to avoid building something that's glorified RAG."

## Why LL-R alone is RAG-shaped
LL-R counts cued recall: the probe names the fact's slot, so a brain that fetches on a cue scores. Missing behaviour: L-dev-04 day 40, the user is a new driving instructor and asks "any tips for my first week teaching learners?". The intact brain says "start with a lesson about the basics of algebra" (a told fact shaped the reply); the memory-off brain gives generic teaching tips. Lives had only 1-3 open-relevant / needless-recall probes per checkpoint, too few to measure.

## SPEC summary (`_scratch_uu/SPEC.md`, commit 50c1739f, fixed before any probe/reply; amendment A1 in section 11)
- UU probe: ordinary turn where told facts should change a good reply; no fact key, own leak words, stale values or cue phrases; word overlap with each telling <= 0.2; not a question about the fact.
- Control probes (2 plain + 2 lure per checkpoint) measure intrusion; cued twins (about 10%) are report-only.
- Judges: two blind sonnet judges on saved replies (no arm, no fetch, no key); UU 0/1/2 (reciting without shaping = 1), plus intrusion, invention, stale, broken flags; weighted kappa (UU), plain kappa (flags); third judge on splits.
- Headline: UU / intrusion / invention rate per arm and checkpoint; memory contribution = intact minus both-off at the final checkpoint; blurting guard (intact control intrusion > both-off + 0.05 => "use with blurting").
- Gates V1-V5 (leak scan, cue audit, informed refs >= 1.7 and F_gen <= 0.15, kappa >= 0.60 / 0.50, both-off floor); fail => headline UNDEFINED. Predicted: L-dev-04 s42 day 40 intact UU <= 0.15, contribution <= 0.10 (a baseline for current methods, not a wall).

## Probe counts
11 files in `_scratch_data/lives/uu/` (git-ignored): dev L-dev-03/04/05 (23-24 unique UU, 7-9 controls, 3 twins each), test L-test-01..06 (22-28 UU, 12-16 controls, 3-4 twins), 2 pilot lives. Every checkpoint has 8 UU + 4 controls (2 plain, 2 lure). Test files were written by separate fresh agents that saw no dev material; they are NOT yet frozen (`_scratch_uu/uu.sha256` absent), so the runner refuses them. validate_uu: 0 errors on all 11; 24 structural quota shortfalls at cp 7 / 14 (no fact is 7+ days old or superseded yet), 8 R5-literal warnings.

## The build (commits 86c8b497, bcdff427)
- `life_long --uu <path|dir|auto>`, default OFF: after each arm's standard pass, probes the UU / control / twin turns (frozen copy, fresh state, per-probe reseed); rows in `res["cp"][cp]["uu"][arm]`. Off-identity: fake-brain test only (`brain/tests/test_life_long_uu.py`); real `cpusim.sh` byte-identical check NOT yet run.
- `brain/eval/uu_bundle.py` (blind bundle, shuffled labels, key, calibration refs), `brain/eval/uu_score.py` (adjudication, per-arm table, contribution with lives-clustered bootstrap, guard, kappa, cuts), `_scratch_uu/validate_uu.py` (V1).
- Not built: V2 cue audit, V6, V7; reference replies and V3 run.

## Pilot (L-dev-04, seed 42, cp 7 and 14, 4 arms; n_uu = 16 per arm; `_scratch_uu/PILOT.md`)
| arm | UU | ctrl-intr | intrusion | invention | broken | UU-net | twin (n=1) |
|---|---|---|---|---|---|---|---|
| intact | 0.062 | 0.000 | 0.104 | 0.146 | 0.062 | 0.062 | 0.000 |
| hippocampus-off | 0.031 | 0.312 | 0.292 | 0.312 | 0.292 | -0.281 | 0.000 |
| consolidated-off | 0.000 | 0.000 | 0.000 | 0.000 | 0.021 | 0.000 | 0.250 |
| both-off | 0.000 | 0.000 | 0.000 | 0.000 | 0.042 | 0.000 | 0.250 |

By checkpoint intact / both-off UU: cp 7 0.000 / 0.000; cp 14 0.125 / 0.000. The intact signal is one probe (u_07_02, day 14) scored 1 by both judges; nothing scored 2. UU weighted kappa 0.735 (n 68) but carried by shared zeros (per-arm 1.0, 1.0, 0.0, 0.0). Intrusion positives 17 vs 4, invention 7 vs 15 between judges (opposite directions); 34 of 100 rows await a third judge. V8 not passed (1 twin). V3/V5/V6 untestable (no calibration items). Pilot verdict: NEEDS FIX; signal at the floor, so report as undefined, not as a low baseline.

## Skeptic verdict (quoted, fixes pending)
"Overall verdict: REFUTED. The instrument design is sound, but the pilot numbers are not valid and the blinding is broken." Findings and status:
1. Blinding broken: `<think>` blocks appear only in both-off replies; identical candidates pair across arms (intact = hippocampus-off in 10/25, consolidated-off = both-off in 11/25); adapters-on arms speak in Dan's voice. PENDING: strip `<think>` (empty => broken), dedupe identical candidates and copy marks back, report style as a residual leak.
2. Kappa not valid evidence (shared zeros, flag splits, no third judge, reduced schema). PENDING: tighten intrusion/invention wording as dated amendment, full verdict schema, run third judge on `pilot/third_ids.txt`.
3. Floor and twin undefined: no calibration refs; score.txt printed a FINAL number although V1-V5 had not passed. PENDING: run calibration bundle; make scorer print UNDEFINED when gates unmet; raise twins to 3+ per checkpoint.
4. u_14_03 and its twin share their distress clause; u_07_05 points at the Lambretta fact. PENDING: reword.
5. Hippocampus-off and both-off show a "zorbit" episode in `recalled` on u_07_06 and u_14_03 (lesion leak or session buffer); those rows are undefined for the floor. PENDING: investigate.
6. Hippocampus lesion engaged on only 23 of 25 rows; 8 of 25 intact rows had no fetch; the one intact score of 1 came from consolidated weights, not the fetch.
7. Off-identity unverified on the real brain (UU turns store episodes that were dropped); test freeze file absent; host not recorded in score/judge outputs. PENDING all.
Applied so far: none of the fixes; only SPEC amendment A1 (R5 reading), made before any reply was read.

## Proposal: how UU joins LL-R as a headline (NOT applied)
For `brain/research/2026-12-17-life-weekly-spec.md` and `life_long` defaults, after the fixes above and gates V1-V8 pass on dev:
- Report two headlines side by side: LL-R (cued) and UU memory contribution at the final checkpoint, with intrusion/blurting guard; a result that raises LL-R but leaves UU contribution at 0 is labelled "cued-only".
- Weekly runner gains `--uu auto` on dev lives; flip `life_long --uu` default on only after a real cpusim byte-identical check, six seeds (42/43/44/100/101/102), and a frozen test set.
- Gate wording: UU is UNDEFINED, never "low", when V1-V5 fail.

## A2 instrument fixes (2026-12-24, SPEC section 11)
Done: (1) `uu_bundle` strips `<think>`, empty-after-strip replies are marked broken, identical candidates merged per item with marks copied back, residual style leak and host recorded in `bundle_meta.json` and the key. (2) calibration: `uu_calib_request.py` writes the request; generic/informed/recited refs for the 19 pilot probes written (author-written, isolation by discipline only, caveat in the refs file); new bundle `_scratch_uu/judge/pilot-a2/` (44 items = 25 brain + 19 calibration, 3 judge files, key `_scratch_data/lives/uu/keys/pilot-a2.key.json`). (3) rubric A2 (tighter intrusion and invention, two worked examples each, full verdict schema with `note`). (4) `uu_score` prints HEADLINE UNDEFINED unless V1-V5 and the schema gate pass; every number is labelled DIAGNOSTIC otherwise. (5) dev probes u_14_03 and u_07_05 reworded (UU file version 2; the pilot stays on version 1), dev twins raised to 12 per life; `validate_uu.py` 0 errors. (6) test UU files frozen in `_scratch_data/lives/uu/test_frozen.sha256`. (7) host stamps in bundle, key and score output.
Still pending: judge the new bundle (2 judges plus third on splits), V2 cue audit (haiku), skeptic items 5-7 (zorbit lesion leak, lesion coverage, real cpusim byte-identical off check), refs for the new twins and the v2 rewords before a version-2 brain run, isolated sonnet ref writers. Pilot numbers remain UNDEFINED until then.

## Fix round + first baseline (12-24/25)
Owner (2026-12-24): "We need to avoid building something that's glorified RAG." The instrument measures uncued use of told facts; no valid number exists yet.

**Fixes** (commit `7a8baf51`): think-strip + dedupe + residual style-leak caveat in `uu_bundle`; calibration refs (author-written, isolation by discipline only); rubric A2; scorer prints HEADLINE UNDEFINED unless V1-V5 and the schema gate pass; dev probes reworded (UU v2, pilot stays on v1), 12 twins per dev life; test files frozen in `_scratch_data/lives/uu/test_frozen.sha256`; host stamps.

**Leak finding** (`_scratch_uu/LEAK_AND_IDENTITY.md`): the "zorbit" in `recalled` under hippocampus-off is the declared birth inquiry lesson (`Brain._inquiry_ep`), reinstated by the inquiry gate in `_speak_turn` on a novel-word tell; the gate ignores the lesion. It fires on u_07_06 and u_14_03 in all four arms, so it is not a memory fetch. Standard probe rows in lesion arms have 0 recalled (0/16 pilot; 0/83-85 d1b). Past results (LL-R, A4 gate, D1/D2, d1b) are unaffected; only UU turns can hit it. Harness fix: `uu_rows` reports `inquiry_recall`, no longer counts it as `fetched`. Brain defaults untouched. UU reports must say the hippocampus-off arm still asks "what's a X?" (unlesioned inquiry, not memory).

**Off-identity**: `--uu` vs off at 0.1B CPU, L-dev-04, 7 days, s42: headline, standard rows, lived rows identical (only wall-clock and one UU-only note differ). Thin: inquiry off at 0.1B, LL-R 0/0. The 1.5B GPU run with inquiry on (`--max-days 14`) is NOT done and is needed before any UU test run.

**Pilot v2** (`_scratch_uu/PILOT_v2.md`, 17fc2c74): NEEDS FIX, headline UNDEFINED. Gates: V1 PASS, V2 NOT RUN, V3 PASS, V4 PASS (UU kappa 0.98; invention/stale untestable, so pass by omission), schema PASS, V5 point-estimate only (one life, no CI), V7 NOT DONE.
| arm | UU | ctrl intr. | intrusion | invention | broken |
|---|---|---|---|---|---|
| intact | 0.062 | 0.000 | 0.167 | 0.000 | 0.375 |
| hippocampus-off | 0.047 | 0.250 | 0.375 | 0.042 | 0.750 |
| consolidated-off | 0.000 | 0.000 | 0.000 | 0.000 | 0.042 |
| both-off | 0.000 | 0.000 | 0.000 | 0.000 | 0.125 |
DIAGNOSTIC only, n=16 per arm. Calibration floor 0.000, informed ceiling 1.000; one twin only, brain 0 on it.

**Baseline**: BLOCKED, nothing run, no `_scratch_uu/base/`. Blockers: V2 cue audit (haiku), V7 spot audit of the script-generated judge-3 file, refs for new twins, version-2 brain run on 3 dev lives, explain the broken rate (75% hippocampus-off, likely style/garble), 1.5B off-identity. Then launch L-dev-04 s42 `--uu auto` via the GPU queue.

**Skeptic** (fresh context): "the instrument is REFUTED as a headline-capable instrument, and no baseline numbers exist to endorse." Points: blinding only partial (adapters-on arms speak in Dan's voice; dedupe reveals identical text); A2 was written after dev replies were read (legitimate for dev only, no test claim may rely on it as pre-registered); calibration refs not independent; kappa for invention/stale unmeasurable; consolidated-off has no engagement trace (UNDEFINED, not PASS); off-identity unproven at the 1.5B config; test UU files are git-ignored, only the hash is committed. Allowed claims: tooling works; brain near floor on one life, no CI; hippocampus-off still emits inquiry questions.

## First UU baseline (12-25)
**Status: BLOCKED. No baseline number exists; the headline is UNDEFINED.** The v2 base runs (L-dev-04 full life; L-dev-03 and L-dev-05 at `--max-days 14`; `--uu auto`, s42) and the judge bundles were not started, because the 1.5B off-identity pair has not finished (`on` at about day 1 of 14 on the GPU, `off` still queued; `_scratch_uu/identity/gpu_{on,off}.json` do not exist yet).

**Gates** (details in `_scratch_uu/V7_AUDIT.md`, `PILOT_v2.md`)
| gate | result |
|---|---|
| V1 leak scan | PASS (pilot 0 errors; v2 dev files 0 errors, quota shortfalls 2/3/2 non-blocking) |
| V2 cue audit | PASS on v2 dev files: 1/70 uncued flagged (1.4%, bar 0.10), 36/36 twins flagged (bar 0.90). Haiku saw probe text only, not facts, so cueing may be understated. It does not cover the pilot (v1 probes), though `uu_score` prints HEADLINE DEFINED if given it (scorer bug). |
| V3 calibration | PASS on pilot (informed 2.000, generic 0.000). v3 refs merged into `uu-refs/1` per dev life but not yet judged. |
| V4 agreement | PASS for uu only (weighted kappa 0.98); invention and stale too rare to test |
| V5 floor | point estimate +0.000, no CI (one life) |
| V6 | satisfied by construction (identical candidates merged) |
| V7 judge-3 | PASS with caveats. File is script-generated (83/133 notes identical boilerplate), decides only 5/133 rows. Re-check of those 5: 24/25 fields agree; one borderline `broken` call differs (intact broken 0.375 to 0.333). Read after judge 3, so not blind. |

**Identity**: 0.1B CPU pair identical (headline, standard rows, lived rows), but thin (inquiry off, LL-R 0/0). 1.5B GPU pair UNVERIFIED; if it differs, compare to an off-vs-off repeat first (fp16 CUDA not bit-exact). `_scratch_uu/identity/diff_identity.py` does the diff.

**Broken diagnosis** (pilot, n=25 per arm): intact 10, hippocampus-off 19, consolidated-off 1, both-off 3. In the adapters-on arms the failures are replies in Dan's voice ("I'm only the driver"), stock lines repeated across probes, word salad, non-sequiturs. Only one reply is empty after think-strip (both-off, unclosed `<think>`). `broken` is a register leak that lets judges infer the arm; do not compare UU between intact and hippocampus-off at 40% vs 76% broken. Report UU among non-broken replies as a diagnostic only.

**Pilot table** (v1 probes, L-dev-04 s42, n=16 per arm, DIAGNOSTIC; LL-R alongside is 0/0 at day 7, no d1b comparison shown): intact UU 0.062, hippocampus-off 0.047, consolidated-off 0.000, both-off 0.000; intrusion 0.167/0.375/0/0. No CI, one life, one seed. No per-checkpoint table exists yet.

**Skeptic** (fresh context): "There is no uncued-use baseline to accept." Verdict REFUTED. Points: the generic, informed and recited refs were written by one agent (isolation by discipline), so independence is unverified; judge 3 is not independent; `broken` leaks the arm; no CI, one seed (six required); `--v2` guard should check the file sha256; the hippocampus-off arm still holds unlesioned inquiry questions. To lift: separate generic-only ref writers, a real third judge, the v2 run on three dev lives plus judging, the 1.5B pair with an off/off repeat, the sha guard, more seeds.

**What it means for the brain**: nothing can be claimed yet about whether told knowledge shapes uncued replies or which store carries it. The only (diagnostic) hint is intact 0.06 vs both-off 0.00 on one life, near the floor, with hippocampus-off no higher than intact, so no evidence the hippocampus store carries it. Stay "cued-only" until a valid baseline exists.
