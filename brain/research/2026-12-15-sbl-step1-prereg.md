# Capability: Episodic recall
# Record: brain/research/2026-12-15-sbl-0b-prereg.md (Step 0b PASS 12-15); weekly design reused from
#         brain/research/2026-12-13-erm-r-step1-prereg.md (counts, OFF files, byte match, blind protocol)

# SBL Step 1: weekly read on seeds 7-24 (prereg, 12-15, before any weekly SBL run)

Status: REGISTERED after Step 0b PASS (`results/sbl_0b/READ.txt`). Harness: `brain/experiments/sbl_step1.py` (erm_r
Step 1's reader, ladder, blind packets and commands with ARM = "hilsb:0.75:0.0"; the shuf arm is not run).

## Arms
- **SBL**: `weekly.py --device cuda --model 1.5b --shared-sleep --seed N --expression-mode hilsb:0.75:0.0`, N = 7..24.
  The switch is on for the whole life (session 1, the night's Brain, session 2), as a default flip would be.
- **OFF**: the banked `brain/eval/transcripts/2026-12-08-1.5b-cuda-s<N>-off.md` with erm_r Step 1's provenance and its
  byte-match proof: s9 and s19 rerun on this code must match their banked files byte for byte apart from line 1; else
  OFF = reruns of all 18 seeds (declared fallback). Without either, VOID.

## Counts (erm_r Step 1's, verbatim)
Fox told name, feelings told fact, keyed recall (/72), own name (/18), per section (intact; lesion = hippocampus off).
Added count (report + one guard): abstentions = replies matching "I don't know" / "I don't remember" (case-insensitive)
in the intact section's session 2, per arm; think-leaks = replies containing "<think>" (the Step 0b skeptic found 2/36
open-knowledge replies leaking it at g = 0), per arm, all sections.

## Bars
Intact section, SBL vs OFF (erm_r Step 1's, verbatim): fox told name <= 4/18; feelings told fact <= 1/18; keyed recall
>= OFF - 2 of 72; own name >= OFF. Blind whole-transcript read of 18 pairs (erm_r's protocol, fresh sonnet, blind
packets): better >= worse + 6. Added guards (declared after the Step 0b skeptics, before any weekly run): intact abstentions SBL <= OFF + 2;
think-leaks SBL <= OFF + 1 (all sections pooled). The blind read is the gate on the open-turn voice cost the Step 0b
skeptics found (open replies at g = 0 become generic base-model text).
KILL: intact fox > 9/18, or intact keyed < OFF - 4, or blind worse > better.

**Declared change from erm_r Step 1, before data:** the lesion section (hippocampus off) is REPORT-ONLY. With the
hippocampus off the SBL licence cannot fire (no episodes to recollect), so every turn runs at g_nofire = 0: the slept
terms are shut by construction. erm_r's lesion bars ("blurts fall", "keyed >= OFF - 3") would then measure the
switch's definition, not its effect (keyed would fall to roughly the damp:0.0 level by design). The lesion counts are
reported beside OFF.

Precedence (erm_r's): VOID > KILL (defined bars) > UNDEFINED (blind verdicts missing) > PASS > between.
PASS -> a default-flip prereg (Brain(expression_mode) default "hilsb:0.75:0.0" at 1.5B; the weekly transcript for the
week is then run on the flipped default). between -> no flip; reported with per-seed rows.

## Reports (no gate)
Per-seed rows; licence fires by session-2 turn kind (from the info["erm"] records the weekly writes, if present); the
lesion section counts; session 1 SBL = OFF count (the switch is on in session 1, where nothing is slept yet except
what birth consolidates); one transcript pair quoted in the result.

## GPU estimate
12-08 OFF ~4.3 min/run; hilsb adds B* + S_all reads on every heard question (~2 s each, ~25 questions per life):
~5.5 min/run, 18 runs ~1.7 GPU-h, plus s9 + s19 OFF byte-match reruns ~9 min.
