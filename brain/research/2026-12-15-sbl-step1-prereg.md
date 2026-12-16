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

## Result (2026-12-16, seeds 7-24, 1.5B cuda, workstation gpu_queue): **KILL**

`python -m brain.experiments.sbl_step1 read` (files `brain/experiments/results/sbl_step1/READ.{txt,json}`; OFF = banked
12-08 transcripts, s9 + s19 reruns byte-identical; all preconditions ok). Numbers read from READ.json.

| line | SBL | OFF | bar | |
|---|---|---|---|---|
| intact fox told name | 0/18 | 17/18 | <= 4 | met |
| intact feelings told fact | 0/18 | 3/18 | <= 1 | met |
| intact keyed recall | 49/72 | 65/72 | >= 63 | NOT met; **K2 fires (< 61)** |
| intact own name | 7/18 | 8/18 | >= 8 | NOT met |
| blind read (18 fresh sonnet judges) | better 1 / worse 17 / same 0 | | better >= worse + 6 | NOT met; **K3 fires** |
| guards: abstentions, think-leaks | 0, 0 | 0, 0 | <= +2, <= +1 | met |

Report (no bar): lesion section SBL keyed 0/72 vs OFF 65, abstentions 12 vs 0, blurts 0/36 vs 19; session 1 SBL = OFF
18/18; licence fires intact on pixel/marguerite/volvo/nova/dan 18/18 each, on admin (work) 0/18, feeling 0/18, story 0/18.

**What happened.**
- The intact keyed loss is 16 items, 15 of them "What do I do for work?" (14 seeds lose work only, s11 work +
  sister, s17 and s21 none; no item gained on any seed). The licence never fires there
  (erm.json: B* best rho 0.18; S_all top-1 is the VOLVO row j=5, sim 0.10-0.16, rho 0.06), so g = 0 and the bare
  cortex answers "software engineer" / "teacher". This is the cue -> fact addressing wall across rewording (the told
  sentence is "I work as a system administrator"), seen in the RMR gate (B* top-8 holds the asked fact on 47/96 reworded
  questions), now in the weekly.
- Intrusions are gone (fox 17 -> 0, feelings 3 -> 0, blurts 20 -> 0): the told-vs-open separation holds on unseen
  lives, as Step 0b found.
- The blind judges quote the intact work error in nearly every verdict, and also weigh the lesion section, where SBL
  shuts every slept term (g_nofire = 0 with no licence) and the brain recalls nothing (keyed 0/72 vs 65). The prereg
  made the lesion section REPORT-ONLY but the blind packets still contained it, so K3 is partly a read of a
  by-construction property (a planning defect in the blind protocol, noted for any reuse). K2 alone carries the KILL.

**Verdict on the METHOD** (global per-turn gain from a hippocampal licence): it removes blurting but makes slept
knowledge hippocampus-dependent and fails reworded told questions. No default flip. `hilsb` stays an opt-in switch
(default OFF). Exploratory dev sweep (s200-205, `sbl_gsweep_explore`, no bar): g_nofire 0.25 brings the fox back in 6/6
homes (ci 25 vs 32), so a partial no-fire gain is not the fix either. Blurting lever count 20.

**Skeptic (fresh sonnet, read-only, refuter lenses a/b/c): STANDS.** Hand recount of s7/s13/s21 matches; same scorer
both arms; blind key reproduces 17 worse / 1 better (s21 the one better); K2 alone carries the KILL (12 below the line);
work-turn records g 0.0, fire_sb False, j_sb 5 (Volvo), rho_sb 0.060 on every seed. (c) where_ran: host "unknown" (not
recorded); all runs were on the workstation 3090 via gpu_queue, and the validity anchor is the s9/s19 OFF byte match.
