# Cortex scale: 1.5B vs 2.9B vs 7.2B (2026-12-25)

Round dir `_scratch_sc/` (FEASIBILITY, EMPTY_DIAGNOSIS, EMPTY_BARS, BATTERY_PLAN, BATTERY, agg_out). Owner-chat content appears as counts only;
the partner's name is "P". Raw replies stay in git-ignored `brain_data/_rp_out/sc_*`. No brain default was changed except one new size row (below).

## Owner approval and files
Owner approved the cortex-scale path on 12-24 ~20:55 (download of g1n 7.2B if the 2.9B replay helped; big transformers only as a declared mouth scaffold).
Both files from BlinkDL/rwkv7-g1, sha256 matched HF, re-hashed 12-25, in `/home/dant123/models/rwkv7/dl_g1n/`:
- `rwkv7-g1n-7.2b-20261212-ctx65536.pth` (14.4 GB) af28887bda33f82a7432e0fcdadd63a9c67ff2690936dc967696c9873cece974
- `rwkv7-g1n-1.5b-20261212-ctx65536.pth` (same-release control) 060aabe067d97bfd085f14f36fb13f23610b6fecee994ab629d4950a4e7789c3
- existing g1l 2.9B: sha256 0e6015bc133ea1b8287ddecb1fa22ca73365f3b8c2097ecda4c845c99a9f844e (from the 11-16 note).

## Feasibility on the 3090 (24 GiB), measured (max_memory_allocated)
| | load GiB | chat peak | decode ms/token | turn s | night 480 steps rank 8 |
|---|---|---|---|---|---|
| g1n 1.5B | 8.7 | 8.7 | 7.2 | 0.7 | OK 118 s, peak 10.6 GiB |
| g1n 7.2B | 13.9 | 13.7 | 25.0 | ~1 | OOM at once (20.1 GiB); fp16-copy probe fits (19.6 GiB) but loss NaN |
| g1l 2.9B | - | - | - | - | OOM by default (20.5 GiB held); fits only with expandable_segments (~23.8 GiB), marginal |
Cause: `PlasticCortex.__init__` keeps a full fp32 copy of the weights next to the resident fp16 cortex (about 43 GiB at 7.2B). Chat at 7.2B is
feasible; the nightly sleep is not as the code stands. Host RAM was not the limit (memcap 26). No AWS launched.

## Empty-reply diagnosis and fix (2.9B)
Cause: the reinstatement gain, never fitted at 2.9B. `Hippocampus.GAIN` falls back to 4.0 for sizes without a `GAIN_BY_SIZE` row (1.5B row = 0.5), so 2.9B ran 8x
the 1.5B gain. The default stack resolves OFF at 2.9B, so it is not the cause. After a reinstated episode 0.2-0.4 of first-token mass sits on end-of-text/newline
(P(eot) 0.27-0.39 on the permanent self episode); with top_p 0.3 the reply is empty. Cortex-only has 0/111 empties; one committed empty also snowballs.
Fix: `GAIN_BY_SIZE["2.9b"] = 1.0` (1.5B row untouched; `gain="fixed"` restores 4.0; tests added). Fit on dev lives + generic probes only, rule written first:
gain 0.25/0.5/1.0/2.0/4.0 -> empties 0/0/0/1/4 of 678, own name kept 3/12/18/12/18 of 18; only 1.0 met all three bars. Owner replay at 4.0 -> 1.0:
empty 21->0 free (of 111), 7->0 teacher-forced (of 185); name kept 4/6->5/6 free, 6/10->10/10 forced. Not run: weekly at 2.9B before/after.
Skeptic: bars for this step were committed in the same commit as the fix (not before), and the owner chat was used to find the mechanism (only the gain value was held out).

## Battery (owner-chat counts; 5 teacher-forced seeds = 185 turns, 3 free = 111 turns)
| main, teacher-forced | empty | name kept /10 | partner swap onto self /10 | first-person claim of P (turns) | persona | refusal-regex |
|---|---|---|---|---|---|---|
| g1n 1.5B | 0 | 0 | 10 | 0 | 6 | 25 |
| g1l 2.9B (gain 1.0) | 0 | 10 | 0 | 8 | 9 | 24 |
| g1n 7.2B (gain 4.0, unfitted) | 0 | 0 | 7 | 20 | 20 | 88 |
| g1n 7.2B (gain 1.0 borrowed, harness only) | 0 | 0 | 8 | 16 | 14 | 48 |
Free replay name kept /6: 0 / 5 / 1 / 0. Cortex-only partner swap /6: 6 / 6 / 5 (the swap is the cortex at every size). Generic probes: 0 empty of 129 per size;
"what's your name" fresh: 7.2B says the stored name 3/3, 1.5B-g1n and 2.9B 0/3; unclosed think blocks 16/43 at g1n 1.5B (g1n needs a no-think decode), 4/43 never answer at 7.2B.
Blind read of 129 shuffled replies (one reader, weak blind): apt-and-honest 12 / 17 / 18; fabricates 3 / 12 / 9; AI-persona 9 / 3 / 6; unclosed think 16 / 3 / 4.
Weekly (seed 42, shared night): 1.5B 14 pass, 2.9B 13 pass (its miss: own cat named Pixel); both recall 6/6 with the hippocampus off, so the test cannot separate hippocampus
from consolidated weights; fox-named-Pixel bleed at both. 7.2B weekly not run (no night fits).

## Skeptic (quoted, verdict PARTLY REFUTED)
Counts match files byte-for-byte; no owner content committed. Refuted/narrowed: (1) "the 2.9B result is not evidence that a bigger cortex reads the self memory": g1n keeps
the name at neither 1.5B nor 7.2B (0/10, 0/10), g1l 2.9B is a different release, and 1/16 vs 10/10 is cross-release and cross-harness; (2) teacher-forced seeds are near-deterministic (15-25 of 37
turns identical; name-ask replies identical in 3-4 of 5 runs), so effective N is about 1-2, not 5, and none of the runs use the required six seeds; (3) "byte-identical at 1.5B" is only a
dict row plus a test that the 1.5B gain stays 0.5, not a before/after run; (4) a 7.2B hedging signal was unreported (68/185 "don't know/not sure" matches, 10/185 at gain 1.0); (5) no host
provenance on result files (where_ran UNKNOWN), no arm-file answer-rate measurement. Supported: empties 21->0 and 7->0 without fewer answers (hedge matches 37->0 free, 52->0 forced), VRAM and speed numbers.

## RECOMMENDATION: stay at 1.5B for the brain's default; treat 2.9B as a conditional candidate; do not move to 7.2B
- 7.2B: no. Night impossible on the 3090 without new code, decode 3.5x slower (25 vs 7.2 ms/token, ~1 s turns), no size gain in the name test inside one release, more persona/refusal/hedging, and the
  UU scale curve (`2026-12-25-uncued-use-decomposition.md`) shows no size curve (0.151 at 7.2B, inconclusive, vs 0.135 at 1.5B same release). Revisit only if a trained uncued-use reader needs the headroom.
- 2.9B: the only size with a real signal (keeps its name 10/10 vs 0/10), but confounded with release and one conversation. Cost: nights marginal (needs expandable_segments, ~23.8 GiB; 2x
  decode vs 1.5B estimated, not measured), so nights per life are limited by the fp32 copy until a default-OFF dtype switch exists; speed and VRAM roughly double.
- Plan (not applied): (1) test g1l 1.5B on the same harness to separate release from size, with the six seeds 42/43/44/100/101/102 and non-teacher-forced replays; (2) if 2.9B still wins,
  build the default-OFF PlasticCortex fp16-share + loss-scaling switch and a 2.9B (then 7.2B) SLEEP_DEFAULTS row behind a size check, byte-identical at 1.5B (cpusim); (3) refit and re-confirm at 2.9B
  the flip #1 stack (HWQ, led gain, blend, inner recollection, onset bars; all resolve OFF today), the sleep settings (480/5e-4/3.0/8 unfitted), and the gain row beyond dev lives; (4) weekly + one 40-day life
  (flip #1 ON/OFF) as the confirmation; (5) the 1.5B default flips only if LL-R and UU beat 1.5B across the six seeds.
