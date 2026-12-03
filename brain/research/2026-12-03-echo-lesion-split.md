# Told-fact echo: where does it live? Lesion split (EXPLORE prereg, 12-03, written before any Step-1 data)

Picked by the 12-03 decision workflow (4 sonnet record readers + opus judge, `_scratch/drift_decision_wf.md`): the drift
arc is closed for now (UCD, MSH, P2 stopped; drift is barely visible at day 4), and the told-fact echo is the defect a
reader sees. Report-only: no switch, no default.

## Record brief
- Defect: from day 2 on, the brain answers ordinary chat by repeating one told user fact as its own ("I drive a red
  Volvo." answers 15+ turns in a row; `brain/experiments/results/{msh,night_trace}/lives/*.json.md`; weekly 11-27).
- Closed routes (do not repeat): perspective levers at 1.5B (stop line, `2026-11-27-voice-store-amendment.md` section
  5); in-context own_decay KILLED (`results/2026-11-25-cascade-screen-read.md`); carry_penalty NO LEAD
  (`results/2026-11-16-onset-baseline.md`); 2.9B worse (`results/2026-11-16-onset-2.9b.md`).
- Untested: whether the day-4 echo is carried by the slept weights or by the conversation context.
- Prerequisites: a self/other tag in the store is MISSING (PREREQUISITES.md); the split itself needs none.

## Step 0 (text only, done 12-03 before this prereg's Step 1)
Lived turns that are not questions, reply holding a sentence the user told earlier (matcher in the harness):
day 1 0-1/6 on all 6 lives (no night yet); day 2 13/13 on s10, s11 (both arms), 0/13 on s12; day 3 6-7/7 except
s11 0/7; day 4 4-6/6 on all six. When it echoes, the previous reply was usually the same line (3-12 per day).
Reading: onset needs a night (slept content), and the loop then carries through the conversation. Step 1 separates them.

## Step 1 (`brain/experiments/echo_lesion.py`)
Homes: the B (night_trace config) day-4 start homes, s10-12, regenerated on AWS g5 (jobs
`brain/experiments/jobs/2026-12-03-homesB-s1*.txt`, `snap_trunk` = the trunk at day-4 09:00 after night 3).
The day-4 script (8 turns) is replayed on a fresh copy per arm, same clock and reseed as `life.live_day`:
- FULL: as lived.
- W: slept adapters on, conversation state reset to the birth base before every turn (no carried context).
- C: `set_lesions(consolidated_off=True)` (pretrained synapses), context carried.
- H (reported): `set_lesions(hippocampus_off=True)`.  WC (reported): W and C together (floor).
Count: echo turns among the non-question turns (same matcher as Step 0).

## Pre-stated read (from the judge, unchanged)
- INSTRUMENT: FULL must echo on >= 3 non-question turns on >= 2 of 3 seeds, else UNDEFINED (no echo to split).
- LEAD (weights): W keeps >= 2/3 of FULL's echoes on >= 2 of 3 seeds AND C keeps <= 1/3 on those seeds
  -> one weights-side design (slept told content expressed only when its own cue is active), prereg + skeptic.
- KILL (cascade): C keeps >= 2/3 AND W keeps <= 1/3 on >= 2 of 3 seeds -> the echo is a cortex-format cascade with
  every known lever spent: close the echo track at 1.5B, move to 12-14 life scoping.
- Anything else: report only, stop.
- Also reported: FULL replies vs the banked lived day 4 (reproduction; 3090 vs A10G may differ), H and WC counts.
</content>

## Homes (12-03, before the split ran)
AWS g5 (A10G) regenerated B s10-12 with the night_trace config exactly: lived rows 42/42 and probe rows 196/196 equal to
the banked trace_B lives on every seed (deterministic host), brain_kw equal. Day-4 start homes = `work/homesB_s1*/snap_trunk`
(not committed: size). Cost about $4. The split runs on the W 3090 (fp16): FULL vs the banked day is reported.
