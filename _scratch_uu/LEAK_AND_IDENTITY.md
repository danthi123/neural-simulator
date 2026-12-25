# Lesion leak + --uu off-identity (2026-12-24)

## 1. The "zorbit" recall under hippocampus-off is NOT a hippocampus leak
- 'zorbit' = Brain.INQUIRY_LESSON ("My friend keeps a zorbit in her kitchen. / What's a zorbit?"), the declared birth
  scaffold (inquiry="auto", on at 1.5B, bar 12.4 nats). It is kept OUTSIDE hippocampus.episodes (Brain._inquiry_ep;
  brain.py ~1853). The `elif self.inquiry is not None and self._turn_tell(text) ...` branch of _speak_turn reinstates it when
  a heard TELLING is novel; it checks neither hippocampus.enabled nor the lesion. set_lesions(hippocampus_off) only sets
  hippocampus.enabled=False (no recall, no storing). The docstring says "Lesion = None" for this gate: by design.
- Same two probes (u_07_06, u_14_03, smalltalk tells with a novel word, e.g. "a row" at the dentist) fire the gate in ALL four
  arms (intact, consolidated-off, hippocampus-off, both-off). In the intact arm it is 1 of 8-9 recalled rows. So it is
  the curiosity gate, not a fetch of a lived fact.
- Standard (non-UU) probe rows: hippocampus-off and both-off have 0 non-empty 'recalled' in every row:
  pilot L-dev-04 s42 cp7/14: 0/16 per arm(16 rows) ; d1b L-dev-03 off/on, L-dev-04 off/on s42: 0/83, 0/83, 0/85, 0/85 per lesion arm
  (intact 75-85 recalled). The standard probes are questions; the inquiry branch needs a telling, so it cannot fire there.
  Past results (LL-R, A4 gate, D1/D2, d1b) are unaffected. Only UU turns (tellings) can hit it.
- Effect on UU: 'fetched' (runner read-out, report-only; not used by uu_score/uu_bundle/validate_uu) was True for those two
  turns in lesion arms. The judge sees replies only.
- FIX (eval harness only, brain defaults untouched): brain/eval/life_long.uu_rows now adds `inquiry_recall` and no longer counts
  the birth inquiry lesson as `fetched`. A default-OFF brain switch to silence the gate under hippocampus-off was NOT added: the
  gate is a separate declared mechanism and silencing it would change the lesion arms from what every past result used.
  Consequence to state in UU reports: the hippocampus-off UU arm still contains curiosity questions ("what's a X?") on
  novel-word tells; that is the unlesioned inquiry gate, not memory.

## 2. --uu off-identity on the real brain
0.1B cortex, CPU (tools/cpusim.sh), L-dev-04 --max-days 7 seed 42, arms default (4), with vs without --uu auto.
Outputs _scratch_uu/identity/{off,on}.json (git-ignored).
- Compared whole JSON minus: timing, host, provenance, uu_file, cp[*].uu, per-arm seconds. Result: identical headline
  (LL-R/LL-E/gate/curve/inlife), identical standard rows (all 4 arms), lived rows, nights. Only differences: per-night
  `live_seconds` (wall clock) and one extra `notes` entry listing UU turns that stored a dropped episode (UU-only).
- Limits: at 0.1B inquiry is OFF (no bar row) so the inquiry branch was not exercised; LL-R is 0/0 at day 7 (no R probes
  due), so the headline equality is weak, the row-level equality (arm rows incl. recalled/brain text) is the real check.
  Only 2 standard rows per arm (+3 in-life rows) exist by day 7, so the row check is also thin. A 1.5B GPU run (inquiry on, --max-days 14) was not queued; recommended before the UU test runs.

## 1.5B GPU identity (12-24 22:58, main session)
L-dev-04 s42 --max-days 14, same HEAD, --uu auto vs without (`_scratch_uu/identity/gpu_on|gpu_off.json`, dant123-wk 3090).
diff_identity.py: headline, nights, inlife_rows, schedule, checkpoints, both checkpoints' questions and all four arms' rows
IDENTICAL. The only differences: 99 lived-row `recall_choice_ms` wall-clock timings, and the ON-only notes listing UU turns
that stored a dropped episode. Verdict: --uu is behaviour-identical when off (timing fields excluded) at 1.5B with the inquiry gate on.
