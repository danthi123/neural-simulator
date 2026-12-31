# DR bars: mixed dream night (MX `rebuild_mix`; conditional MX-m `rebuild_mix_mask`). Written 2026-12-31, BEFORE any data.

Design: `DR_DESIGN.md`. EXPLORE, seed 42 only, one 3090. Not a generalization claim: a CANDIDATE goes to six seeds (42/43/44/100/101/102).
Every bar below is equal to or tighter than the `DEDUP_BARS.md` bar it overlaps. No bar moves after data. A change is a dated amendment in
`AMENDMENTS.md`, written before the number it touches is read.

## Runs
- L-dev-03/04/05, 14 days, with the same flags as the DD lines (`queue_lines_dd.sh`). Only the mode changes:
  `--dream-nights rebuild_mix --uu auto --brain-kw '{"reader_path": "brain_data/_tu_reader2_g1l15_s42"}' --night-log
  --keep-cp-copies --arms intact,hippocampus-off,consolidated-off,both-off`.
- Weekly MX-W: `brain/eval/weekly.py --shared-sleep --seed 42 --reader-path ... --dream-nights rebuild_mix`.
- S0 (`s0_distill.py`): only when the 3090 is idle; report only.
- References, all existing, nothing re-run: DD (`res_dd/`), DV (`res/`), D (`_scratch_tu/res_d3b/`).
- Measures use the existing scripts unchanged: `dn2_table.py` (identical share), `dr_diag.py` / `dr/` (LL-R winner split),
  `_scratch_tu/v2_weekly_check.py` (weekly), `uu_score` via the `dd_v5.py` path (broken, V1-V5).

## Bundle for B
- One new blind bundle, judged with the same judge workflow and spec as the dd bundle (`dd_judge_wf.js`, `_scratch_uu/SPEC.md`). It
  holds MX intact / hippocampus-off / consolidated-off / both-off, plus the existing DD and D intact and hippocampus-off replies,
  re-included and shuffled.
- The both-off arm is written under the unprefixed name `both-off`, so V5 runs in the scorer without a derived key.
- Thresholds are computed from THIS bundle's D and DD numbers. The DD/D re-judge agreement with the dd bundle is reported only.

## Bars
| # | bar | reference (DD / D, seed 42) |
|---|---|---|
| M1 | engagement: every night record (3 lives + both weekly nights) carries `mix` with mode `rebuild_mix`, `steps_with_replay` = train steps, `n_episodes` > 0; awake bank reads 0 | n/a |
| M2 | kept-bank identical share = 0 on every night (dedup kept); teacher raw share REPORTED | DD .000 |
| G2 | hippocampus-off identical-reply share <= .15 on EACH life (dn2_table measure), = DEDUP_BARS G2 | DD .033/.000/.000; D .033/.100/.100 |
| W | weekly MX-W: identity 4/4, recall >= 7/8, cross-bindings 0, first-person claims 0, AND invented values 0 (a recall reply giving the asked slot a value never told and not a name of the user or the brain, e.g. "Emma"; listed one by one) | DD 3/4, 5/8, 2, 0, 1; D 4/4, 8/8, 0, 0, 0 |
| L | LL-R cp14 intact sum over the 3 lives >= 10 (= D - 1), = DEDUP_BARS L | DD 7, DV 8, D 11 |
| B-a | broken intact <= D-i - .15 AND <= (D-i + DD-i) / 2 (keeps at least half of DD's cut); paired MX-i - D-i 95% CI upper < 0 | dd bundle: D .451, DD .056 -> <= .254 |
| B-h | broken hippocampus-off <= D-h - .30 AND <= (D-h + DD-h) / 2; paired MX-h - D-h 95% CI upper < 0 | dd bundle: D .775, DD .070 -> <= .423 |
| B-v | the scorer prints HEADLINE DEFINED on this bundle (V1-V5 and S pass). If not, B = NOT-RUN and counts as not passed | dd: defined via `dd_v5.py` |
| M3 | mechanism (needed for CANDIDATE only): LL-R intact - consolidated-off >= +2 (sum) AND wrong-winner intact passes >= 2 of the wrong-winner items | DD -1, 0/14; D +7, 4/14 |

Broken = the judge flag on uu + control items, n about 71 per arm. The 95% CI is the wider of probe-level and life-clustered (as `dd_v5.py`).

## Report only (no bar)
- LL-R per life and cp7.
- The winner split: R/V passes of 10 and W/0 passes of 14, plus per-item D/DD/MX tables (the `DR_DIAG.md` format), the overrides at
  gain 0.5, and the hippocampus-off and consolidated-off sums.
- Weekly sister item: winner, gain, B* draft and flips (falsifier F4).
- Judged UU, cued twin, intrusions, invention and stale. S0 Q / ID / dNLL.
- Adapter norm per night, cap fires, and night seconds.
- `mix` record: replay CE first/last, top drawn episodes, and for MX-m the eligible and masked shares.
- Hippocampus-off parrot count by the `dr/labels.py` reading (one reader, unblinded; diagnostic).

## Verdict labels (per arm; literal)
- **VOID**: M1 fails, or a life, the weekly or the bundle is missing. This is plumbing, not a verdict: fix and rerun.
- **CANDIDATE**: M1, M2, G2, W, L, B-a, B-h, B-v and M3 all pass. Next is the six-seed step, with F1-nightly (rebuild + episode replay,
  no dreams) added as the control arm before any claim that the dreams contribute.
- **PARTIAL**: M1 and M2 hold, L or W passes, and the result is not a CANDIDATE.
- **NULL**: M1 holds and both L and W fail (whatever G2 / B do), or M2 fails. This is a verdict on this method (one-night rebuilt
  episode replay beside dream distillation), not on the capability.
`rebuild_mix` stays default OFF under every label.

## Trigger for the second arm (MX-m, `rebuild_mix_mask`; same runs, same bars, same labels)
MX-m is queued only if MX is PARTIAL with L passing and at least one of B-a / B-h / G2 failing (falsifier F2). It is judged in its own
bundle, built the same way. It is not run otherwise. If MX is NULL by F1 (LL-R intact <= 8 and wrong-winner passes <= 1), the next step
is an accumulated replay adapter, not MX-m.

## Caveats fixed in advance
- One seed, 3 lives (3 clusters), 14 days. LL-R differences of 1-4 items sit near the noise (D vs DD p about .22).
- The judged DD/D rows are re-judged in the new bundle. Thresholds come from that bundle, so a judge drift moves the references with MX.
- The weekly is one transcript per arm.
- Nothing longer than 14 days is tested. Accumulated-dose effects past cp14 are unknown.
- GPU about 4.5 h for MX (above the ~3.5 h asked); MX-m, if triggered, the same again.
