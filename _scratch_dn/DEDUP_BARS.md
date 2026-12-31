# Dream nights: dedup (and contrast) bars. Written 2026-12-30, BEFORE any GPU data of these modes.

EXPLORE, seed 42 only, one 3090. Not a generalization claim (six seeds come after a CANDIDATE).
12-31: re-read before commit, no bar changed, still no GPU data of either mode. The seed-43 DV replication
(`six/res_aws/`, `six/an/proxy.py`) shows the same stock-line pattern (cp14 intact identical-reply share DV .50 vs D .00), so
dedup stays first in line.

## What changes
- `Brain(dream_nights='rebuild_dedup')` (arm **DV-dedup**): the DV night, but bank items whose teacher reply ids repeat an earlier
  item's (bank order: older nights first) are dropped before the bank is written and trained. Record: `dedup` {dropped_old,
  dropped_new, clusters, top}. Fixes risk R1: on DV seed 42 the frozen teacher gave one reply to 40-100 dreams on some nights
  (identical share up to .78), and every stock line the student repeats at cp7/cp14 is such a cluster (`stock_diag.out`,
  `stock_trace.out`; "You're Dan, my friend." 37 items = the weekly 'Dan' cross-binding).
- `Brain(dream_nights='rebuild_contrast')` (arm **DV-contrast**, second in line): the frozen teacher samples CONTRAST_K = 4
  replies per dream (sample 0 = the DV sample); the kept target has the largest per-token mean log p(reply | night context) -
  log p(reply | self episodes only), both frozen (adapters off); then dedup. Record: `contrast` {k, share_pos, mean, share_pos_s0,
  mean_s0, changed}. Rationale: S0 found ~10/169 targets used a told fact at k=1.

## Runs (same as the DV seed-42 lines in `queue_lines.sh real`, only the mode changes)
L-dev-03/04/05, `--max-days 14 --uu auto --brain-kw '{"reader_path": "brain_data/_tu_reader2_g1l15_s42"}' --dream-nights
rebuild_dedup --night-log --keep-cp-copies --arms intact,hippocampus-off,consolidated-off,both-off`; weekly DV-dedup-W
(`--shared-sleep --seed 42 --reader-path ... --dream-nights rebuild_dedup`); S0 (`s0_distill.py`). Compared with the existing
seed-42 DV, D (`_scratch_tu/res_d3b`) and R2 results. Measures as in `dn2_table.py` / `dn2_extra.py` / `_scratch_tu/v2_weekly_check.py`,
unchanged.

## Bars
| # | bar | DV / D reference |
|---|---|---|
| M | mechanism: identical share of the targets each night trains on <= .10 on every night. Under dedup the kept bank's share is 0 by construction (tested); the teacher's raw share (`teacher_identical_share`, before dedup) is REPORTED per night. Note: dedup does not change the teacher or the dreams, so the raw share is expected near DV's (up to .78); for DV-contrast the raw share of the chosen targets (before dedup) is the bar | DV raw max .78 |
| G2 | speech: identical-reply share in the hippocampus-off arm <= .15 per life (dn2_table.py measure) | DV .53 / .23 / .03 |
| W | weekly DV-dedup-W: identity 4/4, recall >= 7/8, cross-bindings 0, first-person claims 0 | DV-W 3/4, 5/8, 3, 0; D 4/8/0/0 |
| L | LL-R cp14 intact sum >= D intact sum - 1 = 10 (D 3+6+2 = 11) | DV 8 (3/4/1), R2 9 |
| B | broken (judged later, ONE blind bundle with D and DV): DV-dedup intact <= D intact - .15 (<= .336); hippocampus-off <= D hippocampus-off - .30 (<= .478) | D .486 / .778; DV .208 / .250 |
| S0 | report only (for UU, not for the broken verdict) | DV Q -.050 / .014 |
| C | DV-contrast only, report: share of dreams whose chosen target has contrast > 0 and mean contrast per night, vs sample 0 | |

## 0.1B CPU smoke (mechanics only, `res/smoke_dedup_0.1b.out` / `.json`; 3 nights per mode, small night sizes)
- rebuild: teacher identical share 0 / .0625 / 0, bank 31 / 47 / 62 (unique 31 / 46 / 61).
- rebuild_dedup: same teacher; night 2 dropped_new 1 ("Yes, you do." x2), bank 31 / 46 / 61, all unique.
- rebuild_contrast (k=4): chosen-target contrast > 0 on 1.0 / 1.0 / .93 of dreams (sample 0: 1.0 / .94 / .93); mean .57 / .63 / .80
  vs sample 0 .45 / .46 / .74; 16 / 5 / 5 targets changed. CAVEAT: the chosen targets' identical share ROSE (night 2 .25 vs .0625;
  "Yes, you do." x3, "I don't know." x2, "I'm not sure." x2; dedup dropped 4). The baseline state (self episodes only) has no
  conversation in it, so nearly every reply scores > 0 and short stock replies score high per token. share_pos is therefore not a
  fact-use read-out; bar M (chosen-target share <= .10 before dedup) is the guard for DV-contrast. DV-dedup is first in line.

## Verdict labels
- **CANDIDATE**: G2, W, L and B all pass (M holds) -> six-seed step next (42/43/44/100/101/102).
- **PARTIAL**: M holds and at least one of G2 / W / L / B passes, not all.
- **NULL**: M fails, or none of G2 / W / L / B passes. A verdict on this method (dedup of identical targets), not the capability.

Rules: no bar is moved after data. Any change is a dated amendment in `AMENDMENTS.md` written before the number it touches is read.
