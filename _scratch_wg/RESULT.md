# WG result: Stage 0 label NULL (2026-12-31)

Bars: `WG_BARS.md` (sha 4768e7feb, unchanged). Printout: `s0/bars.out`. Scripts: `wg_offline.py`, `wg_bars.py`.
CPU only, row cache only (`WG_CACHE_ONLY=1`, uncached reads 0), no model weights, nothing queued, nothing built.
Stage 0 is in-sample. No held-out life was run or scored.

| bar | result | numbers |
|---|---|---|
| S0-0 parity | PASS | prod == rows.json 406/406; rbench prod .958 / 45 of 48 / .035 / 0, equal to rbench_score.json on 8/8 trunks |
| S0-1 good rows >= 186 | PASS | ERG 189 of 406, production 166 (+41 / -18) |
| S0-2 unique-probe net >= +5.0, each life >= 0 | **FAIL** | net +2.00 over 94 probes (7 up, 4 down); L-dev-03 -0.50, L-dev-04 +2.50, L-dev-05 0.00 |
| S0-3 superseded <= 9, update-last >= 7 | PASS | 8 (production 8); 12 of 82 (production 7) |
| S0-4 rbench | PASS | TOP1 .975, U-NEW 45/48, SIB-ERR .035, OLD-ERR 0 |
| S0-5 mechanism | **FAIL** on (b) | (a) production's wrong pick kept on 9/60 (15%, pass); (b) production's good pick kept on 7 of 25 argmax breaks (bar >= 10) |
| S0-6 abstention identical | PASS | 0/406 rows, 0/184 rbench cues |

**Label: NULL.** Per the bars, nothing is queued and nothing is built. A verdict on this method (recency gated by
encoding-time reactivation edges), not on the capability.

## Reading (report only; not bars)
- **F2 is the falsifier that fired.** Edges exist (2596 of 3245 lived episodes, 27 stores; counts are per store, so the
  same episode recurs) but rarely link inside rule D's near set: an edge into b on 36 of 405 fired rows, so ERG equals
  plain argmax on 369 of 405. The guard rescues 7 of argmax's 25 breaks. F1 did not fire.
- **The +23 rows are few probes.** 41 fix rows are 9 distinct (probe, winner pair) cases; 18 break rows are 4 cases
  (p_d03 Odhran's position x10, p_r15 bin-day noise x5, p_p27 lizard x2, p_p51 depot boss x1). The unique-probe bar is
  what kept the row count from reading as a gain.
- ERG vs the reference columns on good rows: prod 166, ERG 189, kap0.25 192, argmax 201, RGR 204 (RGR superseded 13,
  so it fails the superseded guard here too). Unlike argmax and kap0.25, ERG does not lose restated updates on rbench.
  RGR's rbench column (1.0 / 48 / 0 / 0) is WN's and does not change WN's NULL.
- Not independently re-checked by a fresh-context skeptic (negative result, nothing flipped).

## Untouched
The `_REQUEST` prefix storage bug (`WG_DESIGN.md` section 7) is still a separate item. Held-out lives L-dev-01/02 and
L-test-01..06 are still unlived and unread. `HANDOFF.md` was not edited by this step.

## Skeptic (fresh context, sonnet): label UPHELD, readings NARROWED
- Rerun byte-identical; ERG winner recomputed independently, 0 mismatches. Bars 4768e7feb committed before the scorer ran.
- The +23 good rows are inflated: 10 of the 41 fixes are `p_u02`, scored T on the key "chemist" without giving the area. The 406 rows
  are heavily duplicated across seeds (winners are identical across seeds); on 126 distinct (life, checkpoint, question) rows:
  production 48, ERG 51, kap0.25 55, RGR 56, argmax 58. The real in-sample ERG gain is about +3, including the artifact.
- Against plain argmax ERG is a net loss (189 vs 201): its edges rescue 7 rows but undo 19 good argmax picks, mostly newer
  sibling turns linked by an edge. The encoding-reactivation edges are both too sparse AND often not updates.
- Parity "406/406" is against WN's replay; against the life run records it is 400/406.
- Lenses: (a) engagement recorded (135 rows moved, 36 chain paths); (b) abstention sets identical, reply-level answer rate
  UNDEFINED (no replies generated; not a default-on candidate); (c) where_ran unknown=3, local CPU run from the git-ignored row cache.
- Lever count on the winner wall: 2 methods NULL (RGR, ERG). The record gate fires before a third.
