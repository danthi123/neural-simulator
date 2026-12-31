# WG bars: encoding-reactivation guard (ERG) on held-out lives. Written 2026-12-31, BEFORE any held-out or ERG data.

Design: `WG_DESIGN.md`. No bar moves after data. Any change is a dated amendment in this file, written before the number
it touches is read. The switch (`Brain(recall_reactivation_guard)`) does not exist yet; it stays default OFF under every
label here. kap 0.25 and plain argmax are reference columns only (they already fail the rbench update bar:
`_scratch_wn/off/rbench.json`, U-NEW 24/48).

Definitions (as WN_DIAG / WN_BARS, unchanged):
- good row = the winner is a stored telling of the probed fact that holds the value, the last telling, or another stored
  turn that states it (kinds R / T / V, `classify.py` `kind()` on the life's own ledger).
- superseded pick = a winner of kind OLD. update row = a probe of type `update`; update-last = an update row whose
  winner is the last telling (kind R).
- unique probe = (life script, qid); its score = mean of good over its rows (cp7 and cp14). up = ERG score > production
  score; down = the reverse. net = sum over probes of (ERG - production).
- production = rule D as shipped (`recall_choice.decide`, Z0 2.0, KAP 1.0), recomputed by the replay.
- abstention set = the rows where production abstains (z < Z0). ERG acts only on fired rows, so the sets must be equal.

## Stage 0: dev, in-sample, CPU, cache only (the gate for any GPU spend)
| # | bar | today (production) |
|---|---|---|
| S0-0 | parity: prod column = `_scratch_wn/rows.json` variants.prod on 406/406 rows; rbench prod reproduces TOP1 .958 / U-NEW 45/48 / SIB-ERR .035 / OLD-ERR 0; zero uncached reads (`WG_CACHE_ONLY=1`, the reader never loads) | - |
| S0-1 | good rows >= 186 of 406 | 166 |
| S0-2 | unique-probe net >= +5.0 over the 94 probes, AND net >= 0 on each of L-dev-03/04/05, AND > 0 on at least 2 | 0 |
| S0-3 | superseded picks <= 9 AND update-last >= 7 | 8 / 7 |
| S0-4 | rbench (8 trunks, pooled): TOP1 >= .938 (prod - .02), U-NEW >= 44/48, SIB-ERR <= .055 (prod + .02), OLD-ERR <= 1 | .958 / 45 / .035 / 0 |
| S0-5 | mechanism: (a) of the 60 class-(b) rows whose right telling is rank 1, ERG keeps production's wrong pick on < 50% (F1: edges are entity links, ERG collapses to rule D); AND (b) of the 25 rows plain argmax breaks, ERG keeps production's good pick on >= 10 (F2: no edges, ERG collapses to argmax) | - |
| S0-6 | abstention set identical to production on all 406 rows and all rbench cues | - |

Stage 0 label (literal):
- **VOID**: S0-0 or S0-6 fails. Fix the replay; nothing else is read.
- **PASS-TO-HELD-OUT**: S0-1..S0-6 all pass. Queue the Stage H lives (`WG_DESIGN.md` section 4.2).
- **NULL**: any of S0-1..S0-5 fails. Nothing is queued, nothing is built. A verdict on this method (recency gated by
  encoding-time reactivation edges), not on the capability. Name the failed bar and falsifier.

Report only: prod / ERG / argmax / kap0.25 / RGR columns side by side; fixes and breaks as distinct (probe, winner pair)
cases with verbatim texts; edge stats per store (lived episodes with an edge, edges into G, chain lengths); moved rows'
path; WN_DIAG's by-set table.

## Stage H: held-out life scripts (only after PASS-TO-HELD-OUT)
Lives: D (default stack, switch absent) intact arm, 14 days, cp7 and cp14: L-dev-01 s42, L-dev-02 s42 (H-a), then
L-test-01 s42, -02 s43, -03 s44, -04 s100, -05 s101, -06 s102 (H-b). 8 life scripts. All LL-R rows (`LL.LW.R_KINDS`) of
the intact arm at cp7 and cp14 are scored; none is dropped.

| # | bar | reference |
|---|---|---|
| H0 | parity: on every held-out life the replay's production winner equals the run record's `chosen` on >= 97% of LL-R rows (WN: 400/406) AND `n_cand` / `mu_rows` equal on 100%; all 8 lives complete with cp7 and cp14 rows; the L-test sha256 recorded before queueing matches the files read | - |
| H1 | PRIMARY, paired: over the unique probes of the 8 scripts, up - down >= 4 AND exact one-sided sign test on (up, down) p <= 0.05 AND per-script net >= 0 on >= 6 of 8 scripts | production, same rows |
| H2 | superseded guard: superseded picks (pooled rows) ERG <= production | production |
| H3 | update guard: update-last (pooled rows) ERG >= production | production |
| H4 | rbench no-regression: the Stage 0 S0-4 numbers (same bars; ERG on rbench is computed once, in Stage 0) | S0-4 |
| H5 | ranking only: the abstention set and the answer rate (fired rows / LL-R rows) are identical to production on every held-out row | production |

Early stop (pre-written): after H-a, if ERG's net is < 0 on both L-dev-01 and L-dev-02, the H-b lines are removed from
the queue unrun and the label is NULL.

Report only (no bar): the DR 24-item set (D s42 cp14, in-sample): good count ERG vs production (10), items gained and
lost listed with winner texts; plain argmax and kap0.25 columns on the held-out rows; per-script and per-cp tables;
class (a) rows (tellings never stored: `_REQUEST` prefix bug, identical in every column) counted separately; secondary
sets #3, #4, #7, #9 of `WG_DESIGN.md` section 3 (production vs argmax from the records; ERG where rows exist); the
right telling's rank on rows ERG gets wrong.

Final label (literal):
- **VOID**: Stage 0 VOID, or H0 or H5 fails, or a held-out life is missing. Plumbing: fix and rerun; nothing is read.
- **GO-TO-LIVE**: Stage 0 PASS-TO-HELD-OUT and H0-H5 all pass. Build the switch with its tests (`WG_DESIGN.md` section
  5), then run Stage L. Not a flip and not a generalization claim.
- **NULL**: H0 and H5 hold and any of H1-H4 fails (or the early stop fires). Nothing is built. A verdict on ERG, not
  on the capability.

## Stage L: live check (only after GO-TO-LIVE and the build's tests pass)
ON = the 6 L-test lives with `--brain-kw '{"recall_reactivation_guard": true}'`, same seeds, intact arm, 14 days, same
commit as an OFF arm (Stage H lives if the OFF smoke reproduces their day-1/2 replies exactly, else fresh OFF lives).
Weekly ON vs OFF on seeds 42 and 102.
| # | bar | reference |
|---|---|---|
| L0 | engagement: every fired choice record carries `erg`; >= 3 cp14 LL-R rows have moved True across the 6 lives; the live winner equals the offline ERG winner on >= 90% of rows (statistics-at-encoding vs probe-time difference) | - |
| L1 | cp14 winner-good (pooled over 6 lives) ON >= OFF + 3, and ON >= OFF on >= 5 of 6 lives | OFF |
| L2 | LL-R intact sum cp7 + cp14 (pooled) ON >= OFF + 2 | OFF |
| L3 | refusals / "don't know" replies on LL-R rows ON <= OFF + 1; invented values (asked slot given a never-told value) ON <= OFF, listed one by one | OFF |
| L4 | weekly: identity 4/4, recall >= OFF - 1, cross-bindings 0, first-person claims 0, on both seeds | OFF |
Stage L label: **CANDIDATE** (L0-L4 pass: write the six-seed flip prereg, `WG_DESIGN.md` section 5); **PARTIAL** (L0,
L1 pass, any of L2-L4 fails); **NULL** (L0 holds, L1 fails); **VOID** (L0 fails or a life is missing).

## Caveats fixed in advance
- Stage 0 is in-sample: the 406 rows and rbench are where the idea came from. Held-out evidence is Stage H only.
- Choice is seed-invariant given the store, so the 8 scripts (not seeds) are the independent units of H1. Rows within a
  script (cp7 and cp14, related probes) are not independent; the sign test is over unique probes.
- H1 needs at least 4 net probes and a significant sign test over about 60-90 held-out probes. With ERG near production
  on most rows the discordant count may be small; a small discordant count is NULL, not "underpowered pass".
- 14-day stores only (cp7/cp14); no claim for longer lives.
- Winner-good is not reply-good; Stage L reads replies.
- No label here is progress on uncued use.
