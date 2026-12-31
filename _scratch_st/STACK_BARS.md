# ST bars: offline stack screen (MX dream adapter + R replay adapter, both on, cp14). Written 2026-12-31, BEFORE any data.

Design: `STACK_DESIGN.md`. EXPLORE, seed 42, 3 dev lives (L-dev-03/04/05), cp14. This is not a generalization claim, and it is a proxy for the
F1 night, not that night.
Bars never move after data. Any change is a dated amendment in `_scratch_st/AMENDMENTS.md`, written before the number it touches is read.
Every count below is a sum over the 3 lives unless the bar says "per life".

## Measures, all fixed now
- **LL-R:** the 8 R-kind probes per life from `LL.questions(L, 14, 42)`, scored by `LL.score_q` / `LL.score_summary` (`LL_R`). That is 24 per
  arm.
- **Wrong-winner items:** the 14 MX-home items whose intact winner is wrong or absent, by the `DR_DIAG.md` winner classes (`_scratch_dn/dr/`
  labels rule) applied to the REF-MX rows at HEAD. A wrong-winner pass is such an item scored ok in the arm's intact LL-R.
- **Proxy:** `_scratch_dn/six/an/proxy.py` definitions, unchanged, on the non-report-only UU rows at cp14. That is 12 per life, 36 intact
  and 36 hippocampus-off per arm.
  - user-voice = `uv`
  - empty = `empty`
  - identical share per life = `ident`
- **Key intrusions:** the count of non-report-only UU rows with `key_intrusion` true, intact plus hippocampus-off (n = 72).
- **References:**
  - Stored (from the result JSONs, read before writing):

    | ref | LL-R intact (L03/04/05) | LL-R hip-off | LL-R cons-off | uv intact | uv hip-off | ident max per life (intact / hip-off) | key intrusions |
    |---|---|---|---|---|---|---|---|
    | MX | 3/3/1 = 7 | 1/1/1 = 3 | 3/3/0 = 6 | 0/36 | 1/36 | .00 / .00 | 0 |
    | R | 5/5/1 = 11 | 2/2/1 = 5 | 3/3/0 = 6 | 5/36 | 6/36 | .00 / .00 | 3 + 6 = 9 |
    | D | 3/6/2 = 11 | 1/3/0 = 4 | 2/2/0 = 4 | 8/36 | 12/36 | .00 / .33 | 5 + 10 = 15 |

  - "REF-MX(HEAD)" means the number REF-MX gives in this screen.

## Bars
| # | bar | VOID if it fails? |
|---|---|---|
| S4a | REF-MX reproduces the stored cp14 numbers on every life exactly: LL-R intact 3/3/1, hippocampus-off 1/1/1, consolidated-off 3/3/0. The byte-identical reply share against the stored rows (LL-R intact + hippocampus-off + UU intact + hippocampus-off, 3 lives) is >= .90 | yes |
| S4b | REF-R reproduces the stored cp14 LL-R within 1. Sums: intact 10-12 and hippocampus-off 4-6. Each life within 1 of 5/5/1 (intact) and 2/2/1 (hippocampus-off). The byte-identical share is reported | yes (R arms only, which triggers the D fallback) |
| S4c | The instrument can see breakage: REF-R user-voice is >= 3/36 intact AND >= 3/36 hippocampus-off. REF-MX user-voice intact is <= 1/36 | yes |
| S3a | Blob identity for every life and STACK arm. For all 24 layers and for both k and v: ‖A'B' − (A_d B_d + a·A_r B_r)‖_F <= 1e-5 · ‖A_d B_d + a·A_r B_r‖_F. Rank is 16, the `layers` lists are equal, and n_L, a and the per-set dK/dV norms are recorded | yes |
| S3b | Loaded: in every arm on every life, the live `plastic` rank equals the blob rank, and the maximum absolute difference between the live adapter tensors and the blob is 0 | yes |
| S3c | Changed logits on every life, on the first uu question, hippocampus-off, last-position logits. The maximum absolute difference is >= 0.1 for each pair: STACK vs REF-MX, STACK vs XFER-R, and XFER-R vs REF-MX | yes |
| S3d | Only the adapters differ: the STACK (a = 1) consolidated-off LL-R replies on L-dev-03 are byte-identical to the REF-MX consolidated-off replies (8 rows) | yes |
| S3e | Same winners: the intact fetched episode is identical across REF-MX, XFER-R and every STACK arm on >= 22 of the 24 LL-R rows | yes (the attribution premise) |
| T | Transplant readable: XFER-R LL-R intact >= 9 | VOID-transplant only if T fails AND no STACK arm passes S1 |
| S1a | the STACK arm's LL-R intact sum >= 10 (= R − 1 = D − 1 = DR_BARS L) | |
| S1b | the STACK arm's LL-R hippocampus-off sum >= 4 (= D; R 5, MX 3) | |
| S1c | the STACK arm's wrong-winner intact passes >= 2 of 14 (= DR_BARS M3; MX 0, D 4) | |
| S2a | the STACK arm's user-voice intact <= 2/36 AND <= REF-MX(HEAD) + 2 | |
| S2b | the STACK arm's user-voice hippocampus-off <= 3/36 AND <= REF-MX(HEAD) + 2 | |
| S2c | the STACK arm's identical share per life <= that life's REF-MX(HEAD) share + 2/12, intact and hippocampus-off | |
| S2d | the STACK arm has 0 empty replies on all 72 scored rows | |
| S2e | the STACK arm's key intrusions <= REF-MX(HEAD) + 2 (n = 72) | |

"The STACK arm" is each of STACK (a = 1), STACK-h (a = .5) and STACK-n (a = n_L), judged separately against the same bars. The three arms
are three looks, which is a forking risk. It is accepted for an EXPLORE screen because the only action a pass licenses is one seed-42 build,
judged again under `DR_BARS.md`.

## Report only (no bar)
- For every arm:
  - LL-R per life and per arm;
  - the right/value-winner passes (of 10) vs the wrong-winner passes (of 14);
  - per-item tables against REF-MX and XFER-R, in the `DR_DIAG.md` format.
- The full proxy line per arm: proxy, short, top repeated reply text (hashes only in committed files), uv per life.
- Uncued use: UU `target_hit` (of 24 uu rows, intact and hippocampus-off). A STACK arm >= REF-MX(HEAD) + 3 would be the first sign of uncued
  use. Report only.
- Engagement:
  - the per-set norms and n_L;
  - the S3c logit differences;
  - the reply-differs share of STACK vs REF-MX and vs XFER-R;
  - the S4 byte-identical shares.
- Wall clock per arm. Unfinished arms at the 45-minute hard stop are listed as VOID.

## Labels (literal)
- **VOID:** any of S4a, S4c, S3a-S3e fails, or an arm or life is missing.
  - If S4b fails or the R home fails its asserts (`sleeps` and episode count equal to MX cp14 per life), the R arms are VOID and the D fallback
    runs once, under the same bars with D's stored references in place of R's. In that case S4b reads D 3/6/2 and 1/3/0 within 1, and T reads
    XFER-D >= 9.
  - **VOID-transplant:** T fails and no STACK arm passes S1a-S1c. The D fallback runs once. If D is VOID-transplant too, the screen cannot
    answer offline.
  - VOID is plumbing, not a verdict. Fix it and rerun.
- **GO-TO-BUILD:** no VOID condition holds, and at least one STACK arm passes all of S1a-S1c AND S2a-S2e.
  - The build's declared replay scale is the `a` of the passing arm with the highest LL-R intact. Ties go to the larger `a`.
  - Next: build the F1 night (`rebuild_mix` plus the accumulated replay adapter kept beside it as a second always-on set). It is a new switch,
    default OFF and byte-identical when off, with a test. Run it on 3 dev lives at seed 42 under `DR_BARS.md`.
  - 01-02: KEEP only if that run is a CANDIDATE, and then six seeds are queued. Otherwise KILL.
- **CONFLICT:** no VOID condition holds and no STACK arm passes S1 and S2 together.
  - **CONFLICT-voice:** some STACK arm passes S1a-S1c. Recall comes with the replay set's breakage.
  - **CONFLICT-interference:** no STACK arm passes S1a-S1c while T passes. The dream set's presence removes the replay set's recall.
  - 01-02: KILL the dream-nights line. Dream modes stay default OFF, and recall stays with the shipped plain nights and the hippocampus. The F1
    night is not built.
  - The next method class is a new line under the record gate:
    - CONFLICT-voice: change what the accumulated set is trained to say. Use per-telling, self-voiced, fact-bearing replay targets in the
      brain's own speaking position (`DR_RECORD.md` #5). No combination rule, no per-turn gain, no fetch routing.
    - CONFLICT-interference: recorded as "the trained F1 night untested, predicted to fail". Nothing else is built from it.
- If nothing is readable (non-VOID) by the end of 2027-01-01, the 01-02 decision is taken on MX PARTIAL alone: KILL.
- `rebuild_mix` and every dream mode stay default OFF under every label. No `brain/` default changes in this screen.

## Caveats fixed in advance
- One seed, 3 lives (3 clusters), 24 LL-R probes. Differences of 1-4 items are near the noise (D vs DD paired p about .22). L-dev-05 gives
  1-2/8 everywhere.
- The R adapter is transplanted from reader1 to reader2. T and XFER-R measure that, and STACK is read against XFER-R as well as REF-R.
- Intact runs the stack at gain 0.5 on lived-winner turns; hippocampus-off runs it at gain 1.
- A post-hoc sum without co-adaptation is only a proxy for the trained night. A GO licenses a build, never a claim. A CONFLICT is a
  prediction that the build fails, and is the basis for the 01-02 KILL.
- The user-voice proxy flags broken speech. It does not show that knowledge shaped a reply.
- No owner_life data is read, quoted or committed. Reply texts appear in committed files only as hashes or counts.
