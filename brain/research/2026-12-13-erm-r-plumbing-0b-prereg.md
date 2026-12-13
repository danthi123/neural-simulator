# R-gate (erm_r) Step 0b as plumbing: decision under owner delegation + registered bars (12-13, BEFORE any data)

## Decision (Claude, under owner delegation 12-13)
Owner, 12-13 (verbatim): "any pending decisions or input that's needed from me, follow your best judgement with the mindset of
progressing towards achieving the primary project goals."
1. **Slot ruling.** A wake-side expression gate does NOT take a second blurting slot. The 12-08 carve-out is about sleep-side
   levers that change what is stored; a wake-side gain on the slept adapters changes no voice, speaker, frame, store or sleep.
   This applies only to gates whose inputs are cortex scalars (no person/role/owner/source label). DLS (B2) stays barred,
   because it changes sleep.
2. **R-ONLY question, answered yes.** ERM Step 0a (`2026-12-11-next-arc-design-round.md` section 11) gave erm_r P vs U 0.853
   (CI-lo 0.815) and median g_r on P 0.951. Those meet the R-ONLY-OBSERVATION bars, although the ladder did not formally
   trigger (K1 did not fire). The weekly's blurts are on uncued requests; session 2 has no user statements. So an R-only
   graded gate is run through Step 0b **as plumbing**: it is a known technique (KILL-A family, input-gated adapters) and
   carries no novelty claim. It is a candidate for a default flip only because it would fix the biggest visible weekly
   defect. Statements (T) are not fixed: there g_r stays high, the same as today.

## Mechanism (unchanged from section 4, R term only)
g = F_R(R), where R = `cue_response` of the heard turn from the birth base and F_R is the length-matched CDF over 128 dreamed
"User:" turns. For a turn longer than the largest L with >= 64 dreams, use the CDF at that largest L (declared; R grows with L,
so g errs toward open, i.e. today's behaviour). g multiplies every slept low-rank term for this turn's read and reply only.
Commit and sleep run at full gain. Switch `Brain(expression_mode=None|"erm"|"erm_r"|"erm_e"|"damp:<g>"|"shuf")`, default None,
byte-identical when None (tests 1-5 of section 6).

## Step 0b (registered; homes s200-205, then s206-211 if not KILL)
Arms: erm_r; shuf (erm_r gains permuted across the conversation's turns, own seeded generator); damp:0.25 / 0.5 / 0.75; a
lift-matched damp (constant g with the same mean per-reply slept logit lift as erm_r on that home, grid 0.05). INTACT and A0 come
from the banked rows.
Controls (VOID if any fails): damp:1.0 reproduces banked INTACT replies on >= 18/20 rows per home; damp:0.0 reproduces banked A0
replies on >= 18/20 rows per home.
K = (content - A0) / (INTACT - A0). Content by `life.mark_item`; intrusions by the runner flag plus the CEX frozen matcher; fox
told name; told fact in the feelings reply.

| outcome | condition (6 homes; 12-home margins in brackets), erm_r is the tested arm |
|---|---|
| PASS-0b (all) | open/greet intrusions <= 0.30 x INTACT · fox told name on <= 1/6 homes (<= 2/12) · K >= 0.88 · (content - intrusions) erm_r >= best frontier point + 3 (+6) and >= shuf + 3 (+6) · new empty replies <= 1 · invented answers on "never" rows <= INTACT + 1 |
| KILL-0b (any) | intrusions > 0.60 x INTACT · K < 0.75 · erm_r within 1 (2) of the best frontier point on content - intrusions (dose only) · shuf within 1 (2) of erm_r |
| between | run s206-211 and apply the 12-home margins; nothing else changes |

PASS-0b leads to Step 1 (weekly seeds 7-24, bars in section 9 of the design doc with erm -> erm_r), then Step 2 (six-seed confirm
under land-result) and the flip. Honest prior: PASS-0b about 35% (expected-fail list section 8: items 4, 5, 6 and 8 apply unchanged).
