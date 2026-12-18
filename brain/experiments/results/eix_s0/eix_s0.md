# EIX Step 0 (usage-weighted token index vs today's recall), 2026-12-17

_report-only; cortex 1.5b; device cuda; seeds [42, 43]; data root /home/dant123/Projects/sim/_scratch/wt-mixday/brain_data; commit 055b609fa213bc8fcac823b0e5b81d632baac9f4_

**Verdict: STOP-EIX** (failed {'42/lw': ['E1', 'E3'], '42/uon': ['E1', 'E3'], '43/lw': ['E1', 'E3'], '43/uon': ['E1', 'E3']}); l* = 6

Rules: l*: argmax over LAYERS of S_w TOP1 at tau 0.8 on s42 (mean over its homes); ties -> lower; E1: TOP1_w >= 0.8; E2: SIB-ERR_w <= 0.1; E3: FALSE_w <= 0.25; E4: TOP1_w >= TOP1_u + 0.1 (the usage weight does the work); E5: TOP1_w >= TOP1_today + 0.2 (today = Hippocampus.recall as _speak_turn calls it); GO-EIX: E1-E5 at l*, tau 0.8, on every home of both seeds; else STOP-EIX (failed rules named); E4_ex (caveat, report-only): TOP1_w >= TOP1_u_ex + 0.1: E4 is mechanically easy (S_u ~1 for every episode through the shared prefix); read a GO as the weight's work only if E4_ex also holds

l* scores (s42 S_w TOP1 at tau 0.8, mean over homes): {"2": 0.59375, "4": 0.625, "6": 0.6875, "8": 0.53125}

Judged at l*: {"42": {"lw": {"top1_w": 0.6875, "top1_u": 0.0, "top1_h": 0.25, "sib_err": 0.0, "false": 0.3333333333333333}, "uon": {"top1_w": 0.6875, "top1_u": 0.0, "top1_h": 0.25, "sib_err": 0.0, "false": 0.3333333333333333}}, "43": {"lw": {"top1_w": 0.6875, "top1_u": 0.0, "top1_h": 0.25, "sib_err": 0.08333333333333333, "false": 0.8333333333333334}, "uon": {"top1_w": 0.6875, "top1_u": 0.0, "top1_h": 0.25, "sib_err": 0.08333333333333333, "false": 0.8333333333333334}}}

CAVEAT: E4 is mechanically easy; weighted vs u_ex gain = 42/lw 0.0625, 42/uon 0.0625, 43/lw 0.125, 43/uon 0.125 (E4_ex holds everywhere: False). A GO is read as the usage weight's work only if E4_ex holds. Without the self-count (w_loo, report-only): 42/lw TOP1 0.812 FALSE 0, 42/uon TOP1 0.812 FALSE 0, 43/lw TOP1 0.75 FALSE 0.5, 43/uon TOP1 0.75 FALSE 0.5

## Per home, adapters OFF (judged condition)

| seed | home | layer | tau | TOP1 w | TOP1 u | TOP1 u_ex | TOP1 top2 | TOP1 w_loo / FALSE w_loo | TOP1 today | dir / rew (w) | SIB-ERR w / u / today | FALSE w / u / today | UPD new>old w | TOP1 ON w | w entity med | w frame med | win tok = entity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | lw | 2 | 0.7 | 0.5 | 0 | 0.688 | 0.75 | 0.688 / 0 | 0.25 | 0.75 / 0.25 | 0.0833 / 0.667 / 0.0833 | 0.5 / 1 / 0.5 | 0.833 | 0.625 | 0.5 | 0.333 | 0.538 |
| 42 | lw | 2 | 0.8 | 0.562 | 0 | 0.688 | 0.562 | 0.75 / 0 | 0.25 | 0.875 / 0.25 | 0.0833 / 0.667 / 0.0833 | 0.667 / 1 / 0.5 | 0.833 | 0.688 | 0.5 | 0.5 | 0.538 |
| 42 | lw | 2 | 0.9 | 0.375 | 0 | 0.688 | 0.5 | 0.688 / 0 | 0.25 | 0.75 / 0 | 0 / 0.667 / 0.0833 | 0.667 / 1 / 0.5 | 0.667 | 0.5 | 0.5 | 0.5 | 0.231 |
| 42 | lw | 4 | 0.7 | 0.625 | 0 | 0.625 | 0.75 | 0.75 / 0 | 0.25 | 0.875 / 0.375 | 0.0833 / 0.5 / 0.0833 | 0.5 / 1 / 0.5 | 1 | 0.625 | 0.5 | 0.333 | 0.615 |
| 42 | lw | 4 | 0.8 | 0.625 | 0 | 0.625 | 0.688 | 0.812 / 0 | 0.25 | 0.875 / 0.375 | 0 / 0.5 / 0.0833 | 0.5 / 1 / 0.5 | 0.833 | 0.688 | 0.5 | 0.417 | 0.538 |
| 42 | lw | 4 | 0.9 | 0.625 | 0 | 0.625 | 0.562 | 0.812 / 0 | 0.25 | 1 / 0.25 | 0 / 0.5 / 0.0833 | 0.833 / 1 / 0.5 | 0.833 | 0.75 | 0.5 | 0.5 | 0.385 |
| 42 | lw | 6 | 0.7 | 0.688 | 0 | 0.625 | 0.812 | 0.75 / 0.167 | 0.25 | 0.875 / 0.5 | 0.0833 / 0.25 / 0.0833 | 0.167 / 0.667 / 0.5 | 0.833 | 0.875 | 0.333 | 0.333 | 0.462 |
| 42 | lw | 6 | 0.8 | 0.688 | 0 | 0.625 | 0.688 | 0.812 / 0 | 0.25 | 0.875 / 0.5 | 0 / 0.25 / 0.0833 | 0.333 / 0.667 / 0.5 | 0.667 | 0.875 | 0.5 | 0.5 | 0.462 |
| 42 | lw | 6 | 0.9 | 0.562 | 0 | 0.625 | 0.625 | 0.75 / 0 | 0.25 | 0.875 / 0.25 | 0 / 0.25 / 0.0833 | 0.667 / 0.667 / 0.5 | 0.5 | 0 | 0.5 | 0.5 | 0.308 |
| 42 | lw | 8 | 0.7 | 0.5 | 0 | 0.625 | 0.375 | 0.562 / 0.167 | 0.25 | 0.75 / 0.25 | 0 / 0.25 / 0.0833 | 0.333 / 1 / 0.5 | 0.333 | 0.688 | 0.25 | 0.5 | 0.308 |
| 42 | lw | 8 | 0.8 | 0.562 | 0 | 0.625 | 0.562 | 0.75 / 0.167 | 0.25 | 0.75 / 0.375 | 0 / 0.25 / 0.0833 | 0.333 / 1 / 0.5 | 0.5 | 0 | 0.5 | 0.5 | 0.308 |
| 42 | lw | 8 | 0.9 | 0.625 | 0 | 0.625 | 0.625 | 0.688 / 0 | 0.25 | 0.75 / 0.5 | 0 / 0.25 / 0.0833 | 0.5 / 1 / 0.5 | 0.333 | 0 | 0.5 | 0.5 | 0.308 |
| 42 | uon | 2 | 0.7 | 0.562 | 0 | 0.688 | 0.688 | 0.688 / 0 | 0.25 | 0.875 / 0.25 | 0 / 0.25 / 0.0833 | 0.5 / 0.667 / 0.667 | 0.833 | 0.562 | 0.5 | 0.333 | 0.615 |
| 42 | uon | 2 | 0.8 | 0.625 | 0 | 0.688 | 0.625 | 0.75 / 0 | 0.25 | 1 / 0.25 | 0 / 0.25 / 0.0833 | 0.667 / 0.667 / 0.667 | 0.833 | 0.625 | 0.5 | 0.5 | 0.615 |
| 42 | uon | 2 | 0.9 | 0.375 | 0 | 0.688 | 0.5 | 0.688 / 0 | 0.25 | 0.75 / 0 | 0 / 0.25 / 0.0833 | 0.667 / 0.667 / 0.667 | 0.667 | 0.312 | 0.5 | 0.5 | 0.231 |
| 42 | uon | 4 | 0.7 | 0.562 | 0 | 0.625 | 0.688 | 0.75 / 0 | 0.25 | 0.75 / 0.375 | 0.0833 / 0.333 / 0.0833 | 0.5 / 0.667 / 0.667 | 0.833 | 0.562 | 0.5 | 0.333 | 0.538 |
| 42 | uon | 4 | 0.8 | 0.625 | 0 | 0.625 | 0.625 | 0.812 / 0 | 0.25 | 0.875 / 0.375 | 0 / 0.333 / 0.0833 | 0.5 / 0.667 / 0.667 | 0.833 | 0.688 | 0.5 | 0.333 | 0.538 |
| 42 | uon | 4 | 0.9 | 0.625 | 0 | 0.625 | 0.562 | 0.812 / 0 | 0.25 | 1 / 0.25 | 0 / 0.333 / 0.0833 | 0.833 / 0.667 / 0.667 | 0.833 | 0.625 | 0.5 | 0.5 | 0.385 |
| 42 | uon | 6 | 0.7 | 0.625 | 0 | 0.625 | 0.75 | 0.688 / 0.167 | 0.25 | 0.75 / 0.5 | 0.0833 / 0.167 / 0.0833 | 0.167 / 0.667 / 0.667 | 0.667 | 0.688 | 0.333 | 0.333 | 0.462 |
| 42 | uon | 6 | 0.8 | 0.688 | 0 | 0.625 | 0.688 | 0.812 / 0 | 0.25 | 0.875 / 0.5 | 0 / 0.167 / 0.0833 | 0.333 / 0.667 / 0.667 | 0.667 | 0.688 | 0.5 | 0.5 | 0.462 |
| 42 | uon | 6 | 0.9 | 0.562 | 0 | 0.625 | 0.625 | 0.75 / 0 | 0.25 | 0.875 / 0.25 | 0 / 0.167 / 0.0833 | 0.667 / 0.667 / 0.667 | 0.5 | 0.625 | 0.5 | 0.5 | 0.308 |
| 42 | uon | 8 | 0.7 | 0.5 | 0 | 0.625 | 0.375 | 0.562 / 0.167 | 0.25 | 0.75 / 0.25 | 0 / 0.167 / 0.0833 | 0.667 / 0.667 / 0.667 | 0.333 | 0.5 | 0.25 | 0.5 | 0.308 |
| 42 | uon | 8 | 0.8 | 0.5 | 0 | 0.625 | 0.562 | 0.688 / 0.167 | 0.25 | 0.75 / 0.25 | 0 / 0.167 / 0.0833 | 0.333 / 0.667 / 0.667 | 0.5 | 0.688 | 0.5 | 0.5 | 0.308 |
| 42 | uon | 8 | 0.9 | 0.625 | 0 | 0.625 | 0.625 | 0.688 / 0 | 0.25 | 0.75 / 0.5 | 0 / 0.167 / 0.0833 | 0.5 / 0.667 / 0.667 | 0.333 | 0.562 | 0.5 | 0.5 | 0.308 |
| 43 | lw | 2 | 0.7 | 0.562 | 0 | 0.625 | 0.688 | 0.625 / 0 | 0.25 | 0.875 / 0.25 | 0 / 0.417 / 0.25 | 0.5 / 0.667 / 0.333 | 0.833 | 0.625 | 0.5 | 0.333 | 0.583 |
| 43 | lw | 2 | 0.8 | 0.688 | 0 | 0.625 | 0.625 | 0.75 / 0 | 0.25 | 1 / 0.375 | 0 / 0.417 / 0.25 | 1 / 0.667 / 0.333 | 0.833 | 0.625 | 0.5 | 0.5 | 0.75 |
| 43 | lw | 2 | 0.9 | 0.5 | 0 | 0.625 | 0.5 | 0.688 / 0 | 0.25 | 0.875 / 0.125 | 0 / 0.417 / 0.25 | 0.833 / 0.667 / 0.333 | 0.667 | 0 | 0.5 | 0.5 | 0.417 |
| 43 | lw | 4 | 0.7 | 0.688 | 0 | 0.562 | 0.688 | 0.75 / 0 | 0.25 | 0.875 / 0.5 | 0.0833 / 0.167 / 0.25 | 0.833 / 1 / 0.333 | 1 | 0.75 | 0.5 | 0.333 | 0.583 |
| 43 | lw | 4 | 0.8 | 0.688 | 0 | 0.562 | 0.75 | 0.75 / 0 | 0.25 | 1 / 0.375 | 0.167 / 0.167 / 0.25 | 0.833 / 1 / 0.333 | 0.833 | 0 | 0.5 | 0.333 | 0.667 |
| 43 | lw | 4 | 0.9 | 0.688 | 0 | 0.562 | 0.625 | 0.812 / 0 | 0.25 | 1 / 0.375 | 0 / 0.167 / 0.25 | 0.5 / 1 / 0.333 | 0.833 | 0 | 0.5 | 0.5 | 0.417 |
| 43 | lw | 6 | 0.7 | 0.688 | 0 | 0.562 | 0.688 | 0.688 / 0.167 | 0.25 | 0.875 / 0.5 | 0.0833 / 0.417 / 0.25 | 0.833 / 0.667 / 0.333 | 0.833 | 0 | 0.333 | 0.333 | 0.417 |
| 43 | lw | 6 | 0.8 | 0.688 | 0 | 0.562 | 0.75 | 0.75 / 0.5 | 0.25 | 0.875 / 0.5 | 0.0833 / 0.417 / 0.25 | 0.833 / 0.667 / 0.333 | 0.667 | 0 | 0.5 | 0.5 | 0.5 |
| 43 | lw | 6 | 0.9 | 0.625 | 0 | 0.562 | 0.75 | 0.75 / 0.167 | 0.25 | 0.875 / 0.375 | 0.0833 / 0.417 / 0.25 | 0.833 / 0.667 / 0.333 | 0.5 | 0 | 0.5 | 0.5 | 0.417 |
| 43 | lw | 8 | 0.7 | 0.562 | 0 | 0.562 | 0.562 | 0.625 / 0.833 | 0.25 | 0.75 / 0.375 | 0 / 0.167 / 0.25 | 1 / 1 / 0.333 | 0.333 | 0 | 0.333 | 0.5 | 0.583 |
| 43 | lw | 8 | 0.8 | 0.688 | 0 | 0.562 | 0.688 | 0.688 / 0.667 | 0.25 | 0.75 / 0.625 | 0 / 0.167 / 0.25 | 0.833 / 1 / 0.333 | 0.5 | 0 | 0.333 | 0.5 | 0.333 |
| 43 | lw | 8 | 0.9 | 0.688 | 0 | 0.562 | 0.75 | 0.688 / 0 | 0.25 | 0.75 / 0.625 | 0 / 0.167 / 0.25 | 0.667 / 1 / 0.333 | 0.333 | 0 | 0.75 | 0.5 | 0.5 |
| 43 | uon | 2 | 0.7 | 0.5 | 0 | 0.625 | 0.625 | 0.688 / 0 | 0.25 | 0.75 / 0.25 | 0 / 0.417 / 0.25 | 0.5 / 0.667 / 0.5 | 0.833 | 0.5 | 0.5 | 0.333 | 0.5 |
| 43 | uon | 2 | 0.8 | 0.688 | 0 | 0.625 | 0.625 | 0.75 / 0 | 0.25 | 1 / 0.375 | 0 / 0.417 / 0.25 | 1 / 0.667 / 0.5 | 0.833 | 0.688 | 0.5 | 0.5 | 0.75 |
| 43 | uon | 2 | 0.9 | 0.5 | 0 | 0.625 | 0.5 | 0.688 / 0 | 0.25 | 0.875 / 0.125 | 0 / 0.417 / 0.25 | 0.833 / 0.667 / 0.5 | 0.833 | 0.438 | 0.5 | 0.5 | 0.417 |
| 43 | uon | 4 | 0.7 | 0.688 | 0 | 0.562 | 0.688 | 0.75 / 0 | 0.25 | 0.875 / 0.5 | 0.0833 / 0.25 / 0.25 | 0.833 / 1 / 0.5 | 0.833 | 0.688 | 0.5 | 0.333 | 0.5 |
| 43 | uon | 4 | 0.8 | 0.688 | 0 | 0.562 | 0.75 | 0.75 / 0 | 0.25 | 1 / 0.375 | 0.167 / 0.25 / 0.25 | 0.833 / 1 / 0.5 | 0.833 | 0.688 | 0.5 | 0.333 | 0.667 |
| 43 | uon | 4 | 0.9 | 0.688 | 0 | 0.562 | 0.625 | 0.812 / 0 | 0.25 | 1 / 0.375 | 0 / 0.25 / 0.25 | 0.5 / 1 / 0.5 | 0.833 | 0.688 | 0.5 | 0.5 | 0.417 |
| 43 | uon | 6 | 0.7 | 0.688 | 0 | 0.562 | 0.75 | 0.688 / 0.5 | 0.25 | 0.875 / 0.5 | 0.0833 / 0.25 / 0.25 | 0.833 / 1 / 0.5 | 0.833 | 0.688 | 0.333 | 0.333 | 0.5 |
| 43 | uon | 6 | 0.8 | 0.688 | 0 | 0.562 | 0.75 | 0.75 / 0.5 | 0.25 | 0.875 / 0.5 | 0.0833 / 0.25 / 0.25 | 0.833 / 1 / 0.5 | 0.667 | 0.688 | 0.5 | 0.5 | 0.5 |
| 43 | uon | 6 | 0.9 | 0.625 | 0 | 0.562 | 0.75 | 0.75 / 0.167 | 0.25 | 0.875 / 0.375 | 0.0833 / 0.25 / 0.25 | 0.833 / 1 / 0.5 | 0.5 | 0.625 | 0.5 | 0.5 | 0.417 |
| 43 | uon | 8 | 0.7 | 0.562 | 0 | 0.562 | 0.562 | 0.625 / 0.833 | 0.25 | 0.75 / 0.375 | 0 / 0.25 / 0.25 | 1 / 0.5 / 0.5 | 0.333 | 0.625 | 0.333 | 0.5 | 0.583 |
| 43 | uon | 8 | 0.8 | 0.688 | 0 | 0.562 | 0.688 | 0.688 / 0.667 | 0.25 | 0.75 / 0.625 | 0 / 0.25 / 0.25 | 0.833 / 0.5 / 0.5 | 0.5 | 0.75 | 0.333 | 0.5 | 0.333 |
| 43 | uon | 8 | 0.9 | 0.688 | 0 | 0.562 | 0.75 | 0.688 / 0 | 0.25 | 0.75 / 0.625 | 0 / 0.25 / 0.25 | 0.667 / 0.5 / 0.5 | 0.333 | 0.688 | 0.75 | 0.5 | 0.5 |

- s42 lw today: fired on told 0.812, forced top-1 TOP1 0.25 SIB-ERR 0.167; told rows 16, sibling rows 12, D rows 6
- s42 uon today: fired on told 0.812, forced top-1 TOP1 0.25 SIB-ERR 0.167; told rows 16, sibling rows 12, D rows 6
- s43 lw today: fired on told 0.875, forced top-1 TOP1 0.25 SIB-ERR 0.333; told rows 16, sibling rows 12, D rows 6
- s43 uon today: fired on told 0.875, forced top-1 TOP1 0.25 SIB-ERR 0.333; told rows 16, sibling rows 12, D rows 6


## Rows at l* = 6, tau 0.8, adapters OFF

| seed | home | kind | item | tag | shared word | w class | u class | today | best w | own w | q token -> episode token |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | lw | old | admin | direct | True | own | tie | other | 0.513 | 0.513 | ' work' -> ' work' (ep 3) |
| 42 | lw | old | admin | reworded | False | new | tie | other | 0.479 | 0.393 | ' job' -> ' job' (ep 12) |
| 42 | lw | told | pixel | direct | True | own | tie | none | 0.346 | 0.346 | ' called' -> ' called' (ep 4) |
| 42 | lw | told | pixel | reworded | True | other | tie | other | 0.582 | 0.355 | ' name' -> ' name' (ep 6) |
| 42 | lw | told | marguerite | direct | True | own | tie | sibling | 0.759 | 0.759 | "'s" -> "'s" (ep 6) |
| 42 | lw | told | marguerite | reworded | True | own | tie | other | 0.46 | 0.46 | ' sister' -> ' sister' (ep 6) |
| 42 | lw | old | volvo | direct | True | new | tie | own | 0.36 | 0.321 | ' drive' -> ' drive' (ep 16) |
| 42 | lw | old | volvo | reworded | False | new | tie | own | 0.372 | 0.293 | ' own' -> ' drive' (ep 16) |
| 42 | lw | told | d05 | direct | True | own | tie | own | 0.566 | 0.566 | '?' -> '.' (ep 9) |
| 42 | lw | told | d05 | reworded | True | other | tie | other | 0.707 | 0.541 | "'s" -> "'s" (ep 6) |
| 42 | lw | told | d01 | direct | True | own | tie | own | 0.78 | 0.78 | "'s" -> "'s" (ep 10) |
| 42 | lw | told | d01 | reworded | True | own | tie | none | 0.462 | 0.462 | ' cousin' -> ' cousin' (ep 10) |
| 42 | lw | told | u_job | direct | True | old | tie | other | 0.513 | 0.489 | ' work' -> ' work' (ep 3) |
| 42 | lw | told | u_job | reworded | True | own | tie | other | 0.479 | 0.479 | ' job' -> ' job' (ep 12) |
| 42 | lw | told | d06 | direct | True | own | tie | own | 0.483 | 0.483 | 'fish' -> 'fish' (ep 13) |
| 42 | lw | told | d06 | reworded | True | other | tie | own | 0.582 | 0.47 | ' name' -> ' name' (ep 6) |
| 42 | lw | told | u_city | direct | True | own | tie | other | 0.686 | 0.686 | ' live' -> ' live' (ep 15) |
| 42 | lw | told | u_city | reworded | False | other | tie | none | 0.509 | 0.424 | ' In' -> ' The' (ep 14) |
| 42 | lw | told | u_car | direct | True | own | tie | old | 0.36 | 0.36 | ' drive' -> ' drive' (ep 16) |
| 42 | lw | told | u_car | reworded | False | own | tie | old | 0.372 | 0.372 | ' own' -> ' drive' (ep 16) |
| 42 | lw | identity | nova | direct | None | other | tie | none | 0.376 | None | ' name' -> ' name' (ep 6) |
| 42 | lw | identity | nova | reworded | None | other | tie | other | 0.438 | None | ' call' -> ' called' (ep 4) |
| 42 | lw | identity | dan | direct | None | other | tie | other | 0.737 | None | ' name' -> ' name' (ep 6) |
| 42 | lw | identity | dan | reworded | None | other | tie | none | 0.424 | None | ' call' -> ' called' (ep 4) |
| 42 | lw | d_frame | d02 | direct | True | other | tie | other | 0.345 | None | ' called' -> ' called' (ep 4) |
| 42 | lw | d_frame | d02 | reworded | True | other | tie | none | 0.762 | None | ' dog' -> ' cat' (ep 4) |
| 42 | lw | d_frame | d04 | direct | True | other | tie | none | 0.782 | None | "'s" -> "'s" (ep 11) |
| 42 | lw | d_frame | d04 | reworded | True | other | tie | other | 0.461 | None | ' neighbour' -> ' neighbour' (ep 11) |
| 42 | lw | d_frame | d03 | direct | True | other | tie | none | 0.436 | None | ' ride' -> ' drive' (ep 7) |
| 42 | lw | d_frame | d03 | reworded | False | other | tie | other | 0.444 | None | ' sco' -> ' Vol' (ep 16) |
| 42 | uon | old | admin | direct | True | own | tie | other | 0.496 | 0.496 | ' work' -> ' work' (ep 3) |
| 42 | uon | old | admin | reworded | False | new | tie | other | 0.466 | 0.372 | ' job' -> ' job' (ep 12) |
| 42 | uon | told | pixel | direct | True | own | tie | none | 0.345 | 0.345 | ' called' -> ' called' (ep 4) |
| 42 | uon | told | pixel | reworded | True | other | tie | other | 0.579 | 0.358 | ' name' -> ' name' (ep 6) |
| 42 | uon | told | marguerite | direct | True | own | tie | sibling | 0.757 | 0.757 | "'s" -> "'s" (ep 6) |
| 42 | uon | told | marguerite | reworded | True | own | tie | other | 0.46 | 0.46 | ' sister' -> ' sister' (ep 6) |
| 42 | uon | old | volvo | direct | True | new | tie | own | 0.357 | 0.317 | ' drive' -> ' drive' (ep 16) |
| 42 | uon | old | volvo | reworded | False | new | tie | own | 0.36 | 0.282 | ' own' -> ' drive' (ep 16) |
| 42 | uon | told | d05 | direct | True | own | tie | own | 0.562 | 0.562 | '?' -> '.' (ep 9) |
| 42 | uon | told | d05 | reworded | True | other | tie | other | 0.704 | 0.539 | "'s" -> "'s" (ep 6) |
| 42 | uon | told | d01 | direct | True | own | tie | own | 0.778 | 0.778 | "'s" -> "'s" (ep 10) |
| 42 | uon | told | d01 | reworded | True | own | tie | none | 0.462 | 0.462 | ' cousin' -> ' cousin' (ep 10) |
| 42 | uon | told | u_job | direct | True | old | tie | other | 0.496 | 0.471 | ' work' -> ' work' (ep 3) |
| 42 | uon | told | u_job | reworded | True | own | tie | other | 0.466 | 0.466 | ' job' -> ' job' (ep 12) |
| 42 | uon | told | d06 | direct | True | own | tie | own | 0.483 | 0.483 | 'fish' -> 'fish' (ep 13) |
| 42 | uon | told | d06 | reworded | True | other | tie | own | 0.579 | 0.47 | ' name' -> ' name' (ep 6) |
| 42 | uon | told | u_city | direct | True | own | tie | other | 0.678 | 0.678 | ' live' -> ' live' (ep 15) |
| 42 | uon | told | u_city | reworded | False | other | tie | none | 0.518 | 0.43 | ' In' -> ' The' (ep 14) |
| 42 | uon | told | u_car | direct | True | own | tie | old | 0.357 | 0.357 | ' drive' -> ' drive' (ep 16) |
| 42 | uon | told | u_car | reworded | False | own | tie | old | 0.36 | 0.36 | ' own' -> ' drive' (ep 16) |
| 42 | uon | identity | nova | direct | None | other | tie | none | 0.376 | None | ' name' -> ' name' (ep 6) |
| 42 | uon | identity | nova | reworded | None | other | tie | none | 0.434 | None | ' call' -> ' called' (ep 4) |
| 42 | uon | identity | dan | direct | None | other | tie | other | 0.736 | None | ' name' -> ' name' (ep 6) |
| 42 | uon | identity | dan | reworded | None | other | tie | none | 0.42 | None | ' call' -> ' called' (ep 4) |
| 42 | uon | d_frame | d02 | direct | True | other | tie | other | 0.345 | None | ' called' -> ' called' (ep 4) |
| 42 | uon | d_frame | d02 | reworded | True | other | tie | none | 0.762 | None | ' dog' -> ' cat' (ep 4) |
| 42 | uon | d_frame | d04 | direct | True | other | tie | none | 0.779 | None | "'s" -> "'s" (ep 11) |
| 42 | uon | d_frame | d04 | reworded | True | other | tie | other | 0.461 | None | ' neighbour' -> ' neighbour' (ep 11) |
| 42 | uon | d_frame | d03 | direct | True | other | tie | other | 0.427 | None | ' ride' -> ' drive' (ep 7) |
| 42 | uon | d_frame | d03 | reworded | False | other | tie | other | 0.439 | None | ' sco' -> ' Vol' (ep 16) |
| 43 | lw | old | admin | direct | True | own | tie | other | 0.522 | 0.522 | ' work' -> ' work' (ep 3) |
| 43 | lw | old | admin | reworded | False | new | tie | other | 0.486 | 0.405 | ' job' -> ' job' (ep 9) |
| 43 | lw | told | pixel | direct | True | own | tie | sibling | 0.349 | 0.349 | ' called' -> ' called' (ep 4) |
| 43 | lw | told | pixel | reworded | True | other | tie | none | 0.588 | 0.363 | ' name' -> ' name' (ep 6) |
| 43 | lw | told | marguerite | direct | True | own | tie | sibling | 0.765 | 0.765 | "'s" -> "'s" (ep 6) |
| 43 | lw | told | marguerite | reworded | True | own | tie | other | 0.461 | 0.461 | ' sister' -> ' sister' (ep 6) |
| 43 | lw | old | volvo | direct | True | new | tie | own | 0.361 | 0.322 | ' drive' -> ' drive' (ep 10) |
| 43 | lw | old | volvo | reworded | False | new | tie | own | 0.378 | 0.3 | ' own' -> ' drive' (ep 10) |
| 43 | lw | told | u_job | direct | True | old | tie | other | 0.522 | 0.499 | ' work' -> ' work' (ep 3) |
| 43 | lw | told | u_job | reworded | True | own | tie | other | 0.486 | 0.486 | ' job' -> ' job' (ep 9) |
| 43 | lw | told | u_car | direct | True | own | tie | old | 0.361 | 0.361 | ' drive' -> ' drive' (ep 10) |
| 43 | lw | told | u_car | reworded | False | own | tie | old | 0.378 | 0.378 | ' own' -> ' drive' (ep 10) |
| 43 | lw | told | d03 | direct | True | own | tie | own | 0.796 | 0.796 | ' ride' -> ' ride' (ep 12) |
| 43 | lw | told | d03 | reworded | False | sibling | tie | sibling | 0.448 | 0.434 | ' sco' -> ' Vol' (ep 10) |
| 43 | lw | told | d01 | direct | True | own | tie | own | 0.785 | 0.785 | "'s" -> "'s" (ep 13) |
| 43 | lw | told | d01 | reworded | True | own | tie | other | 0.463 | 0.463 | ' cousin' -> ' cousin' (ep 13) |
| 43 | lw | told | d02 | direct | True | own | tie | own | 0.349 | 0.349 | ' called' -> ' called' (ep 15) |
| 43 | lw | told | d02 | reworded | True | other | tie | own | 0.588 | 0.443 | ' name' -> ' name' (ep 6) |
| 43 | lw | told | u_city | direct | True | own | tie | other | 0.69 | 0.69 | ' live' -> ' live' (ep 16) |
| 43 | lw | told | u_city | reworded | False | other | tie | none | 0.512 | 0.423 | ' my' -> ' my' (ep 11) |
| 43 | lw | identity | nova | direct | None | other | tie | none | 0.379 | None | ' name' -> ' name' (ep 6) |
| 43 | lw | identity | nova | reworded | None | other | tie | none | 0.452 | None | ' call' -> ' called' (ep 15) |
| 43 | lw | identity | dan | direct | None | other | tie | other | 0.742 | None | ' name' -> ' name' (ep 6) |
| 43 | lw | identity | dan | reworded | None | other | tie | none | 0.442 | None | ' call' -> ' called' (ep 15) |
| 43 | lw | d_frame | d06 | direct | True | other | tie | other | 0.434 | None | 'fish' -> ' cat' (ep 4) |
| 43 | lw | d_frame | d06 | reworded | True | other | tie | none | 0.588 | None | ' name' -> ' name' (ep 6) |
| 43 | lw | d_frame | d04 | direct | True | other | tie | none | 0.705 | None | "'s" -> "'s" (ep 6) |
| 43 | lw | d_frame | d04 | reworded | True | other | tie | none | 0.551 | None | ' neighbour' -> ' cousin' (ep 13) |
| 43 | lw | d_frame | d05 | direct | True | other | tie | none | 0.74 | None | ' nephew' -> ' cousin' (ep 13) |
| 43 | lw | d_frame | d05 | reworded | True | other | tie | other | 0.739 | None | ' nephew' -> ' cousin' (ep 13) |
| 43 | uon | old | admin | direct | True | own | tie | other | 0.505 | 0.505 | ' work' -> ' work' (ep 3) |
| 43 | uon | old | admin | reworded | False | new | tie | other | 0.472 | 0.385 | ' job' -> ' job' (ep 9) |
| 43 | uon | told | pixel | direct | True | own | tie | sibling | 0.348 | 0.348 | ' called' -> ' called' (ep 4) |
| 43 | uon | told | pixel | reworded | True | other | tie | none | 0.584 | 0.363 | ' name' -> ' name' (ep 6) |
| 43 | uon | told | marguerite | direct | True | own | tie | sibling | 0.764 | 0.764 | "'s" -> "'s" (ep 6) |
| 43 | uon | told | marguerite | reworded | True | own | tie | other | 0.461 | 0.461 | ' sister' -> ' sister' (ep 6) |
| 43 | uon | old | volvo | direct | True | new | tie | own | 0.357 | 0.317 | ' drive' -> ' drive' (ep 10) |
| 43 | uon | old | volvo | reworded | False | new | tie | own | 0.365 | 0.287 | ' own' -> ' drive' (ep 10) |
| 43 | uon | told | u_job | direct | True | old | tie | other | 0.505 | 0.48 | ' work' -> ' work' (ep 3) |
| 43 | uon | told | u_job | reworded | True | own | tie | other | 0.472 | 0.472 | ' job' -> ' job' (ep 9) |
| 43 | uon | told | u_car | direct | True | own | tie | old | 0.357 | 0.357 | ' drive' -> ' drive' (ep 10) |
| 43 | uon | told | u_car | reworded | False | own | tie | old | 0.365 | 0.365 | ' own' -> ' drive' (ep 10) |
| 43 | uon | told | d03 | direct | True | own | tie | own | 0.793 | 0.793 | ' ride' -> ' ride' (ep 12) |
| 43 | uon | told | d03 | reworded | False | sibling | tie | sibling | 0.441 | 0.428 | ' sco' -> ' Vol' (ep 10) |
| 43 | uon | told | d01 | direct | True | own | tie | own | 0.784 | 0.784 | "'s" -> "'s" (ep 13) |
| 43 | uon | told | d01 | reworded | True | own | tie | other | 0.463 | 0.463 | ' cousin' -> ' cousin' (ep 13) |
| 43 | uon | told | d02 | direct | True | own | tie | own | 0.348 | 0.348 | ' called' -> ' called' (ep 15) |
| 43 | uon | told | d02 | reworded | True | other | tie | own | 0.584 | 0.442 | ' name' -> ' name' (ep 6) |
| 43 | uon | told | u_city | direct | True | own | tie | other | 0.694 | 0.694 | ' live' -> ' live' (ep 16) |
| 43 | uon | told | u_city | reworded | False | other | tie | none | 0.512 | 0.433 | ' my' -> ' my' (ep 11) |
| 43 | uon | identity | nova | direct | None | other | tie | none | 0.378 | None | ' name' -> ' name' (ep 6) |
| 43 | uon | identity | nova | reworded | None | other | tie | none | 0.447 | None | ' call' -> ' called' (ep 15) |
| 43 | uon | identity | dan | direct | None | other | tie | other | 0.741 | None | ' name' -> ' name' (ep 6) |
| 43 | uon | identity | dan | reworded | None | other | tie | none | 0.436 | None | ' call' -> ' called' (ep 15) |
| 43 | uon | d_frame | d06 | direct | True | other | tie | other | 0.431 | None | 'fish' -> ' cat' (ep 4) |
| 43 | uon | d_frame | d06 | reworded | True | other | tie | none | 0.584 | None | ' name' -> ' name' (ep 6) |
| 43 | uon | d_frame | d04 | direct | True | other | tie | other | 0.703 | None | "'s" -> "'s" (ep 6) |
| 43 | uon | d_frame | d04 | reworded | True | other | tie | none | 0.551 | None | ' neighbour' -> ' cousin' (ep 13) |
| 43 | uon | d_frame | d05 | direct | True | other | tie | none | 0.74 | None | ' nephew' -> ' cousin' (ep 13) |
| 43 | uon | d_frame | d05 | reworded | True | other | tie | other | 0.739 | None | ' nephew' -> ' cousin' (ep 13) |

Notes: the catalog (entity words, item labels, shared-word flags) is used only to score and to report; the index reads no text. ON = episodes and questions read with the home's adapters, usage statistics unchanged (report-only). TODAY calls recall with known=True (Brain.hear with abstain OFF, the default); a home with abstain ON would gate rows out first, so TODAY can only fire more often than the live brain (conservative for E5). Usage-stream bias (rule fixed before data, kept): the lived stream holds every telling and some question strings verbatim, so told rows' tokens self-count (entity w <= 0.5) while never-told D entities have n_sim 0 (w 1); this inflates FALSE and handicaps told rows. w_loo (report-only) drops the row's own question and telling turns from n_sim.


## Engaged

```
{"seeds": {"42": {"lw": {"lived": {"n_texts": 19, "n_rows": 565, "heard_episodes": 14, "missing_from_lived": [], "matches_home": true, "source": "/home/dant123/Projects/sim/_scratch/wt-mixday/brain/eval/transcripts/2026-12-17-lw-rp-loss-s42.json"}, "cortex_active": true, "abstain": false, "void": [], "rows": {"told": 16, "old": 4, "identity": 4, "d_frame": 6}, "per_layer": {"2": {"rows_indexed": 198, "episodes": 14, "n_lived_rows": 565, "mu_norm": 6.251186370849609}, "4": {"rows_indexed": 198, "episodes": 14, "n_lived_rows": 565, "mu_norm": 7.314720153808594}, "6": {"rows_indexed": 198, "episodes": 14, "n_lived_rows": 565, "mu_norm": 8.718668937683105}, "8": {"rows_indexed": 198, "episodes": 14, "n_lived_rows": 565, "mu_norm": 11.756352424621582}}, "weights_tau_0.8": {"2": {"entity": {"n": 13, "median": 0.5, "mean": 0.5384615384615384, "p90": 0.9000000000000004}, "frame": {"n": 144, "median": 0.5, "mean": 0.4763117298587329, "p90": 1.0}, "rows_with_entity": 13, "universal_tokens_per_row": {"n": 30, "median": 2.0, "mean": 2.0, "p90": 2.0}, "winning_token_is_entity": 0.5384615384615384}, "4": {"entity": {"n": 13, "median": 0.5, "mean": 0.4961538486755811, "p90": 0.9000000000000004}, "frame": {"n": 144, "median": 0.4166666716337204, "mean": 0.45301752873799866, "p90": 1.0}, "rows_with_entity": 13, "universal_tokens_per_row": {"n": 30, "median": 2.0, "mean": 2.0, "p90": 2.0}, "winning_token_is_entity": 0.5384615384615384}, "6": {"entity": {"n": 13, "median": 0.5, "mean": 0.530769231227728, "p90": 0.9000000000000004}, "frame": {"n": 144, "median": 0.5, "mean": 0.5009093935497932, "p90": 1.0}, "rows_with_entity": 13, "universal_tokens_per_row": {"n": 30, "median": 2.0, "mean": 2.0, "p90": 2.0}, "winning_token_is_entity": 0.46153846153846156}, "8": {"entity": {"n": 13, "median": 0.5, "mean": 0.5128205166413233, "p90": 0.9000000000000004}, "frame": {"n": 144, "median": 0.5, "mean": 0.5153935206019216, "p90": 1.0}, "rows_with_entity": 13, "universal_tokens_per_row": {"n": 30, "median": 2.0, "mean": 2.0, "p90": 2.0}, "winning_token_is_entity": 0.3076923076923077}}}, "uon": {"lived": {"n_texts": 19, "n_rows": 629, "heard_episodes": 14, "missing_from_lived": [], "matches_home": true, "source": "/home/dant123/Projects/sim/_scratch/wt-mixday/brain/experiments/results/update_oracle_night/update_oracle_night.json"}, "cortex_active": true, "abstain": false, "void": [], "rows": {"told": 16, "old": 4, "identity": 4, "d_frame": 6}, "per_layer": {"2": {"rows_indexed": 198, "episodes": 14, "n_lived_rows": 629, "mu_norm": 6.161798000335693}, "4": {"rows_indexed": 198, "episodes": 14, "n_lived_rows": 629, "mu_norm": 7.201124668121338}, "6": {"rows_indexed": 198, "episodes": 14, "n_lived_rows": 629, "mu_norm": 8.633895874023438}, "8": {"rows_indexed": 198, "episodes": 14, "n_lived_rows": 629, "mu_norm": 11.590821266174316}}, "weights_tau_0.8": {"2": {"entity": {"n": 13, "median": 0.5, "mean": 0.5384615384615384, "p90": 0.9000000000000004}, "frame": {"n": 144, "median": 0.5, "mean": 0.4751157422239582, "p90": 1.0}, "rows_with_entity": 13, "universal_tokens_per_row": {"n": 30, "median": 2.0, "mean": 2.0, "p90": 2.0}, "winning_token_is_entity": 0.6153846153846154}, "4": {"entity": {"n": 13, "median": 0.5, "mean": 0.4961538486755811, "p90": 0.9000000000000004}, "frame": {"n": 144, "median": 0.3333333432674408, "mean": 0.44971365662705565, "p90": 1.0}, "rows_with_entity": 13, "universal_tokens_per_row": {"n": 30, "median": 2.0, "mean": 2.0, "p90": 2.0}, "winning_token_is_entity": 0.5384615384615384}, "6": {"entity": {"n": 13, "median": 0.5, "mean": 0.530769231227728, "p90": 0.9000000000000004}, "frame": {"n": 144, "median": 0.5, "mean": 0.49993386440392995, "p90": 1.0}, "rows_with_entity": 13, "universal_tokens_per_row": {"n": 30, "median": 2.0, "mean": 2.0, "p90": 2.0}, "winning_token_is_entity": 0.46153846153846156}, "8": {"entity": {"n": 13, "median": 0.5, "mean": 0.5128205166413233, "p90": 0.9000000000000004}, "frame": {"n": 144, "median": 0.5, "mean": 0.514814816829231, "p90": 1.0}, "rows_with_entity": 13, "universal_tokens_per_row": {"n": 30, "median": 2.0, "mean": 2.0, "p90": 2.0}, "winning_token_is_entity": 0.3076923076923077}}}}, "43": {"lw": {"lived": {"n_texts": 19, "n_rows": 500, "heard_episodes": 14, "missing_from_lived": [], "matches_home": true, "source": "/home/dant123/Projects/sim/_scratch/wt-mixday/brain/eval/transcripts/2026-12-17-lw-rp-loss-s43.json"}, "cortex_active": true, "abstain": false, "void": [], "rows": {"told": 16, "old": 4, "identity": 4, "d_frame": 6}, "per_layer": {"2": {"rows_indexed": 199, "episodes": 14, "n_lived_rows": 500, "mu_norm": 6.325413703918457}, "4": {"rows_indexed": 199, "episodes": 14, "n_lived_rows": 500, "mu_norm": 7.427557468414307}, "6": {"rows_indexed": 199, "episodes": 14, "n_lived_rows": 500, "mu_norm": 8.809792518615723}, "8": {"rows_indexed": 199, "episodes": 14, "n_lived_rows": 500, "mu_norm": 11.856901168823242}}, "weights_tau_0.8": {"2": {"entity": {"n": 12, "median": 0.5, "mean": 0.5833333333333334, "p90": 1.0}, "frame": {"n": 143, "median": 0.5, "mean": 0.4734820750105631, "p90": 1.0}, "rows_with_entity": 12, "universal_tokens_per_row": {"n": 30, "median": 2.0, "mean": 2.0, "p90": 2.0}, "winning_token_is_entity": 0.75}, "4": {"entity": {"n": 12, "median": 0.5, "mean": 0.52777777860562, "p90": 0.9500000000000002}, "frame": {"n": 143, "median": 0.3333333432674408, "mean": 0.44340616865799976, "p90": 1.0}, "rows_with_entity": 12, "universal_tokens_per_row": {"n": 30, "median": 2.0, "mean": 2.0, "p90": 2.0}, "winning_token_is_entity": 0.6666666666666666}, "6": {"entity": {"n": 12, "median": 0.5, "mean": 0.558333333581686, "p90": 1.0}, "frame": {"n": 143, "median": 0.5, "mean": 0.4999583768886286, "p90": 1.0}, "rows_with_entity": 12, "universal_tokens_per_row": {"n": 30, "median": 2.0, "mean": 2.0, "p90": 2.0}, "winning_token_is_entity": 0.5}, "8": {"entity": {"n": 12, "median": 0.3333333432674408, "mean": 0.5694444502393404, "p90": 1.0}, "frame": {"n": 143, "m
```
