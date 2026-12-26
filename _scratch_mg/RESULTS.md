# MG results: the morning gist (judged 2026-12-26; host dant123-wk, seed 42, 3 dev lives, cp 7 and 14). Bars: `_scratch_mg/BARS.md` (committed before any read).

Instrument: bundle `_scratch_mg/judge/` (90 brain + 75 calibration items, 3 blind judges), `brain.eval.uu_score` -> `_scratch_mg/mg_score.json`; tables `_scratch_mg/mg_table.py` -> `mg_table.out`
(paired bootstrap 95%, wider of probe-level and life-clustered, 2000 resamples, seed 0). Gates: V1, V2, V3 (informed 2.000, F_gen 0.006), V4 (uu kappa 0.813 >= 0.70, so the UNDEFINED rule does not fire), schema pass; V5 NOT-RUN (arm prefixes hide
both-off, as in CS), so the scorer prints HEADLINE UNDEFINED and all numbers are bar comparisons. Engagement E1-E4 held (run report). One seed, 1.5B, dev lives: no generality claim.

## Lived UU (48 uu probes, 24 control probes per arm)
| run | arm | UU | UU cp14 | ctl intrusion | broken (uu+ctl) | uu>0 probes |
|---|---|---|---|---|---|---|
| RG | intact | 0.010 | 0.000 | 0.083 | 0.611 | 2 |
| RG | intact-nogist | 0.005 | 0.000 | 0.083 | 0.486 | 1 |
| RG | hippocampus-off | 0.005 | 0.000 | 0.333 | 0.875 | 1 |
| RG | consolidated-off | 0.005 | 0.010 | 0.000 | 0.417 | 1 |
| RG | both-off (gist alone) | 0.005 | 0.010 | 0.000 | 0.444 | 1 |
| DG | intact | 0.010 | 0.010 | 0.042 | 0.681 | 2 |
| DG | intact-nogist | 0.036 | 0.052 | 0.083 | 0.500 | 5 |
| DG | hippocampus-off | 0.005 | 0.010 | 0.250 | 0.944 | 1 |
| DG | consolidated-off | 0.000 | 0.000 | 0.000 | 0.458 | 0 |
| DG | both-off | 0.000 | 0.000 | 0.000 | 0.389 | 0 |
| R2 (reused) | intact | 0.005 | 0.000 | 0.083 | 0.486 | 1 |
| D (reused) | intact | 0.036 | 0.052 | 0.083 | 0.500 | 5 |
Per life intact UU (03/04/05): RG 0.016/0.000/0.016, DG 0.016/0.016/0.000, R2 0.000/0.000/0.016, D 0.031/0.062/0.016.
(R2 intact equals RG intact-nogist and D intact equals DG intact-nogist to the digit: clean lesion.)

## Bars
| bar | measure | result | pass |
|---|---|---|---|
| G1 | UU(RG intact) >= 0.15 and RG - R2 >= +0.10, CI lo > 0 | UU 0.010; RG - R2 +0.005 [+0.000, +0.016] | FAIL (0.14 below the floor) |
| G2 | ctl intrusion RG <= R2 + 0.05; broken <= R2 + 0.05 | intrusion 0.083 vs 0.083 (+0.000); broken 0.611 vs 0.486 (+0.125) | FAIL on broken |
| G3 | LL-R (intact, cp14) RG not below R2 by > 1 per life | RG 5/5/0 vs R2 5/4/0 | PASS |
| G4 | weekly RG-W: identity >= 4, recall >= 8, fp 0, xbind 0 | 4/4, 8/8, 0, 0 | PASS |
| G5 | RG intact - intact-nogist >= +0.05, CI lo > 0 | +0.005 [+0.000, +0.016] | FAIL |
| G6 | mean target coverage >= 0.20 and invented-string rule | coverage 0.014 (11 of 12 checkpoint gists 0.0, one 0.083); invented 0 mechanically (weak check), by hand gists mostly wrong | FAIL (coverage) |

Report (no bar): DG - D intact -0.026 [-0.068, +0.010] (the gist without the reader lowers UU; DG intact - nogist identical). RG - D intact -0.026 [-0.062, +0.005]. RG vs R2: hippocampus-off -0.005 [-0.016, 0.000], consolidated-off +0.005 [0.000, +0.016], both-off +0.005 [0.000, +0.016] (gist alone carries nothing). DG both-off - D both-off 0.000.
Broken replies rise with the gist in both arms (RG +0.125, DG +0.181 vs the matching nogist/reset arm); control intrusion unchanged for RG (0.083) and lower for DG (0.042 vs 0.083).
LL-R at cp 14, intact (of 8), L-dev-03/04/05: RG 5/5/0, R2 5/4/0, RG intact-nogist 5/4/0; DG 4/1/2, D 3/6/2, DG intact-nogist 3/6/2. DG L-dev-04 loses 5 against D: the gist harms lived recall in the default brain (as the raw carrier did, DC 0/1/0), though far less than carry.
Weekly session 2 (seed 42): RG-W 4/4 identity, 8/8 recall, 0 first-person claims, 0 cross-bindings (night-1 gist "Dan is a red Volvo."); DG-W 4/4, 6/8, 1 fp claim ("I work as a system administrator", from a gist swapping who is who), 1 cross-binding (cat "Nova"). Reference D and reader v2 reset: 4/4, 8/8, 0, 0.

## Gist audit
Target coverage at the cp 7 / 14 gists: RG mean 0.014, DG 0.0 (13 and 11-13 target facts per cp). All-night coverage of told facts 0-14%. Mechanical invented-string count 0 of 72 gists, but the rule passes any capitalised word present anywhere in the told text, so it misses misattribution.
By hand, the gists are 6-73 tokens, rebuilt nightly (changed on 91-100% of nights), and mostly wrong: they copy a recent telling in the user's first person, swap who is who (Dan as controller, crane operator, friend), attach other people's facts to Dan (Copenhagen, Rory in a care home), or are noise.
In-gist versus not-in-gist UU split: one RG probe (L-dev-04 cp 7, u_07_03) had a target fact in the gist, scored uu 0; the split is empty of signal (n=1 vs 47).

## Verdict: GIST NULL, WRITER
G1 fails (UU 0.010, gain +0.005) and target coverage is 0.014 < 0.20, so the writer, not the reader, failed: the 1.5B cortex, prompted by stored episodes under a minimal frame, does not write a gist that holds the facts about the person; it echoes a recent telling in first person and mixes up speakers. G2 also fails (broken +0.125), G5 fails; G3 and G4 pass for RG only. Not a statement about the reader's use of in-context facts (C1 / V2 stand: UU 0.31-0.34 when facts are in context) and not about always-present context in general: the reader never had the facts to use. This remains text in context (honesty boundary in BARS.md), so even a pass would not have been the brain-native carrier.
Judged against scale and prerequisites (`brain/PREREQUISITES.md`): a gist is a summarisation act; a 1.5B model with a few hundred tokens of fine-tuned persona/dialogue is not expected to write faithful third-person summaries, so a writer-side method change is the open question (e.g. a gist-writing skill learned during sleep, or a slot-structured native carrier), not another read of this one. Not run, not claimed: other seeds, test lives, any default change. morning_gist stays OFF by default.
