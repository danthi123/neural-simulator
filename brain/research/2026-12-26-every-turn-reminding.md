# Every-turn reminding: hippocampal reinstatement on every user turn (bars 12-26, run and scored 12-29)

**Verdict: NULL, READ (BARS.md name; "CARRIER-LIMITED" in the scoring) for this method and this speaking voice. The cause is not isolated.**
One seed (42), dev lives L-dev-03/04/05, cp 7 and 14, reader v2 on 1.5B g1l. `Brain(remind_every_turn=None)` stays OFF.
Files: `_scratch_rm/{BARS,RESULTS,TABLES,RUNS}.md`, `rm_score.json`. Commits: bars 63653088e, switch 4121b6956, score 3d8a12904.

## Idea
Owner, 2026-12-24 (verbatim): "the ideal AGI wouldn't be recalling specific facts on demand. This would result in the model missing
important information that it should be taking into account when discussing subjects that could benefit from this information without
clearly being related enough to signify recall is needed. We need to avoid building something that's glorified RAG."

Method: run hippocampal pattern completion on every user turn, with the heard turn as cue, whether or not it asks anything. If the turn's
own recall brought nothing back, the brain's own recall choice (HWQ, rule D) may reinstate one episode into the speaking state.
`"oracle"` (eval-only, UU probes) instead reinstates every gold episode: the ceiling.

## Distance from RAG, plainly
- Differs: the store is the brain's own episodic memory; no query is formed and no "recall now" decision is made; what returns is a change
  to cortical state, never text in the context.
- Does not differ: it is still retrieve-then-condition. Top-1 by similarity over a z bar, per turn. A relevant but dissimilar subject
  gets nothing, which is the owner's exact case. Host code fixes the rules (skip permanent episodes, run only if nothing else came back,
  fixed gain); oracle mode is host-chosen injection. No integrated standing knowledge is shown.

## Bars (committed before the build; no later edit) and results
| bar | bar | result | pass |
|---|---|---|---|
| M1 ceiling | UU(oracle) >= 0.25 | 0.057 | FAIL |
| M2 natural | UU >= 0.15 and >= +0.10 over reader-off (R2), CI lo > 0 | 0.026; +0.016 [0.000, +0.047] | FAIL |
| M3 guards | intrusion and broken <= R2 + 0.05 | intrusion +0.000; broken +0.056 | FAIL |
| M4 cued recall | LL-R not below R2 by > 1 per life | 5/4/0 = R2 | pass |
| M5 weekly | identity >= 4, recall >= 8 | 4/4, 8/8 | pass, but see skeptic |
| M6 attribution | over same-trunk switch-off >= +0.05, CI lo > 0 | +0.016, lo 0.000 | FAIL |

| arm | UU | ctl / lure intrusion | broken (uu+ctl) | gold reinstated (uu) | LL-R cp14 |
|---|---|---|---|---|---|
| R2 reader, off | 0.010 | 0.125 / 0.250 | 0.458 | n/a | 9/24 |
| RN reader, natural | 0.026 | 0.125 / 0.250 | 0.514 | 10/48 | 9/24 |
| RO reader, oracle | 0.057 | 0.125 / 0.250 | 0.514 | 48/48 | 9/24 |
| D default, off (3090) | 0.021 | 0.083 / 0.167 | 0.458 | n/a | 11/24 |
| D default, off (AWS) | 0.010 | 0.083 / 0.167 | 0.375 | n/a | 10/24 |
| DN default, natural (AWS) | 0.010 | 0.083 / 0.167 | 0.444 | 13/48 | 10/24 |

Engagement: natural reminding fired on 83 of 297 lived turns (0 of 20 ending in "?", 83 of 277 others) and on 25 of 48 UU probes. The
inquiry gate takes about 47% of lived turns first. Lived host: dant123-wk for RN/RO/R2/D; AWS (paired by life) for DN and D@aws.
Instrument: uu kappa 0.911, E1-E4 hold; gate V5 NOT-RUN so the scorer prints HEADLINE UNDEFINED (by hand +0.000, disclosed).

Post hoc, small: on the 10 probes where natural reminding brought a gold episode, UU was 0.125 (R2 0.050, oracle 0.175); 0.000 on the other 38.

## Skeptic (fresh context, quoted)
"There is no positive reminding result. The NULL on the bars survives. The stronger reading, "the state carrier is the limit, not
addressing", is not established."

- "The speaking state is already broken on 56% of UU replies in R2 (64.6% in RO)."
- "The oracle is not top-1: 28 of 48 UU probes summed 2 to 5 episode deltas, so it tests a different operation from natural reminding."
- "The whole +.016 is one probe (L-dev-03, cp7, `u_07_02`)."
- M5 is "UNDEFINED as evidence about reminding": the weekly outputs carry no per-turn remind record and its scored turns are questions.
- "Blurting on irrelevant turns and the effect on identity are unmeasured": only 2 control turns had a natural reminder.
- "If "CARRIER-LIMITED" is kept, label it "NULL, READ (this method, this voice); cause not isolated"."

This corrects the line in `_scratch_rm/RESULTS.md` that says even perfect addressing does not get the reader to use told facts: it was
read only through a broken voice and a summed delta. Unexplained: hippocampus-off LL-R is 10/24 on AWS and 4/24 on the 3090 for D.

## Feeding the TUB hard call (dated end of 12-27; this note is written 12-29, after it)
- **The record on TUB disagrees with itself.** The 12-25 verdict in `2026-12-25-teaching-uncued-use-design.md` KILLs the bank carrier, naming
  the "tonic user bank" (three negatives: W1, W2, W1 on the reader). The later morning-gist section says KEEP TUB for one gated attempt
  (coverage pre-check, then L-TUB; KILL if coverage fails or UU <= 0.10). I find no run of that attempt.
- **What reminding adds:** another matrix-memory delta moved replies (43 of 48 under the oracle) but added little use (+0.047
  [+0.010, +0.099] over R2). It is not the TUB build (episode reinstatement at gain 0.5, not a rebuilt bank), so it does not kill TUB by
  itself; it lowers the prior that another added delta will carry.
- **What dream nights v2 is** (`2026-12-26-dream-nights-v2-design.md`, design only, nothing built or run): the weights route. The reader-merged
  cortex dreams situations, answers them with the facts in context, and night adapters are rebuilt to do the same with no store read. It
  uses neither a per-turn pick nor an added delta, so it is the one route here that meets the owner's words as stated. Top risks: the 11-17
  teacher-night failure (blurting) and a 1.5B cortex that writes poor situations. Its judge-free S0 check reads distillation before judging.
  Estimated first run: about 5.5 h on the 3090, plus about a day to build.
- **Recommendation (not a ruling):** close TUB as killed (method, not capability) and give the next attempt to dream nights v2, S0 first.
  Keep `remind_every_turn` OFF and do not tune its gain or z. Before any further carrier read, fix or bound the broken-reply rate of the
  reader voice (0.56 on UU), since it confounds every ceiling read.
