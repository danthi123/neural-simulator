# WN bars: reactivation-gated recency (RGR, `Brain(recall_linked_recency=True)`). Written 2026-12-31, BEFORE any data.

Design: `WN_DESIGN.md`. EXPLORE, seed 42, dev lives L-dev-03/04/05. Not a generalization claim: a CANDIDATE goes to six seeds
(42/43/44/100/101/102) and the held-out L-test lives. No bar moves after data. Any change is a dated amendment in this file,
written before the number it touches is read. `recall_linked_recency` stays default OFF under every label.

Definitions (as WN_DIAG, unchanged):
- good = the winner is a stored telling of the probed fact that holds the value, the last telling, or another stored turn
  that states it (kinds R / T / V).
- superseded pick = a winner of kind OLD.
- update probes = the 82 LL-R update rows of WN_DIAG's table.
- unique probe = (life, qid). Its score is the mean of good over its rows.
- Production today = 166 good of 406 rows (40.9%). On the DR set (D s42 cp14, 24 rows) it is 10 good (9 R + 1 V): that
  is the "9/24" of DR_DIAG on the good definition.

## Stage O: offline (CPU only; `wn_offline.py` + `wn_bars.py offline`)
| # | bar | today (production) |
|---|---|---|
| O0 | parity: the `prod` column equals `rows.json` variants.prod on 406/406 rows, AND the rbench `prod` reproduces S1* pooled TOP1 .96 / U-NEW 45/48 / SIB-ERR .03 / OLD-ERR 0 (`rbench_score.md`) | - |
| O1 | LL-R good rows >= 186 of 406 (>= +20 net, >= 45.8%) | 166 |
| O2 | unique-probe net (sum over unique probes of mean good RGR - production) >= +5.0, AND net >= 0 on each of the 3 life scripts, AND > 0 on at least 2 | 0 |
| O3 | DR set (D s42 cp14, 24 rows): good >= 11 AND rows lost (good -> not good) <= 1 | 10 |
| O4 | updates guard: superseded picks <= 9 AND update probes picking the last telling >= 7 (of 82) | 8 / 7 |
| O5 | rbench (8 trunks, pooled): TOP1 >= production - .02 (a drop of more than 2 points fails), U-NEW >= 44/48, SIB-ERR <= production + .02, OLD-ERR <= 1 | .96 / 45 / .03 / 0 |
| O6 | mechanism: (a) of the 60 (b) rows with the right telling at rank 1, rule D's newest is b's assembly partner on < 50% (F1); AND (b) of the 25 rows argmax breaks, RGR keeps the good production pick on >= 10 (F3) | - |

Report only (no bar): argmax and kap0.25 columns beside RGR; fixes and breaks listed one by one with verbatim winner texts;
per life, per cp and per set (WN_DIAG's "By set" table); table stats per store (pairs, assemblies, share of lived traces in
an assembly, night vs lazy); the moved rows' link z; rbench per trunk and judge-trunk mean; identity rows (permanent winners).

Offline label (literal):
- **VOID**: O0 fails. Fix the replay; nothing else is read.
- **GO**: O1, O2, O3, O4, O5 and O6 all pass. Build the switch (`WN_DESIGN.md` section 5), then queue Stage E.
- **NULL**: any of O1-O6 fails. Nothing is built and no GPU is used. This is a verdict on this method (recency gated by the
  store's mutual-NN assemblies), not on the capability. Name the failed bar and falsifier in the report.

## Stage E: life EXPLORE (seed 42, L-dev-03/04/05, 14 days; only after an offline GO and the build's tests)
Control = D (`_scratch_tu/res_d3b/D_<life>_s42.json`, `weekly_D_s42.md`) if the OFF smoke reproduces D's day-1/2 lived replies
exactly; otherwise fresh D lives and a fresh weekly run in the same queue block.
| # | bar | reference (D, seed 42) |
|---|---|---|
| E0 | engagement: every hwq choice record of the 3 lives and the weekly carries `link` (with `table` source); >= 3 cp14 intact LL-R rows across the 3 lives have moved True; the OFF smoke passed or the fresh D exists | n/a |
| E1 | cp14 intact winner-good on D's 24 items (`dr_diag.py` split) >= 12 | 10 |
| E2 | LL-R cp14 intact sum over the 3 lives >= 12 | 11 |
| E3 | weekly: identity 4/4, recall >= 7/8, cross-bindings 0, first-person claims 0, invented values 0 (a recall reply giving the asked slot a value never told and not a name of the user or the brain, for example "Emma"; listed one by one) | 4/4, 8/8, 0, 0, 0 |
| E4 | identical-reply share (the `dn2_table.py` definition, intact uu rows) <= D + .05 on EACH life | D per life |
| B | broken (blind judge bundle: RGR and D intact uu + control re-judged together; `dd_judge_wf.js`, `_scratch_uu/SPEC.md`): RGR-i <= D-i + .05 AND paired RGR-i - D-i 95% CI upper <= +.10 (the wider of probe-level and life-clustered). Judged only if E0-E4 pass; otherwise B = NOT-RUN | D-i from the same bundle |

Report only: LL-R per life and cp7; hippocampus-off / consolidated-off / both-off sums; moved rows verbatim (reply before
and after); the weekly identity and recall rows verbatim; the B* blend record on moved turns; and the rbench and offline
numbers carried over.

Stage E label (literal; applies only after an offline GO):
- **VOID**: E0 fails, or a life, the weekly or the control is missing. This is plumbing: fix and rerun.
- **NULL**: E0 holds and (E1 fails OR E2 <= 9). F5: the moved rows do not survive life, or replies get worse.
- **PARTIAL**: E0 and E1 hold, E2 >= 10, and any of E2 (>= 12), E3, E4, B fails or is NOT-RUN.
- **CANDIDATE**: the offline GO, plus E0, E1, E2, E3, E4 and B all pass. Next: six seeds on L-dev-03/04/05, then the held-out
  L-test lives, with the OFF arm on the same commit. No flip before that.

## Stage C: composition with MX (only if MX is CANDIDATE, or PARTIAL with its L bar passing; and RGR is PARTIAL or CANDIDATE)
Runs: the DR MX lines with `"recall_linked_recency": true` in `--brain-kw`, and the weekly with `--recall-linked-recency`.
Compared against MX's own `_scratch_dn/res_dr/`.
| # | bar | reference |
|---|---|---|
| C1 | choice independence (F6): the cp14 intact winner-good item set of MX+RGR differs from RGR-on-D's by <= 2 items | RGR-on-D |
| C2 | LL-R cp14 intact sum MX+RGR >= MX + 1 | MX |
| C3 | weekly as E3 | MX-W |
| C4 | identical share as E4 against MX, and DR's B-a / B-h bars re-read on MX+RGR (same bundle rules as DR_BARS) | MX |
| C5 | weight-carried passes on D's fixed 14 wrong-winner items: MX+RGR >= MX - 1 (RGR must not displace what MX's weights carry) | MX (DR M3) |
Label: **ADDITIVE** if C1-C5 pass. **COUPLED** if C1 fails (report as a finding; RGR then needs its own six-seed run on the
MX stack). **INTERFERES** if C2, C3 or C5 fails while RGR-on-D passed E1/E2.

## Caveats fixed in advance
- The offline LL-R set is the same set WN_DIAG read, so it is in-sample for the idea (rule D loses on (b)). The rule itself
  has no fitted constant (Z0, KAP and the assembly definition are reused), but the offline gain is not a held-out result.
  Stage E reuses the dev lives. Held-out evidence starts only at the six-seed / L-test step.
- The choice is seed-invariant given the store (WN_RECORD: identical winner classes on s42 and s102). For choice bars the
  independent units are the 3 life scripts, not seeds. Rows across seeds and checkpoints are not independent.
- LL-R differences of 1-4 items sit near the noise (DR_BARS: D vs DD p about .22). E2's +1 is a weak bar; CANDIDATE only
  buys the six-seed run.
- One weekly transcript per arm.
- This is a cued-recall repair. It cannot move uncued use, and no label here is progress on that milestone.
