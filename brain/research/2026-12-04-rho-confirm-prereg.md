# rho selection: out-of-sample check on six fresh lives (prereg, 12-04 ~08:10, before any of these lives exist)

From `2026-12-04-qcr-selection-diag.md` (amendment R LEAD, skeptics PARTLY x3). Bars FROZEN from s10: BAR 0.937,
MARGIN 0.2 (pretrained rho, K 8, native gain 0.5, A_TOKENS 12). Code frozen at the commit of this prereg
(`brain/experiments/qcr_diag.py`, reader `results/qcr/read.py --signal rho` with the bars read from this file, not refit).

## Lives
Six 4-day B lives from birth (night_trace configuration exactly: `--split dev --days 4 --full-probe-nights 4 --lang-guard
--sleep-trace ...`), seeds 42, 43, 44, 100, 101, 102 (the registered six), AWS g5, work dirs pulled (homes), ~$10.
The night-4 trunk homes are the test set; nothing is tuned on them.

## Read (per seed and pooled; told rows = H / rotating items with a telling; distinct items reported beside)
- Primary: told-row HIT with the frozen bars, against today's strength-weighted winner being a source (weighted HIT).
- LEAD-CONFIRMED (all): pooled rho HIT >= 2 x weighted HIT and >= weighted HIT + 8 over the six seeds; source wins rho on
  >= 70% of in-set told rows; told vs never-told AUROC >= 0.80 AND told vs near-dup AUROC >= 0.80; never-told false
  fires <= 3 of 18; >= 4 of 6 seeds with rho HIT > weighted HIT.
- FAIL (any): pooled rho HIT <= weighted HIT + 3; source wins <= 50% of in-set; told vs never-told AUROC <= 0.65.
- Anything else: report only.
- Reported: the lexical-copy control: for each told row, the best rho among in-set NON-source candidates whose episode
  text shares >= 1 content word with the question; distinct-item counts; nova / dan rows; live rho.
- A LEAD-CONFIRMED leads to the reply-level probe (native, sequential, slept synapses on and off, rho-selected fetch)
  on these six homes, then a `Brain(select="rho")` switch, default None, with its own prereg and skeptic.
