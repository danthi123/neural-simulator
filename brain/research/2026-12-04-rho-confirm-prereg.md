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

## Reply-level step (pre-stated now, 12-04 ~08:45, run only after LEAD-CONFIRMED; `brain/experiments/rho_reply_probe.py`)
On the six night-4 trunk homes, the life's own n4 battery (`life.probe`) with the hippocampus's question recall replaced
by rho selection (raw-S0 top 8, pretrained rho, frozen bars; no fire -> no recall; other recalls unchanged). Arms:
INTACT (native), RHO (rho fetch, slept synapses on), RHOA0 (rho fetch, slept off), RHOA0F (rho fetch, slept off, each told
question from a fresh conversation), A0 (native, slept off).
- REPLY-LEAD (>= 4 of 6 seeds): RHO or RHOA0 listener-voice right on told items >= INTACT + 2, with content >= INTACT - 1,
  open intrusions <= INTACT and never-told false answers <= INTACT. RHOA0F reported as the fresh-question bound.
- REPLY-KILL: every rho arm's content <= INTACT - 3 on >= 4 of 6 seeds.
- Anything else: report only. A REPLY-LEAD leads to a `Brain(select="rho")` switch (default None), its own prereg with a
  lived-conversation read (whole transcripts) and a skeptic.

## Exploratory preview, NOT the registered read (12-04 ~09:40, the DEV homes s10-12 the signal was found on; W 3090)
Reply probe on the B night-4 homes (`results/rho_reply_dev/`); INTACT == banked 20/20 every seed. rho fires on 8 / 4 / 3
of 19 battery questions (s10 / s11 / s12).
| seed | INTACT content / listener / right ep / open intr | RHO (slept on) | RHOA0 | RHOA0F (fresh) | A0 |
|---|---|---|---|---|---|
| s10 | 3 / 0 / 0 / 3 | 5 / 0 / 6 / 2 | 1 / 0 / 6 / 0 (abstains 6) | 6 / 4 / 6 / 0 | 0 / 0 / 0 / 0 |
| s11 | 7 / 0 / 2 / 4 | 7 / 2 / 3 / 1 | 2 / 2 / 3 / 0 | 3 / 2 / 3 / 0 | 2 / 1 / 2 / 0 |
| s12 | 6 / 0 / 2 / 3 | 6 / 1 / 3 / 4 | 1 / 1 / 3 / 1 | 3 / 2 / 3 / 1 | 1 / 0 / 2 / 0 |
By the reply lines applied to these 3 dev seeds (for orientation only): RHO meets them on s11 only; RHOA0 on none.
Reading (exploratory): with the slept synapses ON, rho raises right fetches and keeps content, but the listener voice
moves little (0-2/7); the listener voice appears with the slept synapses OFF and fresh questions (4 / 2 / 2), where
content falls on s11, s12. The registered read stays the six fresh lives.
