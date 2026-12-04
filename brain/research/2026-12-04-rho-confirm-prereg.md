# rho selection: out-of-sample check on six fresh lives (prereg, 12-04, before any of these lives exist)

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

## Reply-level step (pre-stated now, 12-04, run only after LEAD-CONFIRMED; `brain/experiments/rho_reply_probe.py`)
On the six night-4 trunk homes, the life's own n4 battery (`life.probe`) with the hippocampus's question recall replaced
by rho selection (raw-S0 top 8, pretrained rho, frozen bars; no fire -> no recall; other recalls unchanged). Arms:
INTACT (native), RHO (rho fetch, slept synapses on), RHOA0 (rho fetch, slept off), RHOA0F (rho fetch, slept off, each told
question from a fresh conversation), A0 (native, slept off).
- REPLY-LEAD (>= 4 of 6 seeds): RHO or RHOA0 listener-voice right on told items >= INTACT + 2, with content >= INTACT - 1,
  open intrusions <= INTACT and never-told false answers <= INTACT. RHOA0F reported as the fresh-question bound.
- REPLY-KILL: every rho arm's content <= INTACT - 3 on >= 4 of 6 seeds.
- Anything else: report only. A REPLY-LEAD leads to a `Brain(select="rho")` switch (default None), its own prereg with a
  lived-conversation read (whole transcripts) and a skeptic.

## Exploratory preview, NOT the registered read (12-04, the DEV homes s10-12 the signal was found on; W 3090)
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

## Out-of-sample result (12-04, six fresh 4-day B lives s42-102, AWS g5 -> W 3090; `brain/experiments/results/rho6/`): ANYTHING ELSE
Frozen bars (BAR 0.937, MARGIN 0.2). `read_confirm.txt`:
| seed | rho HIT (bars) | weighted winner a source | in-set told rows | rho winner a source | never-told fires |
|---|---|---|---|---|---|
| s42 | 4 | 4 | 5 | 5 | 0/3 |
| s43 | 3 | 3 | 5 | 5 | 0/3 |
| s44 | 3 | 1 | 5 | 4 | 0/3 |
| s100 | 4 | 2 | 5 | 5 | 1/3 |
| s101 | 3 | 2 | 5 | 5 | 0/3 |
| s102 | 2 | 1 | 5 | 5 | 0/3 |
| pooled | 19 | 13 | 30 | 29 (97%) | 1/18 |
AUROC told vs never-told 0.884, told vs near-dup 0.780; seeds with rho HIT > weighted 4/6; distinct told items 15
(8 with a rho HIT); lexical-copy control 4/4 rows (source rho above the best word-sharing wrong candidate).
- By the letter: ANYTHING ELSE. LEAD-CONFIRMED needs rho HIT >= 2 x 13 = 26 (19) and near-dup AUROC >= 0.80 (0.780);
  FAIL lines not met (19 > 13 + 3; source wins 97%; never-told AUROC 0.884).
- Reported (not a bar; the pre-stated primary compared rho WITH bars against the weighted winner WITHOUT bars, an uneven
  pair that was stated before data and stands): like-for-like winner-is-a-source is rho 29 vs weighted 13 of 36 told
  rows; 10 of rho's 29 source wins are blocked by the frozen bars (fitted on one dev seed). The ranking generalizes; the
  firing bar does not.
- Per the prereg, the reply-level step (LEAD-CONFIRMED only) does not run as a registered read. Next: a firing rule that is
  not fitted on the test homes (e.g. a null from the brain's own non-told turns), tested on fresh lives; these six homes
  are now spent for bar choice.
- Skeptic (sonnet, fresh context, lens block): PARTLY; narrowed: (1) the fair comparison for rho's OWN value is the raw-S0
  top-1 inside the same candidate set: raw-S0 top-1 is a source on 25 / 36 told rows, rho on 29 / 36 (+4); most of the
  gap to the weighted winner (13 / 36) comes from dropping the strength weighting, not from rho. (2) Effective n: 15
  distinct items; pixel, admin, marguerite, volvo recur in every life with identical rho (replicates); marguerite + volvo
  give 12 of the 19 HITs; on the 24 rotating rows rho HIT 6 vs weighted 7 (-1) and rho source wins 11 vs 7. (3) The
  lexical-copy control covers 4 / 36 rows: underpowered. (4) "The ranking generalizes; the firing bar does not" was too
  strong and is withdrawn. Lives valid (4 nights, B config, dev split); hosts AWS ip-172-31-* (lives) and W (read).
- Reading (narrowed): out of sample, most of the selection gain comes from ranking by raw similarity instead of the
  strength-weighted score (25 vs 13 of 36); rho adds a few rows on top (+4) on mostly repeated items. The binding pieces
  are the strength weighting and the firing rule, both of which killed raw ranking before (11-20, 12-04: firing still
  goes through the weighted score). Not a confirmation of rho; no switch.
