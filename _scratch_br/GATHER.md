# Broken-reply table: what is in it (generated from table.parquet / stats.json; definitions in PLAN.md)

Files: `table.parquet` (one row per reply instance, no reply text), `runs.jsonl` (per result file, per night), `stats.json`, `build.py`.
Rebuild: `PYTHONPATH=. <repo>/.venv/bin/python _scratch_br/build.py`.

Rows 30234 (26678 primary). Judged rows 13910, primary with a 0/1 verdict 10354. Result files 152 (30 byte-identical copies skipped).
Judged-row text equal to what the judge saw: {'True': 13908, 'False': 2} (the 2 False are pilot v1 rows).

## Judged replies per bundle (all rows; primary 0/1 rows; broken; proxy)

| bundle | judges | all rows | primary | broken | proxy | proxy agree | kappa |
|---|---|---|---|---|---|---|---|
| base | 3 | 480 | 480 | 0.469 | 0.233 | 0.66 | 0.297 |
| pilot-a2 | 3 | 100 | 100 | 0.33 | 0.18 | 0.79 | 0.463 |
| pilot | 2 | 100 | 0 | | | | |
| c6 | 3 | 1440 | 1440 | 0.139 | 0.14 | 0.822 | 0.26 |
| d2 | 3 | 720 | 720 | 0.242 | 0.122 | 0.744 | 0.162 |
| d3a | 3 | 1800 | 1800 | 0.174 | 0.119 | 0.802 | 0.214 |
| v2 | 3 | 1800 | 720 | 0.094 | 0.039 | 0.928 | 0.427 |
| d3b | 3 | 1440 | 1440 | 0.458 | 0.258 | 0.678 | 0.328 |
| cs | 3 | 1620 | 1260 | 0.695 | 0.503 | 0.77 | 0.539 |
| mg | 3 | 1620 | 900 | 0.587 | 0.272 | 0.557 | 0.178 |
| rm | 3 | 1710 | 990 | 0.478 | 0.235 | 0.707 | 0.4 |
| uc-dev1 | 3 | 504 | 360 | 0.339 | 0.228 | 0.617 | 0.07 |
| uc-scale1 | 3 | 576 | 144 | 0.521 | 0.375 | 0.715 | 0.436 |

## Primary rows per turn kind

| kind | rows | broken (judged only) | proxy |
|---|---|---|---|
| UU | 5696 | 0.411 | 0.257 |
| control | 2848 | 0.240 | 0.119 |
| cued | 1810 | 0.400 | 0.264 |
| inlife-R-direct | 254 |  | 0.268 |
| inlife-R-reworded | 71 |  | 0.338 |
| inlife-never | 95 |  | 0.200 |
| inlife-open-plain | 103 |  | 0.592 |
| inlife-open-relevant | 42 |  | 0.619 |
| inlife-open-self | 90 |  | 0.878 |
| lived-ask | 675 |  | 0.504 |
| lived-small | 2910 |  | 0.653 |
| lived-tell | 4391 |  | 0.603 |
| standard | 7693 |  | 0.283 |

## Proxy validity (primary judged rows)

| predictor | proxy rate | agree | precision | recall | kappa |
|---|---|---|---|---|---|
| proxy (fixed OR) | 0.22 | 0.744 | 0.739 | 0.45 | 0.393 |
| empty | 0.044 | 0.682 | 1.0 | 0.121 | 0.15 |
| short | 0.006 | 0.64 | 0.639 | 0.01 | 0.009 |
| user_voice | 0.13 | 0.662 | 0.59 | 0.212 | 0.149 |
| stock | 0.058 | 0.692 | 0.963 | 0.155 | 0.185 |
| first_person | 0.196 | 0.618 | 0.448 | 0.243 | 0.081 |
| think_only | 0.044 | 0.682 | 1.0 | 0.121 | 0.15 |

Judge broken rate 0.362; always-0 agreement 0.638. Judge flag re-judged across bundles on identical item text: agreement 0.962 over 8863 pairs (the ceiling; pairs are not independent).
**Verdict on the proxy: weak.** It misses more than half of judged-broken replies (recall above), so it is a lower bound, not a replacement for the judge.
`empty` and `stock` are high precision; `user_voice` is not. Post hoc (not preregistered): over bundle x arm cells (n=134 cells, all judged rows) proxy and judge broken rates correlate Pearson 0.74 / Spearman 0.82, so it ranks arms roughly, not levels.

## Descriptive cuts (post hoc, not preregistered; confounded by model, reader, round; do not read as causal)

- mode lived (lived = adapters trained over lived nights; probe-only = frozen-home harness): n 5386, broken 0.539, proxy 0.309
- mode probe-only (lived = adapters trained over lived nights; probe-only = frozen-home harness): n 4968, broken 0.170, proxy 0.125
- lived arm intact: n 1315, broken 0.586, proxy 0.315
- lived arm hippocampus-off: n 1135, broken 0.842, proxy 0.380
- lived arm consolidated-off: n 1045, broken 0.350, proxy 0.303
- lived arm both-off: n 1045, broken 0.374, proxy 0.301

## 40-day lives (L-dev-04 only; unjudged standard probes, intact arm, checkpoint 40, 50 probes each; proxy only)

| run | proxy | mean words |
|---|---|---|
| L-dev-04_off_s100@d1s | 0.52 | 12.5 |
| L-dev-04_off_s42@d1 | 0.64 | 11.4 |
| L-dev-04_off_s42@d1b | 0.6 | 10.4 |
| L-dev-04_off_s43@d1s | 0.3 | 10.8 |
| L-dev-04_off_s44@d1s | 0.52 | 12.3 |
| L-dev-04_on_s100@d1s | 0.18 | 13.7 |
| L-dev-04_on_s42@d1 | 0.56 | 13.3 |
| L-dev-04_on_s42@d1b | 0.2 | 11.7 |
| L-dev-04_on_s43@d1s | 0.14 | 16.4 |
| L-dev-04_on_s44@d1s | 0.2 | 16.0 |
| L-dev-04_s42@base | 0.2 | 11.7 |

## Norm / KL
No kept life result has `night_log`, so no per-night adapter norm or held-out KL (only pytest outputs have it). Per night the files give the
replay loss and the keep (KL-anchor, 3 texts) loss: in `table.parquet` (`night_*`) and `runs.jsonl`. The one recorded value, norm 979 and held-out KL 2.71
(d1b L-dev-04 on s42, night 29, `_scratch_mn/DIAGNOSIS.md`), is in `runs.jsonl` as `external_norm_kl`. `cortex_adapters.pt` files exist under brain_data;
recomputing norms from them was not done.

## Limits and deviations
- Judged rows are UU/control/cued probes only; standard probes, lived and in-life turns have no broken verdict (`broken` null).
- Lived judged data: eval seeds 42 and 102 only (c6, probe-only, has 43/44/100/101). Not a six-seed lived result. Dev lives 03/04/05 only.
- pilot (rubric v1) is ordered after pilot-a2, so it has no primary rows. Judge files parse as concatenated JSON.
- owner_rating key excluded. `ref:*` calibration rows excluded. pytest/smoke/killed files and re-labelled arm copies excluded.

## Rebuild 12-29 (ANALYSIS)
`build.py` gained an opt-in `BR_SIDE=<path>` side file (reply text + judge notes, row-aligned, not committed). The rebuild added 9 unjudged rows from the in-progress d1s `L-dev-04_on_s101` life (30243 rows); judged rows unchanged. Counts above are from the first build.
