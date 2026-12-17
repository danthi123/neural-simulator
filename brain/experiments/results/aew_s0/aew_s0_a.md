# AEW S0a, 2026-12-17

_report-only; cortex 1.5b; device cuda; seeds [42, 43]; data root /home/dant123/Projects/sim/_scratch/wt-mixday/brain_data_

**Verdict: STOP-a**

Rules: A-1: pooled median sibling a >= 2.0 x pooled median update a; A-2: per seed >= 2 of 3 update pairs below that seed's median sibling a; A-3: >= 70% of value rows with >= 1 competitor a > 0

pooled median sibling a 0.9319, update a 0.8571; share of value rows with a > 0 competitor 1

checks {'A-1': False, 'A-2': False, 'A-3': True}; per seed {"42": {"median_sibling": 0.9349221074953675, "update_below": 3, "A-2": true}, "43": {"median_sibling": 0.8212219875616331, "update_below": 0, "A-2": false}}

Note: A-3 is near-vacuous for these rows (the A_v input h = relu(.)^2 is nonnegative, so its cosines are >= 0, and a best-of-many-rows cosine is almost always > 0); kept as the doc's rule, not changed post hoc. Report-only margin (best episode a minus the median episode's best a), median per seed: {"42": 0.5101, "43": 0.4743}

| seed | pair | kind | a | a_k | a_v |
|---|---|---|---|---|---|
| 42 | admin / d05 | sibling | 0.923 | 0.9248 | 0.9211 |
| 42 | admin / u_job | update | 0.8889 | 0.8914 | 0.8863 |
| 42 | pixel / d06 | sibling | 0.9469 | 0.952 | 0.9418 |
| 42 | marguerite / d01 | sibling | 0.9759 | 0.9773 | 0.9746 |
| 42 | volvo / u_car | update | 0.7454 | 0.7634 | 0.7274 |
| 42 | u_city:old / u_city | update | 0.7465 | 0.7667 | 0.7264 |
| 42 | d05 / u_job | sibling | 0.8642 | 0.867 | 0.8613 |
| 43 | admin / u_job | update | 0.889 | 0.8887 | 0.8892 |
| 43 | pixel / d02 | sibling | 0.9869 | 0.9868 | 0.987 |
| 43 | marguerite / d01 | sibling | 0.9409 | 0.948 | 0.9337 |
| 43 | volvo / u_car | update | 0.8662 | 0.8806 | 0.8517 |
| 43 | volvo / d03 | sibling | 0.7016 | 0.7271 | 0.6761 |
| 43 | u_city:old / u_city | update | 0.848 | 0.8599 | 0.8362 |
| 43 | u_car / d03 | sibling | 0.6938 | 0.7196 | 0.668 |

## Engaged

```
{"seeds": {"42": {"rows": 241, "episodes": 17, "layers": 24, "row_entries": 11568, "rows_with_comp": 11568, "comp_total": 46272}, "43": {"rows": 242, "episodes": 17, "layers": 24, "row_entries": 11616, "rows_with_comp": 11616, "comp_total": 46464}}}
```
