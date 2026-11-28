# Life bars permutation null (6 seeds: [42, 43, 44, 100, 101, 102])

K=200 null replicates, inner permutations 300 (registered observed run: 10000), master seed 20261127. Labels shuffled within seed; life_bars scoring unmodified.

## Per bar

| bar | observed verdict | obs stat | null mean | null p95 | null p99 | frac_ge | rank | beyond p95 | beyond p99 | false-pass | rule (<=0.05, +-2 SE MC) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P0 | FAIL | 0.163 | 0.002 | 0.081 | 0.136 | 0.005 | 1 | True | True | 0.000 | n/a (not a p-value bar) |
| SAV-G | FAIL | 0.007 | -0.023 | 0.734 | 1.113 | 0.458 | 92 | False | False | 0.045 | inconclusive |
| SAV-dR | FAIL | 0.000 | 0.047 | 1.000 | 1.333 | 0.657 | 82 | False | False | 0.005 | n/a (not a p-value bar) |
| TRF-T4 | PASS | 1.207 | 0.015 | 0.353 | 0.493 | 0.005 | 1 | True | True | 0.050 | inconclusive |
| TRF-K | PASS | 0.178 | 0.014 | 0.528 | 0.653 | 0.293 | 59 | False | False | 0.525 | n/a (not a p-value bar) |
| TRF-C | PASS | 1.648 | 0.012 | 0.403 | 0.544 | 0.005 | 1 | True | True | 0.105 | n/a (not a p-value bar) |
| CUE-R | FAIL | -0.015 | -0.047 | 0.016 | 0.033 | 0.224 | 34 | False | False | 0.005 | yes |
| CUE-D | FAIL | 0.165 | 0.002 | 0.063 | 0.079 | 0.005 | 1 | True | True | 0.000 | n/a (not a p-value bar) |

## Composite verdicts (all label-dependent bars of the section PASS) - UPPER BOUND ONLY; the rule is applied per bar above

| section | observed | null false-pass rate | SE | rule (<=0.05, +-2 SE MC) |
|---|---|---|---|---|
| p0 | not PASS | 0.000 | 0.000 | yes |
| savings | not PASS | 0.005 | 0.005 | yes |
| transfer | PASS | 0.010 | 0.007 | yes |
| cue | not PASS | 0.000 | 0.000 | yes |
| all | not PASS | 0.000 | 0.000 | yes |

## Null distribution of the seed count (count: replicates)

- P0 (observed 0): {'0': 197, '1': 3}
- SAV-G (observed 3): {'0': 5, '1': 18, '2': 49, '3': 59, '4': 49, '5': 16, '6': 4}
- SAV-dR (observed 1): {'0': 136, '1': 55, '2': 9}
- TRF-T4 (observed 6): {'0': 2, '1': 15, '2': 51, '3': 60, '4': 45, '5': 25, '6': 2}
- TRF-K (observed -): {'None': 200}
- TRF-C (observed 5): {'0': 3, '1': 13, '2': 48, '3': 65, '4': 50, '5': 17, '6': 4}
- CUE-R (observed 1): {'0': 78, '1': 93, '2': 24, '3': 4, '4': 1}
- CUE-D (observed -): {'None': 200}
