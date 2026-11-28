# Life bars permutation null (6 seeds: [42, 43, 44, 100, 101, 102])

K=200 null replicates, inner permutations 300 (registered observed run: 10000), master seed 20261127. Labels shuffled within seed; life_bars scoring unmodified.

## Per bar

| bar | observed verdict | obs stat | null mean | null p95 | null p99 | frac_ge | rank | beyond p95 | beyond p99 | false-pass | rule (<=0.05, +-2 SE MC) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P0 | FAIL | 0.101 | 0.005 | 0.104 | 0.119 | 0.065 | 13 | False | False | 0.000 | n/a (not a p-value bar) |
| SAV-G | FAIL | 0.046 | -0.035 | 0.414 | 0.551 | 0.433 | 87 | False | False | 0.020 | inconclusive |
| SAV-dR | FAIL | 0.667 | -0.087 | 1.017 | 1.670 | 0.244 | 27 | False | False | 0.020 | n/a (not a p-value bar) |
| TRF-T4 | PASS | 0.705 | 0.009 | 0.233 | 0.359 | 0.005 | 1 | True | True | 0.035 | inconclusive |
| TRF-K | PASS | 0.336 | 0.007 | 0.334 | 0.442 | 0.055 | 11 | True | False | 0.515 | n/a (not a p-value bar) |
| TRF-C | PASS | 1.142 | -0.001 | 0.294 | 0.394 | 0.005 | 1 | True | True | 0.080 | n/a (not a p-value bar) |
| CUE-R | PASS | 0.108 | -0.056 | 0.015 | 0.048 | 0.005 | 1 | True | True | 0.000 | yes |
| CUE-D | FAIL | 0.370 | -0.002 | 0.071 | 0.095 | 0.005 | 1 | True | True | 0.000 | n/a (not a p-value bar) |

## Composite verdicts (all label-dependent bars of the section PASS) - UPPER BOUND ONLY; the rule is applied per bar above

| section | observed | null false-pass rate | SE | rule (<=0.05, +-2 SE MC) |
|---|---|---|---|---|
| p0 | not PASS | 0.000 | 0.000 | yes |
| savings | not PASS | 0.005 | 0.005 | yes |
| transfer | PASS | 0.010 | 0.007 | yes |
| cue | not PASS | 0.000 | 0.000 | yes |
| all | not PASS | 0.000 | 0.000 | yes |

## Null distribution of the seed count (count: replicates)

- P0 (observed 0): {'0': 151, '1': 43, '2': 6}
- SAV-G (observed 3): {'0': 5, '1': 28, '2': 45, '3': 59, '4': 47, '5': 13, '6': 3}
- SAV-dR (observed 3): {'0': 38, '1': 75, '2': 54, '3': 30, '4': 3}
- TRF-T4 (observed 6): {'0': 5, '1': 14, '2': 46, '3': 65, '4': 43, '5': 23, '6': 4}
- TRF-K (observed -): {'None': 200}
- TRF-C (observed 6): {'0': 3, '1': 13, '2': 46, '3': 70, '4': 52, '5': 16}
- CUE-R (observed 5): {'0': 78, '1': 85, '2': 33, '3': 4}
- CUE-D (observed -): {'None': 200}
