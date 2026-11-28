# Life bars permutation null (6 seeds: [42, 43, 44, 100, 101, 102])

K=200 null replicates, inner permutations 300 (registered observed run: 10000), master seed 20261127. Labels shuffled within seed; life_bars scoring unmodified.

## Per bar

| bar | observed verdict | obs stat | null mean | null p95 | null p99 | frac_ge | rank | beyond p95 | beyond p99 | false-pass | rule (<=0.05, +-2 SE MC) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P0 | FAIL | 0.094 | 0.002 | 0.093 | 0.116 | 0.050 | 10 | True | False | 0.000 | n/a (not a p-value bar) |
| SAV-G | PASS | 0.765 | 0.013 | 0.748 | 1.047 | 0.055 | 11 | True | False | 0.050 | inconclusive |
| SAV-dR | FAIL | 1.167 | 0.032 | 1.167 | 1.500 | 0.075 | 6 | True | False | 0.025 | n/a (not a p-value bar) |
| TRF-T4 | PASS | 1.699 | 0.019 | 0.358 | 0.519 | 0.005 | 1 | True | True | 0.025 | inconclusive |
| TRF-K | PASS | 1.089 | 0.024 | 0.461 | 0.584 | 0.005 | 1 | True | True | 0.535 | n/a (not a p-value bar) |
| TRF-C | PASS | 1.983 | -0.002 | 0.420 | 0.609 | 0.005 | 1 | True | True | 0.120 | n/a (not a p-value bar) |
| CUE-R | FAIL | 0.016 | -0.055 | 0.016 | 0.048 | 0.060 | 10 | True | False | 0.000 | yes |
| CUE-D | FAIL | 0.283 | -0.007 | 0.063 | 0.102 | 0.005 | 1 | True | True | 0.000 | n/a (not a p-value bar) |

## Composite verdicts (all label-dependent bars of the section PASS) - UPPER BOUND ONLY; the rule is applied per bar above

| section | observed | null false-pass rate | SE | rule (<=0.05, +-2 SE MC) |
|---|---|---|---|---|
| p0 | not PASS | 0.000 | 0.000 | yes |
| savings | not PASS | 0.010 | 0.007 | yes |
| transfer | PASS | 0.000 | 0.000 | yes |
| cue | not PASS | 0.000 | 0.000 | yes |
| all | not PASS | 0.000 | 0.000 | yes |

## Null distribution of the seed count (count: replicates)

- P0 (observed 0): {'0': 195, '1': 5}
- SAV-G (observed 5): {'0': 5, '1': 19, '2': 53, '3': 48, '4': 53, '5': 18, '6': 4}
- SAV-dR (observed 3): {'0': 47, '1': 72, '2': 48, '3': 30, '4': 2, '5': 1}
- TRF-T4 (observed 6): {'0': 2, '1': 18, '2': 45, '3': 61, '4': 56, '5': 16, '6': 2}
- TRF-K (observed -): {'None': 200}
- TRF-C (observed 6): {'0': 6, '1': 16, '2': 45, '3': 63, '4': 46, '5': 24}
- CUE-R (observed 2): {'0': 85, '1': 86, '2': 27, '3': 2}
- CUE-D (observed -): {'None': 200}
