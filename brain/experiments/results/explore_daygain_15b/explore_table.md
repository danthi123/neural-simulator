# EXPLORE explore_daygain_15b

Question: At 1.5B, does any reinstatement gain let the day speak correct answers from fetched episodes, against the telling-in-context ceiling?

EXPLORE: a map, no prereg, pick rule or verdict; 12/12 jobs done; commit 4408a0e2467e, brain/ tree 72172e853707; smoke memcap 13 GB. Numbers only; read them, then decide the next step.

| variant | seed | model | gain | n_asked | same_n | same_right_fetch | same_key_hit | same_correct | same_correct_given_right_fetch | same_echo | para_n | para_right_fetch | para_key_hit | para_correct | para_correct_given_right_fetch | para_echo | off_n | off_right_fetch | off_key_hit | off_correct | off_correct_given_right_fetch | off_echo | ctx_n | ctx_right_fetch | ctx_key_hit | ctx_correct | ctx_correct_given_right_fetch | ctx_echo | seconds | job | params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| g1 | 10 | rwkv7-g1l-1.5b-20261031-ctx34304.pth | 1 | 36 | 36 | 19 | 17 | 3 | 3 | 19 | 36 | 4 | 3 | 2 | 2 | 2 | 36 | 0 | 0 | 0 | 0 | 8 | 36 | 36 | 25 | 25 | 25 | 0 | 457.6 | done | `--gain 1 --n-asked 36` |
| g1 | 11 | rwkv7-g1l-1.5b-20261031-ctx34304.pth | 1 | 36 | 36 | 18 | 15 | 3 | 3 | 19 | 36 | 7 | 5 | 2 | 2 | 5 | 36 | 0 | 0 | 0 | 0 | 10 | 36 | 36 | 25 | 25 | 25 | 0 | 403.6 | done | `--gain 1 --n-asked 36` |
| g1 | 12 | rwkv7-g1l-1.5b-20261031-ctx34304.pth | 1 | 36 | 36 | 17 | 16 | 3 | 3 | 18 | 36 | 3 | 2 | 1 | 1 | 3 | 36 | 0 | 0 | 0 | 0 | 8 | 36 | 36 | 28 | 28 | 28 | 0 | 397.8 | done | `--gain 1 --n-asked 36` |
| g2 | 10 | rwkv7-g1l-1.5b-20261031-ctx34304.pth | 2 | 36 | 36 | 19 | 15 | 1 | 1 | 15 | 36 | 4 | 3 | 1 | 1 | 6 | 36 | 0 | 0 | 0 | 0 | 8 | 36 | 36 | 25 | 25 | 25 | 0 | 416.8 | done | `--gain 2 --n-asked 36` |
| g2 | 11 | rwkv7-g1l-1.5b-20261031-ctx34304.pth | 2 | 36 | 36 | 18 | 13 | 1 | 1 | 15 | 36 | 7 | 5 | 2 | 2 | 7 | 36 | 0 | 0 | 0 | 0 | 10 | 36 | 36 | 25 | 25 | 25 | 0 | 406.1 | done | `--gain 2 --n-asked 36` |
| g2 | 12 | rwkv7-g1l-1.5b-20261031-ctx34304.pth | 2 | 36 | 36 | 17 | 14 | 0 | 0 | 16 | 36 | 3 | 2 | 1 | 1 | 4 | 36 | 0 | 0 | 0 | 0 | 8 | 36 | 36 | 28 | 28 | 28 | 0 | 473.9 | done | `--gain 2 --n-asked 36` |
| g4 | 10 | rwkv7-g1l-1.5b-20261031-ctx34304.pth | 4 | 36 | 36 | 19 | 16 | 1 | 1 | 4 | 36 | 4 | 3 | 1 | 1 | 2 | 36 | 0 | 0 | 0 | 0 | 8 | 36 | 36 | 25 | 25 | 25 | 0 | 428.1 | done | `--gain 4 --n-asked 36` |
| g4 | 11 | rwkv7-g1l-1.5b-20261031-ctx34304.pth | 4 | 36 | 36 | 18 | 16 | 0 | 0 | 8 | 36 | 7 | 5 | 2 | 2 | 4 | 36 | 0 | 0 | 0 | 0 | 10 | 36 | 36 | 25 | 25 | 25 | 0 | 431.2 | done | `--gain 4 --n-asked 36` |
| g4 | 12 | rwkv7-g1l-1.5b-20261031-ctx34304.pth | 4 | 36 | 36 | 17 | 14 | 1 | 1 | 5 | 36 | 3 | 2 | 1 | 1 | 4 | 36 | 0 | 0 | 0 | 0 | 8 | 36 | 36 | 28 | 28 | 28 | 0 | 486 | done | `--gain 4 --n-asked 36` |
| g6 | 10 | rwkv7-g1l-1.5b-20261031-ctx34304.pth | 6 | 36 | 36 | 19 | 13 | 4 | 4 | 5 | 36 | 4 | 3 | 1 | 1 | 3 | 36 | 0 | 0 | 0 | 0 | 8 | 36 | 36 | 25 | 25 | 25 | 0 | 413 | done | `--gain 6 --n-asked 36` |
| g6 | 11 | rwkv7-g1l-1.5b-20261031-ctx34304.pth | 6 | 36 | 36 | 18 | 15 | 4 | 4 | 9 | 36 | 7 | 5 | 2 | 2 | 3 | 36 | 0 | 0 | 0 | 0 | 10 | 36 | 36 | 25 | 25 | 25 | 0 | 414.5 | done | `--gain 6 --n-asked 36` |
| g6 | 12 | rwkv7-g1l-1.5b-20261031-ctx34304.pth | 6 | 36 | 36 | 17 | 11 | 2 | 2 | 7 | 36 | 3 | 2 | 0 | 0 | 3 | 36 | 0 | 0 | 0 | 0 | 8 | 36 | 36 | 28 | 28 | 28 | 0 | 466.9 | done | `--gain 6 --n-asked 36` |
