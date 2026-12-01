# EXPLORE explore_dayscale

Question: At which cortex scale does the lived day SPEAK a correct answer from a correctly reinstated episode (correct_answer, 36 asked of 48 told)?

EXPLORE: a map, no prereg, pick rule or verdict; 9/9 jobs done; commit 553bd7e08521, brain/ tree ff7feb376e72; smoke memcap 13 GB. Numbers only; read them, then decide the next step.

| variant | seed | model | n_asked | same_n | same_right_fetch | same_key_hit | same_correct | same_correct_given_right_fetch | same_echo | para_n | para_right_fetch | para_key_hit | para_correct | para_correct_given_right_fetch | para_echo | off_n | off_right_fetch | off_key_hit | off_correct | off_correct_given_right_fetch | off_echo | seconds | job | params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m01b | 10 | rwkv7-g1d-0.1b-20260129-ctx8192.pth | 36 | 36 | 29 | 19 | 3 | 3 | 6 | 36 | 16 | 14 | 4 | 4 | 3 | 36 | 0 | 0 | 0 | 0 | 11 | 52.3 | done | `--n-asked 36` |
| m01b | 11 | rwkv7-g1d-0.1b-20260129-ctx8192.pth | 36 | 36 | 27 | 20 | 5 | 5 | 5 | 36 | 13 | 10 | 4 | 4 | 1 | 36 | 0 | 0 | 0 | 0 | 10 | 43.2 | done | `--n-asked 36` |
| m01b | 12 | rwkv7-g1d-0.1b-20260129-ctx8192.pth | 36 | 36 | 28 | 20 | 4 | 4 | 6 | 36 | 14 | 13 | 4 | 4 | 3 | 36 | 0 | 0 | 0 | 0 | 11 | 44.9 | done | `--n-asked 36` |
| m04b | 10 | rwkv7-g1d-0.4b-20260210-ctx8192.pth | 36 | 36 | 5 | 5 | 3 | 3 | 2 | 36 | 1 | 1 | 1 | 1 | 0 | 36 | 0 | 0 | 0 | 0 | 5 | 135.3 | done | `--model $HOME/brain-lane/models/rwkv7-g1d-0.4b-20260210-ctx8192.pth --n-asked 36` |
| m04b | 11 | rwkv7-g1d-0.4b-20260210-ctx8192.pth | 36 | 36 | 4 | 4 | 2 | 2 | 1 | 36 | 0 | 0 | 0 | 0 | 0 | 36 | 0 | 0 | 0 | 0 | 4 | 115.7 | done | `--model $HOME/brain-lane/models/rwkv7-g1d-0.4b-20260210-ctx8192.pth --n-asked 36` |
| m04b | 12 | rwkv7-g1d-0.4b-20260210-ctx8192.pth | 36 | 36 | 6 | 6 | 3 | 3 | 4 | 36 | 2 | 2 | 1 | 1 | 1 | 36 | 0 | 0 | 0 | 0 | 5 | 121.5 | done | `--model $HOME/brain-lane/models/rwkv7-g1d-0.4b-20260210-ctx8192.pth --n-asked 36` |
| m15b | 10 | rwkv7-g1l-1.5b-20261031-ctx34304.pth | 36 | 36 | 19 | 16 | 1 | 1 | 4 | 36 | 4 | 3 | 1 | 1 | 2 | 36 | 0 | 0 | 0 | 0 | 8 | 378.8 | done | `--model $HOME/brain-lane/models/rwkv7-g1l-1.5b-20261031-ctx34304.pth --n-asked 36` |
| m15b | 11 | rwkv7-g1l-1.5b-20261031-ctx34304.pth | 36 | 36 | 18 | 16 | 0 | 0 | 8 | 36 | 7 | 5 | 2 | 2 | 4 | 36 | 0 | 0 | 0 | 0 | 10 | 435.9 | done | `--model $HOME/brain-lane/models/rwkv7-g1l-1.5b-20261031-ctx34304.pth --n-asked 36` |
| m15b | 12 | rwkv7-g1l-1.5b-20261031-ctx34304.pth | 36 | 36 | 17 | 14 | 1 | 1 | 5 | 36 | 3 | 2 | 1 | 1 | 4 | 36 | 0 | 0 | 0 | 0 | 8 | 377.8 | done | `--model $HOME/brain-lane/models/rwkv7-g1l-1.5b-20261031-ctx34304.pth --n-asked 36` |
