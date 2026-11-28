# KP vs B (test2 prereg sections 4-5, `life_compare.py`)

Mode: registered. Seeds scored over: [42, 43, 44, 100, 101, 102]; >= rule need 5/6. UNDEFINED seeds (neither pass nor fail): none. Arm missing or ended early (scored on completed nights; not passing where a later night is needed): none. Unpaired lives: none. Ignored lives (seed not expected): none.

Primary: {'LG-P1': 'PASS', 'LG-P2': 'PASS'}. Guards: {'G1': 'PASS', 'G2a': 'PASS', 'G2b': 'PASS', 'G3': 'FAIL', 'G4': 'PASS'}.


| seed | side | split | device | provenance | completed nights | model | days | brain_kw |
|---|---|---|---|---|---|---|---|---|
| 42 | arm | test2 | cuda | cuda_precision=cuda fp16, torch=2.7.0+cu128, torch_cuda=12.8, gpu_name=NVIDIA A10G, tf32_matmul=True, tf32_cudnn=True, code_commit=d965bc716b2bf600f450dc6d6dd748db66993d29, aws_ami_id=ami-012ba162b9cd2729c | 15 | rwkv7-g1l-1.5b-20261031-ctx34304 | 15 | {"keep_bank": "prior", "sleep_seed": 42} |
| 42 | b | test2 | cuda | cuda_precision=cuda fp16, torch=2.7.0+cu128, torch_cuda=12.8, gpu_name=NVIDIA A10G, tf32_matmul=True, tf32_cudnn=True, code_commit=d965bc716b2bf600f450dc6d6dd748db66993d29, aws_ami_id=ami-012ba162b9cd2729c | 15 | rwkv7-g1l-1.5b-20261031-ctx34304 | 15 | {"sleep_seed": 42} |
| 43 | arm | test2 | cuda | cuda_precision=cuda fp16, torch=2.7.0+cu128, torch_cuda=12.8, gpu_name=NVIDIA A10G, tf32_matmul=True, tf32_cudnn=True, code_commit=d965bc716b2bf600f450dc6d6dd748db66993d29, aws_ami_id=ami-012ba162b9cd2729c | 15 | rwkv7-g1l-1.5b-20261031-ctx34304 | 15 | {"keep_bank": "prior", "sleep_seed": 43} |
| 43 | b | test2 | cuda | cuda_precision=cuda fp16, torch=2.7.0+cu128, torch_cuda=12.8, gpu_name=NVIDIA A10G, tf32_matmul=True, tf32_cudnn=True, code_commit=d965bc716b2bf600f450dc6d6dd748db66993d29, aws_ami_id=ami-012ba162b9cd2729c | 15 | rwkv7-g1l-1.5b-20261031-ctx34304 | 15 | {"sleep_seed": 43} |
| 44 | arm | test2 | cuda | cuda_precision=cuda fp16, torch=2.7.0+cu128, torch_cuda=12.8, gpu_name=NVIDIA A10G, tf32_matmul=True, tf32_cudnn=True, code_commit=d965bc716b2bf600f450dc6d6dd748db66993d29, aws_ami_id=ami-012ba162b9cd2729c | 15 | rwkv7-g1l-1.5b-20261031-ctx34304 | 15 | {"keep_bank": "prior", "sleep_seed": 44} |
| 44 | b | test2 | cuda | cuda_precision=cuda fp16, torch=2.7.0+cu128, torch_cuda=12.8, gpu_name=NVIDIA A10G, tf32_matmul=True, tf32_cudnn=True, code_commit=d965bc716b2bf600f450dc6d6dd748db66993d29, aws_ami_id=ami-012ba162b9cd2729c | 15 | rwkv7-g1l-1.5b-20261031-ctx34304 | 15 | {"sleep_seed": 44} |
| 100 | arm | test2 | cuda | cuda_precision=cuda fp16, torch=2.7.0+cu128, torch_cuda=12.8, gpu_name=NVIDIA A10G, tf32_matmul=True, tf32_cudnn=True, code_commit=d965bc716b2bf600f450dc6d6dd748db66993d29, aws_ami_id=ami-012ba162b9cd2729c | 15 | rwkv7-g1l-1.5b-20261031-ctx34304 | 15 | {"keep_bank": "prior", "sleep_seed": 100} |
| 100 | b | test2 | cuda | cuda_precision=cuda fp16, torch=2.7.0+cu128, torch_cuda=12.8, gpu_name=NVIDIA A10G, tf32_matmul=True, tf32_cudnn=True, code_commit=d965bc716b2bf600f450dc6d6dd748db66993d29, aws_ami_id=ami-012ba162b9cd2729c | 15 | rwkv7-g1l-1.5b-20261031-ctx34304 | 15 | {"sleep_seed": 100} |
| 101 | arm | test2 | cuda | cuda_precision=cuda fp16, torch=2.7.0+cu128, torch_cuda=12.8, gpu_name=NVIDIA A10G, tf32_matmul=True, tf32_cudnn=True, code_commit=d965bc716b2bf600f450dc6d6dd748db66993d29, aws_ami_id=ami-012ba162b9cd2729c | 15 | rwkv7-g1l-1.5b-20261031-ctx34304 | 15 | {"keep_bank": "prior", "sleep_seed": 101} |
| 101 | b | test2 | cuda | cuda_precision=cuda fp16, torch=2.7.0+cu128, torch_cuda=12.8, gpu_name=NVIDIA A10G, tf32_matmul=True, tf32_cudnn=True, code_commit=d965bc716b2bf600f450dc6d6dd748db66993d29, aws_ami_id=ami-012ba162b9cd2729c | 15 | rwkv7-g1l-1.5b-20261031-ctx34304 | 15 | {"sleep_seed": 101} |
| 102 | arm | test2 | cuda | cuda_precision=cuda fp16, torch=2.7.0+cu128, torch_cuda=12.8, gpu_name=NVIDIA A10G, tf32_matmul=True, tf32_cudnn=True, code_commit=d965bc716b2bf600f450dc6d6dd748db66993d29, aws_ami_id=ami-012ba162b9cd2729c | 15 | rwkv7-g1l-1.5b-20261031-ctx34304 | 15 | {"keep_bank": "prior", "sleep_seed": 102} |
| 102 | b | test2 | cuda | cuda_precision=cuda fp16, torch=2.7.0+cu128, torch_cuda=12.8, gpu_name=NVIDIA A10G, tf32_matmul=True, tf32_cudnn=True, code_commit=d965bc716b2bf600f450dc6d6dd748db66993d29, aws_ami_id=ami-012ba162b9cd2729c | 15 | rwkv7-g1l-1.5b-20261031-ctx34304 | 15 | {"sleep_seed": 102} |

## LG-P1: lang_guard.kl night 15 (arm < B per seed; pooled arm <= 0.5 x B)

| seed | KP KL | B KL | pass |
|---|---|---|---|
| 42 | 0.3754 | 2.0275 | True |
| 43 | 0.3739 | 2.4097 | True |
| 44 | 0.3733 | 2.0833 | True |
| 100 | 0.5280 | 2.4774 | True |
| 101 | 0.3376 | 2.1695 | True |
| 102 | 0.3964 | 2.2656 | True |

Count 6/6 (need 5); sign-flip p (one-sided, arm better, reported) 0.0156 over 6 seeds; **LG-P1: PASS**

Pooled (mean over seeds) KP 0.3974 vs B 2.2388, ratio 0.178, half of B 1.1194, pooled ok True.

## LG-P1 (night 10, reported): lang_guard.kl night 10 (arm < B per seed; pooled arm <= 0.5 x B)

| seed | KP KL | B KL | pass |
|---|---|---|---|
| 42 | 0.2427 | 1.2589 | True |
| 43 | 0.2848 | 1.5367 | True |
| 44 | 0.2861 | 1.4580 | True |
| 100 | 0.3326 | 1.8470 | True |
| 101 | 0.2297 | 1.5376 | True |
| 102 | 0.3013 | 1.6762 | True |

Count 6/6 (need 5); sign-flip p (one-sided, arm better, reported) 0.0156 over 6 seeds; LG-P1 (night 10, reported): PASS (reported, not a bar)

Pooled (mean over seeds) KP 0.2795 vs B 1.5524, ratio 0.180, half of B 0.7762, pooled ok True.

## LG-P2: NLL_arm(n15) - NLL_B(n1) <= 0.5 x (NLL_B(n15) - NLL_B(n1))

| seed | KP NLL n15 | KP own n1 | B n1 | B n15 | KP rise | 0.5 x B rise | pass |
|---|---|---|---|---|---|---|---|
| 42 | 2.270 | 1.986 | 2.010 | 3.781 | 0.260 | 0.886 | True |
| 43 | 2.229 | 1.947 | 2.000 | 4.128 | 0.230 | 1.064 | True |
| 44 | 2.245 | 1.966 | 2.002 | 3.907 | 0.243 | 0.953 | True |
| 100 | 2.304 | 2.006 | 2.018 | 4.218 | 0.286 | 1.100 | True |
| 101 | 2.182 | 1.978 | 1.989 | 3.924 | 0.192 | 0.967 | True |
| 102 | 2.241 | 2.011 | 2.024 | 4.006 | 0.218 | 0.991 | True |

Count 6/6 (need 5); sign-flip p (one-sided, arm better, reported) 0.0156 over 6 seeds; **LG-P2: PASS**

## LG-P2 (night 10, reported): NLL_arm(n10) - NLL_B(n1) <= 0.5 x (NLL_B(n10) - NLL_B(n1))

| seed | KP NLL n10 | KP own n1 | B n1 | B n10 | KP rise | 0.5 x B rise | pass |
|---|---|---|---|---|---|---|---|
| 42 | 2.093 | 1.986 | 2.010 | 3.034 | 0.083 | 0.512 | True |
| 43 | 2.107 | 1.947 | 2.000 | 3.304 | 0.108 | 0.652 | True |
| 44 | 2.187 | 1.966 | 2.002 | 3.120 | 0.185 | 0.559 | True |
| 100 | 2.125 | 2.006 | 2.018 | 3.558 | 0.107 | 0.770 | True |
| 101 | 2.092 | 1.978 | 1.989 | 3.312 | 0.103 | 0.661 | True |
| 102 | 2.171 | 2.011 | 2.024 | 3.515 | 0.147 | 0.746 | True |

Count 6/6 (need 5); sign-flip p (one-sided, arm better, reported) 0.0156 over 6 seeds; LG-P2 (night 10, reported): PASS (reported, not a bar)

## LG-FIX: the arm's own n15 KL <= 2x n1 ('language-drift defect fixed')

| seed | KL n1 | KL n15 | ratio | pass |
|---|---|---|---|---|
| 42 | 0.0752 | 0.3754 | 4.9947 | False |
| 43 | 0.0658 | 0.3739 | 5.6782 | False |
| 44 | 0.0628 | 0.3733 | 5.9408 | False |
| 100 | 0.0975 | 0.5280 | 5.4172 | False |
| 101 | 0.0646 | 0.3376 | 5.2297 | False |
| 102 | 0.0941 | 0.3964 | 4.2128 | False |

Count 0/6 (need 5); LG-FIX: FAIL (reported, not a bar)

## G1: H hippocampus-off nights 5-15, mean of 6 (arm >= B - 1.0)

| seed | KP | B | diff | pass |
|---|---|---|---|---|
| 42 | 2.364 | 1.909 | 0.455 | True |
| 43 | 3.273 | 2.818 | 0.455 | True |
| 44 | 2.273 | 1.727 | 0.545 | True |
| 100 | 4.818 | 1.636 | 3.182 | True |
| 101 | 1.727 | 2.091 | -0.364 | True |
| 102 | 3.727 | 2.273 | 1.455 | True |

Count 6/6 (need 5); sign-flip p (one-sided, arm better, reported) 0.0312 over 6 seeds; **G1: PASS**

Pooled KP 3.030 vs B 2.076.

## G2a: hippocampus-off day-1-2 recall, nights 1-4, rate x 6 (arm >= B - 1.0)

| seed | KP k/n | KP x6 | B k/n | B x6 | diff | pass |
|---|---|---|---|---|---|---|
| 42 | 19/29 | 3.93 | 20/29 | 4.14 | -0.21 | True |
| 43 | 22/29 | 4.55 | 19/29 | 3.93 | 0.62 | True |
| 44 | 21/29 | 4.34 | 23/29 | 4.76 | -0.41 | True |
| 100 | 24/29 | 4.97 | 19/29 | 3.93 | 1.03 | True |
| 101 | 11/30 | 2.20 | 14/30 | 2.80 | -0.60 | True |
| 102 | 24/30 | 4.80 | 19/30 | 3.80 | 1.00 | True |

Count 6/6 (need 5); sign-flip p (one-sided, arm better, reported) 0.2344 over 6 seeds; **G2a: PASS**

## G2b: hippocampus-off day-1-2 recall, nights 5-15, rate x 6 (arm >= B - 1.0)

| seed | KP k/n | KP x6 | B k/n | B x6 | diff | pass |
|---|---|---|---|---|---|---|
| 42 | 30/76 | 2.37 | 23/76 | 1.82 | 0.55 | True |
| 43 | 41/75 | 3.28 | 33/75 | 2.64 | 0.64 | True |
| 44 | 26/74 | 2.11 | 22/74 | 1.78 | 0.32 | True |
| 100 | 60/74 | 4.86 | 18/74 | 1.46 | 3.41 | True |
| 101 | 21/75 | 1.68 | 26/75 | 2.08 | -0.40 | True |
| 102 | 45/73 | 3.70 | 27/73 | 2.22 | 1.48 | True |

Count 6/6 (need 5); sign-flip p (one-sided, arm better, reported) 0.0469 over 6 seeds; **G2b: PASS**

## G2 n1-15 (reported): hippocampus-off day-1-2 recall, nights 1-15, rate x 6 (arm >= B - 1.0)

| seed | KP k/n | KP x6 | B k/n | B x6 | diff | pass |
|---|---|---|---|---|---|---|
| 42 | 49/105 | 2.80 | 43/105 | 2.46 | 0.34 | True |
| 43 | 63/104 | 3.63 | 52/104 | 3.00 | 0.63 | True |
| 44 | 47/103 | 2.74 | 45/103 | 2.62 | 0.12 | True |
| 100 | 84/103 | 4.89 | 37/103 | 2.16 | 2.74 | True |
| 101 | 32/105 | 1.83 | 40/105 | 2.29 | -0.46 | True |
| 102 | 69/103 | 4.02 | 46/103 | 2.68 | 1.34 | True |

Count 6/6 (need 5); sign-flip p (one-sided, arm better, reported) 0.0625 over 6 seeds; G2 n1-15 (reported): PASS (reported, not a bar)

## G3: collapse seeds-ever per probe arm (arm <= B and <= 3)

| probe arm | KP seeds-ever | B seeds-ever | KP max share per seed | B max share per seed | ok |
|---|---|---|---|---|---|
| both-off | 0 | 0 | 42:0.06, 43:0.06, 44:0.06, 100:0.06, 101:0.06, 102:0.06 | 42:0.06, 43:0.06, 44:0.06, 100:0.06, 101:0.06, 102:0.06 | True |
| consolidated-off | 1 | 2 | 42:0.06, 43:0.50, 44:0.10, 100:0.06, 101:0.06, 102:0.11 | 42:0.06, 43:0.50, 44:0.06, 100:0.06, 101:0.15, 102:0.55 | True |
| hippocampus-off | 1 | 3 | 42:0.06, 43:0.10, 44:0.55, 100:0.10, 101:0.06, 102:0.15 | 42:0.50, 43:0.30, 44:0.25, 100:0.55, 101:0.40, 102:0.30 | True |
| intact | 4 | 3 | 42:0.50, 43:0.55, 44:0.55, 100:0.30, 101:0.55, 102:0.15 | 42:0.30, 43:0.35, 44:0.25, 100:0.45, 101:0.45, 102:0.55 | False |
| intact-frozen | 3 | 3 | 42:0.50, 43:0.50, 44:0.55, 100:0.30, 101:0.11, 102:0.15 | 42:0.50, 43:0.35, 44:0.25, 100:0.45, 101:0.40, 102:0.35 | True |

**G3: FAIL**

## G4: stock leak n10+15, arm not higher than B (per seed and pooled)

### all rows

| seed | KP k/n | KP share | B k/n | B share | pass |
|---|---|---|---|---|---|
| 42 | 0/164 | 0.000 | 20/164 | 0.122 | True |
| 43 | 13/164 | 0.079 | 30/164 | 0.183 | True |
| 44 | 0/164 | 0.000 | 41/164 | 0.250 | True |
| 100 | 20/164 | 0.122 | 46/164 | 0.280 | True |
| 101 | 0/164 | 0.000 | 49/164 | 0.299 | True |
| 102 | 0/164 | 0.000 | 45/164 | 0.274 | True |

Count 6/6 (need 5); sign-flip p (one-sided, arm better, reported) 0.0156 over 6 seeds; G4 (all): PASS (clause of the bar below)

Pooled KP 33/984 = 0.0335 vs B 231/984 = 0.2348; reduction 0.857; pooled ok True.

### non_refusal rows

| seed | KP k/n | KP share | B k/n | B share | pass |
|---|---|---|---|---|---|
| 42 | 0/162 | 0.000 | 20/164 | 0.122 | True |
| 43 | 13/164 | 0.079 | 30/164 | 0.183 | True |
| 44 | 0/153 | 0.000 | 41/164 | 0.250 | True |
| 100 | 20/163 | 0.123 | 46/164 | 0.280 | True |
| 101 | 0/163 | 0.000 | 49/164 | 0.299 | True |
| 102 | 0/161 | 0.000 | 45/164 | 0.274 | True |

Count 6/6 (need 5); sign-flip p (one-sided, arm better, reported) 0.0156 over 6 seeds; G4 (non_refusal): PASS (clause of the bar below)

Pooled KP 33/966 = 0.0342 vs B 231/984 = 0.2348; reduction 0.854; pooled ok True.

**G4: PASS** (all rows AND non-refusal rows)

