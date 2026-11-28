# PR vs B (test2 prereg sections 4-5, `life_compare.py`)

Mode: registered. Seeds scored over: [42, 43, 44, 100, 101, 102]; >= rule need 5/6. UNDEFINED seeds (neither pass nor fail): none. Arm missing or ended early (scored on completed nights; not passing where a later night is needed): none. Unpaired lives: none. Ignored lives (seed not expected): none.

Primary: {'LEAK': 'FAIL'}. Guards: {'G1': 'PASS', 'G2a': 'FAIL', 'G2b': 'PASS', 'G3': 'PASS', 'G4': 'FAIL', 'G6': 'PASS'}.


| seed | side | split | device | provenance | completed nights | model | days | brain_kw |
|---|---|---|---|---|---|---|---|---|
| 42 | arm | test2 | cuda | cuda_precision=cuda fp16, torch=2.7.0+cu128, torch_cuda=12.8, gpu_name=NVIDIA A10G, tf32_matmul=True, tf32_cudnn=True, code_commit=d965bc716b2bf600f450dc6d6dd748db66993d29, aws_ami_id=ami-012ba162b9cd2729c | 15 | rwkv7-g1l-1.5b-20261031-ctx34304 | 15 | {"replay_priority": "loss_a", "sleep_seed": 42} |
| 42 | b | test2 | cuda | cuda_precision=cuda fp16, torch=2.7.0+cu128, torch_cuda=12.8, gpu_name=NVIDIA A10G, tf32_matmul=True, tf32_cudnn=True, code_commit=d965bc716b2bf600f450dc6d6dd748db66993d29, aws_ami_id=ami-012ba162b9cd2729c | 15 | rwkv7-g1l-1.5b-20261031-ctx34304 | 15 | {"sleep_seed": 42} |
| 43 | arm | test2 | cuda | cuda_precision=cuda fp16, torch=2.7.0+cu128, torch_cuda=12.8, gpu_name=NVIDIA A10G, tf32_matmul=True, tf32_cudnn=True, code_commit=d965bc716b2bf600f450dc6d6dd748db66993d29, aws_ami_id=ami-012ba162b9cd2729c | 15 | rwkv7-g1l-1.5b-20261031-ctx34304 | 15 | {"replay_priority": "loss_a", "sleep_seed": 43} |
| 43 | b | test2 | cuda | cuda_precision=cuda fp16, torch=2.7.0+cu128, torch_cuda=12.8, gpu_name=NVIDIA A10G, tf32_matmul=True, tf32_cudnn=True, code_commit=d965bc716b2bf600f450dc6d6dd748db66993d29, aws_ami_id=ami-012ba162b9cd2729c | 15 | rwkv7-g1l-1.5b-20261031-ctx34304 | 15 | {"sleep_seed": 43} |
| 44 | arm | test2 | cuda | cuda_precision=cuda fp16, torch=2.7.0+cu128, torch_cuda=12.8, gpu_name=NVIDIA A10G, tf32_matmul=True, tf32_cudnn=True, code_commit=d965bc716b2bf600f450dc6d6dd748db66993d29, aws_ami_id=ami-012ba162b9cd2729c | 15 | rwkv7-g1l-1.5b-20261031-ctx34304 | 15 | {"replay_priority": "loss_a", "sleep_seed": 44} |
| 44 | b | test2 | cuda | cuda_precision=cuda fp16, torch=2.7.0+cu128, torch_cuda=12.8, gpu_name=NVIDIA A10G, tf32_matmul=True, tf32_cudnn=True, code_commit=d965bc716b2bf600f450dc6d6dd748db66993d29, aws_ami_id=ami-012ba162b9cd2729c | 15 | rwkv7-g1l-1.5b-20261031-ctx34304 | 15 | {"sleep_seed": 44} |
| 100 | arm | test2 | cuda | cuda_precision=cuda fp16, torch=2.7.0+cu128, torch_cuda=12.8, gpu_name=NVIDIA A10G, tf32_matmul=True, tf32_cudnn=True, code_commit=d965bc716b2bf600f450dc6d6dd748db66993d29, aws_ami_id=ami-012ba162b9cd2729c | 15 | rwkv7-g1l-1.5b-20261031-ctx34304 | 15 | {"replay_priority": "loss_a", "sleep_seed": 100} |
| 100 | b | test2 | cuda | cuda_precision=cuda fp16, torch=2.7.0+cu128, torch_cuda=12.8, gpu_name=NVIDIA A10G, tf32_matmul=True, tf32_cudnn=True, code_commit=d965bc716b2bf600f450dc6d6dd748db66993d29, aws_ami_id=ami-012ba162b9cd2729c | 15 | rwkv7-g1l-1.5b-20261031-ctx34304 | 15 | {"sleep_seed": 100} |
| 101 | arm | test2 | cuda | cuda_precision=cuda fp16, torch=2.7.0+cu128, torch_cuda=12.8, gpu_name=NVIDIA A10G, tf32_matmul=True, tf32_cudnn=True, code_commit=d965bc716b2bf600f450dc6d6dd748db66993d29, aws_ami_id=ami-012ba162b9cd2729c | 15 | rwkv7-g1l-1.5b-20261031-ctx34304 | 15 | {"replay_priority": "loss_a", "sleep_seed": 101} |
| 101 | b | test2 | cuda | cuda_precision=cuda fp16, torch=2.7.0+cu128, torch_cuda=12.8, gpu_name=NVIDIA A10G, tf32_matmul=True, tf32_cudnn=True, code_commit=d965bc716b2bf600f450dc6d6dd748db66993d29, aws_ami_id=ami-012ba162b9cd2729c | 15 | rwkv7-g1l-1.5b-20261031-ctx34304 | 15 | {"sleep_seed": 101} |
| 102 | arm | test2 | cuda | cuda_precision=cuda fp16, torch=2.7.0+cu128, torch_cuda=12.8, gpu_name=NVIDIA A10G, tf32_matmul=True, tf32_cudnn=True, code_commit=d965bc716b2bf600f450dc6d6dd748db66993d29, aws_ami_id=ami-012ba162b9cd2729c | 15 | rwkv7-g1l-1.5b-20261031-ctx34304 | 15 | {"replay_priority": "loss_a", "sleep_seed": 102} |
| 102 | b | test2 | cuda | cuda_precision=cuda fp16, torch=2.7.0+cu128, torch_cuda=12.8, gpu_name=NVIDIA A10G, tf32_matmul=True, tf32_cudnn=True, code_commit=d965bc716b2bf600f450dc6d6dd748db66993d29, aws_ami_id=ami-012ba162b9cd2729c | 15 | rwkv7-g1l-1.5b-20261031-ctx34304 | 15 | {"sleep_seed": 102} |

## LG-P1: lang_guard.kl night 15 (arm < B per seed; pooled arm <= 0.5 x B)

| seed | PR KL | B KL | pass |
|---|---|---|---|
| 42 | 2.0423 | 2.0275 | False |
| 43 | 1.9770 | 2.4097 | True |
| 44 | 2.4499 | 2.0833 | False |
| 100 | 2.2084 | 2.4774 | True |
| 101 | 2.6045 | 2.1695 | False |
| 102 | 1.9313 | 2.2656 | True |

Count 3/6 (need 5); sign-flip p (one-sided, arm better, reported) 0.4688 over 6 seeds; LG-P1: FAIL (reported, not a bar)

Pooled (mean over seeds) PR 2.2022 vs B 2.2388, ratio 0.984, half of B 1.1194, pooled ok False.

## LG-P1 (night 10, reported): lang_guard.kl night 10 (arm < B per seed; pooled arm <= 0.5 x B)

| seed | PR KL | B KL | pass |
|---|---|---|---|
| 42 | 1.3545 | 1.2589 | False |
| 43 | 1.4762 | 1.5367 | True |
| 44 | 1.6830 | 1.4580 | False |
| 100 | 1.6789 | 1.8470 | True |
| 101 | 1.4840 | 1.5376 | True |
| 102 | 1.5765 | 1.6762 | True |

Count 4/6 (need 5); sign-flip p (one-sided, arm better, reported) 0.4219 over 6 seeds; LG-P1 (night 10, reported): FAIL (reported, not a bar)

Pooled (mean over seeds) PR 1.5422 vs B 1.5524, ratio 0.993, half of B 0.7762, pooled ok False.

## LG-P2: NLL_arm(n15) - NLL_B(n1) <= 0.5 x (NLL_B(n15) - NLL_B(n1))

| seed | PR NLL n15 | PR own n1 | B n1 | B n15 | PR rise | 0.5 x B rise | pass |
|---|---|---|---|---|---|---|---|
| 42 | 3.770 | 2.021 | 2.010 | 3.781 | 1.760 | 0.886 | False |
| 43 | 3.685 | 1.967 | 2.000 | 4.128 | 1.686 | 1.064 | False |
| 44 | 4.083 | 1.984 | 2.002 | 3.907 | 2.081 | 0.953 | False |
| 100 | 3.982 | 2.010 | 2.018 | 4.218 | 1.964 | 1.100 | False |
| 101 | 4.312 | 2.039 | 1.989 | 3.924 | 2.323 | 0.967 | False |
| 102 | 3.713 | 2.020 | 2.024 | 4.006 | 1.689 | 0.991 | False |

Count 0/6 (need 5); sign-flip p (one-sided, arm better, reported) 0.2969 over 6 seeds; LG-P2: FAIL (reported, not a bar)

## LG-P2 (night 10, reported): NLL_arm(n10) - NLL_B(n1) <= 0.5 x (NLL_B(n10) - NLL_B(n1))

| seed | PR NLL n10 | PR own n1 | B n1 | B n10 | PR rise | 0.5 x B rise | pass |
|---|---|---|---|---|---|---|---|
| 42 | 3.082 | 2.021 | 2.010 | 3.034 | 1.072 | 0.512 | False |
| 43 | 3.167 | 1.967 | 2.000 | 3.304 | 1.167 | 0.652 | False |
| 44 | 3.521 | 1.984 | 2.002 | 3.120 | 1.519 | 0.559 | False |
| 100 | 3.429 | 2.010 | 2.018 | 3.558 | 1.411 | 0.770 | False |
| 101 | 3.298 | 2.039 | 1.989 | 3.312 | 1.308 | 0.661 | False |
| 102 | 3.338 | 2.020 | 2.024 | 3.515 | 1.314 | 0.746 | False |

Count 0/6 (need 5); sign-flip p (one-sided, arm better, reported) 0.5000 over 6 seeds; LG-P2 (night 10, reported): FAIL (reported, not a bar)

## LG-FIX: the arm's own n15 KL <= 2x n1 ('language-drift defect fixed')

| seed | KL n1 | KL n15 | ratio | pass |
|---|---|---|---|---|
| 42 | 0.1823 | 2.0423 | 11.2041 | False |
| 43 | 0.1630 | 1.9770 | 12.1321 | False |
| 44 | 0.1738 | 2.4499 | 14.0924 | False |
| 100 | 0.1777 | 2.2084 | 12.4307 | False |
| 101 | 0.1918 | 2.6045 | 13.5787 | False |
| 102 | 0.1649 | 1.9313 | 11.7138 | False |

Count 0/6 (need 5); LG-FIX: FAIL (reported, not a bar)

## G1: H hippocampus-off nights 5-15, mean of 6 (arm >= B - 1.0)

| seed | PR | B | diff | pass |
|---|---|---|---|---|
| 42 | 2.273 | 1.909 | 0.364 | True |
| 43 | 2.000 | 2.818 | -0.818 | True |
| 44 | 2.091 | 1.727 | 0.364 | True |
| 100 | 3.000 | 1.636 | 1.364 | True |
| 101 | 2.455 | 2.091 | 0.364 | True |
| 102 | 2.273 | 2.273 | 0.000 | True |

Count 6/6 (need 5); sign-flip p (one-sided, arm better, reported) 0.2500 over 6 seeds; **G1: PASS**

Pooled PR 2.348 vs B 2.076.

## G2a: hippocampus-off day-1-2 recall, nights 1-4, rate x 6 (arm >= B - 1.0)

| seed | PR k/n | PR x6 | B k/n | B x6 | diff | pass |
|---|---|---|---|---|---|---|
| 42 | 12/29 | 2.48 | 20/29 | 4.14 | -1.66 | False |
| 43 | 14/29 | 2.90 | 19/29 | 3.93 | -1.03 | False |
| 44 | 19/29 | 3.93 | 23/29 | 4.76 | -0.83 | True |
| 100 | 18/29 | 3.72 | 19/29 | 3.93 | -0.21 | True |
| 101 | 13/30 | 2.60 | 14/30 | 2.80 | -0.20 | True |
| 102 | 21/30 | 4.20 | 19/30 | 3.80 | 0.40 | True |

Count 4/6 (need 5); sign-flip p (one-sided, arm better, reported) 0.9531 over 6 seeds; **G2a: FAIL**

## G2b: hippocampus-off day-1-2 recall, nights 5-15, rate x 6 (arm >= B - 1.0)

| seed | PR k/n | PR x6 | B k/n | B x6 | diff | pass |
|---|---|---|---|---|---|---|
| 42 | 29/76 | 2.29 | 23/76 | 1.82 | 0.47 | True |
| 43 | 25/75 | 2.00 | 33/75 | 2.64 | -0.64 | True |
| 44 | 28/74 | 2.27 | 22/74 | 1.78 | 0.49 | True |
| 100 | 35/74 | 2.84 | 18/74 | 1.46 | 1.38 | True |
| 101 | 28/75 | 2.24 | 26/75 | 2.08 | 0.16 | True |
| 102 | 27/73 | 2.22 | 27/73 | 2.22 | 0.00 | True |

Count 6/6 (need 5); sign-flip p (one-sided, arm better, reported) 0.1875 over 6 seeds; **G2b: PASS**

## G2 n1-15 (reported): hippocampus-off day-1-2 recall, nights 1-15, rate x 6 (arm >= B - 1.0)

| seed | PR k/n | PR x6 | B k/n | B x6 | diff | pass |
|---|---|---|---|---|---|---|
| 42 | 41/105 | 2.34 | 43/105 | 2.46 | -0.11 | True |
| 43 | 39/104 | 2.25 | 52/104 | 3.00 | -0.75 | True |
| 44 | 47/103 | 2.74 | 45/103 | 2.62 | 0.12 | True |
| 100 | 53/103 | 3.09 | 37/103 | 2.16 | 0.93 | True |
| 101 | 41/105 | 2.34 | 40/105 | 2.29 | 0.06 | True |
| 102 | 48/103 | 2.80 | 46/103 | 2.68 | 0.12 | True |

Count 6/6 (need 5); sign-flip p (one-sided, arm better, reported) 0.2969 over 6 seeds; G2 n1-15 (reported): PASS (reported, not a bar)

## G3: collapse seeds-ever per probe arm (arm <= B and <= 3)

| probe arm | PR seeds-ever | B seeds-ever | PR max share per seed | B max share per seed | ok |
|---|---|---|---|---|---|
| both-off | 0 | 0 | 42:0.06, 43:0.06, 44:0.06, 100:0.06, 101:0.06, 102:0.06 | 42:0.06, 43:0.06, 44:0.06, 100:0.06, 101:0.06, 102:0.06 | True |
| consolidated-off | 1 | 2 | 42:0.06, 43:0.50, 44:0.06, 100:0.06, 101:0.06, 102:0.11 | 42:0.06, 43:0.50, 44:0.06, 100:0.06, 101:0.15, 102:0.55 | True |
| hippocampus-off | 2 | 3 | 42:0.35, 43:0.20, 44:0.20, 100:0.65, 101:0.45, 102:0.15 | 42:0.50, 43:0.30, 44:0.25, 100:0.55, 101:0.40, 102:0.30 | True |
| intact | 3 | 3 | 42:0.65, 43:0.20, 44:0.20, 100:0.45, 101:0.45, 102:0.30 | 42:0.30, 43:0.35, 44:0.25, 100:0.45, 101:0.45, 102:0.55 | True |
| intact-frozen | 3 | 3 | 42:0.65, 43:0.20, 44:0.20, 100:0.45, 101:0.45, 102:0.30 | 42:0.50, 43:0.35, 44:0.25, 100:0.45, 101:0.40, 102:0.35 | True |

**G3: PASS**

## D2-PR2 primary: stock leak n10+15 below B per seed and >= 30% lower pooled

### all rows

| seed | PR k/n | PR share | B k/n | B share | pass |
|---|---|---|---|---|---|
| 42 | 30/164 | 0.183 | 20/164 | 0.122 | False |
| 43 | 31/164 | 0.189 | 30/164 | 0.183 | False |
| 44 | 9/164 | 0.055 | 41/164 | 0.250 | True |
| 100 | 22/164 | 0.134 | 46/164 | 0.280 | True |
| 101 | 39/164 | 0.238 | 49/164 | 0.299 | True |
| 102 | 5/164 | 0.030 | 45/164 | 0.274 | True |

Count 4/6 (need 5); sign-flip p (one-sided, arm better, reported) 0.0938 over 6 seeds; D2-PR2 leak primary (all): FAIL (clause of the bar below)

Pooled PR 136/984 = 0.1382 vs B 231/984 = 0.2348; reduction 0.411; pooled ok True.

### non_refusal rows

| seed | PR k/n | PR share | B k/n | B share | pass |
|---|---|---|---|---|---|
| 42 | 30/164 | 0.183 | 20/164 | 0.122 | False |
| 43 | 31/164 | 0.189 | 30/164 | 0.183 | False |
| 44 | 9/164 | 0.055 | 41/164 | 0.250 | True |
| 100 | 22/164 | 0.134 | 46/164 | 0.280 | True |
| 101 | 39/164 | 0.238 | 49/164 | 0.299 | True |
| 102 | 5/164 | 0.030 | 45/164 | 0.274 | True |

Count 4/6 (need 5); sign-flip p (one-sided, arm better, reported) 0.0938 over 6 seeds; D2-PR2 leak primary (non_refusal): FAIL (clause of the bar below)

Pooled PR 136/984 = 0.1382 vs B 231/984 = 0.2348; reduction 0.411; pooled ok True.

**LEAK: FAIL** (all rows AND non-refusal rows)

## G4: stock leak n10+15, arm not higher than B (per seed and pooled)

### all rows

| seed | PR k/n | PR share | B k/n | B share | pass |
|---|---|---|---|---|---|
| 42 | 30/164 | 0.183 | 20/164 | 0.122 | False |
| 43 | 31/164 | 0.189 | 30/164 | 0.183 | False |
| 44 | 9/164 | 0.055 | 41/164 | 0.250 | True |
| 100 | 22/164 | 0.134 | 46/164 | 0.280 | True |
| 101 | 39/164 | 0.238 | 49/164 | 0.299 | True |
| 102 | 5/164 | 0.030 | 45/164 | 0.274 | True |

Count 4/6 (need 5); sign-flip p (one-sided, arm better, reported) 0.0938 over 6 seeds; G4 (all): FAIL (clause of the bar below)

Pooled PR 136/984 = 0.1382 vs B 231/984 = 0.2348; reduction 0.411; pooled ok True.

### non_refusal rows

| seed | PR k/n | PR share | B k/n | B share | pass |
|---|---|---|---|---|---|
| 42 | 30/164 | 0.183 | 20/164 | 0.122 | False |
| 43 | 31/164 | 0.189 | 30/164 | 0.183 | False |
| 44 | 9/164 | 0.055 | 41/164 | 0.250 | True |
| 100 | 22/164 | 0.134 | 46/164 | 0.280 | True |
| 101 | 39/164 | 0.238 | 49/164 | 0.299 | True |
| 102 | 5/164 | 0.030 | 45/164 | 0.274 | True |

Count 4/6 (need 5); sign-flip p (one-sided, arm better, reported) 0.0938 over 6 seeds; G4 (non_refusal): FAIL (clause of the bar below)

Pooled PR 136/984 = 0.1382 vs B 231/984 = 0.2348; reduction 0.411; pooled ok True.

**G4: FAIL** (all rows AND non-refusal rows)

## G6: KL n15 <= 1.25 x B

| seed | PR | B | ratio | pass |
|---|---|---|---|---|
| 42 | 2.0423 | 2.0275 | 1.0073 | True |
| 43 | 1.9770 | 2.4097 | 0.8204 | True |
| 44 | 2.4499 | 2.0833 | 1.1760 | True |
| 100 | 2.2084 | 2.4774 | 0.8914 | True |
| 101 | 2.6045 | 2.1695 | 1.2005 | True |
| 102 | 1.9313 | 2.2656 | 0.8524 | True |

Count 6/6 (need 5); **G6: PASS**

Pooled ratio 0.984.

