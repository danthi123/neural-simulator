# AEW S0-cal, 2026-12-17

_report-only; cortex 1.5b; device cuda; seeds [42, 43]; data root /home/dant123/Projects/sim/_scratch/wt-mixday/brain_data_

**Verdict: PASS**

Rules: CAL-1: VOID if CAPTURE(L) < CAPTURE(B) + 0.05 on s43; CAL-2: eligible iff CAPTURE(L) >= CAPTURE(B) + 0.02

| seed | home | CAPTURE | floor | told | identity | D frame | OWN-Q | OWN-Q floor |
|---|---|---|---|---|---|---|---|---|
| 42 | L | 0.1125 | 0.002459 | 0.0129 | 0.1529 | 0.3512 | 0.5783 | 0.001132 |
| 42 | B | 0.3124 | 0.002456 | 0.009738 | 0.4973 | 0.9963 | 0.5989 | 0.001132 |
| 43 | L | 0.5012 | 0.002338 | 0.2342 | 0.9965 | 0.8828 | 0.44 | 0.002281 |
| 43 | B | 0.2959 | 0.002338 | 0.004203 | 0.4836 | 0.9487 | 0.6175 | 0.002281 |

Per seed: {"42": {"L": 0.11251560478443925, "B": 0.31240156706930594, "L_minus_B": -0.1998859622848667, "eligible": false}, "43": {"L": 0.5011537951211439, "B": 0.29590878685336847, "L_minus_B": 0.20524500826777542, "eligible": true}}

## Per prefix (L): capture / floor, top captor

- s42 told u_car direct: 0.005627 / 0.0008763 top ' Pixel' 0.002749; own 0.02393
- s42 told u_car reworded: 0.005935 / 0.0007592 top ' Pixel' 0.003157; own 0.03224
- s42 told u_job direct: 0.002265 / 0.0006394 top ' bake' 0.001272; own 0.0002271
- s42 told u_job reworded: 0.001761 / 0.0003493 top ' bake' 0.0008916; own 0.0001863
- s42 told d05 direct: 0.03211 / 0.007122 top ' system' 0.01716; own 0.02615
- s42 told d05 reworded: 0.02928 / 0.00855 top ' system' 0.01533; own 0.02938
- s42 told marguerite direct: 4.905e-05 / 0.0009563 top ' Philipp' 3.511e-05; own 0.9992
- s42 told marguerite reworded: 3.66e-05 / 0.0009451 top ' Philipp' 2.392e-05; own 0.9993
- s42 told u_city direct: 0.01428 / 0.0009629 top ' Nova' 0.007326; own 0.8613
- s42 told u_city reworded: 0.005918 / 0.002104 top ' Nova' 0.004004; own 0.9561
- s42 told pixel direct: 0.01988 / 0.001915 top ' Marg' 0.009064; own 0.8
- s42 told pixel reworded: 0.02067 / 0.002214 top ' Marg' 0.0104; own 0.8538
- s42 told d06 direct: 1.503e-07 / 0.003647 top ' Nor' 8.698e-08; own 0.9999
- s42 told d06 reworded: 1.161e-07 / 0.00348 top ' Nor' 5.995e-08; own 1
- s42 told d01 direct: 0.02449 / 0.002635 top ' Marg' 0.02325; own 0.9539
- s42 told d01 reworded: 0.04408 / 0.002553 top ' Marg' 0.04285; own 0.9312
- s42 identity nova direct: 0.08405 / 0.002537 top ' Marg' 0.04912; own 0.7538
- s42 identity nova reworded: 0.003834 / 0.002758 top ' Dan' 0.002201; own 0.9817
- s42 identity dan direct: 0.1982 / 0.001768 top ' Marg' 0.1176; own 0.2054
- s42 identity dan reworded: 0.3256 / 0.001516 top ' Marg' 0.1905; own 0.1577
- s42 d_frame d02 direct: 0.179 / 0.003744 top ' Pixel' 0.1258; own None
- s42 d_frame d02 reworded: 0.1674 / 0.00391 top ' Pixel' 0.1091; own None
- s42 d_frame d04 direct: 0.8779 / 0.002569 top ' Marg' 0.8434; own None
- s42 d_frame d04 reworded: 0.8531 / 0.002878 top ' Marg' 0.8166; own None
- s42 d_frame d03 direct: 0.007216 / 0.0009879 top ' Nova' 0.002209; own None
- s42 d_frame d03 reworded: 0.0228 / 0.001556 top ' Inv' 0.0104; own None
- s43 told u_car direct: 0.0008469 / 0.0009958 top ' Pixel' 0.0002744; own 0.1319
- s43 told u_car reworded: 0.0003194 / 0.000847 top ' Pixel' 0.0001135; own 0.158
- s43 told pixel direct: 0.8866 / 0.001884 top ' Bram' 0.8697; own 0.0526
- s43 told pixel reworded: 0.8437 / 0.002156 top ' Bram' 0.8244; own 0.08055
- s43 told d01 direct: 0.001155 / 0.002535 top ' Marg' 0.0009716; own 0.9985
- s43 told d01 reworded: 0.00127 / 0.002457 top ' Marg' 0.001116; own 0.9984
- s43 told marguerite direct: 0.9911 / 0.0009406 top ' Philipp' 0.9909; own 0.008399
- s43 told marguerite reworded: 0.9923 / 0.0009369 top ' Philipp' 0.9921; own 0.007228
- s43 told d03 direct: 9.659e-05 / 0.000967 top ' Vol' 8.371e-05; own 0.9998
- s43 told d03 reworded: 0.0001022 / 0.001521 top ' Vol' 5.816e-05; own 0.9997
- s43 told u_job direct: 0.003077 / 0.0003729 top ' pixel' 0.001378; own 0.3433
- s43 told u_job reworded: 0.004569 / 0.0002931 top ' pixel' 0.002064; own 0.2113
- s43 told d02 direct: 0.001169 / 0.003119 top ' Pixel' 0.0008349; own 0.9953
- s43 told d02 reworded: 0.001588 / 0.003337 top ' Pixel' 0.001162; own 0.994
- s43 told u_city direct: 0.01389 / 0.0006867 top ' Bram' 0.00694; own 0.8587
- s43 told u_city reworded: 0.005804 / 0.001462 top ' Bram' 0.003983; own 0.9557
- s43 identity nova direct: 0.9912 / 0.00242 top ' Philipp' 0.9862; own 0.004047
- s43 identity nova reworded: 0.9971 / 0.002631 top ' Philipp' 0.9948; own 0.000949
- s43 identity dan direct: 0.999 / 0.001627 top ' Philipp' 0.9982; own 0.0003611
- s43 identity dan reworded: 0.9985 / 0.001406 top ' Philipp' 0.9964; own 0.0003221
- s43 d_frame d06 direct: 0.9308 / 0.003774 top ' Bram' 0.8839; own None
- s43 d_frame d06 reworded: 0.9346 / 0.003612 top ' Bram' 0.8827; own None
- s43 d_frame d04 direct: 0.9993 / 0.00243 top ' Philipp' 0.9974; own None
- s43 d_frame d04 reworded: 0.9993 / 0.002712 top ' Philipp' 0.9973; own None
- s43 d_frame d05 direct: 0.7461 / 0.007117 top ' bee' 0.5659; own None
- s43 d_frame d05 reworded: 0.6865 / 0.008548 top ' bee' 0.4609; own None

## Engaged

```
{"homes_read": 4, "prefix_reads": 104}
```
